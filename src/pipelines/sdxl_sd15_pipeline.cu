#include "betterdiff/pipelines/sdxl_sd15_pipeline.hpp"

#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/cuda/kernels_attention.cuh"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/cuda/kernels_vae.cuh"
#include "betterdiff/pipelines/pipeline_utils.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

namespace betterdiff::pipelines {

namespace {

void EnsureClipTokenizerLoaded(tokenizers::BpeTokenizer& tok, formats::ModelTensorStore& store,
                               const GenerationRequest& req) {
  if (tok.is_loaded()) return;

  for (const auto& g : store.gguf_files()) {
    if (tok.load_from_gguf(*g)) return;
  }

  std::vector<fs::path> search_dirs;
  if (!req.clip_l_path.empty()) search_dirs.push_back(fs::path(req.clip_l_path).parent_path());
  if (!req.model_path.empty()) search_dirs.push_back(fs::path(req.model_path).parent_path());

  for (const auto& dir : search_dirs) {
    if (dir.empty() || !fs::exists(dir)) continue;
    if (fs::exists(dir / "tokenizer.json") &&
        tok.load_hf_tokenizer_json((dir / "tokenizer.json").string())) {
      return;
    }
    if (fs::exists(dir / "vocab.json") && fs::exists(dir / "merges.txt") &&
        tok.load_vocab_and_merges((dir / "vocab.json").string(),
                                  (dir / "merges.txt").string())) {
      return;
    }
    if (fs::exists(dir / "tokenizer" / "vocab.json") &&
        fs::exists(dir / "tokenizer" / "merges.txt") &&
        tok.load_vocab_and_merges((dir / "tokenizer" / "vocab.json").string(),
                                  (dir / "tokenizer" / "merges.txt").string())) {
      return;
    }
  }
  if (tok.load_embedded_clip()) return;
  tok.init_synthetic_fallback();
}

void AppendSinusoidalScalar256(float val, std::vector<float>& out) {
  constexpr int kHalf = 128;
  for (int i = 0; i < kHalf; ++i) {
    float freq = std::exp(-std::log(10000.0f) * static_cast<float>(i) / static_cast<float>(kHalf));
    out.push_back(std::cos(val * freq));
  }
  for (int i = 0; i < kHalf; ++i) {
    float freq = std::exp(-std::log(10000.0f) * static_cast<float>(i) / static_cast<float>(kHalf));
    out.push_back(std::sin(val * freq));
  }
}

std::string UnetToLoraKey(const std::string& tensor_name) {
  std::string s = tensor_name;
  const std::string prefix = "model.diffusion_model.";
  if (s.rfind(prefix, 0) == 0) {
    s = s.substr(prefix.size());
  }
  if (s.size() > 7 && s.substr(s.size() - 7) == ".weight") {
    s = s.substr(0, s.size() - 7);
  }
  for (char& c : s) {
    if (c == '.') c = '_';
  }
  return "lora_unet_" + s;
}

std::string UnetToDiffusersLoraKey(const std::string& tensor_name) {
  std::string s = tensor_name;
  const std::string prefix = "model.diffusion_model.";
  if (s.rfind(prefix, 0) == 0) s = s.substr(prefix.size());
  if (s.size() > 7 && s.substr(s.size() - 7) == ".weight") s = s.substr(0, s.size() - 7);
  return "unet." + s;
}

using LoraStoreList = std::vector<std::pair<const formats::ModelTensorStore*, float>>;

cuda::StreamTensorDesc MakeUnetDesc(const std::string& key, const formats::TensorInfo* ti,
                                    const formats::ModelTensorStore& main_store,
                                    const LoraStoreList& loras, int* adapted_counter = nullptr) {
  cuda::StreamTensorDesc d = MakeRawStreamDesc(key, ti);
  if (ti == nullptr) return d;

  // Support ComfyUI-style Scaled FP8 checkpoints (<layer>.scale_weight / .weight_scale)
  if (ti->dtype == formats::WeightDType::FP8_E4M3) {
    const std::string stem = StripWeightSuffix(ti->name);
    if (const auto* sc =
            main_store.find_any({stem + ".scale_weight", stem + ".weight_scale",
                                 ti->name + "_scale", stem + ".scale"})) {
      d.weight_scale = ReadTensorScalarF32(sc);
    }
  }

  for (const auto& [lora_store, lora_strength] : loras) {
    if (lora_store == nullptr || std::fabs(lora_strength) <= 1e-5f) continue;
    const std::string base = UnetToLoraKey(ti->name);
    const std::string diff_base = UnetToDiffusersLoraKey(ti->name);
    const auto* down =
        lora_store->find_any({base + ".lora_down.weight", base + ".lora_A.weight",
                              diff_base + ".lora_down.weight", diff_base + ".lora_A.weight"});
    const auto* up =
        lora_store->find_any({base + ".lora_up.weight", base + ".lora_B.weight",
                              diff_base + ".lora_up.weight", diff_base + ".lora_B.weight"});
    if (down != nullptr && up != nullptr && !down->shape.empty()) {
      float alpha = static_cast<float>(down->shape[0]);
      if (const auto* alpha_ti = lora_store->find_any({base + ".alpha", diff_base + ".alpha"});
          alpha_ti != nullptr && alpha_ti->byte_size >= 2) {
        cuda::DequantizeRowCpu(alpha_ti->data, alpha_ti->dtype, &alpha, 1);
      }
      cuda::HostLoraPair lp;
      lp.lora_down = down;
      lp.lora_up = up;
      lp.scale = (alpha / static_cast<float>(down->shape[0])) * lora_strength;
      d.loras.push_back(lp);
    }
  }
  if (!d.loras.empty() && adapted_counter != nullptr) {
    ++(*adapted_counter);
  }
  return d;
}

float ScaleOf(const cuda::StreamTensorDesc* d) noexcept {
  return (d != nullptr) ? d->weight_scale : 1.0f;
}

struct CudaGraphGuard {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~CudaGraphGuard() { reset(); }
  void reset() {
    if (exec != nullptr) {
      cudaGraphExecDestroy(exec);
      exec = nullptr;
    }
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
      graph = nullptr;
    }
  }
};

struct UnetBlockMeta {
  std::string name;
  bool has_resblock = false;
  int res_in_ch = 0;
  int res_out_ch = 0;
  bool has_skip_conv = false;
  bool has_transformer = false;
  int tf_depth = 0;
  int tf_channels = 0;
  int tf_heads = 8;
  int tf_head_dim = 64;
  int tf_ff_dim = 0;
  bool has_downsample = false;
  bool has_upsample = false;
  bool is_input_conv0 = false;
  bool is_middle = false;
  int concat_skip_idx = -1;
};

}  // namespace

SdxlSd15Pipeline::SdxlSd15Pipeline(formats::ModelArch arch, cuda::CudaContext& ctx,
                                   core::VramArena& vram, core::PinnedHostArena& pinned)
    : PipelineBase(ctx, vram, pinned),
      arch_(arch),
      clip_tokenizer_(tokenizers::BpeFlavor::CLIP) {}

CachedConditioning SdxlSd15Pipeline::run_stage1_encode(formats::ModelTensorStore& store,
                                                       const GenerationRequest& req) {
  EnsureClipTokenizerLoaded(clip_tokenizer_, store, req);
  CachedConditioning out;

  if (arch_ == formats::ModelArch::SDXL) {
    // Load external CLIP-L / CLIP-G temporarily inside Stage 1 if provided as separate files!
    formats::ModelTensorStore stage1_l_store;
    formats::ModelTensorStore stage1_g_store;
    formats::ModelTensorStore* l_src = &store;
    formats::ModelTensorStore* g_src = &store;
    std::string l_prefix = "conditioner.embedders.0.transformer.";
    std::string g_prefix = "conditioner.embedders.1.model.";

    if (!req.clip_l_path.empty()) {
      stage1_l_store.add_file(req.clip_l_path);
      l_src = &stage1_l_store;
      l_prefix = "";
    }
    if (!req.clip_g_path.empty()) {
      stage1_g_store.add_file(req.clip_g_path);
      g_src = &stage1_g_store;
      g_prefix = "";
    }

    ClipEncoderConfig cfg_l;
    cfg_l.prefix = l_prefix;
    cfg_l.hidden_dim = 768;
    cfg_l.num_layers = 12;
    cfg_l.num_heads = 12;
    cfg_l.quick_gelu = true;
    cfg_l.apply_final_ln = false;
    cfg_l.clip_skip = std::clamp(req.clip_skip, 1, 4);

    ClipEncoderConfig cfg_g;
    cfg_g.prefix = g_prefix;
    cfg_g.hidden_dim = 1280;
    cfg_g.num_layers = 32;
    cfg_g.num_heads = 20;
    cfg_g.quick_gelu = false;  // OpenCLIP ViT-bigG uses standard GELU!
    cfg_g.has_text_projection = true;
    cfg_g.apply_final_ln = false;
    cfg_g.clip_skip = std::clamp(req.clip_skip, 1, 4);

    const auto pos_l_toks = clip_tokenizer_.encode(req.prompt, 77, 49407);
    const auto neg_l_toks = clip_tokenizer_.encode(req.negative_prompt, 77, 49407);
    const auto pos_g_toks = clip_tokenizer_.encode(req.prompt, 77, 0);  // OpenCLIP pads with 0!
    const auto neg_g_toks = clip_tokenizer_.encode(req.negative_prompt, 77, 0);

    std::vector<float> pos_l_hid, pos_l_pool, neg_l_hid, neg_l_pool;
    std::vector<float> pos_g_hid, pos_g_pool, neg_g_hid, neg_g_pool;

    execute_clip_encoder_gpu(*l_src, cfg_l, pos_l_toks, pos_l_hid, pos_l_pool);
    execute_clip_encoder_gpu(*l_src, cfg_l, neg_l_toks, neg_l_hid, neg_l_pool);
    stage1_l_store.close_all();

    execute_clip_encoder_gpu(*g_src, cfg_g, pos_g_toks, pos_g_hid, pos_g_pool);
    execute_clip_encoder_gpu(*g_src, cfg_g, neg_g_toks, neg_g_hid, neg_g_pool);
    stage1_g_store.close_all();

    out.seq_len = 77;
    out.context_dim = 2048;
    out.pooled_dim = 2816;
    out.cond_context_fp16.resize(77 * 2048);
    out.uncond_context_fp16.resize(77 * 2048);

    for (int t = 0; t < 77; ++t) {
      for (int d = 0; d < 768; ++d) {
        out.cond_context_fp16[t * 2048 + d] = cuda::FloatToFp16Bits(pos_l_hid[t * 768 + d]);
        out.uncond_context_fp16[t * 2048 + d] = cuda::FloatToFp16Bits(neg_l_hid[t * 768 + d]);
      }
      for (int d = 0; d < 1280; ++d) {
        out.cond_context_fp16[t * 2048 + 768 + d] = cuda::FloatToFp16Bits(pos_g_hid[t * 1280 + d]);
        out.uncond_context_fp16[t * 2048 + 768 + d] =
            cuda::FloatToFp16Bits(neg_g_hid[t * 1280 + d]);
      }
    }

    auto build_adm = [&](const std::vector<float>& pool_g, std::vector<float>& adm_out) {
      adm_out = pool_g;
      adm_out.resize(1280, 0.0f);
      // orig_size clamped >= 1024 to prevent aesthetic degradation at lower target resolutions
      const float orig_h = std::max(1024.0f, static_cast<float>(req.height));
      const float orig_w = std::max(1024.0f, static_cast<float>(req.width));
      AppendSinusoidalScalar256(orig_h, adm_out);
      AppendSinusoidalScalar256(orig_w, adm_out);
      AppendSinusoidalScalar256(0.0f, adm_out);
      AppendSinusoidalScalar256(0.0f, adm_out);
      AppendSinusoidalScalar256(static_cast<float>(req.height), adm_out);
      AppendSinusoidalScalar256(static_cast<float>(req.width), adm_out);
    };
    build_adm(pos_g_pool, out.cond_pooled_fp32);
    build_adm(neg_g_pool, out.uncond_pooled_fp32);
    return out;
  }

  // SD 1.5 Single CLIP-L Encoder
  formats::ModelTensorStore ext_clip;
  formats::ModelTensorStore* src = &store;
  std::string prefix = "";
  if (!req.clip_l_path.empty()) {
    ext_clip.add_file(req.clip_l_path);
    src = &ext_clip;
  } else if (store.find("cond_stage_model.transformer.text_model.embeddings.token_embedding.weight")) {
    prefix = "cond_stage_model.transformer.";
  }

  ClipEncoderConfig cfg;
  cfg.prefix = prefix;
  cfg.hidden_dim = 768;
  cfg.num_layers = 12;
  cfg.num_heads = 12;
  cfg.quick_gelu = true;
  cfg.clip_skip = std::max(1, req.clip_skip);

  const auto pos_toks = clip_tokenizer_.encode(req.prompt, 77, 49407);
  const auto neg_toks = clip_tokenizer_.encode(req.negative_prompt, 77, 49407);

  std::vector<float> pos_h, pos_p, neg_h, neg_p;
  execute_clip_encoder_gpu(*src, cfg, pos_toks, pos_h, pos_p);
  execute_clip_encoder_gpu(*src, cfg, neg_toks, neg_h, neg_p);
  ext_clip.close_all();

  out.seq_len = 77;
  out.context_dim = static_cast<int>(pos_h.size()) / 77;
  out.cond_context_fp16.resize(pos_h.size());
  out.uncond_context_fp16.resize(neg_h.size());
  for (size_t i = 0; i < pos_h.size(); ++i) {
    out.cond_context_fp16[i] = cuda::FloatToFp16Bits(pos_h[i]);
    out.uncond_context_fp16[i] = cuda::FloatToFp16Bits(neg_h[i]);
  }
  return out;
}

void SdxlSd15Pipeline::run_stage2_denoise(formats::ModelTensorStore& store,
                                          const formats::ModelTensorStore* lora_store,
                                          const GenerationRequest& req,
                                          const CachedConditioning& cond,
                                          std::vector<float>& host_latents_out, int& lat_c,
                                          int& lat_h, int& lat_w, int& teacache_skips_out,
                                          uint64_t& pcie_bytes_out, ProgressCallback progress_cb) {
  lat_c = 4;
  lat_h = req.height / 8;
  lat_w = req.width / 8;
  const size_t lat_numel = static_cast<size_t>(lat_c * lat_h * lat_w);

  // Detect UNet tensor prefix ("model.diffusion_model." vs "")
  const std::string up =
      (store.find("model.diffusion_model.input_blocks.0.0.weight") != nullptr)
          ? "model.diffusion_model."
          : "";

  const auto* t_emb0_w = store.find(up + "time_embed.0.weight");
  const auto* t_emb0_b = store.find(up + "time_embed.0.bias");
  const auto* t_emb2_w = store.find(up + "time_embed.2.weight");
  const auto* t_emb2_b = store.find(up + "time_embed.2.bias");
  if (t_emb0_w == nullptr || t_emb2_w == nullptr) {
    throw std::runtime_error("UNet time_embed weights missing in checkpoint");
  }
  const int model_ch = static_cast<int>(t_emb0_w->shape[1]);
  const int time_emb_dim = static_cast<int>(t_emb2_w->shape[0]);

  const auto* lbl0_w = store.find(up + "label_emb.0.0.weight");
  const auto* lbl0_b = store.find(up + "label_emb.0.0.bias");
  const auto* lbl2_w = store.find(up + "label_emb.0.2.weight");
  const auto* lbl2_b = store.find(up + "label_emb.0.2.bias");

  // Load primary + optional extra LoRA stores temporarily during Stage 2 weight staging (0 VRAM!).
  std::vector<std::unique_ptr<formats::ModelTensorStore>> extra_lora_stores;
  LoraStoreList active_loras;
  LoraStoreList no_loras;
  if (lora_store != nullptr && std::fabs(req.lora_strength) > 1e-5f) {
    active_loras.push_back({lora_store, req.lora_strength});
  }
  for (const auto& spec : req.extra_loras) {
    if (spec.path.empty() || spec.path == req.lora_path || std::fabs(spec.strength) <= 1e-5f) {
      continue;
    }
    auto es = std::make_unique<formats::ModelTensorStore>();
    es->add_file(spec.path);
    active_loras.push_back({es.get(), spec.strength});
    extra_lora_stores.push_back(std::move(es));
  }

  // Discover all UNet input_blocks, middle_block, and output_blocks dynamically!
  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  std::vector<UnetBlockMeta> metas;
  int adapted_layers = 0;

  auto populate_res_and_tf = [&](const std::string& res_p, const std::string& tf_p,
                                 UnetBlockMeta& m, std::vector<cuda::StreamTensorDesc>& descs) {
    const auto* r_in_nw = store.find(res_p + ".in_layers.0.weight");
    const auto* r_in_cw = store.find(res_p + ".in_layers.2.weight");
    if (r_in_nw != nullptr && r_in_cw != nullptr) {
      m.has_resblock = true;
      m.res_out_ch = static_cast<int>(r_in_cw->shape[0]);
      m.res_in_ch = static_cast<int>(r_in_cw->shape[1]);
      descs.push_back(MakeUnetDesc("res_in_nw", r_in_nw, store, no_loras));
      descs.push_back(MakeUnetDesc("res_in_nb", store.find(res_p + ".in_layers.0.bias"), store, no_loras));
      descs.push_back(MakeUnetDesc("res_in_cw", r_in_cw, store, active_loras, &adapted_layers));
      if (const auto* b = store.find(res_p + ".in_layers.2.bias")) {
        descs.push_back(MakeUnetDesc("res_in_cb", b, store, no_loras));
      }
      descs.push_back(
          MakeUnetDesc("res_emb_w", store.find(res_p + ".emb_layers.1.weight"), store, active_loras, &adapted_layers));
      if (const auto* b = store.find(res_p + ".emb_layers.1.bias")) {
        descs.push_back(MakeUnetDesc("res_emb_b", b, store, no_loras));
      }
      descs.push_back(MakeUnetDesc("res_out_nw", store.find(res_p + ".out_layers.0.weight"), store, no_loras));
      descs.push_back(MakeUnetDesc("res_out_nb", store.find(res_p + ".out_layers.0.bias"), store, no_loras));
      descs.push_back(
          MakeUnetDesc("res_out_cw", store.find(res_p + ".out_layers.3.weight"), store, active_loras, &adapted_layers));
      if (const auto* b = store.find(res_p + ".out_layers.3.bias")) {
        descs.push_back(MakeUnetDesc("res_out_cb", b, store, no_loras));
      }
      if (const auto* sk = store.find(res_p + ".skip_connection.weight")) {
        m.has_skip_conv = true;
        descs.push_back(MakeUnetDesc("res_skip_w", sk, store, active_loras, &adapted_layers));
        if (const auto* b = store.find(res_p + ".skip_connection.bias")) {
          descs.push_back(MakeUnetDesc("res_skip_b", b, store, no_loras));
        }
      }
    }

    if (!tf_p.empty()) {
      const auto* tf_nw = store.find(tf_p + ".norm.weight");
      const auto* tf_pin_w = store.find(tf_p + ".proj_in.weight");
      if (tf_nw != nullptr && tf_pin_w != nullptr) {
        m.has_transformer = true;
        m.tf_channels = static_cast<int>(tf_pin_w->shape[0]);
        descs.push_back(MakeUnetDesc("tf_nw", tf_nw, store, no_loras));
        descs.push_back(MakeUnetDesc("tf_nb", store.find(tf_p + ".norm.bias"), store, no_loras));
        descs.push_back(MakeUnetDesc("tf_pin_w", tf_pin_w, store, active_loras));
        if (const auto* b = store.find(tf_p + ".proj_in.bias")) {
          descs.push_back(MakeUnetDesc("tf_pin_b", b, store, no_loras));
        }
        descs.push_back(
            MakeUnetDesc("tf_pout_w", store.find(tf_p + ".proj_out.weight"), store, active_loras));
        if (const auto* b = store.find(tf_p + ".proj_out.bias")) {
          descs.push_back(MakeUnetDesc("tf_pout_b", b, store, no_loras));
        }

        int d = 0;
        while (true) {
          const std::string dp = tf_p + ".transformer_blocks." + std::to_string(d);
          const auto* q1 = store.find(dp + ".attn1.to_q.weight");
          if (q1 == nullptr) break;
          const std::string ks = std::to_string(d);
          descs.push_back(MakeUnetDesc("t" + ks + "_n1w", store.find(dp + ".norm1.weight"), store, no_loras));
          descs.push_back(MakeUnetDesc("t" + ks + "_n1b", store.find(dp + ".norm1.bias"), store, no_loras));
          descs.push_back(MakeUnetDesc("t" + ks + "_a1q", q1, store, active_loras));
          descs.push_back(
              MakeUnetDesc("t" + ks + "_a1k", store.find(dp + ".attn1.to_k.weight"), store, active_loras));
          descs.push_back(
              MakeUnetDesc("t" + ks + "_a1v", store.find(dp + ".attn1.to_v.weight"), store, active_loras));
          descs.push_back(MakeUnetDesc("t" + ks + "_a1ow",
                                       store.find(dp + ".attn1.to_out.0.weight"), store,
                                       active_loras));
          if (const auto* b = store.find(dp + ".attn1.to_out.0.bias")) {
            descs.push_back(MakeUnetDesc("t" + ks + "_a1ob", b, store, no_loras));
          }

          descs.push_back(MakeUnetDesc("t" + ks + "_n2w", store.find(dp + ".norm2.weight"), store, no_loras));
          descs.push_back(MakeUnetDesc("t" + ks + "_n2b", store.find(dp + ".norm2.bias"), store, no_loras));
          descs.push_back(
              MakeUnetDesc("t" + ks + "_a2q", store.find(dp + ".attn2.to_q.weight"), store, active_loras));
          descs.push_back(
              MakeUnetDesc("t" + ks + "_a2k", store.find(dp + ".attn2.to_k.weight"), store, active_loras));
          descs.push_back(
              MakeUnetDesc("t" + ks + "_a2v", store.find(dp + ".attn2.to_v.weight"), store, active_loras));
          descs.push_back(MakeUnetDesc("t" + ks + "_a2ow",
                                       store.find(dp + ".attn2.to_out.0.weight"), store,
                                       active_loras));
          if (const auto* b = store.find(dp + ".attn2.to_out.0.bias")) {
            descs.push_back(MakeUnetDesc("t" + ks + "_a2ob", b, store, no_loras));
          }

          descs.push_back(MakeUnetDesc("t" + ks + "_n3w", store.find(dp + ".norm3.weight"), store, no_loras));
          descs.push_back(MakeUnetDesc("t" + ks + "_n3b", store.find(dp + ".norm3.bias"), store, no_loras));
          const auto* ff0w = store.find(dp + ".ff.net.0.proj.weight");
          if (ff0w != nullptr) {
            m.tf_ff_dim = static_cast<int>(ff0w->shape[0]) / 2;
            descs.push_back(MakeUnetDesc("t" + ks + "_ff0w", ff0w, store, active_loras));
          }
          if (const auto* b = store.find(dp + ".ff.net.0.proj.bias")) {
            descs.push_back(MakeUnetDesc("t" + ks + "_ff0b", b, store, no_loras));
          }
          descs.push_back(MakeUnetDesc("t" + ks + "_ff2w", store.find(dp + ".ff.net.2.weight"),
                                       store, active_loras));
          if (const auto* b = store.find(dp + ".ff.net.2.bias")) {
            descs.push_back(MakeUnetDesc("t" + ks + "_ff2b", b, store, no_loras));
          }
          ++d;
        }
        m.tf_depth = d;
        if (arch_ == formats::ModelArch::SDXL) {
          m.tf_head_dim = 64;
          m.tf_heads = m.tf_channels / 64;
        } else {
          m.tf_heads = 8;
          m.tf_head_dim = m.tf_channels / 8;
        }
      }
    }
  };

  int num_input_blocks = 0;
  for (int i = 0; i < 16; ++i) {
    const std::string ip = up + "input_blocks." + std::to_string(i);
    if (i == 0) {
      const auto* c0w = store.find(ip + ".0.weight");
      if (c0w == nullptr) break;
      UnetBlockMeta m;
      m.name = "in_0";
      m.is_input_conv0 = true;
      m.res_in_ch = static_cast<int>(c0w->shape[1]);
      m.res_out_ch = static_cast<int>(c0w->shape[0]);
      std::vector<cuda::StreamTensorDesc> descs;
      descs.push_back(MakeUnetDesc("conv0_w", c0w, store, active_loras));
      if (const auto* b = store.find(ip + ".0.bias")) {
        descs.push_back(MakeUnetDesc("conv0_b", b, store, no_loras));
      }
      streamer.add_block(m.name, descs);
      metas.push_back(m);
      ++num_input_blocks;
      continue;
    }

    const auto* ds_w = store.find_any({ip + ".0.op.weight", ip + ".0.weight"});
    if (store.find(ip + ".0.in_layers.0.weight") == nullptr && ds_w != nullptr &&
        ds_w->shape.size() == 4) {
      UnetBlockMeta m;
      m.name = "in_" + std::to_string(i);
      m.has_downsample = true;
      m.res_in_ch = static_cast<int>(ds_w->shape[1]);
      m.res_out_ch = static_cast<int>(ds_w->shape[0]);
      std::vector<cuda::StreamTensorDesc> descs;
      descs.push_back(MakeUnetDesc("ds_w", ds_w, store, active_loras));
      if (const auto* b = store.find_any({ip + ".0.op.bias", ip + ".0.bias"})) {
        descs.push_back(MakeUnetDesc("ds_b", b, store, no_loras));
      }
      streamer.add_block(m.name, descs);
      metas.push_back(m);
      ++num_input_blocks;
      continue;
    }

    if (store.find(ip + ".0.in_layers.0.weight") == nullptr) break;
    UnetBlockMeta m;
    m.name = "in_" + std::to_string(i);
    std::vector<cuda::StreamTensorDesc> descs;
    populate_res_and_tf(ip + ".0", ip + ".1", m, descs);
    streamer.add_block(m.name, descs);
    metas.push_back(m);
    ++num_input_blocks;
  }

  // Middle block
  {
    UnetBlockMeta m0;
    m0.name = "mid_0";
    m0.is_middle = true;
    std::vector<cuda::StreamTensorDesc> d0;
    populate_res_and_tf(up + "middle_block.0", up + "middle_block.1", m0, d0);
    streamer.add_block(m0.name, d0);
    metas.push_back(m0);

    UnetBlockMeta m2;
    m2.name = "mid_2";
    m2.is_middle = true;
    std::vector<cuda::StreamTensorDesc> d2;
    populate_res_and_tf(up + "middle_block.2", "", m2, d2);
    streamer.add_block(m2.name, d2);
    metas.push_back(m2);
  }

  // Output blocks 0 .. num_input_blocks - 1
  for (int i = 0; i < num_input_blocks; ++i) {
    const std::string op = up + "output_blocks." + std::to_string(i);
    if (store.find(op + ".0.in_layers.0.weight") == nullptr) break;
    UnetBlockMeta m;
    m.name = "out_" + std::to_string(i);
    m.concat_skip_idx = (num_input_blocks - 1) - i;
    std::vector<cuda::StreamTensorDesc> descs;
    populate_res_and_tf(op + ".0", op + ".1", m, descs);

    const auto* uw = store.find_any({op + ".2.conv.weight", op + ".1.conv.weight"});
    const auto* ub = store.find_any({op + ".2.conv.bias", op + ".1.conv.bias"});
    if (uw != nullptr && uw->shape.size() == 4) {
      m.has_upsample = true;
      descs.push_back(MakeUnetDesc("us_w", uw, store, active_loras));
      if (ub) descs.push_back(MakeUnetDesc("us_b", ub, store, no_loras));
    }
    streamer.add_block(m.name, descs);
    metas.push_back(m);
  }

  // Upload tiny persistent UNet head/tail tensors (time_embed, label_emb, out norm/conv < 8 MB)
  auto upload_raw = [&](const formats::TensorInfo* ti) -> void* {
    if (!ti) return nullptr;
    void* h = pinned_.alloc(ti->byte_size, 64, true);
    std::memcpy(h, ti->data, ti->byte_size);
    void* d = vram_.alloc(ti->byte_size, 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d, h, ti->byte_size, cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
    return d;
  };
  auto upload_f32_vec = [&](const formats::TensorInfo* ti) -> float* {
    if (!ti) return nullptr;
    void* raw = upload_raw(ti);
    if (ti->dtype == formats::WeightDType::F32) return static_cast<float*>(raw);
    float* f = vram_.alloc_typed<float>(static_cast<size_t>(ti->numel()), 256);
    cuda::launch_dequantize_to_fp32(raw, ti->dtype, f, ti->numel(), ctx_.stream_compute());
    return f;
  };

  void* d_temb0_w = upload_raw(t_emb0_w);
  void* d_temb0_b = upload_raw(t_emb0_b);
  void* d_temb2_w = upload_raw(t_emb2_w);
  void* d_temb2_b = upload_raw(t_emb2_b);
  void* d_lbl0_w = upload_raw(lbl0_w);
  void* d_lbl0_b = upload_raw(lbl0_b);
  void* d_lbl2_w = upload_raw(lbl2_w);
  void* d_lbl2_b = upload_raw(lbl2_b);

  const auto* out_nw_ti = store.find(up + "out.0.weight");
  const auto* out_nb_ti = store.find(up + "out.0.bias");
  const auto* out_cw_ti = store.find(up + "out.2.weight");
  const auto* out_cb_ti = store.find(up + "out.2.bias");
  float* d_out_nw = upload_f32_vec(out_nw_ti);
  float* d_out_nb = upload_f32_vec(out_nb_ti);
  void* d_out_cw = upload_raw(out_cw_ti);
  void* d_out_cb = upload_raw(out_cb_ti);
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  const bool do_cfg = (req.cfg_scale > 1.001f);
  const int B = do_cfg ? 2 : 1;
  const int seq_ctx = cond.seq_len;
  const int ctx_dim = cond.context_dim;

  // Simulate exact UNet activation sizes across all blocks so we can pre-allocate static
  // scratchpads once (zero allocs per step -> enables CUDA Graph step replay!).
  size_t max_q_elems = 1;
  size_t max_kv_elems = 1;
  size_t max_ff2_elems = 1;
  size_t max_ff1_elems = 1;
  size_t max_cat_elems = static_cast<size_t>(B) * 960 * lat_h * lat_w;
  int max_res_out_ch = 320;
  std::vector<size_t> skip_elems_per_in(static_cast<size_t>(num_input_blocks), 0);
  {
    int sc = lat_c, sh = lat_h, sw = lat_w;
    for (size_t bi = 0; bi < metas.size(); ++bi) {
      const auto& m = metas[bi];
      if (m.concat_skip_idx >= 0) {
        sc += metas[m.concat_skip_idx].res_out_ch;
        max_cat_elems = std::max(max_cat_elems, static_cast<size_t>(B) * sc * sh * sw);
      }
      if (m.is_input_conv0 || m.has_downsample) {
        if (m.has_downsample) {
          sh /= 2;
          sw /= 2;
        }
        sc = m.res_out_ch;
      } else {
        if (m.has_resblock) {
          sc = m.res_out_ch;
          max_res_out_ch = std::max(max_res_out_ch, sc);
        }
        if (m.has_transformer && m.tf_depth > 0) {
          const size_t s = static_cast<size_t>(sh) * sw;
          const size_t c = static_cast<size_t>(m.tf_channels);
          const size_t bt = static_cast<size_t>(B) * s;
          max_q_elems = std::max(max_q_elems, bt * c);
          max_kv_elems = std::max(max_kv_elems, std::max(bt, static_cast<size_t>(B) * seq_ctx) * c);
          max_ff2_elems = std::max(max_ff2_elems, bt * static_cast<size_t>(m.tf_ff_dim) * 2);
          max_ff1_elems = std::max(max_ff1_elems, bt * static_cast<size_t>(m.tf_ff_dim));
        }
        if (m.has_upsample) {
          sh *= 2;
          sw *= 2;
        }
      }
      if (bi < static_cast<size_t>(num_input_blocks)) {
        skip_elems_per_in[bi] = static_cast<size_t>(B) * sc * sh * sw;
      }
    }
  }

  size_t total_skip_bytes = 0;
  for (size_t e : skip_elems_per_in) total_skip_bytes += ((e * sizeof(__half) + 255) & ~255ULL);
  const size_t base_hw = static_cast<size_t>(lat_h * lat_w);
  const size_t fixed_ws_bytes =
      total_skip_bytes +
      (max_cat_elems * 2 + static_cast<size_t>(B) * 640 * base_hw * 3 + max_q_elems +
       max_kv_elems * 2 + max_ff2_elems + max_ff1_elems) *
          sizeof(__half) +
      16ULL * 1024ULL * 1024ULL;
  const size_t workspace_reserve = std::max<size_t>(180ULL * 1024ULL * 1024ULL, fixed_ws_bytes);

  std::string cache_key;
  if (!req.model_path.empty() && fs::exists(req.model_path)) {
    std::error_code ec;
    const auto fsz = fs::file_size(req.model_path, ec);
    cache_key = req.model_path + "|" + std::to_string(fsz);
  }
  streamer.prepare(workspace_reserve, req.force_ping_pong, req.quant_mode, cache_key);
  set_adapted_layers_count(adapted_layers);

  float* h_t_pin = pinned_.alloc_typed<float>(static_cast<size_t>(B), 16);
  float* h_lat_pin = pinned_.alloc_typed<float>(lat_numel, 256);

  const bool resident_graph_eligible =
      (streamer.num_streamed_blocks() == 0 && !req.force_ping_pong);

  // Upload prompt context [B, 77, context_dim] and optional SDXL ADM [B, 2816]
  __half* d_ctx = vram_.alloc_typed<__half>(static_cast<size_t>(B * seq_ctx * ctx_dim), 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_ctx, cond.cond_context_fp16.data(),
                                seq_ctx * ctx_dim * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                ctx_.stream_compute()));
  if (do_cfg) {
    BD_CUDA_CHECK(cudaMemcpyAsync(d_ctx + seq_ctx * ctx_dim, cond.uncond_context_fp16.data(),
                                  seq_ctx * ctx_dim * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
  }

  float* d_adm = nullptr;
  if (lbl0_w != nullptr && !cond.cond_pooled_fp32.empty()) {
    const int adm_dim = cond.pooled_dim;
    d_adm = vram_.alloc_typed<float>(static_cast<size_t>(B * adm_dim), 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_adm, cond.cond_pooled_fp32.data(), adm_dim * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
    if (do_cfg) {
      BD_CUDA_CHECK(cudaMemcpyAsync(d_adm + adm_dim, cond.uncond_pooled_fp32.data(),
                                    adm_dim * sizeof(float), cudaMemcpyHostToDevice,
                                    ctx_.stream_compute()));
    }
  }

  // Detect v-prediction and Zero-Terminal-SNR markers from checkpoint metadata or overrides
  const auto lower_str = [](std::string s) {
    for (size_t i = 0; i < s.size(); ++i) {
      s[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return s;
  };
  const std::string model_low = lower_str(req.model_path);
  const bool meta_vpred =
      (store.find("v_pred") != nullptr || store.find("model_sampling.v_pred") != nullptr ||
       model_low.find("vpred") != std::string::npos ||
       model_low.find("v-pred") != std::string::npos ||
       model_low.find("v_pred") != std::string::npos);
  const bool meta_ztsnr =
      (store.find("ztsnr") != nullptr ||
       model_low.find("ztsnr") != std::string::npos ||
       (meta_vpred && model_low.find("noob") != std::string::npos));
  const bool use_v_pred =
      (req.prediction_type == PredictionType::V_PRED) ? true
      : (req.prediction_type == PredictionType::EPS)  ? false
                                                      : meta_vpred;
  const bool use_ztsnr =
      (req.zero_terminal_snr == 1) ? true
      : (req.zero_terminal_snr == 0) ? false
                                     : meta_ztsnr;

  // Build noise schedule
  std::vector<float> sigmas;
  std::vector<float> explicit_timesteps;
  if (use_ztsnr) {
    sigmas = build_ztsnr_sigmas(req.steps, explicit_timesteps);
  } else if (req.sampler == SamplerType::DPMPP_2M_KARRAS ||
             req.sampler == SamplerType::DPMPP_2M_SDE ||
             req.sampler == SamplerType::UNIPC) {
    sigmas = build_karras_sigmas(req.steps);
  } else {
    sigmas = build_linear_quad_sigmas(req.steps, explicit_timesteps);
  }

  // Handle img2img / Inpainting start step & initial noise blend
  int start_step = 0;
  const bool has_init_lat = (cond.init_latents_fp32.size() == lat_numel);
  if (has_init_lat) {
    float eff_den = std::clamp(req.denoise_strength, 0.02f, 1.0f);
    start_step = std::clamp(
        static_cast<int>(std::floor((1.0f - eff_den) * static_cast<float>(req.steps))), 0,
        std::max(0, req.steps - 1));
  }

  std::vector<float> init_noise(lat_numel);
  fill_deterministic_randn(init_noise, req.seed);
  const float s_start = sigmas[start_step];
  const bool has_rna_map = (has_init_lat && req.rna_noise_scale_map.size() == static_cast<size_t>(lat_h * lat_w));
  const int lat_hw_rna = lat_h * lat_w;
  std::vector<float> init_x(lat_numel);
  for (size_t i = 0; i < lat_numel; ++i) {
    const float rna_s = has_rna_map ? req.rna_noise_scale_map[i % static_cast<size_t>(lat_hw_rna)] : 1.0f;
    init_x[i] = (has_init_lat ? cond.init_latents_fp32[i] : 0.0f) + init_noise[i] * rna_s * s_start;
  }

  float* d_x_lat = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_eps = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_denoised = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_old_denoised = vram_.alloc_typed<float>(lat_numel, 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_x_lat, init_x.data(), lat_numel * sizeof(float),
                                cudaMemcpyHostToDevice, ctx_.stream_compute()));

  // Optional inpainting mask resized to [lat_h, lat_w] + clean init_latents on GPU
  const bool has_inpaint_mask =
      (has_init_lat && !req.mask_luma8.empty() && req.mask_w > 0 && req.mask_h > 0);
  std::vector<float> host_lat_mask;
  if (has_inpaint_mask) {
    host_lat_mask.resize(static_cast<size_t>(lat_h * lat_w));
    for (int ly = 0; ly < lat_h; ++ly) {
      for (int lx = 0; lx < lat_w; ++lx) {
        int sy = std::min(req.mask_h - 1, (ly * req.mask_h) / lat_h);
        int sx = std::min(req.mask_w - 1, (lx * req.mask_w) / lat_w);
        host_lat_mask[ly * lat_w + lx] = static_cast<float>(req.mask_luma8[sy * req.mask_w + sx]) / 255.0f;
      }
    }
  }

  TeaCache teacache(req.teacache_thresh);
  teacache.configure(req.enable_teacache, req.teacache_thresh);
  teacache.reset(req.steps, lat_numel, vram_);

  // Pre-allocate ALL UNet forward buffers once before the step loop (zero alloc inside steps!)
  __half* d_temb_silu_f16 =
      vram_.alloc_typed<__half>(static_cast<size_t>(B * time_emb_dim), 256);
  float* d_temb_silu = vram_.alloc_typed<float>(static_cast<size_t>(B * time_emb_dim), 256);
  float* d_x_scaled = vram_.alloc_typed<float>(lat_numel * B, 256);
  __half* d_cur_in = vram_.alloc_typed<__half>(lat_numel * B, 256);
  __half* d_out_h = vram_.alloc_typed<__half>(lat_numel * B, 256);
  float* d_out_f32 = vram_.alloc_typed<float>(lat_numel * B, 256);

  __half* ws_cat = vram_.alloc_typed<__half>(max_cat_elems, 256);
  __half* ws_a = vram_.alloc_typed<__half>(max_cat_elems, 256);
  __half* ws_b = vram_.alloc_typed<__half>(static_cast<size_t>(B) * 640 * base_hw, 256);
  __half* ws_c = vram_.alloc_typed<__half>(static_cast<size_t>(B) * 640 * base_hw, 256);
  __half* ws_d = vram_.alloc_typed<__half>(static_cast<size_t>(B) * 640 * base_hw, 256);
  __half* d_emb_proj = vram_.alloc_typed<__half>(static_cast<size_t>(B * max_res_out_ch), 256);
  __half* q_buf = vram_.alloc_typed<__half>(max_q_elems, 256);
  __half* k_buf = vram_.alloc_typed<__half>(max_kv_elems, 256);
  __half* v_buf = vram_.alloc_typed<__half>(max_kv_elems, 256);
  __half* ff2_buf = vram_.alloc_typed<__half>(max_ff2_elems, 256);
  __half* ff1_buf = vram_.alloc_typed<__half>(max_ff1_elems, 256);
  float* d_norm_w = vram_.alloc_typed<float>(4096, 256);
  float* d_norm_b = vram_.alloc_typed<float>(4096, 256);

  std::vector<__half*> skip_ptrs(static_cast<size_t>(num_input_blocks), nullptr);
  for (int i = 0; i < num_input_blocks; ++i) {
    skip_ptrs[i] = vram_.alloc_typed<__half>(std::max<size_t>(1, skip_elems_per_in[i]), 256);
  }

  CudaGraphGuard unet_graph;

  const size_t step_scratch_mark = vram_.mark();
  float prev_sigma = -1.0f;

  for (int step = start_step; step < req.steps; ++step) {
    if (core::LifecycleManager::instance().is_abort_requested()) {
      break;
    }
    const auto t_step0 = std::chrono::steady_clock::now();
    vram_.rollback(step_scratch_mark);

    const float sigma = sigmas[step];
    const float raw_sigma_next = sigmas[step + 1];
    const float step_frac = static_cast<float>(step - start_step) /
                            static_cast<float>(std::max(1, req.steps - start_step));
    const float sigma_next = (raw_sigma_next > 0.0f && req.detail_daemon_amount > 1e-4f)
                                 ? apply_detail_daemon_sigma(raw_sigma_next, step_frac,
                                                             req.detail_daemon_amount,
                                                             req.detail_daemon_start,
                                                             req.detail_daemon_end)
                                 : raw_sigma_next;
    const float c_in = 1.0f / std::sqrt(sigma * sigma + 1.0f);
    const float t_val = (!explicit_timesteps.empty()) ? explicit_timesteps[step]
                                                      : sigma_to_ddpm_timestep(sigma);
    const bool use_cfg_zero =
        do_cfg && req.cfg_zero_last_steps && (step >= (req.steps * 3) / 4);
    const int cur_B = use_cfg_zero ? 1 : B;

    // Compute timestep (+ ADM) embedding [cur_B, time_emb_dim]
    float* d_t_in = vram_.alloc_typed<float>(static_cast<size_t>(cur_B), 256);
    for (int bi = 0; bi < cur_B; ++bi) h_t_pin[bi] = t_val;
    BD_CUDA_CHECK(cudaMemcpyAsync(d_t_in, h_t_pin, cur_B * sizeof(float), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
    float* d_t_sin = vram_.alloc_typed<float>(static_cast<size_t>(cur_B * model_ch), 256);
    float* d_temb = vram_.alloc_typed<float>(static_cast<size_t>(cur_B * time_emb_dim), 256);
    cuda::launch_timestep_embedding_f32(d_t_in, d_t_sin, cur_B, model_ch, 10000.0f,
                                        ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f32(
        d_t_sin, d_temb0_w, t_emb0_w->dtype, d_temb0_b,
        t_emb0_b ? t_emb0_b->dtype : formats::WeightDType::F32, d_temb, cur_B, time_emb_dim,
        model_ch, ctx_.stream_compute(), cuda::GemmActivation::SILU);
    float* d_temb_final = vram_.alloc_typed<float>(static_cast<size_t>(cur_B * time_emb_dim), 256);
    cuda::launch_fused_quant_gemm_f32(
        d_temb, d_temb2_w, t_emb2_w->dtype, d_temb2_b,
        t_emb2_b ? t_emb2_b->dtype : formats::WeightDType::F32, d_temb_final, cur_B, time_emb_dim,
        time_emb_dim, ctx_.stream_compute());

    if (d_adm != nullptr && d_lbl0_w != nullptr && d_lbl2_w != nullptr) {
      float* d_l_mid = vram_.alloc_typed<float>(static_cast<size_t>(cur_B * time_emb_dim), 256);
      cuda::launch_fused_quant_gemm_f32(
          d_adm, d_lbl0_w, lbl0_w->dtype, d_lbl0_b,
          lbl0_b ? lbl0_b->dtype : formats::WeightDType::F32, d_l_mid, cur_B, time_emb_dim,
          cond.pooled_dim, ctx_.stream_compute(), cuda::GemmActivation::SILU);
      float* d_l_out = vram_.alloc_typed<float>(static_cast<size_t>(cur_B * time_emb_dim), 256);
      cuda::launch_fused_quant_gemm_f32(
          d_l_mid, d_lbl2_w, lbl2_w->dtype, d_lbl2_b,
          lbl2_b ? lbl2_b->dtype : formats::WeightDType::F32, d_l_out, cur_B, time_emb_dim,
          time_emb_dim, ctx_.stream_compute());
      cuda::launch_residual_add_f32(d_temb_final, d_l_out, d_temb_final, cur_B * time_emb_dim,
                                    ctx_.stream_compute());
    }

    // Check TeaCache adaptive step skipping (note: disable skip on cfg_zero transition step)
    const bool skipped = !use_cfg_zero &&
        teacache.should_skip_step(step, d_temb_final, time_emb_dim, ctx_.stream_compute());

    if (skipped) {
      teacache.apply_cached_output(d_eps, lat_numel, ctx_.stream_compute());
    } else {
      cuda::launch_silu_f32(d_temb_final, d_temb_silu, cur_B * time_emb_dim, ctx_.stream_compute());
      cuda::launch_fp32_to_fp16(d_temb_silu, d_temb_silu_f16, cur_B * time_emb_dim,
                                ctx_.stream_compute());

      // Scale input latent by c_in and replicate for [cond, uncond] cur_B batch
      cuda::launch_axpby_f32(c_in, d_x_lat, 0.0f, d_x_lat, d_x_scaled, lat_numel,
                             ctx_.stream_compute());
      if (cur_B == 2) {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_x_scaled + lat_numel, d_x_scaled, lat_numel * sizeof(float),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      }
      cuda::launch_fp32_to_fp16(d_x_scaled, d_cur_in, lat_numel * cur_B, ctx_.stream_compute());

      auto run_unet_forward = [&](int run_B) {
        __half* d_cur = d_cur_in;
        int cur_c = lat_c;
        int cur_h = lat_h;
        int cur_w = lat_w;

        struct SkipSlot {
          __half* ptr = nullptr;
          int c = 0, h = 0, w = 0;
        };
        std::vector<SkipSlot> skips(static_cast<size_t>(num_input_blocks));

        for (size_t bi = 0; bi < metas.size(); ++bi) {
          const auto& m = metas[bi];
          auto view = streamer.acquire_block(bi);

          if (m.concat_skip_idx >= 0) {
            const auto& sk = skips[m.concat_skip_idx];
            cuda::launch_concat_channels_nchw_f16(d_cur, cur_c, sk.ptr, sk.c, ws_cat, run_B,
                                                  cur_h * cur_w, ctx_.stream_compute());
            cur_c += sk.c;
            d_cur = ws_cat;
          }

          if (m.is_input_conv0) {
            __half* out0 = skip_ptrs[0];
            const auto* cw_d = view.desc("conv0_w");
            const auto* b_d = view.desc("conv0_b");
            cuda::launch_conv2d_nchw_f16(
                d_cur, view.ptr("conv0_w"), cw_d->dtype, view.ptr("conv0_b"),
                b_d ? b_d->dtype : formats::WeightDType::F32, out0, run_B, cur_c, cur_h, cur_w,
                m.res_out_ch, 3, 3, 1, 1, ctx_.stream_compute(), ScaleOf(cw_d));
            cur_c = m.res_out_ch;
            d_cur = out0;
            skips[0] = {d_cur, cur_c, cur_h, cur_w};
            streamer.release_block(bi);
            continue;
          }

          if (m.has_downsample) {
            const int nh = cur_h / 2;
            const int nw = cur_w / 2;
            __half* ds_out = (bi < static_cast<size_t>(num_input_blocks)) ? skip_ptrs[bi] : ws_d;
            const auto* dw_d = view.desc("ds_w");
            const auto* b_d = view.desc("ds_b");
            cuda::launch_conv2d_nchw_f16(
                d_cur, view.ptr("ds_w"), dw_d->dtype, view.ptr("ds_b"),
                b_d ? b_d->dtype : formats::WeightDType::F32, ds_out, run_B, cur_c, cur_h, cur_w,
                m.res_out_ch, 3, 3, 2, 1, ctx_.stream_compute(), ScaleOf(dw_d));
            cur_c = m.res_out_ch;
            cur_h = nh;
            cur_w = nw;
            d_cur = ds_out;
            if (bi < static_cast<size_t>(num_input_blocks)) {
              skips[bi] = {d_cur, cur_c, cur_h, cur_w};
            }
            streamer.release_block(bi);
            continue;
          }

          // ResBlock execution
          if (m.has_resblock) {
            const int HxW = cur_h * cur_w;
            cuda::launch_dequantize_to_fp32(view.ptr("res_in_nw"), view.desc("res_in_nw")->dtype,
                                            d_norm_w, m.res_in_ch, ctx_.stream_compute());
            cuda::launch_dequantize_to_fp32(view.ptr("res_in_nb"), view.desc("res_in_nb")->dtype,
                                            d_norm_b, m.res_in_ch, ctx_.stream_compute());
            cuda::launch_fused_groupnorm_silu_f16(d_cur, d_norm_w, d_norm_b, ws_a, run_B, m.res_in_ch,
                                                  HxW, 32, 1e-5f, true, ctx_.stream_compute());

            const auto* icw_d = view.desc("res_in_cw");
            const auto* icb = view.desc("res_in_cb");
            cuda::launch_conv2d_nchw_f16(
                ws_a, view.ptr("res_in_cw"), icw_d->dtype, view.ptr("res_in_cb"),
                icb ? icb->dtype : formats::WeightDType::F32, ws_b, run_B, m.res_in_ch, cur_h,
                cur_w, m.res_out_ch, 3, 3, 1, 1, ctx_.stream_compute(), ScaleOf(icw_d));

            // Add projected timestep embedding [run_B, res_out_ch]
            const auto* ew_d = view.desc("res_emb_w");
            const auto* eb = view.desc("res_emb_b");
            cuda::launch_fused_quant_gemm_f16(
                d_temb_silu_f16, view.ptr("res_emb_w"), ew_d->dtype,
                view.ptr("res_emb_b"), eb ? eb->dtype : formats::WeightDType::F32, d_emb_proj,
                run_B, m.res_out_ch, time_emb_dim, ctx_.stream_compute(),
                cuda::GemmActivation::NONE, false, ScaleOf(ew_d));
            cuda::launch_add_channel_emb_nchw_f16(ws_b, d_emb_proj, run_B, m.res_out_ch, HxW,
                                                  ctx_.stream_compute());

            cuda::launch_dequantize_to_fp32(view.ptr("res_out_nw"), view.desc("res_out_nw")->dtype,
                                            d_norm_w, m.res_out_ch, ctx_.stream_compute());
            cuda::launch_dequantize_to_fp32(view.ptr("res_out_nb"), view.desc("res_out_nb")->dtype,
                                            d_norm_b, m.res_out_ch, ctx_.stream_compute());
            cuda::launch_fused_groupnorm_silu_f16(ws_b, d_norm_w, d_norm_b, ws_a, run_B, m.res_out_ch,
                                                  HxW, 32, 1e-5f, true, ctx_.stream_compute());

            const auto* ocw_d = view.desc("res_out_cw");
            const auto* ocb = view.desc("res_out_cb");
            cuda::launch_conv2d_nchw_f16(
                ws_a, view.ptr("res_out_cw"), ocw_d->dtype, view.ptr("res_out_cb"),
                ocb ? ocb->dtype : formats::WeightDType::F32, ws_b, run_B, m.res_out_ch, cur_h,
                cur_w, m.res_out_ch, 3, 3, 1, 1, ctx_.stream_compute(), ScaleOf(ocw_d));

            __half* res_out =
                (bi < static_cast<size_t>(num_input_blocks)) ? skip_ptrs[bi] : ws_d;

            if (m.has_skip_conv) {
              const auto* skw_d = view.desc("res_skip_w");
              const auto* skb = view.desc("res_skip_b");
              cuda::launch_conv2d_nchw_f16(
                  d_cur, view.ptr("res_skip_w"), skw_d->dtype,
                  view.ptr("res_skip_b"), skb ? skb->dtype : formats::WeightDType::F32, ws_a, run_B,
                  m.res_in_ch, cur_h, cur_w, m.res_out_ch, 1, 1, 1, 0, ctx_.stream_compute(),
                  ScaleOf(skw_d));
              cuda::launch_residual_add_f16(ws_a, ws_b, res_out,
                                            static_cast<int64_t>(run_B) * m.res_out_ch * HxW,
                                            ctx_.stream_compute());
            } else {
              cuda::launch_residual_add_f16(d_cur, ws_b, res_out,
                                            static_cast<int64_t>(run_B) * m.res_out_ch * HxW,
                                            ctx_.stream_compute());
            }
            d_cur = res_out;
            cur_c = m.res_out_ch;
          }

          // SpatialTransformer execution (Self-Attention + Cross-Attention + GEGLU FFN)
          if (m.has_transformer && m.tf_depth > 0) {
            const int S = cur_h * cur_w;
            const int C = m.tf_channels;
            const int BT = run_B * S;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.tf_head_dim));

            cuda::launch_dequantize_to_fp32(view.ptr("tf_nw"), view.desc("tf_nw")->dtype, d_norm_w, C,
                                            ctx_.stream_compute());
            cuda::launch_dequantize_to_fp32(view.ptr("tf_nb"), view.desc("tf_nb")->dtype, d_norm_b, C,
                                            ctx_.stream_compute());
            cuda::launch_fused_groupnorm_silu_f16(d_cur, d_norm_w, d_norm_b, ws_a, run_B, C, S, 32,
                                                  1e-6f, false, ctx_.stream_compute());
            cuda::launch_nchw_to_blc_f16(ws_a, ws_b, run_B, C, S, ctx_.stream_compute());

            const auto* pinw_d = view.desc("tf_pin_w");
            const auto* pinb = view.desc("tf_pin_b");
            cuda::launch_fused_quant_gemm_f16(
                ws_b, view.ptr("tf_pin_w"), pinw_d->dtype, view.ptr("tf_pin_b"),
                pinb ? pinb->dtype : formats::WeightDType::F32, ws_a, BT, C, C,
                ctx_.stream_compute(), cuda::GemmActivation::NONE, false, ScaleOf(pinw_d));

            for (int d = 0; d < m.tf_depth; ++d) {
              const std::string ks = std::to_string(d);
              // 1. Self-Attention
              cuda::launch_dequantize_to_fp32(view.ptr("t" + ks + "_n1w"),
                                              view.desc("t" + ks + "_n1w")->dtype, d_norm_w, C,
                                              ctx_.stream_compute());
              cuda::launch_dequantize_to_fp32(view.ptr("t" + ks + "_n1b"),
                                              view.desc("t" + ks + "_n1b")->dtype, d_norm_b, C,
                                              ctx_.stream_compute());
              cuda::launch_fused_layernorm_adaln_f16(ws_a, d_norm_w, d_norm_b, nullptr, nullptr, ws_b,
                                                     run_B, S, C, 1e-5f, ctx_.stream_compute());

              const auto* a1q = view.desc("t" + ks + "_a1q");
              const auto* a1k = view.desc("t" + ks + "_a1k");
              const auto* a1v = view.desc("t" + ks + "_a1v");
              cuda::launch_fused_quant_gemm_f16(
                  ws_b, view.ptr("t" + ks + "_a1q"), a1q->dtype, nullptr,
                  formats::WeightDType::F32, q_buf, BT, C, C, ctx_.stream_compute(),
                  cuda::GemmActivation::NONE, false, ScaleOf(a1q));
              cuda::launch_fused_quant_gemm_f16(
                  ws_b, view.ptr("t" + ks + "_a1k"), a1k->dtype, nullptr,
                  formats::WeightDType::F32, k_buf, BT, C, C, ctx_.stream_compute(),
                  cuda::GemmActivation::NONE, false, ScaleOf(a1k));
              cuda::launch_fused_quant_gemm_f16(
                  ws_b, view.ptr("t" + ks + "_a1v"), a1v->dtype, nullptr,
                  formats::WeightDType::F32, v_buf, BT, C, C, ctx_.stream_compute(),
                  cuda::GemmActivation::NONE, false, ScaleOf(a1v));

              cuda::launch_flash_attention_f16(q_buf, k_buf, v_buf, ws_b, run_B, S, S, m.tf_heads,
                                               m.tf_heads, m.tf_head_dim, attn_scale, false, false,
                                               ctx_.stream_compute());

              const auto* a1ow = view.desc("t" + ks + "_a1ow");
              const auto* a1ob = view.desc("t" + ks + "_a1ob");
              cuda::launch_fused_quant_gemm_f16(
                  ws_b, view.ptr("t" + ks + "_a1ow"), a1ow->dtype,
                  view.ptr("t" + ks + "_a1ob"), a1ob ? a1ob->dtype : formats::WeightDType::F32, ws_a,
                  BT, C, C, ctx_.stream_compute(), cuda::GemmActivation::NONE, /*accumulate=*/true,
                  ScaleOf(a1ow));

              // 2. Cross-Attention with text context d_ctx [run_B, seq_ctx, ctx_dim]
              cuda::launch_dequantize_to_fp32(view.ptr("t" + ks + "_n2w"),
                                              view.desc("t" + ks + "_n2w")->dtype, d_norm_w, C,
                                              ctx_.stream_compute());
              cuda::launch_dequantize_to_fp32(view.ptr("t" + ks + "_n2b"),
                                              view.desc("t" + ks + "_n2b")->dtype, d_norm_b, C,
                                              ctx_.stream_compute());
              cuda::launch_fused_layernorm_adaln_f16(ws_a, d_norm_w, d_norm_b, nullptr, nullptr, ws_b,
                                                     run_B, S, C, 1e-5f, ctx_.stream_compute());

              const auto* a2q = view.desc("t" + ks + "_a2q");
              const auto* a2k = view.desc("t" + ks + "_a2k");
              const auto* a2v = view.desc("t" + ks + "_a2v");
              cuda::launch_fused_quant_gemm_f16(
                  ws_b, view.ptr("t" + ks + "_a2q"), a2q->dtype, nullptr,
                  formats::WeightDType::F32, q_buf, BT, C, C, ctx_.stream_compute(),
                  cuda::GemmActivation::NONE, false, ScaleOf(a2q));
              cuda::launch_fused_quant_gemm_f16(
                  d_ctx, view.ptr("t" + ks + "_a2k"), a2k->dtype, nullptr,
                  formats::WeightDType::F32, k_buf, run_B * seq_ctx, C, ctx_dim,
                  ctx_.stream_compute(), cuda::GemmActivation::NONE, false, ScaleOf(a2k));
              cuda::launch_fused_quant_gemm_f16(
                  d_ctx, view.ptr("t" + ks + "_a2v"), a2v->dtype, nullptr,
                  formats::WeightDType::F32, v_buf, run_B * seq_ctx, C, ctx_dim,
                  ctx_.stream_compute(), cuda::GemmActivation::NONE, false, ScaleOf(a2v));

              cuda::launch_flash_attention_f16(q_buf, k_buf, v_buf, ws_b, run_B, S, seq_ctx,
                                               m.tf_heads, m.tf_heads, m.tf_head_dim, attn_scale,
                                               false, false, ctx_.stream_compute());

              const auto* a2ow = view.desc("t" + ks + "_a2ow");
              const auto* a2ob = view.desc("t" + ks + "_a2ob");
              cuda::launch_fused_quant_gemm_f16(
                  ws_b, view.ptr("t" + ks + "_a2ow"), a2ow->dtype,
                  view.ptr("t" + ks + "_a2ob"), a2ob ? a2ob->dtype : formats::WeightDType::F32, ws_a,
                  BT, C, C, ctx_.stream_compute(), cuda::GemmActivation::NONE, /*accumulate=*/true,
                  ScaleOf(a2ow));

              // 3. GEGLU Feed-Forward
              cuda::launch_dequantize_to_fp32(view.ptr("t" + ks + "_n3w"),
                                              view.desc("t" + ks + "_n3w")->dtype, d_norm_w, C,
                                              ctx_.stream_compute());
              cuda::launch_dequantize_to_fp32(view.ptr("t" + ks + "_n3b"),
                                              view.desc("t" + ks + "_n3b")->dtype, d_norm_b, C,
                                              ctx_.stream_compute());
              cuda::launch_fused_layernorm_adaln_f16(ws_a, d_norm_w, d_norm_b, nullptr, nullptr, ws_b,
                                                     run_B, S, C, 1e-5f, ctx_.stream_compute());

              const auto* ff0w = view.desc("t" + ks + "_ff0w");
              const auto* ff0b = view.desc("t" + ks + "_ff0b");
              cuda::launch_fused_quant_gemm_f16(
                  ws_b, view.ptr("t" + ks + "_ff0w"), ff0w->dtype,
                  view.ptr("t" + ks + "_ff0b"), ff0b ? ff0b->dtype : formats::WeightDType::F32,
                  ff2_buf, BT, m.tf_ff_dim * 2, C, ctx_.stream_compute(),
                  cuda::GemmActivation::NONE, false, ScaleOf(ff0w));
              cuda::launch_geglu_f16(ff2_buf, ff1_buf, BT, m.tf_ff_dim, ctx_.stream_compute());

              const auto* ff2w = view.desc("t" + ks + "_ff2w");
              const auto* ff2b = view.desc("t" + ks + "_ff2b");
              cuda::launch_fused_quant_gemm_f16(
                  ff1_buf, view.ptr("t" + ks + "_ff2w"), ff2w->dtype,
                  view.ptr("t" + ks + "_ff2b"), ff2b ? ff2b->dtype : formats::WeightDType::F32, ws_a,
                  BT, C, m.tf_ff_dim, ctx_.stream_compute(), cuda::GemmActivation::NONE,
                  /*accumulate=*/true, ScaleOf(ff2w));
            }

            // proj_out + NCHW residual add onto d_cur
            const auto* poutw = view.desc("tf_pout_w");
            const auto* poutb = view.desc("tf_pout_b");
            cuda::launch_fused_quant_gemm_f16(
                ws_a, view.ptr("tf_pout_w"), poutw->dtype, view.ptr("tf_pout_b"),
                poutb ? poutb->dtype : formats::WeightDType::F32, ws_b, BT, C, C,
                ctx_.stream_compute(), cuda::GemmActivation::NONE, false, ScaleOf(poutw));
            cuda::launch_blc_to_nchw_f16(ws_b, ws_a, run_B, C, S, ctx_.stream_compute());
            cuda::launch_residual_add_f16(d_cur, ws_a, d_cur, static_cast<int64_t>(BT) * C,
                                          ctx_.stream_compute());
          }

          if (m.has_upsample) {
            cuda::launch_upsample_nearest2x_nchw_f16(d_cur, ws_a, run_B, cur_c, cur_h, cur_w,
                                                     ctx_.stream_compute());
            cur_h *= 2;
            cur_w *= 2;
            const auto* usw_d = view.desc("us_w");
            const auto* usb = view.desc("us_b");
            cuda::launch_conv2d_nchw_f16(
                ws_a, view.ptr("us_w"), usw_d->dtype, view.ptr("us_b"),
                usb ? usb->dtype : formats::WeightDType::F32, ws_c, run_B, cur_c, cur_h, cur_w,
                cur_c, 3, 3, 1, 1, ctx_.stream_compute(), ScaleOf(usw_d));
            d_cur = ws_c;
          }

          if (bi < static_cast<size_t>(num_input_blocks)) {
            skips[bi] = {d_cur, cur_c, cur_h, cur_w};
          }
          streamer.release_block(bi);
        }

        // Final UNet out: GroupNorm + SiLU + Conv3x3 -> [run_B, 4, lat_h, lat_w]
        cuda::launch_fused_groupnorm_silu_f16(d_cur, d_out_nw, d_out_nb, ws_a, run_B, cur_c,
                                              lat_h * lat_w, 32, 1e-5f, true, ctx_.stream_compute());
        cuda::launch_conv2d_nchw_f16(
            ws_a, d_out_cw, out_cw_ti->dtype, d_out_cb,
            out_cb_ti ? out_cb_ti->dtype : formats::WeightDType::F32, d_out_h, run_B, cur_c, lat_h,
            lat_w, lat_c, 3, 3, 1, 1, ctx_.stream_compute());
        cuda::launch_fp16_to_fp32(d_out_h, d_out_f32, lat_numel * run_B, ctx_.stream_compute());
      };

      if (resident_graph_eligible && cur_B == B) {
        if (unet_graph.exec == nullptr) {
          BD_CUDA_CHECK(cudaStreamBeginCapture(ctx_.stream_compute(), cudaStreamCaptureModeThreadLocal));
          run_unet_forward(cur_B);
          BD_CUDA_CHECK(cudaStreamEndCapture(ctx_.stream_compute(), &unet_graph.graph));
          BD_CUDA_CHECK(cudaGraphInstantiate(&unet_graph.exec, unet_graph.graph, nullptr, nullptr, 0));
        }
        BD_CUDA_CHECK(cudaGraphLaunch(unet_graph.exec, ctx_.stream_compute()));
      } else {
        run_unet_forward(cur_B);
      }

      if (do_cfg && !use_cfg_zero) {
        cuda::launch_cfg_combine_f32(d_out_f32, d_eps, req.cfg_scale, lat_numel,
                                     ctx_.stream_compute());
      } else {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_eps, d_out_f32, lat_numel * sizeof(float),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      }
      if (!use_cfg_zero) {
        teacache.update_cache(d_eps, lat_numel, ctx_.stream_compute());
      }
    }

    if (use_v_pred) {
      // Karras / EDM v-prediction conversion:
      //   c_skip = 1 / (sigma^2 + 1), c_out = -sigma / sqrt(sigma^2 + 1)
      //   x0_hat = c_skip * x + c_out * v_out
      //   eps_eff = (x - x0_hat) / sigma (used by Euler/Euler-a/etc.)
      const float inv_s2p1 = 1.0f / (sigma * sigma + 1.0f);
      const float c_skip = inv_s2p1;
      const float c_out = -sigma * std::sqrt(inv_s2p1);
      cuda::launch_axpby_f32(c_skip, d_x_lat, c_out, d_eps, d_denoised, lat_numel,
                             ctx_.stream_compute());
      const float inv_s = 1.0f / std::max(sigma, 1e-6f);
      cuda::launch_axpby_f32(inv_s, d_x_lat, -inv_s, d_denoised, d_eps, lat_numel,
                             ctx_.stream_compute());
    } else {
      // Standard epsilon prediction: x0_hat = x - sigma * eps
      cuda::launch_axpby_f32(1.0f, d_x_lat, -sigma, d_eps, d_denoised, lat_numel,
                             ctx_.stream_compute());
    }

    // Solver update step -> d_x_lat
    if ((req.sampler == SamplerType::DPMPP_2M_KARRAS || req.sampler == SamplerType::UNIPC) &&
        sigma_next > 0.0f) {
      const float t_cur = -std::log(sigma);
      const float t_next = -std::log(sigma_next);
      const float h = t_next - t_cur;
      if (prev_sigma < 0.0f) {
        cuda::launch_axpby_f32(sigma_next / sigma, d_x_lat, -(std::expm1(-h)), d_denoised, d_x_lat,
                               lat_numel, ctx_.stream_compute());
      } else {
        const float h_last = t_cur - (-std::log(prev_sigma));
        const float r = h_last / h;
        const float phi1 = -std::expm1(-h);
        const float w_corr = (req.sampler == SamplerType::UNIPC && h > 1e-4f)
                                 ? (1.0f / h - std::exp(-h) / phi1)
                                 : 0.5f;
        const float c1 = 1.0f + w_corr / r;
        const float c2 = -w_corr / r;
        float* d_d = vram_.alloc_typed<float>(lat_numel, 256);
        cuda::launch_axpby_f32(c1, d_denoised, c2, d_old_denoised, d_d, lat_numel,
                               ctx_.stream_compute());
        cuda::launch_axpby_f32(sigma_next / sigma, d_x_lat, phi1, d_d, d_x_lat,
                               lat_numel, ctx_.stream_compute());
      }
      BD_CUDA_CHECK(cudaMemcpyAsync(d_old_denoised, d_denoised, lat_numel * sizeof(float),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      prev_sigma = sigma;
    } else if (req.sampler == SamplerType::DPMPP_2M_SDE && sigma_next > 0.0f) {
      const float t_cur = -std::log(sigma);
      const float t_next = -std::log(sigma_next);
      const float h = t_next - t_cur;
      const float phi1_2h = -std::expm1(-2.0f * h);
      const float s_noise = sigma_next * std::sqrt(std::max(0.0f, phi1_2h));
      const float x_scale = (sigma_next / sigma) * std::exp(-h);
      if (prev_sigma < 0.0f) {
        cuda::launch_axpby_f32(x_scale, d_x_lat, phi1_2h, d_denoised, d_x_lat,
                               lat_numel, ctx_.stream_compute());
      } else {
        const float h_last = t_cur - (-std::log(prev_sigma));
        const float r = h_last / h;
        const float c1 = 1.0f + 1.0f / (2.0f * r);
        const float c2 = -1.0f / (2.0f * r);
        float* d_d = vram_.alloc_typed<float>(lat_numel, 256);
        cuda::launch_axpby_f32(c1, d_denoised, c2, d_old_denoised, d_d, lat_numel,
                               ctx_.stream_compute());
        cuda::launch_axpby_f32(x_scale, d_x_lat, phi1_2h, d_d, d_x_lat,
                               lat_numel, ctx_.stream_compute());
      }
      std::vector<float> z(lat_numel);
      fill_deterministic_randn(z, req.seed + 10000 + step);
      float* d_z = vram_.alloc_typed<float>(lat_numel, 256);
      UploadPinnedBytesAsync(pinned_, d_z, z.data(), lat_numel * sizeof(float),
                             ctx_.stream_compute());
      cuda::launch_axpby_f32(1.0f, d_x_lat, s_noise, d_z, d_x_lat, lat_numel,
                             ctx_.stream_compute());
      BD_CUDA_CHECK(cudaMemcpyAsync(d_old_denoised, d_denoised, lat_numel * sizeof(float),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      prev_sigma = sigma;
    } else if (req.sampler == SamplerType::EULER_A) {
      const float s2 = sigma * sigma;
      const float sn2 = sigma_next * sigma_next;
      const float sigma_up =
          (sigma_next > 0.0f && s2 > sn2)
              ? std::min(sigma_next, std::sqrt(sn2 * (s2 - sn2) / (s2 + 1e-8f)))
              : 0.0f;
      const float sigma_down = std::sqrt(std::max(0.0f, sn2 - sigma_up * sigma_up));
      cuda::launch_axpby_f32(1.0f, d_x_lat, sigma_down - sigma, d_eps, d_x_lat, lat_numel,
                             ctx_.stream_compute());
      if (sigma_up > 0.0f) {
        std::vector<float> z(lat_numel);
        fill_deterministic_randn(z, req.seed + 10000 + step);
        float* d_z = vram_.alloc_typed<float>(lat_numel, 256);
        UploadPinnedBytesAsync(pinned_, d_z, z.data(), lat_numel * sizeof(float),
                               ctx_.stream_compute());
        cuda::launch_axpby_f32(1.0f, d_x_lat, sigma_up, d_z, d_x_lat, lat_numel,
                               ctx_.stream_compute());
      }
    } else if (req.sampler == SamplerType::LCM) {
      if (sigma_next > 0.0f) {
        std::vector<float> z(lat_numel);
        fill_deterministic_randn(z, req.seed + step + 1000);
        float* d_z = vram_.alloc_typed<float>(lat_numel, 256);
        UploadPinnedBytesAsync(pinned_, d_z, z.data(), lat_numel * sizeof(float),
                               ctx_.stream_compute());
        cuda::launch_axpby_f32(1.0f, d_denoised, sigma_next, d_z, d_x_lat, lat_numel,
                               ctx_.stream_compute());
      } else {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_x_lat, d_denoised, lat_numel * sizeof(float),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      }
    } else {
      // Standard Euler ODE step: x_{i+1} = x_i + (sigma_next - sigma) * eps (or denoised if sigma_next==0)
      if (sigma_next <= 0.0f && (req.sampler == SamplerType::DPMPP_2M_KARRAS ||
                                 req.sampler == SamplerType::DPMPP_2M_SDE ||
                                 req.sampler == SamplerType::UNIPC)) {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_x_lat, d_denoised, lat_numel * sizeof(float),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      } else {
        cuda::launch_axpby_f32(1.0f, d_x_lat, sigma_next - sigma, d_eps, d_x_lat, lat_numel,
                               ctx_.stream_compute());
      }
    }

    // Inpainting mask preservation blend: keep unmasked regions pinned to noised init_latents!
    if (has_inpaint_mask) {
      BD_CUDA_CHECK(cudaMemcpyAsync(h_lat_pin, d_x_lat, lat_numel * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
      std::vector<float> step_z(lat_numel);
      if (sigma_next > 0.0f) fill_deterministic_randn(step_z, req.seed + 50000 + step);
      const int hw = lat_h * lat_w;
      for (int c = 0; c < lat_c; ++c) {
        for (int p = 0; p < hw; ++p) {
          const float m = host_lat_mask[p];
          const float target = cond.init_latents_fp32[c * hw + p] +
                               ((sigma_next > 0.0f) ? (sigma_next * step_z[c * hw + p]) : 0.0f);
          h_lat_pin[c * hw + p] = m * h_lat_pin[c * hw + p] + (1.0f - m) * target;
        }
      }
      BD_CUDA_CHECK(cudaMemcpyAsync(d_x_lat, h_lat_pin, lat_numel * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx_.stream_compute()));
    }

    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
    const auto t_step1 = std::chrono::steady_clock::now();
    const double step_ms =
        std::chrono::duration<double, std::milli>(t_step1 - t_step0).count();

    if (progress_cb) {
      StepProgress prog;
      prog.step = step + 1;
      prog.total_steps = req.steps;
      prog.iterations_per_sec = (step_ms > 0.0) ? (1000.0 / step_ms) : 0.0;
      prog.teacache_skipped = skipped;
      if (req.live_preview && ((step + 1) % 2 == 0 || step + 1 == req.steps)) {
        emit_live_preview(d_denoised, lat_c, lat_h, lat_w, false, prog);
      }
      progress_cb(prog);
    }
  }

  teacache_skips_out = teacache.skipped_steps();
  pcie_bytes_out = streamer.total_pcie_streamed_bytes();
  host_latents_out.resize(lat_numel);
  BD_CUDA_CHECK(cudaMemcpyAsync(host_latents_out.data(), d_x_lat, lat_numel * sizeof(float),
                                cudaMemcpyDeviceToHost, ctx_.stream_compute()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
  for (auto& es : extra_lora_stores) es->close_all();
}

void SdxlSd15Pipeline::run_stage3_tiled_vae(formats::ModelTensorStore& store,
                                            const GenerationRequest& req,
                                            const std::vector<float>& host_latents, int lat_c,
                                            int lat_h, int lat_w, std::vector<uint8_t>& rgb8_out) {
  const float vae_scale = (arch_ == formats::ModelArch::SDXL) ? 0.13025f : 0.18215f;
  std::string vae_file = req.vae_path;
  if (vae_file.empty() && store.find("first_stage_model.decoder.conv_in.weight") == nullptr &&
      store.find("decoder.conv_in.weight") == nullptr) {
    vae_file = FindCompanionBySubtype("", req.model_path, formats::ModelArch::COMPONENT_VAE,
                                      "kl-4ch");
  }
  if (!vae_file.empty()) {
    formats::ModelTensorStore ext_vae;
    ext_vae.add_file(vae_file);
    execute_kl_vae_decoder_gpu(ext_vae, host_latents, lat_c, lat_h, lat_w, vae_scale, 0.0f, true,
                               rgb8_out);
    ext_vae.close_all();
    return;
  }
  execute_kl_vae_decoder_gpu(store, host_latents, lat_c, lat_h, lat_w, vae_scale, 0.0f, true,
                             rgb8_out);
}

}  // namespace betterdiff::pipelines
