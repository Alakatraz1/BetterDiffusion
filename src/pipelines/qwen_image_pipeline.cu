#include "betterdiff/pipelines/qwen_image_pipeline.hpp"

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

cuda::StreamTensorDesc QwenDesc(const std::string& key, const formats::TensorInfo* ti,
                                  const formats::ModelTensorStore* store = nullptr) {
  cuda::StreamTensorDesc d = MakeRawStreamDesc(key, ti);
  if (ti != nullptr && store != nullptr && ti->dtype == formats::WeightDType::FP8_E4M3) {
    const std::string stem = StripWeightSuffix(ti->name);
    if (const auto* sc = store->find_any({stem + ".scale_weight", stem + ".weight_scale",
                                          ti->name + "_scale", stem + ".scale"})) {
      d.weight_scale = ReadTensorScalarF32(sc);
    }
  }
  return d;
}

}  // namespace

QwenImagePipeline::QwenImagePipeline(cuda::CudaContext& ctx, core::VramArena& vram,
                                     core::PinnedHostArena& pinned)
    : PipelineBase(ctx, vram, pinned), qwen_tokenizer_(tokenizers::BpeFlavor::QWEN2_5) {}

CachedConditioning QwenImagePipeline::run_stage1_encode(formats::ModelTensorStore& store,
                                                        const GenerationRequest& req) {
  if (!qwen_tokenizer_.is_loaded()) {
    for (const auto& g : store.gguf_files()) {
      if (qwen_tokenizer_.load_from_gguf(*g)) break;
    }
    if (!qwen_tokenizer_.is_loaded()) {
      fs::path dir = req.qwen_vl_path.empty() ? fs::path(req.model_path).parent_path()
                                              : fs::path(req.qwen_vl_path).parent_path();
      if (!dir.empty() && fs::exists(dir / "tokenizer.json")) {
        qwen_tokenizer_.load_hf_tokenizer_json((dir / "tokenizer.json").string());
      } else {
        qwen_tokenizer_.init_synthetic_fallback();
      }
    }
  }

  formats::ModelTensorStore ext_qwen;
  formats::ModelTensorStore* qsrc = &store;
  if (!req.qwen_vl_path.empty()) {
    ext_qwen.add_file(req.qwen_vl_path);
    qsrc = &ext_qwen;
  }

  auto encode_qwen_vl = [&](const std::string& prompt_str, std::vector<uint16_t>& out_fp16,
                            int& out_dim) {
    vram_.reset_stage();
    pinned_.reset();

    const int seq_len = 128;
    const std::string chat_wrapped =
        "<|im_start|>user\nDescribe the image: " + prompt_str + "<|im_end|>\n<|im_start|>assistant\n";
    const auto toks = qwen_tokenizer_.encode(chat_wrapped, seq_len, 151643);

    const auto* emb_w =
        qsrc->find_any({"model.embed_tokens.weight", "token_embd.weight", "embed_tokens.weight"});
    if (emb_w == nullptr) {
      throw std::runtime_error("Qwen2.5-VL token embedding weight missing");
    }
    const int D = static_cast<int>(emb_w->shape.back());  // 3584 in Qwen2.5-VL-7B
    out_dim = D;
    const int head_dim = 128;
    const int num_q_heads = D / head_dim;

    int32_t* d_ids = vram_.alloc_typed<int32_t>(seq_len, 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_ids, toks.ids.data(), seq_len * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
    void* h_emb = pinned_.alloc(emb_w->byte_size, 64, true);
    std::memcpy(h_emb, emb_w->data, emb_w->byte_size);
    void* d_emb = vram_.alloc(emb_w->byte_size, 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_emb, h_emb, emb_w->byte_size, cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));

    __half* d_x = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
    cuda::launch_token_pos_embedding_f16(d_ids, d_emb, emb_w->dtype, nullptr,
                                         formats::WeightDType::F32, d_x, seq_len, seq_len, D,
                                         ctx_.stream_compute());
    std::vector<__half> h_x_init(static_cast<size_t>(seq_len * D));
    BD_CUDA_CHECK(cudaMemcpyAsync(h_x_init.data(), d_x, h_x_init.size() * sizeof(__half),
                                  cudaMemcpyDeviceToHost, ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

    // Wipe embedding matrix before streaming Qwen2.5-VL transformer layers!
    vram_.reset_stage();
    pinned_.reset();

    cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
    int num_layers = 0;
    int kv_dim = 512;
    int ffn_dim = D * 4;

    for (int l = 0; l < 40; ++l) {
      const std::string ls = std::to_string(l);
      const auto* ln1 = qsrc->find_any(
          {"model.layers." + ls + ".input_layernorm.weight", "blk." + ls + ".attn_norm.weight"});
      if (ln1 == nullptr) break;
      ++num_layers;

      const auto* qw = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.q_proj.weight", "blk." + ls + ".attn_q.weight"});
      const auto* qb = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.q_proj.bias", "blk." + ls + ".attn_q.bias"});
      const auto* kw = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.k_proj.weight", "blk." + ls + ".attn_k.weight"});
      const auto* kb = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.k_proj.bias", "blk." + ls + ".attn_k.bias"});
      const auto* vw = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.v_proj.weight", "blk." + ls + ".attn_v.weight"});
      const auto* vb = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.v_proj.bias", "blk." + ls + ".attn_v.bias"});
      const auto* ow = qsrc->find_any({"model.layers." + ls + ".self_attn.o_proj.weight",
                                       "blk." + ls + ".attn_output.weight"});
      const auto* ln2 = qsrc->find_any({"model.layers." + ls + ".post_attention_layernorm.weight",
                                        "blk." + ls + ".ffn_norm.weight"});
      const auto* gw = qsrc->find_any(
          {"model.layers." + ls + ".mlp.gate_proj.weight", "blk." + ls + ".ffn_gate.weight"});
      const auto* uw = qsrc->find_any(
          {"model.layers." + ls + ".mlp.up_proj.weight", "blk." + ls + ".ffn_up.weight"});
      const auto* dw = qsrc->find_any(
          {"model.layers." + ls + ".mlp.down_proj.weight", "blk." + ls + ".ffn_down.weight"});

      if (kw && !kw->shape.empty()) kv_dim = static_cast<int>(kw->shape[0]);
      if (gw && !gw->shape.empty()) ffn_dim = static_cast<int>(gw->shape[0]);

      std::vector<cuda::StreamTensorDesc> descs = {
          QwenDesc("ln1", ln1), QwenDesc("qw", qw), QwenDesc("kw", kw), QwenDesc("vw", vw),
          QwenDesc("ow", ow),   QwenDesc("ln2", ln2), QwenDesc("gw", gw), QwenDesc("uw", uw),
          QwenDesc("dw", dw)};
      if (qb) descs.push_back(QwenDesc("qb", qb));
      if (kb) descs.push_back(QwenDesc("kb", kb));
      if (vb) descs.push_back(QwenDesc("vb", vb));
      streamer.add_block("qwen_vl_" + ls, descs);
    }

    streamer.prepare(64ULL * 1024ULL * 1024ULL);
    const int num_kv_heads = std::max(1, kv_dim / head_dim);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    d_x = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_x, h_x_init.data(), h_x_init.size() * sizeof(__half),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
    __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
    __half* d_q = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
    __half* d_k = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * kv_dim), 256);
    __half* d_v = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * kv_dim), 256);
    __half* d_attn = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
    __half* d_gate = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * ffn_dim), 256);
    __half* d_up = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * ffn_dim), 256);
    __half* d_act = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * ffn_dim), 256);
    float* d_ln_w = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);

    for (int l = 0; l < num_layers; ++l) {
      auto view = streamer.acquire_block(static_cast<size_t>(l));
      cuda::launch_dequantize_to_fp32(view.ptr("ln1"), view.desc("ln1")->dtype, d_ln_w, D,
                                      ctx_.stream_compute());
      cuda::launch_rmsnorm_f16(d_x, d_ln_w, d_norm, seq_len, D, 1e-6f, ctx_.stream_compute());

      cuda::launch_fused_quant_gemm_f16(
          d_norm, view.ptr("qw"), view.desc("qw")->dtype, view.ptr("qb"),
          view.has("qb") ? view.desc("qb")->dtype : formats::WeightDType::F32, d_q, seq_len, D, D,
          ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          d_norm, view.ptr("kw"), view.desc("kw")->dtype, view.ptr("kb"),
          view.has("kb") ? view.desc("kb")->dtype : formats::WeightDType::F32, d_k, seq_len, kv_dim,
          D, ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          d_norm, view.ptr("vw"), view.desc("vw")->dtype, view.ptr("vb"),
          view.has("vb") ? view.desc("vb")->dtype : formats::WeightDType::F32, d_v, seq_len, kv_dim,
          D, ctx_.stream_compute());

      cuda::launch_rope_1d_inplace_f16(d_q, 1, seq_len, num_q_heads, head_dim, 0, 1000000.0f,
                                       ctx_.stream_compute());
      cuda::launch_rope_1d_inplace_f16(d_k, 1, seq_len, num_kv_heads, head_dim, 0, 1000000.0f,
                                       ctx_.stream_compute());

      cuda::launch_flash_attention_f16(d_q, d_k, d_v, d_attn, 1, seq_len, seq_len, num_q_heads,
                                       num_kv_heads, head_dim, attn_scale, /*is_causal=*/true,
                                       /*head_major=*/false, ctx_.stream_compute());

      cuda::launch_fused_quant_gemm_f16(d_attn, view.ptr("ow"), view.desc("ow")->dtype, nullptr,
                                        formats::WeightDType::F32, d_x, seq_len, D, D,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, true);

      cuda::launch_dequantize_to_fp32(view.ptr("ln2"), view.desc("ln2")->dtype, d_ln_w, D,
                                      ctx_.stream_compute());
      cuda::launch_rmsnorm_f16(d_x, d_ln_w, d_norm, seq_len, D, 1e-6f, ctx_.stream_compute());

      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("gw"), view.desc("gw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_gate, seq_len, ffn_dim, D,
                                        ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("uw"), view.desc("uw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_up, seq_len, ffn_dim, D,
                                        ctx_.stream_compute());
      cuda::launch_swiglu_f16(d_gate, d_up, d_act, static_cast<int64_t>(seq_len) * ffn_dim,
                              ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_act, view.ptr("dw"), view.desc("dw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_x, seq_len, D, ffn_dim,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, true);
      streamer.release_block(static_cast<size_t>(l));
    }

    if (const auto* fn = qsrc->find_any({"model.norm.weight", "output_norm.weight"})) {
      void* h = pinned_.alloc(fn->byte_size, 64, true);
      std::memcpy(h, fn->data, fn->byte_size);
      void* d_fn_raw = vram_.alloc(fn->byte_size, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_fn_raw, h, fn->byte_size, cudaMemcpyHostToDevice,
                                    ctx_.stream_compute()));
      cuda::launch_dequantize_to_fp32(d_fn_raw, fn->dtype, d_ln_w, D, ctx_.stream_compute());
      cuda::launch_rmsnorm_f16(d_x, d_ln_w, d_norm, seq_len, D, 1e-6f, ctx_.stream_compute());
      d_x = d_norm;
    }

    out_fp16.resize(static_cast<size_t>(seq_len * D));
    BD_CUDA_CHECK(cudaMemcpyAsync(out_fp16.data(), d_x, out_fp16.size() * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
  };

  CachedConditioning out;
  int cdim = 3584;
  encode_qwen_vl(req.prompt, out.cond_context_fp16, cdim);
  if (req.cfg_scale > 1.001f) {
    encode_qwen_vl(req.negative_prompt, out.uncond_context_fp16, cdim);
  } else {
    out.uncond_context_fp16 = out.cond_context_fp16;
  }
  ext_qwen.close_all();
  out.seq_len = 128;
  out.context_dim = cdim;
  return out;
}

void QwenImagePipeline::run_stage2_denoise(formats::ModelTensorStore& store,
                                           const formats::ModelTensorStore* /*lora_store*/,
                                           const GenerationRequest& req,
                                           const CachedConditioning& cond,
                                           std::vector<float>& host_latents_out, int& lat_c,
                                           int& lat_h, int& lat_w, int& teacache_skips_out,
                                           uint64_t& pcie_bytes_out, ProgressCallback progress_cb) {
  lat_c = 16;
  lat_h = req.height / 8;
  lat_w = req.width / 8;
  const int hp = lat_h / 2;
  const int wp = lat_w / 2;
  const int img_tokens = hp * wp;
  const int txt_tokens = cond.seq_len;
  const int joint_tokens = txt_tokens + img_tokens;
  const size_t lat_numel = static_cast<size_t>(lat_c * lat_h * lat_w);

  const auto* img_in_w = store.find("img_in.weight");
  const auto* img_in_b = store.find("img_in.bias");
  const auto* txt_norm_w = store.find("txt_norm.weight");
  const auto* txt_in_w = store.find("txt_in.weight");
  const auto* txt_in_b = store.find("txt_in.bias");
  if (img_in_w == nullptr || txt_in_w == nullptr) {
    throw std::runtime_error("Qwen-Image img_in / txt_in weights missing");
  }

  const int D = static_cast<int>(img_in_w->shape[0]);  // 3072
  const int patch_dim = static_cast<int>(img_in_w->shape[1]);
  const int head_dim = 128;
  const int num_heads = D / head_dim;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const bool do_cfg = (req.cfg_scale > 1.001f);
  const int B = do_cfg ? 2 : 1;

  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  int n_blocks = 0;
  for (int i = 0; i < 80; ++i) {
    const std::string bp = "transformer_blocks." + std::to_string(i);
    const auto* iq_w = store.find(bp + ".attn.to_q.weight");
    if (iq_w == nullptr) break;
    ++n_blocks;

    std::vector<cuda::StreamTensorDesc> descs = {
        QwenDesc("img_mod_w", store.find(bp + ".img_mod.1.weight"), &store),
        QwenDesc("img_mod_b", store.find(bp + ".img_mod.1.bias")),
        QwenDesc("iq_w", iq_w, &store),
        QwenDesc("iq_b", store.find(bp + ".attn.to_q.bias")),
        QwenDesc("ik_w", store.find(bp + ".attn.to_k.weight"), &store),
        QwenDesc("ik_b", store.find(bp + ".attn.to_k.bias")),
        QwenDesc("iv_w", store.find(bp + ".attn.to_v.weight"), &store),
        QwenDesc("iv_b", store.find(bp + ".attn.to_v.bias")),
        QwenDesc("iqn_w", store.find(bp + ".attn.norm_q.weight")),
        QwenDesc("ikn_w", store.find(bp + ".attn.norm_k.weight")),
        QwenDesc("io_w", store.find(bp + ".attn.to_out.0.weight"), &store),
        QwenDesc("io_b", store.find(bp + ".attn.to_out.0.bias")),
        QwenDesc("imlp0_w", store.find(bp + ".img_mlp.net.0.proj.weight"), &store),
        QwenDesc("imlp0_b", store.find(bp + ".img_mlp.net.0.proj.bias")),
        QwenDesc("imlp2_w", store.find(bp + ".img_mlp.net.2.weight"), &store),
        QwenDesc("imlp2_b", store.find(bp + ".img_mlp.net.2.bias")),

        QwenDesc("txt_mod_w", store.find(bp + ".txt_mod.1.weight"), &store),
        QwenDesc("txt_mod_b", store.find(bp + ".txt_mod.1.bias")),
        QwenDesc("tq_w", store.find(bp + ".attn.add_q_proj.weight"), &store),
        QwenDesc("tq_b", store.find(bp + ".attn.add_q_proj.bias")),
        QwenDesc("tk_w", store.find(bp + ".attn.add_k_proj.weight"), &store),
        QwenDesc("tk_b", store.find(bp + ".attn.add_k_proj.bias")),
        QwenDesc("tv_w", store.find(bp + ".attn.add_v_proj.weight"), &store),
        QwenDesc("tv_b", store.find(bp + ".attn.add_v_proj.bias")),
        QwenDesc("tqn_w", store.find(bp + ".attn.norm_added_q.weight")),
        QwenDesc("tkn_w", store.find(bp + ".attn.norm_added_k.weight")),
        QwenDesc("to_w", store.find(bp + ".attn.to_add_out.weight"), &store),
        QwenDesc("to_b", store.find(bp + ".attn.to_add_out.bias")),
        QwenDesc("tmlp0_w", store.find(bp + ".txt_mlp.net.0.proj.weight"), &store),
        QwenDesc("tmlp0_b", store.find(bp + ".txt_mlp.net.0.proj.bias")),
        QwenDesc("tmlp2_w", store.find(bp + ".txt_mlp.net.2.weight"), &store),
        QwenDesc("tmlp2_b", store.find(bp + ".txt_mlp.net.2.bias")),
    };
    streamer.add_block("qwen_dit_" + std::to_string(i), descs);
  }

  auto upload_raw = [&](const formats::TensorInfo* ti) -> void* {
    if (!ti) return nullptr;
    void* h = pinned_.alloc(ti->byte_size, 64, true);
    std::memcpy(h, ti->data, ti->byte_size);
    void* d = vram_.alloc(ti->byte_size, 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d, h, ti->byte_size, cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
    return d;
  };

  void* d_img_in_w = upload_raw(img_in_w);
  void* d_img_in_b = upload_raw(img_in_b);
  void* d_txt_in_w = upload_raw(txt_in_w);
  void* d_txt_in_b = upload_raw(txt_in_b);
  void* d_tnorm_raw = upload_raw(txt_norm_w);

  const auto* t_mlp0_w = store.find("time_text_embed.timestep_embedder.linear_1.weight");
  const auto* t_mlp0_b = store.find("time_text_embed.timestep_embedder.linear_1.bias");
  const auto* t_mlp2_w = store.find("time_text_embed.timestep_embedder.linear_2.weight");
  const auto* t_mlp2_b = store.find("time_text_embed.timestep_embedder.linear_2.bias");
  void* d_tmlp0_w = upload_raw(t_mlp0_w);
  void* d_tmlp0_b = upload_raw(t_mlp0_b);
  void* d_tmlp2_w = upload_raw(t_mlp2_w);
  void* d_tmlp2_b = upload_raw(t_mlp2_b);

  const auto* nout_mod_w = store.find("norm_out.linear.weight");
  const auto* nout_mod_b = store.find("norm_out.linear.bias");
  const auto* pout_w = store.find("proj_out.weight");
  const auto* pout_b = store.find("proj_out.bias");
  void* d_nout_mod_w = upload_raw(nout_mod_w);
  void* d_nout_mod_b = upload_raw(nout_mod_b);
  void* d_pout_w = upload_raw(pout_w);
  void* d_pout_b = upload_raw(pout_b);
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  const size_t ws_reserve =
      std::max<size_t>(160ULL * 1024ULL * 1024ULL,
                       static_cast<size_t>(B * joint_tokens) * (4 * D) * 8);
  streamer.prepare(ws_reserve, req.force_ping_pong);

  // 3D RoPE position IDs [joint_tokens, 3]
  std::vector<int32_t> pos_ids(static_cast<size_t>(joint_tokens * 3), 0);
  for (int t = 0; t < txt_tokens; ++t) {
    pos_ids[t * 3 + 0] = t;
  }
  for (int py = 0; py < hp; ++py) {
    for (int px = 0; px < wp; ++px) {
      const int idx = txt_tokens + py * wp + px;
      pos_ids[idx * 3 + 0] = txt_tokens;
      pos_ids[idx * 3 + 1] = py;
      pos_ids[idx * 3 + 2] = px;
    }
  }
  int32_t* d_pos_ids = vram_.alloc_typed<int32_t>(pos_ids.size(), 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids, pos_ids.data(), pos_ids.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, ctx_.stream_compute()));

  // Project Qwen2.5-VL hidden states through txt_norm + txt_in -> d_txt_base [B, txt_tokens, D]
  __half* d_qvl_in =
      vram_.alloc_typed<__half>(static_cast<size_t>(B * txt_tokens * cond.context_dim), 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_qvl_in, cond.cond_context_fp16.data(),
                                txt_tokens * cond.context_dim * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, ctx_.stream_compute()));
  if (do_cfg) {
    BD_CUDA_CHECK(cudaMemcpyAsync(d_qvl_in + txt_tokens * cond.context_dim,
                                  cond.uncond_context_fp16.data(),
                                  txt_tokens * cond.context_dim * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
  }
  if (d_tnorm_raw != nullptr) {
    float* d_tn_f32 = vram_.alloc_typed<float>(static_cast<size_t>(cond.context_dim), 256);
    cuda::launch_dequantize_to_fp32(d_tnorm_raw, txt_norm_w->dtype, d_tn_f32, cond.context_dim,
                                    ctx_.stream_compute());
    cuda::launch_rmsnorm_f16(d_qvl_in, d_tn_f32, d_qvl_in, B * txt_tokens, cond.context_dim, 1e-6f,
                             ctx_.stream_compute());
  }
  __half* d_txt_base = vram_.alloc_typed<__half>(static_cast<size_t>(B * txt_tokens * D), 256);
  cuda::launch_fused_quant_gemm_f16(
      d_qvl_in, d_txt_in_w, txt_in_w->dtype, d_txt_in_b,
      txt_in_b ? txt_in_b->dtype : formats::WeightDType::F32, d_txt_base, B * txt_tokens, D,
      cond.context_dim, ctx_.stream_compute());

  int steps = std::max(1, req.steps);
  std::vector<float> sigmas = build_flowmatch_sigmas(steps, img_tokens, true);
  const int start_step = 0;
  const bool has_init_lat = (cond.init_latents_fp32.size() == lat_numel);
  if (has_init_lat) {
    const float eff_den = std::clamp(req.denoise_strength, 0.05f, 1.0f);
    const float mid_s = sigmas[steps / 2];
    const float exp_shift = (mid_s > 1e-4f && mid_s < 0.9999f) ? (mid_s / (1.0f - mid_s)) : 1.0f;
    steps = std::max(3, static_cast<int>(std::round(static_cast<float>(steps) * eff_den)));
    const float u_start = eff_den / (exp_shift - (exp_shift - 1.0f) * eff_den);
    sigmas.assign(static_cast<size_t>(steps) + 1, 0.0f);
    for (int s = 0; s < steps; ++s) {
      const float u = u_start * (1.0f - static_cast<float>(s) / static_cast<float>(steps));
      sigmas[s] = (u <= 0.0f) ? 0.0f : (exp_shift / (exp_shift + (1.0f / u - 1.0f)));
    }
    sigmas[steps] = 0.0f;
  }

  std::vector<float> init_noise(lat_numel);
  fill_deterministic_randn(init_noise, req.seed);
  if (has_init_lat) {
    const float s_start = sigmas[start_step];
    const size_t lat_hw_rna = static_cast<size_t>(lat_h) * lat_w;
    const bool has_rna = (req.rna_noise_scale_map.size() == lat_hw_rna);
    for (size_t i = 0; i < lat_numel; ++i) {
      const float rs = has_rna ? req.rna_noise_scale_map[i % lat_hw_rna] : 1.0f;
      init_noise[i] = (1.0f - s_start) * cond.init_latents_fp32[i] + s_start * init_noise[i] * rs;
    }
  }
  float* d_x_lat = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_vel = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_denoised_est = vram_.alloc_typed<float>(lat_numel, 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_x_lat, init_noise.data(), lat_numel * sizeof(float),
                                cudaMemcpyHostToDevice, ctx_.stream_compute()));

  TeaCache teacache(req.teacache_thresh);
  teacache.configure(req.enable_teacache, req.teacache_thresh);
  teacache.reset(steps, lat_numel, vram_);

  const size_t step_mark = vram_.mark();
  float* h_t_pin = pinned_.alloc_typed<float>(1, 16);

  for (int step = start_step; step < steps; ++step) {
    if (core::LifecycleManager::instance().is_abort_requested()) break;
    const auto t_step0 = std::chrono::steady_clock::now();
    vram_.rollback(step_mark);

    const float sigma = sigmas[step];
    const float sigma_next = sigmas[step + 1];
    const float step_frac = static_cast<float>(step - start_step) /
                            static_cast<float>(std::max(1, steps - start_step));
    const float sigma_model = (sigma > 0.0f && req.detail_daemon_amount > 1e-4f)
                                  ? apply_detail_daemon_sigma(sigma, step_frac,
                                                              req.detail_daemon_amount,
                                                              req.detail_daemon_start,
                                                              req.detail_daemon_end)
                                  : sigma;

    *h_t_pin = sigma_model * 1000.0f;
    float* d_t = vram_.alloc_typed<float>(1, 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_t, h_t_pin, sizeof(float), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
    float* d_sin = vram_.alloc_typed<float>(256, 256);
    float* d_temb = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
    float* d_tmid = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);

    cuda::launch_timestep_embedding_f32(d_t, d_sin, 1, 256, 10000.0f, ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f32(
        d_sin, d_tmlp0_w, t_mlp0_w->dtype, d_tmlp0_b,
        t_mlp0_b ? t_mlp0_b->dtype : formats::WeightDType::F32, d_tmid, 1, D, 256,
        ctx_.stream_compute(), cuda::GemmActivation::SILU);
    cuda::launch_fused_quant_gemm_f32(
        d_tmid, d_tmlp2_w, t_mlp2_w->dtype, d_tmlp2_b,
        t_mlp2_b ? t_mlp2_b->dtype : formats::WeightDType::F32, d_temb, 1, D, D,
        ctx_.stream_compute());
    float* d_temb_silu = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
    cuda::launch_silu_f32(d_temb, d_temb_silu, D, ctx_.stream_compute());

    const bool skipped = teacache.should_skip_step(step, d_temb_silu, D, ctx_.stream_compute());
    if (skipped) {
      teacache.apply_cached_output(d_vel, lat_numel, ctx_.stream_compute());
    } else {
      __half* d_patches =
          vram_.alloc_typed<__half>(static_cast<size_t>(img_tokens * patch_dim), 256);
      cuda::launch_patchify_2x2_f32_to_f16(d_x_lat, d_patches, 1, lat_c, lat_h, lat_w,
                                           ctx_.stream_compute());
      __half* d_img_init = vram_.alloc_typed<__half>(static_cast<size_t>(img_tokens * D), 256);
      cuda::launch_fused_quant_gemm_f16(
          d_patches, d_img_in_w, img_in_w->dtype, d_img_in_b,
          img_in_b ? img_in_b->dtype : formats::WeightDType::F32, d_img_init, img_tokens, D,
          patch_dim, ctx_.stream_compute());

      __half* d_img = vram_.alloc_typed<__half>(static_cast<size_t>(B * img_tokens * D), 256);
      for (int b = 0; b < B; ++b) {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_img + b * img_tokens * D, d_img_init,
                                      img_tokens * D * sizeof(__half), cudaMemcpyDeviceToDevice,
                                      ctx_.stream_compute()));
      }
      __half* d_txt = vram_.alloc_typed<__half>(static_cast<size_t>(B * txt_tokens * D), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_txt, d_txt_base, B * txt_tokens * D * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));

      float* d_imod = vram_.alloc_typed<float>(static_cast<size_t>(6 * D), 256);
      float* d_tmod = vram_.alloc_typed<float>(static_cast<size_t>(6 * D), 256);
      float* d_qn_f32 = vram_.alloc_typed<float>(head_dim, 256);
      float* d_kn_f32 = vram_.alloc_typed<float>(head_dim, 256);
      __half* d_jq = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_jk = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_jv = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_jout = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_mlp = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * 4 * D), 256);
      __half* d_proj = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);

      for (int bi = 0; bi < n_blocks; ++bi) {
        auto view = streamer.acquire_block(static_cast<size_t>(bi));

        cuda::launch_fused_quant_gemm_f32(
            d_temb_silu, view.ptr("img_mod_w"), view.desc("img_mod_w")->dtype,
            view.ptr("img_mod_b"),
            view.desc("img_mod_b") ? view.desc("img_mod_b")->dtype : formats::WeightDType::F32,
            d_imod, 1, 6 * D, D, ctx_.stream_compute());
        cuda::launch_fused_quant_gemm_f32(
            d_temb_silu, view.ptr("txt_mod_w"), view.desc("txt_mod_w")->dtype,
            view.ptr("txt_mod_b"),
            view.desc("txt_mod_b") ? view.desc("txt_mod_b")->dtype : formats::WeightDType::F32,
            d_tmod, 1, 6 * D, D, ctx_.stream_compute());

        for (int b = 0; b < B; ++b) {
          __half* b_txt = d_txt + b * txt_tokens * D;
          __half* b_img = d_img + b * img_tokens * D;

          cuda::launch_fused_layernorm_adaln_f16(b_txt, nullptr, nullptr, d_tmod + D, d_tmod,
                                                 d_norm, 1, txt_tokens, D, 1e-6f,
                                                 ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("tq_w"), view.desc("tq_w")->dtype, view.ptr("tq_b"),
              view.desc("tq_b") ? view.desc("tq_b")->dtype : formats::WeightDType::F32, d_jq,
              txt_tokens, D, D, ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("tk_w"), view.desc("tk_w")->dtype, view.ptr("tk_b"),
              view.desc("tk_b") ? view.desc("tk_b")->dtype : formats::WeightDType::F32, d_jk,
              txt_tokens, D, D, ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("tv_w"), view.desc("tv_w")->dtype, view.ptr("tv_b"),
              view.desc("tv_b") ? view.desc("tv_b")->dtype : formats::WeightDType::F32, d_jv,
              txt_tokens, D, D, ctx_.stream_compute());

          if (view.has("tqn_w")) {
            cuda::launch_dequantize_to_fp32(view.ptr("tqn_w"), view.desc("tqn_w")->dtype, d_qn_f32,
                                            head_dim, ctx_.stream_compute());
            cuda::launch_qk_rmsnorm_f16(d_jq, d_qn_f32, txt_tokens * num_heads, head_dim, 1e-6f,
                                        ctx_.stream_compute());
          }
          if (view.has("tkn_w")) {
            cuda::launch_dequantize_to_fp32(view.ptr("tkn_w"), view.desc("tkn_w")->dtype, d_kn_f32,
                                            head_dim, ctx_.stream_compute());
            cuda::launch_qk_rmsnorm_f16(d_jk, d_kn_f32, txt_tokens * num_heads, head_dim, 1e-6f,
                                        ctx_.stream_compute());
          }

          cuda::launch_fused_layernorm_adaln_f16(b_img, nullptr, nullptr, d_imod + D, d_imod,
                                                 d_norm, 1, img_tokens, D, 1e-6f,
                                                 ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("iq_w"), view.desc("iq_w")->dtype, view.ptr("iq_b"),
              view.desc("iq_b") ? view.desc("iq_b")->dtype : formats::WeightDType::F32,
              d_jq + txt_tokens * D, img_tokens, D, D, ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("ik_w"), view.desc("ik_w")->dtype, view.ptr("ik_b"),
              view.desc("ik_b") ? view.desc("ik_b")->dtype : formats::WeightDType::F32,
              d_jk + txt_tokens * D, img_tokens, D, D, ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("iv_w"), view.desc("iv_w")->dtype, view.ptr("iv_b"),
              view.desc("iv_b") ? view.desc("iv_b")->dtype : formats::WeightDType::F32,
              d_jv + txt_tokens * D, img_tokens, D, D, ctx_.stream_compute());

          if (view.has("iqn_w")) {
            cuda::launch_dequantize_to_fp32(view.ptr("iqn_w"), view.desc("iqn_w")->dtype, d_qn_f32,
                                            head_dim, ctx_.stream_compute());
            cuda::launch_qk_rmsnorm_f16(d_jq + txt_tokens * D, d_qn_f32, img_tokens * num_heads,
                                        head_dim, 1e-6f, ctx_.stream_compute());
          }
          if (view.has("ikn_w")) {
            cuda::launch_dequantize_to_fp32(view.ptr("ikn_w"), view.desc("ikn_w")->dtype, d_kn_f32,
                                            head_dim, ctx_.stream_compute());
            cuda::launch_qk_rmsnorm_f16(d_jk + txt_tokens * D, d_kn_f32, img_tokens * num_heads,
                                        head_dim, 1e-6f, ctx_.stream_compute());
          }

          cuda::launch_rope_3d_inplace_f16(d_jq, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                           16, 56, 56, 10000.0f, ctx_.stream_compute());
          cuda::launch_rope_3d_inplace_f16(d_jk, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                           16, 56, 56, 10000.0f, ctx_.stream_compute());
          cuda::launch_flash_attention_f16(d_jq, d_jk, d_jv, d_jout, 1, joint_tokens, joint_tokens,
                                           num_heads, num_heads, head_dim, attn_scale, false, false,
                                           ctx_.stream_compute());

          // Text out + MLP
          cuda::launch_fused_quant_gemm_f16(
              d_jout, view.ptr("to_w"), view.desc("to_w")->dtype, view.ptr("to_b"),
              view.desc("to_b") ? view.desc("to_b")->dtype : formats::WeightDType::F32, d_proj,
              txt_tokens, D, D, ctx_.stream_compute());
          cuda::launch_adaln_gated_add_f16(b_txt, d_proj, d_tmod + 2 * D, b_txt, 1, txt_tokens, D,
                                           ctx_.stream_compute());
          cuda::launch_fused_layernorm_adaln_f16(b_txt, nullptr, nullptr, d_tmod + 4 * D,
                                                 d_tmod + 3 * D, d_norm, 1, txt_tokens, D, 1e-6f,
                                                 ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("tmlp0_w"), view.desc("tmlp0_w")->dtype, view.ptr("tmlp0_b"),
              view.desc("tmlp0_b") ? view.desc("tmlp0_b")->dtype : formats::WeightDType::F32, d_mlp,
              txt_tokens, 4 * D, D, ctx_.stream_compute(), cuda::GemmActivation::GELU_TANH);
          cuda::launch_fused_quant_gemm_f16(
              d_mlp, view.ptr("tmlp2_w"), view.desc("tmlp2_w")->dtype, view.ptr("tmlp2_b"),
              view.desc("tmlp2_b") ? view.desc("tmlp2_b")->dtype : formats::WeightDType::F32,
              d_proj, txt_tokens, D, 4 * D, ctx_.stream_compute());
          cuda::launch_adaln_gated_add_f16(b_txt, d_proj, d_tmod + 5 * D, b_txt, 1, txt_tokens, D,
                                           ctx_.stream_compute());

          // Image out + MLP
          cuda::launch_fused_quant_gemm_f16(
              d_jout + txt_tokens * D, view.ptr("io_w"), view.desc("io_w")->dtype, view.ptr("io_b"),
              view.desc("io_b") ? view.desc("io_b")->dtype : formats::WeightDType::F32, d_proj,
              img_tokens, D, D, ctx_.stream_compute());
          cuda::launch_adaln_gated_add_f16(b_img, d_proj, d_imod + 2 * D, b_img, 1, img_tokens, D,
                                           ctx_.stream_compute());
          cuda::launch_fused_layernorm_adaln_f16(b_img, nullptr, nullptr, d_imod + 4 * D,
                                                 d_imod + 3 * D, d_norm, 1, img_tokens, D, 1e-6f,
                                                 ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("imlp0_w"), view.desc("imlp0_w")->dtype, view.ptr("imlp0_b"),
              view.desc("imlp0_b") ? view.desc("imlp0_b")->dtype : formats::WeightDType::F32, d_mlp,
              img_tokens, 4 * D, D, ctx_.stream_compute(), cuda::GemmActivation::GELU_TANH);
          cuda::launch_fused_quant_gemm_f16(
              d_mlp, view.ptr("imlp2_w"), view.desc("imlp2_w")->dtype, view.ptr("imlp2_b"),
              view.desc("imlp2_b") ? view.desc("imlp2_b")->dtype : formats::WeightDType::F32,
              d_proj, img_tokens, D, 4 * D, ctx_.stream_compute());
          cuda::launch_adaln_gated_add_f16(b_img, d_proj, d_imod + 5 * D, b_img, 1, img_tokens, D,
                                           ctx_.stream_compute());
        }

        streamer.release_block(static_cast<size_t>(bi));
      }

      // Final AdaLN + proj_out + CFG combination
      cuda::launch_fused_quant_gemm_f32(
          d_temb_silu, d_nout_mod_w, nout_mod_w->dtype, d_nout_mod_b,
          nout_mod_b ? nout_mod_b->dtype : formats::WeightDType::F32, d_imod, 1, 2 * D, D,
          ctx_.stream_compute());

      float* d_out_b = vram_.alloc_typed<float>(lat_numel * B, 256);
      for (int b = 0; b < B; ++b) {
        cuda::launch_fused_layernorm_adaln_f16(d_img + b * img_tokens * D, nullptr, nullptr,
                                               d_imod + D, d_imod, d_norm, 1, img_tokens, D, 1e-6f,
                                               ctx_.stream_compute());
        cuda::launch_fused_quant_gemm_f16(
            d_norm, d_pout_w, pout_w->dtype, d_pout_b,
            pout_b ? pout_b->dtype : formats::WeightDType::F32, d_patches, img_tokens, patch_dim, D,
            ctx_.stream_compute());
        cuda::launch_unpatchify_2x2_f16_to_f32(d_patches, d_out_b + b * lat_numel, 1, lat_c, lat_h,
                                               lat_w, ctx_.stream_compute());
      }
      if (do_cfg) {
        cuda::launch_cfg_combine_f32(d_out_b, d_vel, req.cfg_scale, lat_numel,
                                     ctx_.stream_compute());
      } else {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_vel, d_out_b, lat_numel * sizeof(float),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      }
      teacache.update_cache(d_vel, lat_numel, ctx_.stream_compute());
    }

    cuda::launch_axpby_f32(1.0f, d_x_lat, -sigma, d_vel, d_denoised_est, lat_numel,
                           ctx_.stream_compute());
    cuda::launch_axpby_f32(1.0f, d_x_lat, sigma_next - sigma, d_vel, d_x_lat, lat_numel,
                           ctx_.stream_compute());

    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
    const auto t_step1 = std::chrono::steady_clock::now();
    const double step_ms =
        std::chrono::duration<double, std::milli>(t_step1 - t_step0).count();

    if (progress_cb) {
      StepProgress prog;
      prog.step = step - start_step + 1;
      prog.total_steps = std::max(1, steps - start_step);
      prog.iterations_per_sec = (step_ms > 0.0) ? (1000.0 / step_ms) : 0.0;
      prog.teacache_skipped = skipped;
      if (req.live_preview && ((step + 1) % 2 == 0 || step + 1 == steps)) {
        emit_live_preview(d_denoised_est, lat_c, lat_h, lat_w, true, prog);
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
}

void QwenImagePipeline::run_stage3_tiled_vae(formats::ModelTensorStore& store,
                                             const GenerationRequest& req,
                                             const std::vector<float>& host_latents, int lat_c,
                                             int lat_h, int lat_w,
                                             std::vector<uint8_t>& rgb8_out) {
  if (!req.vae_path.empty()) {
    formats::ModelTensorStore ext_vae;
    ext_vae.add_file(req.vae_path);
    execute_kl_vae_decoder_gpu(ext_vae, host_latents, lat_c, lat_h, lat_w, 0.3611f, 0.0f, false,
                               rgb8_out);
    ext_vae.close_all();
    return;
  }
  execute_kl_vae_decoder_gpu(store, host_latents, lat_c, lat_h, lat_w, 0.3611f, 0.0f, false,
                             rgb8_out);
}

}  // namespace betterdiff::pipelines
