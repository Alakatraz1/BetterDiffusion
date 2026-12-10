#include "betterdiff/pipelines/sd3_pipeline.hpp"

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

cuda::StreamTensorDesc Sd3Desc(const std::string& key, const formats::TensorInfo* ti,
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

__global__ void Sd3SliceColsKernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                   int rows, int src_stride, int col_offset, int copy_cols) {
  const int64_t total = static_cast<int64_t>(rows) * copy_cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / copy_cols);
  const int c = static_cast<int>(idx % copy_cols);
  dst[idx] = src[static_cast<int64_t>(r) * src_stride + col_offset + c];
}

}  // namespace

Sd3Pipeline::Sd3Pipeline(cuda::CudaContext& ctx, core::VramArena& vram,
                         core::PinnedHostArena& pinned)
    : PipelineBase(ctx, vram, pinned), clip_tokenizer_(tokenizers::BpeFlavor::CLIP) {}

CachedConditioning Sd3Pipeline::run_stage1_encode(formats::ModelTensorStore& store,
                                                  const GenerationRequest& req) {
  if (!clip_tokenizer_.is_loaded()) {
    fs::path dir = req.clip_l_path.empty() ? fs::path(req.model_path).parent_path()
                                           : fs::path(req.clip_l_path).parent_path();
    if (!dir.empty() && fs::exists(dir / "vocab.json") && fs::exists(dir / "merges.txt")) {
      clip_tokenizer_.load_vocab_and_merges((dir / "vocab.json").string(),
                                            (dir / "merges.txt").string());
    } else if (!clip_tokenizer_.load_embedded_clip()) {
      clip_tokenizer_.init_synthetic_fallback();
    }
  }
  if (!t5_tokenizer_.is_loaded()) {
    fs::path dir = req.t5_path.empty() ? fs::path(req.model_path).parent_path()
                                       : fs::path(req.t5_path).parent_path();
    if (!dir.empty() && fs::exists(dir / "spiece.model")) {
      t5_tokenizer_.load_spiece_model((dir / "spiece.model").string());
    } else {
      t5_tokenizer_.init_synthetic_fallback();
    }
  }

  CachedConditioning out;

  // Triple Encoder Stage 1: stream CLIP-L -> wipe -> CLIP-G -> wipe -> T5-XXL -> wipe!
  auto encode_triple = [&](const std::string& text, std::vector<uint16_t>& ctx_out,
                           std::vector<float>& pool_out) {
    // 1. CLIP-L (768-dim)
    std::vector<float> l_hid, l_pool;
    {
      formats::ModelTensorStore ext;
      formats::ModelTensorStore* s = &store;
      std::string pfx = "text_encoders.clip_l.transformer.";
      std::string clip_l_file = req.clip_l_path;
      if (clip_l_file.empty() && store.find(pfx + "text_model.embeddings.position_embedding.weight") == nullptr) {
        clip_l_file = FindCompanionBySubtype("", req.model_path, formats::ModelArch::COMPONENT_CLIP, "clip-l");
      }
      if (!clip_l_file.empty()) {
        ext.add_file(clip_l_file);
        s = &ext;
        pfx = "";
      }
      ClipEncoderConfig cfg{pfx, 768, 12, 12, 3072, true, true, 2, 49407, false};
      execute_clip_encoder_gpu(*s, cfg, clip_tokenizer_.encode(text, 77, 49407), l_hid, l_pool);
      ext.close_all();
      vram_.reset_stage();
    }

    // 2. OpenCLIP-G (1280-dim)
    std::vector<float> g_hid, g_pool;
    {
      formats::ModelTensorStore ext;
      formats::ModelTensorStore* s = &store;
      std::string pfx = "text_encoders.clip_g.transformer.";
      std::string clip_g_file = req.clip_g_path;
      if (clip_g_file.empty() && store.find(pfx + "text_model.embeddings.position_embedding.weight") == nullptr) {
        clip_g_file = FindCompanionBySubtype("", req.model_path, formats::ModelArch::COMPONENT_CLIP, "clip-g");
      }
      if (!clip_g_file.empty()) {
        ext.add_file(clip_g_file);
        s = &ext;
        pfx = "";
      }
      ClipEncoderConfig cfg{pfx, 1280, 32, 20, 5120, false, true, 2, 0, false};
      execute_clip_encoder_gpu(*s, cfg, clip_tokenizer_.encode(text, 77, 0), g_hid, g_pool);
      ext.close_all();
      vram_.reset_stage();
    }

    // 3. T5-XXL (4096-dim, 256 tokens; gracefully zero-filled if T5 omitted)
    std::vector<float> t5_hid;
    const int t5_len = 256;
    {
      formats::ModelTensorStore ext;
      formats::ModelTensorStore* s = &store;
      std::string t5_file = req.t5_path;
      if (t5_file.empty() && store.find("text_encoders.t5xxl.transformer.encoder.block.0.layer.0.SelfAttention.q.weight") == nullptr) {
        t5_file = FindCompanionBySubtype("", req.model_path, formats::ModelArch::COMPONENT_T5, "t5-xxl");
      }
      if (!t5_file.empty()) {
        ext.add_file(t5_file);
        s = &ext;
      }
      execute_t5_encoder_gpu(*s, t5_tokenizer_.encode(text, t5_len, true), t5_hid);
      ext.close_all();
      vram_.reset_stage();
    }

    // SD3.5 Concatenation:
    //   First 77 tokens: [CLIP-L (768) | CLIP-G (1280) | ZeroPad (2048)] = 4096-dim
    //   Next 256 tokens: [T5-XXL (4096)]
    //   Pooled vector:   [CLIP-L pool (768) | CLIP-G pool (1280)] = 2048-dim
    const int total_seq = 77 + t5_len;
    ctx_out.assign(static_cast<size_t>(total_seq * 4096), 0);
    for (int t = 0; t < 77; ++t) {
      for (int d = 0; d < 768; ++d) {
        ctx_out[t * 4096 + d] = cuda::FloatToFp16Bits(l_hid[t * 768 + d]);
      }
      for (int d = 0; d < 1280; ++d) {
        ctx_out[t * 4096 + 768 + d] = cuda::FloatToFp16Bits(g_hid[t * 1280 + d]);
      }
    }
    for (int t = 0; t < t5_len; ++t) {
      for (int d = 0; d < 4096; ++d) {
        ctx_out[(77 + t) * 4096 + d] = cuda::FloatToFp16Bits(t5_hid[t * 4096 + d]);
      }
    }

    pool_out.resize(2048, 0.0f);
    std::copy(l_pool.begin(), l_pool.begin() + std::min<size_t>(768, l_pool.size()),
              pool_out.begin());
    std::copy(g_pool.begin(), g_pool.begin() + std::min<size_t>(1280, g_pool.size()),
              pool_out.begin() + 768);
  };

  encode_triple(req.prompt, out.cond_context_fp16, out.cond_pooled_fp32);
  if (req.cfg_scale > 1.001f) {
    encode_triple(req.negative_prompt, out.uncond_context_fp16, out.uncond_pooled_fp32);
  } else {
    out.uncond_context_fp16 = out.cond_context_fp16;
    out.uncond_pooled_fp32 = out.cond_pooled_fp32;
  }
  out.seq_len = 77 + 256;
  out.context_dim = 4096;
  out.pooled_dim = 2048;
  return out;
}

void Sd3Pipeline::run_stage2_denoise(formats::ModelTensorStore& store,
                                     const formats::ModelTensorStore* /*lora_store*/,
                                     const GenerationRequest& req, const CachedConditioning& cond,
                                     std::vector<float>& host_latents_out, int& lat_c, int& lat_h,
                                     int& lat_w, int& teacache_skips_out,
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

  const std::string sp =
      (store.find("model.diffusion_model.x_embedder.proj.weight") != nullptr)
          ? "model.diffusion_model."
          : "";

  const auto* x_emb_w = store.find(sp + "x_embedder.proj.weight");
  const auto* x_emb_b = store.find(sp + "x_embedder.proj.bias");
  const auto* pos_emb = store.find(sp + "pos_embed");
  const auto* ctx_emb_w = store.find(sp + "context_embedder.weight");
  const auto* ctx_emb_b = store.find(sp + "context_embedder.bias");
  if (x_emb_w == nullptr || ctx_emb_w == nullptr) {
    throw std::runtime_error("SD3.5 x_embedder / context_embedder weights missing");
  }

  const int D = static_cast<int>(x_emb_w->shape[0]);  // 1536 (Medium) or 2432 (Large)
  const int head_dim = 64;
  const int num_heads = D / head_dim;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const bool do_cfg = (req.cfg_scale > 1.001f);
  const int B = do_cfg ? 2 : 1;

  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  int n_blocks = 0;
  std::vector<bool> has_ctx_pre_only;

  for (int i = 0; i < 48; ++i) {
    const std::string bp = sp + "joint_blocks." + std::to_string(i);
    const auto* x_qkv_w = store.find(bp + ".x_block.attn.qkv.weight");
    if (x_qkv_w == nullptr) break;
    ++n_blocks;
    const bool pre_only = (store.find(bp + ".context_block.attn.proj.weight") == nullptr);
    has_ctx_pre_only.push_back(pre_only);

    std::vector<cuda::StreamTensorDesc> descs = {
        Sd3Desc("x_mod_w", store.find(bp + ".x_block.adaLN_modulation.1.weight"), &store),
        Sd3Desc("x_mod_b", store.find(bp + ".x_block.adaLN_modulation.1.bias")),
        Sd3Desc("x_qkv_w", x_qkv_w, &store),
        Sd3Desc("x_qkv_b", store.find(bp + ".x_block.attn.qkv.bias")),
        Sd3Desc("x_qn_w", store.find(bp + ".x_block.attn.ln_q.weight")),
        Sd3Desc("x_kn_w", store.find(bp + ".x_block.attn.ln_k.weight")),
        Sd3Desc("x_proj_w", store.find(bp + ".x_block.attn.proj.weight"), &store),
        Sd3Desc("x_proj_b", store.find(bp + ".x_block.attn.proj.bias")),
        Sd3Desc("x_mlp0_w", store.find(bp + ".x_block.mlp.fc1.weight"), &store),
        Sd3Desc("x_mlp0_b", store.find(bp + ".x_block.mlp.fc1.bias")),
        Sd3Desc("x_mlp2_w", store.find(bp + ".x_block.mlp.fc2.weight"), &store),
        Sd3Desc("x_mlp2_b", store.find(bp + ".x_block.mlp.fc2.bias")),

        Sd3Desc("c_mod_w", store.find(bp + ".context_block.adaLN_modulation.1.weight"), &store),
        Sd3Desc("c_mod_b", store.find(bp + ".context_block.adaLN_modulation.1.bias")),
        Sd3Desc("c_qkv_w", store.find(bp + ".context_block.attn.qkv.weight"), &store),
        Sd3Desc("c_qkv_b", store.find(bp + ".context_block.attn.qkv.bias")),
        Sd3Desc("c_qn_w", store.find(bp + ".context_block.attn.ln_q.weight")),
        Sd3Desc("c_kn_w", store.find(bp + ".context_block.attn.ln_k.weight")),
    };
    if (!pre_only) {
      descs.push_back(Sd3Desc("c_proj_w", store.find(bp + ".context_block.attn.proj.weight"), &store));
      descs.push_back(Sd3Desc("c_proj_b", store.find(bp + ".context_block.attn.proj.bias")));
      descs.push_back(Sd3Desc("c_mlp0_w", store.find(bp + ".context_block.mlp.fc1.weight"), &store));
      descs.push_back(Sd3Desc("c_mlp0_b", store.find(bp + ".context_block.mlp.fc1.bias")));
      descs.push_back(Sd3Desc("c_mlp2_w", store.find(bp + ".context_block.mlp.fc2.weight"), &store));
      descs.push_back(Sd3Desc("c_mlp2_b", store.find(bp + ".context_block.mlp.fc2.bias")));
    }
    streamer.add_block("sd3_joint_" + std::to_string(i), descs);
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

  void* d_x_emb_w = upload_raw(x_emb_w);
  void* d_x_emb_b = upload_raw(x_emb_b);
  void* d_ctx_emb_w = upload_raw(ctx_emb_w);
  void* d_ctx_emb_b = upload_raw(ctx_emb_b);

  const auto* t_mlp0_w = store.find(sp + "t_embedder.mlp.0.weight");
  const auto* t_mlp0_b = store.find(sp + "t_embedder.mlp.0.bias");
  const auto* t_mlp2_w = store.find(sp + "t_embedder.mlp.2.weight");
  const auto* t_mlp2_b = store.find(sp + "t_embedder.mlp.2.bias");
  void* d_tmlp0_w = upload_raw(t_mlp0_w);
  void* d_tmlp0_b = upload_raw(t_mlp0_b);
  void* d_tmlp2_w = upload_raw(t_mlp2_w);
  void* d_tmlp2_b = upload_raw(t_mlp2_b);

  const auto* y_mlp0_w = store.find(sp + "y_embedder.mlp.0.weight");
  const auto* y_mlp0_b = store.find(sp + "y_embedder.mlp.0.bias");
  const auto* y_mlp2_w = store.find(sp + "y_embedder.mlp.2.weight");
  const auto* y_mlp2_b = store.find(sp + "y_embedder.mlp.2.bias");
  void* d_ymlp0_w = upload_raw(y_mlp0_w);
  void* d_ymlp0_b = upload_raw(y_mlp0_b);
  void* d_ymlp2_w = upload_raw(y_mlp2_w);
  void* d_ymlp2_b = upload_raw(y_mlp2_b);

  const auto* fl_mod_w = store.find(sp + "final_layer.adaLN_modulation.1.weight");
  const auto* fl_mod_b = store.find(sp + "final_layer.adaLN_modulation.1.bias");
  const auto* fl_lin_w = store.find(sp + "final_layer.linear.weight");
  const auto* fl_lin_b = store.find(sp + "final_layer.linear.bias");
  void* d_fl_mod_w = upload_raw(fl_mod_w);
  void* d_fl_mod_b = upload_raw(fl_mod_b);
  void* d_fl_lin_w = upload_raw(fl_lin_w);
  void* d_fl_lin_b = upload_raw(fl_lin_b);

  // Center-crop learned 2D pos_embed [1, max_pos*max_pos, D] to [hp, wp, D]
  __half* d_pos_crop = vram_.alloc_typed<__half>(static_cast<size_t>(img_tokens * D), 256);
  if (pos_emb != nullptr) {
    const int total_pe_tokens = static_cast<int>(pos_emb->numel() / D);
    const int pe_grid = static_cast<int>(std::sqrt(static_cast<double>(total_pe_tokens)));
    std::vector<float> pe_full(static_cast<size_t>(total_pe_tokens * D));
    cuda::DequantizeRowCpu(pos_emb->data, pos_emb->dtype, pe_full.data(), total_pe_tokens * D);
    std::vector<uint16_t> pe_crop(static_cast<size_t>(img_tokens * D));
    const int y_off = std::max(0, (pe_grid - hp) / 2);
    const int x_off = std::max(0, (pe_grid - wp) / 2);
    for (int py = 0; py < hp; ++py) {
      for (int px = 0; px < wp; ++px) {
        const int sy = std::min(pe_grid - 1, y_off + py);
        const int sx = std::min(pe_grid - 1, x_off + px);
        const float* src_row = &pe_full[(sy * pe_grid + sx) * D];
        uint16_t* dst_row = &pe_crop[(py * wp + px) * D];
        for (int d = 0; d < D; ++d) dst_row[d] = cuda::FloatToFp16Bits(src_row[d]);
      }
    }
    BD_CUDA_CHECK(cudaMemcpyAsync(d_pos_crop, pe_crop.data(), pe_crop.size() * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
  } else {
    BD_CUDA_CHECK(cudaMemsetAsync(d_pos_crop, 0, img_tokens * D * sizeof(__half),
                                  ctx_.stream_compute()));
  }
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  const size_t ws_reserve =
      std::max<size_t>(160ULL * 1024ULL * 1024ULL,
                       static_cast<size_t>(B * joint_tokens) * (4 * D) * 8);
  streamer.prepare(ws_reserve, req.force_ping_pong);

  // Pre-project context_embedder [B, txt_tokens, 4096] -> [B, txt_tokens, D]
  __half* d_ctx_in = vram_.alloc_typed<__half>(static_cast<size_t>(B * txt_tokens * 4096), 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_ctx_in, cond.cond_context_fp16.data(),
                                txt_tokens * 4096 * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                ctx_.stream_compute()));
  if (do_cfg) {
    BD_CUDA_CHECK(cudaMemcpyAsync(d_ctx_in + txt_tokens * 4096, cond.uncond_context_fp16.data(),
                                  txt_tokens * 4096 * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
  }
  __half* d_ctx_base = vram_.alloc_typed<__half>(static_cast<size_t>(B * txt_tokens * D), 256);
  cuda::launch_fused_quant_gemm_f16(
      d_ctx_in, d_ctx_emb_w, ctx_emb_w->dtype, d_ctx_emb_b,
      ctx_emb_b ? ctx_emb_b->dtype : formats::WeightDType::F32, d_ctx_base, B * txt_tokens, D,
      4096, ctx_.stream_compute());

  float* d_y_pool = vram_.alloc_typed<float>(static_cast<size_t>(B * 2048), 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_y_pool, cond.cond_pooled_fp32.data(), 2048 * sizeof(float),
                                cudaMemcpyHostToDevice, ctx_.stream_compute()));
  if (do_cfg) {
    BD_CUDA_CHECK(cudaMemcpyAsync(d_y_pool + 2048, cond.uncond_pooled_fp32.data(),
                                  2048 * sizeof(float), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
  }

  int steps = std::max(1, req.steps);
  std::vector<float> sigmas = build_flowmatch_sigmas(steps, img_tokens, false);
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
  float* h_t_pin = pinned_.alloc_typed<float>(static_cast<size_t>(B), 16);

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

    for (int bi = 0; bi < B; ++bi) h_t_pin[bi] = sigma_model * 1000.0f;
    float* d_t = vram_.alloc_typed<float>(static_cast<size_t>(B), 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_t, h_t_pin, B * sizeof(float), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
    float* d_sin = vram_.alloc_typed<float>(static_cast<size_t>(B * 256), 256);
    float* d_mid = vram_.alloc_typed<float>(static_cast<size_t>(B * D), 256);
    float* d_cvec = vram_.alloc_typed<float>(static_cast<size_t>(B * D), 256);

    cuda::launch_timestep_embedding_f32(d_t, d_sin, B, 256, 10000.0f, ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f32(
        d_sin, d_tmlp0_w, t_mlp0_w->dtype, d_tmlp0_b,
        t_mlp0_b ? t_mlp0_b->dtype : formats::WeightDType::F32, d_mid, B, D, 256,
        ctx_.stream_compute(), cuda::GemmActivation::SILU);
    cuda::launch_fused_quant_gemm_f32(
        d_mid, d_tmlp2_w, t_mlp2_w->dtype, d_tmlp2_b,
        t_mlp2_b ? t_mlp2_b->dtype : formats::WeightDType::F32, d_cvec, B, D, D,
        ctx_.stream_compute());

    if (d_ymlp0_w != nullptr && d_ymlp2_w != nullptr) {
      cuda::launch_fused_quant_gemm_f32(
          d_y_pool, d_ymlp0_w, y_mlp0_w->dtype, d_ymlp0_b,
          y_mlp0_b ? y_mlp0_b->dtype : formats::WeightDType::F32, d_mid, B, D, 2048,
          ctx_.stream_compute(), cuda::GemmActivation::SILU);
      cuda::launch_fused_quant_gemm_f32(
          d_mid, d_ymlp2_w, y_mlp2_w->dtype, d_ymlp2_b,
          y_mlp2_b ? y_mlp2_b->dtype : formats::WeightDType::F32, d_cvec, B, D, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, /*accumulate=*/true);
    }

    float* d_cvec_silu = vram_.alloc_typed<float>(static_cast<size_t>(B * D), 256);
    cuda::launch_silu_f32(d_cvec, d_cvec_silu, B * D, ctx_.stream_compute());

    const bool skipped = teacache.should_skip_step(step, d_cvec_silu, D, ctx_.stream_compute());
    if (skipped) {
      teacache.apply_cached_output(d_vel, lat_numel, ctx_.stream_compute());
    } else {
      // Patchify 2x2 [B, 16, lat_h, lat_w] -> x_embedder + pos_embed
      float* d_x_rep = vram_.alloc_typed<float>(lat_numel * B, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_x_rep, d_x_lat, lat_numel * sizeof(float),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      if (do_cfg) {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_x_rep + lat_numel, d_x_lat, lat_numel * sizeof(float),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      }
      __half* d_patches = vram_.alloc_typed<__half>(static_cast<size_t>(B * img_tokens * 64), 256);
      cuda::launch_patchify_2x2_f32_to_f16(d_x_rep, d_patches, B, lat_c, lat_h, lat_w,
                                           ctx_.stream_compute());

      __half* d_x = vram_.alloc_typed<__half>(static_cast<size_t>(B * img_tokens * D), 256);
      cuda::launch_fused_quant_gemm_f16(
          d_patches, d_x_emb_w, x_emb_w->dtype, d_x_emb_b,
          x_emb_b ? x_emb_b->dtype : formats::WeightDType::F32, d_x, B * img_tokens, D, 64,
          ctx_.stream_compute());
      for (int b = 0; b < B; ++b) {
        cuda::launch_residual_add_f16(d_x + b * img_tokens * D, d_pos_crop,
                                      d_x + b * img_tokens * D, img_tokens * D,
                                      ctx_.stream_compute());
      }

      __half* d_ctx_cur = vram_.alloc_typed<__half>(static_cast<size_t>(B * txt_tokens * D), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_ctx_cur, d_ctx_base, B * txt_tokens * D * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));

      float* d_x_mod = vram_.alloc_typed<float>(static_cast<size_t>(B * 6 * D), 256);
      float* d_c_mod = vram_.alloc_typed<float>(static_cast<size_t>(B * 6 * D), 256);
      __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(B * joint_tokens * D), 256);
      __half* d_qkv = vram_.alloc_typed<__half>(static_cast<size_t>(B * joint_tokens * 3 * D), 256);
      __half* d_jq = vram_.alloc_typed<__half>(static_cast<size_t>(B * joint_tokens * D), 256);
      __half* d_jk = vram_.alloc_typed<__half>(static_cast<size_t>(B * joint_tokens * D), 256);
      __half* d_jv = vram_.alloc_typed<__half>(static_cast<size_t>(B * joint_tokens * D), 256);
      __half* d_jout = vram_.alloc_typed<__half>(static_cast<size_t>(B * joint_tokens * D), 256);
      __half* d_mlp = vram_.alloc_typed<__half>(static_cast<size_t>(B * joint_tokens * 4 * D), 256);
      __half* d_proj = vram_.alloc_typed<__half>(static_cast<size_t>(B * joint_tokens * D), 256);

      for (int bi = 0; bi < n_blocks; ++bi) {
        auto view = streamer.acquire_block(static_cast<size_t>(bi));
        const bool pre_only = has_ctx_pre_only[bi];
        const int c_mod_Mult = pre_only ? 2 : 6;

        cuda::launch_fused_quant_gemm_f32(
            d_cvec_silu, view.ptr("x_mod_w"), view.desc("x_mod_w")->dtype, view.ptr("x_mod_b"),
            view.desc("x_mod_b") ? view.desc("x_mod_b")->dtype : formats::WeightDType::F32, d_x_mod,
            B, 6 * D, D, ctx_.stream_compute());
        cuda::launch_fused_quant_gemm_f32(
            d_cvec_silu, view.ptr("c_mod_w"), view.desc("c_mod_w")->dtype, view.ptr("c_mod_b"),
            view.desc("c_mod_b") ? view.desc("c_mod_b")->dtype : formats::WeightDType::F32, d_c_mod,
            B, c_mod_Mult * D, D, ctx_.stream_compute());

        // Assemble joint Q, K, V per batch item b in [0..B-1]
        for (int b = 0; b < B; ++b) {
          // Context QKV
          cuda::launch_fused_layernorm_adaln_f16(
              d_ctx_cur + b * txt_tokens * D, nullptr, nullptr, d_c_mod + b * c_mod_Mult * D + D,
              d_c_mod + b * c_mod_Mult * D, d_norm, 1, txt_tokens, D, 1e-6f, ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("c_qkv_w"), view.desc("c_qkv_w")->dtype, view.ptr("c_qkv_b"),
              view.desc("c_qkv_b") ? view.desc("c_qkv_b")->dtype : formats::WeightDType::F32, d_qkv,
              txt_tokens, 3 * D, D, ctx_.stream_compute());

          __half* b_jq = d_jq + b * joint_tokens * D;
          __half* b_jk = d_jk + b * joint_tokens * D;
          __half* b_jv = d_jv + b * joint_tokens * D;
          Sd3SliceColsKernel<<<(txt_tokens * D + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
              d_qkv, b_jq, txt_tokens, 3 * D, 0, D);
          Sd3SliceColsKernel<<<(txt_tokens * D + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
              d_qkv, b_jk, txt_tokens, 3 * D, D, D);
          Sd3SliceColsKernel<<<(txt_tokens * D + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
              d_qkv, b_jv, txt_tokens, 3 * D, 2 * D, D);

          // Image QKV
          cuda::launch_fused_layernorm_adaln_f16(
              d_x + b * img_tokens * D, nullptr, nullptr, d_x_mod + b * 6 * D + D,
              d_x_mod + b * 6 * D, d_norm, 1, img_tokens, D, 1e-6f, ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("x_qkv_w"), view.desc("x_qkv_w")->dtype, view.ptr("x_qkv_b"),
              view.desc("x_qkv_b") ? view.desc("x_qkv_b")->dtype : formats::WeightDType::F32, d_qkv,
              img_tokens, 3 * D, D, ctx_.stream_compute());
          Sd3SliceColsKernel<<<(img_tokens * D + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
              d_qkv, b_jq + txt_tokens * D, img_tokens, 3 * D, 0, D);
          Sd3SliceColsKernel<<<(img_tokens * D + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
              d_qkv, b_jk + txt_tokens * D, img_tokens, 3 * D, D, D);
          Sd3SliceColsKernel<<<(img_tokens * D + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
              d_qkv, b_jv + txt_tokens * D, img_tokens, 3 * D, 2 * D, D);
        }

        // Joint Multimodal FlashAttention-2 [B, joint_tokens, num_heads, head_dim]
        cuda::launch_flash_attention_f16(d_jq, d_jk, d_jv, d_jout, B, joint_tokens, joint_tokens,
                                         num_heads, num_heads, head_dim, attn_scale, false, false,
                                         ctx_.stream_compute());

        for (int b = 0; b < B; ++b) {
          __half* b_jout = d_jout + b * joint_tokens * D;
          // Image post-attn + MLP
          cuda::launch_fused_quant_gemm_f16(
              b_jout + txt_tokens * D, view.ptr("x_proj_w"), view.desc("x_proj_w")->dtype,
              view.ptr("x_proj_b"),
              view.desc("x_proj_b") ? view.desc("x_proj_b")->dtype : formats::WeightDType::F32,
              d_proj, img_tokens, D, D, ctx_.stream_compute());
          cuda::launch_adaln_gated_add_f16(d_x + b * img_tokens * D, d_proj,
                                           d_x_mod + b * 6 * D + 2 * D, d_x + b * img_tokens * D, 1,
                                           img_tokens, D, ctx_.stream_compute());

          cuda::launch_fused_layernorm_adaln_f16(
              d_x + b * img_tokens * D, nullptr, nullptr, d_x_mod + b * 6 * D + 4 * D,
              d_x_mod + b * 6 * D + 3 * D, d_norm, 1, img_tokens, D, 1e-6f, ctx_.stream_compute());
          cuda::launch_fused_quant_gemm_f16(
              d_norm, view.ptr("x_mlp0_w"), view.desc("x_mlp0_w")->dtype, view.ptr("x_mlp0_b"),
              view.desc("x_mlp0_b") ? view.desc("x_mlp0_b")->dtype : formats::WeightDType::F32,
              d_mlp, img_tokens, 4 * D, D, ctx_.stream_compute(), cuda::GemmActivation::GELU_TANH);
          cuda::launch_fused_quant_gemm_f16(
              d_mlp, view.ptr("x_mlp2_w"), view.desc("x_mlp2_w")->dtype, view.ptr("x_mlp2_b"),
              view.desc("x_mlp2_b") ? view.desc("x_mlp2_b")->dtype : formats::WeightDType::F32,
              d_proj, img_tokens, D, 4 * D, ctx_.stream_compute());
          cuda::launch_adaln_gated_add_f16(d_x + b * img_tokens * D, d_proj,
                                           d_x_mod + b * 6 * D + 5 * D, d_x + b * img_tokens * D, 1,
                                           img_tokens, D, ctx_.stream_compute());

          if (!pre_only) {
            cuda::launch_fused_quant_gemm_f16(
                b_jout, view.ptr("c_proj_w"), view.desc("c_proj_w")->dtype, view.ptr("c_proj_b"),
                view.desc("c_proj_b") ? view.desc("c_proj_b")->dtype : formats::WeightDType::F32,
                d_proj, txt_tokens, D, D, ctx_.stream_compute());
            cuda::launch_adaln_gated_add_f16(d_ctx_cur + b * txt_tokens * D, d_proj,
                                             d_c_mod + b * 6 * D + 2 * D,
                                             d_ctx_cur + b * txt_tokens * D, 1, txt_tokens, D,
                                             ctx_.stream_compute());
            cuda::launch_fused_layernorm_adaln_f16(
                d_ctx_cur + b * txt_tokens * D, nullptr, nullptr, d_c_mod + b * 6 * D + 4 * D,
                d_c_mod + b * 6 * D + 3 * D, d_norm, 1, txt_tokens, D, 1e-6f,
                ctx_.stream_compute());
            cuda::launch_fused_quant_gemm_f16(
                d_norm, view.ptr("c_mlp0_w"), view.desc("c_mlp0_w")->dtype, view.ptr("c_mlp0_b"),
                view.desc("c_mlp0_b") ? view.desc("c_mlp0_b")->dtype : formats::WeightDType::F32,
                d_mlp, txt_tokens, 4 * D, D, ctx_.stream_compute(),
                cuda::GemmActivation::GELU_TANH);
            cuda::launch_fused_quant_gemm_f16(
                d_mlp, view.ptr("c_mlp2_w"), view.desc("c_mlp2_w")->dtype, view.ptr("c_mlp2_b"),
                view.desc("c_mlp2_b") ? view.desc("c_mlp2_b")->dtype : formats::WeightDType::F32,
                d_proj, txt_tokens, D, 4 * D, ctx_.stream_compute());
            cuda::launch_adaln_gated_add_f16(d_ctx_cur + b * txt_tokens * D, d_proj,
                                             d_c_mod + b * 6 * D + 5 * D,
                                             d_ctx_cur + b * txt_tokens * D, 1, txt_tokens, D,
                                             ctx_.stream_compute());
          }
        }

        streamer.release_block(static_cast<size_t>(bi));
      }

      // Final layer unpatchify + CFG combination
      float* d_out_b = vram_.alloc_typed<float>(lat_numel * B, 256);
      for (int b = 0; b < B; ++b) {
        cuda::launch_fused_quant_gemm_f32(
            d_cvec_silu + b * D, d_fl_mod_w, fl_mod_w->dtype, d_fl_mod_b,
            fl_mod_b ? fl_mod_b->dtype : formats::WeightDType::F32, d_x_mod, 1, 2 * D, D,
            ctx_.stream_compute());
        cuda::launch_fused_layernorm_adaln_f16(d_x + b * img_tokens * D, nullptr, nullptr,
                                               d_x_mod + D, d_x_mod, d_norm, 1, img_tokens, D,
                                               1e-6f, ctx_.stream_compute());
        cuda::launch_fused_quant_gemm_f16(
            d_norm, d_fl_lin_w, fl_lin_w->dtype, d_fl_lin_b,
            fl_lin_b ? fl_lin_b->dtype : formats::WeightDType::F32, d_patches, img_tokens, 64, D,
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

void Sd3Pipeline::run_stage3_tiled_vae(formats::ModelTensorStore& store,
                                       const GenerationRequest& req,
                                       const std::vector<float>& host_latents, int lat_c, int lat_h,
                                       int lat_w, std::vector<uint8_t>& rgb8_out) {
  // SD3.5 16-channel VAE constants: scale_factor = 1.5305, shift_factor = 0.0609
  std::string vae_file = req.vae_path;
  if (vae_file.empty() && store.find("first_stage_model.decoder.conv_in.weight") == nullptr &&
      store.find("decoder.conv_in.weight") == nullptr) {
    vae_file = FindCompanionBySubtype("", req.model_path, formats::ModelArch::COMPONENT_VAE,
                                      "flux-16ch");
  }
  if (!vae_file.empty()) {
    formats::ModelTensorStore ext_vae;
    ext_vae.add_file(vae_file);
    execute_kl_vae_decoder_gpu(ext_vae, host_latents, lat_c, lat_h, lat_w, 1.5305f, 0.0609f, false,
                               rgb8_out);
    ext_vae.close_all();
    return;
  }
  execute_kl_vae_decoder_gpu(store, host_latents, lat_c, lat_h, lat_w, 1.5305f, 0.0609f, false,
                             rgb8_out);
}

}  // namespace betterdiff::pipelines
