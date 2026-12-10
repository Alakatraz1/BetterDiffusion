#include "betterdiff/pipelines/flux_pipeline.hpp"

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

cuda::StreamTensorDesc FluxDesc(const std::string& key, const formats::TensorInfo* ti) {
  cuda::StreamTensorDesc d;
  d.key = key;
  if (ti != nullptr) {
    d.dtype = ti->dtype;
    d.shape = ti->shape;
    d.mmap_src = ti->data;
    d.byte_size = ti->byte_size;
  }
  return d;
}

__global__ void SliceRows2DKernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                  int rows, int src_stride, int col_offset, int copy_cols) {
  const int64_t total = static_cast<int64_t>(rows) * copy_cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / copy_cols);
  const int c = static_cast<int>(idx % copy_cols);
  dst[idx] = src[static_cast<int64_t>(r) * src_stride + col_offset + c];
}

void SliceColsF16(const __half* d_src, __half* d_dst, int rows, int src_stride, int col_offset,
                  int copy_cols, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(rows) * copy_cols;
  if (total <= 0) return;
  SliceRows2DKernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_src, d_dst, rows, src_stride, col_offset, copy_cols);
}

__global__ void ConcatCols2DKernel(const __half* __restrict__ a, int cols_a,
                                   const __half* __restrict__ b, int cols_b,
                                   __half* __restrict__ dst, int rows) {
  const int tot_cols = cols_a + cols_b;
  const int64_t total = static_cast<int64_t>(rows) * tot_cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / tot_cols);
  const int c = static_cast<int>(idx % tot_cols);
  if (c < cols_a) {
    dst[idx] = a[static_cast<int64_t>(r) * cols_a + c];
  } else {
    dst[idx] = b[static_cast<int64_t>(r) * cols_b + (c - cols_a)];
  }
}

}  // namespace

FluxPipeline::FluxPipeline(formats::ModelArch arch, cuda::CudaContext& ctx, core::VramArena& vram,
                           core::PinnedHostArena& pinned)
    : PipelineBase(ctx, vram, pinned),
      arch_(arch),
      clip_tokenizer_(tokenizers::BpeFlavor::CLIP) {}

CachedConditioning FluxPipeline::run_stage1_encode(formats::ModelTensorStore& store,
                                                   const GenerationRequest& req) {
  if (!clip_tokenizer_.is_loaded()) {
    for (const auto& g : store.gguf_files()) {
      if (clip_tokenizer_.load_from_gguf(*g)) break;
    }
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
  }
  if (!t5_tokenizer_.is_loaded()) {
    fs::path dir = req.t5_path.empty() ? fs::path(req.model_path).parent_path()
                                       : fs::path(req.t5_path).parent_path();
    if (!dir.empty() && fs::exists(dir / "spiece.model")) {
      t5_tokenizer_.load_spiece_model((dir / "spiece.model").string());
    } else if (!dir.empty() && fs::exists(dir / "tokenizer.json")) {
      t5_tokenizer_.load_hf_tokenizer_json((dir / "tokenizer.json").string());
    } else {
      t5_tokenizer_.init_synthetic_fallback();
    }
  }

  CachedConditioning out;

  // 1. Stream CLIP-L to obtain 768-dim pooled vector, then immediately wipe VRAM!
  {
    const std::string clip_file = FindCompanionBySubtype(
        req.clip_l_path, req.model_path, formats::ModelArch::COMPONENT_CLIP, "clip-l", "clip_l");
    formats::ModelTensorStore ext_clip;
    formats::ModelTensorStore* clip_src = &store;
    if (!clip_file.empty()) {
      ext_clip.add_file(clip_file);
      clip_src = &ext_clip;
    }
    ClipEncoderConfig ccfg;
    ccfg.hidden_dim = 768;
    ccfg.num_layers = 12;
    ccfg.num_heads = 12;
    ccfg.quick_gelu = true;
    ccfg.clip_skip = 1;
    const auto ctoks = clip_tokenizer_.encode(req.prompt, 77, 49407);
    std::vector<float> c_hid;
    execute_clip_encoder_gpu(*clip_src, ccfg, ctoks, c_hid, out.cond_pooled_fp32);
    ext_clip.close_all();
    vram_.reset_stage();
    pinned_.reset();
  }
  out.pooled_dim = static_cast<int>(out.cond_pooled_fp32.size());

  // 2. Stream T5-XXL (256 tokens for schnell / 512 tokens for dev) inside reclaimed VramArena!
  {
    const std::string t5_file = FindCompanionBySubtype(
        req.t5_path, req.model_path, formats::ModelArch::COMPONENT_T5, "t5-xxl", "t5");
    formats::ModelTensorStore ext_t5;
    formats::ModelTensorStore* t5_src = &store;
    if (!t5_file.empty()) {
      ext_t5.add_file(t5_file);
      t5_src = &ext_t5;
      if (!t5_tokenizer_.is_loaded()) {
        for (const auto& g : ext_t5.gguf_files()) {
          if (t5_tokenizer_.load_from_gguf(*g)) break;
        }
      }
    }
    const size_t t5_seq = 256;
    const auto t5_ids = t5_tokenizer_.encode(req.prompt, t5_seq, true);
    std::vector<float> t5_hid;
    execute_t5_encoder_gpu(*t5_src, t5_ids, t5_hid);
    ext_t5.close_all();

    out.seq_len = static_cast<int>(t5_seq);
    out.context_dim = static_cast<int>(t5_hid.size() / t5_seq);
    out.cond_context_fp16.resize(t5_hid.size());
    for (size_t i = 0; i < t5_hid.size(); ++i) {
      out.cond_context_fp16[i] = cuda::FloatToFp16Bits(t5_hid[i]);
    }
  }
  return out;
}

void FluxPipeline::run_stage2_denoise(formats::ModelTensorStore& store,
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

  const std::string fp =
      (store.find("model.diffusion_model.img_in.weight") != nullptr) ? "model.diffusion_model."
                                                                     : "";

  const auto* img_in_w = store.find(fp + "img_in.weight");
  const auto* img_in_b = store.find(fp + "img_in.bias");
  const auto* txt_in_w = store.find(fp + "txt_in.weight");
  const auto* txt_in_b = store.find(fp + "txt_in.bias");
  if (img_in_w == nullptr || txt_in_w == nullptr) {
    throw std::runtime_error("FLUX img_in / txt_in weights missing in checkpoint");
  }

  const int D = static_cast<int>(img_in_w->shape[0]);  // 3072 for FLUX.1
  const int patch_dim = static_cast<int>(img_in_w->shape[1]);
  const int head_dim = 128;
  const int num_heads = D / head_dim;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // Register all Double-Stream MMDiT blocks and Single-Stream DiT blocks with Scaled FP8 + LoRA
  RuntimeAdapterManager adapters;
  adapters.add_adapters_from_request(req);
  const std::vector<std::string> kDblTargets = {"img_attn.qkv", "img_attn.proj", "img_mlp.0",
                                                "img_mlp.2",    "txt_attn.qkv",  "txt_attn.proj",
                                                "txt_mlp.0",    "txt_mlp.2"};
  const std::vector<std::string> kSglTargets = {"linear1", "linear2"};
  std::vector<std::unordered_map<std::string, std::vector<RuntimeAdapterManager::AdapterOp>>>
      dbl_adapters(32), sgl_adapters(64);

  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  int n_double = 0;
  for (int i = 0; i < 32; ++i) {
    const std::string bp = fp + "double_blocks." + std::to_string(i);
    const std::string short_bp = "double_blocks." + std::to_string(i);
    const auto* iqkv_w =
        store.find_any({bp + ".img_attn.qkv.weight", bp + ".img_attn_qkv.weight"});
    if (iqkv_w == nullptr) break;
    ++n_double;

    std::vector<cuda::StreamTensorDesc> descs = {
        MakeScaledLinearDesc("img_mod_w", store, short_bp + ".img_mod.lin"),
        FluxDesc("img_mod_b", store.find(bp + ".img_mod.lin.bias")),
        iqkv_w == store.find(bp + ".img_attn_qkv.weight")
            ? MakeScaledLinearDesc("img_qkv_w", store, short_bp + ".img_attn_qkv")
            : MakeScaledLinearDesc("img_qkv_w", store, short_bp + ".img_attn.qkv"),
        FluxDesc("img_qkv_b", store.find(bp + ".img_attn.qkv.bias")),
        FluxDesc("img_qn_w", store.find_any({bp + ".img_attn.norm.query_norm.scale",
                                             bp + ".img_attn.norm.query_norm.weight"})),
        FluxDesc("img_kn_w", store.find_any({bp + ".img_attn.norm.key_norm.scale",
                                             bp + ".img_attn.norm.key_norm.weight"})),
        MakeScaledLinearDesc("img_proj_w", store, short_bp + ".img_attn.proj"),
        FluxDesc("img_proj_b", store.find(bp + ".img_attn.proj.bias")),
        MakeScaledLinearDesc("img_mlp0_w", store, short_bp + ".img_mlp.0"),
        FluxDesc("img_mlp0_b", store.find(bp + ".img_mlp.0.bias")),
        MakeScaledLinearDesc("img_mlp2_w", store, short_bp + ".img_mlp.2"),
        FluxDesc("img_mlp2_b", store.find(bp + ".img_mlp.2.bias")),

        MakeScaledLinearDesc("txt_mod_w", store, short_bp + ".txt_mod.lin"),
        FluxDesc("txt_mod_b", store.find(bp + ".txt_mod.lin.bias")),
        MakeScaledLinearDesc("txt_qkv_w", store, short_bp + ".txt_attn.qkv"),
        FluxDesc("txt_qkv_b", store.find(bp + ".txt_attn.qkv.bias")),
        FluxDesc("txt_qn_w", store.find_any({bp + ".txt_attn.norm.query_norm.scale",
                                             bp + ".txt_attn.norm.query_norm.weight"})),
        FluxDesc("txt_kn_w", store.find_any({bp + ".txt_attn.norm.key_norm.scale",
                                             bp + ".txt_attn.norm.key_norm.weight"})),
        MakeScaledLinearDesc("txt_proj_w", store, short_bp + ".txt_attn.proj"),
        FluxDesc("txt_proj_b", store.find(bp + ".txt_attn.proj.bias")),
        MakeScaledLinearDesc("txt_mlp0_w", store, short_bp + ".txt_mlp.0"),
        FluxDesc("txt_mlp0_b", store.find(bp + ".txt_mlp.0.bias")),
        MakeScaledLinearDesc("txt_mlp2_w", store, short_bp + ".txt_mlp.2"),
        FluxDesc("txt_mlp2_b", store.find(bp + ".txt_mlp.2.bias")),
    };
    adapters.register_for_block(short_bp, kDblTargets, {"lora_unet_" + short_bp}, descs,
                                dbl_adapters[i], i, true);
    streamer.add_block("flux_double_" + std::to_string(i), descs);
  }

  int n_single = 0;
  int single_mlp_dim = D * 4;
  for (int i = 0; i < 64; ++i) {
    const std::string sp = fp + "single_blocks." + std::to_string(i);
    const std::string short_sp = "single_blocks." + std::to_string(i);
    const auto* lin1_w = store.find(sp + ".linear1.weight");
    if (lin1_w == nullptr) break;
    ++n_single;
    single_mlp_dim = static_cast<int>(lin1_w->shape[0]) - 3 * D;

    std::vector<cuda::StreamTensorDesc> descs = {
        MakeScaledLinearDesc("mod_w", store, short_sp + ".modulation.lin"),
        FluxDesc("mod_b", store.find(sp + ".modulation.lin.bias")),
        MakeScaledLinearDesc("lin1_w", store, short_sp + ".linear1"),
        FluxDesc("lin1_b", store.find(sp + ".linear1.bias")),
        MakeScaledLinearDesc("lin2_w", store, short_sp + ".linear2"),
        FluxDesc("lin2_b", store.find(sp + ".linear2.bias")),
        FluxDesc("qn_w", store.find_any({sp + ".norm.query_norm.scale",
                                         sp + ".norm.query_norm.weight"})),
        FluxDesc("kn_w", store.find_any(
                             {sp + ".norm.key_norm.scale", sp + ".norm.key_norm.weight"})),
    };
    adapters.register_for_block(short_sp, kSglTargets, {"lora_unet_" + short_sp}, descs,
                                sgl_adapters[i], 100 + i, true);
    streamer.add_block("flux_single_" + std::to_string(i), descs);
  }
  set_adapted_layers_count(adapters.matched_count());

  // Upload tiny input/output embedders (~25 MB)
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

  const auto* t_in0_w = store.find(fp + "time_in.in_layer.weight");
  const auto* t_in0_b = store.find(fp + "time_in.in_layer.bias");
  const auto* t_in2_w = store.find(fp + "time_in.out_layer.weight");
  const auto* t_in2_b = store.find(fp + "time_in.out_layer.bias");
  void* d_tin0_w = upload_raw(t_in0_w);
  void* d_tin0_b = upload_raw(t_in0_b);
  void* d_tin2_w = upload_raw(t_in2_w);
  void* d_tin2_b = upload_raw(t_in2_b);

  const auto* v_in0_w = store.find(fp + "vector_in.in_layer.weight");
  const auto* v_in0_b = store.find(fp + "vector_in.in_layer.bias");
  const auto* v_in2_w = store.find(fp + "vector_in.out_layer.weight");
  const auto* v_in2_b = store.find(fp + "vector_in.out_layer.bias");
  void* d_vin0_w = upload_raw(v_in0_w);
  void* d_vin0_b = upload_raw(v_in0_b);
  void* d_vin2_w = upload_raw(v_in2_w);
  void* d_vin2_b = upload_raw(v_in2_b);

  const auto* g_in0_w = store.find(fp + "guidance_in.in_layer.weight");
  const auto* g_in0_b = store.find(fp + "guidance_in.in_layer.bias");
  const auto* g_in2_w = store.find(fp + "guidance_in.out_layer.weight");
  const auto* g_in2_b = store.find(fp + "guidance_in.out_layer.bias");
  void* d_gin0_w = upload_raw(g_in0_w);
  void* d_gin0_b = upload_raw(g_in0_b);
  void* d_gin2_w = upload_raw(g_in2_w);
  void* d_gin2_b = upload_raw(g_in2_b);

  const auto* fl_mod_w = store.find(fp + "final_layer.adaLN_modulation.1.weight");
  const auto* fl_mod_b = store.find(fp + "final_layer.adaLN_modulation.1.bias");
  const auto* fl_lin_w = store.find(fp + "final_layer.linear.weight");
  const auto* fl_lin_b = store.find(fp + "final_layer.linear.bias");
  void* d_fl_mod_w = upload_raw(fl_mod_w);
  void* d_fl_mod_b = upload_raw(fl_mod_b);
  void* d_fl_lin_w = upload_raw(fl_lin_w);
  void* d_fl_lin_b = upload_raw(fl_lin_b);
  adapters.finalize_vram(vram_, pinned_, ctx_.stream_compute());
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  const auto img_in_desc = MakeScaledLinearDesc("img_in", store, "img_in");
  const auto txt_in_desc = MakeScaledLinearDesc("txt_in", store, "txt_in");
  const auto fl_lin_desc = MakeScaledLinearDesc("fl_lin", store, "final_layer.linear");

  // Reserve Stage 2 activation scratchpad (~220 MB even at 1024x1024!) and prepare PingPongStreamer!
  const size_t ws_reserve =
      std::max<size_t>(160ULL * 1024ULL * 1024ULL,
                       static_cast<size_t>(joint_tokens) * (3 * D + single_mlp_dim) * 8);
  streamer.prepare(ws_reserve, req.force_ping_pong);

  // Build 3D RoPE position IDs [txt_tokens + img_tokens, 3]:
  //   text tokens: (0, 0, 0)
  //   image tokens: (0, py, px)
  std::vector<int32_t> pos_ids(static_cast<size_t>(joint_tokens * 3), 0);
  for (int py = 0; py < hp; ++py) {
    for (int px = 0; px < wp; ++px) {
      const int idx = txt_tokens + py * wp + px;
      pos_ids[idx * 3 + 0] = 0;
      pos_ids[idx * 3 + 1] = py;
      pos_ids[idx * 3 + 2] = px;
    }
  }
  int32_t* d_pos_ids = AllocAndUploadPinnedAsync(vram_, pinned_, pos_ids.data(), pos_ids.size(),
                                                 ctx_.stream_compute());

  // Project T5 text embeddings once through txt_in [txt_tokens, ctx_dim] -> [txt_tokens, D]!
  __half* d_t5_raw = vram_.alloc_typed<__half>(cond.cond_context_fp16.size(), 256);
  UploadPinnedBytesAsync(pinned_, d_t5_raw, cond.cond_context_fp16.data(),
                         cond.cond_context_fp16.size() * sizeof(uint16_t), ctx_.stream_compute());
  __half* d_txt_base = vram_.alloc_typed<__half>(static_cast<size_t>(txt_tokens * D), 256);
  cuda::launch_fused_quant_gemm_f16(
      d_t5_raw, d_txt_in_w, txt_in_w->dtype, d_txt_in_b,
      txt_in_b ? txt_in_b->dtype : formats::WeightDType::F32, d_txt_base, txt_tokens, D,
      cond.context_dim, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
      txt_in_desc.weight_scale);

  float* d_vec_cond = nullptr;
  if (!cond.cond_pooled_fp32.empty()) {
    d_vec_cond = AllocAndUploadPinnedAsync(vram_, pinned_, cond.cond_pooled_fp32.data(),
                                           cond.cond_pooled_fp32.size(), ctx_.stream_compute());
  }

  // Initial FlowMatch noise x_0 ~ N(0, I) or img2img blend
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
  float* d_x_lat = AllocAndUploadPinnedAsync(vram_, pinned_, init_noise.data(), lat_numel,
                                             ctx_.stream_compute());
  float* d_vel = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_denoised_est = vram_.alloc_typed<float>(lat_numel, 256);

  TeaCache teacache(req.teacache_thresh);
  teacache.configure(req.enable_teacache, req.teacache_thresh);
  teacache.reset(steps, lat_numel, vram_);

  const size_t step_mark = vram_.mark();

  for (int step = start_step; step < steps; ++step) {
    if (core::LifecycleManager::instance().is_abort_requested()) {
      break;
    }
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

    // Compute conditioning vector `vec [1, D]` = time_in(t*1000) + vector_in(clip_pool) + guidance_in(cfg*1000)
    float t_scaled = sigma_model * 1000.0f;
    float* d_t_scalar = vram_.alloc_typed<float>(1, 256);
    UploadPinnedBytesAsync(pinned_, d_t_scalar, &t_scaled, sizeof(float), ctx_.stream_compute());
    float* d_sin256 = vram_.alloc_typed<float>(256, 256);
    float* d_vec = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
    float* d_mlp_mid = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);

    cuda::launch_timestep_embedding_f32(d_t_scalar, d_sin256, 1, 256, 10000.0f,
                                        ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f32(
        d_sin256, d_tin0_w, t_in0_w->dtype, d_tin0_b,
        t_in0_b ? t_in0_b->dtype : formats::WeightDType::F32, d_mlp_mid, 1, D, 256,
        ctx_.stream_compute(), cuda::GemmActivation::SILU);
    cuda::launch_fused_quant_gemm_f32(
        d_mlp_mid, d_tin2_w, t_in2_w->dtype, d_tin2_b,
        t_in2_b ? t_in2_b->dtype : formats::WeightDType::F32, d_vec, 1, D, D,
        ctx_.stream_compute());

    if (d_vec_cond != nullptr && d_vin0_w != nullptr && d_vin2_w != nullptr) {
      cuda::launch_fused_quant_gemm_f32(
          d_vec_cond, d_vin0_w, v_in0_w->dtype, d_vin0_b,
          v_in0_b ? v_in0_b->dtype : formats::WeightDType::F32, d_mlp_mid, 1, D, cond.pooled_dim,
          ctx_.stream_compute(), cuda::GemmActivation::SILU);
      cuda::launch_fused_quant_gemm_f32(
          d_mlp_mid, d_vin2_w, v_in2_w->dtype, d_vin2_b,
          v_in2_b ? v_in2_b->dtype : formats::WeightDType::F32, d_vec, 1, D, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, /*accumulate=*/true);
    }

    if (d_gin0_w != nullptr && d_gin2_w != nullptr) {
      float g_scaled = std::max(1.0f, req.cfg_scale) * 1000.0f;
      UploadPinnedBytesAsync(pinned_, d_t_scalar, &g_scaled, sizeof(float), ctx_.stream_compute());
      cuda::launch_timestep_embedding_f32(d_t_scalar, d_sin256, 1, 256, 10000.0f,
                                          ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f32(
          d_sin256, d_gin0_w, g_in0_w->dtype, d_gin0_b,
          g_in0_b ? g_in0_b->dtype : formats::WeightDType::F32, d_mlp_mid, 1, D, 256,
          ctx_.stream_compute(), cuda::GemmActivation::SILU);
      cuda::launch_fused_quant_gemm_f32(
          d_mlp_mid, d_gin2_w, g_in2_w->dtype, d_gin2_b,
          g_in2_b ? g_in2_b->dtype : formats::WeightDType::F32, d_vec, 1, D, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, /*accumulate=*/true);
    }

    float* d_vec_silu = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
    cuda::launch_silu_f32(d_vec, d_vec_silu, D, ctx_.stream_compute());

    const bool skipped = teacache.should_skip_step(step, d_vec_silu, D, ctx_.stream_compute());
    if (skipped) {
      teacache.apply_cached_output(d_vel, lat_numel, ctx_.stream_compute());
    } else {
      // Patchify 2x2 [1, 16, lat_h, lat_w] -> [img_tokens, 64] -> img_in -> [img_tokens, D]
      __half* d_patches =
          vram_.alloc_typed<__half>(static_cast<size_t>(img_tokens * patch_dim), 256);
      cuda::launch_patchify_2x2_f32_to_f16(d_x_lat, d_patches, 1, lat_c, lat_h, lat_w,
                                           ctx_.stream_compute());

      __half* d_img = vram_.alloc_typed<__half>(static_cast<size_t>(img_tokens * D), 256);
      __half* d_txt = vram_.alloc_typed<__half>(static_cast<size_t>(txt_tokens * D), 256);
      cuda::launch_fused_quant_gemm_f16(
          d_patches, d_img_in_w, img_in_w->dtype, d_img_in_b,
          img_in_b ? img_in_b->dtype : formats::WeightDType::F32, d_img, img_tokens, D, patch_dim,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, img_in_desc.weight_scale);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_txt, d_txt_base, txt_tokens * D * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));

      // Shared scratchpads for Double & Single Stream DiT blocks
      float* d_mod_img = vram_.alloc_typed<float>(static_cast<size_t>(6 * D), 256);
      float* d_mod_txt = vram_.alloc_typed<float>(static_cast<size_t>(6 * D), 256);
      float* d_qn_f32 = vram_.alloc_typed<float>(head_dim, 256);
      float* d_kn_f32 = vram_.alloc_typed<float>(head_dim, 256);

      __half* d_joint_q = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_joint_k = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_joint_v = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_joint_attn = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_norm_buf = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_qkv_wide =
          vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * (3 * D + single_mlp_dim)),
                                    256);
      __half* d_mlp_buf =
          vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * single_mlp_dim), 256);
      __half* d_proj_out = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      __half* d_ad_tmp =
          adapters.empty() ? nullptr
                           : vram_.alloc_typed<__half>(
                                 static_cast<size_t>(joint_tokens) * adapters.max_rank(), 256);

      // 1. Execute Double-Stream MMDiT Blocks
      for (int bi = 0; bi < n_double; ++bi) {
        auto view = streamer.acquire_block(static_cast<size_t>(bi));

        // 6-way AdaLN modulations: [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
        const auto* imb = view.desc("img_mod_b");
        const auto* tmb = view.desc("txt_mod_b");
        cuda::launch_fused_quant_gemm_f32(
            d_vec_silu, view.ptr("img_mod_w"), view.desc("img_mod_w")->dtype, view.ptr("img_mod_b"),
            imb ? imb->dtype : formats::WeightDType::F32, d_mod_img, 1, 6 * D, D,
            ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("img_mod_w")->weight_scale);
        cuda::launch_fused_quant_gemm_f32(
            d_vec_silu, view.ptr("txt_mod_w"), view.desc("txt_mod_w")->dtype, view.ptr("txt_mod_b"),
            tmb ? tmb->dtype : formats::WeightDType::F32, d_mod_txt, 1, 6 * D, D,
            ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("txt_mod_w")->weight_scale);

        // Text QKV -> head rows [0 .. txt_tokens-1] of d_joint_{q,k,v}
        cuda::launch_fused_layernorm_adaln_f16(d_txt, nullptr, nullptr, d_mod_txt + D, d_mod_txt,
                                               d_norm_buf, 1, txt_tokens, D, 1e-6f,
                                               ctx_.stream_compute());
        const auto* tqkvb = view.desc("txt_qkv_b");
        cuda::launch_fused_quant_gemm_f16(
            d_norm_buf, view.ptr("txt_qkv_w"), view.desc("txt_qkv_w")->dtype, view.ptr("txt_qkv_b"),
            tqkvb ? tqkvb->dtype : formats::WeightDType::F32, d_qkv_wide, txt_tokens, 3 * D, D,
            ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("txt_qkv_w")->weight_scale);
        adapters.apply_streamed(view, dbl_adapters[bi], "txt_attn.qkv", d_norm_buf, d_qkv_wide,
                                d_ad_tmp, d_mlp_buf, txt_tokens, 3 * D, D, ctx_.stream_compute());
        SliceColsF16(d_qkv_wide, d_joint_q, txt_tokens, 3 * D, 0, D, ctx_.stream_compute());
        SliceColsF16(d_qkv_wide, d_joint_k, txt_tokens, 3 * D, D, D, ctx_.stream_compute());
        SliceColsF16(d_qkv_wide, d_joint_v, txt_tokens, 3 * D, 2 * D, D, ctx_.stream_compute());

        if (view.has("txt_qn_w")) {
          cuda::launch_dequantize_to_fp32(view.ptr("txt_qn_w"), view.desc("txt_qn_w")->dtype,
                                          d_qn_f32, head_dim, ctx_.stream_compute());
          cuda::launch_qk_rmsnorm_f16(d_joint_q, d_qn_f32, txt_tokens * num_heads, head_dim, 1e-6f,
                                      ctx_.stream_compute());
        }
        if (view.has("txt_kn_w")) {
          cuda::launch_dequantize_to_fp32(view.ptr("txt_kn_w"), view.desc("txt_kn_w")->dtype,
                                          d_kn_f32, head_dim, ctx_.stream_compute());
          cuda::launch_qk_rmsnorm_f16(d_joint_k, d_kn_f32, txt_tokens * num_heads, head_dim, 1e-6f,
                                      ctx_.stream_compute());
        }

        // Image QKV -> tail rows [txt_tokens .. joint_tokens-1] of d_joint_{q,k,v}
        cuda::launch_fused_layernorm_adaln_f16(d_img, nullptr, nullptr, d_mod_img + D, d_mod_img,
                                               d_norm_buf, 1, img_tokens, D, 1e-6f,
                                               ctx_.stream_compute());
        const auto* iqkvb = view.desc("img_qkv_b");
        cuda::launch_fused_quant_gemm_f16(
            d_norm_buf, view.ptr("img_qkv_w"), view.desc("img_qkv_w")->dtype, view.ptr("img_qkv_b"),
            iqkvb ? iqkvb->dtype : formats::WeightDType::F32, d_qkv_wide, img_tokens, 3 * D, D,
            ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("img_qkv_w")->weight_scale);
        adapters.apply_streamed(view, dbl_adapters[bi], "img_attn.qkv", d_norm_buf, d_qkv_wide,
                                d_ad_tmp, d_mlp_buf, img_tokens, 3 * D, D, ctx_.stream_compute());
        __half* d_iq = d_joint_q + txt_tokens * D;
        __half* d_ik = d_joint_k + txt_tokens * D;
        __half* d_iv = d_joint_v + txt_tokens * D;
        SliceColsF16(d_qkv_wide, d_iq, img_tokens, 3 * D, 0, D, ctx_.stream_compute());
        SliceColsF16(d_qkv_wide, d_ik, img_tokens, 3 * D, D, D, ctx_.stream_compute());
        SliceColsF16(d_qkv_wide, d_iv, img_tokens, 3 * D, 2 * D, D, ctx_.stream_compute());

        if (view.has("img_qn_w")) {
          cuda::launch_dequantize_to_fp32(view.ptr("img_qn_w"), view.desc("img_qn_w")->dtype,
                                          d_qn_f32, head_dim, ctx_.stream_compute());
          cuda::launch_qk_rmsnorm_f16(d_iq, d_qn_f32, img_tokens * num_heads, head_dim, 1e-6f,
                                      ctx_.stream_compute());
        }
        if (view.has("img_kn_w")) {
          cuda::launch_dequantize_to_fp32(view.ptr("img_kn_w"), view.desc("img_kn_w")->dtype,
                                          d_kn_f32, head_dim, ctx_.stream_compute());
          cuda::launch_qk_rmsnorm_f16(d_ik, d_kn_f32, img_tokens * num_heads, head_dim, 1e-6f,
                                      ctx_.stream_compute());
        }

        // Apply 3D Axial RoPE [16, 56, 56] (theta=10000) and Joint Multimodal FlashAttention-2!
        cuda::launch_rope_3d_inplace_f16(d_joint_q, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                         16, 56, 56, 10000.0f, ctx_.stream_compute());
        cuda::launch_rope_3d_inplace_f16(d_joint_k, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                         16, 56, 56, 10000.0f, ctx_.stream_compute());
        cuda::launch_flash_attention_f16(d_joint_q, d_joint_k, d_joint_v, d_joint_attn, 1,
                                         joint_tokens, joint_tokens, num_heads, num_heads, head_dim,
                                         attn_scale, false, false, ctx_.stream_compute());

        // Split attention output -> proj + AdaLN gated residual + MLP for txt & img!
        const auto* tpb = view.desc("txt_proj_b");
        cuda::launch_fused_quant_gemm_f16(
            d_joint_attn, view.ptr("txt_proj_w"), view.desc("txt_proj_w")->dtype,
            view.ptr("txt_proj_b"), tpb ? tpb->dtype : formats::WeightDType::F32, d_proj_out,
            txt_tokens, D, D, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("txt_proj_w")->weight_scale);
        adapters.apply_streamed(view, dbl_adapters[bi], "txt_attn.proj", d_joint_attn, d_proj_out,
                                d_ad_tmp, d_mlp_buf, txt_tokens, D, D, ctx_.stream_compute());
        cuda::launch_adaln_gated_add_f16(d_txt, d_proj_out, d_mod_txt + 2 * D, d_txt, 1, txt_tokens,
                                         D, ctx_.stream_compute());

        cuda::launch_fused_layernorm_adaln_f16(d_txt, nullptr, nullptr, d_mod_txt + 4 * D,
                                               d_mod_txt + 3 * D, d_norm_buf, 1, txt_tokens, D,
                                               1e-6f, ctx_.stream_compute());
        const auto* tm0b = view.desc("txt_mlp0_b");
        const auto* tm2b = view.desc("txt_mlp2_b");
        const int mlp_d = static_cast<int>(view.desc("txt_mlp0_w")->shape[0]);
        cuda::launch_fused_quant_gemm_f16(
            d_norm_buf, view.ptr("txt_mlp0_w"), view.desc("txt_mlp0_w")->dtype,
            view.ptr("txt_mlp0_b"), tm0b ? tm0b->dtype : formats::WeightDType::F32, d_mlp_buf,
            txt_tokens, mlp_d, D, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("txt_mlp0_w")->weight_scale);
        adapters.apply_streamed(view, dbl_adapters[bi], "txt_mlp.0", d_norm_buf, d_mlp_buf,
                                d_ad_tmp, d_qkv_wide, txt_tokens, mlp_d, D, ctx_.stream_compute());
        cuda::launch_gelu_f16(d_mlp_buf, d_mlp_buf, static_cast<int64_t>(txt_tokens) * mlp_d,
                              false, ctx_.stream_compute());
        cuda::launch_fused_quant_gemm_f16(
            d_mlp_buf, view.ptr("txt_mlp2_w"), view.desc("txt_mlp2_w")->dtype,
            view.ptr("txt_mlp2_b"), tm2b ? tm2b->dtype : formats::WeightDType::F32, d_proj_out,
            txt_tokens, D, mlp_d, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("txt_mlp2_w")->weight_scale);
        adapters.apply_streamed(view, dbl_adapters[bi], "txt_mlp.2", d_mlp_buf, d_proj_out,
                                d_ad_tmp, d_qkv_wide, txt_tokens, D, mlp_d, ctx_.stream_compute());
        cuda::launch_adaln_gated_add_f16(d_txt, d_proj_out, d_mod_txt + 5 * D, d_txt, 1, txt_tokens,
                                         D, ctx_.stream_compute());

        // Image proj + MLP
        const auto* ipb = view.desc("img_proj_b");
        cuda::launch_fused_quant_gemm_f16(
            d_joint_attn + txt_tokens * D, view.ptr("img_proj_w"), view.desc("img_proj_w")->dtype,
            view.ptr("img_proj_b"), ipb ? ipb->dtype : formats::WeightDType::F32, d_proj_out,
            img_tokens, D, D, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("img_proj_w")->weight_scale);
        adapters.apply_streamed(view, dbl_adapters[bi], "img_attn.proj",
                                d_joint_attn + txt_tokens * D, d_proj_out, d_ad_tmp, d_mlp_buf,
                                img_tokens, D, D, ctx_.stream_compute());
        cuda::launch_adaln_gated_add_f16(d_img, d_proj_out, d_mod_img + 2 * D, d_img, 1, img_tokens,
                                         D, ctx_.stream_compute());

        cuda::launch_fused_layernorm_adaln_f16(d_img, nullptr, nullptr, d_mod_img + 4 * D,
                                               d_mod_img + 3 * D, d_norm_buf, 1, img_tokens, D,
                                               1e-6f, ctx_.stream_compute());
        const auto* im0b = view.desc("img_mlp0_b");
        const auto* im2b = view.desc("img_mlp2_b");
        const int imlp_d = static_cast<int>(view.desc("img_mlp0_w")->shape[0]);
        cuda::launch_fused_quant_gemm_f16(
            d_norm_buf, view.ptr("img_mlp0_w"), view.desc("img_mlp0_w")->dtype,
            view.ptr("img_mlp0_b"), im0b ? im0b->dtype : formats::WeightDType::F32, d_mlp_buf,
            img_tokens, imlp_d, D, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("img_mlp0_w")->weight_scale);
        adapters.apply_streamed(view, dbl_adapters[bi], "img_mlp.0", d_norm_buf, d_mlp_buf,
                                d_ad_tmp, d_qkv_wide, img_tokens, imlp_d, D, ctx_.stream_compute());
        cuda::launch_gelu_f16(d_mlp_buf, d_mlp_buf, static_cast<int64_t>(img_tokens) * imlp_d,
                              false, ctx_.stream_compute());
        cuda::launch_fused_quant_gemm_f16(
            d_mlp_buf, view.ptr("img_mlp2_w"), view.desc("img_mlp2_w")->dtype,
            view.ptr("img_mlp2_b"), im2b ? im2b->dtype : formats::WeightDType::F32, d_proj_out,
            img_tokens, D, imlp_d, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("img_mlp2_w")->weight_scale);
        adapters.apply_streamed(view, dbl_adapters[bi], "img_mlp.2", d_mlp_buf, d_proj_out,
                                d_ad_tmp, d_qkv_wide, img_tokens, D, imlp_d, ctx_.stream_compute());
        cuda::launch_adaln_gated_add_f16(d_img, d_proj_out, d_mod_img + 5 * D, d_img, 1, img_tokens,
                                         D, ctx_.stream_compute());

        streamer.release_block(static_cast<size_t>(bi));
      }

      // Concatenate [txt, img] -> d_joint_seq [joint_tokens, D] for Single-Stream DiT blocks!
      __half* d_joint_seq = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens * D), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_joint_seq, d_txt, txt_tokens * D * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_joint_seq + txt_tokens * D, d_img,
                                    img_tokens * D * sizeof(__half), cudaMemcpyDeviceToDevice,
                                    ctx_.stream_compute()));

      // 2. Execute Single-Stream DiT Blocks
      for (int si = 0; si < n_single; ++si) {
        const size_t blk_idx = static_cast<size_t>(n_double + si);
        auto view = streamer.acquire_block(blk_idx);

        // 3-way AdaLN modulation: [shift, scale, gate]
        const auto* mb = view.desc("mod_b");
        cuda::launch_fused_quant_gemm_f32(
            d_vec_silu, view.ptr("mod_w"), view.desc("mod_w")->dtype, view.ptr("mod_b"),
            mb ? mb->dtype : formats::WeightDType::F32, d_mod_img, 1, 3 * D, D,
            ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("mod_w")->weight_scale);

        cuda::launch_fused_layernorm_adaln_f16(d_joint_seq, nullptr, nullptr, d_mod_img + D,
                                               d_mod_img, d_norm_buf, 1, joint_tokens, D, 1e-6f,
                                               ctx_.stream_compute());

        // linear1: [joint_tokens, D] -> [joint_tokens, 3*D + single_mlp_dim]
        const auto* l1b = view.desc("lin1_b");
        cuda::launch_fused_quant_gemm_f16(
            d_norm_buf, view.ptr("lin1_w"), view.desc("lin1_w")->dtype, view.ptr("lin1_b"),
            l1b ? l1b->dtype : formats::WeightDType::F32, d_qkv_wide, joint_tokens,
            3 * D + single_mlp_dim, D, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("lin1_w")->weight_scale);
        adapters.apply_streamed(view, sgl_adapters[si], "linear1", d_norm_buf, d_qkv_wide, d_ad_tmp,
                                d_mlp_buf, joint_tokens, 3 * D + single_mlp_dim, D,
                                ctx_.stream_compute());

        const int wide_stride = 3 * D + single_mlp_dim;
        SliceColsF16(d_qkv_wide, d_joint_q, joint_tokens, wide_stride, 0, D, ctx_.stream_compute());
        SliceColsF16(d_qkv_wide, d_joint_k, joint_tokens, wide_stride, D, D, ctx_.stream_compute());
        SliceColsF16(d_qkv_wide, d_joint_v, joint_tokens, wide_stride, 2 * D, D,
                     ctx_.stream_compute());
        SliceColsF16(d_qkv_wide, d_mlp_buf, joint_tokens, wide_stride, 3 * D, single_mlp_dim,
                     ctx_.stream_compute());
        cuda::launch_gelu_f16(d_mlp_buf, d_mlp_buf,
                              static_cast<int64_t>(joint_tokens) * single_mlp_dim, false,
                              ctx_.stream_compute());

        if (view.has("qn_w")) {
          cuda::launch_dequantize_to_fp32(view.ptr("qn_w"), view.desc("qn_w")->dtype, d_qn_f32,
                                          head_dim, ctx_.stream_compute());
          cuda::launch_qk_rmsnorm_f16(d_joint_q, d_qn_f32, joint_tokens * num_heads, head_dim,
                                      1e-6f, ctx_.stream_compute());
        }
        if (view.has("kn_w")) {
          cuda::launch_dequantize_to_fp32(view.ptr("kn_w"), view.desc("kn_w")->dtype, d_kn_f32,
                                          head_dim, ctx_.stream_compute());
          cuda::launch_qk_rmsnorm_f16(d_joint_k, d_kn_f32, joint_tokens * num_heads, head_dim,
                                      1e-6f, ctx_.stream_compute());
        }

        cuda::launch_rope_3d_inplace_f16(d_joint_q, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                         16, 56, 56, 10000.0f, ctx_.stream_compute());
        cuda::launch_rope_3d_inplace_f16(d_joint_k, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                         16, 56, 56, 10000.0f, ctx_.stream_compute());
        cuda::launch_flash_attention_f16(d_joint_q, d_joint_k, d_joint_v, d_joint_attn, 1,
                                         joint_tokens, joint_tokens, num_heads, num_heads, head_dim,
                                         attn_scale, false, false, ctx_.stream_compute());

        // Concat [attn_out (D), gelu_mlp (single_mlp_dim)] -> linear2 -> AdaLN gated residual!
        const int cat_cols = D + single_mlp_dim;
        const int64_t tot_cat = static_cast<int64_t>(joint_tokens) * cat_cols;
        ConcatCols2DKernel<<<static_cast<int>((tot_cat + 255) / 256), 256, 0,
                             ctx_.stream_compute()>>>(d_joint_attn, D, d_mlp_buf, single_mlp_dim,
                                                      d_qkv_wide, joint_tokens);

        const auto* l2b = view.desc("lin2_b");
        cuda::launch_fused_quant_gemm_f16(
            d_qkv_wide, view.ptr("lin2_w"), view.desc("lin2_w")->dtype, view.ptr("lin2_b"),
            l2b ? l2b->dtype : formats::WeightDType::F32, d_proj_out, joint_tokens, D, cat_cols,
            ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
            view.desc("lin2_w")->weight_scale);
        adapters.apply_streamed(view, sgl_adapters[si], "linear2", d_qkv_wide, d_proj_out, d_ad_tmp,
                                d_mlp_buf, joint_tokens, D, cat_cols, ctx_.stream_compute());
        cuda::launch_adaln_gated_add_f16(d_joint_seq, d_proj_out, d_mod_img + 2 * D, d_joint_seq, 1,
                                         joint_tokens, D, ctx_.stream_compute());

        streamer.release_block(blk_idx);
      }

      // Final AdaLN + Linear Unpatchify on image slice d_joint_seq[txt_tokens:]
      __half* d_img_final = d_joint_seq + txt_tokens * D;
      cuda::launch_fused_quant_gemm_f32(
          d_vec_silu, d_fl_mod_w, fl_mod_w->dtype, d_fl_mod_b,
          fl_mod_b ? fl_mod_b->dtype : formats::WeightDType::F32, d_mod_img, 1, 2 * D, D,
          ctx_.stream_compute());
      cuda::launch_fused_layernorm_adaln_f16(d_img_final, nullptr, nullptr, d_mod_img + D,
                                             d_mod_img, d_norm_buf, 1, img_tokens, D, 1e-6f,
                                             ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          d_norm_buf, d_fl_lin_w, fl_lin_w->dtype, d_fl_lin_b,
          fl_lin_b ? fl_lin_b->dtype : formats::WeightDType::F32, d_patches, img_tokens, patch_dim,
          D, ctx_.stream_compute(), cuda::GemmActivation::NONE, false, fl_lin_desc.weight_scale);

      cuda::launch_unpatchify_2x2_f16_to_f32(d_patches, d_vel, 1, lat_c, lat_h, lat_w,
                                             ctx_.stream_compute());
      teacache.update_cache(d_vel, lat_numel, ctx_.stream_compute());
    }

    // FlowMatch Euler ODE step: x_{i+1} = x_i + (sigma_next - sigma) * v_theta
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
  adapters.close_all();
}

void FluxPipeline::run_stage3_tiled_vae(formats::ModelTensorStore& store,
                                        const GenerationRequest& req,
                                        const std::vector<float>& host_latents, int lat_c,
                                        int lat_h, int lat_w, std::vector<uint8_t>& rgb8_out) {
  // FLUX 16-channel VAE constants: scale_factor = 0.3611, shift_factor = 0.1159, no post_quant_conv
  const std::string vae_file = FindCompanionBySubtype(
      req.vae_path, req.model_path, formats::ModelArch::COMPONENT_VAE, "flux-16ch", "ae");
  if (!vae_file.empty()) {
    formats::ModelTensorStore ext_vae;
    ext_vae.add_file(vae_file);
    execute_kl_vae_decoder_gpu(ext_vae, host_latents, lat_c, lat_h, lat_w, 0.3611f, 0.1159f, false,
                               rgb8_out);
    ext_vae.close_all();
    return;
  }
  execute_kl_vae_decoder_gpu(store, host_latents, lat_c, lat_h, lat_w, 0.3611f, 0.1159f, false,
                             rgb8_out);
}

}  // namespace betterdiff::pipelines
