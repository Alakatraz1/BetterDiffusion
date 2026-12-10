#include "betterdiff/pipelines/chroma_pipeline.hpp"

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
#include <iostream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace betterdiff::pipelines {

namespace {

__global__ void ChromaSliceRows2DKernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                        int rows, int src_stride, int col_offset, int copy_cols) {
  const int64_t total = static_cast<int64_t>(rows) * copy_cols;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / copy_cols);
  const int c = static_cast<int>(idx % copy_cols);
  dst[idx] = src[static_cast<int64_t>(r) * src_stride + col_offset + c];
}

void ChromaSliceColsF16(const __half* d_src, __half* d_dst, int rows, int src_stride,
                        int col_offset, int copy_cols, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(rows) * copy_cols;
  if (total <= 0) return;
  ChromaSliceRows2DKernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_src, d_dst, rows, src_stride, col_offset, copy_cols);
}

__global__ void ChromaConcatCols2DKernel(const __half* __restrict__ a, int cols_a,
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

__global__ void BuildApproximatorInputKernel(const float* __restrict__ t_emb16,
                                             const float* __restrict__ g_emb16,
                                             const float* __restrict__ idx_emb32,
                                             __half* __restrict__ out_344x64, int n_mods) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n_mods * 64;
  if (idx >= total) return;
  const int m = idx >> 6;
  const int c = idx & 63;
  float v = 0.0f;
  if (c < 16) v = t_emb16[c];
  else if (c < 32) v = g_emb16[c - 16];
  else v = idx_emb32[m * 32 + (c - 32)];
  out_344x64[idx] = __float2half(v);
}

__global__ void AdaLnGatedAddF32FromF16Kernel(float* __restrict__ x_f32,
                                              const __half* __restrict__ residual_f16,
                                              const float* __restrict__ gate, int tokens,
                                              int channels) {
  const int64_t total = static_cast<int64_t>(tokens) * channels;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % channels);
  const float r = __half2float(residual_f16[idx]);
  if (isfinite(r)) {
    const float g = (gate != nullptr) ? gate[c] : 1.0f;
    x_f32[idx] += g * r;
  }
}

void LaunchAdaLnGatedAddF32FromF16(float* d_x_f32, const __half* d_res_f16, const float* d_gate,
                                   int tokens, int channels, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(tokens) * channels;
  if (total <= 0) return;
  AdaLnGatedAddF32FromF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_x_f32, d_res_f16, d_gate, tokens, channels);
  BD_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

ChromaPipeline::ChromaPipeline(cuda::CudaContext& ctx, core::VramArena& vram,
                               core::PinnedHostArena& pinned)
    : PipelineBase(ctx, vram, pinned) {}

CachedConditioning ChromaPipeline::run_stage1_encode(formats::ModelTensorStore& store,
                                                     const GenerationRequest& req) {
  const std::string t5_file = FindCompanionBySubtype(
      req.t5_path, req.model_path, formats::ModelArch::COMPONENT_T5, "t5-xxl", "t5");

  formats::ModelTensorStore ext_t5;
  formats::ModelTensorStore* t5_src = &store;
  if (!t5_file.empty()) {
    ext_t5.add_file(t5_file);
    t5_src = &ext_t5;
  }

  if (t5_src->find_any({"shared.weight", "encoder.embed_tokens.weight", "token_embd.weight",
                        "t5xxl.shared.weight"}) == nullptr) {
    throw std::runtime_error(
        "Chroma requires a Google T5-v1.1-XXL encoder (e.g. "
        "models/encoders/t5-v1_1-xxl-encoder-Q4_K_M.gguf). UMT5-XXL is incompatible.");
  }

  // Always reload T5 tokenizer cleanly from the selected T5-XXL GGUF (vocab ~32128).
  bool tok_ok = false;
  for (const auto& g : t5_src->gguf_files()) {
    if (t5_tokenizer_.load_from_gguf(*g)) {
      tok_ok = true;
      break;
    }
  }
  if (!tok_ok && !t5_tokenizer_.is_loaded()) {
    fs::path dir = t5_file.empty() ? fs::path(req.model_path).parent_path()
                                   : fs::path(t5_file).parent_path();
    if (!dir.empty() && fs::exists(dir / "tokenizer.json")) {
      tok_ok = t5_tokenizer_.load_hf_tokenizer_json((dir / "tokenizer.json").string());
    }
    if (!tok_ok && !dir.empty() && fs::exists(dir / "spiece.model")) {
      tok_ok = t5_tokenizer_.load_spiece_model((dir / "spiece.model").string());
      if (tok_ok && t5_tokenizer_.vocab_size() > 65536) {
        // Guard against UMT5's 256k spiece.model being loaded for T5-XXL!
        tok_ok = false;
      }
    }
    if (!tok_ok) {
      t5_tokenizer_.init_synthetic_fallback();
    }
  }

  // Chroma uses PixArt/T5-XXL 512 tokens with valid_len mask + zero-padded trailing positions.
  constexpr size_t kT5Seq = 512;
  CachedConditioning out;

  auto encode_prompt_t5 = [&](const std::string& text, std::vector<uint16_t>& dst_fp16,
                              int& dim_out) {
    size_t valid_len = 1;
    const auto ids = t5_tokenizer_.encode(text, kT5Seq, true, &valid_len);
    std::vector<float> hid_f32;
    execute_t5_encoder_gpu(*t5_src, ids, hid_f32, valid_len, /*zero_pad_output=*/true);
    dim_out = static_cast<int>(hid_f32.size() / kT5Seq);
    dst_fp16.resize(hid_f32.size());
    for (size_t i = 0; i < hid_f32.size(); ++i) {
      dst_fp16[i] = cuda::FloatToFp16Bits(hid_f32[i]);
    }
  };

  int ctx_dim = 4096;
  encode_prompt_t5(req.prompt, out.cond_context_fp16, ctx_dim);
  if (req.cfg_scale > 1.001f) {
    int ndim = 4096;
    encode_prompt_t5(req.negative_prompt, out.uncond_context_fp16, ndim);
  }
  ext_t5.close_all();

  out.seq_len = static_cast<int>(kT5Seq);
  out.context_dim = ctx_dim;
  out.pooled_dim = 0;
  return out;
}

void ChromaPipeline::run_stage2_denoise(formats::ModelTensorStore& store,
                                        const formats::ModelTensorStore* /*lora_store*/,
                                        const GenerationRequest& req,
                                        const CachedConditioning& cond,
                                        std::vector<float>& host_latents_out, int& lat_c,
                                        int& lat_h, int& lat_w, int& teacache_skips_out,
                                        uint64_t& pcie_bytes_out, ProgressCallback progress_cb) {
  auto& lm = core::LifecycleManager::instance();
  lat_c = 16;
  lat_h = std::max(8, req.height / 8);
  lat_w = std::max(8, req.width / 8);
  const int hp = lat_h / 2;
  const int wp = lat_w / 2;
  const int img_tokens = hp * wp;
  const int txt_tokens = cond.seq_len > 0 ? cond.seq_len : 512;
  const int joint_tokens = txt_tokens + img_tokens;
  const size_t lat_numel = static_cast<size_t>(lat_c) * lat_h * lat_w;

  const auto* img_in_w_ti = FindTensorOptionalPrefix(store, "img_in.weight");
  const auto* txt_in_w_ti = FindTensorOptionalPrefix(store, "txt_in.weight");
  if (!img_in_w_ti || !txt_in_w_ti) {
    throw std::runtime_error("Chroma checkpoint missing img_in.weight or txt_in.weight");
  }
  const int D = static_cast<int>(img_in_w_ti->shape[0]);  // 3072
  const int patch_dim = static_cast<int>(img_in_w_ti->shape[1]);
  const int head_dim = 128;
  const int num_heads = D / head_dim;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  const int steps = std::max(1, req.steps);
  const float shift = (req.flow_shift > 0.0f && std::fabs(req.flow_shift - 5.0f) > 1e-4f)
                          ? req.flow_shift
                          : 1.0f;
  std::vector<float> sigmas(static_cast<size_t>(steps) + 1, 0.0f);
  for (int i = 0; i < steps; ++i) {
    float t = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
    sigmas[i] = (shift * t) / (1.0f + (shift - 1.0f) * t);
  }
  sigmas[steps] = 0.0f;

  // ==========================================================================
  // Sub-stage 2A: Compute Approximator modulation vectors [steps, 344, 3072] ONCE!
  // Chroma's distilled_guidance_layer only depends on (sigma, guidance=0.0f).
  // Computing it upfront saves ~524 MB VRAM during the 57-block DiT denoising loop!
  // ==========================================================================
  constexpr int kModCount = 344;
  std::vector<std::vector<float>> step_mods_f32(static_cast<size_t>(steps),
                                                std::vector<float>(kModCount * D));
  {
    vram_.reset_stage();
    pinned_.reset();

    const std::string ap_pfx =
        FindTensorOptionalPrefix(store, "distilled_guidance_layer.in_proj.weight") != nullptr
            ? "distilled_guidance_layer"
            : "distilled_guidance_layer.0";

    auto d_in_proj_w = MakeScaledLinearDesc("in_proj_w", store, ap_pfx + ".in_proj");
    const auto* in_proj_b_ti = FindTensorOptionalPrefix(store, ap_pfx + ".in_proj.bias");
    auto d_out_proj_w = MakeScaledLinearDesc("out_proj_w", store, ap_pfx + ".out_proj");
    const auto* out_proj_b_ti = FindTensorOptionalPrefix(store, ap_pfx + ".out_proj.bias");

    const int ap_hdim = static_cast<int>(d_in_proj_w.shape[0]);  // 5120

    const void* dev_in_w = UploadRawArenaBatched(
        vram_, pinned_, FindTensorOptionalPrefix(store, ap_pfx + ".in_proj.weight"),
        ctx_.stream_compute());
    const void* dev_in_b = UploadRawArenaBatched(vram_, pinned_, in_proj_b_ti, ctx_.stream_compute());
    const void* dev_out_w = UploadRawArenaBatched(
        vram_, pinned_, FindTensorOptionalPrefix(store, ap_pfx + ".out_proj.weight"),
        ctx_.stream_compute());
    const void* dev_out_b =
        UploadRawArenaBatched(vram_, pinned_, out_proj_b_ti, ctx_.stream_compute());

    cuda::PingPongStreamer ap_streamer(ctx_, vram_, pinned_);
    int n_ap_layers = 0;
    for (int l = 0; l < 12; ++l) {
      const std::string ls = std::to_string(l);
      const auto* nw = FindTensorOptionalPrefix(store, ap_pfx + ".norms." + ls + ".scale");
      if (!nw) nw = FindTensorOptionalPrefix(store, ap_pfx + ".norms." + ls + ".weight");
      const auto* inw =
          FindTensorOptionalPrefix(store, ap_pfx + ".layers." + ls + ".in_layer.weight");
      if (!nw || !inw) break;
      ++n_ap_layers;
      std::vector<cuda::StreamTensorDesc> descs;
      descs.push_back(MakeRawStreamDesc("norm_w", nw));
      descs.push_back(MakeScaledLinearDesc("l_in_w", store, ap_pfx + ".layers." + ls + ".in_layer"));
      descs.push_back(
          MakeRawStreamDesc("l_in_b",
                            FindTensorOptionalPrefix(store, ap_pfx + ".layers." + ls + ".in_layer.bias")));
      descs.push_back(
          MakeScaledLinearDesc("l_out_w", store, ap_pfx + ".layers." + ls + ".out_layer"));
      descs.push_back(
          MakeRawStreamDesc("l_out_b",
                            FindTensorOptionalPrefix(store, ap_pfx + ".layers." + ls + ".out_layer.bias")));
      ap_streamer.add_block("ap_" + ls, descs);
    }

    ap_streamer.prepare(64ULL * 1024ULL * 1024ULL, false, cuda::QuantMode::FP16);

    float* d_idx_vals = vram_.alloc_typed<float>(kModCount, 256);
    std::vector<float> h_idx(kModCount);
    for (int m = 0; m < kModCount; ++m) h_idx[m] = static_cast<float>(m) * 1000.0f;
    UploadPinnedBytesAsync(pinned_, d_idx_vals, h_idx.data(), h_idx.size() * sizeof(float),
                           ctx_.stream_compute());
    float* d_idx_emb32 = vram_.alloc_typed<float>(kModCount * 32, 256);
    cuda::launch_timestep_embedding_f32(d_idx_vals, d_idx_emb32, kModCount, 32, 10000.0f,
                                        ctx_.stream_compute());

    float* d_tg_in = vram_.alloc_typed<float>(2, 256);
    float* d_tg_emb16 = vram_.alloc_typed<float>(32, 256);
    __half* d_ap_in = vram_.alloc_typed<__half>(kModCount * 64, 256);
    __half* d_ap_x = vram_.alloc_typed<__half>(kModCount * ap_hdim, 256);
    __half* d_ap_norm = vram_.alloc_typed<__half>(kModCount * ap_hdim, 256);
    __half* d_ap_mid = vram_.alloc_typed<__half>(kModCount * ap_hdim, 256);
    __half* d_ap_out_h = vram_.alloc_typed<__half>(kModCount * D, 256);
    float* d_ap_out_f = vram_.alloc_typed<float>(kModCount * D, 256);
    float* d_nw_f32 = vram_.alloc_typed<float>(ap_hdim, 256);

    for (int s = 0; s < steps; ++s) {
      float tg_host[2] = {sigmas[s] * 1000.0f, 0.0f};
      UploadPinnedBytesAsync(pinned_, d_tg_in, tg_host, sizeof(tg_host), ctx_.stream_compute());
      cuda::launch_timestep_embedding_f32(d_tg_in, d_tg_emb16, 2, 16, 10000.0f,
                                          ctx_.stream_compute());
      BuildApproximatorInputKernel<<<(kModCount * 64 + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
          d_tg_emb16, d_tg_emb16 + 16, d_idx_emb32, d_ap_in, kModCount);
      BD_CUDA_CHECK(cudaGetLastError());

      cuda::launch_fused_quant_gemm_f16(
          d_ap_in, dev_in_w, d_in_proj_w.dtype, dev_in_b,
          in_proj_b_ti ? in_proj_b_ti->dtype : formats::WeightDType::F32, d_ap_x, kModCount,
          ap_hdim, 64, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
          d_in_proj_w.weight_scale);

      ap_streamer.prime_first_prefetch();
      for (int l = 0; l < n_ap_layers; ++l) {
        auto view = ap_streamer.acquire_block(static_cast<size_t>(l));
        const auto* nw_d = view.desc("norm_w");
        const auto* liw_d = view.desc("l_in_w");
        const auto* lib_d = view.desc("l_in_b");
        const auto* low_d = view.desc("l_out_w");
        const auto* lob_d = view.desc("l_out_b");

        cuda::launch_dequantize_to_fp32(view.ptr("norm_w"), nw_d->dtype, d_nw_f32, ap_hdim,
                                        ctx_.stream_compute());
        cuda::launch_rmsnorm_f16(d_ap_x, d_nw_f32, d_ap_norm, kModCount, ap_hdim, 1e-6f,
                                 ctx_.stream_compute());
        cuda::launch_fused_quant_gemm_f16(
            d_ap_norm, view.ptr("l_in_w"), liw_d->dtype, view.ptr("l_in_b"),
            lib_d ? lib_d->dtype : formats::WeightDType::F32, d_ap_mid, kModCount, ap_hdim,
            ap_hdim, ctx_.stream_compute(), cuda::GemmActivation::SILU, false, liw_d->weight_scale);
        cuda::launch_fused_quant_gemm_f16(
            d_ap_mid, view.ptr("l_out_w"), low_d->dtype, view.ptr("l_out_b"),
            lob_d ? lob_d->dtype : formats::WeightDType::F32, d_ap_x, kModCount, ap_hdim, ap_hdim,
            ctx_.stream_compute(), cuda::GemmActivation::NONE, true, low_d->weight_scale);
        ap_streamer.release_block(static_cast<size_t>(l));
      }

      cuda::launch_fused_quant_gemm_f16(
          d_ap_x, dev_out_w, d_out_proj_w.dtype, dev_out_b,
          out_proj_b_ti ? out_proj_b_ti->dtype : formats::WeightDType::F32, d_ap_out_h,
          kModCount, D, ap_hdim, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
          d_out_proj_w.weight_scale);
      cuda::launch_fp16_to_fp32(d_ap_out_h, d_ap_out_f, static_cast<int64_t>(kModCount) * D,
                                 ctx_.stream_compute());
      BD_CUDA_CHECK(cudaMemcpyAsync(step_mods_f32[s].data(), d_ap_out_f,
                                    static_cast<size_t>(kModCount) * D * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
    }
    vram_.reset_stage();
    pinned_.reset();
  }

  // ==========================================================================
  // Sub-stage 2B: Stream 19 Double + 38 Single DiT blocks with Scaled FP8 + LoRA
  // ==========================================================================
  RuntimeAdapterManager adapters;
  adapters.add_adapters_from_request(req);

  const std::vector<std::string> kDoubleTargets = {
      "img_attn.qkv", "img_attn.proj", "img_mlp.0", "img_mlp.2",
      "txt_attn.qkv", "txt_attn.proj", "txt_mlp.0", "txt_mlp.2"};
  const std::vector<std::string> kSingleTargets = {"linear1", "linear2"};

  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  std::vector<std::unordered_map<std::string, std::vector<RuntimeAdapterManager::AdapterOp>>>
      dbl_adapters(32), sgl_adapters(64);

  int n_double = 0;
  for (int i = 0; i < 32; ++i) {
    const std::string bp = "double_blocks." + std::to_string(i);
    if (FindTensorOptionalPrefix(store, bp + ".img_attn.qkv.weight") == nullptr) break;
    ++n_double;

    std::vector<cuda::StreamTensorDesc> descs = {
        MakeScaledLinearDesc("img_qkv_w", store, bp + ".img_attn.qkv"),
        MakeRawStreamDesc("img_qkv_b", FindTensorOptionalPrefix(store, bp + ".img_attn.qkv.bias")),
        MakeRawStreamDesc("img_qn_w", FindTensorOptionalPrefix(store, bp + ".img_attn.norm.query_norm.scale")
                                          ? FindTensorOptionalPrefix(store, bp + ".img_attn.norm.query_norm.scale")
                                          : FindTensorOptionalPrefix(store, bp + ".img_attn.norm.query_norm.weight")),
        MakeRawStreamDesc("img_kn_w", FindTensorOptionalPrefix(store, bp + ".img_attn.norm.key_norm.scale")
                                          ? FindTensorOptionalPrefix(store, bp + ".img_attn.norm.key_norm.scale")
                                          : FindTensorOptionalPrefix(store, bp + ".img_attn.norm.key_norm.weight")),
        MakeScaledLinearDesc("img_proj_w", store, bp + ".img_attn.proj"),
        MakeRawStreamDesc("img_proj_b", FindTensorOptionalPrefix(store, bp + ".img_attn.proj.bias")),
        MakeScaledLinearDesc("img_mlp0_w", store, bp + ".img_mlp.0"),
        MakeRawStreamDesc("img_mlp0_b", FindTensorOptionalPrefix(store, bp + ".img_mlp.0.bias")),
        MakeScaledLinearDesc("img_mlp2_w", store, bp + ".img_mlp.2"),
        MakeRawStreamDesc("img_mlp2_b", FindTensorOptionalPrefix(store, bp + ".img_mlp.2.bias")),

        MakeScaledLinearDesc("txt_qkv_w", store, bp + ".txt_attn.qkv"),
        MakeRawStreamDesc("txt_qkv_b", FindTensorOptionalPrefix(store, bp + ".txt_attn.qkv.bias")),
        MakeRawStreamDesc("txt_qn_w", FindTensorOptionalPrefix(store, bp + ".txt_attn.norm.query_norm.scale")
                                          ? FindTensorOptionalPrefix(store, bp + ".txt_attn.norm.query_norm.scale")
                                          : FindTensorOptionalPrefix(store, bp + ".txt_attn.norm.query_norm.weight")),
        MakeRawStreamDesc("txt_kn_w", FindTensorOptionalPrefix(store, bp + ".txt_attn.norm.key_norm.scale")
                                          ? FindTensorOptionalPrefix(store, bp + ".txt_attn.norm.key_norm.scale")
                                          : FindTensorOptionalPrefix(store, bp + ".txt_attn.norm.key_norm.weight")),
        MakeScaledLinearDesc("txt_proj_w", store, bp + ".txt_attn.proj"),
        MakeRawStreamDesc("txt_proj_b", FindTensorOptionalPrefix(store, bp + ".txt_attn.proj.bias")),
        MakeScaledLinearDesc("txt_mlp0_w", store, bp + ".txt_mlp.0"),
        MakeRawStreamDesc("txt_mlp0_b", FindTensorOptionalPrefix(store, bp + ".txt_mlp.0.bias")),
        MakeScaledLinearDesc("txt_mlp2_w", store, bp + ".txt_mlp.2"),
        MakeRawStreamDesc("txt_mlp2_b", FindTensorOptionalPrefix(store, bp + ".txt_mlp.2.bias")),
    };
    adapters.register_for_block(bp, kDoubleTargets, {"lora_unet_" + bp}, descs, dbl_adapters[i], i,
                                true);
    streamer.add_block("chroma_double_" + std::to_string(i), descs);
  }

  int n_single = 0;
  int single_mlp_dim = D * 4;
  for (int i = 0; i < 64; ++i) {
    const std::string sp = "single_blocks." + std::to_string(i);
    const auto* lin1_w = FindTensorOptionalPrefix(store, sp + ".linear1.weight");
    if (lin1_w == nullptr) break;
    ++n_single;
    single_mlp_dim = static_cast<int>(lin1_w->shape[0]) - 3 * D;

    std::vector<cuda::StreamTensorDesc> descs = {
        MakeScaledLinearDesc("lin1_w", store, sp + ".linear1"),
        MakeRawStreamDesc("lin1_b", FindTensorOptionalPrefix(store, sp + ".linear1.bias")),
        MakeScaledLinearDesc("lin2_w", store, sp + ".linear2"),
        MakeRawStreamDesc("lin2_b", FindTensorOptionalPrefix(store, sp + ".linear2.bias")),
        MakeRawStreamDesc("qn_w", FindTensorOptionalPrefix(store, sp + ".norm.query_norm.scale")
                                      ? FindTensorOptionalPrefix(store, sp + ".norm.query_norm.scale")
                                      : FindTensorOptionalPrefix(store, sp + ".norm.query_norm.weight")),
        MakeRawStreamDesc("kn_w", FindTensorOptionalPrefix(store, sp + ".norm.key_norm.scale")
                                      ? FindTensorOptionalPrefix(store, sp + ".norm.key_norm.scale")
                                      : FindTensorOptionalPrefix(store, sp + ".norm.key_norm.weight")),
    };
    adapters.register_for_block(sp, kSingleTargets, {"lora_unet_" + sp}, descs, sgl_adapters[i],
                                100 + i, true);
    streamer.add_block("chroma_single_" + std::to_string(i), descs);
  }
  set_adapted_layers_count(adapters.matched_count());

  const auto img_in_desc = MakeScaledLinearDesc("img_in", store, "img_in");
  const auto txt_in_desc = MakeScaledLinearDesc("txt_in", store, "txt_in");
  const auto fl_lin_desc = MakeScaledLinearDesc("final_lin", store, "final_layer.linear");
  const auto* img_in_b_ti = FindTensorOptionalPrefix(store, "img_in.bias");
  const auto* txt_in_b_ti = FindTensorOptionalPrefix(store, "txt_in.bias");
  const auto* fl_lin_b_ti = FindTensorOptionalPrefix(store, "final_layer.linear.bias");

  const void* d_img_in_w = UploadRawArenaBatched(vram_, pinned_, img_in_w_ti, ctx_.stream_compute());
  const void* d_img_in_b = UploadRawArenaBatched(vram_, pinned_, img_in_b_ti, ctx_.stream_compute());
  const void* d_txt_in_w = UploadRawArenaBatched(vram_, pinned_, txt_in_w_ti, ctx_.stream_compute());
  const void* d_txt_in_b = UploadRawArenaBatched(vram_, pinned_, txt_in_b_ti, ctx_.stream_compute());
  const void* d_fl_lin_w = UploadRawArenaBatched(
      vram_, pinned_, FindTensorOptionalPrefix(store, "final_layer.linear.weight"),
      ctx_.stream_compute());
  const void* d_fl_lin_b = UploadRawArenaBatched(vram_, pinned_, fl_lin_b_ti, ctx_.stream_compute());
  adapters.finalize_vram(vram_, pinned_, ctx_.stream_compute());
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  const int cdim = cond.context_dim > 0 ? cond.context_dim : 4096;
  const bool use_cfg = (req.cfg_scale > 1.001f && !cond.uncond_context_fp16.empty());
  auto align256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };
  const size_t jt = static_cast<size_t>(joint_tokens);
  const size_t tt = static_cast<size_t>(txt_tokens);
  const size_t it = static_cast<size_t>(img_tokens);
  size_t ws_reserve =
      align256(jt * 3ULL * sizeof(int32_t)) +                                   // d_pos_ids
      align256(tt * static_cast<size_t>(cdim) * sizeof(__half)) +                // d_t5_tmp
      (use_cfg ? 2ULL : 1ULL) * align256(tt * D * sizeof(__half)) +              // d_txt_{cond,uncond}
      (use_cfg ? 4ULL : 3ULL) * align256(lat_numel * sizeof(float)) +            // x_lat, vel, uncond, est
      align256(static_cast<size_t>(kModCount) * D * sizeof(float)) +             // d_step_mods
      2ULL * align256(static_cast<size_t>(head_dim) * sizeof(float)) +           // d_qn_f32, d_kn_f32
      align256(it * patch_dim * sizeof(__half)) +                                // d_patches
      align256(it * D * sizeof(__half)) +                                        // d_img
      2ULL * align256(jt * D * sizeof(float)) +                                  // d_joint_f32, d_norm_f32
      6ULL * align256(jt * D * sizeof(__half)) +                                 // q, k, v, attn, norm_buf, proj_out
      align256(jt * (3ULL * D + single_mlp_dim) * sizeof(__half)) +              // d_qkv_wide
      align256(jt * single_mlp_dim * sizeof(__half)) +                           // d_mlp_buf
      24ULL * 1024ULL * 1024ULL;                                                 // TeaCache + margin
  if (!adapters.empty()) {
    ws_reserve += align256(jt * static_cast<size_t>(adapters.max_rank()) * sizeof(__half));
  }
  streamer.prepare(ws_reserve, req.force_ping_pong, req.quant_mode);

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

  // Project positive (+ optional negative) T5 embeddings through txt_in ONCE!
  __half* d_t5_tmp = vram_.alloc_typed<__half>(static_cast<size_t>(txt_tokens) * cdim, 256);
  UploadPinnedBytesAsync(pinned_, d_t5_tmp, cond.cond_context_fp16.data(),
                         cond.cond_context_fp16.size() * sizeof(uint16_t), ctx_.stream_compute());
  __half* d_txt_cond_base = vram_.alloc_typed<__half>(static_cast<size_t>(txt_tokens) * D, 256);
  cuda::launch_fused_quant_gemm_f16(
      d_t5_tmp, d_txt_in_w, txt_in_desc.dtype, d_txt_in_b,
      txt_in_b_ti ? txt_in_b_ti->dtype : formats::WeightDType::F32, d_txt_cond_base, txt_tokens, D,
      cdim, ctx_.stream_compute(), cuda::GemmActivation::NONE, false, txt_in_desc.weight_scale);

  __half* d_txt_uncond_base = nullptr;
  if (use_cfg) {
    d_txt_uncond_base = vram_.alloc_typed<__half>(static_cast<size_t>(txt_tokens) * D, 256);
    UploadPinnedBytesAsync(pinned_, d_t5_tmp, cond.uncond_context_fp16.data(),
                           cond.uncond_context_fp16.size() * sizeof(uint16_t),
                           ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f16(
        d_t5_tmp, d_txt_in_w, txt_in_desc.dtype, d_txt_in_b,
        txt_in_b_ti ? txt_in_b_ti->dtype : formats::WeightDType::F32, d_txt_uncond_base,
        txt_tokens, D, cdim, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
        txt_in_desc.weight_scale);
  }

  int start_step = 0;
  const bool has_init_lat = (cond.init_latents_fp32.size() == lat_numel);
  if (has_init_lat) {
    const float eff_den = std::clamp(req.denoise_strength, 0.05f, 1.0f);
    start_step = std::clamp(
        static_cast<int>(std::round((1.0f - eff_den) * static_cast<float>(steps))), 0,
        std::max(0, steps - 1));
  }

  std::vector<float> init_noise(lat_numel);
  fill_deterministic_randn(init_noise, req.seed >= 0 ? req.seed : 42);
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
  float* d_vel_uncond = use_cfg ? vram_.alloc_typed<float>(lat_numel, 256) : nullptr;
  float* d_denoised_est = vram_.alloc_typed<float>(lat_numel, 256);

  float* d_step_mods = vram_.alloc_typed<float>(static_cast<size_t>(kModCount) * D, 256);
  float* d_qn_f32 = vram_.alloc_typed<float>(head_dim, 256);
  float* d_kn_f32 = vram_.alloc_typed<float>(head_dim, 256);

  __half* d_patches = vram_.alloc_typed<__half>(static_cast<size_t>(img_tokens) * patch_dim, 256);
  __half* d_img = vram_.alloc_typed<__half>(static_cast<size_t>(img_tokens) * D, 256);
  float* d_joint_f32 = vram_.alloc_typed<float>(static_cast<size_t>(joint_tokens) * D, 256);
  float* d_txt_f32 = d_joint_f32;
  float* d_img_f32 = d_joint_f32 + static_cast<size_t>(txt_tokens) * D;
  float* d_norm_f32 = vram_.alloc_typed<float>(static_cast<size_t>(joint_tokens) * D, 256);
  __half* d_joint_q = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * D, 256);
  __half* d_joint_k = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * D, 256);
  __half* d_joint_v = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * D, 256);
  __half* d_joint_attn = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * D, 256);
  __half* d_norm_buf = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * D, 256);
  __half* d_qkv_wide =
      vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * (3 * D + single_mlp_dim), 256);
  __half* d_mlp_buf =
      vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * single_mlp_dim, 256);
  __half* d_proj_out = vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * D, 256);
  __half* d_ad_tmp =
      adapters.empty() ? nullptr
                       : vram_.alloc_typed<__half>(static_cast<size_t>(joint_tokens) * adapters.max_rank(), 256);

  auto mod_ptr = [&](int mod_idx) -> const float* {
    return d_step_mods + static_cast<size_t>(mod_idx) * D;
  };

  auto adaln_f32_to_f16 = [&](const float* x_f32, const float* scale, const float* shift,
                              int tok) {
    cuda::launch_fused_layernorm_adaln_f32(x_f32, nullptr, nullptr, scale, shift, d_norm_f32, 1,
                                           tok, D, 1e-6f, ctx_.stream_compute());
    cuda::launch_fp32_to_fp16(d_norm_f32, d_norm_buf, static_cast<int64_t>(tok) * D,
                               ctx_.stream_compute());
  };

  auto run_chroma_pass = [&](const __half* d_txt_in_src, float* d_vel_out) {
    cuda::launch_patchify_2x2_f32_to_f16(d_x_lat, d_patches, 1, lat_c, lat_h, lat_w,
                                         ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f16(
        d_patches, d_img_in_w, img_in_desc.dtype, d_img_in_b,
        img_in_b_ti ? img_in_b_ti->dtype : formats::WeightDType::F32, d_img, img_tokens, D,
        patch_dim, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
        img_in_desc.weight_scale);
    cuda::launch_fp16_to_fp32(d_img, d_img_f32, static_cast<int64_t>(img_tokens) * D,
                               ctx_.stream_compute());
    cuda::launch_fp16_to_fp32(d_txt_in_src, d_txt_f32, static_cast<int64_t>(txt_tokens) * D,
                               ctx_.stream_compute());

    streamer.prime_first_prefetch();
    for (int bi = 0; bi < n_double; ++bi) {
      auto view = streamer.acquire_block(static_cast<size_t>(bi));
      const int img_off = 3 * n_single + 6 * bi;
      const int txt_off = 3 * n_single + 6 * n_double + 6 * bi;

      // Text QKV -> [0 .. txt_tokens)
      adaln_f32_to_f16(d_txt_f32, mod_ptr(txt_off + 1), mod_ptr(txt_off + 0), txt_tokens);
      const auto* tqkv = view.desc("txt_qkv_w");
      const auto* tqkvb = view.desc("txt_qkv_b");
      cuda::launch_fused_quant_gemm_f16(
          d_norm_buf, view.ptr("txt_qkv_w"), tqkv->dtype, view.ptr("txt_qkv_b"),
          tqkvb ? tqkvb->dtype : formats::WeightDType::F32, d_qkv_wide, txt_tokens, 3 * D, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, tqkv->weight_scale);
      adapters.apply_streamed(view, dbl_adapters[bi], "txt_attn.qkv", d_norm_buf, d_qkv_wide,
                              d_ad_tmp, d_mlp_buf, txt_tokens, 3 * D, D, ctx_.stream_compute());
      ChromaSliceColsF16(d_qkv_wide, d_joint_q, txt_tokens, 3 * D, 0, D, ctx_.stream_compute());
      ChromaSliceColsF16(d_qkv_wide, d_joint_k, txt_tokens, 3 * D, D, D, ctx_.stream_compute());
      ChromaSliceColsF16(d_qkv_wide, d_joint_v, txt_tokens, 3 * D, 2 * D, D, ctx_.stream_compute());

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

      // Image QKV -> [txt_tokens .. joint_tokens)
      adaln_f32_to_f16(d_img_f32, mod_ptr(img_off + 1), mod_ptr(img_off + 0), img_tokens);
      const auto* iqkv = view.desc("img_qkv_w");
      const auto* iqkvb = view.desc("img_qkv_b");
      cuda::launch_fused_quant_gemm_f16(
          d_norm_buf, view.ptr("img_qkv_w"), iqkv->dtype, view.ptr("img_qkv_b"),
          iqkvb ? iqkvb->dtype : formats::WeightDType::F32, d_qkv_wide, img_tokens, 3 * D, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, iqkv->weight_scale);
      adapters.apply_streamed(view, dbl_adapters[bi], "img_attn.qkv", d_norm_buf, d_qkv_wide,
                              d_ad_tmp, d_mlp_buf, img_tokens, 3 * D, D, ctx_.stream_compute());
      __half* d_iq = d_joint_q + static_cast<size_t>(txt_tokens) * D;
      __half* d_ik = d_joint_k + static_cast<size_t>(txt_tokens) * D;
      __half* d_iv = d_joint_v + static_cast<size_t>(txt_tokens) * D;
      ChromaSliceColsF16(d_qkv_wide, d_iq, img_tokens, 3 * D, 0, D, ctx_.stream_compute());
      ChromaSliceColsF16(d_qkv_wide, d_ik, img_tokens, 3 * D, D, D, ctx_.stream_compute());
      ChromaSliceColsF16(d_qkv_wide, d_iv, img_tokens, 3 * D, 2 * D, D, ctx_.stream_compute());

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

      cuda::launch_rope_3d_inplace_f16(d_joint_q, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                       16, 56, 56, 10000.0f, ctx_.stream_compute());
      cuda::launch_rope_3d_inplace_f16(d_joint_k, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                       16, 56, 56, 10000.0f, ctx_.stream_compute());
      cuda::launch_flash_attention_f16(d_joint_q, d_joint_k, d_joint_v, d_joint_attn, 1,
                                       joint_tokens, joint_tokens, num_heads, num_heads, head_dim,
                                       attn_scale, false, false, ctx_.stream_compute());

      // Text proj + MLP (FP32 residual accumulation eliminates BF16->FP16 overflow at >65504!)
      const auto* tp = view.desc("txt_proj_w");
      const auto* tpb = view.desc("txt_proj_b");
      cuda::launch_fused_quant_gemm_f16(
          d_joint_attn, view.ptr("txt_proj_w"), tp->dtype, view.ptr("txt_proj_b"),
          tpb ? tpb->dtype : formats::WeightDType::F32, d_proj_out, txt_tokens, D, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, tp->weight_scale);
      adapters.apply_streamed(view, dbl_adapters[bi], "txt_attn.proj", d_joint_attn, d_proj_out,
                              d_ad_tmp, d_mlp_buf, txt_tokens, D, D, ctx_.stream_compute());
      LaunchAdaLnGatedAddF32FromF16(d_txt_f32, d_proj_out, mod_ptr(txt_off + 2), txt_tokens, D,
                                    ctx_.stream_compute());

      adaln_f32_to_f16(d_txt_f32, mod_ptr(txt_off + 4), mod_ptr(txt_off + 3), txt_tokens);
      const auto* tm0 = view.desc("txt_mlp0_w");
      const auto* tm0b = view.desc("txt_mlp0_b");
      const auto* tm2 = view.desc("txt_mlp2_w");
      const auto* tm2b = view.desc("txt_mlp2_b");
      const int mlp_d = static_cast<int>(tm0->shape[0]);
      cuda::launch_fused_quant_gemm_f16(
          d_norm_buf, view.ptr("txt_mlp0_w"), tm0->dtype, view.ptr("txt_mlp0_b"),
          tm0b ? tm0b->dtype : formats::WeightDType::F32, d_mlp_buf, txt_tokens, mlp_d, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, tm0->weight_scale);
      adapters.apply_streamed(view, dbl_adapters[bi], "txt_mlp.0", d_norm_buf, d_mlp_buf, d_ad_tmp,
                              d_qkv_wide, txt_tokens, mlp_d, D, ctx_.stream_compute());
      cuda::launch_gelu_f16(d_mlp_buf, d_mlp_buf, static_cast<int64_t>(txt_tokens) * mlp_d, false,
                            ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          d_mlp_buf, view.ptr("txt_mlp2_w"), tm2->dtype, view.ptr("txt_mlp2_b"),
          tm2b ? tm2b->dtype : formats::WeightDType::F32, d_proj_out, txt_tokens, D, mlp_d,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, tm2->weight_scale);
      adapters.apply_streamed(view, dbl_adapters[bi], "txt_mlp.2", d_mlp_buf, d_proj_out, d_ad_tmp,
                              d_qkv_wide, txt_tokens, D, mlp_d, ctx_.stream_compute());
      LaunchAdaLnGatedAddF32FromF16(d_txt_f32, d_proj_out, mod_ptr(txt_off + 5), txt_tokens, D,
                                    ctx_.stream_compute());

      // Image proj + MLP
      const auto* ip = view.desc("img_proj_w");
      const auto* ipb = view.desc("img_proj_b");
      cuda::launch_fused_quant_gemm_f16(
          d_joint_attn + static_cast<size_t>(txt_tokens) * D, view.ptr("img_proj_w"), ip->dtype,
          view.ptr("img_proj_b"), ipb ? ipb->dtype : formats::WeightDType::F32, d_proj_out,
          img_tokens, D, D, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
          ip->weight_scale);
      adapters.apply_streamed(view, dbl_adapters[bi], "img_attn.proj",
                              d_joint_attn + static_cast<size_t>(txt_tokens) * D, d_proj_out,
                              d_ad_tmp, d_mlp_buf, img_tokens, D, D, ctx_.stream_compute());
      LaunchAdaLnGatedAddF32FromF16(d_img_f32, d_proj_out, mod_ptr(img_off + 2), img_tokens, D,
                                    ctx_.stream_compute());

      adaln_f32_to_f16(d_img_f32, mod_ptr(img_off + 4), mod_ptr(img_off + 3), img_tokens);
      const auto* im0 = view.desc("img_mlp0_w");
      const auto* im0b = view.desc("img_mlp0_b");
      const auto* im2 = view.desc("img_mlp2_w");
      const auto* im2b = view.desc("img_mlp2_b");
      const int imlp_d = static_cast<int>(im0->shape[0]);
      cuda::launch_fused_quant_gemm_f16(
          d_norm_buf, view.ptr("img_mlp0_w"), im0->dtype, view.ptr("img_mlp0_b"),
          im0b ? im0b->dtype : formats::WeightDType::F32, d_mlp_buf, img_tokens, imlp_d, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, im0->weight_scale);
      adapters.apply_streamed(view, dbl_adapters[bi], "img_mlp.0", d_norm_buf, d_mlp_buf, d_ad_tmp,
                              d_qkv_wide, img_tokens, imlp_d, D, ctx_.stream_compute());
      cuda::launch_gelu_f16(d_mlp_buf, d_mlp_buf, static_cast<int64_t>(img_tokens) * imlp_d, false,
                            ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          d_mlp_buf, view.ptr("img_mlp2_w"), im2->dtype, view.ptr("img_mlp2_b"),
          im2b ? im2b->dtype : formats::WeightDType::F32, d_proj_out, img_tokens, D, imlp_d,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, im2->weight_scale);
      adapters.apply_streamed(view, dbl_adapters[bi], "img_mlp.2", d_mlp_buf, d_proj_out, d_ad_tmp,
                              d_qkv_wide, img_tokens, D, imlp_d, ctx_.stream_compute());
      LaunchAdaLnGatedAddF32FromF16(d_img_f32, d_proj_out, mod_ptr(img_off + 5), img_tokens, D,
                                    ctx_.stream_compute());

      streamer.release_block(static_cast<size_t>(bi));
    }

    for (int si = 0; si < n_single; ++si) {
      const size_t blk_idx = static_cast<size_t>(n_double + si);
      auto view = streamer.acquire_block(blk_idx);
      const int s_off = 3 * si;

      adaln_f32_to_f16(d_joint_f32, mod_ptr(s_off + 1), mod_ptr(s_off + 0), joint_tokens);

      const auto* l1 = view.desc("lin1_w");
      const auto* l1b = view.desc("lin1_b");
      const int wide_stride = 3 * D + single_mlp_dim;
      cuda::launch_fused_quant_gemm_f16(
          d_norm_buf, view.ptr("lin1_w"), l1->dtype, view.ptr("lin1_b"),
          l1b ? l1b->dtype : formats::WeightDType::F32, d_qkv_wide, joint_tokens, wide_stride, D,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, l1->weight_scale);
      adapters.apply_streamed(view, sgl_adapters[si], "linear1", d_norm_buf, d_qkv_wide, d_ad_tmp,
                              d_mlp_buf, joint_tokens, wide_stride, D, ctx_.stream_compute());

      ChromaSliceColsF16(d_qkv_wide, d_joint_q, joint_tokens, wide_stride, 0, D,
                         ctx_.stream_compute());
      ChromaSliceColsF16(d_qkv_wide, d_joint_k, joint_tokens, wide_stride, D, D,
                         ctx_.stream_compute());
      ChromaSliceColsF16(d_qkv_wide, d_joint_v, joint_tokens, wide_stride, 2 * D, D,
                         ctx_.stream_compute());
      ChromaSliceColsF16(d_qkv_wide, d_mlp_buf, joint_tokens, wide_stride, 3 * D, single_mlp_dim,
                         ctx_.stream_compute());
      cuda::launch_gelu_f16(d_mlp_buf, d_mlp_buf,
                            static_cast<int64_t>(joint_tokens) * single_mlp_dim, false,
                            ctx_.stream_compute());

      if (view.has("qn_w")) {
        cuda::launch_dequantize_to_fp32(view.ptr("qn_w"), view.desc("qn_w")->dtype, d_qn_f32,
                                        head_dim, ctx_.stream_compute());
        cuda::launch_qk_rmsnorm_f16(d_joint_q, d_qn_f32, joint_tokens * num_heads, head_dim, 1e-6f,
                                    ctx_.stream_compute());
      }
      if (view.has("kn_w")) {
        cuda::launch_dequantize_to_fp32(view.ptr("kn_w"), view.desc("kn_w")->dtype, d_kn_f32,
                                        head_dim, ctx_.stream_compute());
        cuda::launch_qk_rmsnorm_f16(d_joint_k, d_kn_f32, joint_tokens * num_heads, head_dim, 1e-6f,
                                    ctx_.stream_compute());
      }

      cuda::launch_rope_3d_inplace_f16(d_joint_q, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                       16, 56, 56, 10000.0f, ctx_.stream_compute());
      cuda::launch_rope_3d_inplace_f16(d_joint_k, d_pos_ids, 1, joint_tokens, num_heads, head_dim,
                                       16, 56, 56, 10000.0f, ctx_.stream_compute());
      cuda::launch_flash_attention_f16(d_joint_q, d_joint_k, d_joint_v, d_joint_attn, 1,
                                       joint_tokens, joint_tokens, num_heads, num_heads, head_dim,
                                       attn_scale, false, false, ctx_.stream_compute());

      const int cat_cols = D + single_mlp_dim;
      const int64_t tot_cat = static_cast<int64_t>(joint_tokens) * cat_cols;
      ChromaConcatCols2DKernel<<<static_cast<int>((tot_cat + 255) / 256), 256, 0,
                                 ctx_.stream_compute()>>>(
          d_joint_attn, D, d_mlp_buf, single_mlp_dim, d_qkv_wide, joint_tokens);
      BD_CUDA_CHECK(cudaGetLastError());

      const auto* l2 = view.desc("lin2_w");
      const auto* l2b = view.desc("lin2_b");
      cuda::launch_fused_quant_gemm_f16(
          d_qkv_wide, view.ptr("lin2_w"), l2->dtype, view.ptr("lin2_b"),
          l2b ? l2b->dtype : formats::WeightDType::F32, d_proj_out, joint_tokens, D, cat_cols,
          ctx_.stream_compute(), cuda::GemmActivation::NONE, false, l2->weight_scale);
      adapters.apply_streamed(view, sgl_adapters[si], "linear2", d_qkv_wide, d_proj_out, d_ad_tmp,
                              d_mlp_buf, joint_tokens, D, cat_cols, ctx_.stream_compute());
      LaunchAdaLnGatedAddF32FromF16(d_joint_f32, d_proj_out, mod_ptr(s_off + 2), joint_tokens, D,
                                    ctx_.stream_compute());

      streamer.release_block(blk_idx);
    }

    // Final Layer: shift = 342, scale = 343 (Chroma LastLayer)
    const float* d_img_final = d_joint_f32 + static_cast<size_t>(txt_tokens) * D;
    adaln_f32_to_f16(d_img_final, mod_ptr(343), mod_ptr(342), img_tokens);
    cuda::launch_fused_quant_gemm_f16(
        d_norm_buf, d_fl_lin_w, fl_lin_desc.dtype, d_fl_lin_b,
        fl_lin_b_ti ? fl_lin_b_ti->dtype : formats::WeightDType::F32, d_patches, img_tokens,
        patch_dim, D, ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
        fl_lin_desc.weight_scale);
    cuda::launch_unpatchify_2x2_f16_to_f32(d_patches, d_vel_out, 1, lat_c, lat_h, lat_w,
                                           ctx_.stream_compute());
  };

  TeaCache teacache(req.teacache_thresh);
  teacache.configure(req.enable_teacache, req.teacache_thresh);
  teacache.reset(steps, lat_numel, vram_);

  for (int step = start_step; step < steps; ++step) {
    if (lm.is_abort_requested()) break;
    const auto t_step0 = std::chrono::steady_clock::now();
    const float sigma = sigmas[step];
    const float raw_sigma_next = sigmas[step + 1];
    const float step_frac = static_cast<float>(step - start_step) /
                            static_cast<float>(std::max(1, steps - start_step));
    const float sigma_next = (raw_sigma_next > 0.0f && req.detail_daemon_amount > 1e-4f)
                                 ? apply_detail_daemon_sigma(raw_sigma_next, step_frac,
                                                             req.detail_daemon_amount,
                                                             req.detail_daemon_start,
                                                             req.detail_daemon_end)
                                 : raw_sigma_next;

    UploadPinnedBytesAsync(pinned_, d_step_mods, step_mods_f32[step].data(),
                           static_cast<size_t>(kModCount) * D * sizeof(float),
                           ctx_.stream_compute());

    // TeaCache compares modulation vector 343/0 between steps
    const bool skipped =
        teacache.should_skip_step(step, d_step_mods, D, ctx_.stream_compute());
    if (skipped) {
      teacache.apply_cached_output(d_vel, lat_numel, ctx_.stream_compute());
    } else {
      run_chroma_pass(d_txt_cond_base, d_vel);
      if (use_cfg) {
        if (req.cfg_zero_last_steps && step >= steps - 2) {
          // Skip uncond pass on final 2 steps
        } else {
          run_chroma_pass(d_txt_uncond_base, d_vel_uncond);
          cuda::launch_axpby_f32(req.cfg_scale, d_vel, 1.0f - req.cfg_scale, d_vel_uncond, d_vel,
                                 lat_numel, ctx_.stream_compute());
        }
      }
      teacache.update_cache(d_vel, lat_numel, ctx_.stream_compute());
    }

    cuda::launch_axpby_f32(1.0f, d_x_lat, -sigma, d_vel, d_denoised_est, lat_numel,
                           ctx_.stream_compute());
    cuda::launch_axpby_f32(1.0f, d_x_lat, sigma_next - sigma, d_vel, d_x_lat, lat_numel,
                           ctx_.stream_compute());
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

    const double step_ms =
        std::max(1e-3, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                 t_step0)
                           .count());
    if (progress_cb) {
      StepProgress prog;
      prog.step = step - start_step + 1;
      prog.total_steps = std::max(1, steps - start_step);
      prog.iterations_per_sec = 1000.0 / step_ms;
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
                                cudaMemcpyDeviceToHost, ctx_.stream_d2h()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_d2h()));
  adapters.close_all();
}

void ChromaPipeline::run_stage3_tiled_vae(formats::ModelTensorStore& store,
                                          const GenerationRequest& req,
                                          const std::vector<float>& host_latents, int lat_c,
                                          int lat_h, int lat_w, std::vector<uint8_t>& rgb8_out) {
  const std::string vae_file = FindCompanionBySubtype(
      req.vae_path, req.model_path, formats::ModelArch::COMPONENT_VAE, "flux-16ch", "ae");
  if (!vae_file.empty()) {
    formats::ModelTensorStore ext_vae;
    ext_vae.add_file(vae_file);
    execute_kl_vae_decoder_gpu(ext_vae, host_latents, lat_c, lat_h, lat_w, 0.3611f, 0.1159f,
                               false, rgb8_out);
    ext_vae.close_all();
    return;
  }
  if (store.find("first_stage_model.decoder.conv_in.weight") != nullptr ||
      store.find("vae.decoder.conv_in.weight") != nullptr ||
      store.find("decoder.conv_in.weight") != nullptr) {
    execute_kl_vae_decoder_gpu(store, host_latents, lat_c, lat_h, lat_w, 0.3611f, 0.1159f, false,
                               rgb8_out);
    return;
  }
  throw std::runtime_error(
      "Chroma requires FLUX 16-ch VAE (e.g. models/vae/ae.safetensors). Wan 2.1 VAE is "
      "incompatible.");
}

}  // namespace betterdiff::pipelines
