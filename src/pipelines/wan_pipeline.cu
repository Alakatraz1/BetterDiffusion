#include "betterdiff/pipelines/wan_pipeline.hpp"

#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/cuda/kernels_attention.cuh"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/cuda/kernels_vae.cuh"
#include "betterdiff/cuda/kernels_vae3d.cuh"
#include "betterdiff/pipelines/pipeline_utils.cuh"
#include "betterdiff/server/video_encoder.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace betterdiff::pipelines {

namespace {

constexpr float kWanVaeMean[16] = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
     0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f};
constexpr float kWanVaeStd[16] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};

struct CudaGraphHandle {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~CudaGraphHandle() { reset(); }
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

std::string ToLowerStr(std::string s) {
  for (size_t i = 0; i < s.size(); ++i) {
    s[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
  }
  return s;
}

bool HasExt(const fs::path& p) {
  std::string ext = ToLowerStr(p.extension().string());
  return (ext == ".safetensors" || ext == ".gguf");
}

std::string FindCompanionFile(const std::string& explicit_path, const std::string& model_path,
                              formats::ModelArch target_arch, const std::string& name_hint) {
  if (!explicit_path.empty() && fs::exists(explicit_path)) return explicit_path;
  std::vector<fs::path> dirs;
  if (!model_path.empty()) {
    fs::path mp(model_path);
    dirs.push_back(mp.parent_path());
    fs::path p1 = mp.parent_path().parent_path();
    if (!p1.empty()) {
      dirs.push_back(p1);
      dirs.push_back(p1 / "vae");
      dirs.push_back(p1 / "encoders");
      dirs.push_back(p1 / "text_encoders");
    }
  }
  dirs.push_back(fs::current_path() / "models" / "vae");
  dirs.push_back(fs::current_path() / "models" / "encoders");

  for (const auto& d : dirs) {
    std::error_code ec;
    if (d.empty() || !fs::exists(d, ec)) continue;
    for (const auto& e : fs::directory_iterator(d, ec)) {
      if (!e.is_regular_file() || !HasExt(e.path())) continue;
      const std::string low = ToLowerStr(e.path().filename().string());
      if (!name_hint.empty() && low.find(name_hint) == std::string::npos) continue;
      try {
        auto mi = formats::ModelInspector::inspect_file(e.path().string());
        if (mi.arch == target_arch) return e.path().string();
      } catch (...) {
      }
    }
  }
  return "";
}

std::string FindSpieceModel(const std::string& umt5_path, const std::string& model_path) {
  std::vector<fs::path> candidates;
  auto push_dir = [&](const fs::path& d) {
    if (d.empty()) return;
    candidates.push_back(d / "spiece.model");
    candidates.push_back(d / "umt5_spiece.model");
  };
  if (!umt5_path.empty()) {
    push_dir(fs::path(umt5_path).parent_path());
    push_dir(fs::path(umt5_path).parent_path().parent_path());
  }
  if (!model_path.empty()) {
    push_dir(fs::path(model_path).parent_path());
    push_dir(fs::path(model_path).parent_path().parent_path() / "encoders");
  }
  push_dir(fs::current_path() / "models" / "encoders");
  for (const auto& c : candidates) {
    std::error_code ec;
    if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) return c.string();
  }
  return "";
}

using LoraPairList = std::vector<std::pair<const formats::ModelTensorStore*, float>>;

cuda::StreamTensorDesc WanDesc(const std::string& key, const formats::TensorInfo* ti,
                               const LoraPairList* loras = nullptr,
                               const std::string& lora_base = "") {
  cuda::StreamTensorDesc d;
  d.key = key;
  if (ti != nullptr) {
    d.dtype = ti->dtype;
    d.shape = ti->shape;
    d.mmap_src = ti->data;
    d.byte_size = ti->byte_size;
    if (loras != nullptr && !lora_base.empty()) {
      for (const auto& [ls, strength] : *loras) {
        if (ls == nullptr || std::fabs(strength) <= 1e-5f) continue;
        const auto* down = ls->find_any({lora_base + ".lora_down.weight", lora_base + ".lora_A.weight"});
        const auto* up = ls->find_any({lora_base + ".lora_up.weight", lora_base + ".lora_B.weight"});
        if (down != nullptr && up != nullptr) {
          cuda::HostLoraPair lp;
          lp.lora_down = down;
          lp.lora_up = up;
          float alpha = static_cast<float>(down->shape[0]);
          if (const auto* ati = ls->find(lora_base + ".alpha"); ati != nullptr && ati->data != nullptr) {
            if (ati->dtype == formats::WeightDType::F32) alpha = *static_cast<const float*>(ati->data);
          }
          lp.scale = (alpha / static_cast<float>(std::max<int64_t>(1, down->shape[0]))) * strength;
          d.loras.push_back(lp);
        }
      }
    }
  }
  return d;
}

void* UploadRawArena(core::VramArena& vram, core::PinnedHostArena& pinned, cuda::CudaContext& ctx,
                     const formats::TensorInfo* ti) {
  if (ti == nullptr || ti->data == nullptr || ti->byte_size == 0) return nullptr;
  void* d_ptr = vram.alloc(ti->byte_size, 256);
  void* p_buf = pinned.alloc(ti->byte_size, 256);
  std::memcpy(p_buf, ti->data, ti->byte_size);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_ptr, p_buf, ti->byte_size, cudaMemcpyHostToDevice,
                                ctx.stream_compute()));
  return d_ptr;
}

float* UploadVecFp32Arena(core::VramArena& vram, core::PinnedHostArena& pinned,
                          cuda::CudaContext& ctx, const formats::TensorInfo* ti) {
  if (ti == nullptr) return nullptr;
  const int64_t n = ti->numel();
  void* d_raw = UploadRawArena(vram, pinned, ctx, ti);
  if (ti->dtype == formats::WeightDType::F32) return static_cast<float*>(d_raw);
  float* d_f32 = vram.alloc_typed<float>(static_cast<size_t>(n), 256);
  cuda::launch_dequantize_to_fp32(d_raw, ti->dtype, d_f32, n, ctx.stream_compute());
  return d_f32;
}

// Wan 2.1 Patchify (1, 2, 2): [C_in, T_lat, H_lat, W_lat] F32 -> [T_lat * H_p * W_p, C_in * 4] F16
// Channel order matches Conv3d weight [1536, C_in, 1, 2, 2]: vec[(c * 2 + py) * 2 + px].
__global__ void PatchifyWan1x2x2Kernel(const float* __restrict__ lat, __half* __restrict__ tokens,
                                       int C_in, int T_lat, int H_lat, int W_lat) {
  const int H_p = H_lat >> 1;
  const int W_p = W_lat >> 1;
  const int seq_len = T_lat * H_p * W_p;
  const int patch_dim = C_in * 4;
  const int64_t total = static_cast<int64_t>(seq_len) * patch_dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int d = static_cast<int>(idx % patch_dim);
  const int tok = static_cast<int>(idx / patch_dim);

  const int px = d & 1;
  const int py = (d >> 1) & 1;
  const int c = d >> 2;

  const int wp = tok % W_p;
  const int rem = tok / W_p;
  const int hp = rem % H_p;
  const int tp = rem / H_p;

  const int h = hp * 2 + py;
  const int w = wp * 2 + px;
  const int64_t src_idx = ((static_cast<int64_t>(c) * T_lat + tp) * H_lat + h) * W_lat + w;
  tokens[idx] = __float2half(lat[src_idx]);
}

// Wan 2.1 I2V (36-ch) Patchify: builds [noisy_x(16), mask(4), cond_lat(16)] on the fly!
__global__ void PatchifyWanI2vKernel(const float* __restrict__ noisy_x,
                                     const float* __restrict__ cond_lat, __half* __restrict__ tokens,
                                     int T_lat, int H_lat, int W_lat) {
  const int C_tot = 36;
  const int H_p = H_lat >> 1;
  const int W_p = W_lat >> 1;
  const int seq_len = T_lat * H_p * W_p;
  const int patch_dim = C_tot * 4;
  const int64_t total = static_cast<int64_t>(seq_len) * patch_dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int d = static_cast<int>(idx % patch_dim);
  const int tok = static_cast<int>(idx / patch_dim);
  const int px = d & 1;
  const int py = (d >> 1) & 1;
  const int c = d >> 2;

  const int wp = tok % W_p;
  const int rem = tok / W_p;
  const int hp = rem % H_p;
  const int tp = rem / H_p;

  const int h = hp * 2 + py;
  const int w = wp * 2 + px;
  float val = 0.0f;
  if (c < 16) {
    val = noisy_x[((static_cast<int64_t>(c) * T_lat + tp) * H_lat + h) * W_lat + w];
  } else if (c < 20) {
    val = (tp == 0) ? 1.0f : 0.0f;
  } else {
    const int cc = c - 20;
    val = (cond_lat != nullptr)
              ? cond_lat[((static_cast<int64_t>(cc) * T_lat + tp) * H_lat + h) * W_lat + w]
              : 0.0f;
  }
  tokens[idx] = __float2half(val);
}

// Wan 2.1 Unpatchify (1, 2, 2): [T_lat * H_p * W_p, 64] F16 -> [16, T_lat, H_lat, W_lat] F32
// Output channel order from Linear(1536 -> 64): [pT=1, pH=2, pW=2, C=16] => d = (py*2 + px)*16 + c!
__global__ void UnpatchifyWan1x2x2Kernel(const __half* __restrict__ head_out,
                                         float* __restrict__ lat_out, int C_out, int T_lat,
                                         int H_lat, int W_lat) {
  const int H_p = H_lat >> 1;
  const int W_p = W_lat >> 1;
  const int64_t total = static_cast<int64_t>(C_out) * T_lat * H_lat * W_lat;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int w = static_cast<int>(idx % W_lat);
  int64_t rem = idx / W_lat;
  const int h = static_cast<int>(rem % H_lat);
  rem /= H_lat;
  const int tp = static_cast<int>(rem % T_lat);
  const int c = static_cast<int>(rem / T_lat);

  const int hp = h >> 1;
  const int py = h & 1;
  const int wp = w >> 1;
  const int px = w & 1;

  const int tok = (tp * H_p + hp) * W_p + wp;
  const int d = (py * 2 + px) * C_out + c;
  lat_out[idx] = __half2float(head_out[static_cast<int64_t>(tok) * (4 * C_out) + d]);
}

// Computes mod_sum[6, dim] = mod_blk[6, dim] (FP16/BF16/F32) + e0_proj[6 * dim] (FP16 -> FP32)
__global__ void CombineMod6Kernel(const float* __restrict__ mod_blk,
                                  const __half* __restrict__ e0_proj, float* __restrict__ out6,
                                  int total_elems) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  out6[idx] = mod_blk[idx] + __half2float(e0_proj[idx]);
}

__global__ void NegateNegF32Kernel(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ out, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  // Standard CFG on velocity v = v_uncond + cfg_scale * (v_cond - v_uncond)
  // Layout in d_out2: [cond (0..n-1), uncond (n..2n-1)]
  (void)a;
  (void)b;
  (void)out;
}

__global__ void ZeroNcdhwChannelSliceKernel(__half* dst, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = __float2half(0.0f);
}

// ============================================================================
// Wan 2.1 Causal Conv3D VAE Decoder Graph Helper
// ============================================================================

struct WanConv3dWeights {
  const formats::TensorInfo* w = nullptr;
  const formats::TensorInfo* b = nullptr;
  void* d_w = nullptr;
  void* d_w_last_f16 = nullptr;
  void* d_b = nullptr;
  __half* d_cache = nullptr;
  int c_out = 0;
  int c_in = 0;
  int kt = 1;
  int kh = 1;
  int kw = 1;
  int cache_h = 0;
  int cache_w = 0;
};

struct WanResBlock3dWeights {
  float* n0_g = nullptr;
  WanConv3dWeights c0;
  float* n1_g = nullptr;
  WanConv3dWeights c1;
  bool has_skip = false;
  WanConv3dWeights skip;
};

struct WanResampleWeights {
  WanConv3dWeights spatial_conv;  // 2D Conv [C_out, C_in, 3, 3]
  bool has_time_conv = false;
  WanConv3dWeights time_conv;     // 3D Conv [2*C_in, C_in, 3, 1, 1]
};

WanConv3dWeights LoadConv3dW(const formats::ModelTensorStore& store, const std::string& w_key,
                             const std::string& b_key, core::VramArena& vram,
                             core::PinnedHostArena& pinned, cuda::CudaContext& ctx,
                             bool single_frame_fast = false) {
  WanConv3dWeights cw;
  cw.w = store.find(w_key);
  cw.b = store.find(b_key);
  if (cw.w == nullptr) throw std::runtime_error("Wan VAE missing tensor: " + w_key);
  cw.d_b = UploadRawArena(vram, pinned, ctx, cw.b);
  cw.c_out = static_cast<int>(cw.w->shape[0]);
  cw.c_in = static_cast<int>(cw.w->shape[1]);
  if (cw.w->shape.size() == 5) {
    cw.kt = static_cast<int>(cw.w->shape[2]);
    cw.kh = static_cast<int>(cw.w->shape[3]);
    cw.kw = static_cast<int>(cw.w->shape[4]);
  } else {
    cw.kt = 1;
    cw.kh = static_cast<int>(cw.w->shape[2]);
    cw.kw = static_cast<int>(cw.w->shape[3]);
  }
  // When T_lat == 1 with zero causal history, CausalConv3d(kt=3, pad_t=2) reduces exactly to 2D
  // Conv on the final temporal slice dt = kt - 1, avoiding 3x conv work & 2/3 of weight VRAM.
  if (single_frame_fast && cw.kt == 3 && cw.w->data != nullptr &&
      (cw.w->dtype == formats::WeightDType::F32 || cw.w->dtype == formats::WeightDType::BF16 ||
       cw.w->dtype == formats::WeightDType::F16)) {
    const int64_t khw = static_cast<int64_t>(cw.kh) * cw.kw;
    const int64_t slice_elems = static_cast<int64_t>(cw.c_out) * cw.c_in * khw;
    const size_t slice_bytes = static_cast<size_t>(slice_elems) * sizeof(uint16_t);
    auto* h_f16 = static_cast<uint16_t*>(pinned.alloc(slice_bytes, 256, true));
    const int dt = cw.kt - 1;
    const int64_t pairs = static_cast<int64_t>(cw.c_out) * cw.c_in;
    if (cw.w->dtype == formats::WeightDType::F16) {
      const auto* src = static_cast<const uint16_t*>(cw.w->data);
      for (int64_t p = 0; p < pairs; ++p) {
        std::memcpy(h_f16 + p * khw, src + (p * cw.kt + dt) * khw,
                    static_cast<size_t>(khw) * sizeof(uint16_t));
      }
    } else if (cw.w->dtype == formats::WeightDType::BF16) {
      const auto* src = static_cast<const uint16_t*>(cw.w->data);
      for (int64_t p = 0; p < pairs; ++p) {
        const uint16_t* row = src + (p * cw.kt + dt) * khw;
        uint16_t* dst = h_f16 + p * khw;
        for (int64_t k = 0; k < khw; ++k) {
          uint32_t bits = static_cast<uint32_t>(row[k]) << 16;
          float fv = 0.0f;
          std::memcpy(&fv, &bits, 4);
          dst[k] = cuda::FloatToFp16Bits(fv);
        }
      }
    } else {
      const auto* src = static_cast<const float*>(cw.w->data);
      for (int64_t p = 0; p < pairs; ++p) {
        const float* row = src + (p * cw.kt + dt) * khw;
        uint16_t* dst = h_f16 + p * khw;
        for (int64_t k = 0; k < khw; ++k) {
          dst[k] = cuda::FloatToFp16Bits(row[k]);
        }
      }
    }
    cw.d_w_last_f16 = vram.alloc(slice_bytes, 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(cw.d_w_last_f16, h_f16, slice_bytes, cudaMemcpyHostToDevice,
                                  ctx.stream_compute()));
  } else {
    cw.d_w = UploadRawArena(vram, pinned, ctx, cw.w);
  }
  return cw;
}

void RunCausalConv3dBlock(const WanConv3dWeights& cw, const __half* d_in, int T_in, int H, int W,
                          __half* d_out, __half* d_w_slice, __half* d_tmp, bool update_cache,
                          cudaStream_t stream, bool cache_is_zero = false) {
  if (cw.kt == 1 && cw.kh == 1 && cw.kw == 1) {
    cuda::launch_conv2d_nchw_f16(d_in, cw.d_w, cw.w->dtype, cw.d_b,
                                 cw.b ? cw.b->dtype : formats::WeightDType::F32, d_out, 1, cw.c_in,
                                 T_in * H, W, cw.c_out, 1, 1, 1, 0, stream);
    return;
  }
  if (cw.d_w_last_f16 != nullptr && T_in == 1) {
    cuda::launch_conv2d_nchw_f16(d_in, cw.d_w_last_f16, formats::WeightDType::F16, cw.d_b,
                                 cw.b ? cw.b->dtype : formats::WeightDType::F32, d_out, 1, cw.c_in,
                                 H, W, cw.c_out, cw.kh, cw.kw, 1, cw.kh / 2, stream);
    return;
  }
  const int pad_t = (cw.kt == 3) ? 2 : 0;
  const int pad_hw = cw.kh / 2;
  cuda::launch_causal_conv3d_f16(
      d_in, cw.d_w, cw.w->dtype, cw.d_b, cw.b ? cw.b->dtype : formats::WeightDType::F32,
      cw.d_cache, update_cache ? cw.d_cache : nullptr, (cw.kt == 3) ? 2 : 0, d_out, d_w_slice,
      d_tmp, cw.c_in, T_in, H, W, cw.c_out, cw.kt, cw.kh, cw.kw, 1, 1, pad_t, pad_hw, stream,
      cache_is_zero);
}

void RunWanResBlock3d(WanResBlock3dWeights& rb, const __half* d_in, int T_in, int H, int W,
                      __half* d_out, __half* d_a, __half* d_b, __half* d_w_slice, __half* d_tmp,
                      cudaStream_t stream, bool cache_is_zero = false) {
  const int THW = T_in * H * W;
  cuda::launch_channel_rmsnorm_3d_f16(d_in, rb.n0_g, nullptr, d_a, rb.c0.c_in, THW, 1e-12f, stream);
  cuda::launch_silu_f16(d_a, d_a, static_cast<int64_t>(rb.c0.c_in) * THW, stream);
  RunCausalConv3dBlock(rb.c0, d_a, T_in, H, W, d_b, d_w_slice, d_tmp, true, stream, cache_is_zero);

  cuda::launch_channel_rmsnorm_3d_f16(d_b, rb.n1_g, nullptr, d_a, rb.c1.c_in, THW, 1e-12f, stream);
  cuda::launch_silu_f16(d_a, d_a, static_cast<int64_t>(rb.c1.c_in) * THW, stream);
  RunCausalConv3dBlock(rb.c1, d_a, T_in, H, W, d_out, d_w_slice, d_tmp, true, stream, cache_is_zero);

  if (rb.has_skip) {
    RunCausalConv3dBlock(rb.skip, d_in, T_in, H, W, d_a, d_w_slice, d_tmp, false, stream,
                         cache_is_zero);
    cuda::launch_residual_add_f16(d_out, d_a, d_out, static_cast<int64_t>(rb.c1.c_out) * THW,
                                  stream);
  } else {
    cuda::launch_residual_add_f16(d_out, d_in, d_out, static_cast<int64_t>(rb.c1.c_out) * THW,
                                  stream);
  }
}

void NcdhwToHostRgbFrames(const __half* d_ncdhw, int T, int H, int W,
                          std::vector<std::vector<float>>& frames_nchw_f32,
                          cudaStream_t stream) {
  const size_t plane = static_cast<size_t>(H) * W;
  const size_t tot = static_cast<size_t>(3) * T * plane;
  std::vector<uint16_t> h16(tot);
  BD_CUDA_CHECK(cudaMemcpyAsync(h16.data(), d_ncdhw, tot * sizeof(__half), cudaMemcpyDeviceToHost,
                                stream));
  BD_CUDA_CHECK(cudaStreamSynchronize(stream));

  for (int t = 0; t < T; ++t) {
    std::vector<float> nchw(3 * plane);
    for (int c = 0; c < 3; ++c) {
      const size_t src_base = (static_cast<size_t>(c) * T + t) * plane;
      const size_t dst_base = static_cast<size_t>(c) * plane;
      for (size_t i = 0; i < plane; ++i) {
        nchw[dst_base + i] = cuda::Fp16BitsToFloat(h16[src_base + i]);
      }
    }
    frames_nchw_f32.push_back(std::move(nchw));
  }
}

}  // namespace

WanPipeline::WanPipeline(cuda::CudaContext& ctx, core::VramArena& vram,
                         core::PinnedHostArena& pinned)
    : PipelineBase(ctx, vram, pinned) {}

CachedConditioning WanPipeline::run_stage1_encode(formats::ModelTensorStore& store,
                                                  const GenerationRequest& req) {
  CachedConditioning out;
  out.seq_len = 512;
  out.context_dim = 4096;
  out.pooled_dim = 0;

  const std::string t5_file =
      FindCompanionFile(req.t5_path, req.model_path, formats::ModelArch::COMPONENT_T5, "umt5");
  if (t5_file.empty()) {
    throw std::runtime_error(
        "Wan 2.1 UMT5-XXL encoder not found. Pass --umt5 <path> or select UMT5 in Companion Models.");
  }

  formats::ModelTensorStore umt5_store;
  umt5_store.add_file(t5_file);

  if (!umt5_tokenizer_.is_loaded()) {
    const std::string spm_path = FindSpieceModel(t5_file, req.model_path);
    if (!spm_path.empty() && umt5_tokenizer_.load_spiece_model(spm_path)) {
      // Loaded official UMT5 256k SentencePiece Unigram vocab
    } else {
      bool loaded_gguf = false;
      for (const auto& g : umt5_store.gguf_files()) {
        if (umt5_tokenizer_.load_from_gguf(*g)) {
          loaded_gguf = true;
          break;
        }
      }
      if (!loaded_gguf) umt5_tokenizer_.init_synthetic_fallback();
    }
  }

  size_t pos_valid = 0;
  auto pos_ids = umt5_tokenizer_.encode(req.prompt, 512, true, &pos_valid);
  std::vector<float> pos_hid;
  execute_t5_encoder_gpu(umt5_store, pos_ids, pos_hid, pos_valid, /*zero_pad_output=*/true);
  out.cond_context_fp16.resize(pos_hid.size());
  for (size_t i = 0; i < pos_hid.size(); ++i) {
    out.cond_context_fp16[i] = cuda::FloatToFp16Bits(pos_hid[i]);
  }

  if (req.cfg_scale > 1.001f) {
    size_t neg_valid = 0;
    auto neg_ids = umt5_tokenizer_.encode(req.negative_prompt, 512, true, &neg_valid);
    std::vector<float> neg_hid;
    execute_t5_encoder_gpu(umt5_store, neg_ids, neg_hid, neg_valid, /*zero_pad_output=*/true);
    out.uncond_context_fp16.resize(neg_hid.size());
    for (size_t i = 0; i < neg_hid.size(); ++i) {
      out.uncond_context_fp16[i] = cuda::FloatToFp16Bits(neg_hid[i]);
    }
  }
  umt5_store.close_all();
  vram_.reset_stage();
  pinned_.reset();

  // Optional I2V First-Frame Encode (Wan2.1-Fun-1.3B-InP / in_dim >= 32)
  const auto* patch_w =
      store.find_any({"model.diffusion_model.patch_embedding.weight", "patch_embedding.weight"});
  const int in_dim =
      (patch_w != nullptr && patch_w->shape.size() >= 2) ? static_cast<int>(patch_w->shape[1]) : 16;
  if (in_dim >= 32 && !req.init_image_rgb8.empty()) {
    const int T_lat = 1 + std::max(0, req.num_frames - 1) / 4;
    const int H_lat = req.height / 8;
    const int W_lat = req.width / 8;
    out.init_latents_fp32.assign(static_cast<size_t>(16) * T_lat * H_lat * W_lat, 0.0f);
    const std::string vae_file =
        FindCompanionFile(req.vae_path, req.model_path, formats::ModelArch::COMPONENT_VAE, "wan");
    if (!vae_file.empty()) {
      std::vector<float> f0_lat;
      int fc = 16, fh = H_lat, fw = W_lat;
      EncodeWan21VaeFrame(ctx_, vram_, pinned_, vae_file, req.init_image_rgb8.data(), req.height,
                          req.width, f0_lat, fc, fh, fw);
      const size_t lat_hw = static_cast<size_t>(H_lat) * W_lat;
      if (f0_lat.size() == 16 * lat_hw) {
        for (int c = 0; c < 16; ++c) {
          for (size_t hw = 0; hw < lat_hw; ++hw) {
            out.init_latents_fp32[(static_cast<size_t>(c) * T_lat + 0) * lat_hw + hw] =
                f0_lat[static_cast<size_t>(c) * lat_hw + hw];
          }
        }
      }
    }
  }

  return out;
}

void WanPipeline::run_stage2_denoise(formats::ModelTensorStore& store,
                                     const formats::ModelTensorStore* lora_store,
                                     const GenerationRequest& req, const CachedConditioning& cond,
                                     std::vector<float>& host_latents_out, int& lat_c, int& lat_h,
                                     int& lat_w, int& teacache_skips_out, uint64_t& pcie_bytes_out,
                                     ProgressCallback progress_cb) {
  std::string pfx = "";
  if (store.find("model.diffusion_model.patch_embedding.weight") != nullptr) {
    pfx = "model.diffusion_model.";
  }

  const auto* patch_w = store.find(pfx + "patch_embedding.weight");
  const auto* patch_b = store.find(pfx + "patch_embedding.bias");
  if (patch_w == nullptr) {
    throw std::runtime_error("Wan 2.1 patch_embedding.weight not found in checkpoint");
  }

  const int D = static_cast<int>(patch_w->shape[0]);  // 1536 for Wan 2.1 1.3B
  const int in_dim = (patch_w->shape.size() >= 2) ? static_cast<int>(patch_w->shape[1]) : 16;
  const int H_heads = (D == 1536) ? 12 : std::max(1, D / 128);
  const int head_dim = D / H_heads;  // 128
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  const int num_frames = std::max(1, req.num_frames);
  const int T_lat = 1 + (num_frames - 1) / 4;
  lat_c = 16;
  lat_h = req.height / 8;
  lat_w = req.width / 8;
  // Ensure H_lat and W_lat are even for (1, 2, 2) patchify
  if ((lat_h & 1) != 0) lat_h -= 1;
  if ((lat_w & 1) != 0) lat_w -= 1;
  const int H_p = lat_h / 2;
  const int W_p = lat_w / 2;
  const int seq_len = T_lat * H_p * W_p;
  const size_t lat_numel = static_cast<size_t>(lat_c) * T_lat * lat_h * lat_w;

  // Discover all 30 transformer blocks
  int num_layers = 0;
  int ffn_dim = D * 5;
  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  LoraPairList active_loras;
  if (lora_store != nullptr && std::fabs(req.lora_strength) > 1e-5f) {
    active_loras.push_back({lora_store, req.lora_strength});
  }
  std::vector<std::unique_ptr<formats::ModelTensorStore>> extra_lora_stores;
  for (const auto& xl : req.extra_loras) {
    if (!xl.path.empty() && fs::exists(xl.path) && std::fabs(xl.strength) > 1e-5f) {
      auto es = std::make_unique<formats::ModelTensorStore>();
      es->add_file(xl.path);
      active_loras.push_back({es.get(), xl.strength});
      extra_lora_stores.push_back(std::move(es));
    }
  }

  for (int l = 0; l < 64; ++l) {
    const std::string bp = pfx + "blocks." + std::to_string(l);
    const std::string lbp = "lora_unet_blocks_" + std::to_string(l);
    const auto* sq_w = store.find(bp + ".self_attn.q.weight");
    if (sq_w == nullptr) break;
    ++num_layers;

    const auto* f0_w = store.find(bp + ".ffn.0.weight");
    if (f0_w != nullptr && !f0_w->shape.empty()) {
      ffn_dim = static_cast<int>(f0_w->shape[0]);
    }

    std::vector<cuda::StreamTensorDesc> descs = {
        WanDesc("mod", store.find(bp + ".modulation")),
        WanDesc("sq_w", sq_w, &active_loras, lbp + "_self_attn_q"),
        WanDesc("sq_b", store.find(bp + ".self_attn.q.bias")),
        WanDesc("sk_w", store.find(bp + ".self_attn.k.weight"), &active_loras, lbp + "_self_attn_k"),
        WanDesc("sk_b", store.find(bp + ".self_attn.k.bias")),
        WanDesc("sv_w", store.find(bp + ".self_attn.v.weight"), &active_loras, lbp + "_self_attn_v"),
        WanDesc("sv_b", store.find(bp + ".self_attn.v.bias")),
        WanDesc("so_w", store.find(bp + ".self_attn.o.weight"), &active_loras, lbp + "_self_attn_o"),
        WanDesc("so_b", store.find(bp + ".self_attn.o.bias")),
        WanDesc("snq_w", store.find(bp + ".self_attn.norm_q.weight")),
        WanDesc("snk_w", store.find(bp + ".self_attn.norm_k.weight")),
        WanDesc("n3_w", store.find(bp + ".norm3.weight")),
        WanDesc("n3_b", store.find(bp + ".norm3.bias")),
        WanDesc("cq_w", store.find(bp + ".cross_attn.q.weight"), &active_loras, lbp + "_cross_attn_q"),
        WanDesc("cq_b", store.find(bp + ".cross_attn.q.bias")),
        WanDesc("ck_w", store.find(bp + ".cross_attn.k.weight"), &active_loras, lbp + "_cross_attn_k"),
        WanDesc("ck_b", store.find(bp + ".cross_attn.k.bias")),
        WanDesc("cv_w", store.find(bp + ".cross_attn.v.weight"), &active_loras, lbp + "_cross_attn_v"),
        WanDesc("cv_b", store.find(bp + ".cross_attn.v.bias")),
        WanDesc("co_w", store.find(bp + ".cross_attn.o.weight"), &active_loras, lbp + "_cross_attn_o"),
        WanDesc("co_b", store.find(bp + ".cross_attn.o.bias")),
        WanDesc("cnq_w", store.find(bp + ".cross_attn.norm_q.weight")),
        WanDesc("cnk_w", store.find(bp + ".cross_attn.norm_k.weight")),
        WanDesc("f0_w", f0_w, &active_loras, lbp + "_ffn_0"),
        WanDesc("f0_b", store.find(bp + ".ffn.0.bias")),
        WanDesc("f2_w", store.find(bp + ".ffn.2.weight"), &active_loras, lbp + "_ffn_2"),
        WanDesc("f2_b", store.find(bp + ".ffn.2.bias")),
    };
    streamer.add_block("wan_blk_" + std::to_string(l), std::move(descs));
  }

  // Upload global small tensors (~35 MB total): patch_emb, time_emb, text_emb, head
  void* d_patch_w = UploadRawArena(vram_, pinned_, ctx_, patch_w);
  void* d_patch_b = UploadRawArena(vram_, pinned_, ctx_, patch_b);
  const auto* te0_w = store.find(pfx + "time_embedding.0.weight");
  const auto* te0_b = store.find(pfx + "time_embedding.0.bias");
  const auto* te2_w = store.find(pfx + "time_embedding.2.weight");
  const auto* te2_b = store.find(pfx + "time_embedding.2.bias");
  const auto* tp1_w = store.find(pfx + "time_projection.1.weight");
  const auto* tp1_b = store.find(pfx + "time_projection.1.bias");
  void* d_te0_w = UploadRawArena(vram_, pinned_, ctx_, te0_w);
  void* d_te0_b = UploadRawArena(vram_, pinned_, ctx_, te0_b);
  void* d_te2_w = UploadRawArena(vram_, pinned_, ctx_, te2_w);
  void* d_te2_b = UploadRawArena(vram_, pinned_, ctx_, te2_b);
  void* d_tp1_w = UploadRawArena(vram_, pinned_, ctx_, tp1_w);
  void* d_tp1_b = UploadRawArena(vram_, pinned_, ctx_, tp1_b);

  const auto* tx0_w = store.find(pfx + "text_embedding.0.weight");
  const auto* tx0_b = store.find(pfx + "text_embedding.0.bias");
  const auto* tx2_w = store.find(pfx + "text_embedding.2.weight");
  const auto* tx2_b = store.find(pfx + "text_embedding.2.bias");
  void* d_tx0_w = UploadRawArena(vram_, pinned_, ctx_, tx0_w);
  void* d_tx0_b = UploadRawArena(vram_, pinned_, ctx_, tx0_b);
  void* d_tx2_w = UploadRawArena(vram_, pinned_, ctx_, tx2_w);
  void* d_tx2_b = UploadRawArena(vram_, pinned_, ctx_, tx2_b);

  const auto* hd_w = store.find(pfx + "head.head.weight");
  const auto* hd_b = store.find(pfx + "head.head.bias");
  const auto* hd_mod = store.find(pfx + "head.modulation");
  void* d_hd_w = UploadRawArena(vram_, pinned_, ctx_, hd_w);
  void* d_hd_b = UploadRawArena(vram_, pinned_, ctx_, hd_b);
  float* d_hd_mod = UploadVecFp32Arena(vram_, pinned_, ctx_, hd_mod);

  // Reserve Stage 2 activations & prepare PingPongStreamer (Auto-FP8/Q4_K .bdq cache)
  const size_t act_bytes =
      (static_cast<size_t>(seq_len) * (in_dim * 4 + 7 * D + ffn_dim) +
       static_cast<size_t>(cond.seq_len) * (4 * D) + lat_numel * 12) *
          sizeof(__half) +
      32ULL * 1024ULL * 1024ULL;
  const size_t ws_reserve = std::max<size_t>(220ULL * 1024ULL * 1024ULL, act_bytes);

  std::string cache_key;
  if (!req.model_path.empty() && fs::exists(req.model_path)) {
    std::error_code ec;
    const auto fsz = fs::file_size(req.model_path, ec);
    cache_key = req.model_path + "|" + std::to_string(fsz);
  }
  streamer.prepare(ws_reserve, req.force_ping_pong, req.quant_mode, cache_key);
  for (auto& es : extra_lora_stores) es->close_all();
  extra_lora_stores.clear();
  const bool resident_graph_eligible =
      (streamer.num_streamed_blocks() == 0 && !req.force_ping_pong);

  // Build 3D Axial RoPE position IDs [seq_len, 3] on GPU (t, h, w)
  int32_t* d_pos_ids = vram_.alloc_typed<int32_t>(static_cast<size_t>(seq_len) * 3, 256);
  cuda::launch_build_rope_pos_ids_3d(d_pos_ids, T_lat, H_p, W_p, ctx_.stream_compute());

  // Pre-project UMT5 text embeddings ONCE (saves 2 * steps projections!)
  const int txt_len = cond.seq_len;
  const int txt_in_dim = cond.context_dim;
  __half* d_txt_cond_proj = vram_.alloc_typed<__half>(static_cast<size_t>(txt_len) * D, 256);
  __half* d_txt_uncond_proj = vram_.alloc_typed<__half>(static_cast<size_t>(txt_len) * D, 256);
  __half* d_txt_raw = vram_.alloc_typed<__half>(static_cast<size_t>(txt_len) * txt_in_dim, 256);
  __half* d_txt_mid = vram_.alloc_typed<__half>(static_cast<size_t>(txt_len) * D, 256);

  auto project_txt = [&](const std::vector<uint16_t>& src_u16, __half* dst_proj) {
    BD_CUDA_CHECK(cudaMemcpyAsync(d_txt_raw, src_u16.data(), src_u16.size() * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
    cuda::launch_fused_quant_gemm_f16(d_txt_raw, d_tx0_w, tx0_w->dtype, d_tx0_b,
                                      tx0_b ? tx0_b->dtype : formats::WeightDType::F32, d_txt_mid,
                                      txt_len, D, txt_in_dim, ctx_.stream_compute(),
                                      cuda::GemmActivation::GELU_TANH);
    cuda::launch_fused_quant_gemm_f16(d_txt_mid, d_tx2_w, tx2_w->dtype, d_tx2_b,
                                      tx2_b ? tx2_b->dtype : formats::WeightDType::F32, dst_proj,
                                      txt_len, D, D, ctx_.stream_compute());
  };
  project_txt(cond.cond_context_fp16, d_txt_cond_proj);
  const bool do_cfg = (req.cfg_scale > 1.001f && !cond.uncond_context_fp16.empty());
  if (do_cfg) {
    project_txt(cond.uncond_context_fp16, d_txt_uncond_proj);
  }

  // Optional I2V first-frame latent on GPU
  float* d_cond_lat = nullptr;
  if (in_dim >= 32 && cond.init_latents_fp32.size() == lat_numel) {
    d_cond_lat = vram_.alloc_typed<float>(lat_numel, 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_cond_lat, cond.init_latents_fp32.data(),
                                  lat_numel * sizeof(float), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
  }

  // Allocate sampling & activation buffers once (CUDA Graph safe!)
  float* d_x_lat = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_v_cond = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_v_uncond = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_vel = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_x0_pred = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_prev_x0 = vram_.alloc_typed<float>(lat_numel, 256);

  std::vector<float> init_noise(lat_numel);
  fill_deterministic_randn(init_noise, req.seed);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_x_lat, init_noise.data(), lat_numel * sizeof(float),
                                cudaMemcpyHostToDevice, ctx_.stream_compute()));

  __half* d_patches =
      vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * (in_dim * 4), 256);
  __half* d_x = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * D, 256);
  __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * D, 256);
  __half* d_q = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * D, 256);
  __half* d_k = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * D, 256);
  __half* d_v = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * D, 256);
  __half* d_k_txt = vram_.alloc_typed<__half>(static_cast<size_t>(txt_len) * D, 256);
  __half* d_v_txt = vram_.alloc_typed<__half>(static_cast<size_t>(txt_len) * D, 256);
  __half* d_attn = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * D, 256);
  __half* d_ffn = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * ffn_dim, 256);
  __half* d_head_out = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * 64, 256);
  __half* d_txt_active = vram_.alloc_typed<__half>(static_cast<size_t>(txt_len) * D, 256);

  float* d_t_scalar = vram_.alloc_typed<float>(1, 256);
  float* d_t_sin = vram_.alloc_typed<float>(256, 256);
  __half* d_t_sin_h = vram_.alloc_typed<__half>(256, 256);
  __half* d_e_mid = vram_.alloc_typed<__half>(D, 256);
  __half* d_e_vec_h = vram_.alloc_typed<__half>(D, 256);
  __half* d_e_silu_h = vram_.alloc_typed<__half>(D, 256);
  float* d_e_vec = vram_.alloc_typed<float>(D, 256);
  __half* d_e0_h = vram_.alloc_typed<__half>(6 * D, 256);
  float* d_blk_mod_f32 = vram_.alloc_typed<float>(6 * D, 256);
  float* d_mod_sum = vram_.alloc_typed<float>(6 * D, 256);
  float* d_hd_mod_sum = vram_.alloc_typed<float>(2 * D, 256);
  float* d_vec_tmp = vram_.alloc_typed<float>(D, 256);
  float* d_vec_tmp2 = vram_.alloc_typed<float>(D, 256);
  float* d_v_corr = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_mid_lat = vram_.alloc_typed<float>(static_cast<size_t>(16) * lat_h * lat_w, 256);
  auto ScaleOf = [](const cuda::StreamTensorDesc* d) -> float {
    return (d != nullptr) ? d->weight_scale : 1.0f;
  };

  // Build Wan FlowMatch sigmas (shift default = 5.0)
  const float shift = (req.flow_shift > 0.1f) ? req.flow_shift : 5.0f;
  std::vector<float> sigmas(static_cast<size_t>(req.steps + 1), 0.0f);
  for (int i = 0; i < req.steps; ++i) {
    float t = 1.0f - static_cast<float>(i) / static_cast<float>(req.steps);
    sigmas[i] = (shift * t) / (1.0f + (shift - 1.0f) * t);
  }
  sigmas[req.steps] = 0.0f;

  TeaCache teacache(req.teacache_thresh);
  const float wan_tc_thresh = (req.teacache_thresh >= 0.15f) ? 0.055f : req.teacache_thresh;
  teacache.configure(req.enable_teacache, wan_tc_thresh);
  teacache.reset(req.steps, lat_numel, vram_);

  CudaGraphHandle dit_graph;
  auto record_and_run_forward = [&](float* d_vel_dst) {
    auto emit_body = [&]() {
      cudaStream_t st = ctx_.stream_compute();
      // 1. Patchify latents [C_in, T_lat, H_lat, W_lat] -> [seq_len, in_dim*4] -> Linear(dim)
      const int64_t p_tot = static_cast<int64_t>(seq_len) * (in_dim * 4);
      if (in_dim >= 32) {
        PatchifyWanI2vKernel<<<static_cast<int>((p_tot + 255) / 256), 256, 0, st>>>(
            d_x_lat, d_cond_lat, d_patches, T_lat, lat_h, lat_w);
      } else {
        PatchifyWan1x2x2Kernel<<<static_cast<int>((p_tot + 255) / 256), 256, 0, st>>>(
            d_x_lat, d_patches, in_dim, T_lat, lat_h, lat_w);
      }
      cuda::launch_fused_quant_gemm_f16(
          d_patches, d_patch_w, patch_w->dtype, d_patch_b,
          patch_b ? patch_b->dtype : formats::WeightDType::F32, d_x, seq_len, D, in_dim * 4, st);

      // 2. Time embedding + 6-way projection
      cuda::launch_timestep_embedding_f32(d_t_scalar, d_t_sin, 1, 256, 10000.0f, st);
      cuda::launch_fp32_to_fp16(d_t_sin, d_t_sin_h, 256, st);
      cuda::launch_fused_quant_gemm_f16(d_t_sin_h, d_te0_w, te0_w->dtype, d_te0_b,
                                        te0_b ? te0_b->dtype : formats::WeightDType::F32,
                                        d_e_mid, 1, D, 256, st, cuda::GemmActivation::SILU);
      cuda::launch_fused_quant_gemm_f16(d_e_mid, d_te2_w, te2_w->dtype, d_te2_b,
                                        te2_b ? te2_b->dtype : formats::WeightDType::F32,
                                        d_e_vec_h, 1, D, D, st);
      cuda::launch_fp16_to_fp32(d_e_vec_h, d_e_vec, D, st);
      cuda::launch_silu_f16(d_e_vec_h, d_e_silu_h, D, st);
      cuda::launch_fused_quant_gemm_f16(d_e_silu_h, d_tp1_w, tp1_w->dtype, d_tp1_b,
                                        tp1_b ? tp1_b->dtype : formats::WeightDType::F32, d_e0_h,
                                        1, 6 * D, D, st);

      // 3. 30 Transformer Blocks
      for (int l = 0; l < num_layers; ++l) {
        auto view = streamer.acquire_block(static_cast<size_t>(l));
        const auto* md = view.desc("mod");
        cuda::launch_dequantize_to_fp32(view.ptr("mod"), md->dtype, d_blk_mod_f32, 6 * D, st);
        CombineMod6Kernel<<<(6 * D + 255) / 256, 256, 0, st>>>(d_blk_mod_f32, d_e0_h, d_mod_sum,
                                                               6 * D);
        const float* sft_msa = d_mod_sum + 0 * D;
        const float* scl_msa = d_mod_sum + 1 * D;
        const float* gat_msa = d_mod_sum + 2 * D;
        const float* sft_mlp = d_mod_sum + 3 * D;
        const float* scl_mlp = d_mod_sum + 4 * D;
        const float* gat_mlp = d_mod_sum + 5 * D;

        // Self-Attention (non-affine LN + AdaLN -> Q/K/V -> full-dim QK RMSNorm -> 3D RoPE -> FA2)
        cuda::launch_fused_layernorm_adaln_f16(d_x, nullptr, nullptr, scl_msa, sft_msa, d_norm, 1,
                                               seq_len, D, 1e-6f, st);
        const auto* sq_d = view.desc("sq_w");
        const auto* sk_d = view.desc("sk_w");
        const auto* sv_d = view.desc("sv_w");
        cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("sq_w"), sq_d->dtype,
                                          view.ptr("sq_b"), view.desc("sq_b")->dtype, d_q,
                                          seq_len, D, D, st, cuda::GemmActivation::NONE, false,
                                          ScaleOf(sq_d));
        cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("sk_w"), sk_d->dtype,
                                          view.ptr("sk_b"), view.desc("sk_b")->dtype, d_k,
                                          seq_len, D, D, st, cuda::GemmActivation::NONE, false,
                                          ScaleOf(sk_d));
        cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("sv_w"), sv_d->dtype,
                                          view.ptr("sv_b"), view.desc("sv_b")->dtype, d_v,
                                          seq_len, D, D, st, cuda::GemmActivation::NONE, false,
                                          ScaleOf(sv_d));

        cuda::launch_dequantize_to_fp32(view.ptr("snq_w"), view.desc("snq_w")->dtype, d_vec_tmp, D, st);
        cuda::launch_rmsnorm_f16(d_q, d_vec_tmp, d_q, seq_len, D, 1e-6f, st);
        cuda::launch_dequantize_to_fp32(view.ptr("snk_w"), view.desc("snk_w")->dtype, d_vec_tmp, D, st);
        cuda::launch_rmsnorm_f16(d_k, d_vec_tmp, d_k, seq_len, D, 1e-6f, st);

        cuda::launch_rope_3d_inplace_f16(d_q, d_pos_ids, 1, seq_len, H_heads, head_dim, 44, 42, 42,
                                         10000.0f, st);
        cuda::launch_rope_3d_inplace_f16(d_k, d_pos_ids, 1, seq_len, H_heads, head_dim, 44, 42, 42,
                                         10000.0f, st);
        cuda::launch_flash_attention_f16(d_q, d_k, d_v, d_attn, 1, seq_len, seq_len, H_heads,
                                         H_heads, head_dim, attn_scale, false, false, st);

        const auto* so_d = view.desc("so_w");
        cuda::launch_fused_quant_gemm_f16(d_attn, view.ptr("so_w"), so_d->dtype,
                                          view.ptr("so_b"), view.desc("so_b")->dtype, d_norm,
                                          seq_len, D, D, st, cuda::GemmActivation::NONE, false,
                                          ScaleOf(so_d));
        cuda::launch_adaln_gated_add_f16(d_x, d_norm, gat_msa, d_x, 1, seq_len, D, st);

        // Cross-Attention (affine norm3 -> Q/K/V -> full-dim QK RMSNorm -> FA2 -> residual add)
        cuda::launch_dequantize_to_fp32(view.ptr("n3_w"), view.desc("n3_w")->dtype, d_vec_tmp, D, st);
        cuda::launch_dequantize_to_fp32(view.ptr("n3_b"), view.desc("n3_b")->dtype, d_vec_tmp2, D, st);
        cuda::launch_fused_layernorm_adaln_f16(d_x, d_vec_tmp, d_vec_tmp2, nullptr, nullptr, d_norm,
                                               1, seq_len, D, 1e-6f, st);

        const auto* cq_d = view.desc("cq_w");
        const auto* ck_d = view.desc("ck_w");
        const auto* cv_d = view.desc("cv_w");
        cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("cq_w"), cq_d->dtype,
                                          view.ptr("cq_b"), view.desc("cq_b")->dtype, d_q,
                                          seq_len, D, D, st, cuda::GemmActivation::NONE, false,
                                          ScaleOf(cq_d));
        cuda::launch_fused_quant_gemm_f16(d_txt_active, view.ptr("ck_w"), ck_d->dtype,
                                          view.ptr("ck_b"), view.desc("ck_b")->dtype, d_k_txt,
                                          txt_len, D, D, st, cuda::GemmActivation::NONE, false,
                                          ScaleOf(ck_d));
        cuda::launch_fused_quant_gemm_f16(d_txt_active, view.ptr("cv_w"), cv_d->dtype,
                                          view.ptr("cv_b"), view.desc("cv_b")->dtype, d_v_txt,
                                          txt_len, D, D, st, cuda::GemmActivation::NONE, false,
                                          ScaleOf(cv_d));

        cuda::launch_dequantize_to_fp32(view.ptr("cnq_w"), view.desc("cnq_w")->dtype, d_vec_tmp, D, st);
        cuda::launch_rmsnorm_f16(d_q, d_vec_tmp, d_q, seq_len, D, 1e-6f, st);
        cuda::launch_dequantize_to_fp32(view.ptr("cnk_w"), view.desc("cnk_w")->dtype, d_vec_tmp, D, st);
        cuda::launch_rmsnorm_f16(d_k_txt, d_vec_tmp, d_k_txt, txt_len, D, 1e-6f, st);

        cuda::launch_flash_attention_f16(d_q, d_k_txt, d_v_txt, d_attn, 1, seq_len, txt_len,
                                         H_heads, H_heads, head_dim, attn_scale, false, false, st);
        const auto* co_d = view.desc("co_w");
        cuda::launch_fused_quant_gemm_f16(d_attn, view.ptr("co_w"), co_d->dtype,
                                          view.ptr("co_b"), view.desc("co_b")->dtype, d_x,
                                          seq_len, D, D, st, cuda::GemmActivation::NONE, true,
                                          ScaleOf(co_d));

        // FFN (non-affine LN + AdaLN -> GELU_TANH MLP -> gated residual add)
        cuda::launch_fused_layernorm_adaln_f16(d_x, nullptr, nullptr, scl_mlp, sft_mlp, d_norm, 1,
                                               seq_len, D, 1e-6f, st);
        const auto* f0_d = view.desc("f0_w");
        const auto* f2_d = view.desc("f2_w");
        cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("f0_w"), f0_d->dtype,
                                          view.ptr("f0_b"), view.desc("f0_b")->dtype, d_ffn,
                                          seq_len, ffn_dim, D, st, cuda::GemmActivation::GELU_TANH,
                                          false, ScaleOf(f0_d));
        cuda::launch_fused_quant_gemm_f16(d_ffn, view.ptr("f2_w"), f2_d->dtype,
                                          view.ptr("f2_b"), view.desc("f2_b")->dtype, d_norm,
                                          seq_len, D, ffn_dim, st, cuda::GemmActivation::NONE,
                                          false, ScaleOf(f2_d));
        cuda::launch_adaln_gated_add_f16(d_x, d_norm, gat_mlp, d_x, 1, seq_len, D, st);

        streamer.release_block(static_cast<size_t>(l));
      }

      // 4. Final Head: non-affine LN + AdaLN(e_vec + head.mod) -> Linear(64) -> Unpatchify
      cuda::launch_residual_add_f32(d_hd_mod, d_e_vec, d_hd_mod_sum, D, st);
      cuda::launch_residual_add_f32(d_hd_mod + D, d_e_vec, d_hd_mod_sum + D, D, st);
      cuda::launch_fused_layernorm_adaln_f16(d_x, nullptr, nullptr, d_hd_mod_sum + D,
                                             d_hd_mod_sum + 0, d_norm, 1, seq_len, D, 1e-6f, st);
      cuda::launch_fused_quant_gemm_f16(d_norm, d_hd_w, hd_w->dtype, d_hd_b,
                                        hd_b ? hd_b->dtype : formats::WeightDType::F32,
                                        d_head_out, seq_len, 64, D, st);
      UnpatchifyWan1x2x2Kernel<<<static_cast<int>((lat_numel + 255) / 256), 256, 0, st>>>(
          d_head_out, d_vel_dst, 16, T_lat, lat_h, lat_w);
    };

    if (resident_graph_eligible) {
      if (dit_graph.exec == nullptr) {
        BD_CUDA_CHECK(cudaStreamBeginCapture(ctx_.stream_compute(), cudaStreamCaptureModeThreadLocal));
        emit_body();
        BD_CUDA_CHECK(cudaStreamEndCapture(ctx_.stream_compute(), &dit_graph.graph));
        BD_CUDA_CHECK(cudaGraphInstantiate(&dit_graph.exec, dit_graph.graph, nullptr, nullptr, 0));
      }
      BD_CUDA_CHECK(cudaGraphLaunch(dit_graph.exec, ctx_.stream_compute()));
    } else {
      emit_body();
    }
  };

  float* h_t_pin = pinned_.alloc_typed<float>(2, 16);

  // Run conditional & unconditional sequentially (d_vel_dst fixed for CUDA graph -> memcpy to d_v_uncond)
  auto run_pass = [&](float t_model, __half* d_ctx_ptr, float* dst_buf) {
    h_t_pin[0] = t_model;
    BD_CUDA_CHECK(cudaMemcpyAsync(d_t_scalar, &h_t_pin[0], sizeof(float), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaMemcpyAsync(d_txt_active, d_ctx_ptr,
                                  static_cast<size_t>(txt_len) * D * sizeof(__half),
                                  cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
    record_and_run_forward(d_v_cond);
    if (dst_buf != d_v_cond) {
      BD_CUDA_CHECK(cudaMemcpyAsync(dst_buf, d_v_cond, lat_numel * sizeof(float),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
    }
  };

  float prev_sigma = -1.0f;
  int consec_tc_skips = 0;
  for (int step = 0; step < req.steps; ++step) {
    if (core::LifecycleManager::instance().is_abort_requested()) return;
    const auto t_step0 = std::chrono::steady_clock::now();

    const float sigma = sigmas[step];
    const float sigma_next = sigmas[step + 1];
    const float t_model = sigma * 1000.0f;
    const bool use_cfg_zero =
        (req.cfg_zero_last_steps && step >= (req.steps * 4) / 5);

    bool skipped = false;
    {
      cudaStream_t st = ctx_.stream_compute();
      h_t_pin[1] = t_model;
      BD_CUDA_CHECK(cudaMemcpyAsync(d_t_scalar, &h_t_pin[1], sizeof(float), cudaMemcpyHostToDevice, st));
      cuda::launch_timestep_embedding_f32(d_t_scalar, d_t_sin, 1, 256, 10000.0f, st);
      cuda::launch_fp32_to_fp16(d_t_sin, d_t_sin_h, 256, st);
      cuda::launch_fused_quant_gemm_f16(d_t_sin_h, d_te0_w, te0_w->dtype, d_te0_b,
                                        te0_b ? te0_b->dtype : formats::WeightDType::F32, d_e_mid,
                                        1, D, 256, st, cuda::GemmActivation::SILU);
      cuda::launch_fused_quant_gemm_f16(d_e_mid, d_te2_w, te2_w->dtype, d_te2_b,
                                        te2_b ? te2_b->dtype : formats::WeightDType::F32,
                                        d_e_vec_h, 1, D, D, st);
      cuda::launch_fp16_to_fp32(d_e_vec_h, d_e_vec, D, st);
    }
    if (step >= 3 && step + 2 < req.steps && consec_tc_skips < 1 &&
        teacache.should_skip_step(step, d_e_vec, D, ctx_.stream_compute())) {
      teacache.apply_cached_output(d_vel, lat_numel, ctx_.stream_compute());
      skipped = true;
      ++consec_tc_skips;
    } else {
      consec_tc_skips = 0;
      if (do_cfg && !use_cfg_zero) {
        run_pass(t_model, d_txt_uncond_proj, d_v_uncond);
        run_pass(t_model, d_txt_cond_proj, d_v_cond);
        // v = v_uncond + cfg_scale * (v_cond - v_uncond)
        cuda::launch_axpby_f32(1.0f, d_v_cond, -1.0f, d_v_uncond, d_vel, lat_numel,
                               ctx_.stream_compute());
        cuda::launch_axpby_f32(1.0f, d_v_uncond, req.cfg_scale, d_vel, d_vel, lat_numel,
                               ctx_.stream_compute());
      } else {
        run_pass(t_model, d_txt_cond_proj, d_vel);
      }
      if (!use_cfg_zero) {
        teacache.update_cache(d_vel, lat_numel, ctx_.stream_compute());
      }
    }

    // FlowMatch ODE update (Euler / 2-step UniPC on x0 = x - sigma * v)
    if (req.sampler == SamplerType::UNIPC && sigma_next > 1e-5f && prev_sigma > 0.0f) {
      cuda::launch_axpby_f32(1.0f, d_x_lat, -sigma, d_vel, d_x0_pred, lat_numel,
                             ctx_.stream_compute());
      const float h = sigma_next - sigma;  // negative
      const float r = (sigma - prev_sigma) / h;
      const float c1 = 1.0f + 0.5f / r;
      const float c2 = -0.5f / r;
      // Blended 2nd-order velocity estimate: v_corr = c1 * v + c2 * prev_v (reusing d_prev_x0 as prev_v)
      cuda::launch_axpby_f32(c1, d_vel, c2, d_prev_x0, d_v_corr, lat_numel,
                             ctx_.stream_compute());
      cuda::launch_axpby_f32(1.0f, d_x_lat, h, d_v_corr, d_x_lat, lat_numel,
                             ctx_.stream_compute());
      BD_CUDA_CHECK(cudaMemcpyAsync(d_prev_x0, d_vel, lat_numel * sizeof(float),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
    } else {
      cuda::launch_axpby_f32(1.0f, d_x_lat, sigma_next - sigma, d_vel, d_x_lat, lat_numel,
                             ctx_.stream_compute());
      if (req.sampler == SamplerType::UNIPC) {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_prev_x0, d_vel, lat_numel * sizeof(float),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      }
    }
    prev_sigma = sigma;

    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
    const double step_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0)
            .count();

    if (progress_cb) {
      StepProgress sp;
      sp.step = step + 1;
      sp.total_steps = req.steps;
      sp.iterations_per_sec = (step_ms > 0.0) ? (1000.0 / step_ms) : 0.0;
      sp.teacache_skipped = skipped;
      if (req.live_preview && (((step + 1) % 2 == 0) || (step + 1 == req.steps))) {
        // Note: preview expects [4/16, lat_h, lat_w] planar — copy mid-frame [0..15, T_lat/2, H, W]
        const size_t plane = static_cast<size_t>(lat_h) * lat_w;
        const int mid_t = T_lat / 2;
        for (int c = 0; c < 16; ++c) {
          BD_CUDA_CHECK(cudaMemcpyAsync(
              d_mid_lat + static_cast<size_t>(c) * plane,
              d_x_lat + (static_cast<size_t>(c) * T_lat + mid_t) * plane,
              plane * sizeof(float), cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
        }
        emit_live_preview(d_mid_lat, 16, lat_h, lat_w, true, sp);
      }
      progress_cb(sp);
    }
  }

  dit_graph.reset();

  // Store 4D latent shape via lat_c=16, lat_h (T_lat * lat_h encoded? No: Stage 3 reads req.num_frames!)
  host_latents_out.resize(lat_numel);
  BD_CUDA_CHECK(cudaMemcpyAsync(host_latents_out.data(), d_x_lat, lat_numel * sizeof(float),
                                cudaMemcpyDeviceToHost, ctx_.stream_compute()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  teacache_skips_out = teacache.skipped_steps();
  pcie_bytes_out = streamer.total_pcie_streamed_bytes();
}

void DecodeWan21VaeLatents(cuda::CudaContext& ctx_, core::VramArena& vram_,
                           core::PinnedHostArena& pinned_, const std::string& vae_file,
                           const std::vector<float>& host_latents, int lat_c, int lat_h, int lat_w,
                           int num_frames_in, std::vector<std::vector<uint8_t>>& all_frames_rgb8) {
  if (vae_file.empty()) {
    throw std::runtime_error(
        "Wan 2.1 VAE file (wan_2.1_vae.safetensors) not found. Pass --vae <path> or place it in models/vae/.");
  }

  vram_.reset_stage();
  pinned_.reset();

  formats::ModelTensorStore vae_store;
  vae_store.add_file(vae_file);

  const int num_frames = std::max(1, num_frames_in);
  const int T_lat = 1 + (num_frames - 1) / 4;
  const bool single_frame_fast = (T_lat == 1);
  const size_t plane_lat = static_cast<size_t>(lat_h) * lat_w;

  // 1. Unnormalize latents on host
  std::vector<float> unnorm(host_latents.size());
  for (int c = 0; c < lat_c; ++c) {
    const float sc = kWanVaeStd[c % 16];
    const float sh = kWanVaeMean[c % 16];
    for (int t = 0; t < T_lat; ++t) {
      const size_t base = (static_cast<size_t>(c) * T_lat + t) * plane_lat;
      for (size_t i = 0; i < plane_lat; ++i) {
        unnorm[base + i] = host_latents[base + i] * sc + sh;
      }
    }
  }

  // Load Wan VAE decoder weights (~36 MB FP16 slices on T=1, ~127 MB full 3D for video) into VramArena.
  auto c_post =
      LoadConv3dW(vae_store, "conv2.weight", "conv2.bias", vram_, pinned_, ctx_, single_frame_fast);
  auto dec_c1 = LoadConv3dW(vae_store, "decoder.conv1.weight", "decoder.conv1.bias", vram_, pinned_,
                            ctx_, single_frame_fast);

  auto load_res = [&](const std::string& p) -> WanResBlock3dWeights {
    WanResBlock3dWeights rb;
    rb.n0_g = UploadVecFp32Arena(vram_, pinned_, ctx_, vae_store.find(p + ".residual.0.gamma"));
    rb.c0 = LoadConv3dW(vae_store, p + ".residual.2.weight", p + ".residual.2.bias", vram_, pinned_,
                        ctx_, single_frame_fast);
    rb.n1_g = UploadVecFp32Arena(vram_, pinned_, ctx_, vae_store.find(p + ".residual.3.gamma"));
    rb.c1 = LoadConv3dW(vae_store, p + ".residual.6.weight", p + ".residual.6.bias", vram_, pinned_,
                        ctx_, single_frame_fast);
    if (vae_store.find(p + ".shortcut.weight") != nullptr) {
      rb.has_skip = true;
      rb.skip = LoadConv3dW(vae_store, p + ".shortcut.weight", p + ".shortcut.bias", vram_, pinned_,
                            ctx_, single_frame_fast);
    }
    return rb;
  };

  WanResBlock3dWeights mid0 = load_res("decoder.middle.0");
  float* mid1_ng = UploadVecFp32Arena(vram_, pinned_, ctx_, vae_store.find("decoder.middle.1.norm.gamma"));
  auto mid1_qkv = LoadConv3dW(vae_store, "decoder.middle.1.to_qkv.weight", "decoder.middle.1.to_qkv.bias", vram_, pinned_, ctx_, single_frame_fast);
  auto mid1_prj = LoadConv3dW(vae_store, "decoder.middle.1.proj.weight", "decoder.middle.1.proj.bias", vram_, pinned_, ctx_, single_frame_fast);
  WanResBlock3dWeights mid2 = load_res("decoder.middle.2");

  WanResBlock3dWeights u_rb[15];
  WanResampleWeights u_rs[15];
  bool is_resample[15] = {};
  for (int i = 0; i < 15; ++i) {
    const std::string p = "decoder.upsamples." + std::to_string(i);
    if (vae_store.find(p + ".resample.1.weight") != nullptr) {
      is_resample[i] = true;
      u_rs[i].spatial_conv = LoadConv3dW(vae_store, p + ".resample.1.weight", p + ".resample.1.bias", vram_, pinned_, ctx_, false);
      if (!single_frame_fast && vae_store.find(p + ".time_conv.weight") != nullptr) {
        u_rs[i].has_time_conv = true;
        u_rs[i].time_conv = LoadConv3dW(vae_store, p + ".time_conv.weight", p + ".time_conv.bias", vram_, pinned_, ctx_, false);
      }
    } else {
      u_rb[i] = load_res(p);
    }
  }
  float* head_g = UploadVecFp32Arena(vram_, pinned_, ctx_, vae_store.find("decoder.head.0.gamma"));
  auto head_c = LoadConv3dW(vae_store, "decoder.head.2.weight", "decoder.head.2.bias", vram_,
                            pinned_, ctx_, single_frame_fast);
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
  vae_store.close_all();

  const int full_h = lat_h * 8;
  const int full_w = lat_w * 8;

  // Step 3a: Global Middle Block at full latent spatial res [384, lat_h, lat_w]
  const size_t mid_frame_elems = static_cast<size_t>(384) * plane_lat;
  std::vector<std::vector<uint16_t>> host_mid_frames(
      static_cast<size_t>(T_lat), std::vector<uint16_t>(mid_frame_elems));

  const size_t s3_mid_mark = vram_.mark();
  {
    auto alloc_cache = [&](WanConv3dWeights& cw, int h, int w) {
      if (!single_frame_fast && cw.kt == 3) {
        cw.d_cache = vram_.alloc_typed<__half>(static_cast<size_t>(cw.c_in) * 2 * h * w, 256);
        BD_CUDA_CHECK(cudaMemsetAsync(cw.d_cache, 0,
                                      static_cast<size_t>(cw.c_in) * 2 * h * w * sizeof(__half),
                                      ctx_.stream_compute()));
      }
    };
    alloc_cache(dec_c1, lat_h, lat_w);
    alloc_cache(mid0.c0, lat_h, lat_w);
    alloc_cache(mid0.c1, lat_h, lat_w);
    alloc_cache(mid2.c0, lat_h, lat_w);
    alloc_cache(mid2.c1, lat_h, lat_w);

    __half* d_z = vram_.alloc_typed<__half>(static_cast<size_t>(16) * plane_lat, 256);
    __half* d_a = vram_.alloc_typed<__half>(mid_frame_elems, 256);
    __half* d_b = vram_.alloc_typed<__half>(mid_frame_elems, 256);
    __half* d_c = vram_.alloc_typed<__half>(mid_frame_elems, 256);
    __half* d_qkv = vram_.alloc_typed<__half>(mid_frame_elems * 3, 256);
    __half* d_w_slice = single_frame_fast
                            ? nullptr
                            : vram_.alloc_typed<__half>(static_cast<size_t>(384) * 384 * 9, 256);
    __half* d_tmp = vram_.alloc_typed<__half>(mid_frame_elems * 2, 256);

    for (int t = 0; t < T_lat; ++t) {
      const bool zcache_t = (t == 0);
      std::vector<uint16_t> h16(static_cast<size_t>(16) * plane_lat);
      for (int c = 0; c < 16; ++c) {
        const size_t sb = (static_cast<size_t>(c) * T_lat + t) * plane_lat;
        const size_t db = static_cast<size_t>(c) * plane_lat;
        for (size_t i = 0; i < plane_lat; ++i) h16[db + i] = cuda::FloatToFp16Bits(unnorm[sb + i]);
      }
      BD_CUDA_CHECK(cudaMemcpyAsync(d_z, h16.data(), h16.size() * sizeof(__half),
                                    cudaMemcpyHostToDevice, ctx_.stream_compute()));
      RunCausalConv3dBlock(c_post, d_z, 1, lat_h, lat_w, d_a, d_w_slice, d_tmp, false,
                           ctx_.stream_compute(), zcache_t);
      RunCausalConv3dBlock(dec_c1, d_a, 1, lat_h, lat_w, d_b, d_w_slice, d_tmp, !single_frame_fast,
                           ctx_.stream_compute(), zcache_t);
      RunWanResBlock3d(mid0, d_b, 1, lat_h, lat_w, d_c, d_a, d_tmp, d_w_slice, d_qkv,
                       ctx_.stream_compute(), zcache_t);
      cuda::launch_channel_rmsnorm_3d_f16(d_c, mid1_ng, nullptr, d_a, 384, static_cast<int>(plane_lat),
                                          1e-12f, ctx_.stream_compute());
      cuda::launch_conv2d_nchw_f16(d_a, mid1_qkv.d_w, mid1_qkv.w->dtype, mid1_qkv.d_b,
                                   mid1_qkv.b->dtype, d_qkv, 1, 384, lat_h, lat_w, 1152, 1, 1, 1, 0,
                                   ctx_.stream_compute());
      cuda::launch_wan_vae_mid_attn_f16(d_qkv, d_a, 384, 1, static_cast<int>(plane_lat), ctx_.stream_compute());
      cuda::launch_conv2d_nchw_f16(d_a, mid1_prj.d_w, mid1_prj.w->dtype, mid1_prj.d_b,
                                   mid1_prj.b->dtype, d_b, 1, 384, lat_h, lat_w, 384, 1, 1, 1, 0,
                                   ctx_.stream_compute());
      cuda::launch_residual_add_f16(d_c, d_b, d_a, static_cast<int64_t>(mid_frame_elems), ctx_.stream_compute());
      RunWanResBlock3d(mid2, d_a, 1, lat_h, lat_w, d_c, d_b, d_qkv, d_w_slice, d_tmp,
                       ctx_.stream_compute(), zcache_t);

      BD_CUDA_CHECK(cudaMemcpyAsync(host_mid_frames[t].data(), d_c, mid_frame_elems * sizeof(__half),
                                    cudaMemcpyDeviceToHost, ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
    }
  }
  vram_.rollback(s3_mid_mark);

  // Step 3b: Dynamically size spatial tiles from available VRAM! For T_lat == 1, 768x768 fits in 1 tile!
  const int t_cur_max = single_frame_fast ? 1 : 4;
  auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
  auto estimate_tile_vram = [&](int th, int tw) -> size_t {
    size_t bytes = 32ULL * 1024ULL * 1024ULL;  // safety margin + conv scalars
    auto add_zcache = [&](const WanConv3dWeights& w, int h, int ww) {
      if (!single_frame_fast && w.kt == 3) {
        bytes += align256(static_cast<size_t>(w.c_in) * 2 * h * ww * sizeof(__half));
      }
    };
    int ch = th, cw = tw;
    for (int i = 0; i < 15; ++i) {
      if (is_resample[i]) {
        if (u_rs[i].has_time_conv) add_zcache(u_rs[i].time_conv, ch, cw);
        ch *= 2;
        cw *= 2;
      } else {
        add_zcache(u_rb[i].c0, ch, cw);
        add_zcache(u_rb[i].c1, ch, cw);
      }
    }
    add_zcache(head_c, th * 8, tw * 8);

    const size_t max_act = std::max<size_t>(
        static_cast<size_t>(768) * (single_frame_fast ? 1 : 2) * (th * 2) * (tw * 2),
        static_cast<size_t>(192) * t_cur_max * (th * 8) * (tw * 8));
    bytes += 2ULL * align256((max_act / 2) * sizeof(__half)) +
             2ULL * align256(max_act * sizeof(__half));
    if (!single_frame_fast) {
      bytes += align256(static_cast<size_t>(768) * 384 * 9 * sizeof(__half));
    }
    return bytes;
  };

  int tile_lat_w = lat_w;
  int tile_lat_h = lat_h;
  const size_t tile_budget = (vram_.available_bytes() * 88ULL) / 100ULL;
  if (estimate_tile_vram(tile_lat_h, tile_lat_w) > tile_budget) {
    tile_lat_w = std::min(lat_w, single_frame_fast ? 64 : 40);
    tile_lat_h = std::min(lat_h, single_frame_fast ? 64 : 36);
    while ((tile_lat_w > 16 || tile_lat_h > 16) &&
           estimate_tile_vram(tile_lat_h, tile_lat_w) > tile_budget) {
      if (tile_lat_h >= tile_lat_w && tile_lat_h > 16) {
        tile_lat_h = std::max(16, tile_lat_h - 8);
      } else {
        tile_lat_w = std::max(16, tile_lat_w - 8);
      }
    }
  }
  const int overlap_lat = (tile_lat_w == lat_w && tile_lat_h == lat_h)
                              ? 0
                              : std::min(8, std::min(tile_lat_w, tile_lat_h) / 4);
  const int step_lat_w = std::max(1, tile_lat_w - overlap_lat);
  const int step_lat_h = std::max(1, tile_lat_h - overlap_lat);

  const int total_out_frames = 1 + (T_lat - 1) * 4;
  const size_t full_rgb_plane = static_cast<size_t>(full_h) * full_w;
  std::vector<std::vector<float>> accum_rgb(static_cast<size_t>(total_out_frames),
                                            std::vector<float>(3 * full_rgb_plane, 0.0f));
  std::vector<std::vector<float>> accum_w(static_cast<size_t>(total_out_frames),
                                          std::vector<float>(full_rgb_plane, 0.0f));

  for (int y0 = 0; y0 < lat_h; y0 += step_lat_h) {
    const int th = std::min(tile_lat_h, lat_h - y0);
    const int y_start = (th < tile_lat_h && lat_h > tile_lat_h) ? (lat_h - tile_lat_h) : y0;
    const int cur_th = std::min(tile_lat_h, lat_h - y_start);

    for (int x0 = 0; x0 < lat_w; x0 += step_lat_w) {
      const int tw = std::min(tile_lat_w, lat_w - x0);
      const int x_start = (tw < tile_lat_w && lat_w > tile_lat_w) ? (lat_w - tile_lat_w) : x0;
      const int cur_tw = std::min(tile_lat_w, lat_w - x_start);

      const size_t tile_mark = vram_.mark();
      // Allocate causal 2-frame caches at exact spatial resolution only for multi-frame video!
      int ch = cur_th, cw = cur_tw;
      auto zcache = [&](WanConv3dWeights& w, int h, int ww) {
        if (!single_frame_fast && w.kt == 3) {
          const size_t sz = static_cast<size_t>(w.c_in) * 2 * h * ww;
          w.d_cache = vram_.alloc_typed<__half>(sz, 256);
          BD_CUDA_CHECK(cudaMemsetAsync(w.d_cache, 0, sz * sizeof(__half), ctx_.stream_compute()));
        } else {
          w.d_cache = nullptr;
        }
      };
      for (int i = 0; i < 15; ++i) {
        if (is_resample[i]) {
          if (u_rs[i].has_time_conv) zcache(u_rs[i].time_conv, ch, cw);
          ch *= 2;
          cw *= 2;
        } else {
          zcache(u_rb[i].c0, ch, cw);
          zcache(u_rb[i].c1, ch, cw);
        }
      }
      zcache(head_c, cur_th * 8, cur_tw * 8);

      const size_t max_act = std::max<size_t>(
          static_cast<size_t>(768) * (single_frame_fast ? 1 : 2) * (cur_th * 2) * (cur_tw * 2),
          static_cast<size_t>(192) * t_cur_max * (cur_th * 8) * (cur_tw * 8));
      __half* d_a = vram_.alloc_typed<__half>(max_act / 2, 256);
      __half* d_b = vram_.alloc_typed<__half>(max_act, 256);
      __half* d_res = vram_.alloc_typed<__half>(max_act / 2, 256);
      __half* d_tmp = vram_.alloc_typed<__half>(max_act, 256);
      __half* d_w_slice = single_frame_fast
                              ? nullptr
                              : vram_.alloc_typed<__half>(static_cast<size_t>(768) * 384 * 9, 256);

      int out_frame_cursor = 0;
      for (int t = 0; t < T_lat; ++t) {
        const bool zcache_t = (t == 0);
        // Crop spatial tile [384, cur_th, cur_tw] from host_mid_frames[t]
        std::vector<uint16_t> tile_in(static_cast<size_t>(384) * cur_th * cur_tw);
        for (int c = 0; c < 384; ++c) {
          for (int dy = 0; dy < cur_th; ++dy) {
            const size_t src =
                (static_cast<size_t>(c) * lat_h + (y_start + dy)) * lat_w + x_start;
            const size_t dst = (static_cast<size_t>(c) * cur_th + dy) * cur_tw;
            std::memcpy(&tile_in[dst], &host_mid_frames[t][src], cur_tw * sizeof(uint16_t));
          }
        }
        BD_CUDA_CHECK(cudaMemcpyAsync(d_a, tile_in.data(), tile_in.size() * sizeof(__half),
                                      cudaMemcpyHostToDevice, ctx_.stream_compute()));

        int T_cur = 1;
        int H_cur = cur_th;
        int W_cur = cur_tw;
        for (int i = 0; i < 15; ++i) {
          if (is_resample[i]) {
            if (u_rs[i].has_time_conv && t > 0) {
              RunCausalConv3dBlock(u_rs[i].time_conv, d_a, T_cur, H_cur, W_cur, d_b, d_w_slice,
                                   d_tmp, true, ctx_.stream_compute(), false);
              cuda::launch_temporal_shuffle_2x_f16(d_b, d_a, 384, T_cur, H_cur, W_cur,
                                                   ctx_.stream_compute());
              T_cur *= 2;
            } else if (u_rs[i].has_time_conv && t == 0) {
              const size_t HW_cur = static_cast<size_t>(H_cur) * W_cur;
              cuda::launch_update_causal_cache_f16(d_a, nullptr, 0, u_rs[i].time_conv.d_cache, 2,
                                                  u_rs[i].time_conv.c_in, 1, static_cast<int>(HW_cur),
                                                  ctx_.stream_compute());
            }
            cuda::launch_spatial_upsample_2x_3d_f16(d_a, d_b, u_rs[i].spatial_conv.c_in, T_cur,
                                                    H_cur, W_cur, ctx_.stream_compute());
            H_cur *= 2;
            W_cur *= 2;
            const int c_in = u_rs[i].spatial_conv.c_in;
            const int c_out = u_rs[i].spatial_conv.c_out;
            const int hw = H_cur * W_cur;
            if (T_cur == 1) {
              cuda::launch_conv2d_nchw_f16(
                  d_b, u_rs[i].spatial_conv.d_w, u_rs[i].spatial_conv.w->dtype,
                  u_rs[i].spatial_conv.d_b, u_rs[i].spatial_conv.b->dtype, d_a, 1, c_in, H_cur,
                  W_cur, c_out, 3, 3, 1, 1, ctx_.stream_compute());
            } else {
              for (int tf = 0; tf < T_cur; ++tf) {
                cuda::launch_extract_ncdhw_frame_f16(d_b, d_tmp, c_in, T_cur, hw, tf,
                                                     ctx_.stream_compute());
                cuda::launch_conv2d_nchw_f16(
                    d_tmp, u_rs[i].spatial_conv.d_w, u_rs[i].spatial_conv.w->dtype,
                    u_rs[i].spatial_conv.d_b, u_rs[i].spatial_conv.b->dtype, d_res, 1, c_in,
                    H_cur, W_cur, c_out, 3, 3, 1, 1, ctx_.stream_compute());
                cuda::launch_insert_ncdhw_frame_f16(d_res, d_a, c_out, T_cur, hw, tf,
                                                    ctx_.stream_compute());
              }
            }
          } else {
            RunWanResBlock3d(u_rb[i], d_a, T_cur, H_cur, W_cur, d_res, d_b, d_tmp, d_w_slice,
                             d_tmp + static_cast<size_t>(u_rb[i].c1.c_out) * T_cur * H_cur * W_cur,
                             ctx_.stream_compute(), zcache_t);
            BD_CUDA_CHECK(cudaMemcpyAsync(
                d_a, d_res,
                static_cast<size_t>(u_rb[i].c1.c_out) * T_cur * H_cur * W_cur * sizeof(__half),
                cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
          }
        }

        // Head: Channel RMSNorm + SiLU + CausalConv3d(96 -> 3)
        const int THW_out = T_cur * H_cur * W_cur;
        cuda::launch_channel_rmsnorm_3d_f16(d_a, head_g, nullptr, d_b, 96, THW_out, 1e-12f,
                                            ctx_.stream_compute());
        cuda::launch_silu_f16(d_b, d_b, static_cast<int64_t>(96) * THW_out, ctx_.stream_compute());
        RunCausalConv3dBlock(head_c, d_b, T_cur, H_cur, W_cur, d_res, d_w_slice, d_tmp,
                             !single_frame_fast, ctx_.stream_compute(), zcache_t);

        std::vector<std::vector<float>> chunk_frames;
        NcdhwToHostRgbFrames(d_res, T_cur, H_cur, W_cur, chunk_frames, ctx_.stream_compute());
        for (int f = 0; f < T_cur && (out_frame_cursor + f) < total_out_frames; ++f) {
          cuda::BlendVaeTileToCanvas(chunk_frames[f].data(), H_cur, W_cur, y_start * 8,
                                     x_start * 8, full_h, full_w, overlap_lat * 8,
                                     accum_rgb[out_frame_cursor + f],
                                     accum_w[out_frame_cursor + f]);
        }
        out_frame_cursor += T_cur;
      }

      vram_.rollback(tile_mark);
      if (x_start + cur_tw >= lat_w) break;
    }
    if (y_start + cur_th >= lat_h) break;
  }

  all_frames_rgb8.assign(static_cast<size_t>(total_out_frames), {});
  for (int f = 0; f < total_out_frames; ++f) {
    cuda::FinalizeBlendedCanvasToRgb8(accum_rgb[f], accum_w[f], full_h, full_w,
                                      all_frames_rgb8[f]);
  }
}

__global__ void PadBottomRight1NchwF16Kernel(const __half* __restrict__ in, __half* __restrict__ out,
                                             int C, int H, int W) {
  const int H1 = H + 1;
  const int W1 = W + 1;
  const int64_t total = static_cast<int64_t>(C) * H1 * W1;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int x = static_cast<int>(idx % W1);
  const int64_t rem = idx / W1;
  const int y = static_cast<int>(rem % H1);
  const int c = static_cast<int>(rem / H1);
  out[idx] = (y < H && x < W) ? in[(static_cast<int64_t>(c) * H + y) * W + x] : __float2half(0.0f);
}

void EncodeWan21VaeFrame(cuda::CudaContext& ctx, core::VramArena& vram,
                         core::PinnedHostArena& pinned, const std::string& vae_file,
                         const uint8_t* rgb8, int H, int W,
                         std::vector<float>& host_latents_out, int& lat_c, int& lat_h,
                         int& lat_w) {
  lat_c = 16;
  lat_h = H / 8;
  lat_w = W / 8;
  host_latents_out.assign(static_cast<size_t>(16) * lat_h * lat_w, 0.0f);
  if (vae_file.empty() || rgb8 == nullptr) return;

  vram.reset_stage();
  pinned.reset();

  formats::ModelTensorStore vae_store;
  vae_store.add_file(vae_file);
  if (vae_store.find("encoder.conv1.weight") == nullptr) {
    vae_store.close_all();
    return;
  }

  const size_t img_hw = static_cast<size_t>(H) * W;
  std::vector<uint16_t> h_rgb_f16(3 * img_hw);
  for (size_t i = 0; i < img_hw; ++i) {
    h_rgb_f16[0 * img_hw + i] =
        cuda::FloatToFp16Bits((static_cast<float>(rgb8[i * 3 + 0]) / 127.5f) - 1.0f);
    h_rgb_f16[1 * img_hw + i] =
        cuda::FloatToFp16Bits((static_cast<float>(rgb8[i * 3 + 1]) / 127.5f) - 1.0f);
    h_rgb_f16[2 * img_hw + i] =
        cuda::FloatToFp16Bits((static_cast<float>(rgb8[i * 3 + 2]) / 127.5f) - 1.0f);
  }

  // Strictly non-aliasing workspace buffers (~850 MB @ 1024x1024 with single_frame_fast=true)
  const size_t max_elems =
      std::max<size_t>(static_cast<size_t>(96) * H * W, static_cast<size_t>(384) * lat_h * lat_w);
  const size_t max_pad_elems =
      std::max<size_t>(static_cast<size_t>(96) * (H + 1) * (W + 1),
                       static_cast<size_t>(384) * ((H / 4) + 1) * ((W / 4) + 1));
  __half* d_cur = vram.alloc_typed<__half>(max_elems, 256);
  __half* d_res = vram.alloc_typed<__half>(max_elems, 256);
  __half* d_s1 = vram.alloc_typed<__half>(max_elems, 256);
  __half* d_s2 = vram.alloc_typed<__half>(max_elems, 256);
  __half* d_pad = vram.alloc_typed<__half>(max_pad_elems, 256);
  __half* d_attn_tmp = vram.alloc_typed<__half>(static_cast<size_t>(1152) * lat_h * lat_w, 256);

  UploadPinnedBytesAsync(pinned, d_s1, h_rgb_f16.data(), h_rgb_f16.size() * sizeof(__half),
                         ctx.stream_compute());
  auto ec1 = LoadConv3dW(vae_store, "encoder.conv1.weight", "encoder.conv1.bias", vram, pinned, ctx,
                         /*single_frame_fast=*/true);
  RunCausalConv3dBlock(ec1, d_s1, 1, H, W, d_cur, nullptr, nullptr, false, ctx.stream_compute());

  auto enc_res = [&](const std::string& p, int cur_h, int cur_w) {
    WanResBlock3dWeights rb;
    rb.n0_g = UploadVecFp32Arena(vram, pinned, ctx, vae_store.find(p + ".residual.0.gamma"));
    rb.c0 = LoadConv3dW(vae_store, p + ".residual.2.weight", p + ".residual.2.bias", vram, pinned,
                        ctx, /*single_frame_fast=*/true);
    rb.n1_g = UploadVecFp32Arena(vram, pinned, ctx, vae_store.find(p + ".residual.3.gamma"));
    rb.c1 = LoadConv3dW(vae_store, p + ".residual.6.weight", p + ".residual.6.bias", vram, pinned,
                        ctx, /*single_frame_fast=*/true);
    if (vae_store.find(p + ".shortcut.weight") != nullptr) {
      rb.has_skip = true;
      rb.skip = LoadConv3dW(vae_store, p + ".shortcut.weight", p + ".shortcut.bias", vram, pinned,
                            ctx, /*single_frame_fast=*/true);
    }
    RunWanResBlock3d(rb, d_cur, 1, cur_h, cur_w, d_res, d_s1, d_s2, nullptr, nullptr,
                     ctx.stream_compute());
    std::swap(d_cur, d_res);
  };
  auto enc_down2 = [&](const std::string& p, int cur_h, int cur_w) {
    auto rc = LoadConv3dW(vae_store, p + ".resample.1.weight", p + ".resample.1.bias", vram, pinned,
                          ctx, /*single_frame_fast=*/false);
    const int64_t pad_n = static_cast<int64_t>(rc.c_in) * (cur_h + 1) * (cur_w + 1);
    PadBottomRight1NchwF16Kernel<<<static_cast<int>((pad_n + 255) / 256), 256, 0,
                                   ctx.stream_compute()>>>(d_cur, d_pad, rc.c_in, cur_h, cur_w);
    BD_CUDA_CHECK(cudaGetLastError());
    cuda::launch_conv2d_nchw_f16(d_pad, rc.d_w, rc.w->dtype, rc.d_b,
                                 rc.b ? rc.b->dtype : formats::WeightDType::F32, d_res, 1,
                                 rc.c_in, cur_h + 1, cur_w + 1, rc.c_out, 3, 3, 2, 0,
                                 ctx.stream_compute());
    std::swap(d_cur, d_res);
  };
  enc_res("encoder.downsamples.0", H, W);
  enc_res("encoder.downsamples.1", H, W);
  enc_down2("encoder.downsamples.2", H, W);
  enc_res("encoder.downsamples.3", H / 2, W / 2);
  enc_res("encoder.downsamples.4", H / 2, W / 2);
  enc_down2("encoder.downsamples.5", H / 2, W / 2);
  enc_res("encoder.downsamples.6", H / 4, W / 4);
  enc_res("encoder.downsamples.7", H / 4, W / 4);
  enc_down2("encoder.downsamples.8", H / 4, W / 4);
  enc_res("encoder.downsamples.9", lat_h, lat_w);
  enc_res("encoder.downsamples.10", lat_h, lat_w);
  enc_res("encoder.middle.0", lat_h, lat_w);
  {
    float* ng = UploadVecFp32Arena(vram, pinned, ctx, vae_store.find("encoder.middle.1.norm.gamma"));
    auto qkv = LoadConv3dW(vae_store, "encoder.middle.1.to_qkv.weight", "encoder.middle.1.to_qkv.bias", vram, pinned, ctx);
    auto prj = LoadConv3dW(vae_store, "encoder.middle.1.proj.weight", "encoder.middle.1.proj.bias", vram, pinned, ctx);
    cuda::launch_channel_rmsnorm_3d_f16(d_cur, ng, nullptr, d_s1, 384, lat_h * lat_w, 1e-12f, ctx.stream_compute());
    cuda::launch_conv2d_nchw_f16(d_s1, qkv.d_w, qkv.w->dtype, qkv.d_b, qkv.b->dtype, d_attn_tmp, 1, 384, lat_h, lat_w, 1152, 1, 1, 1, 0, ctx.stream_compute());
    cuda::launch_wan_vae_mid_attn_f16(d_attn_tmp, d_s1, 384, 1, lat_h * lat_w, ctx.stream_compute());
    cuda::launch_conv2d_nchw_f16(d_s1, prj.d_w, prj.w->dtype, prj.d_b, prj.b->dtype, d_res, 1, 384, lat_h, lat_w, 384, 1, 1, 1, 0, ctx.stream_compute());
    cuda::launch_residual_add_f16(d_cur, d_res, d_cur, static_cast<int64_t>(384) * lat_h * lat_w, ctx.stream_compute());
  }
  enc_res("encoder.middle.2", lat_h, lat_w);
  {
    float* hg = UploadVecFp32Arena(vram, pinned, ctx, vae_store.find("encoder.head.0.gamma"));
    auto hc = LoadConv3dW(vae_store, "encoder.head.2.weight", "encoder.head.2.bias", vram, pinned,
                          ctx, /*single_frame_fast=*/true);
    cuda::launch_channel_rmsnorm_3d_f16(d_cur, hg, nullptr, d_s1, 384, lat_h * lat_w, 1e-12f, ctx.stream_compute());
    cuda::launch_silu_f16(d_s1, d_s1, static_cast<int64_t>(384) * lat_h * lat_w, ctx.stream_compute());
    RunCausalConv3dBlock(hc, d_s1, 1, lat_h, lat_w, d_res, nullptr, nullptr, false, ctx.stream_compute());
    auto q1 = LoadConv3dW(vae_store, "conv1.weight", "conv1.bias", vram, pinned, ctx,
                          /*single_frame_fast=*/true);
    RunCausalConv3dBlock(q1, d_res, 1, lat_h, lat_w, d_cur, nullptr, nullptr, false, ctx.stream_compute());
  }
  const size_t lat_hw = static_cast<size_t>(lat_h) * lat_w;
  std::vector<uint16_t> mu16(16 * lat_hw);
  BD_CUDA_CHECK(cudaMemcpyAsync(mu16.data(), d_cur, mu16.size() * sizeof(__half),
                                cudaMemcpyDeviceToHost, ctx.stream_compute()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx.stream_compute()));
  for (int c = 0; c < 16; ++c) {
    for (size_t hw = 0; hw < lat_hw; ++hw) {
      float z = cuda::Fp16BitsToFloat(mu16[static_cast<size_t>(c) * lat_hw + hw]);
      host_latents_out[static_cast<size_t>(c) * lat_hw + hw] = (z - kWanVaeMean[c]) / kWanVaeStd[c];
    }
  }
  vae_store.close_all();
  vram.reset_stage();
  pinned.reset();
}

void WanPipeline::run_stage3_tiled_vae(formats::ModelTensorStore& store,
                                       const GenerationRequest& req,
                                       const std::vector<float>& host_latents, int lat_c, int lat_h,
                                       int lat_w, std::vector<uint8_t>& rgb8_out) {
  (void)store;
  const std::string vae_file = FindCompanionBySubtype(
      req.vae_path, req.model_path, formats::ModelArch::COMPONENT_VAE, "wan-3d-16ch", "wan");
  std::vector<std::vector<uint8_t>> all_frames_rgb8;
  DecodeWan21VaeLatents(ctx_, vram_, pinned_, vae_file, host_latents, lat_c, lat_h, lat_w,
                        req.num_frames, all_frames_rgb8);
  const int total_out_frames = static_cast<int>(all_frames_rgb8.size());
  const int full_h = lat_h * 8;
  const int full_w = lat_w * 8;

  // Export crisp MP4 + set middle frame as rgb8_out preview
  std::string mp4_path = req.out_video_path;
  if (mp4_path.empty()) {
    fs::path out_d = fs::current_path() / "output";
    fs::create_directories(out_d);
    mp4_path = (out_d / ("wan21_s" + std::to_string(req.seed) + ".mp4")).string();
  }
  std::string venc_err;
  if (server::VideoEncoder::encode_mp4(all_frames_rgb8, full_w, full_h, std::max(1, req.fps),
                                       mp4_path, &venc_err)) {
    set_video_output(mp4_path, total_out_frames);
  } else {
    set_video_output("", total_out_frames);
  }

  rgb8_out = std::move(all_frames_rgb8[all_frames_rgb8.size() / 2]);
}

}  // namespace betterdiff::pipelines
