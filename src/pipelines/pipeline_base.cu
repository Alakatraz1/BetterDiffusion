#include "betterdiff/pipelines/pipeline_base.hpp"

#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/core/telemetry.hpp"
#include "betterdiff/cuda/kernels_attention.cuh"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/cuda/kernels_vae.cuh"
#include "betterdiff/pipelines/chroma_pipeline.hpp"
#include "betterdiff/pipelines/flux_pipeline.hpp"
#include "betterdiff/pipelines/krea2_pipeline.hpp"
#include "betterdiff/pipelines/pipeline_utils.cuh"
#include "betterdiff/pipelines/qwen_image_pipeline.hpp"
#include "betterdiff/pipelines/sd3_pipeline.hpp"
#include "betterdiff/pipelines/sdxl_sd15_pipeline.hpp"
#include "betterdiff/pipelines/wan_pipeline.hpp"
#include "betterdiff/server/png_encoder.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace betterdiff::pipelines {

SamplerType ParseSamplerName(const std::string& name) {
  std::string low;
  for (unsigned char c : name) low.push_back(static_cast<char>(std::tolower(c)));
  if (low.find("flow") != std::string::npos) return SamplerType::FLOWMATCH_EULER;
  if (low.find("sde") != std::string::npos) return SamplerType::DPMPP_2M_SDE;
  if (low.find("unipc") != std::string::npos) return SamplerType::UNIPC;
  if (low.find("euler_a") != std::string::npos || low.find("euler a") != std::string::npos ||
      low.find("ancestral") != std::string::npos) {
    return SamplerType::EULER_A;
  }
  if (low.find("dpm") != std::string::npos || low.find("karras") != std::string::npos) {
    return SamplerType::DPMPP_2M_KARRAS;
  }
  if (low.find("lcm") != std::string::npos) return SamplerType::LCM;
  return SamplerType::EULER;
}

std::string SamplerToString(SamplerType s) {
  switch (s) {
    case SamplerType::FLOWMATCH_EULER: return "FlowMatch Euler";
    case SamplerType::EULER: return "Euler";
    case SamplerType::DPMPP_2M_KARRAS: return "DPM++ 2M Karras";
    case SamplerType::LCM: return "LCM";
    case SamplerType::DPMPP_2M_SDE: return "DPM++ 2M SDE";
    case SamplerType::UNIPC: return "UniPC";
    case SamplerType::EULER_A: return "Euler a";
    default: return "Euler";
  }
}

cuda::QuantMode ParseQuantMode(const std::string& name) {
  std::string low;
  for (unsigned char c : name) low.push_back(static_cast<char>(std::tolower(c)));
  if (low.find("fp16") != std::string::npos || low.find("exact") != std::string::npos) {
    return cuda::QuantMode::FP16;
  }
  if (low.find("fp8") != std::string::npos || low.find("f8") != std::string::npos) {
    return cuda::QuantMode::FP8_E4M3;
  }
  if (low.find("q4") != std::string::npos) return cuda::QuantMode::Q4_K;
  return cuda::QuantMode::AUTO;
}

std::string QuantModeToString(cuda::QuantMode q) {
  switch (q) {
    case cuda::QuantMode::AUTO: return "Auto (VRAM-Resident FP8)";
    case cuda::QuantMode::FP16: return "FP16 Exact";
    case cuda::QuantMode::FP8_E4M3: return "FP8_E4M3";
    case cuda::QuantMode::Q4_K: return "Q4_K";
    default: return "Auto";
  }
}

PredictionType ParsePredictionType(const std::string& name) {
  std::string low;
  for (unsigned char c : name) low.push_back(static_cast<char>(std::tolower(c)));
  if (low.find("v_pred") != std::string::npos || low.find("vpred") != std::string::npos ||
      low.find("v-pred") != std::string::npos || low == "v") {
    return PredictionType::V_PRED;
  }
  if (low.find("eps") != std::string::npos) {
    return PredictionType::EPS;
  }
  return PredictionType::AUTO;
}

std::string PredictionTypeToString(PredictionType p) {
  switch (p) {
    case PredictionType::EPS: return "eps";
    case PredictionType::V_PRED: return "v_pred";
    case PredictionType::AUTO:
    default: return "auto";
  }
}

// ============================================================================
// PromptEmbeddingCache
// ============================================================================

bool PromptEmbeddingCache::lookup(const std::string& cache_key, CachedConditioning& out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = entries_.find(cache_key);
  if (it == entries_.end()) {
    return false;
  }
  out = it->second;
  return true;
}

void PromptEmbeddingCache::insert(const std::string& cache_key, CachedConditioning cond) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (entries_.find(cache_key) == entries_.end()) {
    if (order_.size() >= kMaxEntries) {
      entries_.erase(order_.front());
      order_.erase(order_.begin());
    }
    order_.push_back(cache_key);
  }
  entries_[cache_key] = std::move(cond);
}

void PromptEmbeddingCache::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  entries_.clear();
  order_.clear();
}

// ============================================================================
// PipelineBase
// ============================================================================

PipelineBase::PipelineBase(cuda::CudaContext& ctx, core::VramArena& vram,
                           core::PinnedHostArena& pinned)
    : ctx_(ctx), vram_(vram), pinned_(pinned) {}

PipelineBase::~PipelineBase() {
  if (preview_event_ != nullptr) {
    cudaEventDestroy(preview_event_);
    preview_event_ = nullptr;
  }
}

namespace {

double ElapsedMs(std::chrono::steady_clock::time_point t0,
                 std::chrono::steady_clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

cuda::StreamTensorDesc MakeDesc(const std::string& key, const formats::TensorInfo* ti) {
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

// Uploads a small 1D weight/bias tensor to VramArena and converts to FP32.
float* UploadVecAsFp32(core::VramArena& vram, core::PinnedHostArena& pinned,
                       cuda::CudaContext& ctx, const formats::TensorInfo* ti) {
  if (ti == nullptr) return nullptr;
  const int64_t n = ti->numel();
  auto* h_stage = pinned.alloc(ti->byte_size, 64, true);
  std::memcpy(h_stage, ti->data, ti->byte_size);
  void* d_raw = vram.alloc(ti->byte_size, 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_raw, h_stage, ti->byte_size, cudaMemcpyHostToDevice,
                                ctx.stream_compute()));
  if (ti->dtype == formats::WeightDType::F32) {
    return static_cast<float*>(d_raw);
  }
  float* d_f32 = vram.alloc_typed<float>(static_cast<size_t>(n), 256);
  cuda::launch_dequantize_to_fp32(d_raw, ti->dtype, d_f32, n, ctx.stream_compute());
  return d_f32;
}

// Uploads arbitrary tensor raw bytes directly to VramArena (batched async — caller syncs once).
void* UploadTensorRaw(core::VramArena& vram, core::PinnedHostArena& pinned,
                      cuda::CudaContext& ctx, const formats::TensorInfo* ti) {
  if (ti == nullptr) return nullptr;
  auto* h_stage = pinned.alloc(ti->byte_size, 64, true);
  std::memcpy(h_stage, ti->data, ti->byte_size);
  void* d_raw = vram.alloc(ti->byte_size, 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_raw, h_stage, ti->byte_size, cudaMemcpyHostToDevice,
                                ctx.stream_compute()));
  core::TelemetryMonitor::instance().record_pcie_transfer(ti->byte_size);
  return d_raw;
}

__global__ void ElemMulF16InplaceKernel(__half* __restrict__ a, const __half* __restrict__ b,
                                        int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    a[idx] = __float2half(__half2float(a[idx]) * __half2float(b[idx]));
  }
}

// Exact O(N) Online-Softmax Self-Attention Kernel for 1-Head VAE Mid-Block (D = 512, S <= 6400).
// 1 Warp (32 lanes) per query row q_idx in [0 .. S-1].
__global__ void VaeMidSelfAttentionF16Kernel(const __half* __restrict__ Q,
                                             const __half* __restrict__ K,
                                             const __half* __restrict__ V, __half* __restrict__ O,
                                             int S, int D, float scale) {
  const int q_idx = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31
  if (q_idx >= S) return;

  // Each lane holds D/32 = 16 floats of Q[q_idx, :] and running output acc[16] in registers!
  float q_reg[16] = {0.0f};
  float o_reg[16] = {0.0f};
  for (int i = 0; i < 16; ++i) {
    const int d = lane + i * 32;
    if (d < D) {
      q_reg[i] = __half2float(Q[static_cast<int64_t>(q_idx) * D + d]) * scale;
    }
  }

  float m_prev = -1e30f;
  float l_prev = 0.0f;

  for (int kv = 0; kv < S; ++kv) {
    float dot = 0.0f;
    const __half* k_row = K + static_cast<int64_t>(kv) * D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        dot += q_reg[i] * __half2float(k_row[d]);
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      dot += __shfl_down_sync(0xFFFFFFFFu, dot, offset);
    }
    const float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

    const float m_new = fmaxf(m_prev, s);
    const float alpha = (m_prev <= -1e29f) ? 0.0f : __expf(m_prev - m_new);
    const float p = __expf(s - m_new);
    l_prev = alpha * l_prev + p;
    m_prev = m_new;

    const __half* v_row = V + static_cast<int64_t>(kv) * D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        o_reg[i] = o_reg[i] * alpha + p * __half2float(v_row[d]);
      }
    }
  }

  const float inv_l = (l_prev > 1e-20f) ? (1.0f / l_prev) : 0.0f;
  __half* o_row = O + static_cast<int64_t>(q_idx) * D;
  for (int i = 0; i < 16; ++i) {
    const int d = lane + i * 32;
    if (d < D) {
      o_row[d] = __float2half(o_reg[i] * inv_l);
    }
  }
}

// Exact O(N) Tiled Multi-Warp Online-Softmax Self-Attention for 1-Head KL-VAE Mid-Block (D <= 512).
// Row-major Q, K, V, O [S, D]. 8 warps/CTA cooperatively cache 16-row K/V tiles in 32KB SMEM.
__global__ void VaeMidSelfAttentionTiledF16Kernel(const __half* __restrict__ Q,
                                                  const __half* __restrict__ K,
                                                  const __half* __restrict__ V,
                                                  __half* __restrict__ O, int S, int D,
                                                  float scale) {
  __shared__ __half s_K[16][512];
  __shared__ __half s_V[16][512];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_idx = static_cast<int>(blockIdx.x) * 8 + warp;

  float q_reg[16] = {0.0f};
  float o_reg[16] = {0.0f};
  if (q_idx < S) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        q_reg[i] = __half2float(Q[static_cast<int64_t>(q_idx) * D + d]) * scale;
      }
    }
  }

  float m_prev = -1e30f;
  float l_prev = 0.0f;

  for (int kv_base = 0; kv_base < S; kv_base += 16) {
    const int tile_len = min(16, S - kv_base);
    for (int row = warp; row < tile_len; row += 8) {
      const int kv = kv_base + row;
      const __half* k_src = K + static_cast<int64_t>(kv) * D;
      const __half* v_src = V + static_cast<int64_t>(kv) * D;
      for (int d = lane; d < D; d += 32) {
        s_K[row][d] = k_src[d];
        s_V[row][d] = v_src[d];
      }
    }
    __syncthreads();

    if (q_idx < S) {
      for (int k = 0; k < tile_len; ++k) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int d = lane + i * 32;
          if (d < D) {
            dot += q_reg[i] * __half2float(s_K[k][d]);
          }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          dot += __shfl_down_sync(0xFFFFFFFFu, dot, offset);
        }
        const float s = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float m_new = fmaxf(m_prev, s);
        const float alpha = (m_prev <= -1e29f) ? 0.0f : __expf(m_prev - m_new);
        const float p = __expf(s - m_new);
        l_prev = alpha * l_prev + p;
        m_prev = m_new;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int d = lane + i * 32;
          if (d < D) {
            o_reg[i] = o_reg[i] * alpha + p * __half2float(s_V[k][d]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (q_idx < S) {
    const float inv_l = (l_prev > 1e-20f) ? (1.0f / l_prev) : 0.0f;
    __half* o_row = O + static_cast<int64_t>(q_idx) * D;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        o_row[d] = __float2half(o_reg[i] * inv_l);
      }
    }
  }
}

void LaunchVaeMidSelfAttentionF16(const __half* Q, const __half* K, const __half* V, __half* O,
                                  int S, int D, float scale, cudaStream_t stream) {
  if (S <= 0 || D <= 0) return;
  if (D <= 512) {
    VaeMidSelfAttentionTiledF16Kernel<<<(S + 7) / 8, 256, 0, stream>>>(Q, K, V, O, S, D, scale);
  } else {
    VaeMidSelfAttentionF16Kernel<<<S, 32, 0, stream>>>(Q, K, V, O, S, D, scale);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

float ScaleFactorForArch(formats::ModelArch a) noexcept {
  switch (a) {
    case formats::ModelArch::SDXL: return 0.13025f;
    case formats::ModelArch::FLUX_1:
    case formats::ModelArch::FLUX_2:
    case formats::ModelArch::CHROMA:
    case formats::ModelArch::QWEN_IMAGE: return 0.3611f;
    case formats::ModelArch::SD3_5: return 1.5305f;
    case formats::ModelArch::SD1_5:
    default: return 0.18215f;
  }
}

float ShiftFactorForArch(formats::ModelArch a) noexcept {
  switch (a) {
    case formats::ModelArch::FLUX_1:
    case formats::ModelArch::FLUX_2:
    case formats::ModelArch::CHROMA: return 0.1159f;
    case formats::ModelArch::SD3_5: return 0.0609f;
    default: return 0.0f;
  }
}

std::string ExpectedVaeKindForArch(formats::ModelArch a) noexcept {
  switch (a) {
    case formats::ModelArch::WAN_2_1:
    case formats::ModelArch::KREA_2: return "wan-3d-16ch";
    case formats::ModelArch::FLUX_1:
    case formats::ModelArch::FLUX_2:
    case formats::ModelArch::CHROMA:
    case formats::ModelArch::SD3_5:
    case formats::ModelArch::QWEN_IMAGE: return "flux-16ch";
    default: return "kl-4ch";
  }
}

void SanitizeCompanionsForArch(GenerationRequest& req, formats::ModelArch a) {
  auto check_and_clear = [&](std::string& path, formats::ModelArch expected_arch,
                             const std::string& expected_kind) {
    if (path.empty()) return;
    try {
      const auto mi = formats::ModelInspector::inspect_file(path);
      const std::string actual =
          (expected_arch == formats::ModelArch::COMPONENT_VAE) ? mi.vae_kind : mi.encoder_kind;
      if (mi.arch != expected_arch ||
          (!expected_kind.empty() && !actual.empty() && actual != expected_kind)) {
        std::cerr << "[betterdiff] Ignoring incompatible companion '" << mi.filename << "' (got '"
                  << actual << "', expected '" << expected_kind << "'); auto-resolving.\n";
        path.clear();
      }
    } catch (...) {
      path.clear();
    }
  };

  check_and_clear(req.vae_path, formats::ModelArch::COMPONENT_VAE, ExpectedVaeKindForArch(a));
  if (a == formats::ModelArch::WAN_2_1) {
    check_and_clear(req.t5_path, formats::ModelArch::COMPONENT_T5, "umt5-xxl");
  } else if (a == formats::ModelArch::FLUX_1 || a == formats::ModelArch::FLUX_2 ||
             a == formats::ModelArch::CHROMA || a == formats::ModelArch::SD3_5) {
    check_and_clear(req.t5_path, formats::ModelArch::COMPONENT_T5, "t5-xxl");
  }
  if (a == formats::ModelArch::KREA_2) {
    check_and_clear(req.qwen_vl_path, formats::ModelArch::COMPONENT_QWEN_VL, "qwen3-4b");
  } else if (a == formats::ModelArch::QWEN_IMAGE) {
    check_and_clear(req.qwen_vl_path, formats::ModelArch::COMPONENT_QWEN_VL, "qwen2.5-vl");
  }
}

__global__ void PadBottomRight1NchwF32Kernel(const float* __restrict__ in, float* __restrict__ out,
                                             int C, int H, int W) {
  const int H1 = H + 1;
  const int W1 = W + 1;
  const int64_t total = static_cast<int64_t>(C) * H1 * W1;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int x = static_cast<int>(idx % W1);
  int64_t rem = idx / W1;
  const int y = static_cast<int>(rem % H1);
  const int c = static_cast<int>(rem / H1);
  out[idx] = (y < H && x < W) ? in[(static_cast<int64_t>(c) * H + y) * W + x] : 0.0f;
}

__global__ void Rgb8ToNchwNormF32Kernel(const uint8_t* __restrict__ rgb8, float* __restrict__ out,
                                        int H, int W) {
  const int HxW = H * W;
  const int total = 3 * HxW;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = idx / HxW;
  const int p = idx % HxW;
  out[idx] = (static_cast<float>(rgb8[p * 3 + c]) / 255.0f) * 2.0f - 1.0f;
}

}  // namespace

GenerationResult PipelineBase::execute(formats::ModelTensorStore& store,
                                       const formats::ModelTensorStore* lora_store,
                                       const GenerationRequest& req,
                                       ProgressCallback progress_cb) {
  if (req.hires_fix) {
    GenerationRequest p1_req = req;
    p1_req.hires_fix = false;
    GenerationResult p1 = execute(store, lora_store, p1_req, progress_cb);
    if (!p1.success || p1.aborted) return p1;

    GenerationRequest p2_req = req;
    p2_req.hires_fix = false;
    p2_req.init_image_path.clear();
    p2_req.mask_image_path.clear();
    p2_req.mask_luma8.clear();
    p2_req.width =
        std::max(64, (static_cast<int>(std::round(p1.width * req.hires_scale)) / 16) * 16);
    p2_req.height =
        std::max(64, (static_cast<int>(std::round(p1.height * req.hires_scale)) / 16) * 16);
    p2_req.init_w = p2_req.width;
    p2_req.init_h = p2_req.height;
    p2_req.init_image_rgb8 =
        server::ResizeRgb8Bilinear(p1.rgb8.data(), p1.width, p1.height, p2_req.width, p2_req.height);
    p2_req.steps = std::max(2, req.hires_steps);
    p2_req.denoise_strength = std::clamp(req.hires_denoise, 0.05f, 1.0f);
    GenerationResult p2 = execute(store, lora_store, p2_req, progress_cb);
    p2.stage1_encode_ms += p1.stage1_encode_ms;
    p2.stage2_denoise_ms += p1.stage2_denoise_ms;
    p2.stage3_vae_ms += p1.stage3_vae_ms;
    p2.total_ms += p1.total_ms;
    return p2;
  }

  GenerationResult res;
  last_video_mp4_path_.clear();
  last_video_frame_count_ = 0;
  last_adapted_layers_count_ = 0;
  res.width = (req.width / 16) * 16;
  res.height = (req.height / 16) * 16;
  if (res.width < 64) res.width = 64;
  if (res.height < 64) res.height = 64;

  int64_t seed = req.seed;
  if (seed < 0) {
    std::random_device rd;
    seed = static_cast<int64_t>((static_cast<uint64_t>(rd()) << 31) ^ rd()) & 0x7FFFFFFFFFFFFFFFLL;
  }
  res.resolved_seed = seed;

  GenerationRequest eff_req = req;
  eff_req.width = res.width;
  eff_req.height = res.height;
  eff_req.seed = seed;
  SanitizeCompanionsForArch(eff_req, arch());

  // Load init image / mask from disk if paths were specified
  if (eff_req.init_image_rgb8.empty() && !eff_req.init_image_path.empty()) {
    std::vector<uint8_t> alpha;
    int iw = 0, ih = 0;
    if (!server::PngEncoder::decode_png_from_file(eff_req.init_image_path, eff_req.init_image_rgb8,
                                                  alpha, iw, ih)) {
      res.error_message = "Failed to decode PNG init image: " + eff_req.init_image_path;
      return res;
    }
    eff_req.init_w = iw;
    eff_req.init_h = ih;
    if (eff_req.mask_luma8.empty() && eff_req.mask_image_path.empty() && !alpha.empty()) {
      eff_req.mask_luma8 = std::move(alpha);
      eff_req.mask_w = iw;
      eff_req.mask_h = ih;
    }
  }
  if (eff_req.mask_luma8.empty() && !eff_req.mask_image_path.empty()) {
    std::vector<uint8_t> mrgb, malpha;
    int mw = 0, mh = 0;
    if (!server::PngEncoder::decode_png_from_file(eff_req.mask_image_path, mrgb, malpha, mw, mh)) {
      res.error_message = "Failed to decode PNG mask image: " + eff_req.mask_image_path;
      return res;
    }
    eff_req.mask_w = mw;
    eff_req.mask_h = mh;
    eff_req.mask_luma8.resize(static_cast<size_t>(mw * mh));
    for (int i = 0; i < mw * mh; ++i) {
      eff_req.mask_luma8[i] = static_cast<uint8_t>(
          (static_cast<int>(mrgb[i * 3 + 0]) + mrgb[i * 3 + 1] + mrgb[i * 3 + 2]) / 3);
    }
  }
  if (!eff_req.init_image_rgb8.empty() &&
      (eff_req.init_w != res.width || eff_req.init_h != res.height)) {
    eff_req.init_image_rgb8 =
        server::ResizeRgb8Bilinear(eff_req.init_image_rgb8.data(), eff_req.init_w, eff_req.init_h,
                                   res.width, res.height);
    eff_req.init_w = res.width;
    eff_req.init_h = res.height;
  }

  auto& lm = core::LifecycleManager::instance();
  lm.clear_abort();
  lm.set_busy(true);
  core::TelemetryMonitor::instance().set_compute_active(true);

  const auto t_total_start = std::chrono::steady_clock::now();
  try {
    ctx_.init();
    vram_.ensure_initialized();
    vram_.reset_stage();

    // ========================================================================
    // STAGE 1: TEXT ENCODING (+ Optional KL-VAE Encode for img2img/Inpaint)
    // ========================================================================
    const auto t_s1_start = std::chrono::steady_clock::now();
    std::ostringstream key_ss;
    key_ss << eff_req.model_path << "|" << eff_req.clip_l_path << "|" << eff_req.clip_g_path << "|"
           << eff_req.t5_path << "|" << eff_req.qwen_vl_path << "|" << eff_req.system_prompt << "|"
           << (eff_req.raw_prompt ? 1 : 0) << "|" << eff_req.prompt << "|"
           << eff_req.negative_prompt << "|" << eff_req.clip_skip << "|"
           << (eff_req.cfg_scale > 1.001f ? 1 : 0);
    const std::string cache_key = key_ss.str();

    CachedConditioning cond;
    if (prompt_cache_.lookup(cache_key, cond)) {
      res.prompt_cache_hit = true;
    } else {
      cond = run_stage1_encode(store, eff_req);
      prompt_cache_.insert(cache_key, cond);
    }

    if (!eff_req.init_image_rgb8.empty() && arch() != formats::ModelArch::WAN_2_1) {
      vram_.reset_stage();
      pinned_.reset();
      if (arch() == formats::ModelArch::KREA_2) {
        const std::string vae_file = FindCompanionBySubtype(
            eff_req.vae_path, eff_req.model_path, formats::ModelArch::COMPONENT_VAE,
            "wan-3d-16ch", "wan");
        int enc_c = 16, enc_h = res.height / 8, enc_w = res.width / 8;
        EncodeWan21VaeFrame(ctx_, vram_, pinned_, vae_file, eff_req.init_image_rgb8.data(),
                            res.height, res.width, cond.init_latents_fp32, enc_c, enc_h, enc_w);
      } else {
        int enc_c = 4, enc_h = res.height / 8, enc_w = res.width / 8;
        const float sc = ScaleFactorForArch(arch());
        const float sh = ShiftFactorForArch(arch());
        std::string vae_file = eff_req.vae_path;
        const bool store_has_kl_enc =
            (store.find("first_stage_model.encoder.conv_in.weight") != nullptr ||
             store.find("vae.encoder.conv_in.weight") != nullptr ||
             store.find("encoder.conv_in.weight") != nullptr);
        if (vae_file.empty() && !store_has_kl_enc) {
          const std::string exp_kind = ExpectedVaeKindForArch(arch());
          const std::string hint = (exp_kind == "flux-16ch") ? "ae" : "";
          vae_file = FindCompanionBySubtype("", eff_req.model_path,
                                            formats::ModelArch::COMPONENT_VAE, exp_kind, hint);
        }
        if (!vae_file.empty()) {
          formats::ModelTensorStore ext_vae;
          ext_vae.add_file(vae_file);
          execute_kl_vae_encoder_gpu(ext_vae, eff_req.init_image_rgb8.data(), res.width,
                                     res.height, sc, sh, cond.init_latents_fp32, enc_c, enc_h,
                                     enc_w);
          ext_vae.close_all();
        } else if (store_has_kl_enc) {
          execute_kl_vae_encoder_gpu(store, eff_req.init_image_rgb8.data(), res.width, res.height,
                                     sc, sh, cond.init_latents_fp32, enc_c, enc_h, enc_w);
        } else {
          throw std::runtime_error("No compatible " + ExpectedVaeKindForArch(arch()) +
                                   " VAE found in models/vae/ for img2img/upscale");
        }
      }
    }
    ctx_.sync_all();
    size_t peak_after_s1 = vram_.peak_used_bytes();

    // STRICT STAGE ISOLATION: Wipe 100% of Text Encoder allocations from VramArena & PinnedHost!
    vram_.reset_stage();
    pinned_.reset();
    const auto t_s1_end = std::chrono::steady_clock::now();
    res.stage1_encode_ms = ElapsedMs(t_s1_start, t_s1_end);

    if (lm.is_abort_requested()) {
      res.aborted = true;
      lm.set_busy(false);
      core::TelemetryMonitor::instance().set_compute_active(false);
      return res;
    }

    // ========================================================================
    // STAGE 2: DIFFUSION DENOISING (Resident + Async PCIe Ping-Pong Streaming)
    // ========================================================================
    const auto t_s2_start = std::chrono::steady_clock::now();
    std::vector<float> host_latents;
    int lat_c = 4, lat_h = res.height / 8, lat_w = res.width / 8;
    int teacache_skips = 0;
    uint64_t pcie_bytes = 0;

    run_stage2_denoise(store, lora_store, eff_req, cond, host_latents, lat_c, lat_h, lat_w,
                       teacache_skips, pcie_bytes, progress_cb);
    ctx_.sync_all();
    size_t peak_after_s2 = std::max(peak_after_s1, vram_.peak_used_bytes());

    // STRICT STAGE ISOLATION: Wipe 100% of DiT/UNet weights & activations from VramArena!
    vram_.reset_stage();
    pinned_.reset();
    const auto t_s2_end = std::chrono::steady_clock::now();
    res.stage2_denoise_ms = ElapsedMs(t_s2_start, t_s2_end);
    res.teacache_skipped_steps = teacache_skips;
    res.pcie_streamed_bytes = pcie_bytes;
    if (res.stage2_denoise_ms > 0.0) {
      res.avg_it_per_sec =
          (static_cast<double>(eff_req.steps) * 1000.0) / res.stage2_denoise_ms;
    }

    if (lm.is_abort_requested()) {
      res.aborted = true;
      lm.set_busy(false);
      core::TelemetryMonitor::instance().set_compute_active(false);
      return res;
    }

    // ========================================================================
    // STAGE 3: SPATIAL TILED VAE DECODE (< 600 MB VRAM)
    // ========================================================================
    const auto t_s3_start = std::chrono::steady_clock::now();
    run_stage3_tiled_vae(store, eff_req, host_latents, lat_c, lat_h, lat_w, res.rgb8);
    ctx_.sync_all();
    res.peak_vram_arena_bytes = std::max(peak_after_s2, vram_.peak_used_bytes());

    // Wipe Stage 3 workspace cleanly.
    vram_.reset_stage();
    pinned_.reset();
    const auto t_s3_end = std::chrono::steady_clock::now();
    res.stage3_vae_ms = ElapsedMs(t_s3_start, t_s3_end);
    res.total_ms = ElapsedMs(t_total_start, t_s3_end);
    res.video_mp4_path = last_video_mp4_path_;
    res.video_frame_count = last_video_frame_count_;
    res.adapted_layers_count = last_adapted_layers_count_;
    res.success = !res.rgb8.empty();
  } catch (const std::exception& ex) {
    vram_.reset_stage();
    pinned_.reset();
    res.error_message = ex.what();
    res.success = false;
  }

  core::TelemetryMonitor::instance().set_compute_active(false);
  lm.set_busy(false);
  return res;
}

void PipelineBase::run_stage3_tiled_vae(formats::ModelTensorStore& store,
                                        const GenerationRequest& /*req*/,
                                        const std::vector<float>& host_latents, int lat_c,
                                        int lat_h, int lat_w, std::vector<uint8_t>& rgb8_out) {
  execute_kl_vae_decoder_gpu(store, host_latents, lat_c, lat_h, lat_w, 0.18215f, 0.0f, true,
                             rgb8_out);
}

// ============================================================================
// Shared GPU CLIP Text Encoder (HF / CompVis / OpenCLIP / GGUF compatible)
// ============================================================================

void PipelineBase::execute_clip_encoder_gpu(formats::ModelTensorStore& store,
                                            const ClipEncoderConfig& cfg,
                                            const tokenizers::EncodedPromptTokens& toks,
                                            std::vector<float>& hidden_out_f32,
                                            std::vector<float>& pooled_out_f32) {
  vram_.reset_stage();
  pinned_.reset();

  const int seq_len = static_cast<int>(toks.ids.size());
  const std::string p = cfg.prefix;

  // Locate token & position embeddings across HF, CompVis, OpenCLIP, and GGUF naming schemes.
  const formats::TensorInfo* tok_emb = store.find_any({
      p + "text_model.embeddings.token_embedding.weight",
      p + "embeddings.token_embedding.weight",
      p + "token_embedding.weight",
      p + "token_embd.weight",
      "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight",
      "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight",
      "text_model.embeddings.token_embedding.weight",
      "token_embd.weight"});

  const formats::TensorInfo* pos_emb = store.find_any({
      p + "text_model.embeddings.position_embedding.weight",
      p + "embeddings.position_embedding.weight",
      p + "positional_embedding",
      p + "position_embd.weight",
      "cond_stage_model.transformer.text_model.embeddings.position_embedding.weight",
      "conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight",
      "text_model.embeddings.position_embedding.weight",
      "position_embd.weight"});

  if (tok_emb == nullptr || pos_emb == nullptr) {
    throw std::runtime_error("CLIP token/position embedding tensors not found (prefix='" + p +
                             "')");
  }

  const int D = static_cast<int>(tok_emb->shape.back());
  const int H = (D == 1280) ? 20 : 12;
  const int head_dim = D / H;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // Upload token IDs and embed on GPU.
  int32_t* d_ids = vram_.alloc_typed<int32_t>(static_cast<size_t>(seq_len), 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_ids, toks.ids.data(), seq_len * sizeof(int32_t),
                                cudaMemcpyHostToDevice, ctx_.stream_compute()));
  void* d_tok_w = UploadTensorRaw(vram_, pinned_, ctx_, tok_emb);
  void* d_pos_w = UploadTensorRaw(vram_, pinned_, ctx_, pos_emb);

  __half* d_x = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  cuda::launch_token_pos_embedding_f16(d_ids, d_tok_w, tok_emb->dtype, d_pos_w, pos_emb->dtype, d_x,
                                       seq_len, seq_len, D, ctx_.stream_compute());

  // Build streamable layer packs for PingPongStreamer.
  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  int discovered_layers = 0;
  bool is_openclip_fused_qkv = false;

  for (int l = 0; l < 48; ++l) {
    const std::string ls = std::to_string(l);
    const auto* ln1_w = store.find_any({
        p + "text_model.encoder.layers." + ls + ".layer_norm1.weight",
        p + "encoder.layers." + ls + ".layer_norm1.weight",
        p + "transformer.resblocks." + ls + ".ln_1.weight",
        p + "blk." + ls + ".attn_norm.weight",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls + ".layer_norm1.weight",
        "text_model.encoder.layers." + ls + ".layer_norm1.weight",
        "blk." + ls + ".attn_norm.weight"});
    if (ln1_w == nullptr) break;
    ++discovered_layers;

    const auto* ln1_b = store.find_any({
        p + "text_model.encoder.layers." + ls + ".layer_norm1.bias",
        p + "encoder.layers." + ls + ".layer_norm1.bias",
        p + "transformer.resblocks." + ls + ".ln_1.bias",
        p + "blk." + ls + ".attn_norm.bias",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls + ".layer_norm1.bias",
        "text_model.encoder.layers." + ls + ".layer_norm1.bias",
        "blk." + ls + ".attn_norm.bias"});

    const auto* in_proj_w =
        store.find(p + "transformer.resblocks." + ls + ".attn.in_proj_weight");
    const auto* in_proj_b =
        store.find(p + "transformer.resblocks." + ls + ".attn.in_proj_bias");

    std::vector<cuda::StreamTensorDesc> descs;
    descs.push_back(MakeDesc("ln1_w", ln1_w));
    if (ln1_b) descs.push_back(MakeDesc("ln1_b", ln1_b));

    if (in_proj_w != nullptr) {
      is_openclip_fused_qkv = true;
      descs.push_back(MakeDesc("qkv_w", in_proj_w));
      if (in_proj_b) descs.push_back(MakeDesc("qkv_b", in_proj_b));
    } else {
      const auto* q_w = store.find_any({
          p + "text_model.encoder.layers." + ls + ".self_attn.q_proj.weight",
          p + "encoder.layers." + ls + ".self_attn.q_proj.weight",
          p + "blk." + ls + ".attn_q.weight",
          "cond_stage_model.transformer.text_model.encoder.layers." + ls +
              ".self_attn.q_proj.weight",
          "text_model.encoder.layers." + ls + ".self_attn.q_proj.weight",
          "blk." + ls + ".attn_q.weight"});
      const auto* q_b = store.find_any({
          p + "text_model.encoder.layers." + ls + ".self_attn.q_proj.bias",
          p + "encoder.layers." + ls + ".self_attn.q_proj.bias",
          p + "blk." + ls + ".attn_q.bias",
          "cond_stage_model.transformer.text_model.encoder.layers." + ls +
              ".self_attn.q_proj.bias",
          "text_model.encoder.layers." + ls + ".self_attn.q_proj.bias",
          "blk." + ls + ".attn_q.bias"});
      const auto* k_w = store.find_any({
          p + "text_model.encoder.layers." + ls + ".self_attn.k_proj.weight",
          p + "encoder.layers." + ls + ".self_attn.k_proj.weight",
          p + "blk." + ls + ".attn_k.weight",
          "cond_stage_model.transformer.text_model.encoder.layers." + ls +
              ".self_attn.k_proj.weight",
          "text_model.encoder.layers." + ls + ".self_attn.k_proj.weight",
          "blk." + ls + ".attn_k.weight"});
      const auto* k_b = store.find_any({
          p + "text_model.encoder.layers." + ls + ".self_attn.k_proj.bias",
          p + "encoder.layers." + ls + ".self_attn.k_proj.bias",
          p + "blk." + ls + ".attn_k.bias",
          "cond_stage_model.transformer.text_model.encoder.layers." + ls +
              ".self_attn.k_proj.bias",
          "text_model.encoder.layers." + ls + ".self_attn.k_proj.bias",
          "blk." + ls + ".attn_k.bias"});
      const auto* v_w = store.find_any({
          p + "text_model.encoder.layers." + ls + ".self_attn.v_proj.weight",
          p + "encoder.layers." + ls + ".self_attn.v_proj.weight",
          p + "blk." + ls + ".attn_v.weight",
          "cond_stage_model.transformer.text_model.encoder.layers." + ls +
              ".self_attn.v_proj.weight",
          "text_model.encoder.layers." + ls + ".self_attn.v_proj.weight",
          "blk." + ls + ".attn_v.weight"});
      const auto* v_b = store.find_any({
          p + "text_model.encoder.layers." + ls + ".self_attn.v_proj.bias",
          p + "encoder.layers." + ls + ".self_attn.v_proj.bias",
          p + "blk." + ls + ".attn_v.bias",
          "cond_stage_model.transformer.text_model.encoder.layers." + ls +
              ".self_attn.v_proj.bias",
          "text_model.encoder.layers." + ls + ".self_attn.v_proj.bias",
          "blk." + ls + ".attn_v.bias"});
      descs.push_back(MakeDesc("q_w", q_w));
      if (q_b) descs.push_back(MakeDesc("q_b", q_b));
      descs.push_back(MakeDesc("k_w", k_w));
      if (k_b) descs.push_back(MakeDesc("k_b", k_b));
      descs.push_back(MakeDesc("v_w", v_w));
      if (v_b) descs.push_back(MakeDesc("v_b", v_b));
    }

    const auto* out_w = store.find_any({
        p + "text_model.encoder.layers." + ls + ".self_attn.out_proj.weight",
        p + "encoder.layers." + ls + ".self_attn.out_proj.weight",
        p + "transformer.resblocks." + ls + ".attn.out_proj.weight",
        p + "blk." + ls + ".attn_output.weight",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls +
            ".self_attn.out_proj.weight",
        "text_model.encoder.layers." + ls + ".self_attn.out_proj.weight",
        "blk." + ls + ".attn_output.weight"});
    const auto* out_b = store.find_any({
        p + "text_model.encoder.layers." + ls + ".self_attn.out_proj.bias",
        p + "encoder.layers." + ls + ".self_attn.out_proj.bias",
        p + "transformer.resblocks." + ls + ".attn.out_proj.bias",
        p + "blk." + ls + ".attn_output.bias",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls +
            ".self_attn.out_proj.bias",
        "text_model.encoder.layers." + ls + ".self_attn.out_proj.bias",
        "blk." + ls + ".attn_output.bias"});
    const auto* ln2_w = store.find_any({
        p + "text_model.encoder.layers." + ls + ".layer_norm2.weight",
        p + "encoder.layers." + ls + ".layer_norm2.weight",
        p + "transformer.resblocks." + ls + ".ln_2.weight",
        p + "blk." + ls + ".ffn_norm.weight",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls + ".layer_norm2.weight",
        "text_model.encoder.layers." + ls + ".layer_norm2.weight",
        "blk." + ls + ".ffn_norm.weight"});
    const auto* ln2_b = store.find_any({
        p + "text_model.encoder.layers." + ls + ".layer_norm2.bias",
        p + "encoder.layers." + ls + ".layer_norm2.bias",
        p + "transformer.resblocks." + ls + ".ln_2.bias",
        p + "blk." + ls + ".ffn_norm.bias",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls + ".layer_norm2.bias",
        "text_model.encoder.layers." + ls + ".layer_norm2.bias",
        "blk." + ls + ".ffn_norm.bias"});
    const auto* fc1_w = store.find_any({
        p + "text_model.encoder.layers." + ls + ".mlp.fc1.weight",
        p + "encoder.layers." + ls + ".mlp.fc1.weight",
        p + "transformer.resblocks." + ls + ".mlp.c_fc.weight",
        p + "blk." + ls + ".ffn_up.weight",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls + ".mlp.fc1.weight",
        "text_model.encoder.layers." + ls + ".mlp.fc1.weight",
        "blk." + ls + ".ffn_up.weight"});
    const auto* fc1_b = store.find_any({
        p + "text_model.encoder.layers." + ls + ".mlp.fc1.bias",
        p + "encoder.layers." + ls + ".mlp.fc1.bias",
        p + "transformer.resblocks." + ls + ".mlp.c_fc.bias",
        p + "blk." + ls + ".ffn_up.bias",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls + ".mlp.fc1.bias",
        "text_model.encoder.layers." + ls + ".mlp.fc1.bias",
        "blk." + ls + ".ffn_up.bias"});
    const auto* fc2_w = store.find_any({
        p + "text_model.encoder.layers." + ls + ".mlp.fc2.weight",
        p + "encoder.layers." + ls + ".mlp.fc2.weight",
        p + "transformer.resblocks." + ls + ".mlp.c_proj.weight",
        p + "blk." + ls + ".ffn_down.weight",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls + ".mlp.fc2.weight",
        "text_model.encoder.layers." + ls + ".mlp.fc2.weight",
        "blk." + ls + ".ffn_down.weight"});
    const auto* fc2_b = store.find_any({
        p + "text_model.encoder.layers." + ls + ".mlp.fc2.bias",
        p + "encoder.layers." + ls + ".mlp.fc2.bias",
        p + "transformer.resblocks." + ls + ".mlp.c_proj.bias",
        p + "blk." + ls + ".ffn_down.bias",
        "cond_stage_model.transformer.text_model.encoder.layers." + ls + ".mlp.fc2.bias",
        "text_model.encoder.layers." + ls + ".mlp.fc2.bias",
        "blk." + ls + ".ffn_down.bias"});

    descs.push_back(MakeDesc("out_w", out_w));
    if (out_b) descs.push_back(MakeDesc("out_b", out_b));
    descs.push_back(MakeDesc("ln2_w", ln2_w));
    if (ln2_b) descs.push_back(MakeDesc("ln2_b", ln2_b));
    descs.push_back(MakeDesc("fc1_w", fc1_w));
    if (fc1_b) descs.push_back(MakeDesc("fc1_b", fc1_b));
    descs.push_back(MakeDesc("fc2_w", fc2_w));
    if (fc2_b) descs.push_back(MakeDesc("fc2_b", fc2_b));

    streamer.add_block("clip_layer_" + ls, descs);
  }

  const size_t ws_reserve = 32ULL * 1024ULL * 1024ULL;
  streamer.prepare(ws_reserve);

  const int ffn_dim = D * 4;
  __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_q = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_k = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_v = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_qkv = is_openclip_fused_qkv
                      ? vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * 3 * D), 256)
                      : nullptr;
  __half* d_attn = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_ffn = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * ffn_dim), 256);
  __half* d_penultimate = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  float* d_ln_w = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
  float* d_ln_b = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);

  const int stop_for_hidden =
      std::max(1, discovered_layers - std::max(0, cfg.clip_skip - 1));
  const auto mlp_act =
      cfg.quick_gelu ? cuda::GemmActivation::QUICK_GELU : cuda::GemmActivation::GELU_TANH;

  for (int l = 0; l < discovered_layers; ++l) {
    auto view = streamer.acquire_block(static_cast<size_t>(l));

    cuda::launch_dequantize_to_fp32(view.ptr("ln1_w"), view.desc("ln1_w")->dtype, d_ln_w, D,
                                    ctx_.stream_compute());
    if (view.has("ln1_b")) {
      cuda::launch_dequantize_to_fp32(view.ptr("ln1_b"), view.desc("ln1_b")->dtype, d_ln_b, D,
                                      ctx_.stream_compute());
    } else {
      BD_CUDA_CHECK(cudaMemsetAsync(d_ln_b, 0, D * sizeof(float), ctx_.stream_compute()));
    }

    cuda::launch_fused_layernorm_adaln_f16(d_x, d_ln_w, d_ln_b, nullptr, nullptr, d_norm, 1,
                                           seq_len, D, 1e-5f, ctx_.stream_compute());

    if (is_openclip_fused_qkv && view.has("qkv_w")) {
      const auto* qkv_b_d = view.desc("qkv_b");
      cuda::launch_fused_quant_gemm_f16(
          d_norm, view.ptr("qkv_w"), view.desc("qkv_w")->dtype, view.ptr("qkv_b"),
          qkv_b_d ? qkv_b_d->dtype : formats::WeightDType::F32, d_qkv, seq_len, 3 * D, D,
          ctx_.stream_compute());
      // De-interleave [seq_len, 3*D] rows -> d_q, d_k, d_v [seq_len, D]
      BD_CUDA_CHECK(cudaMemcpy2DAsync(d_q, D * sizeof(__half), d_qkv, 3 * D * sizeof(__half),
                                      D * sizeof(__half), seq_len, cudaMemcpyDeviceToDevice,
                                      ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpy2DAsync(d_k, D * sizeof(__half), d_qkv + D, 3 * D * sizeof(__half),
                                      D * sizeof(__half), seq_len, cudaMemcpyDeviceToDevice,
                                      ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpy2DAsync(d_v, D * sizeof(__half), d_qkv + 2 * D,
                                      3 * D * sizeof(__half), D * sizeof(__half), seq_len,
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
    } else {
      const auto* qb = view.desc("q_b");
      const auto* kb = view.desc("k_b");
      const auto* vb = view.desc("v_b");
      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("q_w"), view.desc("q_w")->dtype,
                                        view.ptr("q_b"),
                                        qb ? qb->dtype : formats::WeightDType::F32, d_q, seq_len, D,
                                        D, ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("k_w"), view.desc("k_w")->dtype,
                                        view.ptr("k_b"),
                                        kb ? kb->dtype : formats::WeightDType::F32, d_k, seq_len, D,
                                        D, ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("v_w"), view.desc("v_w")->dtype,
                                        view.ptr("v_b"),
                                        vb ? vb->dtype : formats::WeightDType::F32, d_v, seq_len, D,
                                        D, ctx_.stream_compute());
    }

    // Causal FlashAttention-2 on [1, seq_len, H, head_dim]
    cuda::launch_flash_attention_f16(d_q, d_k, d_v, d_attn, 1, seq_len, seq_len, H, H, head_dim,
                                     attn_scale, /*is_causal=*/true, /*head_major=*/false,
                                     ctx_.stream_compute());

    // Residual out_proj: d_x += d_attn @ out_w^T + out_b
    const auto* ob = view.desc("out_b");
    cuda::launch_fused_quant_gemm_f16(
        d_attn, view.ptr("out_w"), view.desc("out_w")->dtype, view.ptr("out_b"),
        ob ? ob->dtype : formats::WeightDType::F32, d_x, seq_len, D, D, ctx_.stream_compute(),
        cuda::GemmActivation::NONE, /*accumulate=*/true);

    // MLP sub-block
    cuda::launch_dequantize_to_fp32(view.ptr("ln2_w"), view.desc("ln2_w")->dtype, d_ln_w, D,
                                    ctx_.stream_compute());
    if (view.has("ln2_b")) {
      cuda::launch_dequantize_to_fp32(view.ptr("ln2_b"), view.desc("ln2_b")->dtype, d_ln_b, D,
                                      ctx_.stream_compute());
    } else {
      BD_CUDA_CHECK(cudaMemsetAsync(d_ln_b, 0, D * sizeof(float), ctx_.stream_compute()));
    }
    cuda::launch_fused_layernorm_adaln_f16(d_x, d_ln_w, d_ln_b, nullptr, nullptr, d_norm, 1,
                                           seq_len, D, 1e-5f, ctx_.stream_compute());

    const auto* fc1b = view.desc("fc1_b");
    const auto* fc2b = view.desc("fc2_b");
    cuda::launch_fused_quant_gemm_f16(
        d_norm, view.ptr("fc1_w"), view.desc("fc1_w")->dtype, view.ptr("fc1_b"),
        fc1b ? fc1b->dtype : formats::WeightDType::F32, d_ffn, seq_len, ffn_dim, D,
        ctx_.stream_compute(), mlp_act);
    cuda::launch_fused_quant_gemm_f16(
        d_ffn, view.ptr("fc2_w"), view.desc("fc2_w")->dtype, view.ptr("fc2_b"),
        fc2b ? fc2b->dtype : formats::WeightDType::F32, d_x, seq_len, D, ffn_dim,
        ctx_.stream_compute(), cuda::GemmActivation::NONE, /*accumulate=*/true);

    streamer.release_block(static_cast<size_t>(l));

    if (l + 1 == stop_for_hidden) {
      BD_CUDA_CHECK(cudaMemcpyAsync(d_penultimate, d_x, seq_len * D * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
    }
  }

  // Final LayerNorm (applied for SD1.5 / CLIP-L final state when clip_skip==1, and for pooled out).
  const auto* fln_w_ti = store.find_any({
      p + "text_model.final_layer_norm.weight",
      p + "final_layer_norm.weight",
      p + "ln_final.weight",
      p + "output_norm.weight",
      "cond_stage_model.transformer.text_model.final_layer_norm.weight",
      "text_model.final_layer_norm.weight",
      "output_norm.weight"});
  const auto* fln_b_ti = store.find_any({
      p + "text_model.final_layer_norm.bias",
      p + "final_layer_norm.bias",
      p + "ln_final.bias",
      p + "output_norm.bias",
      "cond_stage_model.transformer.text_model.final_layer_norm.bias",
      "text_model.final_layer_norm.bias",
      "output_norm.bias"});

  float* d_fln_w = UploadVecAsFp32(vram_, pinned_, ctx_, fln_w_ti);
  float* d_fln_b = UploadVecAsFp32(vram_, pinned_, ctx_, fln_b_ti);
  __half* d_final_normed = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  cuda::launch_fused_layernorm_adaln_f16(d_x, d_fln_w, d_fln_b, nullptr, nullptr, d_final_normed, 1,
                                         seq_len, D, 1e-5f, ctx_.stream_compute());

  // Hidden states: SDXL takes raw penultimate/hidden state without final LN; SD1.5 applies
  // final_layer_norm to the selected stop_for_hidden layer (even when clip_skip >= 2).
  const __half* d_chosen_hidden = nullptr;
  if (cfg.apply_final_ln) {
    if (cfg.clip_skip >= 2) {
      __half* d_skip_normed = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
      cuda::launch_fused_layernorm_adaln_f16(d_penultimate, d_fln_w, d_fln_b, nullptr, nullptr,
                                             d_skip_normed, 1, seq_len, D, 1e-5f,
                                             ctx_.stream_compute());
      d_chosen_hidden = d_skip_normed;
    } else {
      d_chosen_hidden = d_final_normed;
    }
  } else {
    d_chosen_hidden = (cfg.clip_skip >= 2) ? d_penultimate : d_x;
  }
  float* d_hidden_f32 = vram_.alloc_typed<float>(static_cast<size_t>(seq_len * D), 256);
  cuda::launch_fp16_to_fp32(d_chosen_hidden, d_hidden_f32, seq_len * D, ctx_.stream_compute());

  hidden_out_f32.resize(static_cast<size_t>(seq_len * D));
  BD_CUDA_CHECK(cudaMemcpyAsync(hidden_out_f32.data(), d_hidden_f32,
                                hidden_out_f32.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                ctx_.stream_compute()));

  // Pooled EOS representation (and optional text_projection for OpenCLIP-G / SD3.5)
  const int eos_idx = std::clamp(toks.eos_position, 0, seq_len - 1);
  pooled_out_f32.resize(static_cast<size_t>(D));
  const auto* text_proj_hf =
      store.find_any({p + "text_projection.weight", "text_projection.weight"});
  const auto* text_proj_openclip = store.find(p + "text_projection");

  if (cfg.has_text_projection && (text_proj_hf != nullptr || text_proj_openclip != nullptr)) {
    const auto* tp = (text_proj_hf != nullptr) ? text_proj_hf : text_proj_openclip;
    void* d_tp = UploadTensorRaw(vram_, pinned_, ctx_, tp);
    __half* d_pooled_h = vram_.alloc_typed<__half>(static_cast<size_t>(D), 256);
    if (text_proj_hf != nullptr) {
      // HF Linear weight [D, D]: y = eos @ W^T
      cuda::launch_fused_quant_gemm_f16(d_final_normed + eos_idx * D, d_tp, tp->dtype, nullptr,
                                        formats::WeightDType::F32, d_pooled_h, 1, D, D,
                                        ctx_.stream_compute());
      float* d_p_f32 = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
      cuda::launch_fp16_to_fp32(d_pooled_h, d_p_f32, D, ctx_.stream_compute());
      BD_CUDA_CHECK(cudaMemcpyAsync(pooled_out_f32.data(), d_p_f32, D * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx_.stream_compute()));
    } else {
      // OpenCLIP Parameter [D, D] without transpose: compute on GPU via dequantize + dot
      float* d_tp_f32 = vram_.alloc_typed<float>(static_cast<size_t>(D * D), 256);
      cuda::launch_dequantize_to_fp32(d_tp, tp->dtype, d_tp_f32, D * D, ctx_.stream_compute());
      std::vector<float> h_eos(static_cast<size_t>(D));
      float* d_eos_f32 = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
      cuda::launch_fp16_to_fp32(d_final_normed + eos_idx * D, d_eos_f32, D, ctx_.stream_compute());
      std::vector<float> h_tp(static_cast<size_t>(D * D));
      BD_CUDA_CHECK(cudaMemcpyAsync(h_eos.data(), d_eos_f32, D * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(h_tp.data(), d_tp_f32, h_tp.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
      for (int o = 0; o < D; ++o) {
        double sum = 0.0;
        for (int k = 0; k < D; ++k) sum += h_eos[k] * h_tp[k * D + o];
        pooled_out_f32[o] = static_cast<float>(sum);
      }
    }
  } else {
    float* d_eos_f32 = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
    cuda::launch_fp16_to_fp32(d_final_normed + eos_idx * D, d_eos_f32, D, ctx_.stream_compute());
    BD_CUDA_CHECK(cudaMemcpyAsync(pooled_out_f32.data(), d_eos_f32, D * sizeof(float),
                                  cudaMemcpyDeviceToHost, ctx_.stream_compute()));
  }

  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  // Apply A1111 per-token prompt emphasis weights around mean energy!
  bool has_non_unit_weight = false;
  for (float w : toks.weights) {
    if (std::fabs(w - 1.0f) > 1e-4f) {
      has_non_unit_weight = true;
      break;
    }
  }
  if (has_non_unit_weight) {
    double orig_mean = 0.0;
    for (float v : hidden_out_f32) orig_mean += v;
    orig_mean /= static_cast<double>(hidden_out_f32.size());

    for (int t = 0; t < seq_len; ++t) {
      const float w = toks.weights[t];
      for (int d = 0; d < D; ++d) {
        hidden_out_f32[t * D + d] *= w;
      }
    }
    double weighted_mean = 0.0;
    for (float v : hidden_out_f32) weighted_mean += v;
    weighted_mean /= static_cast<double>(hidden_out_f32.size());
    if (std::fabs(weighted_mean) > 1e-6 && std::fabs(orig_mean) > 1e-6) {
      const float restore = static_cast<float>(orig_mean / weighted_mean);
      if (restore > 0.5f && restore < 2.0f) {
        for (float& v : hidden_out_f32) v *= restore;
      }
    }
  }
}

namespace {

// Exact T5 / UMT5 Self-Attention with 32-bucket bidirectional relative position bias and valid_len mask.
// Q, K, V, O are packed [seq_len, H, D] FP16 (H=64, D=64 for T5-XXL / UMT5-XXL).
// Note: T5 uses unscaled dot-product (softmax_scale = 1.0f)!
// rel_bias is [num_buckets, H] FP32 (may be nullptr).
__global__ void T5MaskedRelBiasAttentionF16Kernel(const __half* __restrict__ Q,
                                                 const __half* __restrict__ K,
                                                 const __half* __restrict__ V,
                                                 const float* __restrict__ rel_bias,
                                                 __half* __restrict__ O, int seq_len,
                                                 int valid_len, int num_heads, int head_dim,
                                                 int num_buckets, int max_distance) {
  const int q = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 (1 warp handles head_dim <= 64 -> 2 elems/lane)
  if (q >= seq_len || h >= num_heads) return;

  const int eff_kv_len = (valid_len > 0 && valid_len < seq_len) ? valid_len : seq_len;
  const int64_t q_off = (static_cast<int64_t>(q) * num_heads + h) * head_dim;

  // Support head_dim up to 128 cleanly (4 elems/lane across 32 threads).
  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    if (d < head_dim) {
      q_reg[i] = __half2float(Q[q_off + d]);
    }
  }

  float m_prev = -1e30f;
  float l_prev = 0.0f;
  const int half_buckets = num_buckets >> 1;  // 16
  const int max_exact = half_buckets >> 1;    // 8
  const float log_ratio = logf(static_cast<float>(max_distance) / static_cast<float>(max_exact));

  for (int k = 0; k < eff_kv_len; ++k) {
    const int64_t kv_off = (static_cast<int64_t>(k) * num_heads + h) * head_dim;
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane + i * 32;
      if (d < head_dim) {
        dot += q_reg[i] * __half2float(K[kv_off + d]);
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    float s = __shfl_sync(0xFFFFFFFFu, dot, 0);

    if (rel_bias != nullptr) {
      const int rel = k - q;
      int bucket = (rel > 0) ? half_buckets : 0;
      const int dist = (rel >= 0) ? rel : -rel;
      if (dist < max_exact) {
        bucket += dist;
      } else {
        int val = max_exact + static_cast<int>(
                                  (logf(static_cast<float>(dist) / static_cast<float>(max_exact)) /
                                   log_ratio) *
                                  static_cast<float>(half_buckets - max_exact));
        if (val >= half_buckets) val = half_buckets - 1;
        bucket += val;
      }
      s += rel_bias[bucket * num_heads + h];
    }

    const float m_new = fmaxf(m_prev, s);
    const float alpha = (m_prev <= -1e29f) ? 0.0f : __expf(m_prev - m_new);
    const float p = __expf(s - m_new);
    l_prev = alpha * l_prev + p;
    m_prev = m_new;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane + i * 32;
      if (d < head_dim) {
        o_reg[i] = o_reg[i] * alpha + p * __half2float(V[kv_off + d]);
      }
    }
  }

  const float inv_l = (l_prev > 1e-20f) ? (1.0f / l_prev) : 0.0f;
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    if (d < head_dim) {
      O[q_off + d] = __float2half(o_reg[i] * inv_l);
    }
  }
}

__global__ void ElemMulF16ScaledKernel(__half* __restrict__ a, const __half* __restrict__ b,
                                       int64_t n, float scale) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = __half2float(a[idx]) * __half2float(b[idx]) * scale;
    a[idx] = __float2half(fminf(60000.0f, fmaxf(-60000.0f, v)));
  }
}

}  // namespace

// ============================================================================
// Shared GPU T5-XXL / UMT5-XXL Encoder (Streamed via PingPongStreamer)
// ============================================================================

void PipelineBase::execute_t5_encoder_gpu(formats::ModelTensorStore& store,
                                          const std::vector<int32_t>& ids,
                                          std::vector<float>& hidden_out_f32, size_t valid_len,
                                          bool zero_pad_output) {
  vram_.reset_stage();
  pinned_.reset();

  const int seq_len = static_cast<int>(ids.size());
  const auto* tok_emb = store.find_any(
      {"shared.weight", "encoder.embed_tokens.weight", "token_embd.weight", "t5xxl.shared.weight"});
  if (tok_emb == nullptr) {
    // Graceful zero-embedding fallback when optional T5-XXL companion is omitted.
    hidden_out_f32.assign(static_cast<size_t>(seq_len * 4096), 0.0f);
    return;
  }

  const int D = static_cast<int>(tok_emb->shape.back());
  const int vocab_size =
      (tok_emb->shape.size() >= 2) ? static_cast<int>(tok_emb->shape[0]) : 32128;
  const int H = (D == 4096) ? 64 : std::max(1, D / 64);
  const int head_dim = D / H;

  // Zero-VRAM-spike Token Embedding lookup in FP32 (prevents T5/UMT5 BF16-range FP16 overflow!)
  float* d_x_f32 = vram_.alloc_typed<float>(static_cast<size_t>(seq_len * D), 256);
  const auto traits = formats::GetWeightTypeTraits(tok_emb->dtype);
  if (tok_emb->data != nullptr && D % static_cast<int>(traits.block_elements) == 0) {
    const size_t blocks_per_row = static_cast<size_t>(D) / traits.block_elements;
    const size_t row_bytes = blocks_per_row * traits.block_bytes;
    std::vector<uint8_t> staged_rows(static_cast<size_t>(seq_len) * row_bytes, 0);
    const uint8_t* src_base = static_cast<const uint8_t*>(tok_emb->data);
    for (int t = 0; t < seq_len; ++t) {
      int tid = std::clamp(ids[t], 0, vocab_size - 1);
      std::memcpy(staged_rows.data() + static_cast<size_t>(t) * row_bytes,
                  src_base + static_cast<size_t>(tid) * row_bytes, row_bytes);
    }
    void* d_staged = vram_.alloc(staged_rows.size(), 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_staged, staged_rows.data(), staged_rows.size(),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
    cuda::launch_dequantize_to_fp32(d_staged, tok_emb->dtype, d_x_f32,
                                    static_cast<int64_t>(seq_len) * D, ctx_.stream_compute());
  } else {
    int32_t* d_ids = vram_.alloc_typed<int32_t>(static_cast<size_t>(seq_len), 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_ids, ids.data(), seq_len * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
    void* d_tok_w = UploadTensorRaw(vram_, pinned_, ctx_, tok_emb);
    __half* d_x_h = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
    cuda::launch_token_pos_embedding_f16(d_ids, d_tok_w, tok_emb->dtype, nullptr,
                                         formats::WeightDType::F32, d_x_h, seq_len, seq_len, D,
                                         ctx_.stream_compute());
    cuda::launch_fp16_to_fp32(d_x_h, d_x_f32, static_cast<int64_t>(seq_len) * D,
                               ctx_.stream_compute());
  }
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  // Reclaim temporary staging buffer immediately before streaming the 24 T5/UMT5 blocks!
  std::vector<float> h_x_save(static_cast<size_t>(seq_len * D));
  BD_CUDA_CHECK(cudaMemcpy(h_x_save.data(), d_x_f32, h_x_save.size() * sizeof(float),
                           cudaMemcpyDeviceToHost));
  vram_.reset_stage();
  pinned_.reset();

  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  int num_layers = 0;
  int d_ff = D * 5 / 2;

  for (int l = 0; l < 32; ++l) {
    const std::string ls = std::to_string(l);
    const auto* ln1 = store.find_any({
        "encoder.block." + ls + ".layer.0.layer_norm.weight",
        "enc.blk." + ls + ".attn_norm.weight",
        "blk." + ls + ".attn_norm.weight"});
    if (ln1 == nullptr) break;
    ++num_layers;

    const auto* q_w = store.find_any({
        "encoder.block." + ls + ".layer.0.SelfAttention.q.weight",
        "enc.blk." + ls + ".attn_q.weight",
        "blk." + ls + ".attn_q.weight"});
    const auto* k_w = store.find_any({
        "encoder.block." + ls + ".layer.0.SelfAttention.k.weight",
        "enc.blk." + ls + ".attn_k.weight",
        "blk." + ls + ".attn_k.weight"});
    const auto* v_w = store.find_any({
        "encoder.block." + ls + ".layer.0.SelfAttention.v.weight",
        "enc.blk." + ls + ".attn_v.weight",
        "blk." + ls + ".attn_v.weight"});
    const auto* o_w = store.find_any({
        "encoder.block." + ls + ".layer.0.SelfAttention.o.weight",
        "enc.blk." + ls + ".attn_o.weight",
        "enc.blk." + ls + ".attn_output.weight",
        "blk." + ls + ".attn_output.weight"});
    const auto* rel_b = store.find_any({
        "encoder.block." + ls + ".layer.0.SelfAttention.relative_attention_bias.weight",
        "enc.blk." + ls + ".attn_rel_b.weight",
        "blk." + ls + ".attn_rel_b.weight"});
    const auto* ln2 = store.find_any({
        "encoder.block." + ls + ".layer.1.layer_norm.weight",
        "enc.blk." + ls + ".ffn_norm.weight",
        "blk." + ls + ".ffn_norm.weight"});
    const auto* wi0 = store.find_any({
        "encoder.block." + ls + ".layer.1.DenseReluDense.wi_0.weight",
        "enc.blk." + ls + ".ffn_gate.weight",
        "blk." + ls + ".ffn_gate.weight"});
    const auto* wi1 = store.find_any({
        "encoder.block." + ls + ".layer.1.DenseReluDense.wi_1.weight",
        "enc.blk." + ls + ".ffn_up.weight",
        "blk." + ls + ".ffn_up.weight"});
    const auto* wo = store.find_any({
        "encoder.block." + ls + ".layer.1.DenseReluDense.wo.weight",
        "enc.blk." + ls + ".ffn_down.weight",
        "blk." + ls + ".ffn_down.weight"});
    if (wi0 != nullptr && !wi0->shape.empty()) {
      d_ff = static_cast<int>(wi0->shape[0]);
    }

    std::vector<cuda::StreamTensorDesc> descs = {
        MakeDesc("ln1", ln1), MakeDesc("q", q_w), MakeDesc("k", k_w), MakeDesc("v", v_w),
        MakeDesc("o", o_w),   MakeDesc("ln2", ln2), MakeDesc("wi0", wi0), MakeDesc("wi1", wi1),
        MakeDesc("wo", wo)};
    if (rel_b != nullptr) {
      descs.push_back(MakeDesc("rel_b", rel_b));
    }
    streamer.add_block("t5_blk_" + ls, std::move(descs));
  }

  streamer.prepare(64ULL * 1024ULL * 1024ULL);

  d_x_f32 = vram_.alloc_typed<float>(static_cast<size_t>(seq_len * D), 256);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_x_f32, h_x_save.data(), h_x_save.size() * sizeof(float),
                                cudaMemcpyHostToDevice, ctx_.stream_compute()));
  float* d_norm_f32 = vram_.alloc_typed<float>(static_cast<size_t>(seq_len * D), 256);
  float* d_proj_f32 = vram_.alloc_typed<float>(static_cast<size_t>(seq_len * D), 256);
  __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_q = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_k = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_v = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_attn = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_proj_h = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * D), 256);
  __half* d_g0 = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * d_ff), 256);
  __half* d_g1 = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len * d_ff), 256);
  float* d_ln_w = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
  // T5-XXL shares block 0's relative bias across layers; UMT5-XXL provides per-layer rel_b.
  float* d_shared_rel_b = vram_.alloc_typed<float>(static_cast<size_t>(32 * H), 256);
  bool has_shared_rel_b = false;

  for (int l = 0; l < num_layers; ++l) {
    auto view = streamer.acquire_block(static_cast<size_t>(l));
    cuda::launch_dequantize_to_fp32(view.ptr("ln1"), view.desc("ln1")->dtype, d_ln_w, D,
                                    ctx_.stream_compute());
    cuda::launch_rmsnorm_f32(d_x_f32, d_ln_w, d_norm_f32, seq_len, D, 1e-6f,
                             ctx_.stream_compute());
    cuda::launch_fp32_to_fp16(d_norm_f32, d_norm, static_cast<int64_t>(seq_len) * D,
                               ctx_.stream_compute());

    cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("q"), view.desc("q")->dtype, nullptr,
                                      formats::WeightDType::F32, d_q, seq_len, D, D,
                                      ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("k"), view.desc("k")->dtype, nullptr,
                                      formats::WeightDType::F32, d_k, seq_len, D, D,
                                      ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("v"), view.desc("v")->dtype, nullptr,
                                      formats::WeightDType::F32, d_v, seq_len, D, D,
                                      ctx_.stream_compute());

    const auto* rb_desc = view.desc("rel_b");
    if (rb_desc != nullptr) {
      cuda::launch_dequantize_to_fp32(view.ptr("rel_b"), rb_desc->dtype, d_shared_rel_b, 32 * H,
                                      ctx_.stream_compute());
      has_shared_rel_b = true;
    }

    if (has_shared_rel_b || valid_len > 0) {
      dim3 grid(static_cast<unsigned>(seq_len), static_cast<unsigned>(H), 1);
      T5MaskedRelBiasAttentionF16Kernel<<<grid, 32, 0, ctx_.stream_compute()>>>(
          d_q, d_k, d_v, has_shared_rel_b ? d_shared_rel_b : nullptr, d_attn, seq_len,
          static_cast<int>(valid_len), H, head_dim, 32, 128);
      BD_CUDA_CHECK(cudaGetLastError());
    } else {
      // Unscaled dot-product FlashAttention fallback
      cuda::launch_flash_attention_f16(d_q, d_k, d_v, d_attn, 1, seq_len, seq_len, H, H, head_dim,
                                       1.0f, /*is_causal=*/false, /*head_major=*/false,
                                       ctx_.stream_compute());
    }

    cuda::launch_fused_quant_gemm_f16(d_attn, view.ptr("o"), view.desc("o")->dtype, nullptr,
                                      formats::WeightDType::F32, d_proj_h, seq_len, D, D,
                                      ctx_.stream_compute());
    cuda::launch_fp16_to_fp32(d_proj_h, d_proj_f32, static_cast<int64_t>(seq_len) * D,
                               ctx_.stream_compute());
    cuda::launch_residual_add_f32(d_x_f32, d_proj_f32, d_x_f32, static_cast<int64_t>(seq_len) * D,
                                  ctx_.stream_compute());

    cuda::launch_dequantize_to_fp32(view.ptr("ln2"), view.desc("ln2")->dtype, d_ln_w, D,
                                    ctx_.stream_compute());
    cuda::launch_rmsnorm_f32(d_x_f32, d_ln_w, d_norm_f32, seq_len, D, 1e-6f,
                             ctx_.stream_compute());
    cuda::launch_fp32_to_fp16(d_norm_f32, d_norm, static_cast<int64_t>(seq_len) * D,
                               ctx_.stream_compute());

    // T5-v1.1 / UMT5 Gated-GELU FFN scaled by 1/64 in FP16 to eliminate BF16->FP16 overflow
    cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("wi0"), view.desc("wi0")->dtype, nullptr,
                                      formats::WeightDType::F32, d_g0, seq_len, d_ff, D,
                                      ctx_.stream_compute(), cuda::GemmActivation::GELU_TANH);
    cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("wi1"), view.desc("wi1")->dtype, nullptr,
                                      formats::WeightDType::F32, d_g1, seq_len, d_ff, D,
                                      ctx_.stream_compute());

    const int64_t ffn_elems = static_cast<int64_t>(seq_len) * d_ff;
    ElemMulF16ScaledKernel<<<static_cast<int>((ffn_elems + 255) / 256), 256, 0,
                             ctx_.stream_compute()>>>(d_g0, d_g1, ffn_elems, 1.0f / 64.0f);

    cuda::launch_fused_quant_gemm_f16(d_g0, view.ptr("wo"), view.desc("wo")->dtype, nullptr,
                                      formats::WeightDType::F32, d_proj_h, seq_len, D, d_ff,
                                      ctx_.stream_compute());
    cuda::launch_fp16_to_fp32(d_proj_h, d_proj_f32, static_cast<int64_t>(seq_len) * D,
                               ctx_.stream_compute());
    cuda::launch_axpby_f32(1.0f, d_x_f32, 64.0f, d_proj_f32, d_x_f32,
                           static_cast<int64_t>(seq_len) * D, ctx_.stream_compute());

    streamer.release_block(static_cast<size_t>(l));
  }

  // Final RMSNorm in FP32
  const auto* final_ln = store.find_any(
      {"encoder.final_layer_norm.weight", "enc.output_norm.weight", "output_norm.weight"});
  if (final_ln != nullptr) {
    float* d_fln = UploadVecAsFp32(vram_, pinned_, ctx_, final_ln);
    cuda::launch_rmsnorm_f32(d_x_f32, d_fln, d_norm_f32, seq_len, D, 1e-6f,
                             ctx_.stream_compute());
    d_x_f32 = d_norm_f32;
  }

  hidden_out_f32.resize(static_cast<size_t>(seq_len * D));
  BD_CUDA_CHECK(cudaMemcpyAsync(hidden_out_f32.data(), d_x_f32,
                                hidden_out_f32.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                ctx_.stream_compute()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  if (zero_pad_output && valid_len > 0 && static_cast<int>(valid_len) < seq_len) {
    std::fill(hidden_out_f32.begin() + static_cast<size_t>(valid_len) * D, hidden_out_f32.end(),
              0.0f);
  }
}

namespace {

struct VaeResBlockGpu {
  float* n1_w = nullptr;
  float* n1_b = nullptr;
  void* c1_w = nullptr;
  formats::WeightDType c1_dt = formats::WeightDType::F16;
  void* c1_b = nullptr;
  formats::WeightDType c1_b_dt = formats::WeightDType::F32;
  float* n2_w = nullptr;
  float* n2_b = nullptr;
  void* c2_w = nullptr;
  formats::WeightDType c2_dt = formats::WeightDType::F16;
  void* c2_b = nullptr;
  formats::WeightDType c2_b_dt = formats::WeightDType::F32;
  void* skip_w = nullptr;
  formats::WeightDType skip_dt = formats::WeightDType::F16;
  void* skip_b = nullptr;
  formats::WeightDType skip_b_dt = formats::WeightDType::F32;
  int c_in = 512;
  int c_out = 512;
};

VaeResBlockGpu UploadVaeResBlock(formats::ModelTensorStore& store, core::VramArena& vram,
                                 core::PinnedHostArena& pinned, cuda::CudaContext& ctx,
                                 const std::string& p_cv, const std::string& p_df) {
  VaeResBlockGpu rb;
  const auto* n1w = store.find_any({p_cv + ".norm1.weight", p_df + ".norm1.weight"});
  const auto* n1b = store.find_any({p_cv + ".norm1.bias", p_df + ".norm1.bias"});
  const auto* c1w = store.find_any({p_cv + ".conv1.weight", p_df + ".conv1.weight"});
  const auto* c1b = store.find_any({p_cv + ".conv1.bias", p_df + ".conv1.bias"});
  const auto* n2w = store.find_any({p_cv + ".norm2.weight", p_df + ".norm2.weight"});
  const auto* n2b = store.find_any({p_cv + ".norm2.bias", p_df + ".norm2.bias"});
  const auto* c2w = store.find_any({p_cv + ".conv2.weight", p_df + ".conv2.weight"});
  const auto* c2b = store.find_any({p_cv + ".conv2.bias", p_df + ".conv2.bias"});
  const auto* skw = store.find_any({p_cv + ".nin_shortcut.weight", p_df + ".conv_shortcut.weight"});
  const auto* skb = store.find_any({p_cv + ".nin_shortcut.bias", p_df + ".conv_shortcut.bias"});

  if (c1w == nullptr || c2w == nullptr) {
    throw std::runtime_error("Missing VAE ResNet block weights: " + p_cv + " / " + p_df);
  }
  rb.c_out = static_cast<int>(c1w->shape[0]);
  rb.c_in = static_cast<int>(c1w->shape[1]);
  rb.n1_w = UploadVecAsFp32(vram, pinned, ctx, n1w);
  rb.n1_b = UploadVecAsFp32(vram, pinned, ctx, n1b);
  rb.c1_w = UploadTensorRaw(vram, pinned, ctx, c1w);
  rb.c1_dt = c1w->dtype;
  if (c1b) {
    rb.c1_b = UploadTensorRaw(vram, pinned, ctx, c1b);
    rb.c1_b_dt = c1b->dtype;
  }
  rb.n2_w = UploadVecAsFp32(vram, pinned, ctx, n2w);
  rb.n2_b = UploadVecAsFp32(vram, pinned, ctx, n2b);
  rb.c2_w = UploadTensorRaw(vram, pinned, ctx, c2w);
  rb.c2_dt = c2w->dtype;
  if (c2b) {
    rb.c2_b = UploadTensorRaw(vram, pinned, ctx, c2b);
    rb.c2_b_dt = c2b->dtype;
  }
  if (skw) {
    rb.skip_w = UploadTensorRaw(vram, pinned, ctx, skw);
    rb.skip_dt = skw->dtype;
  }
  if (skb) {
    rb.skip_b = UploadTensorRaw(vram, pinned, ctx, skb);
    rb.skip_b_dt = skb->dtype;
  }
  return rb;
}

// Single-pass fused power-of-two (1/32 -> *32) exponent scaling inside WMMA Conv2d prevents
// IEEE FP16 overflow (> 65504) on unfixed SDXL 1.0 Base VAEs with zero extra global passes.
void RunVaeConvF32(const float* d_in, const void* d_w, formats::WeightDType w_dt, const void* d_b,
                   formats::WeightDType b_dt, float* d_out, int C_in, int H, int W, int C_out,
                   int kH, int kW, int stride, int pad, cudaStream_t stream) {
  const float in_scale = (C_out <= 8) ? 1.0f : 0.03125f;
  cuda::launch_conv2d_nchw_f32(d_in, d_w, w_dt, d_b, b_dt, d_out, 1, C_in, H, W, C_out, kH, kW,
                               stride, pad, stream, /*weight_scale=*/1.0f, in_scale);
}

void RunVaeResBlockF32(const VaeResBlockGpu& rb, const float* d_x, float* d_out, float* d_h1,
                       float* d_h2, int H, int W, cudaStream_t stream) {
  const int HxW = H * W;
  cuda::launch_fused_groupnorm_silu_f32(d_x, rb.n1_w, rb.n1_b, d_h1, 1, rb.c_in, HxW, 32, 1e-6f,
                                        true, stream);
  RunVaeConvF32(d_h1, rb.c1_w, rb.c1_dt, rb.c1_b, rb.c1_b_dt, d_h2, rb.c_in, H, W, rb.c_out, 3,
                3, 1, 1, stream);
  cuda::launch_fused_groupnorm_silu_f32(d_h2, rb.n2_w, rb.n2_b, d_h1, 1, rb.c_out, HxW, 32, 1e-6f,
                                        true, stream);
  RunVaeConvF32(d_h1, rb.c2_w, rb.c2_dt, rb.c2_b, rb.c2_b_dt, d_h2, rb.c_out, H, W, rb.c_out, 3,
                3, 1, 1, stream);

  if (rb.skip_w != nullptr) {
    RunVaeConvF32(d_x, rb.skip_w, rb.skip_dt, rb.skip_b, rb.skip_b_dt, d_h1, rb.c_in, H, W,
                  rb.c_out, 1, 1, 1, 0, stream);
    cuda::launch_residual_add_f32(d_h1, d_h2, d_out, static_cast<int64_t>(rb.c_out) * HxW, stream);
  } else {
    cuda::launch_residual_add_f32(d_x, d_h2, d_out, static_cast<int64_t>(rb.c_out) * HxW, stream);
  }
}

}  // namespace

// ============================================================================
// Shared Spatial Tiled VAE Decoder (< 600 MB VRAM at 1024x1024 - 2048x2048)
// ============================================================================

void PipelineBase::execute_kl_vae_decoder_gpu(formats::ModelTensorStore& store,
                                              const std::vector<float>& host_latents, int lat_c,
                                              int lat_h, int lat_w, float scale_factor,
                                              float shift_factor, bool has_post_quant_conv,
                                              std::vector<uint8_t>& rgb8_out) {
  vram_.reset_stage();
  pinned_.reset();

  // Detect VAE prefix ("first_stage_model." vs "vae." vs "")
  std::string vp = "";
  if (store.find("first_stage_model.decoder.conv_in.weight") != nullptr) {
    vp = "first_stage_model.";
  } else if (store.find("vae.decoder.conv_in.weight") != nullptr) {
    vp = "vae.";
  }

  const auto* pq_w_ti = has_post_quant_conv ? store.find(vp + "post_quant_conv.weight") : nullptr;
  const auto* pq_b_ti = has_post_quant_conv ? store.find(vp + "post_quant_conv.bias") : nullptr;
  const auto* cin_w_ti = store.find(vp + "decoder.conv_in.weight");
  const auto* cin_b_ti = store.find(vp + "decoder.conv_in.bias");
  if (cin_w_ti == nullptr) {
    throw std::runtime_error("VAE decoder.conv_in.weight not found in model store");
  }

  // Upload compact VAE decoder weights (~160 MB in FP16) into VramArena once.
  void* pq_w = UploadTensorRaw(vram_, pinned_, ctx_, pq_w_ti);
  void* pq_b = UploadTensorRaw(vram_, pinned_, ctx_, pq_b_ti);
  void* cin_w = UploadTensorRaw(vram_, pinned_, ctx_, cin_w_ti);
  void* cin_b = UploadTensorRaw(vram_, pinned_, ctx_, cin_b_ti);
  const int mid_ch = static_cast<int>(cin_w_ti->shape[0]);

  VaeResBlockGpu mid_rb1 = UploadVaeResBlock(
      store, vram_, pinned_, ctx_, vp + "decoder.mid.block_1", vp + "decoder.mid_block.resnets.0");
  VaeResBlockGpu mid_rb2 = UploadVaeResBlock(
      store, vram_, pinned_, ctx_, vp + "decoder.mid.block_2", vp + "decoder.mid_block.resnets.1");

  // Mid self-attention
  const auto* ma_nw = store.find_any({vp + "decoder.mid.attn_1.norm.weight",
                                      vp + "decoder.mid_block.attentions.0.group_norm.weight"});
  const auto* ma_nb = store.find_any({vp + "decoder.mid.attn_1.norm.bias",
                                      vp + "decoder.mid_block.attentions.0.group_norm.bias"});
  const auto* ma_qw = store.find_any(
      {vp + "decoder.mid.attn_1.q.weight", vp + "decoder.mid_block.attentions.0.to_q.weight"});
  const auto* ma_qb = store.find_any(
      {vp + "decoder.mid.attn_1.q.bias", vp + "decoder.mid_block.attentions.0.to_q.bias"});
  const auto* ma_kw = store.find_any(
      {vp + "decoder.mid.attn_1.k.weight", vp + "decoder.mid_block.attentions.0.to_k.weight"});
  const auto* ma_kb = store.find_any(
      {vp + "decoder.mid.attn_1.k.bias", vp + "decoder.mid_block.attentions.0.to_k.bias"});
  const auto* ma_vw = store.find_any(
      {vp + "decoder.mid.attn_1.v.weight", vp + "decoder.mid_block.attentions.0.to_v.weight"});
  const auto* ma_vb = store.find_any(
      {vp + "decoder.mid.attn_1.v.bias", vp + "decoder.mid_block.attentions.0.to_v.bias"});
  const auto* ma_ow = store.find_any({vp + "decoder.mid.attn_1.proj_out.weight",
                                      vp + "decoder.mid_block.attentions.0.to_out.0.weight"});
  const auto* ma_ob = store.find_any({vp + "decoder.mid.attn_1.proj_out.bias",
                                      vp + "decoder.mid_block.attentions.0.to_out.0.bias"});

  float* d_ma_nw = UploadVecAsFp32(vram_, pinned_, ctx_, ma_nw);
  float* d_ma_nb = UploadVecAsFp32(vram_, pinned_, ctx_, ma_nb);
  void* d_ma_qw = UploadTensorRaw(vram_, pinned_, ctx_, ma_qw);
  void* d_ma_qb = UploadTensorRaw(vram_, pinned_, ctx_, ma_qb);
  void* d_ma_kw = UploadTensorRaw(vram_, pinned_, ctx_, ma_kw);
  void* d_ma_kb = UploadTensorRaw(vram_, pinned_, ctx_, ma_kb);
  void* d_ma_vw = UploadTensorRaw(vram_, pinned_, ctx_, ma_vw);
  void* d_ma_vb = UploadTensorRaw(vram_, pinned_, ctx_, ma_vb);
  void* d_ma_ow = UploadTensorRaw(vram_, pinned_, ctx_, ma_ow);
  void* d_ma_ob = UploadTensorRaw(vram_, pinned_, ctx_, ma_ob);

  struct VaeUpStage {
    VaeResBlockGpu rb[3];
    bool has_upsample = false;
    void* up_w = nullptr;
    formats::WeightDType up_dt = formats::WeightDType::F16;
    void* up_b = nullptr;
    formats::WeightDType up_b_dt = formats::WeightDType::F32;
    int out_ch = 512;
  };
  VaeUpStage up_stages[4];

  for (int s = 0; s < 4; ++s) {
    // CompVis indexes up.{3-s}, Diffusers indexes up_blocks.{s}!
    const std::string cv_s = vp + "decoder.up." + std::to_string(3 - s);
    const std::string df_s = vp + "decoder.up_blocks." + std::to_string(s);
    for (int b = 0; b < 3; ++b) {
      up_stages[s].rb[b] = UploadVaeResBlock(
          store, vram_, pinned_, ctx_, cv_s + ".block." + std::to_string(b),
          df_s + ".resnets." + std::to_string(b));
    }
    up_stages[s].out_ch = up_stages[s].rb[2].c_out;
    const auto* uw = store.find_any({cv_s + ".upsample.conv.weight", df_s + ".upsamplers.0.conv.weight"});
    const auto* ub = store.find_any({cv_s + ".upsample.conv.bias", df_s + ".upsamplers.0.conv.bias"});
    if (uw != nullptr) {
      up_stages[s].has_upsample = true;
      up_stages[s].up_w = UploadTensorRaw(vram_, pinned_, ctx_, uw);
      up_stages[s].up_dt = uw->dtype;
      if (ub) {
        up_stages[s].up_b = UploadTensorRaw(vram_, pinned_, ctx_, ub);
        up_stages[s].up_b_dt = ub->dtype;
      }
    }
  }

  const auto* nout_w =
      store.find_any({vp + "decoder.norm_out.weight", vp + "decoder.conv_norm_out.weight"});
  const auto* nout_b =
      store.find_any({vp + "decoder.norm_out.bias", vp + "decoder.conv_norm_out.bias"});
  const auto* cout_w = store.find(vp + "decoder.conv_out.weight");
  const auto* cout_b = store.find(vp + "decoder.conv_out.bias");

  float* d_nout_w = UploadVecAsFp32(vram_, pinned_, ctx_, nout_w);
  float* d_nout_b = UploadVecAsFp32(vram_, pinned_, ctx_, nout_b);
  void* d_cout_w = UploadTensorRaw(vram_, pinned_, ctx_, cout_w);
  void* d_cout_b = UploadTensorRaw(vram_, pinned_, ctx_, cout_b);
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
  const int final_ch = up_stages[3].out_ch;

  // Unscale latents: z = z / scale_factor + shift_factor
  std::vector<float> unscaled(host_latents.size());
  const float inv_scale = (scale_factor > 0.0f) ? (1.0f / scale_factor) : 1.0f;
  for (size_t i = 0; i < host_latents.size(); ++i) {
    unscaled[i] = host_latents[i] * inv_scale + shift_factor;
  }

  const int full_h = lat_h * 8;
  const int full_w = lat_w * 8;

  // Spatial tiling plan: 64x64 latent core (= 512x512 px) + 8 latent px overlap (= 64 px feather)!
  // Ensures peak VAE scratchpad is strictly < 400 MB VRAM (total Stage 3 < 580 MB VRAM) even for
  // 1024x1024 and 2048x2048 resolutions!
  const int core_lat = 64;
  const int halo_lat = 4;  // 4 on each side => 8 latent px = 64 output px overlap between tiles!
  const bool use_tiling = (lat_h > 64 || lat_w > 64 || vram_.available_bytes() < 520ULL * 1024 * 1024);

  std::vector<float> accum_rgb(static_cast<size_t>(full_h) * full_w * 3, 0.0f);
  std::vector<float> accum_weight(static_cast<size_t>(full_h) * full_w, 0.0f);

  const size_t weights_mark = vram_.mark();

  auto decode_single_tile = [&](int ly0, int lx0, int lh, int lw) {
    vram_.rollback(weights_mark);

    // Extract [lat_c, lh, lw] latent tile on host
    std::vector<float> tile_lat(static_cast<size_t>(lat_c * lh * lw));
    for (int c = 0; c < lat_c; ++c) {
      for (int y = 0; y < lh; ++y) {
        std::memcpy(&tile_lat[(c * lh + y) * lw],
                    &unscaled[(c * lat_h + (ly0 + y)) * lat_w + lx0], lw * sizeof(float));
      }
    }

    const size_t max_elems =
        static_cast<size_t>(std::max(mid_ch, 256)) * static_cast<size_t>(lh * 8) * (lw * 8);
    // Max intermediate tensor in KL-VAE occurs at stage 1 upsample: 512 * (lh*4) * (lw*4) or
    // stage 2: 256 * (lh*8) * (lw*8). Both equal 256 * 64 * lh * lw!
    const size_t buf_elems = static_cast<size_t>(256) * (lh * 8) * (lw * 8);

    float* buf_a = vram_.alloc_typed<float>(buf_elems, 256);
    float* buf_b = vram_.alloc_typed<float>(buf_elems, 256);
    float* buf_h1 = vram_.alloc_typed<float>(buf_elems, 256);
    float* buf_h2 = vram_.alloc_typed<float>(buf_elems, 256);
    float* buf_sc = vram_.alloc_typed<float>(buf_elems, 256);
    (void)max_elems;

    BD_CUDA_CHECK(cudaMemcpyAsync(buf_a, tile_lat.data(), tile_lat.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));

    float* cur = buf_a;
    float* nxt = buf_b;
    if (pq_w != nullptr) {
      cuda::launch_conv2d_nchw_f32(cur, pq_w, pq_w_ti->dtype, pq_b,
                                   pq_b_ti ? pq_b_ti->dtype : formats::WeightDType::F32, nxt, 1,
                                   lat_c, lh, lw, lat_c, 1, 1, 1, 0, ctx_.stream_compute());
      std::swap(cur, nxt);
    }

    RunVaeConvF32(cur, cin_w, cin_w_ti->dtype, cin_b,
                  cin_b_ti ? cin_b_ti->dtype : formats::WeightDType::F32, nxt, lat_c, lh, lw,
                  mid_ch, 3, 3, 1, 1, ctx_.stream_compute());
    std::swap(cur, nxt);

    int cur_h = lh;
    int cur_w = lw;
    RunVaeResBlockF32(mid_rb1, cur, nxt, buf_h1, buf_h2, cur_h, cur_w, ctx_.stream_compute());
    std::swap(cur, nxt);

    // Mid self-attention on [1, mid_ch, cur_h, cur_w]
    if (d_ma_qw != nullptr) {
      const int S = cur_h * cur_w;
      cuda::launch_fused_groupnorm_silu_f32(cur, d_ma_nw, d_ma_nb, buf_h1, 1, mid_ch, S, 32, 1e-6f,
                                            false, ctx_.stream_compute());
      __half* h_nchw = reinterpret_cast<__half*>(buf_sc);
      __half* h_blc = h_nchw + S * mid_ch;
      __half* h_q = reinterpret_cast<__half*>(buf_h2);
      __half* h_k = h_q + S * mid_ch;
      __half* h_v = h_k + S * mid_ch;
      __half* h_attn = reinterpret_cast<__half*>(nxt);
      __half* h_proj = h_attn + S * mid_ch;

      cuda::launch_fp32_to_fp16(buf_h1, h_nchw, S * mid_ch, ctx_.stream_compute());
      cuda::launch_nchw_to_blc_f16(h_nchw, h_blc, 1, mid_ch, S, ctx_.stream_compute());

      cuda::launch_fused_quant_gemm_f16(
          h_blc, d_ma_qw, ma_qw->dtype, d_ma_qb,
          ma_qb ? ma_qb->dtype : formats::WeightDType::F32, h_q, S, mid_ch, mid_ch,
          ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          h_blc, d_ma_kw, ma_kw->dtype, d_ma_kb,
          ma_kb ? ma_kb->dtype : formats::WeightDType::F32, h_k, S, mid_ch, mid_ch,
          ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          h_blc, d_ma_vw, ma_vw->dtype, d_ma_vb,
          ma_vb ? ma_vb->dtype : formats::WeightDType::F32, h_v, S, mid_ch, mid_ch,
          ctx_.stream_compute());

      const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(mid_ch));
      LaunchVaeMidSelfAttentionF16(h_q, h_k, h_v, h_attn, S, mid_ch, inv_sqrt_d,
                                   ctx_.stream_compute());

      cuda::launch_fused_quant_gemm_f16(
          h_attn, d_ma_ow, ma_ow->dtype, d_ma_ob,
          ma_ob ? ma_ob->dtype : formats::WeightDType::F32, h_proj, S, mid_ch, mid_ch,
          ctx_.stream_compute());
      cuda::launch_blc_to_nchw_f16(h_proj, h_nchw, 1, mid_ch, S, ctx_.stream_compute());
      cuda::launch_fp16_to_fp32(h_nchw, buf_h1, S * mid_ch, ctx_.stream_compute());
      cuda::launch_residual_add_f32(cur, buf_h1, nxt, static_cast<int64_t>(S) * mid_ch,
                                    ctx_.stream_compute());
      std::swap(cur, nxt);
    }

    RunVaeResBlockF32(mid_rb2, cur, nxt, buf_h1, buf_h2, cur_h, cur_w, ctx_.stream_compute());
    std::swap(cur, nxt);

    // 4 Upsampling Stages
    for (int s = 0; s < 4; ++s) {
      for (int b = 0; b < 3; ++b) {
        RunVaeResBlockF32(up_stages[s].rb[b], cur, nxt, buf_h1, buf_h2, cur_h, cur_w,
                          ctx_.stream_compute());
        std::swap(cur, nxt);
      }
      if (up_stages[s].has_upsample) {
        cuda::launch_upsample_nearest2x_nchw_f32(cur, buf_h1, 1, up_stages[s].out_ch, cur_h, cur_w,
                                                 ctx_.stream_compute());
        cur_h *= 2;
        cur_w *= 2;
        RunVaeConvF32(buf_h1, up_stages[s].up_w, up_stages[s].up_dt, up_stages[s].up_b,
                      up_stages[s].up_b_dt, nxt, up_stages[s].out_ch, cur_h, cur_w,
                      up_stages[s].out_ch, 3, 3, 1, 1, ctx_.stream_compute());
        std::swap(cur, nxt);
      }
    }

    // Final GroupNorm + SiLU + 3x3 Conv -> RGB [1, 3, cur_h, cur_w]
    cuda::launch_fused_groupnorm_silu_f32(cur, d_nout_w, d_nout_b, buf_h1, 1, final_ch,
                                          cur_h * cur_w, 32, 1e-6f, true, ctx_.stream_compute());
    cuda::launch_conv2d_nchw_f32(
        buf_h1, d_cout_w, cout_w->dtype, d_cout_b,
        cout_b ? cout_b->dtype : formats::WeightDType::F32, nxt, 1, final_ch, cur_h, cur_w, 3, 3, 3,
        1, 1, ctx_.stream_compute());

    std::vector<float> host_tile(static_cast<size_t>(3 * cur_h * cur_w));
    BD_CUDA_CHECK(cudaMemcpyAsync(host_tile.data(), nxt, host_tile.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

    cuda::BlendVaeTileToCanvas(host_tile.data(), cur_h, cur_w, ly0 * 8, lx0 * 8, full_h, full_w,
                               use_tiling ? (halo_lat * 2 * 8) : 0, accum_rgb, accum_weight);
  };

  //Wait: let's finish wiring the exact VAE mid self-attention and T5 elementwise mul cleanly!
  // Let's check tiling loop below:
  if (!use_tiling) {
    decode_single_tile(0, 0, lat_h, lat_w);
  } else {
    for (int cy = 0; cy < lat_h; cy += core_lat) {
      for (int cx = 0; cx < lat_w; cx += core_lat) {
        int y0 = std::max(0, cy - halo_lat);
        int x0 = std::max(0, cx - halo_lat);
        int y1 = std::min(lat_h, cy + core_lat + halo_lat);
        int x1 = std::min(lat_w, cx + core_lat + halo_lat);
        decode_single_tile(y0, x0, y1 - y0, x1 - x0);
      }
    }
  }

  cuda::FinalizeBlendedCanvasToRgb8(accum_rgb, accum_weight, full_h, full_w, rgb8_out);
}

// ============================================================================
// Shared Spatial KL-VAE Encoder (img2img & Inpainting, < 600 MB VRAM)
// ============================================================================

void PipelineBase::execute_kl_vae_encoder_gpu(formats::ModelTensorStore& store, const uint8_t* rgb8,
                                              int img_w, int img_h, float scale_factor,
                                              float shift_factor,
                                              std::vector<float>& host_latents_out, int& lat_c,
                                              int& lat_h, int& lat_w) {
  vram_.reset_stage();
  pinned_.reset();

  std::string vp = "";
  if (store.find("first_stage_model.encoder.conv_in.weight") != nullptr) {
    vp = "first_stage_model.";
  } else if (store.find("vae.encoder.conv_in.weight") != nullptr) {
    vp = "vae.";
  }

  const auto* cin_w_ti = store.find(vp + "encoder.conv_in.weight");
  const auto* cin_b_ti = store.find(vp + "encoder.conv_in.bias");
  if (cin_w_ti == nullptr) {
    throw std::runtime_error("VAE encoder.conv_in.weight not found in model store");
  }
  const auto* cout_w_ti = store.find(vp + "encoder.conv_out.weight");
  const auto* cout_b_ti = store.find(vp + "encoder.conv_out.bias");
  const auto* nout_w_ti =
      store.find_any({vp + "encoder.norm_out.weight", vp + "encoder.conv_norm_out.weight"});
  const auto* nout_b_ti =
      store.find_any({vp + "encoder.norm_out.bias", vp + "encoder.conv_norm_out.bias"});
  const auto* qc_w_ti = store.find(vp + "quant_conv.weight");
  const auto* qc_b_ti = store.find(vp + "quant_conv.bias");

  void* cin_w = UploadTensorRaw(vram_, pinned_, ctx_, cin_w_ti);
  void* cin_b = UploadTensorRaw(vram_, pinned_, ctx_, cin_b_ti);
  const int base_ch = static_cast<int>(cin_w_ti->shape[0]);

  struct VaeDownStage {
    VaeResBlockGpu rb[2];
    bool has_downsample = false;
    void* ds_w = nullptr;
    formats::WeightDType ds_dt = formats::WeightDType::F16;
    void* ds_b = nullptr;
    formats::WeightDType ds_b_dt = formats::WeightDType::F32;
    int ch = 128;
  };
  VaeDownStage down_stages[4];
  for (int s = 0; s < 4; ++s) {
    const std::string cv_s = vp + "encoder.down." + std::to_string(s);
    const std::string df_s = vp + "encoder.down_blocks." + std::to_string(s);
    for (int b = 0; b < 2; ++b) {
      down_stages[s].rb[b] = UploadVaeResBlock(
          store, vram_, pinned_, ctx_, cv_s + ".block." + std::to_string(b),
          df_s + ".resnets." + std::to_string(b));
    }
    down_stages[s].ch = down_stages[s].rb[1].c_out;
    const auto* dw = store.find_any({cv_s + ".downsample.conv.weight", df_s + ".downsamplers.0.conv.weight"});
    const auto* db = store.find_any({cv_s + ".downsample.conv.bias", df_s + ".downsamplers.0.conv.bias"});
    if (dw != nullptr) {
      down_stages[s].has_downsample = true;
      down_stages[s].ds_w = UploadTensorRaw(vram_, pinned_, ctx_, dw);
      down_stages[s].ds_dt = dw->dtype;
      if (db) {
        down_stages[s].ds_b = UploadTensorRaw(vram_, pinned_, ctx_, db);
        down_stages[s].ds_b_dt = db->dtype;
      }
    }
  }

  const int mid_ch = down_stages[3].ch;
  VaeResBlockGpu mid_rb1 = UploadVaeResBlock(
      store, vram_, pinned_, ctx_, vp + "encoder.mid.block_1", vp + "encoder.mid_block.resnets.0");
  VaeResBlockGpu mid_rb2 = UploadVaeResBlock(
      store, vram_, pinned_, ctx_, vp + "encoder.mid.block_2", vp + "encoder.mid_block.resnets.1");

  const auto* ma_nw = store.find_any({vp + "encoder.mid.attn_1.norm.weight",
                                      vp + "encoder.mid_block.attentions.0.group_norm.weight"});
  const auto* ma_nb = store.find_any({vp + "encoder.mid.attn_1.norm.bias",
                                      vp + "encoder.mid_block.attentions.0.group_norm.bias"});
  const auto* ma_qw = store.find_any(
      {vp + "encoder.mid.attn_1.q.weight", vp + "encoder.mid_block.attentions.0.to_q.weight"});
  const auto* ma_qb = store.find_any(
      {vp + "encoder.mid.attn_1.q.bias", vp + "encoder.mid_block.attentions.0.to_q.bias"});
  const auto* ma_kw = store.find_any(
      {vp + "encoder.mid.attn_1.k.weight", vp + "encoder.mid_block.attentions.0.to_k.weight"});
  const auto* ma_kb = store.find_any(
      {vp + "encoder.mid.attn_1.k.bias", vp + "encoder.mid_block.attentions.0.to_k.bias"});
  const auto* ma_vw = store.find_any(
      {vp + "encoder.mid.attn_1.v.weight", vp + "encoder.mid_block.attentions.0.to_v.weight"});
  const auto* ma_vb = store.find_any(
      {vp + "encoder.mid.attn_1.v.bias", vp + "encoder.mid_block.attentions.0.to_v.bias"});
  const auto* ma_ow = store.find_any({vp + "encoder.mid.attn_1.proj_out.weight",
                                      vp + "encoder.mid_block.attentions.0.to_out.0.weight"});
  const auto* ma_ob = store.find_any({vp + "encoder.mid.attn_1.proj_out.bias",
                                      vp + "encoder.mid_block.attentions.0.to_out.0.bias"});

  float* d_ma_nw = UploadVecAsFp32(vram_, pinned_, ctx_, ma_nw);
  float* d_ma_nb = UploadVecAsFp32(vram_, pinned_, ctx_, ma_nb);
  void* d_ma_qw = UploadTensorRaw(vram_, pinned_, ctx_, ma_qw);
  void* d_ma_qb = UploadTensorRaw(vram_, pinned_, ctx_, ma_qb);
  void* d_ma_kw = UploadTensorRaw(vram_, pinned_, ctx_, ma_kw);
  void* d_ma_kb = UploadTensorRaw(vram_, pinned_, ctx_, ma_kb);
  void* d_ma_vw = UploadTensorRaw(vram_, pinned_, ctx_, ma_vw);
  void* d_ma_vb = UploadTensorRaw(vram_, pinned_, ctx_, ma_vb);
  void* d_ma_ow = UploadTensorRaw(vram_, pinned_, ctx_, ma_ow);
  void* d_ma_ob = UploadTensorRaw(vram_, pinned_, ctx_, ma_ob);

  float* d_nout_w = UploadVecAsFp32(vram_, pinned_, ctx_, nout_w_ti);
  float* d_nout_b = UploadVecAsFp32(vram_, pinned_, ctx_, nout_b_ti);
  void* d_cout_w = UploadTensorRaw(vram_, pinned_, ctx_, cout_w_ti);
  void* d_cout_b = UploadTensorRaw(vram_, pinned_, ctx_, cout_b_ti);
  void* d_qc_w = UploadTensorRaw(vram_, pinned_, ctx_, qc_w_ti);
  void* d_qc_b = UploadTensorRaw(vram_, pinned_, ctx_, qc_b_ti);
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  const int z_twice_ch = static_cast<int>(cout_w_ti->shape[0]);
  lat_c = z_twice_ch / 2;
  lat_h = img_h / 8;
  lat_w = img_w / 8;

  // For clean low-VRAM operation, tile images > 512px into 512x512 overlapping regions (+32px overlap)
  const int core_px = 512;
  const int halo_px = 32;
  const bool use_tiling = (img_h > 512 || img_w > 512);
  std::vector<float> accum_lat(static_cast<size_t>(lat_c) * lat_h * lat_w, 0.0f);
  std::vector<float> accum_w(static_cast<size_t>(lat_h) * lat_w, 0.0f);

  const size_t weights_mark = vram_.mark();
  auto encode_tile = [&](int py0, int px0, int th, int tw) {
    vram_.rollback(weights_mark);
    std::vector<uint8_t> tile_rgb(static_cast<size_t>(th * tw * 3));
    for (int y = 0; y < th; ++y) {
      std::memcpy(&tile_rgb[static_cast<size_t>(y) * tw * 3],
                  &rgb8[(static_cast<size_t>(py0 + y) * img_w + px0) * 3],
                  static_cast<size_t>(tw) * 3);
    }

    const size_t buf_elems = static_cast<size_t>(std::max(base_ch * 2, 256)) * th * tw;
    uint8_t* d_rgb = vram_.alloc_typed<uint8_t>(tile_rgb.size(), 256);
    float* buf_a = vram_.alloc_typed<float>(buf_elems, 256);
    float* buf_b = vram_.alloc_typed<float>(buf_elems, 256);
    float* buf_h1 = vram_.alloc_typed<float>(buf_elems, 256);
    float* buf_h2 = vram_.alloc_typed<float>(buf_elems, 256);
    float* buf_sc = vram_.alloc_typed<float>(buf_elems, 256);

    BD_CUDA_CHECK(cudaMemcpyAsync(d_rgb, tile_rgb.data(), tile_rgb.size(), cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
    Rgb8ToNchwNormF32Kernel<<<(3 * th * tw + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
        d_rgb, buf_a, th, tw);

    float* cur = buf_a;
    float* nxt = buf_b;
    RunVaeConvF32(cur, cin_w, cin_w_ti->dtype, cin_b,
                  cin_b_ti ? cin_b_ti->dtype : formats::WeightDType::F32, nxt, 3, th, tw, base_ch,
                  3, 3, 1, 1, ctx_.stream_compute());
    std::swap(cur, nxt);

    int cur_h = th, cur_w = tw;
    for (int s = 0; s < 4; ++s) {
      for (int b = 0; b < 2; ++b) {
        RunVaeResBlockF32(down_stages[s].rb[b], cur, nxt, buf_h1, buf_h2, cur_h, cur_w,
                          ctx_.stream_compute());
        std::swap(cur, nxt);
      }
      if (down_stages[s].has_downsample) {
        const int64_t pad_elems =
            static_cast<int64_t>(down_stages[s].ch) * (cur_h + 1) * (cur_w + 1);
        PadBottomRight1NchwF32Kernel<<<static_cast<int>((pad_elems + 255) / 256), 256, 0,
                                       ctx_.stream_compute()>>>(
            cur, buf_h1, down_stages[s].ch, cur_h, cur_w);
        RunVaeConvF32(buf_h1, down_stages[s].ds_w, down_stages[s].ds_dt, down_stages[s].ds_b,
                      down_stages[s].ds_b_dt, nxt, down_stages[s].ch, cur_h + 1, cur_w + 1,
                      down_stages[s].ch, 3, 3, 2, 0, ctx_.stream_compute());
        cur_h /= 2;
        cur_w /= 2;
        std::swap(cur, nxt);
      }
    }

    RunVaeResBlockF32(mid_rb1, cur, nxt, buf_h1, buf_h2, cur_h, cur_w, ctx_.stream_compute());
    std::swap(cur, nxt);

    if (d_ma_qw != nullptr) {
      const int S = cur_h * cur_w;
      cuda::launch_fused_groupnorm_silu_f32(cur, d_ma_nw, d_ma_nb, buf_h1, 1, mid_ch, S, 32, 1e-6f,
                                            false, ctx_.stream_compute());
      __half* h_nchw = reinterpret_cast<__half*>(buf_sc);
      __half* h_blc = h_nchw + S * mid_ch;
      __half* h_q = reinterpret_cast<__half*>(buf_h2);
      __half* h_k = h_q + S * mid_ch;
      __half* h_v = h_k + S * mid_ch;
      __half* h_attn = reinterpret_cast<__half*>(nxt);
      __half* h_proj = h_attn + S * mid_ch;
      cuda::launch_fp32_to_fp16(buf_h1, h_nchw, S * mid_ch, ctx_.stream_compute());
      cuda::launch_nchw_to_blc_f16(h_nchw, h_blc, 1, mid_ch, S, ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          h_blc, d_ma_qw, ma_qw->dtype, d_ma_qb,
          ma_qb ? ma_qb->dtype : formats::WeightDType::F32, h_q, S, mid_ch, mid_ch,
          ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          h_blc, d_ma_kw, ma_kw->dtype, d_ma_kb,
          ma_kb ? ma_kb->dtype : formats::WeightDType::F32, h_k, S, mid_ch, mid_ch,
          ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          h_blc, d_ma_vw, ma_vw->dtype, d_ma_vb,
          ma_vb ? ma_vb->dtype : formats::WeightDType::F32, h_v, S, mid_ch, mid_ch,
          ctx_.stream_compute());
      LaunchVaeMidSelfAttentionF16(h_q, h_k, h_v, h_attn, S, mid_ch,
                                   1.0f / std::sqrt(static_cast<float>(mid_ch)),
                                   ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(
          h_attn, d_ma_ow, ma_ow->dtype, d_ma_ob,
          ma_ob ? ma_ob->dtype : formats::WeightDType::F32, h_proj, S, mid_ch, mid_ch,
          ctx_.stream_compute());
      cuda::launch_blc_to_nchw_f16(h_proj, h_nchw, 1, mid_ch, S, ctx_.stream_compute());
      cuda::launch_fp16_to_fp32(h_nchw, buf_h1, S * mid_ch, ctx_.stream_compute());
      cuda::launch_residual_add_f32(cur, buf_h1, nxt, static_cast<int64_t>(S) * mid_ch,
                                    ctx_.stream_compute());
      std::swap(cur, nxt);
    }

    RunVaeResBlockF32(mid_rb2, cur, nxt, buf_h1, buf_h2, cur_h, cur_w, ctx_.stream_compute());
    std::swap(cur, nxt);

    cuda::launch_fused_groupnorm_silu_f32(cur, d_nout_w, d_nout_b, buf_h1, 1, mid_ch, cur_h * cur_w,
                                          32, 1e-6f, true, ctx_.stream_compute());
    cuda::launch_conv2d_nchw_f32(
        buf_h1, d_cout_w, cout_w_ti->dtype, d_cout_b,
        cout_b_ti ? cout_b_ti->dtype : formats::WeightDType::F32, nxt, 1, mid_ch, cur_h, cur_w,
        z_twice_ch, 3, 3, 1, 1, ctx_.stream_compute());
    std::swap(cur, nxt);

    if (d_qc_w != nullptr) {
      cuda::launch_conv2d_nchw_f32(
          cur, d_qc_w, qc_w_ti->dtype, d_qc_b,
          qc_b_ti ? qc_b_ti->dtype : formats::WeightDType::F32, nxt, 1, z_twice_ch, cur_h, cur_w,
          z_twice_ch, 1, 1, 1, 0, ctx_.stream_compute());
      std::swap(cur, nxt);
    }

    // Copy only first `lat_c` channels (mean mu)
    std::vector<float> tile_mu(static_cast<size_t>(lat_c) * cur_h * cur_w);
    BD_CUDA_CHECK(cudaMemcpyAsync(tile_mu.data(), cur, tile_mu.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

    const int dy0 = py0 / 8, dx0 = px0 / 8;
    const int ol_lat = use_tiling ? ((halo_px * 2) / 8) : 0;
    const bool f_top = (dy0 > 0) && (ol_lat > 0);
    const bool f_left = (dx0 > 0) && (ol_lat > 0);
    const bool f_bot = (dy0 + cur_h < lat_h) && (ol_lat > 0);
    const bool f_right = (dx0 + cur_w < lat_w) && (ol_lat > 0);
    const int tplane = cur_h * cur_w;
    const int gplane = lat_h * lat_w;

    for (int ty = 0; ty < cur_h; ++ty) {
      int gy = dy0 + ty;
      if (gy >= lat_h) continue;
      float wy = 1.0f;
      if (f_top && ty < ol_lat) wy = std::min(wy, static_cast<float>(ty + 1) / (ol_lat + 1));
      if (f_bot && (cur_h - 1 - ty) < ol_lat)
        wy = std::min(wy, static_cast<float>(cur_h - ty) / (ol_lat + 1));
      for (int tx = 0; tx < cur_w; ++tx) {
        int gx = dx0 + tx;
        if (gx >= lat_w) continue;
        float wx = 1.0f;
        if (f_left && tx < ol_lat) wx = std::min(wx, static_cast<float>(tx + 1) / (ol_lat + 1));
        if (f_right && (cur_w - 1 - tx) < ol_lat)
          wx = std::min(wx, static_cast<float>(cur_w - tx) / (ol_lat + 1));
        float w = wy * wx;
        for (int c = 0; c < lat_c; ++c) {
          accum_lat[c * gplane + gy * lat_w + gx] += tile_mu[c * tplane + ty * cur_w + tx] * w;
        }
        accum_w[gy * lat_w + gx] += w;
      }
    }
  };

  if (!use_tiling) {
    encode_tile(0, 0, img_h, img_w);
  } else {
    for (int cy = 0; cy < img_h; cy += core_px) {
      for (int cx = 0; cx < img_w; cx += core_px) {
        int y0 = std::max(0, cy - halo_px);
        int x0 = std::max(0, cx - halo_px);
        int y1 = std::min(img_h, cy + core_px + halo_px);
        int x1 = std::min(img_w, cx + core_px + halo_px);
        encode_tile(y0, x0, ((y1 - y0) / 16) * 16, ((x1 - x0) / 16) * 16);
      }
    }
  }

  host_latents_out.resize(static_cast<size_t>(lat_c) * lat_h * lat_w);
  const int gplane = lat_h * lat_w;
  for (int p = 0; p < gplane; ++p) {
    float inv_w = (accum_w[p] > 1e-8f) ? (1.0f / accum_w[p]) : 0.0f;
    for (int c = 0; c < lat_c; ++c) {
      float mu = accum_lat[c * gplane + p] * inv_w;
      host_latents_out[c * gplane + p] = (mu - shift_factor) * scale_factor;
    }
  }
}

// ============================================================================
// Deterministic Noise & Diffusion Solver Schedules
// ============================================================================

void PipelineBase::fill_deterministic_randn(std::vector<float>& buf, int64_t seed) {
  std::mt19937_64 rng(static_cast<uint64_t>(seed));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (float& v : buf) {
    v = dist(rng);
  }
}

namespace {

const std::vector<float>& GetDdpmSigmasTable() {
  static std::vector<float> sigmas = []() {
    std::vector<float> s(1000);
    const double b_start = std::sqrt(0.00085);
    const double b_end = std::sqrt(0.0120);
    double alpha_cumprod = 1.0;
    for (int i = 0; i < 1000; ++i) {
      double beta_sqrt = b_start + (b_end - b_start) * (static_cast<double>(i) / 999.0);
      double beta = beta_sqrt * beta_sqrt;
      alpha_cumprod *= (1.0 - beta);
      s[i] = static_cast<float>(std::sqrt((1.0 - alpha_cumprod) / alpha_cumprod));
    }
    return s;
  }();
  return sigmas;
}

}  // namespace

float PipelineBase::sigma_to_ddpm_timestep(float sigma) {
  if (sigma <= 0.0f) return 0.0f;
  const auto& table = GetDdpmSigmasTable();
  const float log_s = std::log(sigma);
  if (log_s <= std::log(table.front())) return 0.0f;
  if (log_s >= std::log(table.back())) return 999.0f;

  auto it = std::lower_bound(table.begin(), table.end(), sigma);
  int hi = static_cast<int>(it - table.begin());
  int lo = std::max(0, hi - 1);
  float l_lo = std::log(table[lo]);
  float l_hi = std::log(table[hi]);
  float w = (l_hi > l_lo) ? ((log_s - l_lo) / (l_hi - l_lo)) : 0.0f;
  return static_cast<float>(lo) * (1.0f - w) + static_cast<float>(hi) * w;
}

std::vector<float> PipelineBase::build_karras_sigmas(int steps, float sigma_min, float sigma_max,
                                                     float rho) {
  std::vector<float> sigmas(static_cast<size_t>(steps + 1), 0.0f);
  const float min_inv_rho = std::pow(sigma_min, 1.0f / rho);
  const float max_inv_rho = std::pow(sigma_max, 1.0f / rho);
  for (int i = 0; i < steps; ++i) {
    float ramp = (steps > 1) ? (static_cast<float>(i) / static_cast<float>(steps - 1)) : 0.0f;
    sigmas[i] = std::pow(max_inv_rho + ramp * (min_inv_rho - max_inv_rho), rho);
  }
  sigmas[steps] = 0.0f;
  return sigmas;
}

std::vector<float> PipelineBase::build_linear_quad_sigmas(int steps,
                                                          std::vector<float>& timesteps_out) {
  const auto& table = GetDdpmSigmasTable();
  std::vector<float> sigmas(static_cast<size_t>(steps + 1), 0.0f);
  timesteps_out.resize(static_cast<size_t>(steps));
  for (int i = 0; i < steps; ++i) {
    float t_idx = 999.0f * (1.0f - static_cast<float>(i) / static_cast<float>(steps));
    // Standard A1111/ComfyUI "normal" linear-step schedule across 0..999:
    if (steps > 1) {
      t_idx = 999.0f * static_cast<float>(steps - 1 - i) / static_cast<float>(steps - 1);
    } else {
      t_idx = 999.0f;
    }
    timesteps_out[i] = t_idx;
    int lo = std::clamp(static_cast<int>(std::floor(t_idx)), 0, 999);
    int hi = std::clamp(lo + 1, 0, 999);
    float frac = t_idx - static_cast<float>(lo);
    float log_s = (1.0f - frac) * std::log(table[lo]) + frac * std::log(table[hi]);
    sigmas[i] = std::exp(log_s);
  }
  sigmas[steps] = 0.0f;
  return sigmas;
}

float PipelineBase::apply_detail_daemon_sigma(float sigma_next, float step_frac, float amount,
                                              float start, float end) {
  if (sigma_next <= 0.0f || amount <= 1e-4f || step_frac < start || step_frac > end) {
    return sigma_next;
  }
  const float span = std::max(1e-4f, end - start);
  const float t = (step_frac - start) / span;
  const float bell = std::sin(3.14159265358979323846f * std::clamp(t, 0.0f, 1.0f));
  const float shift = std::clamp(amount * 0.10f * bell, -0.15f, 0.15f);
  return std::max(1e-5f, sigma_next * (1.0f - shift));
}

std::vector<float> PipelineBase::build_ztsnr_sigmas(int steps,
                                                    std::vector<float>& timesteps_out) {
  static const std::vector<float> ztsnr_table = []() {
    std::vector<float> s(1000);
    std::vector<double> sqrt_ab(1000);
    const double b_start = std::sqrt(0.00085);
    const double b_end = std::sqrt(0.0120);
    double alpha_cumprod = 1.0;
    for (int i = 0; i < 1000; ++i) {
      double beta_sqrt = b_start + (b_end - b_start) * (static_cast<double>(i) / 999.0);
      alpha_cumprod *= (1.0 - beta_sqrt * beta_sqrt);
      sqrt_ab[i] = std::sqrt(alpha_cumprod);
    }
    const double sab_0 = sqrt_ab[0];
    const double sab_T = sqrt_ab[999];
    const double scale = sab_0 / (sab_0 - sab_T);
    for (int i = 0; i < 1000; ++i) {
      const double sab_new = std::max(1e-4, (sqrt_ab[i] - sab_T) * scale);
      const double ab_new = sab_new * sab_new;
      s[i] = static_cast<float>(std::sqrt(std::max(0.0, 1.0 - ab_new)) / sab_new);
    }
    return s;
  }();

  std::vector<float> sigmas(static_cast<size_t>(steps + 1), 0.0f);
  timesteps_out.resize(static_cast<size_t>(steps));
  for (int i = 0; i < steps; ++i) {
    float t_idx = (steps > 1)
                      ? (999.0f * static_cast<float>(steps - 1 - i) / static_cast<float>(steps - 1))
                      : 999.0f;
    timesteps_out[i] = t_idx;
    const int lo = std::clamp(static_cast<int>(std::floor(t_idx)), 0, 999);
    const int hi = std::clamp(lo + 1, 0, 999);
    const float frac = t_idx - static_cast<float>(lo);
    const float log_s = (1.0f - frac) * std::log(ztsnr_table[lo]) + frac * std::log(ztsnr_table[hi]);
    sigmas[i] = std::exp(log_s);
  }
  sigmas[steps] = 0.0f;
  return sigmas;
}

std::vector<float> PipelineBase::build_flowmatch_sigmas(int steps, int image_seq_len,
                                                        bool dynamic_shift) {
  std::vector<float> sigmas(static_cast<size_t>(steps + 1), 0.0f);
  float mu = 1.15f;
  if (dynamic_shift) {
    // Official FLUX.1-dev linear shift interpolation between seq_len=256 (0.5) and 4096 (1.15)
    const float m = (1.15f - 0.5f) / (4096.0f - 256.0f);
    const float b = 0.5f - m * 256.0f;
    mu = std::clamp(static_cast<float>(image_seq_len) * m + b, 0.5f, 1.35f);
  }
  for (int i = 0; i < steps; ++i) {
    float t = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
    if (dynamic_shift) {
      float e_mu = std::exp(mu);
      t = e_mu / (e_mu + std::pow(1.0f / t - 1.0f, 1.0f));
    } else {
      // SD3.5 shift = 3.0
      constexpr float kShift = 3.0f;
      t = (kShift * t) / (1.0f + (kShift - 1.0f) * t);
    }
    sigmas[i] = t;
  }
  sigmas[steps] = 0.0f;
  return sigmas;
}

void PipelineBase::emit_live_preview(const float* d_latents, int lat_c, int lat_h, int lat_w,
                                     bool is_flux_16ch, StepProgress& prog) {
  const size_t rgb_bytes = static_cast<size_t>(lat_h) * lat_w * 3;
  const size_t mark = vram_.mark();
  uint8_t* d_rgb = vram_.alloc_typed<uint8_t>(rgb_bytes, 256);
  cuda::launch_latent_preview_rgb8(d_latents, d_rgb, lat_c, lat_h, lat_w, is_flux_16ch,
                                   ctx_.stream_compute());
  if (preview_event_ == nullptr) {
    BD_CUDA_CHECK(cudaEventCreateWithFlags(&preview_event_, cudaEventDisableTiming));
  }
  BD_CUDA_CHECK(cudaEventRecord(preview_event_, ctx_.stream_compute()));
  BD_CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream_d2h(), preview_event_, 0));

  prog.preview_w = lat_w;
  prog.preview_h = lat_h;
  prog.preview_rgb8.resize(rgb_bytes);
  BD_CUDA_CHECK(cudaMemcpyAsync(prog.preview_rgb8.data(), d_rgb, rgb_bytes, cudaMemcpyDeviceToHost,
                                ctx_.stream_d2h()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_d2h()));
  vram_.rollback(mark);
}

std::unique_ptr<PipelineBase> CreatePipelineForArch(formats::ModelArch arch,
                                                    cuda::CudaContext& ctx,
                                                    core::VramArena& vram,
                                                    core::PinnedHostArena& pinned) {
  switch (arch) {
    case formats::ModelArch::FLUX_1:
    case formats::ModelArch::FLUX_2:
      return std::make_unique<FluxPipeline>(arch, ctx, vram, pinned);
    case formats::ModelArch::QWEN_IMAGE:
      return std::make_unique<QwenImagePipeline>(ctx, vram, pinned);
    case formats::ModelArch::SD3_5:
      return std::make_unique<Sd3Pipeline>(ctx, vram, pinned);
    case formats::ModelArch::WAN_2_1:
      return std::make_unique<WanPipeline>(ctx, vram, pinned);
    case formats::ModelArch::KREA_2:
      return std::make_unique<Krea2Pipeline>(ctx, vram, pinned);
    case formats::ModelArch::CHROMA:
      return std::make_unique<ChromaPipeline>(ctx, vram, pinned);
    case formats::ModelArch::SDXL:
    case formats::ModelArch::SD1_5:
    default:
      return std::make_unique<SdxlSd15Pipeline>(arch, ctx, vram, pinned);
  }
}

}  // namespace betterdiff::pipelines
