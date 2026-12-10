#include "betterdiff/cuda/kernels_norms_acts.cuh"

#include "betterdiff/core/arena.hpp"
#include "betterdiff/cuda/kernels_quant.cuh"

#include <cmath>
#include <type_traits>

namespace betterdiff::cuda {

namespace {

__device__ __forceinline__ float WarpReduceSum(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float BlockReduceSum(float val, float* smem_warp) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  val = WarpReduceSum(val);
  if (lane == 0) {
    smem_warp[wid] = val;
  }
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? smem_warp[lane] : 0.0f;
  if (wid == 0) {
    val = WarpReduceSum(val);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ float ToFloat(T v) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(v);
  } else {
    return v;
  }
}

template <typename T>
__device__ __forceinline__ T FromFloat(float v) {
  if constexpr (std::is_same_v<T, __half>) {
    return __float2half(v);
  } else {
    return v;
  }
}

// Fused LayerNorm + optional affine (weight, bias) + optional AdaLN (scale, shift)
template <typename T>
__global__ void FusedLayerNormAdaLnKernel(const T* __restrict__ x, const float* __restrict__ weight,
                                          const float* __restrict__ bias,
                                          const float* __restrict__ scale,
                                          const float* __restrict__ shift, T* __restrict__ y,
                                          int tokens, int channels, float eps) {
  __shared__ float smem_warp[8];
  __shared__ float s_mean;
  __shared__ float s_rstd;

  const int row = blockIdx.x;  // [0 .. batch * tokens - 1]
  const int b = row / tokens;
  const T* x_row = x + static_cast<int64_t>(row) * channels;
  T* y_row = y + static_cast<int64_t>(row) * channels;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    float v = ToFloat(x_row[c]);
    sum += v;
    sum_sq += v * v;
  }

  float total_sum = BlockReduceSum(sum, smem_warp);
  if (threadIdx.x == 0) {
    s_mean = total_sum / static_cast<float>(channels);
  }
  __syncthreads();

  float total_sq = BlockReduceSum(sum_sq, smem_warp);
  if (threadIdx.x == 0) {
    float var = fmaxf(0.0f, total_sq / static_cast<float>(channels) - s_mean * s_mean);
    s_rstd = rsqrtf(var + eps);
  }
  __syncthreads();

  const float mean = s_mean;
  const float rstd = s_rstd;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    float norm = (ToFloat(x_row[c]) - mean) * rstd;
    if (weight != nullptr) norm *= weight[c];
    if (bias != nullptr) norm += bias[c];
    if (scale != nullptr) norm *= (1.0f + scale[static_cast<int64_t>(b) * channels + c]);
    if (shift != nullptr) norm += shift[static_cast<int64_t>(b) * channels + c];
    y_row[c] = FromFloat<T>(norm);
  }
}

template <typename T>
__global__ void RmsNormKernel(const T* __restrict__ x, const float* __restrict__ weight,
                              T* __restrict__ y, int dim, float eps) {
  __shared__ float smem_warp[8];
  __shared__ float s_rms_inv;

  const int row = blockIdx.x;
  const T* x_row = x + static_cast<int64_t>(row) * dim;
  T* y_row = y + static_cast<int64_t>(row) * dim;

  float sq = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float v = ToFloat(x_row[d]);
    sq += v * v;
  }
  float total_sq = BlockReduceSum(sq, smem_warp);
  if (threadIdx.x == 0) {
    s_rms_inv = rsqrtf(total_sq / static_cast<float>(dim) + eps);
  }
  __syncthreads();

  const float rinv = s_rms_inv;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float v = ToFloat(x_row[d]) * rinv;
    if (weight != nullptr) v *= weight[d];
    y_row[d] = FromFloat<T>(v);
  }
}

// Single-warp per head QK RMSNorm (head_dim <= 256)
__global__ void QkRmsNormInplaceF16Kernel(__half* __restrict__ qk, const float* __restrict__ weight,
                                          int total_tokens_heads, int head_dim, float eps) {
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_global >= total_tokens_heads) {
    return;
  }
  __half* row = qk + static_cast<int64_t>(warp_global) * head_dim;
  float sq = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    float v = __half2float(row[d]);
    sq += v * v;
  }
  sq = WarpReduceSum(sq);
  const float rinv = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / static_cast<float>(head_dim) + eps);
  for (int d = lane; d < head_dim; d += 32) {
    float v = __half2float(row[d]) * rinv * (weight != nullptr ? weight[d] : 1.0f);
    row[d] = __float2half(v);
  }
}

// Fused GroupNorm (NCHW) + optional SiLU. One CTA per (n, group).
template <typename T>
__global__ void FusedGroupNormSiluKernel(const T* __restrict__ x, const float* __restrict__ weight,
                                         const float* __restrict__ bias, T* __restrict__ y, int C,
                                         int HxW, int num_groups, float eps, bool apply_silu) {
  __shared__ float smem_warp[8];
  __shared__ float s_mean;
  __shared__ float s_rstd;

  const int ng = blockIdx.x;
  const int n = ng / num_groups;
  const int g = ng % num_groups;
  const int c_per_group = C / num_groups;
  const int group_elems = c_per_group * HxW;
  const int c_start = g * c_per_group;
  const int64_t base_off = static_cast<int64_t>(n * C + c_start) * HxW;

  float sum = 0.0f;
  for (int idx = threadIdx.x; idx < group_elems; idx += blockDim.x) {
    sum += ToFloat(x[base_off + idx]);
  }

  float total_sum = BlockReduceSum(sum, smem_warp);
  if (threadIdx.x == 0) {
    s_mean = total_sum / static_cast<float>(group_elems);
  }
  __syncthreads();

  // Compute exact centered variance to avoid catastrophic cancellation on large HxW!
  float var_sum = 0.0f;
  const float mean = s_mean;
  for (int idx = threadIdx.x; idx < group_elems; idx += blockDim.x) {
    float diff = ToFloat(x[base_off + idx]) - mean;
    var_sum += diff * diff;
  }
  float total_var = BlockReduceSum(var_sum, smem_warp);
  if (threadIdx.x == 0) {
    s_rstd = rsqrtf(total_var / static_cast<float>(group_elems) + eps);
  }
  __syncthreads();

  const float rstd = s_rstd;
  for (int idx = threadIdx.x; idx < group_elems; idx += blockDim.x) {
    const int c_local = idx / HxW;
    const int c = c_start + c_local;
    float v = (ToFloat(x[base_off + idx]) - mean) * rstd;
    if (weight != nullptr) v *= weight[c];
    if (bias != nullptr) v += bias[c];
    if (apply_silu) {
      v = v / (1.0f + __expf(-v));
    }
    y[base_off + idx] = FromFloat<T>(v);
  }
}

// 3D Axial RoPE In-Place on [B, S, H, D]
__global__ void Rope3dInplaceF16Kernel(__half* __restrict__ qk, const int32_t* __restrict__ pos_ids,
                                       int batch, int seq_len, int num_heads, int head_dim,
                                       int d0, int d1, int d2, float theta) {
  const int half_d = head_dim >> 1;
  const int64_t total_pairs = static_cast<int64_t>(batch) * seq_len * num_heads * half_d;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) {
    return;
  }

  const int pair_idx = static_cast<int>(idx % half_d);  // pair k corresponds to dims (2*k, 2*k+1)
  int64_t rem = idx / half_d;
  const int h = static_cast<int>(rem % num_heads);
  rem /= num_heads;
  const int s = static_cast<int>(rem % seq_len);
  const int b = static_cast<int>(rem / seq_len);

  const int dim_even = pair_idx * 2;
  int axis = 0;
  int local_d = dim_even;
  int axis_dim = d0;
  if (dim_even >= d0 && dim_even < d0 + d1) {
    axis = 1;
    local_d = dim_even - d0;
    axis_dim = d1;
  } else if (dim_even >= d0 + d1) {
    axis = 2;
    local_d = dim_even - (d0 + d1);
    axis_dim = d2;
  }

  const float coord = static_cast<float>(pos_ids[s * 3 + axis]);
  const float freq =
      (axis_dim > 0) ? powf(theta, -static_cast<float>(local_d) / static_cast<float>(axis_dim))
                     : 1.0f;
  const float angle = coord * freq;
  float cs = 1.0f, sn = 0.0f;
  __sincosf(angle, &sn, &cs);

  const int64_t base =
      ((static_cast<int64_t>(b) * seq_len + s) * num_heads + h) * head_dim + dim_even;
  const float x0 = __half2float(qk[base]);
  const float x1 = __half2float(qk[base + 1]);
  qk[base] = __float2half(x0 * cs - x1 * sn);
  qk[base + 1] = __float2half(x1 * cs + x0 * sn);
}

// 1D RoPE (GPT-NeoX split-half style used in Qwen2.5-VL) on [B, S, H, D]
__global__ void Rope1dInplaceF16Kernel(__half* __restrict__ qk, int batch, int seq_len,
                                       int num_heads, int head_dim, int pos_offset, float theta) {
  const int half_d = head_dim >> 1;
  const int64_t total_pairs = static_cast<int64_t>(batch) * seq_len * num_heads * half_d;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) {
    return;
  }
  const int i = static_cast<int>(idx % half_d);
  int64_t rem = idx / half_d;
  const int h = static_cast<int>(rem % num_heads);
  rem /= num_heads;
  const int s = static_cast<int>(rem % seq_len);
  const int b = static_cast<int>(rem / seq_len);

  const float freq = powf(theta, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
  const float angle = static_cast<float>(s + pos_offset) * freq;
  float cs = 1.0f, sn = 0.0f;
  __sincosf(angle, &sn, &cs);

  const int64_t base = ((static_cast<int64_t>(b) * seq_len + s) * num_heads + h) * head_dim;
  const float x0 = __half2float(qk[base + i]);
  const float x1 = __half2float(qk[base + i + half_d]);
  qk[base + i] = __float2half(x0 * cs - x1 * sn);
  qk[base + i + half_d] = __float2half(x1 * cs + x0 * sn);
}

template <typename T>
__global__ void SiluKernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = ToFloat(x[idx]);
    y[idx] = FromFloat<T>(v / (1.0f + __expf(-v)));
  }
}

__global__ void GeluF16Kernel(const __half* __restrict__ x, __half* __restrict__ y, int64_t n,
                              bool exact_erf) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    float v = __half2float(x[idx]);
    float out = 0.0f;
    if (exact_erf) {
      out = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    } else {
      out = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
    y[idx] = __float2half(out);
  }
}

// GEGLU: input has [rows, 2 * hidden_dim], out = x[:, :hidden] * exact_gelu(x[:, hidden:])
__global__ void GegluF16Kernel(const __half* __restrict__ proj_2x, __half* __restrict__ out,
                               int rows, int hidden_dim) {
  int64_t total = static_cast<int64_t>(rows) * hidden_dim;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / hidden_dim);
  const int c = static_cast<int>(idx % hidden_dim);
  const int64_t in_base = static_cast<int64_t>(r) * (2 * hidden_dim);
  const float x_val = __half2float(proj_2x[in_base + c]);
  const float g_val = __half2float(proj_2x[in_base + hidden_dim + c]);
  const float gelu = 0.5f * g_val * (1.0f + erff(g_val * 0.7071067811865475f));
  out[idx] = __float2half(x_val * gelu);
}

__global__ void SwigluF16Kernel(const __half* __restrict__ gate, const __half* __restrict__ up,
                                __half* __restrict__ out, int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    float g = __half2float(gate[idx]);
    float u = __half2float(up[idx]);
    out[idx] = __float2half((g / (1.0f + __expf(-g))) * u);
  }
}

__global__ void SigmoidMulF16Kernel(const __half* __restrict__ x, const __half* __restrict__ gate,
                                    __half* __restrict__ out, int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    float xv = __half2float(x[idx]);
    float gv = __half2float(gate[idx]);
    out[idx] = __float2half(xv / (1.0f + __expf(-gv)));
  }
}

__global__ void AdaLnRmsNormF16Kernel(const __half* __restrict__ x, const float* __restrict__ weight,
                                      const float* __restrict__ scale,
                                      const float* __restrict__ shift, __half* __restrict__ y,
                                      int tokens, int channels, float eps) {
  __shared__ float smem_warp[8];
  __shared__ float s_rinv;

  const int row = blockIdx.x;
  const int b = row / tokens;
  const __half* x_row = x + static_cast<int64_t>(row) * channels;
  __half* y_row = y + static_cast<int64_t>(row) * channels;

  float sq = 0.0f;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    float v = __half2float(x_row[c]);
    sq += v * v;
  }
  float total_sq = BlockReduceSum(sq, smem_warp);
  if (threadIdx.x == 0) {
    s_rinv = rsqrtf(total_sq / static_cast<float>(channels) + eps);
  }
  __syncthreads();

  const float rinv = s_rinv;
  const int64_t mod_off = static_cast<int64_t>(b) * channels;
  for (int c = threadIdx.x; c < channels; c += blockDim.x) {
    float v = __half2float(x_row[c]) * rinv;
    if (weight != nullptr) v *= weight[c];
    if (scale != nullptr) v *= (1.0f + scale[mod_off + c]);
    if (shift != nullptr) v += shift[mod_off + c];
    y_row[c] = __float2half(v);
  }
}

__global__ void AdaLnGatedAddF16Kernel(const __half* __restrict__ x,
                                       const __half* __restrict__ residual,
                                       const float* __restrict__ gate, __half* __restrict__ out,
                                       int batch, int tokens, int channels) {
  int64_t total = static_cast<int64_t>(batch) * tokens * channels;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % channels);
  const int b = static_cast<int>(idx / (static_cast<int64_t>(tokens) * channels));
  const float g = (gate != nullptr) ? gate[static_cast<int64_t>(b) * channels + c] : 1.0f;
  out[idx] = __float2half(__half2float(x[idx]) + g * __half2float(residual[idx]));
}

__global__ void AddChannelEmbNchwF16Kernel(__half* __restrict__ x, const __half* __restrict__ emb,
                                           int B, int C, int HxW) {
  int64_t total = static_cast<int64_t>(B) * C * HxW;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int bc = static_cast<int>(idx / HxW);
  x[idx] = __float2half(__half2float(x[idx]) + __half2float(emb[bc]));
}

template <typename T>
__global__ void ResidualAddKernel(const T* __restrict__ a, const T* __restrict__ b,
                                  T* __restrict__ out, int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = FromFloat<T>(ToFloat(a[idx]) + ToFloat(b[idx]));
  }
}

// Standard CompVis / Diffusers Sinusoidal Timestep Embedding: [cos(...), sin(...)]
__global__ void TimestepEmbeddingF32Kernel(const float* __restrict__ timesteps,
                                           float* __restrict__ out, int batch, int dim,
                                           float max_period) {
  const int half_dim = dim >> 1;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= batch * half_dim) return;
  const int b = idx / half_dim;
  const int i = idx % half_dim;
  const float freq = expf(-logf(max_period) * static_cast<float>(i) / static_cast<float>(half_dim));
  const float arg = timesteps[b] * freq;
  out[b * dim + i] = cosf(arg);
  out[b * dim + half_dim + i] = sinf(arg);
}

__global__ void TokenPosEmbeddingF16Kernel(const int32_t* __restrict__ ids,
                                           const void* __restrict__ tok_w,
                                           formats::WeightDType tok_dtype,
                                           const void* __restrict__ pos_w,
                                           formats::WeightDType pos_dtype,
                                           __half* __restrict__ out, int total_tokens, int seq_len,
                                           int dim) {
  const int64_t total = static_cast<int64_t>(total_tokens) * dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / dim);
  const int d = static_cast<int>(idx % dim);
  const int tok_id = ids[t];
  const int pos_id = t % seq_len;

  auto read_elem = [](const void* w, formats::WeightDType dt, int row, int col, int width) {
    if (w == nullptr) return 0.0f;
    const int64_t flat = static_cast<int64_t>(row) * width + col;
    if (dt == formats::WeightDType::F16) {
      return __half2float(static_cast<const __half*>(w)[flat]);
    }
    if (dt == formats::WeightDType::F32) {
      return static_cast<const float*>(w)[flat];
    }
    if (dt == formats::WeightDType::BF16) {
      uint32_t bits = static_cast<uint32_t>(static_cast<const uint16_t*>(w)[flat]) << 16;
      float v = 0.0f;
      memcpy(&v, &bits, 4);
      return v;
    }
    if (dt == formats::WeightDType::Q8_0) {
      const int bpr = (width + 31) >> 5;
      const auto* blk = static_cast<const BlockQ8_0*>(w) + static_cast<int64_t>(row) * bpr +
                        (col >> 5);
      __half hd;
      memcpy(&hd, &blk->d, 2);
      return __half2float(hd) * static_cast<float>(blk->qs[col & 31]);
    }
    return 0.0f;
  };

  const float tv = read_elem(tok_w, tok_dtype, tok_id, d, dim);
  const float pv = read_elem(pos_w, pos_dtype, pos_id, d, dim);
  out[idx] = __float2half(tv + pv);
}

__global__ void NchwToBlcF16Kernel(const __half* __restrict__ nchw, __half* __restrict__ blc,
                                   int B, int C, int HxW) {
  const int64_t total = static_cast<int64_t>(B) * C * HxW;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % C);
  const int64_t rem = idx / C;
  const int hw = static_cast<int>(rem % HxW);
  const int b = static_cast<int>(rem / HxW);
  blc[idx] = nchw[(static_cast<int64_t>(b) * C + c) * HxW + hw];
}

__global__ void BlcToNchwF16Kernel(const __half* __restrict__ blc, __half* __restrict__ nchw,
                                   int B, int C, int HxW) {
  const int64_t total = static_cast<int64_t>(B) * C * HxW;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int hw = static_cast<int>(idx % HxW);
  const int64_t rem = idx / HxW;
  const int c = static_cast<int>(rem % C);
  const int b = static_cast<int>(rem / C);
  nchw[idx] = blc[(static_cast<int64_t>(b) * HxW + hw) * C + c];
}

__global__ void CfgCombineF32Kernel(const float* __restrict__ cond_uncond,
                                    float* __restrict__ eps_out, float cfg_scale, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float cond = cond_uncond[idx];
    const float uncond = cond_uncond[n + idx];
    eps_out[idx] = uncond + cfg_scale * (cond - uncond);
  }
}

__global__ void AxpbyF32Kernel(float alpha, const float* __restrict__ x, float beta,
                               const float* __restrict__ y, float* __restrict__ out, int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = alpha * x[idx] + beta * y[idx];
  }
}

__global__ void LokrLeftContractF16Kernel(const __half* __restrict__ x, const float* __restrict__ w1,
                                          __half* __restrict__ z, int M, int p, int q, int s) {
  const int64_t total = static_cast<int64_t>(M) * p * s;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int v = static_cast<int>(idx % s);
  const int64_t mp = idx / s;
  const int i = static_cast<int>(mp % p);
  const int m = static_cast<int>(mp / p);
  const int64_t x_row = static_cast<int64_t>(m) * (q * s);
  float acc = 0.0f;
  for (int u = 0; u < q; ++u) {
    acc += w1[i * q + u] * __half2float(x[x_row + u * s + v]);
  }
  z[idx] = __float2half(acc);
}

}  // namespace

void launch_fused_layernorm_adaln_f32(const float* d_x, const float* d_weight, const float* d_bias,
                                      const float* d_scale, const float* d_shift, float* d_y,
                                      int batch, int tokens, int channels, float eps,
                                      cudaStream_t stream) {
  if (batch <= 0 || tokens <= 0 || channels <= 0) return;
  FusedLayerNormAdaLnKernel<float><<<batch * tokens, 256, 0, stream>>>(
      d_x, d_weight, d_bias, d_scale, d_shift, d_y, tokens, channels, eps);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_layernorm_adaln_f16(const __half* d_x, const float* d_weight, const float* d_bias,
                                      const float* d_scale, const float* d_shift, __half* d_y,
                                      int batch, int tokens, int channels, float eps,
                                      cudaStream_t stream) {
  if (batch <= 0 || tokens <= 0 || channels <= 0) return;
  FusedLayerNormAdaLnKernel<__half><<<batch * tokens, 256, 0, stream>>>(
      d_x, d_weight, d_bias, d_scale, d_shift, d_y, tokens, channels, eps);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_rmsnorm_f32(const float* d_x, const float* d_weight, float* d_y, int rows, int dim,
                        float eps, cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  RmsNormKernel<float><<<rows, 256, 0, stream>>>(d_x, d_weight, d_y, dim, eps);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_rmsnorm_f16(const __half* d_x, const float* d_weight, __half* d_y, int rows, int dim,
                        float eps, cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  RmsNormKernel<__half><<<rows, 256, 0, stream>>>(d_x, d_weight, d_y, dim, eps);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_qk_rmsnorm_f16(__half* d_qk, const float* d_weight, int total_tokens_heads,
                           int head_dim, float eps, cudaStream_t stream) {
  if (total_tokens_heads <= 0 || head_dim <= 0) return;
  const int warps_per_block = 8;
  const int blocks = (total_tokens_heads + warps_per_block - 1) / warps_per_block;
  QkRmsNormInplaceF16Kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
      d_qk, d_weight, total_tokens_heads, head_dim, eps);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_groupnorm_silu_f32(const float* d_x, const float* d_weight, const float* d_bias,
                                     float* d_y, int N, int C, int HxW, int num_groups, float eps,
                                     bool apply_silu, cudaStream_t stream) {
  if (N <= 0 || C <= 0 || HxW <= 0) return;
  FusedGroupNormSiluKernel<float><<<N * num_groups, 256, 0, stream>>>(
      d_x, d_weight, d_bias, d_y, C, HxW, num_groups, eps, apply_silu);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_groupnorm_silu_f16(const __half* d_x, const float* d_weight, const float* d_bias,
                                     __half* d_y, int N, int C, int HxW, int num_groups, float eps,
                                     bool apply_silu, cudaStream_t stream) {
  if (N <= 0 || C <= 0 || HxW <= 0) return;
  FusedGroupNormSiluKernel<__half><<<N * num_groups, 256, 0, stream>>>(
      d_x, d_weight, d_bias, d_y, C, HxW, num_groups, eps, apply_silu);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_rope_3d_inplace_f16(__half* d_qk, const int32_t* d_pos_ids, int batch, int seq_len,
                                int num_heads, int head_dim, int d_axis0, int d_axis1, int d_axis2,
                                float theta, cudaStream_t stream) {
  const int64_t total_pairs = static_cast<int64_t>(batch) * seq_len * num_heads * (head_dim / 2);
  if (total_pairs <= 0) return;
  const int blocks = static_cast<int>((total_pairs + 255) / 256);
  Rope3dInplaceF16Kernel<<<blocks, 256, 0, stream>>>(d_qk, d_pos_ids, batch, seq_len, num_heads,
                                                     head_dim, d_axis0, d_axis1, d_axis2, theta);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_rope_1d_inplace_f16(__half* d_qk, int batch, int seq_len, int num_heads, int head_dim,
                                int pos_offset, float theta, cudaStream_t stream) {
  const int64_t total_pairs = static_cast<int64_t>(batch) * seq_len * num_heads * (head_dim / 2);
  if (total_pairs <= 0) return;
  const int blocks = static_cast<int>((total_pairs + 255) / 256);
  Rope1dInplaceF16Kernel<<<blocks, 256, 0, stream>>>(d_qk, batch, seq_len, num_heads, head_dim,
                                                     pos_offset, theta);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_silu_f32(const float* d_x, float* d_y, int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  SiluKernel<float><<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(d_x, d_y, n);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_silu_f16(const __half* d_x, __half* d_y, int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  SiluKernel<__half><<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(d_x, d_y, n);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_gelu_f16(const __half* d_x, __half* d_y, int64_t n, bool exact_erf,
                     cudaStream_t stream) {
  if (n <= 0) return;
  GeluF16Kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(d_x, d_y, n, exact_erf);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_geglu_f16(const __half* d_proj_2x, __half* d_out, int rows, int hidden_dim,
                      cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(rows) * hidden_dim;
  if (total <= 0) return;
  GegluF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(d_proj_2x, d_out, rows,
                                                                            hidden_dim);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_swiglu_f16(const __half* d_gate, const __half* d_up, __half* d_out, int64_t n,
                       cudaStream_t stream) {
  if (n <= 0) return;
  SwigluF16Kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(d_gate, d_up, d_out, n);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_sigmoid_mul_f16(const __half* d_x, const __half* d_gate, __half* d_out, int64_t n,
                            cudaStream_t stream) {
  if (n <= 0) return;
  SigmoidMulF16Kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(d_x, d_gate, d_out, n);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_adaln_rmsnorm_f16(const __half* d_x, const float* d_norm_w, const float* d_scale,
                              const float* d_shift, __half* d_y, int batch, int tokens,
                              int channels, float eps, cudaStream_t stream) {
  const int rows = batch * tokens;
  if (rows <= 0 || channels <= 0) return;
  AdaLnRmsNormF16Kernel<<<rows, 256, 0, stream>>>(d_x, d_norm_w, d_scale, d_shift, d_y, tokens,
                                                  channels, eps);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_adaln_gated_add_f16(const __half* d_x, const __half* d_residual, const float* d_gate,
                                __half* d_out, int batch, int tokens, int channels,
                                cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(batch) * tokens * channels;
  if (total <= 0) return;
  AdaLnGatedAddF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_x, d_residual, d_gate, d_out, batch, tokens, channels);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_add_channel_emb_nchw_f16(__half* d_x, const __half* d_emb, int B, int C, int HxW,
                                     cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(B) * C * HxW;
  if (total <= 0) return;
  AddChannelEmbNchwF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_x, d_emb, B, C, HxW);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_residual_add_f16(const __half* d_a, const __half* d_b, __half* d_out, int64_t n,
                             cudaStream_t stream) {
  if (n <= 0) return;
  ResidualAddKernel<__half><<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(d_a, d_b, d_out,
                                                                                   n);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_residual_add_f32(const float* d_a, const float* d_b, float* d_out, int64_t n,
                             cudaStream_t stream) {
  if (n <= 0) return;
  ResidualAddKernel<float><<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(d_a, d_b, d_out,
                                                                                  n);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_timestep_embedding_f32(const float* d_timesteps, float* d_out, int batch, int dim,
                                   float max_period, cudaStream_t stream) {
  const int total = batch * (dim / 2);
  if (total <= 0) return;
  TimestepEmbeddingF32Kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_timesteps, d_out, batch,
                                                                      dim, max_period);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_token_pos_embedding_f16(const int32_t* d_ids, const void* d_tok_w,
                                    formats::WeightDType tok_dtype, const void* d_pos_w,
                                    formats::WeightDType pos_dtype, __half* d_out, int total_tokens,
                                    int seq_len, int dim, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(total_tokens) * dim;
  if (total <= 0) return;
  TokenPosEmbeddingF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_ids, d_tok_w, tok_dtype, d_pos_w, pos_dtype, d_out, total_tokens, seq_len, dim);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_nchw_to_blc_f16(const __half* d_nchw, __half* d_blc, int B, int C, int HxW,
                            cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(B) * C * HxW;
  if (total <= 0) return;
  NchwToBlcF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(d_nchw, d_blc, B, C,
                                                                                HxW);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_blc_to_nchw_f16(const __half* d_blc, __half* d_nchw, int B, int C, int HxW,
                            cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(B) * C * HxW;
  if (total <= 0) return;
  BlcToNchwF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(d_blc, d_nchw, B, C,
                                                                                HxW);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_cfg_combine_f32(const float* d_cond_uncond, float* d_eps_out, float cfg_scale,
                            int64_t latent_numel, cudaStream_t stream) {
  if (latent_numel <= 0) return;
  CfgCombineF32Kernel<<<static_cast<int>((latent_numel + 255) / 256), 256, 0, stream>>>(
      d_cond_uncond, d_eps_out, cfg_scale, latent_numel);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_axpby_f32(float alpha, const float* d_x, float beta, const float* d_y, float* d_out,
                      int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  AxpbyF32Kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(alpha, d_x, beta, d_y,
                                                                        d_out, n);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_lokr_left_contract_f16(const __half* d_x, const float* d_w1, __half* d_z, int M, int p,
                                   int q, int s, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(M) * p * s;
  if (total <= 0) return;
  LokrLeftContractF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_x, d_w1, d_z, M, p, q, s);
  BD_CUDA_CHECK(cudaGetLastError());
}

}  // namespace betterdiff::cuda
