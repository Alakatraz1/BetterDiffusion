#include "betterdiff/cuda/kernels_vae3d.cuh"

#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/cuda/kernels_vae.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

namespace betterdiff::cuda {

namespace {

template <typename T>
__device__ __forceinline__ __half ToHalf(T v);

template <>
__device__ __forceinline__ __half ToHalf<__half>(__half v) {
  return v;
}

template <>
__device__ __forceinline__ __half ToHalf<float>(float v) {
  return __float2half(v);
}

template <>
__device__ __forceinline__ __half ToHalf<uint16_t>(uint16_t v) {
  __nv_bfloat16 bf;
  *reinterpret_cast<uint16_t*>(&bf) = v;
  return __float2half(__bfloat162float(bf));
}

// Extracts 2D spatial weight slice at temporal offset dt from Conv3d weight [C_out, C_in, kT, kH, kW]
// into dense Conv2d weight [C_out, C_in, kH, kW] FP16.
template <typename SrcT>
__global__ void ExtractConv3dSliceKernel(const SrcT* __restrict__ w3d, __half* __restrict__ w2d,
                                         int C_out, int C_in, int kT, int kH, int kW, int dt) {
  const int64_t khw = static_cast<int64_t>(kH) * kW;
  const int64_t total = static_cast<int64_t>(C_out) * C_in * khw;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int hw = static_cast<int>(idx % khw);
  const int64_t rem = idx / khw;
  const int cin = static_cast<int>(rem % C_in);
  const int cout = static_cast<int>(rem / C_in);

  const int64_t src_idx = (((static_cast<int64_t>(cout) * C_in + cin) * kT + dt) * khw) + hw;
  w2d[idx] = ToHalf<SrcT>(w3d[src_idx]);
}

// Copies a single temporal frame [1, C_in, H, W] from virtual concatenated timeline
// (cache[0..cache_len-1], in[0..T_in-1]) -> NCHW [1, C_in, H, W], or zero if negative!
__global__ void GatherTemporalFrameKernel(const __half* __restrict__ d_in,
                                          const __half* __restrict__ d_cache_in, int cache_len,
                                          int C_in, int T_in, int HW, int t_virtual,
                                          __half* __restrict__ d_frame_out) {
  const int64_t total = static_cast<int64_t>(C_in) * HW;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int hw = static_cast<int>(idx % HW);
  const int c = static_cast<int>(idx / HW);

  if (t_virtual < 0) {
    const int cache_idx = cache_len + t_virtual;
    if (d_cache_in != nullptr && cache_idx >= 0 && cache_idx < cache_len) {
      d_frame_out[idx] =
          d_cache_in[(static_cast<int64_t>(c) * cache_len + cache_idx) * HW + hw];
    } else {
      d_frame_out[idx] = __float2half(0.0f);
    }
  } else if (t_virtual < T_in) {
    d_frame_out[idx] = d_in[(static_cast<int64_t>(c) * T_in + t_virtual) * HW + hw];
  } else {
    d_frame_out[idx] = __float2half(0.0f);
  }
}

// Adds NCHW [1, C_out, HW_out] into frame t_out of NCDHW [1, C_out, T_out, HW_out].
__global__ void ScatterAccumNchwToNcdhwKernel(const __half* __restrict__ src_nchw,
                                              __half* __restrict__ dst_ncdhw, int C_out,
                                              int T_out, int HW_out, int t_out, bool overwrite) {
  const int64_t total = static_cast<int64_t>(C_out) * HW_out;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int hw = static_cast<int>(idx % HW_out);
  const int c = static_cast<int>(idx / HW_out);
  const int64_t dst_idx = (static_cast<int64_t>(c) * T_out + t_out) * HW_out + hw;
  if (overwrite) {
    dst_ncdhw[dst_idx] = src_nchw[idx];
  } else {
    dst_ncdhw[dst_idx] = __float2half(__half2float(dst_ncdhw[dst_idx]) + __half2float(src_nchw[idx]));
  }
}

// Updates trailing causal history cache [1, C, next_len, HW] from prev_cache + d_in.
// Race-free for in-place updates (d_prev_cache == d_next_cache): 1 thread per (c, hw) reads all
// needed prev/in values into registers before writing d_next_cache!
__global__ void UpdateCausalCacheKernel(const __half* __restrict__ d_in,
                                        const __half* __restrict__ d_prev_cache, int prev_len,
                                        __half* __restrict__ d_next_cache, int next_len, int C,
                                        int T_in, int HW) {
  const int64_t total = static_cast<int64_t>(C) * HW;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int hw = static_cast<int>(idx % HW);
  const int c = static_cast<int>(idx / HW);

  __half vals[4];
  const int capped = (next_len <= 4) ? next_len : 4;
  for (int t_dst = 0; t_dst < capped; ++t_dst) {
    const int t_virtual = T_in - next_len + t_dst;
    __half v = __float2half(0.0f);
    if (t_virtual >= 0 && t_virtual < T_in) {
      v = d_in[(static_cast<int64_t>(c) * T_in + t_virtual) * HW + hw];
    } else if (t_virtual < 0 && d_prev_cache != nullptr) {
      const int p_idx = prev_len + t_virtual;
      if (p_idx >= 0 && p_idx < prev_len) {
        v = d_prev_cache[(static_cast<int64_t>(c) * prev_len + p_idx) * HW + hw];
      }
    }
    vals[t_dst] = v;
  }
  for (int t_dst = 0; t_dst < capped; ++t_dst) {
    d_next_cache[(static_cast<int64_t>(c) * next_len + t_dst) * HW + hw] = vals[t_dst];
  }
}

__global__ void ChannelRmsNorm3dF16Kernel(const __half* __restrict__ in,
                                          const float* __restrict__ gamma,
                                          const float* __restrict__ bias, __half* __restrict__ out,
                                          int C, int THW, float eps) {
  const int pos = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pos >= THW) return;

  float sq = 0.0f;
  for (int c = 0; c < C; ++c) {
    float v = __half2float(in[static_cast<int64_t>(c) * THW + pos]);
    sq += v * v;
  }
  const float inv_rms = rsqrtf(sq / static_cast<float>(C) + eps);
  for (int c = 0; c < C; ++c) {
    float v = __half2float(in[static_cast<int64_t>(c) * THW + pos]) * inv_rms;
    if (gamma != nullptr) v *= gamma[c];
    if (bias != nullptr) v += bias[c];
    out[static_cast<int64_t>(c) * THW + pos] = __float2half(v);
  }
}

__global__ void SpatialUpsample2x3dF16Kernel(const __half* __restrict__ in,
                                             __half* __restrict__ out, int C, int T, int H, int W) {
  const int H2 = H * 2;
  const int W2 = W * 2;
  const int64_t total = static_cast<int64_t>(C) * T * H2 * W2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int x2 = static_cast<int>(idx % W2);
  int64_t rem = idx / W2;
  const int y2 = static_cast<int>(rem % H2);
  rem /= H2;
  const int t = static_cast<int>(rem % T);
  const int c = static_cast<int>(rem / T);

  const int y = y2 >> 1;
  const int x = x2 >> 1;
  out[idx] = in[((static_cast<int64_t>(c) * T + t) * H + y) * W + x];
}

__global__ void TemporalShuffle2xF16Kernel(const __half* __restrict__ in, __half* __restrict__ out,
                                           int C_out, int T, int HW) {
  // in: [2, C_out, T, HW] -> out: [C_out, T, 2, HW] == [C_out, 2*T, HW]
  const int64_t total = static_cast<int64_t>(C_out) * T * 2 * HW;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int hw = static_cast<int>(idx % HW);
  int64_t rem = idx / HW;
  const int t2 = static_cast<int>(rem % (T * 2));
  const int c = static_cast<int>(rem / (T * 2));

  const int t = t2 >> 1;
  const int sub = t2 & 1;  // 0 or 1
  const int64_t in_idx = (((static_cast<int64_t>(sub) * C_out + c) * T) + t) * HW + hw;
  out[idx] = in[in_idx];
}

// Extracts single frame `t_idx` from NCDHW [1, C, T, HW] -> NCHW [1, C, HW].
__global__ void ExtractNcdhwFrameF16Kernel(const __half* __restrict__ src_ncdhw,
                                           __half* __restrict__ dst_nchw, int C, int T, int HW,
                                           int t_idx) {
  const int64_t total = static_cast<int64_t>(C) * HW;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int hw = static_cast<int>(idx % HW);
  const int c = static_cast<int>(idx / HW);
  dst_nchw[idx] = src_ncdhw[(static_cast<int64_t>(c) * T + t_idx) * HW + hw];
}

// Per-frame 1-head self-attention for Wan VAE mid block (shared-memory K/V tiled, 8 warps/CTA).
// qkv is NCHW [1, 3*C, T, HW]; out is [1, C, T, HW]. Supports C <= 512 cleanly in 32KB SMEM.
__global__ void WanVaeMidAttnTiledF16Kernel(const __half* __restrict__ qkv,
                                            __half* __restrict__ out, int C, int T, int HW,
                                            float scale) {
  __shared__ __half s_K[16][512];
  __shared__ __half s_V[16][512];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_pos = static_cast<int>(blockIdx.x) * 8 + warp;
  const int t = static_cast<int>(blockIdx.y);
  if (t >= T) return;

  float q_reg[16] = {0.0f};
  float o_reg[16] = {0.0f};
  if (q_pos < HW) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + i * 32;
      if (c < C) {
        q_reg[i] = __half2float(qkv[(static_cast<int64_t>(c) * T + t) * HW + q_pos]) * scale;
      }
    }
  }

  float m_prev = -1e30f;
  float l_prev = 0.0f;
  const int kv_sub = threadIdx.x & 15;
  const int c_start = threadIdx.x >> 4;

  for (int kv_base = 0; kv_base < HW; kv_base += 16) {
    const int tile_len = min(16, HW - kv_base);
    if (kv_sub < tile_len) {
      const int kv = kv_base + kv_sub;
      for (int c = c_start; c < C; c += 16) {
        s_K[kv_sub][c] = qkv[(static_cast<int64_t>(C + c) * T + t) * HW + kv];
        s_V[kv_sub][c] = qkv[(static_cast<int64_t>(2 * C + c) * T + t) * HW + kv];
      }
    }
    __syncthreads();

    if (q_pos < HW) {
      for (int k = 0; k < tile_len; ++k) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int c = lane + i * 32;
          if (c < C) {
            dot += q_reg[i] * __half2float(s_K[k][c]);
          }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        const float s = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float m_new = fmaxf(m_prev, s);
        const float alpha = (m_prev <= -1e29f) ? 0.0f : __expf(m_prev - m_new);
        const float p = __expf(s - m_new);
        l_prev = alpha * l_prev + p;
        m_prev = m_new;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int c = lane + i * 32;
          if (c < C) {
            o_reg[i] = o_reg[i] * alpha + p * __half2float(s_V[k][c]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (q_pos < HW) {
    const float inv_l = (l_prev > 1e-20f) ? (1.0f / l_prev) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + i * 32;
      if (c < C) {
        out[(static_cast<int64_t>(c) * T + t) * HW + q_pos] = __float2half(o_reg[i] * inv_l);
      }
    }
  }
}

// Per-frame 1-head self-attention fallback for C > 512.
__global__ void WanVaeMidAttnF16Kernel(const __half* __restrict__ qkv, __half* __restrict__ out,
                                       int C, int T, int HW, float scale) {
  const int t = blockIdx.y;
  const int q_pos = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31
  if (t >= T || q_pos >= HW) return;

  const int64_t thw = static_cast<int64_t>(T) * HW;
  // C <= 512 typically in Wan VAE -> max 16 floats/lane
  float q_reg[16] = {0.0f};
  float o_reg[16] = {0.0f};
  for (int i = 0; i < 16; ++i) {
    const int c = lane + i * 32;
    if (c < C) {
      q_reg[i] = __half2float(qkv[(static_cast<int64_t>(c) * T + t) * HW + q_pos]) * scale;
    }
  }

  float m_prev = -1e30f;
  float l_prev = 0.0f;

  for (int kv = 0; kv < HW; ++kv) {
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + i * 32;
      if (c < C) {
        const float k_val =
            __half2float(qkv[(static_cast<int64_t>(C + c) * T + t) * HW + kv]);
        dot += q_reg[i] * k_val;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    const float s = __shfl_sync(0xFFFFFFFFu, dot, 0);
    const float m_new = fmaxf(m_prev, s);
    const float alpha = (m_prev <= -1e29f) ? 0.0f : __expf(m_prev - m_new);
    const float p = __expf(s - m_new);
    l_prev = alpha * l_prev + p;
    m_prev = m_new;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + i * 32;
      if (c < C) {
        const float v_val =
            __half2float(qkv[(static_cast<int64_t>(2 * C + c) * T + t) * HW + kv]);
        o_reg[i] = o_reg[i] * alpha + p * v_val;
      }
    }
  }

  const float inv_l = (l_prev > 1e-20f) ? (1.0f / l_prev) : 0.0f;
  for (int i = 0; i < 16; ++i) {
    const int c = lane + i * 32;
    if (c < C) {
      (void)thw;
      out[(static_cast<int64_t>(c) * T + t) * HW + q_pos] = __float2half(o_reg[i] * inv_l);
    }
  }
}

__global__ void BuildRopePosIds3dKernel(int32_t* __restrict__ pos_ids, int T_lat, int H_p,
                                        int W_p) {
  const int64_t total = static_cast<int64_t>(T_lat) * H_p * W_p;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int wp = static_cast<int>(idx % W_p);
  const int64_t rem = idx / W_p;
  const int hp = static_cast<int>(rem % H_p);
  const int tp = static_cast<int>(rem / H_p);

  pos_ids[idx * 3 + 0] = tp;
  pos_ids[idx * 3 + 1] = hp;
  pos_ids[idx * 3 + 2] = wp;
}

}  // namespace

void launch_extract_conv3d_slice_f16(const void* d_weight, formats::WeightDType weight_dtype,
                                     __half* d_weight_slice_f16, int C_out, int C_in, int kT,
                                     int kH, int kW, int dt, cudaStream_t stream) {
  const int64_t w_slice_elems = static_cast<int64_t>(C_out) * C_in * kH * kW;
  const int w_blocks = static_cast<int>((w_slice_elems + 255) / 256);
  if (weight_dtype == formats::WeightDType::BF16) {
    ExtractConv3dSliceKernel<uint16_t><<<w_blocks, 256, 0, stream>>>(
        static_cast<const uint16_t*>(d_weight), d_weight_slice_f16, C_out, C_in, kT, kH, kW, dt);
  } else if (weight_dtype == formats::WeightDType::F32) {
    ExtractConv3dSliceKernel<float><<<w_blocks, 256, 0, stream>>>(
        static_cast<const float*>(d_weight), d_weight_slice_f16, C_out, C_in, kT, kH, kW, dt);
  } else {
    ExtractConv3dSliceKernel<__half><<<w_blocks, 256, 0, stream>>>(
        static_cast<const __half*>(d_weight), d_weight_slice_f16, C_out, C_in, kT, kH, kW, dt);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_extract_ncdhw_frame_f16(const __half* d_ncdhw, __half* d_nchw_frame, int C, int T,
                                    int HW, int t_idx, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(C) * HW;
  if (total <= 0) return;
  ExtractNcdhwFrameF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_ncdhw, d_nchw_frame, C, T, HW, t_idx);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_insert_ncdhw_frame_f16(const __half* d_nchw_frame, __half* d_ncdhw, int C, int T,
                                   int HW, int t_idx, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(C) * HW;
  if (total <= 0) return;
  ScatterAccumNchwToNcdhwKernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_nchw_frame, d_ncdhw, C, T, HW, t_idx, /*overwrite=*/true);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_causal_conv3d_f16(const __half* d_in, const void* d_weight,
                              formats::WeightDType weight_dtype, const void* d_bias,
                              formats::WeightDType bias_dtype, const __half* d_cache_in,
                              __half* d_cache_out, int cache_len, __half* d_out,
                              __half* d_weight_slice_f16, __half* d_tmp_frame_f16, int C_in,
                              int T_in, int H, int W, int C_out, int kT, int kH, int kW,
                              int stride_t, int stride_hw, int pad_t, int pad_hw,
                              cudaStream_t stream, bool cache_is_zero) {
  const int HW_in = H * W;
  const int H_out = (H + 2 * pad_hw - kH) / stride_hw + 1;
  const int W_out = (W + 2 * pad_hw - kW) / stride_hw + 1;
  const int HW_out = H_out * W_out;
  const int T_out = std::max(1, (T_in + pad_t - kT) / stride_t + 1);

  const int64_t in_frame_elems = static_cast<int64_t>(C_in) * HW_in;
  const int64_t out_frame_elems = static_cast<int64_t>(C_out) * HW_out;
  __half* d_in_frame = d_tmp_frame_f16;
  __half* d_out_frame = d_tmp_frame_f16 + in_frame_elems;
  const bool no_history = (d_cache_in == nullptr || cache_len <= 0 || cache_is_zero);

  bool wrote_out = false;
  for (int dt = 0; dt < kT; ++dt) {
    // Skip temporal kernel slices whose inputs across all output frames are identically zero.
    bool any_nonzero_frame = false;
    for (int t_out = 0; t_out < T_out; ++t_out) {
      const int tv = t_out * stride_t + dt - pad_t;
      if ((tv >= 0 && tv < T_in) || (tv < 0 && !no_history && (cache_len + tv) >= 0)) {
        any_nonzero_frame = true;
        break;
      }
    }
    if (!any_nonzero_frame) continue;

    launch_extract_conv3d_slice_f16(d_weight, weight_dtype, d_weight_slice_f16, C_out, C_in, kT, kH,
                                    kW, dt, stream);

    const void* pass_bias = (!wrote_out) ? d_bias : nullptr;
    const bool overwrite = !wrote_out;
    wrote_out = true;

    for (int t_out = 0; t_out < T_out; ++t_out) {
      const int t_virtual = t_out * stride_t + dt - pad_t;
      const __half* frame_ptr = nullptr;
      if (T_in == 1 && t_virtual == 0) {
        // Fast path: [1, C_in, 1, HW_in] is layout-identical to [1, C_in, HW_in] NCHW.
        frame_ptr = d_in;
      } else {
        const int g_blocks = static_cast<int>((in_frame_elems + 255) / 256);
        GatherTemporalFrameKernel<<<g_blocks, 256, 0, stream>>>(
            d_in, d_cache_in, cache_len, C_in, T_in, HW_in, t_virtual, d_in_frame);
        frame_ptr = d_in_frame;
      }

      launch_conv2d_nchw_f16(frame_ptr, d_weight_slice_f16, formats::WeightDType::F16, pass_bias,
                             bias_dtype, d_out_frame, 1, C_in, H, W, C_out, kH, kW, stride_hw,
                             pad_hw, stream);

      if (T_out == 1 && t_out == 0 && overwrite) {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_out, d_out_frame, out_frame_elems * sizeof(__half),
                                      cudaMemcpyDeviceToDevice, stream));
      } else {
        const int s_blocks = static_cast<int>((out_frame_elems + 255) / 256);
        ScatterAccumNchwToNcdhwKernel<<<s_blocks, 256, 0, stream>>>(
            d_out_frame, d_out, C_out, T_out, HW_out, t_out, overwrite);
      }
    }
  }

  if (d_cache_out != nullptr && cache_len > 0) {
    launch_update_causal_cache_f16(d_in, no_history ? nullptr : d_cache_in, cache_len, d_cache_out,
                                   cache_len, C_in, T_in, HW_in, stream);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_channel_rmsnorm_3d_f16(const __half* d_in, const float* d_gamma, const float* d_bias,
                                   __half* d_out, int C, int T_H_W, float eps,
                                   cudaStream_t stream) {
  if (T_H_W <= 0 || C <= 0) return;
  const int blocks = (T_H_W + 255) / 256;
  ChannelRmsNorm3dF16Kernel<<<blocks, 256, 0, stream>>>(d_in, d_gamma, d_bias, d_out, C, T_H_W,
                                                         eps);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_spatial_upsample_2x_3d_f16(const __half* d_in, __half* d_out, int C, int T, int H,
                                       int W, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(C) * T * (H * 2) * (W * 2);
  if (total <= 0) return;
  SpatialUpsample2x3dF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_in, d_out, C, T, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_temporal_shuffle_2x_f16(const __half* d_in, __half* d_out, int C_out, int T, int H,
                                    int W, cudaStream_t stream) {
  const int HW = H * W;
  const int64_t total = static_cast<int64_t>(C_out) * T * 2 * HW;
  if (total <= 0) return;
  TemporalShuffle2xF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_in, d_out, C_out, T, HW);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_update_causal_cache_f16(const __half* d_in, const __half* d_prev_cache, int prev_len,
                                    __half* d_next_cache, int next_len, int C, int T_in, int HW,
                                    cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(C) * HW;
  if (total <= 0 || next_len <= 0) return;
  UpdateCausalCacheKernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_in, d_prev_cache, prev_len, d_next_cache, next_len, C, T_in, HW);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_wan_vae_mid_attn_f16(const __half* d_qkv_nchw_3c, __half* d_out_nchw, int C, int T,
                                  int HW, cudaStream_t stream) {
  if (HW <= 0 || T <= 0 || C <= 0) return;
  const float scale = rsqrtf(static_cast<float>(C));
  if (C <= 512) {
    dim3 grid(static_cast<unsigned>((HW + 7) / 8), static_cast<unsigned>(T), 1);
    WanVaeMidAttnTiledF16Kernel<<<grid, 256, 0, stream>>>(d_qkv_nchw_3c, d_out_nchw, C, T, HW,
                                                          scale);
  } else {
    dim3 grid(static_cast<unsigned>(HW), static_cast<unsigned>(T), 1);
    WanVaeMidAttnF16Kernel<<<grid, 32, 0, stream>>>(d_qkv_nchw_3c, d_out_nchw, C, T, HW, scale);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_build_rope_pos_ids_3d(int32_t* d_pos_ids, int T_lat, int H_p, int W_p,
                                  cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(T_lat) * H_p * W_p;
  if (total <= 0) return;
  BuildRopePosIds3dKernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_pos_ids, T_lat, H_p, W_p);
  BD_CUDA_CHECK(cudaGetLastError());
}

}  // namespace betterdiff::cuda
