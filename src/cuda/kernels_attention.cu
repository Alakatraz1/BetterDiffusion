#include "betterdiff/cuda/kernels_attention.cuh"

#include "betterdiff/core/arena.hpp"

#include <mma.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace betterdiff::cuda {

using namespace nvcuda;

namespace {

// Helper to compute flat index into either:
//   head_major == true:  [B, H, N, D] -> (((b * num_heads + h) * seq_len + s) * head_dim + d)
//   head_major == false: [B, N, H, D] -> (((b * seq_len + s) * num_heads + h) * head_dim + d)
__device__ __forceinline__ int64_t AttnElemOffset(int b, int s, int h, int d, int seq_len,
                                                  int num_heads, int head_dim, bool head_major) {
  if (head_major) {
    return ((static_cast<int64_t>(b) * num_heads + h) * seq_len + s) * head_dim + d;
  }
  return ((static_cast<int64_t>(b) * seq_len + s) * num_heads + h) * head_dim + d;
}

// ============================================================================
// Multi-Warp Tiled FlashAttention-2 Forward Kernel
//   - kNumWarps warps/CTA (Br = kNumWarps * 16, Bc = 32)
//   - All warps share cooperatively loaded K_tile[32, D] & V_tile[32, D] in SRAM
//     with vectorized 128-bit (uint4) coalesced loads (2x-4x less KV memory traffic)
//   - Holds each warp's Q_tile[16, D] in Tensor Core WMMA fragments across the KV loop
//   - Exact FP32 online softmax (m_i, l_i) with O(N) global memory complexity
// ============================================================================

template <typename T, int kMaxDTiles, int kNumWarps>
__global__ __launch_bounds__(kNumWarps * 32, 2) void FlashAttention2WmmaKernel(
    const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, T* __restrict__ O,
    int batch_size, int seq_q, int seq_kv, int num_heads_q, int num_heads_kv, int head_dim,
    int d_tiles, float softmax_scale, bool is_causal, bool head_major) {
  constexpr int kBr = kNumWarps * 16;
  constexpr int kBc = 32;
  constexpr int kMaxDPad = kMaxDTiles * 16;
  constexpr int kLdKv = kMaxDPad + 8;  // Skewed 16-byte aligned stride
  constexpr int kThreads = kNumWarps * 32;

  __shared__ __half smem_KV[kBc][kLdKv];
  __shared__ float smem_S[kNumWarps][16][36];
  __shared__ __half smem_P[kNumWarps][16][40];
  __shared__ float smem_O[kNumWarps][16][kMaxDPad + 4];
  __shared__ float smem_m[kNumWarps][16];
  __shared__ float smem_l[kNumWarps][16];
  __shared__ float smem_alpha[kNumWarps][16];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int q_tile_idx = blockIdx.x;
  const int bh_q = blockIdx.y;
  const int b = bh_q / num_heads_q;
  const int h_q = bh_q % num_heads_q;
  if (b >= batch_size) {
    return;
  }
  const int gqa_ratio = (num_heads_kv > 0) ? (num_heads_q / num_heads_kv) : 1;
  const int h_kv = (gqa_ratio > 1) ? (h_q / gqa_ratio) : h_q;
  const int block_q_base = q_tile_idx * kBr;
  const int warp_q_base = block_q_base + warp_id * 16;
  const int d_pad = d_tiles * 16;
  const int64_t q_row_stride = head_major ? static_cast<int64_t>(head_dim)
                                          : static_cast<int64_t>(num_heads_q) * head_dim;
  const int64_t kv_row_stride = head_major ? static_cast<int64_t>(head_dim)
                                           : static_cast<int64_t>(num_heads_kv) * head_dim;
  const int64_t q_bh_base = head_major
                                ? (static_cast<int64_t>(b) * num_heads_q + h_q) * seq_q * head_dim
                                : (static_cast<int64_t>(b) * seq_q * num_heads_q + h_q) * head_dim;
  const int64_t kv_bh_base =
      head_major ? (static_cast<int64_t>(b) * num_heads_kv + h_kv) * seq_kv * head_dim
                 : (static_cast<int64_t>(b) * seq_kv * num_heads_kv + h_kv) * head_dim;

  // Initialize running softmax stats and FP32 output accumulator in SRAM.
  if (lane < 16) {
    smem_m[warp_id][lane] = -1e30f;
    smem_l[warp_id][lane] = 0.0f;
  }
  for (int idx = lane; idx < 16 * d_pad; idx += 32) {
    const int r = idx / d_pad;
    const int d = idx % d_pad;
    smem_O[warp_id][r][d] = 0.0f;
  }

  // Preload each warp's Q_tile [16, d_pad] into WMMA fragments using smem_KV as staging
  // (2 warps at a time since smem_KV holds 32 rows).
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[kMaxDTiles];
  for (int wg = 0; wg < kNumWarps; wg += 2) {
    if (warp_id == wg || warp_id == wg + 1) {
      const int row_off = (warp_id - wg) * 16;
      for (int idx = lane; idx < 16 * d_pad; idx += 32) {
        const int r = idx / d_pad;
        const int d = idx % d_pad;
        const int q_idx = warp_q_base + r;
        float qv = 0.0f;
        if (q_idx < seq_q && d < head_dim) {
          const int64_t off = q_bh_base + q_idx * q_row_stride + d;
          if constexpr (std::is_same_v<T, __half>) {
            qv = __half2float(Q[off]) * softmax_scale;
          } else {
            qv = Q[off] * softmax_scale;
          }
        }
        smem_KV[row_off + r][d] = __float2half(qv);
      }
      __syncwarp();
      #pragma unroll
      for (int dt = 0; dt < kMaxDTiles; ++dt) {
        if (dt < d_tiles) {
          wmma::load_matrix_sync(q_frag[dt], &smem_KV[row_off][dt * 16], kLdKv);
        }
      }
    }
    __syncthreads();
  }

  const int kv_end = is_causal ? (seq_kv < (block_q_base + kBr) ? seq_kv : (block_q_base + kBr))
                               : seq_kv;
  const bool fast_vec8 = std::is_same_v<T, __half> && ((head_dim & 7) == 0);
  const int d_vecs = d_pad >> 3;

  for (int kv_base = 0; kv_base < kv_end; kv_base += kBc) {
    // 1. Cooperatively load K_tile [32, d_pad] into smem_KV across all threads.
    if (fast_vec8) {
      const int total_vecs = kBc * d_vecs;
      for (int vidx = tid; vidx < total_vecs; vidx += kThreads) {
        const int c = vidx / d_vecs;
        const int d = (vidx % d_vecs) << 3;
        const int kv_idx = kv_base + c;
        uint4 val{0, 0, 0, 0};
        if (kv_idx < seq_kv && d < head_dim) {
          val = *reinterpret_cast<const uint4*>(K + kv_bh_base + kv_idx * kv_row_stride + d);
        }
        *reinterpret_cast<uint4*>(&smem_KV[c][d]) = val;
      }
    } else {
      for (int idx = tid; idx < kBc * d_pad; idx += kThreads) {
        const int c = idx / d_pad;
        const int d = idx % d_pad;
        const int kv_idx = kv_base + c;
        __half kv_val = __float2half(0.0f);
        if (kv_idx < seq_kv && d < head_dim) {
          const int64_t off = kv_bh_base + kv_idx * kv_row_stride + d;
          if constexpr (std::is_same_v<T, __half>) {
            kv_val = K[off];
          } else {
            kv_val = __float2half(K[off]);
          }
        }
        smem_KV[c][d] = kv_val;
      }
    }
    __syncthreads();

    // 2. Each warp computes S [16, 32] = Q_warp @ K_tile^T on Tensor Cores (2 x 16x16 blocks).
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[2];
    wmma::fill_fragment(s_frag[0], 0.0f);
    wmma::fill_fragment(s_frag[1], 0.0f);
    #pragma unroll
    for (int dt = 0; dt < kMaxDTiles; ++dt) {
      if (dt < d_tiles) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag0, k_frag1;
        wmma::load_matrix_sync(k_frag0, &smem_KV[0][dt * 16], kLdKv);
        wmma::load_matrix_sync(k_frag1, &smem_KV[16][dt * 16], kLdKv);
        wmma::mma_sync(s_frag[0], q_frag[dt], k_frag0, s_frag[0]);
        wmma::mma_sync(s_frag[1], q_frag[dt], k_frag1, s_frag[1]);
      }
    }
    wmma::store_matrix_sync(&smem_S[warp_id][0][0], s_frag[0], 36, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem_S[warp_id][0][16], s_frag[1], 36, wmma::mem_row_major);
    __syncwarp();

    // 3. Exact Online Softmax per row r = lane (lanes 0..15) across Bc = 32 keys.
    if (lane < 16) {
      const int r = lane;
      const int q_idx = warp_q_base + r;
      float row_max = -1e30f;
      #pragma unroll
      for (int c = 0; c < kBc; ++c) {
        const int kv_idx = kv_base + c;
        const bool valid = (q_idx < seq_q) && (kv_idx < seq_kv) && (!is_causal || kv_idx <= q_idx);
        const float sv = valid ? smem_S[warp_id][r][c] : -1e30f;
        smem_S[warp_id][r][c] = sv;
        row_max = fmaxf(row_max, sv);
      }

      const float m_prev = smem_m[warp_id][r];
      const float m_new = fmaxf(m_prev, row_max);
      const float alpha = (m_prev <= -1e29f) ? 0.0f : __expf(m_prev - m_new);

      float row_sum = 0.0f;
      #pragma unroll
      for (int c = 0; c < kBc; ++c) {
        const float sv = smem_S[warp_id][r][c];
        const float p = (sv <= -1e29f || m_new <= -1e29f) ? 0.0f : __expf(sv - m_new);
        smem_P[warp_id][r][c] = __float2half(p);
        row_sum += p;
      }

      smem_alpha[warp_id][r] = alpha;
      smem_m[warp_id][r] = m_new;
      smem_l[warp_id][r] = alpha * smem_l[warp_id][r] + row_sum;
    }
    __syncthreads();

    // 4. Cooperatively load V_tile [32, d_pad] into smem_KV across all threads.
    if (fast_vec8) {
      const int total_vecs = kBc * d_vecs;
      for (int vidx = tid; vidx < total_vecs; vidx += kThreads) {
        const int c = vidx / d_vecs;
        const int d = (vidx % d_vecs) << 3;
        const int kv_idx = kv_base + c;
        uint4 val{0, 0, 0, 0};
        if (kv_idx < seq_kv && d < head_dim) {
          val = *reinterpret_cast<const uint4*>(V + kv_bh_base + kv_idx * kv_row_stride + d);
        }
        *reinterpret_cast<uint4*>(&smem_KV[c][d]) = val;
      }
    } else {
      for (int idx = tid; idx < kBc * d_pad; idx += kThreads) {
        const int c = idx / d_pad;
        const int d = idx % d_pad;
        const int kv_idx = kv_base + c;
        __half vv = __float2half(0.0f);
        if (kv_idx < seq_kv && d < head_dim) {
          const int64_t off = kv_bh_base + kv_idx * kv_row_stride + d;
          if constexpr (std::is_same_v<T, __half>) {
            vv = V[off];
          } else {
            vv = __float2half(V[off]);
          }
        }
        smem_KV[c][d] = vv;
      }
    }
    __syncthreads();

    // 5. Load P_tile [16, 32] into two WMMA matrix_a fragments and accumulate P @ V on Tensor Cores.
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag0, p_frag1;
    wmma::load_matrix_sync(p_frag0, &smem_P[warp_id][0][0], 40);
    wmma::load_matrix_sync(p_frag1, &smem_P[warp_id][0][16], 40);

    #pragma unroll
    for (int dt = 0; dt < kMaxDTiles; ++dt) {
      if (dt < d_tiles) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag0, v_frag1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
        wmma::fill_fragment(pv_frag, 0.0f);
        wmma::load_matrix_sync(v_frag0, &smem_KV[0][dt * 16], kLdKv);
        wmma::load_matrix_sync(v_frag1, &smem_KV[16][dt * 16], kLdKv);
        wmma::mma_sync(pv_frag, p_frag0, v_frag0, pv_frag);
        wmma::mma_sync(pv_frag, p_frag1, v_frag1, pv_frag);
        wmma::store_matrix_sync(&smem_S[warp_id][0][0], pv_frag, 36, wmma::mem_row_major);
        __syncwarp();

        #pragma unroll
        for (int idx = lane; idx < 256; idx += 32) {
          const int r = idx >> 4;
          const int col = idx & 15;
          const int d = dt * 16 + col;
          smem_O[warp_id][r][d] =
              smem_O[warp_id][r][d] * smem_alpha[warp_id][r] + smem_S[warp_id][r][col];
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }

  // 6. Normalize by 1 / l_i and store output O [B, N_q, H_q, D] (or [B, H_q, N_q, D]).
  for (int idx = lane; idx < 16 * head_dim; idx += 32) {
    const int r = idx / head_dim;
    const int d = idx % head_dim;
    const int q_idx = warp_q_base + r;
    if (q_idx < seq_q) {
      const float lval = smem_l[warp_id][r];
      const float inv_l = (lval > 1e-20f) ? (1.0f / lval) : 0.0f;
      const float val = smem_O[warp_id][r][d] * inv_l;
      const int64_t off = q_bh_base + q_idx * q_row_stride + d;
      if constexpr (std::is_same_v<T, __half>) {
        O[off] = __float2half(val);
      } else {
        O[off] = val;
      }
    }
  }
}

template <typename T>
void DispatchFlashAttention(const T* d_Q, const T* d_K, const T* d_V, T* d_O, int batch_size,
                            int seq_q, int seq_kv, int num_heads_q, int num_heads_kv, int head_dim,
                            float softmax_scale, bool is_causal, bool head_major,
                            cudaStream_t stream) {
  if (batch_size <= 0 || seq_q <= 0 || seq_kv <= 0 || num_heads_q <= 0 || head_dim <= 0) {
    return;
  }
  const int d_tiles = (head_dim + 15) / 16;

  if (d_tiles <= 4) {
    // D <= 64 (SD1.5 D=40, SDXL/SD3.5/CLIP D=64) -> 4 warps (Br=64, Bc=32), 36.4 KB SMEM
    dim3 grid((seq_q + 63) / 64, batch_size * num_heads_q);
    FlashAttention2WmmaKernel<T, 4, 4><<<grid, 128, 0, stream>>>(
        d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
        d_tiles, softmax_scale, is_causal, head_major);
  } else if (d_tiles <= 8) {
    // D <= 128 (SD1.5 D=80, FLUX.1/2, Qwen-Image, Qwen2.5-VL D=128) -> 2 warps (Br=32, Bc=32), 32.8 KB SMEM
    dim3 grid((seq_q + 31) / 32, batch_size * num_heads_q);
    FlashAttention2WmmaKernel<T, 8, 2><<<grid, 64, 0, stream>>>(
        d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
        d_tiles, softmax_scale, is_causal, head_major);
  } else {
    // D <= 160 (SD1.5 deepest UNet stage) -> 2 warps (Br=32, Bc=32), 38.9 KB SMEM
    dim3 grid((seq_q + 31) / 32, batch_size * num_heads_q);
    FlashAttention2WmmaKernel<T, 10, 2><<<grid, 64, 0, stream>>>(
        d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
        d_tiles, softmax_scale, is_causal, head_major);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launch_flash_attention_f16(const __half* d_Q, const __half* d_K, const __half* d_V,
                                __half* d_O, int batch_size, int seq_q, int seq_kv, int num_heads_q,
                                int num_heads_kv, int head_dim, float softmax_scale, bool is_causal,
                                bool head_major, cudaStream_t stream) {
  DispatchFlashAttention<__half>(d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q,
                                 num_heads_kv, head_dim, softmax_scale, is_causal, head_major,
                                 stream);
}

void launch_flash_attention_f32(const float* d_Q, const float* d_K, const float* d_V, float* d_O,
                                int batch_size, int seq_q, int seq_kv, int num_heads_q,
                                int num_heads_kv, int head_dim, float softmax_scale, bool is_causal,
                                bool head_major, cudaStream_t stream) {
  DispatchFlashAttention<float>(d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q,
                                num_heads_kv, head_dim, softmax_scale, is_causal, head_major,
                                stream);
}

}  // namespace betterdiff::cuda
