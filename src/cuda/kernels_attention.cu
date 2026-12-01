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
// Tiled FlashAttention-2 Forward Kernel (1 Warp = 32 Threads per CTA, Br=16, Bc=16)
//   - Holds Q_tile [16, D_pad] in Tensor Core WMMA fragments across the entire KV loop.
//   - Streams K_tile [16, D_pad] and V_tile [16, D_pad] through SRAM.
//   - Computes exact FP32 online softmax (m_i, l_i) and accumulates O_tile in FP32 SRAM.
//   - Strictly O(N) global memory (zero N x N matrix materialized).
// ============================================================================

template <typename T, int kMaxDTiles>
__global__ __launch_bounds__(32, 8) void FlashAttention2WmmaKernel(
    const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, T* __restrict__ O,
    int batch_size, int seq_q, int seq_kv, int num_heads_q, int num_heads_kv, int head_dim,
    int d_tiles, float softmax_scale, bool is_causal, bool head_major) {
  constexpr int kBr = 16;
  constexpr int kBc = 16;
  constexpr int kMaxDPad = kMaxDTiles * 16;
  constexpr int kLdKv = kMaxDPad + 8;  // Skewed 16-byte aligned stride

  __shared__ __half smem_Q_init[kBr][kLdKv];
  __shared__ __half smem_KV[kBc][kLdKv];
  __shared__ float smem_S[kBr][20];
  __shared__ __half smem_P[kBr][24];
  __shared__ float smem_O[kBr][kMaxDPad + 4];
  __shared__ float smem_m[kBr];
  __shared__ float smem_l[kBr];
  __shared__ float smem_alpha[kBr];

  const int lane = threadIdx.x;  // 0..31
  const int q_tile_idx = blockIdx.x;
  const int bh_q = blockIdx.y;
  const int b = bh_q / num_heads_q;
  const int h_q = bh_q % num_heads_q;
  if (b >= batch_size) {
    return;
  }
  const int gqa_ratio = (num_heads_kv > 0) ? (num_heads_q / num_heads_kv) : 1;
  const int h_kv = (gqa_ratio > 1) ? (h_q / gqa_ratio) : h_q;
  const int q_base = q_tile_idx * kBr;
  const int d_pad = d_tiles * 16;

  // Initialize running softmax statistics and FP32 output accumulator in SRAM.
  if (lane < kBr) {
    smem_m[lane] = -1e30f;
    smem_l[lane] = 0.0f;
  }
  for (int idx = lane; idx < kBr * d_pad; idx += 32) {
    const int r = idx / d_pad;
    const int d = idx % d_pad;
    smem_O[r][d] = 0.0f;
    const int q_idx = q_base + r;
    float qv = 0.0f;
    if (q_idx < seq_q && d < head_dim) {
      const int64_t off =
          AttnElemOffset(b, q_idx, h_q, d, seq_q, num_heads_q, head_dim, head_major);
      if constexpr (std::is_same_v<T, __half>) {
        qv = __half2float(Q[off]) * softmax_scale;
      } else {
        qv = Q[off] * softmax_scale;
      }
    }
    smem_Q_init[r][d] = __float2half(qv);
  }
  __syncwarp();

  // Preload Q_tile into Tensor Core WMMA fragments once.
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[kMaxDTiles];
  #pragma unroll
  for (int dt = 0; dt < kMaxDTiles; ++dt) {
    if (dt < d_tiles) {
      wmma::load_matrix_sync(q_frag[dt], &smem_Q_init[0][dt * 16], kLdKv);
    }
  }
  __syncwarp();

  const int kv_end = is_causal ? (seq_kv < (q_base + kBr) ? seq_kv : (q_base + kBr)) : seq_kv;

  for (int kv_base = 0; kv_base < kv_end; kv_base += kBc) {
    // 1. Load K_tile [16, d_pad] into smem_KV.
    for (int idx = lane; idx < kBc * d_pad; idx += 32) {
      const int c = idx / d_pad;
      const int d = idx % d_pad;
      const int kv_idx = kv_base + c;
      __half kv_val = __float2half(0.0f);
      if (kv_idx < seq_kv && d < head_dim) {
        const int64_t off =
            AttnElemOffset(b, kv_idx, h_kv, d, seq_kv, num_heads_kv, head_dim, head_major);
        if constexpr (std::is_same_v<T, __half>) {
          kv_val = K[off];
        } else {
          kv_val = __float2half(K[off]);
        }
      }
      smem_KV[c][d] = kv_val;
    }
    __syncwarp();

    // 2. Compute S [16, 16] = Q_tile @ K_tile^T on Tensor Cores.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
    wmma::fill_fragment(s_frag, 0.0f);
    #pragma unroll
    for (int dt = 0; dt < kMaxDTiles; ++dt) {
      if (dt < d_tiles) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag;
        wmma::load_matrix_sync(k_frag, &smem_KV[0][dt * 16], kLdKv);
        wmma::mma_sync(s_frag, q_frag[dt], k_frag, s_frag);
      }
    }
    wmma::store_matrix_sync(&smem_S[0][0], s_frag, 20, wmma::mem_row_major);
    __syncwarp();

    // 3. Exact Online Softmax per row r = lane (for lanes 0..15).
    if (lane < kBr) {
      const int r = lane;
      const int q_idx = q_base + r;
      float row_max = -1e30f;
      #pragma unroll
      for (int c = 0; c < kBc; ++c) {
        const int kv_idx = kv_base + c;
        const bool valid = (q_idx < seq_q) && (kv_idx < seq_kv) && (!is_causal || kv_idx <= q_idx);
        const float sv = valid ? smem_S[r][c] : -1e30f;
        smem_S[r][c] = sv;
        row_max = fmaxf(row_max, sv);
      }

      const float m_prev = smem_m[r];
      const float m_new = fmaxf(m_prev, row_max);
      const float alpha = (m_prev <= -1e29f) ? 0.0f : __expf(m_prev - m_new);

      float row_sum = 0.0f;
      #pragma unroll
      for (int c = 0; c < kBc; ++c) {
        const float sv = smem_S[r][c];
        const float p = (sv <= -1e29f || m_new <= -1e29f) ? 0.0f : __expf(sv - m_new);
        smem_P[r][c] = __float2half(p);
        row_sum += p;
      }

      smem_alpha[r] = alpha;
      smem_m[r] = m_new;
      smem_l[r] = alpha * smem_l[r] + row_sum;
    }
    __syncwarp();

    // 4. Load V_tile [16, d_pad] into smem_KV and P_tile [16, 16] into WMMA matrix_a.
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag;
    wmma::load_matrix_sync(p_frag, &smem_P[0][0], 24);

    for (int idx = lane; idx < kBc * d_pad; idx += 32) {
      const int c = idx / d_pad;
      const int d = idx % d_pad;
      const int kv_idx = kv_base + c;
      __half vv = __float2half(0.0f);
      if (kv_idx < seq_kv && d < head_dim) {
        const int64_t off =
            AttnElemOffset(b, kv_idx, h_kv, d, seq_kv, num_heads_kv, head_dim, head_major);
        if constexpr (std::is_same_v<T, __half>) {
          vv = V[off];
        } else {
          vv = __float2half(V[off]);
        }
      }
      smem_KV[c][d] = vv;
    }
    __syncwarp();

    // 5. Rescale smem_O by alpha and accumulate P @ V_tile via Tensor Core WMMA.
    #pragma unroll
    for (int dt = 0; dt < kMaxDTiles; ++dt) {
      if (dt < d_tiles) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
        wmma::fill_fragment(pv_frag, 0.0f);
        wmma::load_matrix_sync(v_frag, &smem_KV[0][dt * 16], kLdKv);
        wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
        wmma::store_matrix_sync(&smem_S[0][0], pv_frag, 20, wmma::mem_row_major);
        __syncwarp();

        #pragma unroll
        for (int idx = lane; idx < 256; idx += 32) {
          const int r = idx >> 4;
          const int col = idx & 15;
          const int d = dt * 16 + col;
          smem_O[r][d] = smem_O[r][d] * smem_alpha[r] + smem_S[r][col];
        }
        __syncwarp();
      }
    }
  }

  // 6. Normalize by 1 / l_i and store output O [B, N_q, H_q, D] (or [B, H_q, N_q, D]).
  for (int idx = lane; idx < kBr * head_dim; idx += 32) {
    const int r = idx / head_dim;
    const int d = idx % head_dim;
    const int q_idx = q_base + r;
    if (q_idx < seq_q) {
      const float inv_l = (smem_l[r] > 1e-20f) ? (1.0f / smem_l[r]) : 0.0f;
      const float val = smem_O[r][d] * inv_l;
      const int64_t off =
          AttnElemOffset(b, q_idx, h_q, d, seq_q, num_heads_q, head_dim, head_major);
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
  dim3 grid((seq_q + 15) / 16, batch_size * num_heads_q);

  if (d_tiles <= 4) {
    // D <= 64 (covers D=40 in SD1.5, D=64 in SDXL/SD3.5/CLIP) -> tiny SRAM, maximum occupancy!
    FlashAttention2WmmaKernel<T, 4><<<grid, 32, 0, stream>>>(
        d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
        d_tiles, softmax_scale, is_causal, head_major);
  } else if (d_tiles <= 8) {
    // D <= 128 (covers D=80 in SD1.5, D=128 in FLUX.1/2, Qwen-Image, Qwen2.5-VL)
    FlashAttention2WmmaKernel<T, 8><<<grid, 32, 0, stream>>>(
        d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
        d_tiles, softmax_scale, is_causal, head_major);
  } else {
    // D <= 160 (covers D=160 in SD1.5 deepest UNet stage)
    FlashAttention2WmmaKernel<T, 10><<<grid, 32, 0, stream>>>(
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
