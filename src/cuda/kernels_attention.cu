#include "betterdiff/cuda/kernels_attention.cuh"

#include "betterdiff/core/arena.hpp"

#include <mma.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace betterdiff::cuda {

using namespace nvcuda;

namespace {

template <typename T, int kMaxDTiles, int kNumWarps>
__global__ __launch_bounds__(kNumWarps * 32, 2) void FlashAttention2WmmaKernel(
    const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, T* __restrict__ O,
    int batch_size, int seq_q, int seq_kv, int num_heads_q, int num_heads_kv, int head_dim,
    int d_tiles, float softmax_scale, bool is_causal, bool head_major);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t SmemPtrToU32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void CpAsync16B(void* smem_dst, const void* gmem_src) {
  uint32_t s = SmemPtrToU32(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void CpAsyncCommitGroup() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kWaitN>
__device__ __forceinline__ void CpAsyncWaitGroup() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kWaitN) : "memory");
}

__device__ __forceinline__ void LdMatrixX4(uint32_t (&dst)[4], const void* smem_ptr) {
  uint32_t s = SmemPtrToU32(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
               : "r"(s));
}

__device__ __forceinline__ void LdMatrixX2(uint32_t (&dst)[2], const void* smem_ptr) {
  uint32_t s = SmemPtrToU32(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(dst[0]), "=r"(dst[1])
               : "r"(s));
}

__device__ __forceinline__ void LdMatrixX2Trans(uint32_t (&dst)[2], const void* smem_ptr) {
  uint32_t s = SmemPtrToU32(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(dst[0]), "=r"(dst[1])
               : "r"(s));
}

__device__ __forceinline__ void MmaM16N8K16(float (&d)[4], const uint32_t (&a)[4],
                                            const uint32_t (&b)[2], const float (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t PackHalf2(float a, float b) {
  __half2 h2 = __halves2half2(__float2half_rn(a), __float2half_rn(b));
  uint32_t u;
  memcpy(&u, &h2, 4);
  return u;
}

__device__ __forceinline__ float FastExp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

template <typename T, int kBc, int kLdKv>
__device__ __forceinline__ void LoadKvTileAsync(const T* __restrict__ src, int64_t bh_base,
                                                int64_t row_stride, int kv_base, int seq_kv,
                                                int head_dim, int d_pad, bool fast_vec8,
                                                __half (&smem_dst)[kBc][kLdKv], int tid,
                                                int n_threads) {
  if (fast_vec8) {
    const int d_vecs = d_pad >> 3;
    const int total_vecs = kBc * d_vecs;
    for (int vidx = tid; vidx < total_vecs; vidx += n_threads) {
      const int c = vidx / d_vecs;
      const int d = (vidx % d_vecs) << 3;
      const int kv_idx = kv_base + c;
      if (kv_idx < seq_kv && d < head_dim) {
        CpAsync16B(&smem_dst[c][d], src + bh_base + kv_idx * row_stride + d);
      } else {
        *reinterpret_cast<uint4*>(&smem_dst[c][d]) = uint4{0, 0, 0, 0};
      }
    }
    CpAsyncCommitGroup();
  } else {
    for (int idx = tid; idx < kBc * d_pad; idx += n_threads) {
      const int c = idx / d_pad;
      const int d = idx % d_pad;
      const int kv_idx = kv_base + c;
      __half v = __float2half(0.0f);
      if (kv_idx < seq_kv && d < head_dim) {
        const int64_t off = bh_base + kv_idx * row_stride + d;
        if constexpr (std::is_same_v<T, __half>) {
          v = src[off];
        } else {
          v = __float2half(src[off]);
        }
      }
      smem_dst[c][d] = v;
    }
  }
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================
// Ampere+ FlashAttention-2 v2 Kernel (sm_80+)
//   - PTX mma.sync.aligned.m16n8k16 + ldmatrix (x4 / x2 / x2.trans)
//   - 100% Register-Resident Q, S, P, O accumulators (zero smem_S / smem_P / smem_O!)
//   - Double-buffered cp.async KV tiles overlapped with Tensor Core math
//   - ex2.approx fast softmax scaling in log2 domain
// ============================================================================
template <typename T, int kMaxDTiles, int kNumWarps, int kBc>
__global__ __launch_bounds__(kNumWarps * 32, 2) void FlashAttention2AmpereKernel(
    const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, T* __restrict__ O,
    int batch_size, int seq_q, int seq_kv, int num_heads_q, int num_heads_kv, int head_dim,
    int d_tiles, float softmax_scale, bool is_causal, bool head_major) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kBr = kNumWarps * 16;
  constexpr int kMaxDPad = kMaxDTiles * 16;
  constexpr int kLdKv = kMaxDPad + 8;  // Multiple of 8 halfs (16B aligned + bank-conflict skew)
  constexpr int kThreads = kNumWarps * 32;
  constexpr int kNTiles = kBc / 8;       // Number of m16n8k16 N-tiles per K block
  constexpr int kKTilesP = kBc / 16;     // Number of m16n8k16 K-tiles for P @ V
  constexpr float kLog2E = 1.4426950408889634f;

  __shared__ __half smem_KV[2][kBc][kLdKv];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;  // 0..7
  const int tid4 = lane & 3;    // 0..3

  const int q_tile_idx = blockIdx.x;
  const int bh_q = blockIdx.y;
  const int b = bh_q / num_heads_q;
  const int h_q = bh_q % num_heads_q;
  if (b >= batch_size) return;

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

  // 1. Load Q [kBr, d_pad] into smem_KV[0] (in kBc=64>=64 chunks) & stage into warp q_reg!
  // Pre-multiply Q by softmax_scale * log2(e) so S = Q_scaled @ K^T is already in base-2!
  const float q_scale = softmax_scale * kLog2E;
  for (int idx = tid; idx < kBr * d_pad; idx += kThreads) {
    const int r = idx / d_pad;
    const int d = idx % d_pad;
    const int q_idx = block_q_base + r;
    float qv = 0.0f;
    if (q_idx < seq_q && d < head_dim) {
      const int64_t off = q_bh_base + q_idx * q_row_stride + d;
      if constexpr (std::is_same_v<T, __half>) {
        qv = __half2float(Q[off]) * q_scale;
      } else {
        qv = Q[off] * q_scale;
      }
    }
    smem_KV[0][r][d] = __float2half(qv);
  }
  __syncthreads();

  uint32_t q_reg[kMaxDTiles][4];
  #pragma unroll
  for (int dt = 0; dt < kMaxDTiles; ++dt) {
    if (dt < d_tiles) {
      const int row = warp_id * 16 + (lane & 15);
      const int col = dt * 16 + ((lane >> 4) << 3);
      LdMatrixX4(q_reg[dt], &smem_KV[0][row][col]);
    }
  }
  __syncthreads();

  // Register-resident output accumulator O [16, d_tiles*2 * 8] + softmax stats (m, l)
  float o_reg[kMaxDTiles * 2][4];
  #pragma unroll
  for (int i = 0; i < kMaxDTiles * 2; ++i) {
    o_reg[i][0] = 0.0f;
    o_reg[i][1] = 0.0f;
    o_reg[i][2] = 0.0f;
    o_reg[i][3] = 0.0f;
  }
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f, l1 = 0.0f;

  const int kv_end = is_causal ? (seq_kv < (block_q_base + kBr) ? seq_kv : (block_q_base + kBr))
                               : seq_kv;
  if (kv_end <= 0) return;

  const bool fast_vec8 = std::is_same_v<T, __half> && ((head_dim & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(K) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(V) & 15u) == 0);

  // Prologue: async prefetch K_0 into smem_KV[0]
  LoadKvTileAsync<T, kBc, kLdKv>(K, kv_bh_base, kv_row_stride, 0, seq_kv, head_dim, d_pad,
                                 fast_vec8, smem_KV[0], tid, kThreads);

  const int q_idx0 = warp_q_base + group;
  const int q_idx1 = warp_q_base + group + 8;

  for (int kv_base = 0; kv_base < kv_end; kv_base += kBc) {
    // Wait for K_cur in smem_KV[0]
    if (fast_vec8) CpAsyncWaitGroup<0>();
    __syncthreads();

    // Immediately issue V_cur async prefetch into smem_KV[1] while computing S = Q @ K_cur^T!
    LoadKvTileAsync<T, kBc, kLdKv>(V, kv_bh_base, kv_row_stride, kv_base, seq_kv, head_dim, d_pad,
                                   fast_vec8, smem_KV[1], tid, kThreads);

    float s_reg[kNTiles][4];
    #pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      s_reg[n][0] = 0.0f;
      s_reg[n][1] = 0.0f;
      s_reg[n][2] = 0.0f;
      s_reg[n][3] = 0.0f;
    }

    #pragma unroll
    for (int dt = 0; dt < kMaxDTiles; ++dt) {
      if (dt < d_tiles) {
        const int col = dt * 16 + ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
          const int row = n * 8 + (lane & 7);
          uint32_t k_reg[2];
          LdMatrixX2(k_reg, &smem_KV[0][row][col]);
          MmaM16N8K16(s_reg[n], q_reg[dt], k_reg, s_reg[n]);
        }
      }
    }

    // In-register online softmax across kBc keys!
    float row_max0 = -1e30f;
    float row_max1 = -1e30f;
    #pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
      const int kv0 = kv_base + n * 8 + tid4 * 2;
      const int kv1 = kv0 + 1;
      const bool v00 = (q_idx0 < seq_q) && (kv0 < seq_kv) && (!is_causal || kv0 <= q_idx0);
      const bool v01 = (q_idx0 < seq_q) && (kv1 < seq_kv) && (!is_causal || kv1 <= q_idx0);
      const bool v10 = (q_idx1 < seq_q) && (kv0 < seq_kv) && (!is_causal || kv0 <= q_idx1);
      const bool v11 = (q_idx1 < seq_q) && (kv1 < seq_kv) && (!is_causal || kv1 <= q_idx1);
      if (!v00) s_reg[n][0] = -1e30f;
      if (!v01) s_reg[n][1] = -1e30f;
      if (!v10) s_reg[n][2] = -1e30f;
      if (!v11) s_reg[n][3] = -1e30f;
      row_max0 = fmaxf(row_max0, fmaxf(s_reg[n][0], s_reg[n][1]));
      row_max1 = fmaxf(row_max1, fmaxf(s_reg[n][2], s_reg[n][3]));
    }
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFu, row_max0, 1));
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xFFFFFFFFu, row_max0, 2));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFu, row_max1, 1));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xFFFFFFFFu, row_max1, 2));

    const float m0_new = fmaxf(m0, row_max0);
    const float m1_new = fmaxf(m1, row_max1);
    const float alpha0 = (m0 <= -1e29f) ? 0.0f : FastExp2f(m0 - m0_new);
    const float alpha1 = (m1 <= -1e29f) ? 0.0f : FastExp2f(m1 - m1_new);
    m0 = m0_new;
    m1 = m1_new;

    // Rescale register-resident O accumulators before adding P @ V
    #pragma unroll
    for (int i = 0; i < kMaxDTiles * 2; ++i) {
      o_reg[i][0] *= alpha0;
      o_reg[i][1] *= alpha0;
      o_reg[i][2] *= alpha1;
      o_reg[i][3] *= alpha1;
    }

    float rsum0 = 0.0f, rsum1 = 0.0f;
    uint32_t p_reg[kKTilesP][4];
    #pragma unroll
    for (int kp = 0; kp < kKTilesP; ++kp) {
      const int n0 = kp * 2;
      const int n1 = kp * 2 + 1;
      const float p00 = (s_reg[n0][0] <= -1e29f || m0 <= -1e29f) ? 0.0f : FastExp2f(s_reg[n0][0] - m0);
      const float p01 = (s_reg[n0][1] <= -1e29f || m0 <= -1e29f) ? 0.0f : FastExp2f(s_reg[n0][1] - m0);
      const float p02 = (s_reg[n1][0] <= -1e29f || m0 <= -1e29f) ? 0.0f : FastExp2f(s_reg[n1][0] - m0);
      const float p03 = (s_reg[n1][1] <= -1e29f || m0 <= -1e29f) ? 0.0f : FastExp2f(s_reg[n1][1] - m0);
      const float p10 = (s_reg[n0][2] <= -1e29f || m1 <= -1e29f) ? 0.0f : FastExp2f(s_reg[n0][2] - m1);
      const float p11 = (s_reg[n0][3] <= -1e29f || m1 <= -1e29f) ? 0.0f : FastExp2f(s_reg[n0][3] - m1);
      const float p12 = (s_reg[n1][2] <= -1e29f || m1 <= -1e29f) ? 0.0f : FastExp2f(s_reg[n1][2] - m1);
      const float p13 = (s_reg[n1][3] <= -1e29f || m1 <= -1e29f) ? 0.0f : FastExp2f(s_reg[n1][3] - m1);
      rsum0 += (p00 + p01) + (p02 + p03);
      rsum1 += (p10 + p11) + (p12 + p13);
      p_reg[kp][0] = PackHalf2(p00, p01);
      p_reg[kp][1] = PackHalf2(p10, p11);
      p_reg[kp][2] = PackHalf2(p02, p03);
      p_reg[kp][3] = PackHalf2(p12, p13);
    }
    rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
    rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
    rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
    rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
    l0 = alpha0 * l0 + rsum0;
    l1 = alpha1 * l1 + rsum1;

    // Wait for V_cur in smem_KV[1]
    if (fast_vec8) CpAsyncWaitGroup<0>();
    __syncthreads();

    // Overlap K_next prefetch into smem_KV[0] while computing O += P @ V_cur!
    const int next_kv = kv_base + kBc;
    if (next_kv < kv_end) {
      LoadKvTileAsync<T, kBc, kLdKv>(K, kv_bh_base, kv_row_stride, next_kv, seq_kv, head_dim, d_pad,
                                     fast_vec8, smem_KV[0], tid, kThreads);
    }

    #pragma unroll
    for (int kp = 0; kp < kKTilesP; ++kp) {
      const int v_row = kp * 16 + (lane & 15);
      #pragma unroll
      for (int nt = 0; nt < kMaxDTiles * 2; ++nt) {
        if ((nt >> 1) < d_tiles) {
          const int v_col = nt * 8;
          uint32_t v_reg[2];
          LdMatrixX2Trans(v_reg, &smem_KV[1][v_row][v_col]);
          MmaM16N8K16(o_reg[nt], p_reg[kp], v_reg, o_reg[nt]);
        }
      }
    }
  }

  // Final normalize by 1/l and write register-resident O directly to global memory
  const float inv_l0 = (l0 > 1e-20f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 1e-20f) ? (1.0f / l1) : 0.0f;

  #pragma unroll
  for (int nt = 0; nt < kMaxDTiles * 2; ++nt) {
    if ((nt >> 1) < d_tiles) {
      const int d0 = nt * 8 + tid4 * 2;
      const int d1 = d0 + 1;
      if (q_idx0 < seq_q) {
        if (d0 < head_dim) {
          const int64_t off = q_bh_base + q_idx0 * q_row_stride + d0;
          if constexpr (std::is_same_v<T, __half>) O[off] = __float2half(o_reg[nt][0] * inv_l0);
          else O[off] = o_reg[nt][0] * inv_l0;
        }
        if (d1 < head_dim) {
          const int64_t off = q_bh_base + q_idx0 * q_row_stride + d1;
          if constexpr (std::is_same_v<T, __half>) O[off] = __float2half(o_reg[nt][1] * inv_l0);
          else O[off] = o_reg[nt][1] * inv_l0;
        }
      }
      if (q_idx1 < seq_q) {
        if (d0 < head_dim) {
          const int64_t off = q_bh_base + q_idx1 * q_row_stride + d0;
          if constexpr (std::is_same_v<T, __half>) O[off] = __float2half(o_reg[nt][2] * inv_l1);
          else O[off] = o_reg[nt][2] * inv_l1;
        }
        if (d1 < head_dim) {
          const int64_t off = q_bh_base + q_idx1 * q_row_stride + d1;
          if constexpr (std::is_same_v<T, __half>) O[off] = __float2half(o_reg[nt][3] * inv_l1);
          else O[off] = o_reg[nt][3] * inv_l1;
        }
      }
    }
  }
#else
  (void)Q; (void)K; (void)V; (void)O; (void)batch_size; (void)seq_q; (void)seq_kv;
  (void)num_heads_q; (void)num_heads_kv; (void)head_dim; (void)d_tiles; (void)softmax_scale;
  (void)is_causal; (void)head_major;
#endif  // __CUDA_ARCH__ >= 800
}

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

inline bool IsAmpereOrNewer() {
  static int cached_cc = []() {
    int dev = 0, major = 7;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    }
    return major;
  }();
  return cached_cc >= 8;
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
  const bool use_ampere = IsAmpereOrNewer();

  if (d_tiles <= 4) {
    dim3 grid((seq_q + 63) / 64, batch_size * num_heads_q);
    if (use_ampere) {
      FlashAttention2AmpereKernel<T, 4, 4, 64><<<grid, 128, 0, stream>>>(
          d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
          d_tiles, softmax_scale, is_causal, head_major);
    } else {
      FlashAttention2WmmaKernel<T, 4, 4><<<grid, 128, 0, stream>>>(
          d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
          d_tiles, softmax_scale, is_causal, head_major);
    }
  } else if (d_tiles <= 8) {
    dim3 grid((seq_q + 31) / 32, batch_size * num_heads_q);
    if (use_ampere) {
      FlashAttention2AmpereKernel<T, 8, 2, 64><<<grid, 64, 0, stream>>>(
          d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
          d_tiles, softmax_scale, is_causal, head_major);
    } else {
      FlashAttention2WmmaKernel<T, 8, 2><<<grid, 64, 0, stream>>>(
          d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
          d_tiles, softmax_scale, is_causal, head_major);
    }
  } else {
    dim3 grid((seq_q + 31) / 32, batch_size * num_heads_q);
    if (use_ampere) {
      FlashAttention2AmpereKernel<T, 10, 2, 32><<<grid, 64, 0, stream>>>(
          d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
          d_tiles, softmax_scale, is_causal, head_major);
    } else {
      FlashAttention2WmmaKernel<T, 10, 2><<<grid, 64, 0, stream>>>(
          d_Q, d_K, d_V, d_O, batch_size, seq_q, seq_kv, num_heads_q, num_heads_kv, head_dim,
          d_tiles, softmax_scale, is_causal, head_major);
    }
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
