#include "betterdiff/cuda/kernels_vae.cuh"

#include "betterdiff/cuda/kernels_quant.cuh"

#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace betterdiff::cuda {

using namespace nvcuda;

namespace {

__device__ __forceinline__ float DecodeConvFp8Byte(uint8_t v) noexcept {
  const uint32_t exp = (v >> 3) & 0x0Fu;
  if (exp == 0u) {
    const uint32_t mant = v & 0x07u;
    if (mant == 0u) return (v & 0x80u) ? -0.0f : 0.0f;
    float val = static_cast<float>(mant) * (1.0f / 512.0f);
    return (v & 0x80u) ? -val : val;
  }
  if ((v & 0x7Fu) == 0x7Fu) return 0.0f;
  const uint32_t s = static_cast<uint32_t>(v & 0x80u) << 24;
  const uint32_t bits = s | ((exp + 120u) << 23) | (static_cast<uint32_t>(v & 0x07u) << 20);
  float val = 0.0f;
  memcpy(&val, &bits, 4);
  return val;
}

__device__ __forceinline__ __half DecodeConvFp8ToHalfFast(uint8_t v) noexcept {
  const uint32_t ax = v & 0x7Fu;
  if (ax >= 0x08u && ax < 0x7Fu) {
    const uint16_t hbits = static_cast<uint16_t>(((v & 0x80u) << 8) | ((ax + 0x40u) << 7));
    __half h;
    memcpy(&h, &hbits, 2);
    return h;
  }
  if (ax == 0u || ax == 0x7Fu) return __float2half(0.0f);
  const float sub = static_cast<float>(ax) * (1.0f / 512.0f);
  return __float2half((v & 0x80u) ? -sub : sub);
}

__device__ __forceinline__ float DecodeConvWeight(const uint8_t* __restrict__ w_raw,
                                                  formats::WeightDType dtype, int oc, int gk,
                                                  int K_total) {
  switch (dtype) {
    case formats::WeightDType::F16:
      return __half2float(reinterpret_cast<const __half*>(w_raw)[static_cast<int64_t>(oc) * K_total + gk]);
    case formats::WeightDType::F32:
      return reinterpret_cast<const float*>(w_raw)[static_cast<int64_t>(oc) * K_total + gk];
    case formats::WeightDType::BF16: {
      uint32_t bits = static_cast<uint32_t>(
                          reinterpret_cast<const uint16_t*>(w_raw)[static_cast<int64_t>(oc) * K_total + gk])
                      << 16;
      float v = 0.0f;
      memcpy(&v, &bits, 4);
      return v;
    }
    case formats::WeightDType::FP8_E4M3:
      return DecodeConvFp8Byte(w_raw[static_cast<int64_t>(oc) * K_total + gk]);
    case formats::WeightDType::Q8_0: {
      // Only valid when K_total is a multiple of 32 (e.g. 1x1 convs with C_in % 32 == 0).
      const int bpr = (K_total + 31) >> 5;
      const auto* blk = reinterpret_cast<const BlockQ8_0*>(w_raw) +
                        static_cast<int64_t>(oc) * bpr + (gk >> 5);
      __half hd;
      memcpy(&hd, &blk->d, 2);
      return __half2float(hd) * static_cast<float>(blk->qs[gk & 31]);
    }
    default:
      return 0.0f;
  }
}

__device__ __forceinline__ float ReadConvBias(const void* bias, formats::WeightDType dt, int oc) {
  if (bias == nullptr) return 0.0f;
  if (dt == formats::WeightDType::F16) {
    return __half2float(static_cast<const __half*>(bias)[oc]);
  }
  if (dt == formats::WeightDType::BF16) {
    uint32_t bits = static_cast<uint32_t>(static_cast<const uint16_t*>(bias)[oc]) << 16;
    float v = 0.0f;
    memcpy(&v, &bits, 4);
    return v;
  }
  if (dt == formats::WeightDType::FP8_E4M3) {
    return DecodeConvFp8Byte(static_cast<const uint8_t*>(bias)[oc]);
  }
  return static_cast<const float*>(bias)[oc];
}

// ============================================================================
// Hyper-Optimized Implicit-IM2COL Tensor Core WMMA Conv2d Kernel (NCHW -> NCHW)
//   BM=128, BN=64, BK=32 | 8 Warps (256 threads/CTA) | Double-Buffered SRAM
//   - Precomputes (b, oh, ow) ONCE outside k_tile loop (eliminates 4 int divs/elem)
//   - Compile-time specialization for 3x3 (magic /9,/3) & 1x1 (zero kernel math)
//   - Vectorized 128-bit (uint4) coalesced weight loads for FP16 weights
//   - Zero intermediate global IM2COL memory allocation!
// ============================================================================

template <typename T, int kMode>
__device__ __forceinline__ uint4 LoadIm2col8Halfs(const T* __restrict__ d_in, int gm, int M_total,
                                                  int b, int oh, int ow, int gk, int K_total,
                                                  int C_in, int H, int W, int kH, int kW,
                                                  int kHxkW, int stride, int pad, float input_scale) {
  __half vals[8];
  if (gm >= M_total || gk >= K_total) {
    uint4 z{0, 0, 0, 0};
    return z;
  }

  const int64_t b_off = static_cast<int64_t>(b) * C_in;
  const int64_t HW = static_cast<int64_t>(H) * W;

  if constexpr (kMode == 1) {
    // 1x1 stride=1 pad=0: ic = gk + j, spatial = (oh, ow)
    const int64_t sp_off = static_cast<int64_t>(oh) * W + ow;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ic = gk + j;
      if (ic < C_in) {
        const int64_t idx = (b_off + ic) * HW + sp_off;
        if constexpr (std::is_same_v<T, __half>) {
          vals[j] = (input_scale == 1.0f) ? d_in[idx] : __float2half(__half2float(d_in[idx]) * input_scale);
        } else {
          vals[j] = __float2half(d_in[idx] * input_scale);
        }
      } else {
        vals[j] = __float2half(0.0f);
      }
    }
  } else if constexpr (kMode == 3) {
    // 3x3 conv: compile-time constant /9 and /3 (single-cycle magic multiply!)
    const int ih_base = oh * stride - pad;
    const int iw_base = ow * stride - pad;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k = gk + j;
      __half v = __float2half(0.0f);
      if (k < K_total) {
        const int ic = k / 9;
        const int rem = k - ic * 9;
        const int kh = rem / 3;
        const int kw = rem - kh * 3;
        const int ih = ih_base + kh;
        const int iw = iw_base + kw;
        if (static_cast<unsigned>(ih) < static_cast<unsigned>(H) &&
            static_cast<unsigned>(iw) < static_cast<unsigned>(W)) {
          const int64_t idx = ((b_off + ic) * H + ih) * W + iw;
          if constexpr (std::is_same_v<T, __half>) {
            v = (input_scale == 1.0f) ? d_in[idx] : __float2half(__half2float(d_in[idx]) * input_scale);
          } else {
            v = __float2half(d_in[idx] * input_scale);
          }
        }
      }
      vals[j] = v;
    }
  } else {
    const int ih_base = oh * stride - pad;
    const int iw_base = ow * stride - pad;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k = gk + j;
      __half v = __float2half(0.0f);
      if (k < K_total) {
        const int ic = k / kHxkW;
        const int rem = k - ic * kHxkW;
        const int kh = rem / kW;
        const int kw = rem - kh * kW;
        const int ih = ih_base + kh;
        const int iw = iw_base + kw;
        if (static_cast<unsigned>(ih) < static_cast<unsigned>(H) &&
            static_cast<unsigned>(iw) < static_cast<unsigned>(W)) {
          const int64_t idx = ((b_off + ic) * H + ih) * W + iw;
          if constexpr (std::is_same_v<T, __half>) {
            v = (input_scale == 1.0f) ? d_in[idx] : __float2half(__half2float(d_in[idx]) * input_scale);
          } else {
            v = __float2half(d_in[idx] * input_scale);
          }
        }
      }
      vals[j] = v;
    }
  }

  uint4 out;
  memcpy(&out, vals, 16);
  return out;
}

template <int kWMode>  // 0=generic, 1=fast F16, 2=fast FP8_E4M3
__device__ __forceinline__ uint4 LoadConvWeight8Halfs(const uint8_t* __restrict__ w_raw,
                                                      formats::WeightDType dtype, int oc, int gk,
                                                      int C_out, int K_total) {
  if (oc >= C_out || gk >= K_total) {
    uint4 z{0, 0, 0, 0};
    return z;
  }
  __half vals[8];
  if constexpr (kWMode == 1) {
    const __half* row = reinterpret_cast<const __half*>(w_raw) + static_cast<int64_t>(oc) * K_total;
    if (gk + 8 <= K_total && ((K_total & 7) == 0)) {
      return *reinterpret_cast<const uint4*>(row + gk);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = (gk + j < K_total) ? row[gk + j] : __float2half(0.0f);
    }
  } else if constexpr (kWMode == 2) {
    const uint8_t* row = w_raw + static_cast<int64_t>(oc) * K_total;
    if (gk + 8 <= K_total && ((K_total & 7) == 0)) {
      uint2 raw = *reinterpret_cast<const uint2*>(row + gk);
      uint8_t b8[8];
      memcpy(b8, &raw, 8);
      #pragma unroll
      for (int j = 0; j < 8; ++j) vals[j] = DecodeConvFp8ToHalfFast(b8[j]);
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[j] = (gk + j < K_total) ? DecodeConvFp8ToHalfFast(row[gk + j]) : __float2half(0.0f);
      }
    }
  } else {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = (gk + j < K_total) ? __float2half(DecodeConvWeight(w_raw, dtype, oc, gk + j, K_total))
                                   : __float2half(0.0f);
    }
  }
  uint4 out;
  memcpy(&out, vals, 16);
  return out;
}

__device__ __forceinline__ void VaeLdMatrixX4(uint32_t (&reg)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
               : "r"(addr));
#else
  (void)reg; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void VaeLdMatrixX2(uint32_t (&reg)[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(reg[0]), "=r"(reg[1])
               : "r"(addr));
#else
  (void)reg; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void VaeMmaM16N8K16(float (&d)[4], const uint32_t (&a)[4],
                                                const uint32_t (&b)[2], const float (&c)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
  (void)d; (void)a; (void)b; (void)c;
#endif
}

template <typename T, int kMode, int kWMode>
__global__ __launch_bounds__(256, 2) void ImplicitIm2colWmmaConv2dKernel(
    const T* __restrict__ d_in, const uint8_t* __restrict__ d_weight,
    formats::WeightDType weight_dtype, const void* __restrict__ d_bias,
    formats::WeightDType bias_dtype, T* __restrict__ d_out, int batch_n, int C_in, int H, int W,
    int C_out, int kH, int kW, int stride, int pad, int H_out, int W_out, float out_scale,
    float input_scale) {
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int LD_SMEM = BK + 8;

  __shared__ union {
    struct {
      __half smem_A[2][BM][LD_SMEM];
      __half smem_B[2][BN][LD_SMEM];
    } ab;
    float smem_C[8][16][20];
  } shared;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (warp_id >> 1) * 32;
  const int warp_n = (warp_id & 1) * 32;

  const int block_m = blockIdx.y * BM;
  const int block_n = blockIdx.x * BN;
  const int M_total = batch_n * H_out * W_out;
  const int K_total = C_in * kH * kW;
  const int kHxkW = kH * kW;
  const int H_outxW_out = H_out * W_out;

  const int load_r = tid >> 2;        // 0..63
  const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24

  // Precompute spatial (b, oh, ow) ONCE per thread outside the k_tile loop!
  const int gm0 = block_m + load_r;
  const int b0 = (gm0 < M_total) ? (gm0 / H_outxW_out) : 0;
  const int rem0 = (gm0 < M_total) ? (gm0 - b0 * H_outxW_out) : 0;
  const int oh0 = rem0 / W_out;
  const int ow0 = rem0 - oh0 * W_out;

  const int gm1 = block_m + load_r + 64;
  const int b1 = (gm1 < M_total) ? (gm1 / H_outxW_out) : 0;
  const int rem1 = (gm1 < M_total) ? (gm1 - b1 * H_outxW_out) : 0;
  const int oh1 = rem1 / W_out;
  const int ow1 = rem1 - oh1 * W_out;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float acc[2][4][4] = {{{0.0f}}};
#else
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      wmma::fill_fragment(acc[mi][ni], 0.0f);
    }
  }
#endif

  // Prologue: load first BK tile into shared buffer 0.
  {
    const uint4 a0 = LoadIm2col8Halfs<T, kMode>(d_in, gm0, M_total, b0, oh0, ow0, load_c, K_total,
                                                C_in, H, W, kH, kW, kHxkW, stride, pad, input_scale);
    const uint4 a1 = LoadIm2col8Halfs<T, kMode>(d_in, gm1, M_total, b1, oh1, ow1, load_c, K_total,
                                                C_in, H, W, kH, kW, kHxkW, stride, pad, input_scale);
    const uint4 w0 = LoadConvWeight8Halfs<kWMode>(d_weight, weight_dtype, block_n + load_r,
                                                  load_c, C_out, K_total);
    *reinterpret_cast<uint4*>(&shared.ab.smem_A[0][load_r][load_c]) = a0;
    *reinterpret_cast<uint4*>(&shared.ab.smem_A[0][load_r + 64][load_c]) = a1;
    *reinterpret_cast<uint4*>(&shared.ab.smem_B[0][load_r][load_c]) = w0;
  }
  __syncthreads();

  int buf = 0;
  for (int k_tile = 0; k_tile < K_total; k_tile += BK) {
    const int next_k = k_tile + BK;
    uint4 next_a0{0, 0, 0, 0}, next_a1{0, 0, 0, 0}, next_w0{0, 0, 0, 0};
    if (next_k < K_total) {
      next_a0 = LoadIm2col8Halfs<T, kMode>(d_in, gm0, M_total, b0, oh0, ow0, next_k + load_c,
                                           K_total, C_in, H, W, kH, kW, kHxkW, stride, pad,
                                           input_scale);
      next_a1 = LoadIm2col8Halfs<T, kMode>(d_in, gm1, M_total, b1, oh1, ow1, next_k + load_c,
                                           K_total, C_in, H, W, kH, kW, kHxkW, stride, pad,
                                           input_scale);
      next_w0 = LoadConvWeight8Halfs<kWMode>(d_weight, weight_dtype, block_n + load_r,
                                             next_k + load_c, C_out, K_total);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    #pragma unroll
    for (int k_sub = 0; k_sub < BK; k_sub += 16) {
      uint32_t a_reg[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        VaeLdMatrixX4(a_reg[mi], &shared.ab.smem_A[buf][warp_m + mi * 16 + (lane & 15)]
                                                    [k_sub + ((lane >> 4) << 3)]);
      }
      const int b_k_col = k_sub + ((lane >> 3) & 1) * 8;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t b_reg[2];
        VaeLdMatrixX2(b_reg, &shared.ab.smem_B[buf][warp_n + ni * 8 + (lane & 7)][b_k_col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          VaeMmaM16N8K16(acc[mi][ni], a_reg[mi], b_reg, acc[mi][ni]);
        }
      }
    }
#else
    #pragma unroll
    for (int k_sub = 0; k_sub < BK; k_sub += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag[2];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        wmma::load_matrix_sync(a_frag[mi], &shared.ab.smem_A[buf][warp_m + mi * 16][k_sub],
                               LD_SMEM);
      }
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        wmma::load_matrix_sync(b_frag[ni], &shared.ab.smem_B[buf][warp_n + ni * 16][k_sub],
                               LD_SMEM);
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          wmma::mma_sync(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
      }
    }
#endif

    if (next_k < K_total) {
      const int next_buf = buf ^ 1;
      *reinterpret_cast<uint4*>(&shared.ab.smem_A[next_buf][load_r][load_c]) = next_a0;
      *reinterpret_cast<uint4*>(&shared.ab.smem_A[next_buf][load_r + 64][load_c]) = next_a1;
      *reinterpret_cast<uint4*>(&shared.ab.smem_B[next_buf][load_r][load_c]) = next_w0;
      buf = next_buf;
      __syncthreads();
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int group = lane >> 2;
  const int col_pair = (lane & 3) * 2;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int row0 = block_m + warp_m + mi * 16 + group;
    const int row1 = row0 + 8;
    const int b_r0 = (row0 < M_total) ? (row0 / H_outxW_out) : 0;
    const int hw_r0 = (row0 < M_total) ? (row0 - b_r0 * H_outxW_out) : 0;
    const int b_r1 = (row1 < M_total) ? (row1 / H_outxW_out) : 0;
    const int hw_r1 = (row1 < M_total) ? (row1 - b_r1 * H_outxW_out) : 0;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int oc0 = block_n + warp_n + ni * 8 + col_pair;
      const int oc1 = oc0 + 1;
      const float bv0 = (oc0 < C_out) ? ReadConvBias(d_bias, bias_dtype, oc0) : 0.0f;
      const float bv1 = (oc1 < C_out) ? ReadConvBias(d_bias, bias_dtype, oc1) : 0.0f;
      auto wr = [&](int r, int br, int hwr, int oc, float reg_v, float bv) {
        if (r >= M_total || oc >= C_out) return;
        const float v = reg_v * out_scale + bv;
        const int64_t out_idx = (static_cast<int64_t>(br) * C_out + oc) * H_outxW_out + hwr;
        if constexpr (std::is_same_v<T, __half>) d_out[out_idx] = __float2half(v);
        else d_out[out_idx] = v;
      };
      wr(row0, b_r0, hw_r0, oc0, acc[mi][ni][0], bv0);
      wr(row0, b_r0, hw_r0, oc1, acc[mi][ni][1], bv1);
      wr(row1, b_r1, hw_r1, oc0, acc[mi][ni][2], bv0);
      wr(row1, b_r1, hw_r1, oc1, acc[mi][ni][3], bv1);
    }
  }
#else
  __syncthreads();

  // Write results directly into NCHW output layout!
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      wmma::store_matrix_sync(&shared.smem_C[warp_id][0][0], acc[mi][ni], 20, wmma::mem_row_major);
      __syncwarp();
      const int tile_m = block_m + warp_m + mi * 16;
      const int tile_n = block_n + warp_n + ni * 16;
      #pragma unroll
      for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int gm = tile_m + r;
        const int oc = tile_n + c;
        if (gm < M_total && oc < C_out) {
          const int b = gm / H_outxW_out;
          const int rem_hw = gm - b * H_outxW_out;
          const float v = shared.smem_C[warp_id][r][c] * out_scale + ReadConvBias(d_bias, bias_dtype, oc);
          const int64_t out_idx =
              (static_cast<int64_t>(b) * C_out + oc) * H_outxW_out + rem_hw;
          if constexpr (std::is_same_v<T, __half>) {
            d_out[out_idx] = __float2half(v);
          } else {
            d_out[out_idx] = v;
          }
        }
      }
      __syncwarp();
    }
  }
#endif
}

template <typename T>
void DispatchWmmaConv2d(const T* d_in, const void* d_weight, formats::WeightDType weight_dtype,
                        const void* d_bias, formats::WeightDType bias_dtype, T* d_out, int N,
                        int C_in, int H, int W, int C_out, int kH, int kW, int stride, int pad,
                        int H_out, int W_out, cudaStream_t stream, float weight_scale,
                        float input_scale) {
  const int M_total = N * H_out * W_out;
  dim3 grid((C_out + 63) / 64, (M_total + 127) / 128);
  const auto* w_raw = static_cast<const uint8_t*>(d_weight);
  const float out_scale = (input_scale != 1.0f && input_scale != 0.0f)
                              ? (weight_scale / input_scale)
                              : weight_scale;
  const int w_mode = (weight_dtype == formats::WeightDType::F16) ? 1
                   : (weight_dtype == formats::WeightDType::FP8_E4M3) ? 2 : 0;

  auto launch_with_mode = [&](auto mode_tag) {
    constexpr int kM = decltype(mode_tag)::value;
    if (w_mode == 1) {
      ImplicitIm2colWmmaConv2dKernel<T, kM, 1><<<grid, 256, 0, stream>>>(
          d_in, w_raw, weight_dtype, d_bias, bias_dtype, d_out, N, C_in, H, W, C_out, kH, kW,
          stride, pad, H_out, W_out, out_scale, input_scale);
    } else if (w_mode == 2) {
      ImplicitIm2colWmmaConv2dKernel<T, kM, 2><<<grid, 256, 0, stream>>>(
          d_in, w_raw, weight_dtype, d_bias, bias_dtype, d_out, N, C_in, H, W, C_out, kH, kW,
          stride, pad, H_out, W_out, out_scale, input_scale);
    } else {
      ImplicitIm2colWmmaConv2dKernel<T, kM, 0><<<grid, 256, 0, stream>>>(
          d_in, w_raw, weight_dtype, d_bias, bias_dtype, d_out, N, C_in, H, W, C_out, kH, kW,
          stride, pad, H_out, W_out, out_scale, input_scale);
    }
  };

  if (kH == 3 && kW == 3) {
    launch_with_mode(std::integral_constant<int, 3>{});
  } else if (kH == 1 && kW == 1 && stride == 1 && pad == 0) {
    launch_with_mode(std::integral_constant<int, 1>{});
  } else {
    launch_with_mode(std::integral_constant<int, 0>{});
  }
}

// Cooperative shared-memory FP32 Conv2d path for tiny output channel counts (e.g. C_out == 3/4):
// 256 threads/CTA share the same (b, oc) so weights are decoded once per CTA into SMEM and all
// spatial reads/writes are 100% coalesced along W_out.
template <typename T>
__global__ void DirectFp32Conv2dSmallOutKernel(const T* __restrict__ d_in,
                                               const uint8_t* __restrict__ d_weight,
                                               formats::WeightDType weight_dtype,
                                               const void* __restrict__ d_bias,
                                               formats::WeightDType bias_dtype,
                                               T* __restrict__ d_out, int batch_n, int C_in, int H,
                                               int W, int C_out, int kH, int kW, int stride,
                                               int pad, int H_out, int W_out, float weight_scale) {
  (void)batch_n;
  __shared__ float s_w[4096];

  const int HW_out = H_out * W_out;
  const int hw = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oc = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int K_total = C_in * kH * kW;
  const int oh = hw / W_out;
  const int ow = hw - oh * W_out;
  const int ih_base = oh * stride - pad;
  const int iw_base = ow * stride - pad;
  const int64_t HW_in = static_cast<int64_t>(H) * W;
  const int64_t b_base = static_cast<int64_t>(b) * C_in;
  const int kHxkW = kH * kW;

  float dot = 0.0f;
  for (int k_base = 0; k_base < K_total; k_base += 4096) {
    const int k_chunk = min(4096, K_total - k_base);
    for (int i = threadIdx.x; i < k_chunk; i += blockDim.x) {
      s_w[i] = DecodeConvWeight(d_weight, weight_dtype, oc, k_base + i, K_total);
    }
    __syncthreads();

    if (hw < HW_out) {
      int k_local = 0;
      const int ic_start = k_base / kHxkW;
      const int k_end = k_base + k_chunk;
      for (int k = k_base; k < k_end; ++k, ++k_local) {
        const int ic = (k_base == 0) ? (k / kHxkW) : ((ic_start * kHxkW <= k) ? (k / kHxkW) : (k / kHxkW));
        const int rem = k - ic * kHxkW;
        const int kh = rem / kW;
        const int kw = rem - kh * kW;
        const int ih = ih_base + kh;
        const int iw = iw_base + kw;
        if (static_cast<unsigned>(ih) < static_cast<unsigned>(H) &&
            static_cast<unsigned>(iw) < static_cast<unsigned>(W)) {
          const int64_t in_idx = ((b_base + ic) * HW_in) + static_cast<int64_t>(ih) * W + iw;
          float iv = 0.0f;
          if constexpr (std::is_same_v<T, __half>) {
            iv = __half2float(d_in[in_idx]);
          } else {
            iv = d_in[in_idx];
          }
          dot += iv * s_w[k_local];
        }
      }
    }
    __syncthreads();
  }

  if (hw < HW_out) {
    const float sum = dot * weight_scale + ReadConvBias(d_bias, bias_dtype, oc);
    const int64_t out_idx = (static_cast<int64_t>(b) * C_out + oc) * HW_out + hw;
    if constexpr (std::is_same_v<T, __half>) {
      d_out[out_idx] = __float2half(sum);
    } else {
      d_out[out_idx] = sum;
    }
  }
}

template <typename T>
__global__ void UpsampleNearest2xNchwKernel(const T* __restrict__ in, T* __restrict__ out, int N,
                                            int C, int H, int W) {
  const int H2 = H * 2;
  const int W2 = W * 2;
  const int64_t total = static_cast<int64_t>(N) * C * H2 * W2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ow = static_cast<int>(idx % W2);
  int64_t rem = idx / W2;
  const int oh = static_cast<int>(rem % H2);
  const int nc = static_cast<int>(rem / H2);
  out[idx] = in[(static_cast<int64_t>(nc) * H + (oh >> 1)) * W + (ow >> 1)];
}

__global__ void ConcatChannelsNchwF16Kernel(const __half* __restrict__ a, int C_a,
                                            const __half* __restrict__ b, int C_b,
                                            __half* __restrict__ out, int N, int HxW) {
  const int C_tot = C_a + C_b;
  const int64_t total = static_cast<int64_t>(N) * C_tot * HxW;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int hw = static_cast<int>(idx % HxW);
  const int64_t rem = idx / HxW;
  const int c = static_cast<int>(rem % C_tot);
  const int n = static_cast<int>(rem / C_tot);
  if (c < C_a) {
    out[idx] = a[(static_cast<int64_t>(n) * C_a + c) * HxW + hw];
  } else {
    out[idx] = b[(static_cast<int64_t>(n) * C_b + (c - C_a)) * HxW + hw];
  }
}

// FLUX / SD3.5 / Qwen-Image 2x2 Patchify: [B, C, H, W] -> [B, (H/2)*(W/2), C*2*2]
__global__ void Patchify2x2Kernel(const float* __restrict__ latents, __half* __restrict__ tokens,
                                  int B, int C, int H, int W) {
  const int hp = H / 2;
  const int wp = W / 2;
  const int patch_dim = C * 4;
  const int64_t total = static_cast<int64_t>(B) * hp * wp * patch_dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int pd = static_cast<int>(idx % patch_dim);
  int64_t rem = idx / patch_dim;
  const int pw = static_cast<int>(rem % wp);
  rem /= wp;
  const int ph = static_cast<int>(rem % hp);
  const int b = static_cast<int>(rem / hp);

  const int c = pd / 4;
  const int sub = pd % 4;
  const int dy = sub / 2;
  const int dx = sub % 2;
  const int64_t src_idx =
      ((static_cast<int64_t>(b) * C + c) * H + (ph * 2 + dy)) * W + (pw * 2 + dx);
  tokens[idx] = __float2half(latents[src_idx]);
}

__global__ void Unpatchify2x2Kernel(const __half* __restrict__ tokens, float* __restrict__ latents,
                                    int B, int C, int H, int W) {
  const int hp = H / 2;
  const int wp = W / 2;
  const int patch_dim = C * 4;
  const int64_t total = static_cast<int64_t>(B) * hp * wp * patch_dim;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int pd = static_cast<int>(idx % patch_dim);
  int64_t rem = idx / patch_dim;
  const int pw = static_cast<int>(rem % wp);
  rem /= wp;
  const int ph = static_cast<int>(rem % hp);
  const int b = static_cast<int>(rem / hp);

  const int c = pd / 4;
  const int sub = pd % 4;
  const int dy = sub / 2;
  const int dx = sub % 2;
  const int64_t dst_idx =
      ((static_cast<int64_t>(b) * C + c) * H + (ph * 2 + dy)) * W + (pw * 2 + dx);
  latents[dst_idx] = __half2float(tokens[idx]);
}

// Standard Taesd/A1111 Linear Latent-to-RGB Approximation Matrices
__global__ void LatentPreviewRgb8Kernel(const float* __restrict__ latents,
                                        uint8_t* __restrict__ rgb_out, int C, int H, int W,
                                        bool is_flux_16ch) {
  const int total_px = H * W;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_px) return;

  float r = 0.0f, g = 0.0f, b = 0.0f;
  if (!is_flux_16ch && C >= 4) {
    // SD1.5 / SDXL 4-channel linear RGB factors
    const float l0 = latents[0 * total_px + idx];
    const float l1 = latents[1 * total_px + idx];
    const float l2 = latents[2 * total_px + idx];
    const float l3 = latents[3 * total_px + idx];
    r = 0.298f * l0 + 0.187f * l1 - 0.158f * l2 - 0.184f * l3;
    g = 0.207f * l0 + 0.286f * l1 + 0.189f * l2 - 0.271f * l3;
    b = 0.208f * l0 + 0.173f * l1 + 0.264f * l2 - 0.473f * l3;
  } else if (C >= 16) {
    // FLUX / SD3.5 16-channel linear RGB factors (first 8 primary basis channels)
    const float c_r[8] = {-0.0404f, 0.0065f, 0.0298f, -0.0258f, 0.0901f, 0.0412f, 0.0554f, -0.0221f};
    const float c_g[8] = {0.0121f, 0.0392f, 0.0451f, -0.0312f, 0.0785f, -0.0154f, 0.0612f, 0.0195f};
    const float c_b[8] = {0.0385f, -0.0214f, 0.0612f, -0.0410f, 0.0650f, -0.0388f, 0.0491f, 0.0412f};
    for (int k = 0; k < 8; ++k) {
      float lv = latents[k * total_px + idx];
      r += c_r[k] * lv;
      g += c_g[k] * lv;
      b += c_b[k] * lv;
    }
  }

  auto to_u8 = [](float x) -> uint8_t {
    float v = fminf(255.0f, fmaxf(0.0f, (x * 0.5f + 0.5f) * 255.0f));
    return static_cast<uint8_t>(v + 0.5f);
  };
  rgb_out[idx * 3 + 0] = to_u8(r);
  rgb_out[idx * 3 + 1] = to_u8(g);
  rgb_out[idx * 3 + 2] = to_u8(b);
}

}  // namespace

void launch_conv2d_nchw_f16(const __half* d_in, const void* d_weight,
                            formats::WeightDType weight_dtype, const void* d_bias,
                            formats::WeightDType bias_dtype, __half* d_out, int N, int C_in, int H,
                            int W, int C_out, int kH, int kW, int stride, int pad,
                            cudaStream_t stream, float weight_scale, float input_scale) {
  const int H_out = (H + 2 * pad - kH) / stride + 1;
  const int W_out = (W + 2 * pad - kW) / stride + 1;
  if (N <= 0 || H_out <= 0 || W_out <= 0) return;

  if (C_out <= 8) {
    dim3 grid(static_cast<unsigned>((H_out * W_out + 255) / 256), static_cast<unsigned>(C_out),
              static_cast<unsigned>(N));
    DirectFp32Conv2dSmallOutKernel<__half><<<grid, 256, 0, stream>>>(
        d_in, static_cast<const uint8_t*>(d_weight), weight_dtype, d_bias, bias_dtype, d_out, N,
        C_in, H, W, C_out, kH, kW, stride, pad, H_out, W_out, weight_scale);
  } else {
    DispatchWmmaConv2d<__half>(d_in, d_weight, weight_dtype, d_bias, bias_dtype, d_out, N, C_in, H,
                               W, C_out, kH, kW, stride, pad, H_out, W_out, stream, weight_scale,
                               input_scale);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_conv2d_nchw_f32(const float* d_in, const void* d_weight,
                            formats::WeightDType weight_dtype, const void* d_bias,
                            formats::WeightDType bias_dtype, float* d_out, int N, int C_in, int H,
                            int W, int C_out, int kH, int kW, int stride, int pad,
                            cudaStream_t stream, float weight_scale, float input_scale) {
  const int H_out = (H + 2 * pad - kH) / stride + 1;
  const int W_out = (W + 2 * pad - kW) / stride + 1;
  if (N <= 0 || H_out <= 0 || W_out <= 0) return;

  if (C_out <= 8) {
    dim3 grid(static_cast<unsigned>((H_out * W_out + 255) / 256), static_cast<unsigned>(C_out),
              static_cast<unsigned>(N));
    DirectFp32Conv2dSmallOutKernel<float><<<grid, 256, 0, stream>>>(
        d_in, static_cast<const uint8_t*>(d_weight), weight_dtype, d_bias, bias_dtype, d_out, N,
        C_in, H, W, C_out, kH, kW, stride, pad, H_out, W_out, weight_scale);
  } else {
    DispatchWmmaConv2d<float>(d_in, d_weight, weight_dtype, d_bias, bias_dtype, d_out, N, C_in, H,
                              W, C_out, kH, kW, stride, pad, H_out, W_out, stream, weight_scale,
                              input_scale);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_upsample_nearest2x_nchw_f16(const __half* d_in, __half* d_out, int N, int C, int H,
                                        int W, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(N) * C * (H * 2) * (W * 2);
  if (total <= 0) return;
  UpsampleNearest2xNchwKernel<__half><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_in, d_out, N, C, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_upsample_nearest2x_nchw_f32(const float* d_in, float* d_out, int N, int C, int H,
                                        int W, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(N) * C * (H * 2) * (W * 2);
  if (total <= 0) return;
  UpsampleNearest2xNchwKernel<float><<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_in, d_out, N, C, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_concat_channels_nchw_f16(const __half* d_a, int C_a, const __half* d_b, int C_b,
                                     __half* d_out, int N, int HxW, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(N) * (C_a + C_b) * HxW;
  if (total <= 0) return;
  ConcatChannelsNchwF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_a, C_a, d_b, C_b, d_out, N, HxW);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_patchify_2x2_f32_to_f16(const float* d_latents, __half* d_tokens, int B, int C, int H,
                                    int W, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(B) * C * H * W;
  if (total <= 0) return;
  Patchify2x2Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(d_latents, d_tokens,
                                                                               B, C, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_unpatchify_2x2_f16_to_f32(const __half* d_tokens, float* d_latents, int B, int C, int H,
                                      int W, cudaStream_t stream) {
  const int64_t total = static_cast<int64_t>(B) * C * H * W;
  if (total <= 0) return;
  Unpatchify2x2Kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_tokens, d_latents, B, C, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_latent_preview_rgb8(const float* d_latents, uint8_t* d_rgb_out, int latent_channels,
                                int lat_h, int lat_w, bool is_flux_16ch, cudaStream_t stream) {
  const int total_px = lat_h * lat_w;
  if (total_px <= 0) return;
  LatentPreviewRgb8Kernel<<<(total_px + 255) / 256, 256, 0, stream>>>(
      d_latents, d_rgb_out, latent_channels, lat_h, lat_w, is_flux_16ch);
  BD_CUDA_CHECK(cudaGetLastError());
}

void BlendVaeTileToCanvas(const float* host_tile_nchw, int tile_h, int tile_w, int dst_y, int dst_x,
                          int full_h, int full_w, int overlap_px, std::vector<float>& accum_rgb,
                          std::vector<float>& accum_weight) {
  const int plane = tile_h * tile_w;
  const bool feather_top = (dst_y > 0) && (overlap_px > 0);
  const bool feather_left = (dst_x > 0) && (overlap_px > 0);
  const bool feather_bottom = (dst_y + tile_h < full_h) && (overlap_px > 0);
  const bool feather_right = (dst_x + tile_w < full_w) && (overlap_px > 0);

  for (int ty = 0; ty < tile_h; ++ty) {
    const int gy = dst_y + ty;
    if (gy < 0 || gy >= full_h) continue;
    float wy = 1.0f;
    if (feather_top && ty < overlap_px) {
      wy = std::min(wy, static_cast<float>(ty + 1) / static_cast<float>(overlap_px + 1));
    }
    if (feather_bottom && (tile_h - 1 - ty) < overlap_px) {
      wy = std::min(wy,
                    static_cast<float>(tile_h - ty) / static_cast<float>(overlap_px + 1));
    }

    for (int tx = 0; tx < tile_w; ++tx) {
      const int gx = dst_x + tx;
      if (gx < 0 || gx >= full_w) continue;
      float wx = 1.0f;
      if (feather_left && tx < overlap_px) {
        wx = std::min(wx, static_cast<float>(tx + 1) / static_cast<float>(overlap_px + 1));
      }
      if (feather_right && (tile_w - 1 - tx) < overlap_px) {
        wx = std::min(wx,
                      static_cast<float>(tile_w - tx) / static_cast<float>(overlap_px + 1));
      }

      const float w = wy * wx;
      const int t_idx = ty * tile_w + tx;
      const int g_idx = gy * full_w + gx;
      accum_rgb[g_idx * 3 + 0] += host_tile_nchw[0 * plane + t_idx] * w;
      accum_rgb[g_idx * 3 + 1] += host_tile_nchw[1 * plane + t_idx] * w;
      accum_rgb[g_idx * 3 + 2] += host_tile_nchw[2 * plane + t_idx] * w;
      accum_weight[g_idx] += w;
    }
  }
}

void FinalizeBlendedCanvasToRgb8(const std::vector<float>& accum_rgb,
                                 const std::vector<float>& accum_weight, int full_h, int full_w,
                                 std::vector<uint8_t>& out_rgb8) {
  const size_t n_px = static_cast<size_t>(full_h) * static_cast<size_t>(full_w);
  out_rgb8.resize(n_px * 3);
  for (size_t i = 0; i < n_px; ++i) {
    const float inv_w = (accum_weight[i] > 1e-8f) ? (1.0f / accum_weight[i]) : 0.0f;
    for (int c = 0; c < 3; ++c) {
      float norm = (accum_rgb[i * 3 + c] * inv_w) * 0.5f + 0.5f;
      float clamped = std::clamp(norm * 255.0f, 0.0f, 255.0f);
      out_rgb8[i * 3 + c] = static_cast<uint8_t>(clamped + 0.5f);
    }
  }
}

}  // namespace betterdiff::cuda
