#include "betterdiff/cuda/kernels_quant.cuh"

#include "betterdiff/core/arena.hpp"

#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace betterdiff::cuda {

using namespace nvcuda;

// ============================================================================
// Shared Host/Device Scalar & Block Dequantization Primitives
// ============================================================================

namespace {

__host__ __device__ inline void GetScaleMinK4(int j, const uint8_t* q, uint8_t* d,
                                              uint8_t* m) noexcept {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

__host__ __device__ inline float DecodeFp16Bits(uint16_t h) noexcept {
#if defined(__CUDA_ARCH__)
  __half hv;
  std::memcpy(&hv, &h, sizeof(uint16_t));
  return __half2float(hv);
#else
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
#endif
}

__host__ __device__ inline float DecodeBf16Bits(uint16_t b) noexcept {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

__host__ __device__ inline float DecodeFp8E4M3Byte(uint8_t v) noexcept {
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
  std::memcpy(&val, &bits, 4);
  return val;
}

__device__ __forceinline__ __half DecodeFp8ToHalfFast(uint8_t v) noexcept {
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

__device__ __forceinline__ float FastDecodeFp8(uint8_t v) noexcept {
  const uint32_t ax = v & 0x7Fu;
  if (ax >= 0x08u && ax < 0x7Fu) {
    const uint32_t bits =
        (static_cast<uint32_t>(v & 0x80u) << 24) | ((ax + 600u) << 20);
    float val = 0.0f;
    memcpy(&val, &bits, 4);
    return val;
  }
  if (ax == 0u || ax == 0x7Fu) return 0.0f;
  const float sub = static_cast<float>(ax) * (1.0f / 512.0f);
  return (v & 0x80u) ? -sub : sub;
}

__host__ __device__ inline float DecodeFp4E2M1Nibble(uint8_t nib) noexcept {
  const uint32_t mag = static_cast<uint32_t>(nib & 7u);
  const uint32_t sign = static_cast<uint32_t>(nib & 8u) << 28;
  const uint32_t exp = mag >> 1;
  const uint32_t man = mag & 1u;
  const uint32_t bits =
      sign |
      ((mag == 0u) ? 0u : ((exp == 0u) ? 0x3F000000u : (((126u + exp) << 23) | (man << 22))));
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
#endif
}

// Decodes a single element B[row, col] (with matrix shape [N, K]) for any supported format.
__device__ __forceinline__ float DecodeWeightElem(const uint8_t* __restrict__ B_raw,
                                                  formats::WeightDType dtype, int row, int col,
                                                  int N, int K) {
  switch (dtype) {
    case formats::WeightDType::F16: {
      const auto* p = reinterpret_cast<const __half*>(B_raw);
      return __half2float(p[static_cast<int64_t>(row) * K + col]);
    }
    case formats::WeightDType::BF16: {
      const auto* p = reinterpret_cast<const uint16_t*>(B_raw);
      return DecodeBf16Bits(p[static_cast<int64_t>(row) * K + col]);
    }
    case formats::WeightDType::F32: {
      const auto* p = reinterpret_cast<const float*>(B_raw);
      return p[static_cast<int64_t>(row) * K + col];
    }
    case formats::WeightDType::FP8_E4M3: {
      return DecodeFp8E4M3Byte(B_raw[static_cast<int64_t>(row) * K + col]);
    }
    case formats::WeightDType::NVFP4: {
      const int64_t half_k = K >> 1;
      const uint8_t qbyte = B_raw[static_cast<int64_t>(row) * half_k + (col >> 1)];
      const uint8_t nib = (col & 1) == 0 ? (qbyte >> 4) : (qbyte & 0x0Fu);
      const uint8_t* scale_plane = B_raw + static_cast<int64_t>(N) * half_k;
      const uint8_t s8 = scale_plane[static_cast<int64_t>(row) * (K >> 4) + (col >> 4)];
      return DecodeFp4E2M1Nibble(nib) * DecodeFp8E4M3Byte(s8);
    }
    case formats::WeightDType::Q8_0: {
      const int blocks_per_row = (K + 31) >> 5;
      const auto* blk = reinterpret_cast<const BlockQ8_0*>(B_raw) +
                        static_cast<int64_t>(row) * blocks_per_row + (col >> 5);
      const float d = DecodeFp16Bits(blk->d);
      return d * static_cast<float>(blk->qs[col & 31]);
    }
    case formats::WeightDType::Q4_0: {
      const int blocks_per_row = (K + 31) >> 5;
      const auto* blk = reinterpret_cast<const BlockQ4_0*>(B_raw) +
                        static_cast<int64_t>(row) * blocks_per_row + (col >> 5);
      const float d = DecodeFp16Bits(blk->d);
      const int sub = col & 31;
      const uint8_t byte = blk->qs[sub & 15];
      const int q = ((sub < 16) ? (byte & 0x0F) : (byte >> 4)) - 8;
      return d * static_cast<float>(q);
    }
    case formats::WeightDType::Q5_0: {
      const int blocks_per_row = (K + 31) >> 5;
      const auto* blk = reinterpret_cast<const BlockQ5_0*>(B_raw) +
                        static_cast<int64_t>(row) * blocks_per_row + (col >> 5);
      const float d = DecodeFp16Bits(blk->d);
      const int sub = col & 31;
      uint32_t qh_bits = 0;
      std::memcpy(&qh_bits, blk->qh, sizeof(uint32_t));
      const uint8_t xh = static_cast<uint8_t>(((qh_bits >> sub) & 1u) << 4);
      const uint8_t byte = blk->qs[sub & 15];
      const int q = (((sub < 16) ? (byte & 0x0F) : (byte >> 4)) | xh) - 16;
      return d * static_cast<float>(q);
    }
    case formats::WeightDType::Q4_K: {
      const int blocks_per_row = (K + 255) >> 8;
      const auto* blk = reinterpret_cast<const BlockQ4_K*>(B_raw) +
                        static_cast<int64_t>(row) * blocks_per_row + (col >> 8);
      const int idx = col & 255;
      const int sub_block = idx >> 5;  // 0..7 (32 weights each)
      uint8_t sc = 0, m = 0;
      GetScaleMinK4(sub_block, blk->scales, &sc, &m);
      const float d = DecodeFp16Bits(blk->d) * static_cast<float>(sc);
      const float dm = DecodeFp16Bits(blk->dmin) * static_cast<float>(m);
      const int chunk64 = idx >> 6;  // 0..3
      const int rem64 = idx & 63;
      const uint8_t qbyte = blk->qs[chunk64 * 32 + (rem64 & 31)];
      const int q = (rem64 < 32) ? (qbyte & 0x0F) : (qbyte >> 4);
      return d * static_cast<float>(q) - dm;
    }
    case formats::WeightDType::Q5_K: {
      const int blocks_per_row = (K + 255) >> 8;
      const auto* blk = reinterpret_cast<const BlockQ5_K*>(B_raw) +
                        static_cast<int64_t>(row) * blocks_per_row + (col >> 8);
      const int idx = col & 255;
      const int sub_block = idx >> 5;
      uint8_t sc = 0, m = 0;
      GetScaleMinK4(sub_block, blk->scales, &sc, &m);
      const float d = DecodeFp16Bits(blk->d) * static_cast<float>(sc);
      const float dm = DecodeFp16Bits(blk->dmin) * static_cast<float>(m);
      const int chunk64 = idx >> 6;
      const int rem64 = idx & 63;
      const int l = rem64 & 31;
      const uint8_t qbyte = blk->qs[chunk64 * 32 + l];
      const uint8_t hbit =
          (blk->qh[l] >> (chunk64 * 2 + (rem64 >= 32 ? 1 : 0))) & 1u;
      const int q = ((rem64 < 32) ? (qbyte & 0x0F) : (qbyte >> 4)) + (hbit ? 16 : 0);
      return d * static_cast<float>(q) - dm;
    }
    case formats::WeightDType::Q6_K: {
      const int blocks_per_row = (K + 255) >> 8;
      const auto* blk = reinterpret_cast<const BlockQ6_K*>(B_raw) +
                        static_cast<int64_t>(row) * blocks_per_row + (col >> 8);
      const int idx = col & 255;
      const int half128 = idx >> 7;  // 0 or 1
      const int rem128 = idx & 127;
      const int quarter = rem128 >> 5;  // 0..3
      const int l = rem128 & 31;        // 0..31
      const uint8_t* ql = blk->ql + half128 * 64;
      const uint8_t* qh = blk->qh + half128 * 32;
      const int8_t* sc = blk->scales + half128 * 8;
      const int is = l >> 4;  // 0 or 1

      uint8_t low4 = 0;
      if (quarter == 0) low4 = ql[l] & 0x0F;
      else if (quarter == 1) low4 = ql[l + 32] & 0x0F;
      else if (quarter == 2) low4 = ql[l] >> 4;
      else low4 = ql[l + 32] >> 4;

      const uint8_t high2 = (qh[l] >> (quarter * 2)) & 0x03;
      const int q = static_cast<int>(low4 | (high2 << 4)) - 32;
      const float d = DecodeFp16Bits(blk->d) * static_cast<float>(sc[is + quarter * 2]);
      return d * static_cast<float>(q);
    }
    default:
      return 0.0f;
  }
}

__device__ __forceinline__ float ReadBiasElem(const void* d_bias, formats::WeightDType bias_dtype,
                                              int n) {
  if (d_bias == nullptr) {
    return 0.0f;
  }
  if (bias_dtype == formats::WeightDType::F16) {
    return __half2float(static_cast<const __half*>(d_bias)[n]);
  }
  if (bias_dtype == formats::WeightDType::BF16) {
    return DecodeBf16Bits(static_cast<const uint16_t*>(d_bias)[n]);
  }
  if (bias_dtype == formats::WeightDType::FP8_E4M3) {
    return DecodeFp8E4M3Byte(static_cast<const uint8_t*>(d_bias)[n]);
  }
  return static_cast<const float*>(d_bias)[n];
}

__device__ __forceinline__ float ApplyEpilogueAct(float x, GemmActivation act) {
  switch (act) {
    case GemmActivation::SILU:
      return x / (1.0f + __expf(-x));
    case GemmActivation::GELU_TANH: {
      constexpr float kSqrt2OverPi = 0.7978845608028654f;
      float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
      return 0.5f * x * (1.0f + tanhf(inner));
    }
    case GemmActivation::QUICK_GELU:
      return x / (1.0f + __expf(-1.702f * x));
    case GemmActivation::NONE:
    default:
      return x;
  }
}

}  // namespace

// ============================================================================
// Host Quantization & Reference Dequantization Utilities
// ============================================================================

uint16_t FloatToFp16Bits(float f) noexcept {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(float));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;

  if (exp <= 0) {
    if (exp < -10) {
      return static_cast<uint16_t>(sign);
    }
    mant = (mant | 0x00800000u) >> (1 - exp);
    if (mant & 0x00001000u) {
      mant += 0x00002000u;
    }
    return static_cast<uint16_t>(sign | (mant >> 13));
  }
  if (exp == 0xFF - 127 + 15) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  if (mant & 0x00001000u) {
    mant += 0x00002000u;
    if (mant & 0x00800000u) {
      mant = 0;
      ++exp;
    }
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float Fp16BitsToFloat(uint16_t h) noexcept { return DecodeFp16Bits(h); }

uint8_t FloatToFp8E4M3(float f) noexcept {
  if (std::isnan(f) || f == 0.0f) {
    return (std::signbit(f) ? 0x80u : 0x00u);
  }
  const uint8_t sign = std::signbit(f) ? 0x80u : 0x00u;
  float ax = std::min(std::fabs(f), 448.0f);
  if (ax < (1.0f / 512.0f)) {
    return sign;
  }
  if (ax < (1.0f / 64.0f)) {
    int mant = std::clamp(static_cast<int>(std::nearbyint(ax * 512.0f)), 0, 7);
    return static_cast<uint8_t>(sign | mant);
  }
  int exp_unbiased = 0;
  float norm = std::frexp(ax, &exp_unbiased);  // ax = norm * 2^exp_unbiased, norm in [0.5, 1)
  norm *= 2.0f;
  --exp_unbiased;
  int exp_fp8 = exp_unbiased + 7;
  int mant = static_cast<int>(std::nearbyint((norm - 1.0f) * 8.0f));
  if (mant >= 8) {
    mant = 0;
    ++exp_fp8;
  }
  if (exp_fp8 >= 15 && mant >= 7) {
    exp_fp8 = 15;
    mant = 6;  // Max finite E4M3 = 448.0
  }
  exp_fp8 = std::clamp(exp_fp8, 1, 15);
  return static_cast<uint8_t>(sign | (exp_fp8 << 3) | (mant & 0x07));
}

float Fp8E4M3ToFloat(uint8_t v) noexcept { return DecodeFp8E4M3Byte(v); }

void QuantizeRowQ8_0(const float* src, BlockQ8_0* dst, int64_t k) {
  const int64_t nb = k / 32;
  for (int64_t i = 0; i < nb; ++i) {
    const float* x = src + i * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
      amax = std::max(amax, std::fabs(x[j]));
    }
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dst[i].d = FloatToFp16Bits(d);
    for (int j = 0; j < 32; ++j) {
      int q = static_cast<int>(std::nearbyint(x[j] * id));
      dst[i].qs[j] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
  }
}

void QuantizeRowQ4_K(const float* src, BlockQ4_K* dst, int64_t k) {
  const int64_t nb = k / 256;
  for (int64_t b = 0; b < nb; ++b) {
    const float* x = src + b * 256;
    float scales_f[8] = {0};
    float mins_f[8] = {0};
    float max_scale = 0.0f;
    float max_min = 0.0f;

    for (int j = 0; j < 8; ++j) {
      float vmin = x[j * 32];
      float vmax = x[j * 32];
      for (int l = 1; l < 32; ++l) {
        vmin = std::min(vmin, x[j * 32 + l]);
        vmax = std::max(vmax, x[j * 32 + l]);
      }
      float m = std::max(0.0f, -vmin);
      float sc = (vmax + m) / 15.0f;
      scales_f[j] = std::max(0.0f, sc);
      mins_f[j] = m;
      max_scale = std::max(max_scale, scales_f[j]);
      max_min = std::max(max_min, mins_f[j]);
    }

    const float d = max_scale / 63.0f;
    const float dmin = max_min / 63.0f;
    dst[b].d = FloatToFp16Bits(d);
    dst[b].dmin = FloatToFp16Bits(dmin);

    const float d_dec = Fp16BitsToFloat(dst[b].d);
    const float dmin_dec = Fp16BitsToFloat(dst[b].dmin);

    uint8_t sc_q[8] = {0};
    uint8_t m_q[8] = {0};
    for (int j = 0; j < 8; ++j) {
      sc_q[j] = static_cast<uint8_t>(
          d_dec > 0.0f ? std::clamp<int>(static_cast<int>(std::nearbyint(scales_f[j] / d_dec)), 0, 63)
                       : 0);
      m_q[j] = static_cast<uint8_t>(
          dmin_dec > 0.0f
              ? std::clamp<int>(static_cast<int>(std::nearbyint(mins_f[j] / dmin_dec)), 0, 63)
              : 0);
    }

    for (int j = 0; j < 4; ++j) {
      dst[b].scales[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
      dst[b].scales[j + 4] = (m_q[j] & 63) | ((m_q[j + 4] >> 4) << 6);
      dst[b].scales[j + 8] = (sc_q[j + 4] & 0x0F) | ((m_q[j + 4] & 0x0F) << 4);
    }

    for (int c = 0; c < 4; ++c) {
      const float d1 = d_dec * static_cast<float>(sc_q[2 * c]);
      const float m1 = dmin_dec * static_cast<float>(m_q[2 * c]);
      const float d2 = d_dec * static_cast<float>(sc_q[2 * c + 1]);
      const float m2 = dmin_dec * static_cast<float>(m_q[2 * c + 1]);

      for (int l = 0; l < 32; ++l) {
        int q1 = (d1 > 0.0f) ? static_cast<int>(std::nearbyint((x[c * 64 + l] + m1) / d1)) : 0;
        int q2 =
            (d2 > 0.0f) ? static_cast<int>(std::nearbyint((x[c * 64 + 32 + l] + m2) / d2)) : 0;
        q1 = std::clamp(q1, 0, 15);
        q2 = std::clamp(q2, 0, 15);
        dst[b].qs[c * 32 + l] = static_cast<uint8_t>(q1 | (q2 << 4));
      }
    }
  }
}

void QuantizeRowQ5_K(const float* src, BlockQ5_K* dst, int64_t k) {
  const int64_t nb = k / 256;
  for (int64_t b = 0; b < nb; ++b) {
    const float* x = src + b * 256;
    float scales_f[8] = {0};
    float mins_f[8] = {0};
    float max_scale = 0.0f;
    float max_min = 0.0f;

    for (int j = 0; j < 8; ++j) {
      float vmin = x[j * 32];
      float vmax = x[j * 32];
      for (int l = 1; l < 32; ++l) {
        vmin = std::min(vmin, x[j * 32 + l]);
        vmax = std::max(vmax, x[j * 32 + l]);
      }
      float m = std::max(0.0f, -vmin);
      float sc = (vmax + m) / 31.0f;
      scales_f[j] = std::max(0.0f, sc);
      mins_f[j] = m;
      max_scale = std::max(max_scale, scales_f[j]);
      max_min = std::max(max_min, mins_f[j]);
    }

    dst[b].d = FloatToFp16Bits(max_scale / 63.0f);
    dst[b].dmin = FloatToFp16Bits(max_min / 63.0f);
    const float d_dec = Fp16BitsToFloat(dst[b].d);
    const float dmin_dec = Fp16BitsToFloat(dst[b].dmin);

    uint8_t sc_q[8] = {0};
    uint8_t m_q[8] = {0};
    for (int j = 0; j < 8; ++j) {
      sc_q[j] = static_cast<uint8_t>(
          d_dec > 0.0f ? std::clamp<int>(static_cast<int>(std::nearbyint(scales_f[j] / d_dec)), 0, 63)
                       : 0);
      m_q[j] = static_cast<uint8_t>(
          dmin_dec > 0.0f
              ? std::clamp<int>(static_cast<int>(std::nearbyint(mins_f[j] / dmin_dec)), 0, 63)
              : 0);
    }

    for (int j = 0; j < 4; ++j) {
      dst[b].scales[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
      dst[b].scales[j + 4] = (m_q[j] & 63) | ((m_q[j + 4] >> 4) << 6);
      dst[b].scales[j + 8] = (sc_q[j + 4] & 0x0F) | ((m_q[j + 4] & 0x0F) << 4);
    }

    std::memset(dst[b].qh, 0, sizeof(dst[b].qh));
    for (int c = 0; c < 4; ++c) {
      const float d1 = d_dec * static_cast<float>(sc_q[2 * c]);
      const float m1 = dmin_dec * static_cast<float>(m_q[2 * c]);
      const float d2 = d_dec * static_cast<float>(sc_q[2 * c + 1]);
      const float m2 = dmin_dec * static_cast<float>(m_q[2 * c + 1]);
      for (int l = 0; l < 32; ++l) {
        int q1 = std::clamp(
            (d1 > 0.0f) ? static_cast<int>(std::nearbyint((x[c * 64 + l] + m1) / d1)) : 0, 0, 31);
        int q2 = std::clamp(
            (d2 > 0.0f) ? static_cast<int>(std::nearbyint((x[c * 64 + 32 + l] + m2) / d2)) : 0, 0,
            31);
        dst[b].qs[c * 32 + l] = static_cast<uint8_t>((q1 & 0x0F) | ((q2 & 0x0F) << 4));
        if (q1 & 16) dst[b].qh[l] |= static_cast<uint8_t>(1u << (2 * c));
        if (q2 & 16) dst[b].qh[l] |= static_cast<uint8_t>(2u << (2 * c));
      }
    }
  }
}

void QuantizeRowQ6_K(const float* src, BlockQ6_K* dst, int64_t k) {
  const int64_t nb = k / 256;
  for (int64_t b = 0; b < nb; ++b) {
    const float* x = src + b * 256;
    float sc_f[16] = {0};
    float max_sc = 0.0f;
    for (int s = 0; s < 16; ++s) {
      float amax = 0.0f;
      for (int l = 0; l < 16; ++l) {
        amax = std::max(amax, std::fabs(x[s * 16 + l]));
      }
      sc_f[s] = amax / 31.0f;
      max_sc = std::max(max_sc, sc_f[s]);
    }
    dst[b].d = FloatToFp16Bits(max_sc / 127.0f);
    const float d_dec = Fp16BitsToFloat(dst[b].d);
    for (int s = 0; s < 16; ++s) {
      dst[b].scales[s] = static_cast<int8_t>(
          d_dec > 0.0f
              ? std::clamp<int>(static_cast<int>(std::nearbyint(sc_f[s] / d_dec)), -127, 127)
              : 0);
    }
    std::memset(dst[b].ql, 0, sizeof(dst[b].ql));
    std::memset(dst[b].qh, 0, sizeof(dst[b].qh));

    for (int half = 0; half < 2; ++half) {
      uint8_t* ql = dst[b].ql + half * 64;
      uint8_t* qh = dst[b].qh + half * 32;
      const int8_t* sc = dst[b].scales + half * 8;
      for (int l = 0; l < 32; ++l) {
        const int is = l >> 4;
        int q[4] = {0};
        for (int q_idx = 0; q_idx < 4; ++q_idx) {
          const float scale = d_dec * static_cast<float>(sc[is + q_idx * 2]);
          const float val = x[half * 128 + q_idx * 32 + l];
          int qi = (scale != 0.0f) ? static_cast<int>(std::nearbyint(val / scale)) + 32 : 32;
          q[q_idx] = std::clamp(qi, 0, 63);
        }
        ql[l] = static_cast<uint8_t>((q[0] & 0x0F) | ((q[2] & 0x0F) << 4));
        ql[l + 32] = static_cast<uint8_t>((q[1] & 0x0F) | ((q[3] & 0x0F) << 4));
        qh[l] = static_cast<uint8_t>(((q[0] >> 4) & 3) | (((q[1] >> 4) & 3) << 2) |
                                     (((q[2] >> 4) & 3) << 4) | (((q[3] >> 4) & 3) << 6));
      }
    }
  }
}

void QuantizeRowFp8E4M3(const float* src, uint8_t* dst, int64_t k) {
  for (int64_t i = 0; i < k; ++i) {
    dst[i] = FloatToFp8E4M3(src[i]);
  }
}

void DequantizeRowCpu(const void* src, formats::WeightDType dtype, float* dst, int64_t k) {
  const auto* raw = static_cast<const uint8_t*>(src);
  switch (dtype) {
    case formats::WeightDType::F32:
      std::memcpy(dst, raw, static_cast<size_t>(k) * sizeof(float));
      return;
    case formats::WeightDType::F16: {
      const auto* h = reinterpret_cast<const uint16_t*>(raw);
      for (int64_t i = 0; i < k; ++i) dst[i] = DecodeFp16Bits(h[i]);
      return;
    }
    case formats::WeightDType::BF16: {
      const auto* b = reinterpret_cast<const uint16_t*>(raw);
      for (int64_t i = 0; i < k; ++i) dst[i] = DecodeBf16Bits(b[i]);
      return;
    }
    case formats::WeightDType::FP8_E4M3: {
      for (int64_t i = 0; i < k; ++i) dst[i] = DecodeFp8E4M3Byte(raw[i]);
      return;
    }
    case formats::WeightDType::Q8_0: {
      const auto* blk = reinterpret_cast<const BlockQ8_0*>(raw);
      for (int64_t b = 0; b < k / 32; ++b) {
        float d = DecodeFp16Bits(blk[b].d);
        for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * static_cast<float>(blk[b].qs[j]);
      }
      return;
    }
    case formats::WeightDType::Q4_0: {
      const auto* blk = reinterpret_cast<const BlockQ4_0*>(raw);
      for (int64_t b = 0; b < k / 32; ++b) {
        float d = DecodeFp16Bits(blk[b].d);
        for (int j = 0; j < 16; ++j) {
          dst[b * 32 + j] = d * static_cast<float>((blk[b].qs[j] & 0x0F) - 8);
          dst[b * 32 + 16 + j] = d * static_cast<float>((blk[b].qs[j] >> 4) - 8);
        }
      }
      return;
    }
    case formats::WeightDType::Q4_K: {
      const auto* blk = reinterpret_cast<const BlockQ4_K*>(raw);
      for (int64_t b = 0; b < k / 256; ++b) {
        const float d = DecodeFp16Bits(blk[b].d);
        const float dmin = DecodeFp16Bits(blk[b].dmin);
        for (int c = 0; c < 4; ++c) {
          uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
          GetScaleMinK4(2 * c, blk[b].scales, &sc1, &m1);
          GetScaleMinK4(2 * c + 1, blk[b].scales, &sc2, &m2);
          for (int l = 0; l < 32; ++l) {
            uint8_t qb = blk[b].qs[c * 32 + l];
            dst[b * 256 + c * 64 + l] = d * sc1 * (qb & 0x0F) - dmin * m1;
            dst[b * 256 + c * 64 + 32 + l] = d * sc2 * (qb >> 4) - dmin * m2;
          }
        }
      }
      return;
    }
    case formats::WeightDType::Q5_K: {
      const auto* blk = reinterpret_cast<const BlockQ5_K*>(raw);
      for (int64_t b = 0; b < k / 256; ++b) {
        const float d = DecodeFp16Bits(blk[b].d);
        const float dmin = DecodeFp16Bits(blk[b].dmin);
        for (int c = 0; c < 4; ++c) {
          uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
          GetScaleMinK4(2 * c, blk[b].scales, &sc1, &m1);
          GetScaleMinK4(2 * c + 1, blk[b].scales, &sc2, &m2);
          for (int l = 0; l < 32; ++l) {
            uint8_t qb = blk[b].qs[c * 32 + l];
            int h1 = ((blk[b].qh[l] >> (2 * c)) & 1) ? 16 : 0;
            int h2 = ((blk[b].qh[l] >> (2 * c + 1)) & 1) ? 16 : 0;
            dst[b * 256 + c * 64 + l] = d * sc1 * ((qb & 0x0F) + h1) - dmin * m1;
            dst[b * 256 + c * 64 + 32 + l] = d * sc2 * ((qb >> 4) + h2) - dmin * m2;
          }
        }
      }
      return;
    }
    case formats::WeightDType::Q6_K: {
      const auto* blk = reinterpret_cast<const BlockQ6_K*>(raw);
      for (int64_t b = 0; b < k / 256; ++b) {
        const float d = DecodeFp16Bits(blk[b].d);
        for (int half = 0; half < 2; ++half) {
          const uint8_t* ql = blk[b].ql + half * 64;
          const uint8_t* qh = blk[b].qh + half * 32;
          const int8_t* sc = blk[b].scales + half * 8;
          for (int l = 0; l < 32; ++l) {
            int is = l >> 4;
            int q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            dst[b * 256 + half * 128 + l] = d * sc[is + 0] * q1;
            dst[b * 256 + half * 128 + 32 + l] = d * sc[is + 2] * q2;
            dst[b * 256 + half * 128 + 64 + l] = d * sc[is + 4] * q3;
            dst[b * 256 + half * 128 + 96 + l] = d * sc[is + 6] * q4;
          }
        }
      }
      return;
    }
    default:
      std::fill(dst, dst + k, 0.0f);
  }
}

void UnswizzleNvfp4BlockScalesCpu(const uint8_t* swizzled, uint8_t* dst_row_major, int64_t num_rows,
                                  int64_t num_col_blocks) {
  const int64_t n_row_blocks = (num_rows + 127) / 128;
  const int64_t n_col_blocks = (num_col_blocks + 3) / 4;
  for (int64_t rb = 0; rb < n_row_blocks; ++rb) {
    for (int64_t cb = 0; cb < n_col_blocks; ++cb) {
      const uint8_t* tile = swizzled + (rb * n_col_blocks + cb) * 512;
      for (int64_t g = 0; g < 4; ++g) {
        const int64_t row_base = rb * 128 + g * 32;
        if (row_base >= num_rows) break;
        const int64_t r_lim = std::min<int64_t>(32, num_rows - row_base);
        for (int64_t r32 = 0; r32 < r_lim; ++r32) {
          uint8_t* dst_row = dst_row_major + (row_base + r32) * num_col_blocks + cb * 4;
          const uint8_t* src_row = tile + r32 * 16 + g * 4;
          const int64_t c_lim = std::min<int64_t>(4, num_col_blocks - cb * 4);
          for (int64_t c4 = 0; c4 < c_lim; ++c4) {
            dst_row[c4] = src_row[c4];
          }
        }
      }
    }
  }
}

void DequantizeNvfp4Cpu(const uint8_t* planar_nvfp4, float scale_2, float* dst, int64_t N,
                        int64_t K) {
  const int64_t half_k = K >> 1;
  const int64_t blocks_k = K >> 4;
  const uint8_t* scale_plane = planar_nvfp4 + N * half_k;
  for (int64_t r = 0; r < N; ++r) {
    const uint8_t* q_row = planar_nvfp4 + r * half_k;
    const uint8_t* s_row = scale_plane + r * blocks_k;
    float* out_row = dst + r * K;
    for (int64_t kb = 0; kb < blocks_k; ++kb) {
      const float sc = DecodeFp8E4M3Byte(s_row[kb]) * scale_2;
      const uint8_t* qb = q_row + kb * 8;
      for (int64_t j = 0; j < 8; ++j) {
        const uint8_t byte = qb[j];
        out_row[kb * 16 + j * 2] = DecodeFp4E2M1Nibble(byte >> 4) * sc;
        out_row[kb * 16 + j * 2 + 1] = DecodeFp4E2M1Nibble(byte & 0x0Fu) * sc;
      }
    }
  }
}

// ============================================================================
// GPU Conversion & Vector Dequant Kernels
// ============================================================================

namespace {

template <typename OutT>
__global__ void DequantLinearVecKernel(const uint8_t* __restrict__ src,
                                       formats::WeightDType dtype, OutT* __restrict__ dst,
                                       int64_t numel) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) {
    return;
  }
  float val = DecodeWeightElem(src, dtype, 0, static_cast<int>(idx), 1, static_cast<int>(numel));
  if constexpr (std::is_same_v<OutT, __half>) {
    dst[idx] = __float2half(val);
  } else {
    dst[idx] = val;
  }
}

__global__ void Fp32ToFp16Kernel(const float* __restrict__ src, __half* __restrict__ dst,
                                 int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = __float2half(src[idx]);
  }
}

__global__ void Fp16ToFp32Kernel(const __half* __restrict__ src, float* __restrict__ dst,
                                 int64_t n) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = __half2float(src[idx]);
  }
}

// Small-M (M <= 8) Compile-Time Specialized Vectorized Warp-per-Output-Row GEMV/GEMM Kernel
template <typename InT, typename OutT, formats::WeightDType kDType>
__global__ void FusedQuantGemvSpecKernel(const InT* __restrict__ A, const uint8_t* __restrict__ B,
                                         formats::WeightDType b_dtype,
                                         const void* __restrict__ bias,
                                         formats::WeightDType bias_dtype, OutT* __restrict__ C,
                                         int M, int N, int K, GemmActivation act, bool accumulate,
                                         float weight_scale) {
  constexpr int kWarpsPerBlock = 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kWarpsPerBlock + warp_id;
  if (n >= N) {
    return;
  }

  float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr ((kDType == formats::WeightDType::F16 || kDType == formats::WeightDType::BF16 ||
                 kDType == formats::WeightDType::FP8_E4M3) &&
                std::is_same_v<InT, __half>) {
    if ((K & 7) == 0 && (K & 3) == 0) {
      for (int k = lane * 4; k < K; k += 128) {
        __half b_h[4];
        if constexpr (kDType == formats::WeightDType::F16) {
          const uint2 raw = *reinterpret_cast<const uint2*>(
              reinterpret_cast<const __half*>(B) + static_cast<int64_t>(n) * K + k);
          memcpy(b_h, &raw, 8);
        } else if constexpr (kDType == formats::WeightDType::BF16) {
          const uint2 raw = *reinterpret_cast<const uint2*>(
              reinterpret_cast<const uint16_t*>(B) + static_cast<int64_t>(n) * K + k);
          uint16_t u[4];
          memcpy(u, &raw, 8);
          #pragma unroll
          for (int j = 0; j < 4; ++j) b_h[j] = __float2half(DecodeBf16Bits(u[j]));
        } else {
          const uint32_t raw = *reinterpret_cast<const uint32_t*>(B + static_cast<int64_t>(n) * K + k);
          uint8_t u[4];
          memcpy(u, &raw, 4);
          #pragma unroll
          for (int j = 0; j < 4; ++j) b_h[j] = DecodeFp8ToHalfFast(u[j]);
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          if (m < M) {
            const uint2 a_raw =
                *reinterpret_cast<const uint2*>(A + static_cast<int64_t>(m) * K + k);
            __half a_h[4];
            memcpy(a_h, &a_raw, 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              sums[m] += __half2float(a_h[j]) * __half2float(b_h[j]);
            }
          }
        }
      }
    } else {
      for (int k = lane; k < K; k += 32) {
        const float w = DecodeWeightElem(B, kDType, n, k, N, K);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          if (m < M) sums[m] += __half2float(A[static_cast<int64_t>(m) * K + k]) * w;
        }
      }
    }
  } else {
    const formats::WeightDType eff_dt =
        (kDType == formats::WeightDType::UNKNOWN) ? b_dtype : kDType;
    for (int k = lane; k < K; k += 32) {
      const float w = DecodeWeightElem(B, eff_dt, n, k, N, K);
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < M) {
          float a_val = 0.0f;
          if constexpr (std::is_same_v<InT, __half>) {
            a_val = __half2float(A[static_cast<int64_t>(m) * K + k]);
          } else {
            a_val = A[static_cast<int64_t>(m) * K + k];
          }
          sums[m] += a_val * w;
        }
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (m < M) {
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sums[m] += __shfl_down_sync(0xFFFFFFFFu, sums[m], offset);
      }
    }
  }

  if (lane == 0) {
    const float b_val = ReadBiasElem(bias, bias_dtype, n);
    for (int m = 0; m < M; ++m) {
      float out_v = ApplyEpilogueAct(sums[m] * weight_scale + b_val, act);
      const int64_t idx = static_cast<int64_t>(m) * N + n;
      if (accumulate) {
        if constexpr (std::is_same_v<OutT, __half>) {
          out_v += __half2float(C[idx]);
        } else {
          out_v += C[idx];
        }
      }
      if constexpr (std::is_same_v<OutT, __half>) {
        C[idx] = __float2half(out_v);
      } else {
        C[idx] = out_v;
      }
    }
  }
}

// ============================================================================
// Hyper-Optimized Tensor Core WMMA Fused Dequantization GEMM Kernel
//   BM=128, BN=64, BK=32 | 8 Warps (256 threads/CTA) | 4x2 warp grid (32x32/warp)
//   - Compile-time specialized WeightDType (zero inner-loop switch branches)
//   - Vectorized 128-bit (uint4) coalesced loads & shared stores
//   - Per-sub-block scale hoisting for Q4_K / Q5_K / Q6_K / Q8_0 (8x fewer scale decodes)
//   - Register-pipelined double-buffered shared memory (1 __syncthreads() per BK tile)
// ============================================================================

template <typename InT>
__device__ __forceinline__ uint4 LoadA8Halfs(const InT* __restrict__ A, int gm, int gk, int M,
                                             int K) {
  __half vals[8];
  if (gm < M) {
    if constexpr (std::is_same_v<InT, __half>) {
      if (gk + 8 <= K && ((K & 7) == 0)) {
        return *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(gm) * K + gk);
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[j] = (gk + j < K) ? A[static_cast<int64_t>(gm) * K + gk + j] : __float2half(0.0f);
      }
    } else {
      if (gk + 8 <= K && ((K & 3) == 0)) {
        const float4 f0 = *reinterpret_cast<const float4*>(A + static_cast<int64_t>(gm) * K + gk);
        const float4 f1 =
            *reinterpret_cast<const float4*>(A + static_cast<int64_t>(gm) * K + gk + 4);
        vals[0] = __float2half(f0.x);
        vals[1] = __float2half(f0.y);
        vals[2] = __float2half(f0.z);
        vals[3] = __float2half(f0.w);
        vals[4] = __float2half(f1.x);
        vals[5] = __float2half(f1.y);
        vals[6] = __float2half(f1.z);
        vals[7] = __float2half(f1.w);
      } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          vals[j] = (gk + j < K) ? __float2half(A[static_cast<int64_t>(gm) * K + gk + j])
                                 : __float2half(0.0f);
        }
      }
    }
  } else {
    #pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] = __float2half(0.0f);
  }
  uint4 out;
  memcpy(&out, vals, 16);
  return out;
}

template <formats::WeightDType kDType>
__device__ __forceinline__ uint4 LoadDequantB8Halfs(const uint8_t* __restrict__ B,
                                                    formats::WeightDType runtime_dtype, int gn,
                                                    int gk, int N, int K) {
  __half vals[8];
  if (gn >= N || gk >= K) {
    uint4 z{0, 0, 0, 0};
    return z;
  }

  if constexpr (kDType == formats::WeightDType::F16) {
    if (gk + 8 <= K && ((K & 7) == 0)) {
      return *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(B) +
                                             static_cast<int64_t>(gn) * K + gk);
    }
    const __half* row = reinterpret_cast<const __half*>(B) + static_cast<int64_t>(gn) * K;
    #pragma unroll
    for (int j = 0; j < 8; ++j) vals[j] = (gk + j < K) ? row[gk + j] : __float2half(0.0f);
  } else if constexpr (kDType == formats::WeightDType::BF16) {
    const uint16_t* row = reinterpret_cast<const uint16_t*>(B) + static_cast<int64_t>(gn) * K;
    if (gk + 8 <= K && ((K & 7) == 0)) {
      uint4 raw = *reinterpret_cast<const uint4*>(row + gk);
      uint16_t b16[8];
      memcpy(b16, &raw, 16);
      #pragma unroll
      for (int j = 0; j < 8; ++j) vals[j] = __float2half(DecodeBf16Bits(b16[j]));
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[j] = (gk + j < K) ? __float2half(DecodeBf16Bits(row[gk + j])) : __float2half(0.0f);
      }
    }
  } else if constexpr (kDType == formats::WeightDType::F32) {
    const float* row = reinterpret_cast<const float*>(B) + static_cast<int64_t>(gn) * K;
    if (gk + 8 <= K && ((K & 3) == 0)) {
      float4 f0 = *reinterpret_cast<const float4*>(row + gk);
      float4 f1 = *reinterpret_cast<const float4*>(row + gk + 4);
      vals[0] = __float2half(f0.x);
      vals[1] = __float2half(f0.y);
      vals[2] = __float2half(f0.z);
      vals[3] = __float2half(f0.w);
      vals[4] = __float2half(f1.x);
      vals[5] = __float2half(f1.y);
      vals[6] = __float2half(f1.z);
      vals[7] = __float2half(f1.w);
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[j] = (gk + j < K) ? __float2half(row[gk + j]) : __float2half(0.0f);
      }
    }
  } else if constexpr (kDType == formats::WeightDType::FP8_E4M3) {
    const uint8_t* row = B + static_cast<int64_t>(gn) * K;
    if (gk + 8 <= K && ((K & 7) == 0)) {
      uint2 raw = *reinterpret_cast<const uint2*>(row + gk);
      uint8_t b8[8];
      memcpy(b8, &raw, 8);
      #pragma unroll
      for (int j = 0; j < 8; ++j) vals[j] = DecodeFp8ToHalfFast(b8[j]);
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        vals[j] = (gk + j < K) ? DecodeFp8ToHalfFast(row[gk + j]) : __float2half(0.0f);
      }
    }
  } else if constexpr (kDType == formats::WeightDType::Q8_0) {
    const int blocks_per_row = K >> 5;
    const BlockQ8_0* blk = reinterpret_cast<const BlockQ8_0*>(B) +
                           static_cast<int64_t>(gn) * blocks_per_row + (gk >> 5);
    const float d = DecodeFp16Bits(blk->d);
    const int base = gk & 31;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = __float2half(d * static_cast<float>(blk->qs[base + j]));
    }
  } else if constexpr (kDType == formats::WeightDType::Q4_K) {
    const int blocks_per_row = K >> 8;
    const BlockQ4_K* blk = reinterpret_cast<const BlockQ4_K*>(B) +
                           static_cast<int64_t>(gn) * blocks_per_row + (gk >> 8);
    const float d = DecodeFp16Bits(blk->d);
    const float dmin = DecodeFp16Bits(blk->dmin);
    const int sub = gk & 255;
    const int chunk = sub >> 6;
    const int is_high = (sub >> 5) & 1;
    const int l = sub & 31;
    uint8_t sc = 0, m = 0;
    GetScaleMinK4(2 * chunk + is_high, blk->scales, &sc, &m);
    const float ds = d * static_cast<float>(sc);
    const float dm = dmin * static_cast<float>(m);
    const uint8_t* qs = blk->qs + chunk * 32 + l;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint8_t qb = qs[j];
      const int q = is_high ? (qb >> 4) : (qb & 0x0F);
      vals[j] = __float2half(ds * static_cast<float>(q) - dm);
    }
  } else if constexpr (kDType == formats::WeightDType::Q5_K) {
    const int blocks_per_row = K >> 8;
    const BlockQ5_K* blk = reinterpret_cast<const BlockQ5_K*>(B) +
                           static_cast<int64_t>(gn) * blocks_per_row + (gk >> 8);
    const float d = DecodeFp16Bits(blk->d);
    const float dmin = DecodeFp16Bits(blk->dmin);
    const int sub = gk & 255;
    const int chunk = sub >> 6;
    const int is_high = (sub >> 5) & 1;
    const int l = sub & 31;
    uint8_t sc = 0, m = 0;
    GetScaleMinK4(2 * chunk + is_high, blk->scales, &sc, &m);
    const float ds = d * static_cast<float>(sc);
    const float dm = dmin * static_cast<float>(m);
    const int hbit = 2 * chunk + is_high;
    const uint8_t* qs = blk->qs + chunk * 32 + l;
    const uint8_t* qh = blk->qh + l;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint8_t qb = qs[j];
      const int ql = is_high ? (qb >> 4) : (qb & 0x0F);
      const int h = ((qh[j] >> hbit) & 1) ? 16 : 0;
      vals[j] = __float2half(ds * static_cast<float>(ql + h) - dm);
    }
  } else if constexpr (kDType == formats::WeightDType::Q6_K) {
    const int blocks_per_row = K >> 8;
    const BlockQ6_K* blk = reinterpret_cast<const BlockQ6_K*>(B) +
                           static_cast<int64_t>(gn) * blocks_per_row + (gk >> 8);
    const float d = DecodeFp16Bits(blk->d);
    const int sub = gk & 255;
    const int half = sub >> 7;
    const int q_idx = (sub >> 5) & 3;
    const int l = sub & 31;
    const int is = l >> 4;
    const float scale = d * static_cast<float>(blk->scales[half * 8 + is + q_idx * 2]);
    const uint8_t* ql_ptr = blk->ql + half * 64 + ((q_idx & 1) ? 32 : 0) + l;
    const uint8_t* qh_ptr = blk->qh + half * 32 + l;
    const int qh_shift = q_idx * 2;
    const bool ql_hi = (q_idx >= 2);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ql_val = ql_hi ? (ql_ptr[j] >> 4) : (ql_ptr[j] & 0x0F);
      const int qh_val = (qh_ptr[j] >> qh_shift) & 3;
      const int q = (ql_val | (qh_val << 4)) - 32;
      vals[j] = __float2half(scale * static_cast<float>(q));
    }
  } else if constexpr (kDType == formats::WeightDType::NVFP4) {
    const int64_t half_k = K >> 1;
    const uint8_t* q_row = B + static_cast<int64_t>(gn) * half_k;
    const uint8_t* scale_plane = B + static_cast<int64_t>(N) * half_k;
    const float bs = DecodeFp8E4M3Byte(scale_plane[static_cast<int64_t>(gn) * (K >> 4) + (gk >> 4)]);
    if (gk + 8 <= K && ((K & 15) == 0)) {
      uint32_t packed = *reinterpret_cast<const uint32_t*>(q_row + (gk >> 1));
      uint8_t b4[4];
      memcpy(b4, &packed, 4);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        vals[j * 2] = __float2half(DecodeFp4E2M1Nibble(b4[j] >> 4) * bs);
        vals[j * 2 + 1] = __float2half(DecodeFp4E2M1Nibble(b4[j] & 0x0Fu) * bs);
      }
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c = gk + j;
        if (c < K) {
          const uint8_t qb = q_row[c >> 1];
          const uint8_t nib = (c & 1) == 0 ? (qb >> 4) : (qb & 0x0Fu);
          vals[j] = __float2half(DecodeFp4E2M1Nibble(nib) * bs);
        } else {
          vals[j] = __float2half(0.0f);
        }
      }
    }
  } else {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      vals[j] = (gk + j < K) ? __float2half(DecodeWeightElem(B, runtime_dtype, gn, gk + j, N, K))
                             : __float2half(0.0f);
    }
  }

  uint4 out;
  memcpy(&out, vals, 16);
  return out;
}

// ============================================================================
// Ampere+ PTX Tensor Core (mma.sync.aligned.m16n8k16) Fused Dequant GEMM
//   1. Main Large-Tile Kernel: BM=128, BN=128, BK=32 (8 warps, 2x less A traffic,
//      zero smem_C epilogue, cp.async + ldmatrix + direct register store).
//   2. Compact Small-Tile LoRA/Txt Kernel: BM=32, BN=16, BK=32 (2 warps) for
//      low-rank LoRA / small-M projections without CTA thread waste.
//   3. Legacy WMMA fallback retained strictly for Turing (sm_75).
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ uint32_t QuantSmemU32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void QuantCpAsync16B(void* smem_dst, const void* gmem_src) {
  const uint32_t s = QuantSmemU32(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void QuantCpAsyncZeroOrCopy16B(void* smem_dst, const void* gmem_src,
                                                          bool cond) {
  if (cond) {
    QuantCpAsync16B(smem_dst, gmem_src);
  } else {
    *reinterpret_cast<uint4*>(smem_dst) = uint4{0, 0, 0, 0};
  }
}

__device__ __forceinline__ void QuantCpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kN>
__device__ __forceinline__ void QuantCpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kN) : "memory");
}

__device__ __forceinline__ void QuantLdMatrixX4(uint32_t (&dst)[4], const void* smem_ptr) {
  const uint32_t s = QuantSmemU32(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
               : "r"(s));
}

__device__ __forceinline__ void QuantLdMatrixX2(uint32_t (&dst)[2], const void* smem_ptr) {
  const uint32_t s = QuantSmemU32(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(dst[0]), "=r"(dst[1])
               : "r"(s));
}

__device__ __forceinline__ void QuantMmaM16N8K16(float (&d)[4], const uint32_t (&a)[4],
                                                 const uint32_t (&b)[2], const float (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
        "f"(c[2]), "f"(c[3]));
}

#endif  // __CUDA_ARCH__ >= 800

template <typename InT, typename OutT, formats::WeightDType kDType>
__global__ __launch_bounds__(256, 2) void FusedQuantAmpereGemmKernel(
    const InT* __restrict__ A, const uint8_t* __restrict__ B, formats::WeightDType runtime_dtype,
    const void* __restrict__ bias, formats::WeightDType bias_dtype, OutT* __restrict__ C, int M,
    int N, int K, GemmActivation act, bool accumulate, float weight_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int LD_SMEM = BK + 8;  // 40 halfs = 80B (16B aligned + bank skew)

  __shared__ __half smem_A[2][BM][LD_SMEM];  // 20,480 B
  __shared__ __half smem_B[2][BN][LD_SMEM];  // 10,240 B -> 30,720 B total!

  const int tid = threadIdx.x;  // 0..255
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96 (2 M-tiles of 16)
  const int warp_n = (warp_id & 1) * 32;   // 0, 32 (4 N-tiles of 8)

  const int block_m = blockIdx.y * BM;
  const int block_n = blockIdx.x * BN;
  const int load_r = tid >> 2;        // 0..63
  const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24

  const bool a_async_ok = std::is_same_v<InT, __half> && ((K & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(A) & 15u) == 0);
  const bool b_async_ok = (kDType == formats::WeightDType::F16) && ((K & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(B) & 15u) == 0);

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  // Prologue: load first BK tile into shared buffer 0
  {
    const int r0 = load_r, r1 = load_r + 64;
    if (a_async_ok) {
      QuantCpAsyncZeroOrCopy16B(&smem_A[0][r0][load_c],
                                A + static_cast<int64_t>(block_m + r0) * K + load_c,
                                (block_m + r0 < M) && (load_c + 8 <= K));
      QuantCpAsyncZeroOrCopy16B(&smem_A[0][r1][load_c],
                                A + static_cast<int64_t>(block_m + r1) * K + load_c,
                                (block_m + r1 < M) && (load_c + 8 <= K));
    } else {
      *reinterpret_cast<uint4*>(&smem_A[0][r0][load_c]) = LoadA8Halfs(A, block_m + r0, load_c, M, K);
      *reinterpret_cast<uint4*>(&smem_A[0][r1][load_c]) = LoadA8Halfs(A, block_m + r1, load_c, M, K);
    }
    if (b_async_ok) {
      QuantCpAsyncZeroOrCopy16B(
          &smem_B[0][r0][load_c],
          reinterpret_cast<const __half*>(B) + static_cast<int64_t>(block_n + r0) * K + load_c,
          (block_n + r0 < N) && (load_c + 8 <= K));
    } else {
      *reinterpret_cast<uint4*>(&smem_B[0][r0][load_c]) =
          LoadDequantB8Halfs<kDType>(B, runtime_dtype, block_n + r0, load_c, N, K);
    }
    if (a_async_ok || b_async_ok) {
      QuantCpAsyncCommit();
      QuantCpAsyncWait<0>();
    }
  }
  __syncthreads();

  int buf = 0;
  for (int k_tile = 0; k_tile < K; k_tile += BK) {
    const int next_k = k_tile + BK;
    const int next_buf = buf ^ 1;
    uint4 next_a0{0, 0, 0, 0}, next_a1{0, 0, 0, 0}, next_b0{0, 0, 0, 0};

    if (next_k < K) {
      const int r0 = load_r, r1 = load_r + 64;
      const int c = next_k + load_c;
      if (a_async_ok) {
        QuantCpAsyncZeroOrCopy16B(&smem_A[next_buf][r0][load_c],
                                  A + static_cast<int64_t>(block_m + r0) * K + c,
                                  (block_m + r0 < M) && (c + 8 <= K));
        QuantCpAsyncZeroOrCopy16B(&smem_A[next_buf][r1][load_c],
                                  A + static_cast<int64_t>(block_m + r1) * K + c,
                                  (block_m + r1 < M) && (c + 8 <= K));
      } else {
        next_a0 = LoadA8Halfs(A, block_m + r0, c, M, K);
        next_a1 = LoadA8Halfs(A, block_m + r1, c, M, K);
      }
      if (b_async_ok) {
        QuantCpAsyncZeroOrCopy16B(
            &smem_B[next_buf][r0][load_c],
            reinterpret_cast<const __half*>(B) + static_cast<int64_t>(block_n + r0) * K + c,
            (block_n + r0 < N) && (c + 8 <= K));
      } else {
        next_b0 = LoadDequantB8Halfs<kDType>(B, runtime_dtype, block_n + r0, c, N, K);
      }
      if (a_async_ok || b_async_ok) QuantCpAsyncCommit();
    }

    #pragma unroll
    for (int k_sub = 0; k_sub < BK; k_sub += 16) {
      uint32_t a_reg[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        QuantLdMatrixX4(a_reg[mi],
                        &smem_A[buf][warp_m + mi * 16 + (lane & 15)][k_sub + ((lane >> 4) << 3)]);
      }
      const int b_k_col = k_sub + ((lane >> 3) & 1) * 8;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t b_reg[2];
        QuantLdMatrixX2(b_reg, &smem_B[buf][warp_n + ni * 8 + (lane & 7)][b_k_col]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          QuantMmaM16N8K16(acc[mi][ni], a_reg[mi], b_reg, acc[mi][ni]);
        }
      }
    }

    if (next_k < K) {
      const int r0 = load_r, r1 = load_r + 64;
      if (!a_async_ok) {
        *reinterpret_cast<uint4*>(&smem_A[next_buf][r0][load_c]) = next_a0;
        *reinterpret_cast<uint4*>(&smem_A[next_buf][r1][load_c]) = next_a1;
      }
      if (!b_async_ok) {
        *reinterpret_cast<uint4*>(&smem_B[next_buf][r0][load_c]) = next_b0;
      }
      if (a_async_ok || b_async_ok) QuantCpAsyncWait<0>();
      buf = next_buf;
      __syncthreads();
    }
  }

  // Zero smem_C direct register-to-global epilogue!
  const int group = lane >> 2;
  const int col_pair = (lane & 3) * 2;
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int gn0 = block_n + warp_n + ni * 8 + col_pair;
    const int gn1 = gn0 + 1;
    const float b0 = (gn0 < N) ? ReadBiasElem(bias, bias_dtype, gn0) : 0.0f;
    const float b1 = (gn1 < N) ? ReadBiasElem(bias, bias_dtype, gn1) : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int gm0 = block_m + warp_m + mi * 16 + group;
      const int gm1 = gm0 + 8;
      auto store_elem = [&](int gm, int gn, float reg_v, float bv) {
        if (gm >= M || gn >= N) return;
        float v = ApplyEpilogueAct(reg_v * weight_scale + bv, act);
        const int64_t idx = static_cast<int64_t>(gm) * N + gn;
        if (accumulate) {
          if constexpr (std::is_same_v<OutT, __half>) v += __half2float(C[idx]);
          else v += C[idx];
        }
        if constexpr (std::is_same_v<OutT, __half>) C[idx] = __float2half(v);
        else C[idx] = v;
      };
      store_elem(gm0, gn0, acc[mi][ni][0], b0);
      store_elem(gm0, gn1, acc[mi][ni][1], b1);
      store_elem(gm1, gn0, acc[mi][ni][2], b0);
      store_elem(gm1, gn1, acc[mi][ni][3], b1);
    }
  }
#else
  (void)A; (void)B; (void)runtime_dtype; (void)bias; (void)bias_dtype; (void)C; (void)M; (void)N;
  (void)K; (void)act; (void)accumulate; (void)weight_scale;
#endif
}

// Compact Ampere PTX Kernel for small-M or low-rank LoRA matrices (BM=32, BN=16, BK=32, 2 warps)
template <typename InT, typename OutT, formats::WeightDType kDType>
__global__ __launch_bounds__(64, 4) void FusedQuantAmpereSmallKernel(
    const InT* __restrict__ A, const uint8_t* __restrict__ B, formats::WeightDType runtime_dtype,
    const void* __restrict__ bias, formats::WeightDType bias_dtype, OutT* __restrict__ C, int M,
    int N, int K, GemmActivation act, bool accumulate, float weight_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 32;
  constexpr int BN = 16;
  constexpr int BK = 32;
  constexpr int LD_SMEM = BK + 8;

  __shared__ __half smem_A[BM][LD_SMEM];
  __shared__ __half smem_B[BN][LD_SMEM];

  const int tid = threadIdx.x;  // 0..63
  const int warp_id = tid >> 5;  // 0 or 1 -> warp_m = warp_id * 16
  const int lane = tid & 31;
  const int warp_m = warp_id * 16;

  const int block_m = blockIdx.y * BM;
  const int block_n = blockIdx.x * BN;
  const int load_r = tid >> 2;        // 0..15
  const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24

  float acc[2][4] = {{0}};
  for (int k_tile = 0; k_tile < K; k_tile += BK) {
    *reinterpret_cast<uint4*>(&smem_A[load_r][load_c]) =
        LoadA8Halfs(A, block_m + load_r, k_tile + load_c, M, K);
    *reinterpret_cast<uint4*>(&smem_A[load_r + 16][load_c]) =
        LoadA8Halfs(A, block_m + load_r + 16, k_tile + load_c, M, K);
    *reinterpret_cast<uint4*>(&smem_B[load_r][load_c]) =
        LoadDequantB8Halfs<kDType>(B, runtime_dtype, block_n + load_r, k_tile + load_c, N, K);
    __syncthreads();

    #pragma unroll
    for (int k_sub = 0; k_sub < BK; k_sub += 16) {
      uint32_t a_reg[4];
      QuantLdMatrixX4(a_reg, &smem_A[warp_m + (lane & 15)][k_sub + ((lane >> 4) << 3)]);
      const int b_k_col = k_sub + ((lane >> 3) & 1) * 8;
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        uint32_t b_reg[2];
        QuantLdMatrixX2(b_reg, &smem_B[ni * 8 + (lane & 7)][b_k_col]);
        QuantMmaM16N8K16(acc[ni], a_reg, b_reg, acc[ni]);
      }
    }
    __syncthreads();
  }

  const int group = lane >> 2;
  const int col_pair = (lane & 3) * 2;
  #pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int gn0 = block_n + ni * 8 + col_pair;
    const int gn1 = gn0 + 1;
    const int gm0 = block_m + warp_m + group;
    const int gm1 = gm0 + 8;
    const float b0 = (gn0 < N) ? ReadBiasElem(bias, bias_dtype, gn0) : 0.0f;
    const float b1 = (gn1 < N) ? ReadBiasElem(bias, bias_dtype, gn1) : 0.0f;
    auto st = [&](int gm, int gn, float reg_v, float bv) {
      if (gm >= M || gn >= N) return;
      float v = ApplyEpilogueAct(reg_v * weight_scale + bv, act);
      const int64_t idx = static_cast<int64_t>(gm) * N + gn;
      if (accumulate) {
        if constexpr (std::is_same_v<OutT, __half>) v += __half2float(C[idx]);
        else v += C[idx];
      }
      if constexpr (std::is_same_v<OutT, __half>) C[idx] = __float2half(v);
      else C[idx] = v;
    };
    st(gm0, gn0, acc[ni][0], b0);
    st(gm0, gn1, acc[ni][1], b1);
    st(gm1, gn0, acc[ni][2], b0);
    st(gm1, gn1, acc[ni][3], b1);
  }
#else
  (void)A; (void)B; (void)runtime_dtype; (void)bias; (void)bias_dtype; (void)C; (void)M; (void)N;
  (void)K; (void)act; (void)accumulate; (void)weight_scale;
#endif
}

template <typename InT, typename OutT, formats::WeightDType kDType>
__global__ __launch_bounds__(256, 2) void FusedQuantWmmaGemmKernel(
    const InT* __restrict__ A, const uint8_t* __restrict__ B, formats::WeightDType runtime_dtype,
    const void* __restrict__ bias, formats::WeightDType bias_dtype, OutT* __restrict__ C, int M,
    int N, int K, GemmActivation act, bool accumulate, float weight_scale) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int SKEW = 8;
  constexpr int LD_SMEM = BK + SKEW;  // 40 halfs = 80 bytes (16B aligned, bank-conflict free)

  __shared__ union {
    struct {
      __half smem_A[2][BM][LD_SMEM];
      __half smem_B[2][BN][LD_SMEM];
    } ab;
    float smem_C[8][16][20];  // Per-warp 16x16 epilogue staging with +4 skew
  } shared;

  const int tid = threadIdx.x;  // 0..255
  const int warp_id = tid >> 5;  // 0..7
  const int warp_m = (warp_id >> 1) * 32;  // 0, 32, 64, 96
  const int warp_n = (warp_id & 1) * 32;   // 0, 32

  const int block_m = blockIdx.y * BM;
  const int block_n = blockIdx.x * BN;

  const int load_r = tid >> 2;        // 0..63
  const int load_c = (tid & 3) << 3;  // 0, 8, 16, 24

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      wmma::fill_fragment(acc[mi][ni], 0.0f);
    }
  }

  // Prologue: load first BK tile into shared buffer 0.
  {
    const uint4 a0 = LoadA8Halfs(A, block_m + load_r, load_c, M, K);
    const uint4 a1 = LoadA8Halfs(A, block_m + load_r + 64, load_c, M, K);
    const uint4 b0 = LoadDequantB8Halfs<kDType>(B, runtime_dtype, block_n + load_r, load_c, N, K);
    *reinterpret_cast<uint4*>(&shared.ab.smem_A[0][load_r][load_c]) = a0;
    *reinterpret_cast<uint4*>(&shared.ab.smem_A[0][load_r + 64][load_c]) = a1;
    *reinterpret_cast<uint4*>(&shared.ab.smem_B[0][load_r][load_c]) = b0;
  }
  __syncthreads();

  int buf = 0;
  for (int k_tile = 0; k_tile < K; k_tile += BK) {
    const int next_k = k_tile + BK;
    uint4 next_a0{0, 0, 0, 0}, next_a1{0, 0, 0, 0}, next_b0{0, 0, 0, 0};
    if (next_k < K) {
      next_a0 = LoadA8Halfs(A, block_m + load_r, next_k + load_c, M, K);
      next_a1 = LoadA8Halfs(A, block_m + load_r + 64, next_k + load_c, M, K);
      next_b0 = LoadDequantB8Halfs<kDType>(B, runtime_dtype, block_n + load_r, next_k + load_c, N,
                                           K);
    }

    // Tensor Core WMMA across BK=32 on current shared buffer while next tile loads in registers.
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

    if (next_k < K) {
      const int next_buf = buf ^ 1;
      *reinterpret_cast<uint4*>(&shared.ab.smem_A[next_buf][load_r][load_c]) = next_a0;
      *reinterpret_cast<uint4*>(&shared.ab.smem_A[next_buf][load_r + 64][load_c]) = next_a1;
      *reinterpret_cast<uint4*>(&shared.ab.smem_B[next_buf][load_r][load_c]) = next_b0;
      buf = next_buf;
      __syncthreads();
    }
  }

  __syncthreads();

  // Epilogue: store each warp's 16x16 FP32 fragments via shared memory, fuse bias + activation.
  const int lane = tid & 31;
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
        const int gn = tile_n + c;
        if (gm < M && gn < N) {
          float v = shared.smem_C[warp_id][r][c] * weight_scale + ReadBiasElem(bias, bias_dtype, gn);
          v = ApplyEpilogueAct(v, act);
          const int64_t out_idx = static_cast<int64_t>(gm) * N + gn;
          if (accumulate) {
            if constexpr (std::is_same_v<OutT, __half>) {
              v += __half2float(C[out_idx]);
            } else {
              v += C[out_idx];
            }
          }
          if constexpr (std::is_same_v<OutT, __half>) {
            C[out_idx] = __float2half(v);
          } else {
            C[out_idx] = v;
          }
        }
      }
      __syncwarp();
    }
  }
#else
  (void)A; (void)B; (void)runtime_dtype; (void)bias; (void)bias_dtype; (void)C; (void)M; (void)N;
  (void)K; (void)act; (void)accumulate; (void)weight_scale;
#endif
}

inline bool IsAmpereOrNewerQuant() {
  static int cached_cc = []() {
    int dev = 0, major = 7;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    }
    return major;
  }();
  return cached_cc >= 8;
}

template <typename InT, typename OutT, formats::WeightDType kDType>
void LaunchTypedGemm(const InT* d_A, const uint8_t* b_raw, formats::WeightDType b_dtype,
                     const void* d_bias, formats::WeightDType bias_dtype, OutT* d_C, int M, int N,
                     int K, cudaStream_t stream, GemmActivation act, bool accumulate,
                     float weight_scale) {
  if (IsAmpereOrNewerQuant()) {
    if (M <= 48 || N <= 32) {
      dim3 grid((N + 15) / 16, (M + 31) / 32);
      FusedQuantAmpereSmallKernel<InT, OutT, kDType><<<grid, 64, 0, stream>>>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act, accumulate, weight_scale);
    } else {
      dim3 grid((N + 63) / 64, (M + 127) / 128);
      FusedQuantAmpereGemmKernel<InT, OutT, kDType><<<grid, 256, 0, stream>>>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act, accumulate, weight_scale);
    }
  } else {
    dim3 grid((N + 63) / 64, (M + 127) / 128);
    FusedQuantWmmaGemmKernel<InT, OutT, kDType><<<grid, 256, 0, stream>>>(
        d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act, accumulate, weight_scale);
  }
}

template <typename InT, typename OutT>
void DispatchWmmaGemm(const InT* d_A, const void* d_B, formats::WeightDType b_dtype,
                      const void* d_bias, formats::WeightDType bias_dtype, OutT* d_C, int M, int N,
                      int K, cudaStream_t stream, GemmActivation act, bool accumulate,
                      float weight_scale) {
  const auto* b_raw = static_cast<const uint8_t*>(d_B);
  switch (b_dtype) {
    case formats::WeightDType::F16:
      LaunchTypedGemm<InT, OutT, formats::WeightDType::F16>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream, act, accumulate,
          weight_scale);
      break;
    case formats::WeightDType::BF16:
      LaunchTypedGemm<InT, OutT, formats::WeightDType::BF16>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream, act, accumulate,
          weight_scale);
      break;
    case formats::WeightDType::FP8_E4M3:
      LaunchTypedGemm<InT, OutT, formats::WeightDType::FP8_E4M3>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream, act, accumulate,
          weight_scale);
      break;
    case formats::WeightDType::Q8_0:
      LaunchTypedGemm<InT, OutT, formats::WeightDType::Q8_0>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream, act, accumulate,
          weight_scale);
      break;
    case formats::WeightDType::Q4_K:
      LaunchTypedGemm<InT, OutT, formats::WeightDType::Q4_K>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream, act, accumulate,
          weight_scale);
      break;
    case formats::WeightDType::NVFP4:
      LaunchTypedGemm<InT, OutT, formats::WeightDType::NVFP4>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream, act, accumulate,
          weight_scale);
      break;
    default:
      LaunchTypedGemm<InT, OutT, formats::WeightDType::UNKNOWN>(
          d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream, act, accumulate,
          weight_scale);
      break;
  }
}

__global__ void UnswizzleNvfp4BlockScalesKernel(const uint8_t* __restrict__ swizzled,
                                               uint8_t* __restrict__ dst_row_major,
                                               int64_t num_rows, int64_t num_col_blocks) {
  const int64_t total = num_rows * num_col_blocks;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t cb = idx % num_col_blocks;
  const int64_t r = idx / num_col_blocks;
  const int64_t rb = r >> 7;
  const int64_t g = (r >> 5) & 3;
  const int64_t r32 = r & 31;
  const int64_t c_blk = cb >> 2;
  const int64_t c4 = cb & 3;
  const int64_t n_cb4 = (num_col_blocks + 3) >> 2;
  const int64_t src_idx = (rb * n_cb4 + c_blk) * 512 + r32 * 16 + g * 4 + c4;
  dst_row_major[idx] = swizzled[src_idx];
}

}  // namespace

void launch_unswizzle_nvfp4_scales_gpu(const uint8_t* d_swizzled, uint8_t* d_row_major,
                                       int64_t num_rows, int64_t num_col_blocks,
                                       cudaStream_t stream) {
  const int64_t total = num_rows * num_col_blocks;
  if (total <= 0) return;
  UnswizzleNvfp4BlockScalesKernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
      d_swizzled, d_row_major, num_rows, num_col_blocks);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_dequantize_to_fp32(const void* d_src, formats::WeightDType src_dtype, float* d_dst,
                               int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  const int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  DequantLinearVecKernel<float><<<blocks, threads, 0, stream>>>(
      static_cast<const uint8_t*>(d_src), src_dtype, d_dst, numel);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_dequantize_to_fp16(const void* d_src, formats::WeightDType src_dtype, __half* d_dst,
                               int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  const int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  DequantLinearVecKernel<__half><<<blocks, threads, 0, stream>>>(
      static_cast<const uint8_t*>(d_src), src_dtype, d_dst, numel);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_fp32_to_fp16(const float* d_src, __half* d_dst, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  const int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  Fp32ToFp16Kernel<<<blocks, threads, 0, stream>>>(d_src, d_dst, numel);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_fp16_to_fp32(const __half* d_src, float* d_dst, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return;
  const int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  Fp16ToFp32Kernel<<<blocks, threads, 0, stream>>>(d_src, d_dst, numel);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_quant_gemm_f16(const __half* d_A, const void* d_B, formats::WeightDType b_dtype,
                                 const void* d_bias, formats::WeightDType bias_dtype, __half* d_C,
                                 int M, int N, int K, cudaStream_t stream, GemmActivation act,
                                 bool accumulate, float weight_scale) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8) {
    const int blocks = (N + 3) / 4;
    const auto* b_raw = static_cast<const uint8_t*>(d_B);
    switch (b_dtype) {
      case formats::WeightDType::F16:
        FusedQuantGemvSpecKernel<__half, __half, formats::WeightDType::F16>
            <<<blocks, 128, 0, stream>>>(d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act,
                                         accumulate, weight_scale);
        break;
      case formats::WeightDType::BF16:
        FusedQuantGemvSpecKernel<__half, __half, formats::WeightDType::BF16>
            <<<blocks, 128, 0, stream>>>(d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act,
                                         accumulate, weight_scale);
        break;
      case formats::WeightDType::FP8_E4M3:
        FusedQuantGemvSpecKernel<__half, __half, formats::WeightDType::FP8_E4M3>
            <<<blocks, 128, 0, stream>>>(d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act,
                                         accumulate, weight_scale);
        break;
      case formats::WeightDType::NVFP4:
        FusedQuantGemvSpecKernel<__half, __half, formats::WeightDType::NVFP4>
            <<<blocks, 128, 0, stream>>>(d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act,
                                         accumulate, weight_scale);
        break;
      case formats::WeightDType::Q4_K:
        FusedQuantGemvSpecKernel<__half, __half, formats::WeightDType::Q4_K>
            <<<blocks, 128, 0, stream>>>(d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act,
                                         accumulate, weight_scale);
        break;
      default:
        FusedQuantGemvSpecKernel<__half, __half, formats::WeightDType::UNKNOWN>
            <<<blocks, 128, 0, stream>>>(d_A, b_raw, b_dtype, d_bias, bias_dtype, d_C, M, N, K, act,
                                         accumulate, weight_scale);
        break;
    }
  } else {
    DispatchWmmaGemm<__half, __half>(d_A, d_B, b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream,
                                     act, accumulate, weight_scale);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_quant_gemm_f32(const float* d_A, const void* d_B, formats::WeightDType b_dtype,
                                 const void* d_bias, formats::WeightDType bias_dtype, float* d_C,
                                 int M, int N, int K, cudaStream_t stream, GemmActivation act,
                                 bool accumulate, float weight_scale) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8) {
    const int blocks = (N + 3) / 4;
    FusedQuantGemvSpecKernel<float, float, formats::WeightDType::UNKNOWN>
        <<<blocks, 128, 0, stream>>>(d_A, static_cast<const uint8_t*>(d_B), b_dtype, d_bias,
                                     bias_dtype, d_C, M, N, K, act, accumulate, weight_scale);
  } else {
    LaunchTypedGemm<float, float, formats::WeightDType::UNKNOWN>(
        d_A, static_cast<const uint8_t*>(d_B), b_dtype, d_bias, bias_dtype, d_C, M, N, K, stream,
        act, accumulate, weight_scale);
  }
  BD_CUDA_CHECK(cudaGetLastError());
}

}  // namespace betterdiff::cuda
