#pragma once

#include "betterdiff/formats/gguf_parser.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace betterdiff::cuda {

// ============================================================================
// Exact Binary-Compatible GGML Quantization Block Structures
// ============================================================================

#pragma pack(push, 1)

// 32 weights per block = 18 bytes
struct BlockQ4_0 {
  uint16_t d;      // IEEE FP16 delta
  uint8_t qs[16];  // nibbles
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

// 32 weights per block = 22 bytes
struct BlockQ5_0 {
  uint16_t d;      // IEEE FP16 delta
  uint8_t qh[4];   // 5th bits
  uint8_t qs[16];  // low 4 bits
};
static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 must be 22 bytes");

// 32 weights per block = 34 bytes
struct BlockQ8_0 {
  uint16_t d;     // IEEE FP16 delta
  int8_t qs[32];  // quants
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

// 256 weights per super-block = 144 bytes
struct BlockQ4_K {
  uint16_t d;          // FP16 super-block scale
  uint16_t dmin;       // FP16 super-block min
  uint8_t scales[12];  // 6-bit quantized scales and mins
  uint8_t qs[128];     // 4-bit quantized weights
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

// 256 weights per super-block = 176 bytes
struct BlockQ5_K {
  uint16_t d;          // FP16 super-block scale
  uint16_t dmin;       // FP16 super-block min
  uint8_t scales[12];  // 6-bit quantized scales and mins
  uint8_t qh[32];      // 5th high bits
  uint8_t qs[128];     // low 4 bits
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");

// 256 weights per super-block = 210 bytes
struct BlockQ6_K {
  uint8_t ql[128];    // lower 4 bits
  uint8_t qh[64];     // upper 2 bits
  int8_t scales[16];  // 8-bit sub-block scales
  uint16_t d;         // FP16 super-block scale
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

#pragma pack(pop)

enum class GemmActivation : int { NONE = 0, SILU = 1, GELU_TANH = 2, QUICK_GELU = 3 };

// Host-side quantization & dequantization utilities (used by Zero-VRAM Host LoRA Fusion & CTest).
uint16_t FloatToFp16Bits(float f) noexcept;
float Fp16BitsToFloat(uint16_t h) noexcept;
uint8_t FloatToFp8E4M3(float f) noexcept;
float Fp8E4M3ToFloat(uint8_t v) noexcept;

void QuantizeRowQ8_0(const float* src, BlockQ8_0* dst, int64_t k);
void QuantizeRowQ4_K(const float* src, BlockQ4_K* dst, int64_t k);
void QuantizeRowQ5_K(const float* src, BlockQ5_K* dst, int64_t k);
void QuantizeRowQ6_K(const float* src, BlockQ6_K* dst, int64_t k);
void QuantizeRowFp8E4M3(const float* src, uint8_t* dst, int64_t k);

void DequantizeRowCpu(const void* src, formats::WeightDType dtype, float* dst, int64_t k);

// NVFP4 (FP4 E2M1 packed hi=even, lo=odd + swizzled FP8-E4M3 block-16 scales + FP32 weight_scale_2):
void UnswizzleNvfp4BlockScalesCpu(const uint8_t* swizzled, uint8_t* dst_row_major, int64_t num_rows,
                                  int64_t num_col_blocks);
void DequantizeNvfp4Cpu(const uint8_t* planar_nvfp4, float scale_2, float* dst, int64_t N,
                        int64_t K);
void launch_unswizzle_nvfp4_scales_gpu(const uint8_t* d_swizzled, uint8_t* d_row_major,
                                       int64_t num_rows, int64_t num_col_blocks,
                                       cudaStream_t stream);

// GPU Dequantize-to-FP16 / FP32 helper (when needed for small 1D vectors/biases/norms).
void launch_dequantize_to_fp32(const void* d_src, formats::WeightDType src_dtype, float* d_dst,
                               int64_t numel, cudaStream_t stream);
void launch_dequantize_to_fp16(const void* d_src, formats::WeightDType src_dtype, __half* d_dst,
                               int64_t numel, cudaStream_t stream);
void launch_fp32_to_fp16(const float* d_src, __half* d_dst, int64_t numel, cudaStream_t stream);
void launch_fp16_to_fp32(const __half* d_src, float* d_dst, int64_t numel, cudaStream_t stream);

// Fused On-the-Fly Dequantization + Tensor Core WMMA GEMM:
//   C[M, N] = Act( A[M, K] @ B[N, K]^T + bias[N] )
// Keeps B compressed in VRAM (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, FP8_E4M3, FP16, BF16, FP32) and
// dequantizes inside registers/SRAM immediately prior to wmma::mma_sync (with FP32 accumulation).
void launch_fused_quant_gemm_f16(const __half* d_A, const void* d_B, formats::WeightDType b_dtype,
                                 const void* d_bias, formats::WeightDType bias_dtype, __half* d_C,
                                 int M, int N, int K, cudaStream_t stream,
                                 GemmActivation act = GemmActivation::NONE, bool accumulate = false,
                                 float weight_scale = 1.0f);

void launch_fused_quant_gemm_f32(const float* d_A, const void* d_B, formats::WeightDType b_dtype,
                                 const void* d_bias, formats::WeightDType bias_dtype, float* d_C,
                                 int M, int N, int K, cudaStream_t stream,
                                 GemmActivation act = GemmActivation::NONE, bool accumulate = false,
                                 float weight_scale = 1.0f);

}  // namespace betterdiff::cuda
