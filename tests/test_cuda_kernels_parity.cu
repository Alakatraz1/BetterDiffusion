#include "betterdiff/core/arena.hpp"
#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/cuda/kernels_attention.cuh"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/cuda/kernels_vae.cuh"
#include "betterdiff/cuda/kernels_vae3d.cuh"
#include "betterdiff/cuda/kernels_upscale.cuh"
#include "betterdiff/pipelines/pipeline_base.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#define BD_VERIFY(cond, msg)                                                                  \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << std::endl;  \
      return 1;                                                                               \
    }                                                                                         \
  } while (0)

namespace {

// Exact FP64-accumulated CPU GEMM reference against dequantized weight matrix B_deq:
//   C_ref[m, n] = sum_k half_round(A[m, k]) * half_round(B_deq[n, k]) + bias[n]
void CpuReferenceGemm(const std::vector<float>& A_f16_rounded, const std::vector<float>& B_deq,
                      const std::vector<float>& bias, std::vector<float>& C_ref, int M, int N,
                      int K) {
  C_ref.assign(static_cast<size_t>(M * N), 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = bias.empty() ? 0.0 : static_cast<double>(bias[n]);
      for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(A_f16_rounded[m * K + k]) *
               static_cast<double>(B_deq[n * K + k]);
      }
      C_ref[m * N + n] = static_cast<float>(acc);
    }
  }
}

float MaxAbsErr(const std::vector<float>& a, const std::vector<float>& b) {
  float mx = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

// Exact FP64 CPU Attention reference for [B, N, H, D] token-packed layout
void CpuReferenceAttention(const std::vector<float>& Q, const std::vector<float>& K,
                           const std::vector<float>& V, std::vector<float>& O, int B, int sq,
                           int skv, int hq, int hkv, int D, float scale, bool causal) {
  O.assign(Q.size(), 0.0f);
  const int gqa = hq / hkv;
  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < hq; ++h) {
      const int hk = h / gqa;
      for (int qi = 0; qi < sq; ++qi) {
        std::vector<double> scores(skv, -1e30);
        double max_s = -1e30;
        for (int ki = 0; ki < skv; ++ki) {
          if (causal && ki > qi) continue;
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            double qv = Q[((b * sq + qi) * hq + h) * D + d];
            double kv = K[((b * skv + ki) * hkv + hk) * D + d];
            dot += qv * kv;
          }
          scores[ki] = dot * static_cast<double>(scale);
          max_s = std::max(max_s, scores[ki]);
        }
        double sum_p = 0.0;
        std::vector<double> probs(skv, 0.0);
        for (int ki = 0; ki < skv; ++ki) {
          if (scores[ki] > -1e25) {
            probs[ki] = std::exp(scores[ki] - max_s);
            sum_p += probs[ki];
          }
        }
        for (int d = 0; d < D; ++d) {
          double out_v = 0.0;
          for (int ki = 0; ki < skv; ++ki) {
            out_v += (probs[ki] / sum_p) * V[((b * skv + ki) * hkv + hk) * D + d];
          }
          O[((b * sq + qi) * hq + h) * D + d] = static_cast<float>(out_v);
        }
      }
    }
  }
}

}  // namespace

int main() {
  betterdiff::core::VramArena vram;
  betterdiff::core::PinnedHostArena pinned;
  betterdiff::core::ContextGuard guard(&vram, &pinned, false);
  betterdiff::cuda::CudaContext ctx(0);

  std::mt19937 rng(1337);
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

  // ==========================================================================
  // 1. Test Fused Dequantization + Tensor Core WMMA GEMM Parity (< 1e-2)
  //    Covers: Q4_K, Q5_K, Q6_K, Q8_0, FP8_E4M3 (both WMMA M=70 and GEMV M=2!)
  // ==========================================================================
  for (int M : {2, 70}) {
    const int N = 96;
    const int K = 256;

    std::vector<float> h_A(static_cast<size_t>(M * K));
    std::vector<float> h_A_rounded(static_cast<size_t>(M * K));
    std::vector<float> h_B_orig(static_cast<size_t>(N * K));
    std::vector<float> h_bias(static_cast<size_t>(N));

    for (auto& v : h_A) v = dist(rng);
    for (size_t i = 0; i < h_A.size(); ++i) {
      h_A_rounded[i] =
          betterdiff::cuda::Fp16BitsToFloat(betterdiff::cuda::FloatToFp16Bits(h_A[i]));
    }
    for (auto& v : h_B_orig) v = dist(rng);
    for (auto& v : h_bias) v = dist(rng) * 0.2f;

    auto test_quant_type = [&](betterdiff::formats::WeightDType dtype, const void* raw_b,
                               size_t raw_b_bytes, const char* label) -> bool {
      vram.reset_stage();
      std::vector<float> b_deq(static_cast<size_t>(N * K));
      const size_t row_bytes = raw_b_bytes / static_cast<size_t>(N);
      for (int n = 0; n < N; ++n) {
        betterdiff::cuda::DequantizeRowCpu(static_cast<const uint8_t*>(raw_b) + n * row_bytes,
                                           dtype, b_deq.data() + n * K, K);
      }
      for (float& v : b_deq) {
        v = betterdiff::cuda::Fp16BitsToFloat(betterdiff::cuda::FloatToFp16Bits(v));
      }

      std::vector<float> c_ref;
      CpuReferenceGemm(h_A_rounded, b_deq, h_bias, c_ref, M, N, K);

      float* d_A = vram.alloc_typed<float>(h_A.size(), 256);
      void* d_B = vram.alloc(raw_b_bytes, 256);
      float* d_bias = vram.alloc_typed<float>(h_bias.size(), 256);
      float* d_C = vram.alloc_typed<float>(c_ref.size(), 256);

      BD_CUDA_CHECK(cudaMemcpyAsync(d_A, h_A.data(), h_A.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(
          cudaMemcpyAsync(d_B, raw_b, raw_b_bytes, cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_bias, h_bias.data(), h_bias.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));

      betterdiff::cuda::launch_fused_quant_gemm_f32(
          d_A, d_B, dtype, d_bias, betterdiff::formats::WeightDType::F32, d_C, M, N, K,
          ctx.stream_compute());

      std::vector<float> c_gpu(c_ref.size());
      BD_CUDA_CHECK(cudaMemcpyAsync(c_gpu.data(), d_C, c_gpu.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();

      const float err = MaxAbsErr(c_ref, c_gpu);
      std::cout << "[Parity] " << label << " (M=" << M << ", N=" << N << ", K=" << K
                << ") max_abs_err = " << err << "\n";
      return err < 1e-2f;
    };

    // Q4_K
    std::vector<betterdiff::cuda::BlockQ4_K> b_q4k(static_cast<size_t>(N * (K / 256)));
    for (int n = 0; n < N; ++n) {
      betterdiff::cuda::QuantizeRowQ4_K(h_B_orig.data() + n * K, b_q4k.data() + n * (K / 256), K);
    }
    BD_VERIFY(test_quant_type(betterdiff::formats::WeightDType::Q4_K, b_q4k.data(),
                              b_q4k.size() * sizeof(betterdiff::cuda::BlockQ4_K), "Q4_K GEMM"),
              "Q4_K GEMM exceeded 1e-2 error tolerance");

    // Q5_K
    std::vector<betterdiff::cuda::BlockQ5_K> b_q5k(static_cast<size_t>(N * (K / 256)));
    for (int n = 0; n < N; ++n) {
      betterdiff::cuda::QuantizeRowQ5_K(h_B_orig.data() + n * K, b_q5k.data() + n * (K / 256), K);
    }
    BD_VERIFY(test_quant_type(betterdiff::formats::WeightDType::Q5_K, b_q5k.data(),
                              b_q5k.size() * sizeof(betterdiff::cuda::BlockQ5_K), "Q5_K GEMM"),
              "Q5_K GEMM exceeded 1e-2 error tolerance");

    // Q6_K
    std::vector<betterdiff::cuda::BlockQ6_K> b_q6k(static_cast<size_t>(N * (K / 256)));
    for (int n = 0; n < N; ++n) {
      betterdiff::cuda::QuantizeRowQ6_K(h_B_orig.data() + n * K, b_q6k.data() + n * (K / 256), K);
    }
    BD_VERIFY(test_quant_type(betterdiff::formats::WeightDType::Q6_K, b_q6k.data(),
                              b_q6k.size() * sizeof(betterdiff::cuda::BlockQ6_K), "Q6_K GEMM"),
              "Q6_K GEMM exceeded 1e-2 error tolerance");

    // Q8_0
    std::vector<betterdiff::cuda::BlockQ8_0> b_q8(static_cast<size_t>(N * (K / 32)));
    for (int n = 0; n < N; ++n) {
      betterdiff::cuda::QuantizeRowQ8_0(h_B_orig.data() + n * K, b_q8.data() + n * (K / 32), K);
    }
    BD_VERIFY(test_quant_type(betterdiff::formats::WeightDType::Q8_0, b_q8.data(),
                              b_q8.size() * sizeof(betterdiff::cuda::BlockQ8_0), "Q8_0 GEMM"),
              "Q8_0 GEMM exceeded 1e-2 error tolerance");

    // FP8_E4M3
    std::vector<uint8_t> b_fp8(static_cast<size_t>(N * K));
    betterdiff::cuda::QuantizeRowFp8E4M3(h_B_orig.data(), b_fp8.data(), N * K);
    BD_VERIFY(test_quant_type(betterdiff::formats::WeightDType::FP8_E4M3, b_fp8.data(),
                              b_fp8.size(), "FP8_E4M3 GEMM"),
              "FP8_E4M3 GEMM exceeded 1e-2 error tolerance");
  }

  // 1b. Native NVFP4 Unswizzle + Tensor Core WMMA Fused Dequantization GEMM Parity
  for (int M : {2, 130}) {
    vram.reset_stage();
    const int N = 256;
    const int K = 512;
    const int blocks_k = K / 16;  // 32
    const float scale_2 = 0.0025f;

    std::vector<__half> h_A16(static_cast<size_t>(M * K));
    std::vector<float> h_A_ref(static_cast<size_t>(M * K));
    for (int i = 0; i < M * K; ++i) {
      float v = dist(rng);
      h_A_ref[i] = betterdiff::cuda::Fp16BitsToFloat(betterdiff::cuda::FloatToFp16Bits(v));
      h_A16[i] = __float2half(h_A_ref[i]);
    }
    std::vector<float> h_bias(N);
    for (float& v : h_bias) v = dist(rng) * 0.2f;

    // Build deterministic packed FP4 weights (hi=even, lo=odd) + unswizzled FP8-E4M3 scales,
    // swizzle scales into cuBLAS SWIZZLE_32_4_4 layout, and verify UnswizzleNvfp4BlockScalesCpu!
    std::vector<uint8_t> q_bytes(static_cast<size_t>(N * (K / 2)));
    for (size_t i = 0; i < q_bytes.size(); ++i) {
      q_bytes[i] = static_cast<uint8_t>(((i * 7 + 3) & 0x0F) << 4 | ((i * 11 + 1) & 0x0F));
    }
    std::vector<uint8_t> row_scales(static_cast<size_t>(N * blocks_k));
    for (size_t i = 0; i < row_scales.size(); ++i) {
      row_scales[i] = betterdiff::cuda::FloatToFp8E4M3(0.5f + 0.25f * static_cast<float>(i % 7));
    }

    const int n_rb = (N + 127) / 128;
    const int n_cb = (blocks_k + 3) / 4;
    std::vector<uint8_t> swizzled(static_cast<size_t>(n_rb * n_cb) * 512, 0);
    for (int rb = 0; rb < n_rb; ++rb) {
      for (int cb = 0; cb < n_cb; ++cb) {
        uint8_t* tile = swizzled.data() + (rb * n_cb + cb) * 512;
        for (int g = 0; g < 4; ++g) {
          for (int r32 = 0; r32 < 32; ++r32) {
            int row = rb * 128 + g * 32 + r32;
            for (int c4 = 0; c4 < 4; ++c4) {
              int col = cb * 4 + c4;
              if (row < N && col < blocks_k) {
                tile[r32 * 16 + g * 4 + c4] = row_scales[row * blocks_k + col];
              }
            }
          }
        }
      }
    }

    std::vector<uint8_t> planar(q_bytes.size() + row_scales.size());
    std::memcpy(planar.data(), q_bytes.data(), q_bytes.size());
    betterdiff::cuda::UnswizzleNvfp4BlockScalesCpu(swizzled.data(), planar.data() + q_bytes.size(),
                                                   N, blocks_k);
    BD_VERIFY(std::memcmp(planar.data() + q_bytes.size(), row_scales.data(), row_scales.size()) ==
                  0,
              "NVFP4 UnswizzleNvfp4BlockScalesCpu round-trip failed");

    std::vector<float> b_deq(static_cast<size_t>(N * K));
    betterdiff::cuda::DequantizeNvfp4Cpu(planar.data(), scale_2, b_deq.data(), N, K);
    std::vector<float> c_ref;
    CpuReferenceGemm(h_A_ref, b_deq, h_bias, c_ref, M, N, K);

    __half* d_A = vram.alloc_typed<__half>(h_A16.size(), 256);
    void* d_B = vram.alloc(planar.size(), 256);
    float* d_bias = vram.alloc_typed<float>(h_bias.size(), 256);
    __half* d_C = vram.alloc_typed<__half>(c_ref.size(), 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_A, h_A16.data(), h_A16.size() * sizeof(__half),
                                  cudaMemcpyHostToDevice, ctx.stream_compute()));
    BD_CUDA_CHECK(
        cudaMemcpyAsync(d_B, planar.data(), planar.size(), cudaMemcpyHostToDevice, ctx.stream_compute()));
    BD_CUDA_CHECK(cudaMemcpyAsync(d_bias, h_bias.data(), h_bias.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx.stream_compute()));

    betterdiff::cuda::launch_fused_quant_gemm_f16(
        d_A, d_B, betterdiff::formats::WeightDType::NVFP4, d_bias, betterdiff::formats::WeightDType::F32,
        d_C, M, N, K, ctx.stream_compute(), betterdiff::cuda::GemmActivation::NONE, false, scale_2);
    std::vector<__half> c_gpu16(c_ref.size());
    BD_CUDA_CHECK(cudaMemcpyAsync(c_gpu16.data(), d_C, c_gpu16.size() * sizeof(__half),
                                  cudaMemcpyDeviceToHost, ctx.stream_compute()));
    ctx.sync_compute();
    std::vector<float> c_gpu(c_ref.size());
    for (size_t i = 0; i < c_gpu.size(); ++i) c_gpu[i] = __half2float(c_gpu16[i]);

    const float err = MaxAbsErr(c_ref, c_gpu);
    std::cout << "[Parity] NVFP4 GEMM (M=" << M << ", N=" << N << ", K=" << K
              << ") max_abs_err = " << err << "\n";
    BD_VERIFY(err < 1e-2f, "NVFP4 GEMM exceeded 1e-2 error tolerance");
  }

  // ==========================================================================
  // 2. Test Tiled FlashAttention-2 Forward Kernel Parity (< 1e-2)
  //    Covers D=40 (SD1.5), D=64 (SDXL/SD3.5), D=128 (FLUX/Qwen) + Causal & GQA
  // ==========================================================================
  for (int D : {40, 64, 80, 128, 160}) {
    for (bool causal : {false, true}) {
      vram.reset_stage();
      const int B = 2;
      const int sq = 137;
      const int skv = causal ? 137 : 99;
      const int hq = 8;
      const int hkv = 4;  // Tests GQA 2:1 as well!
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));

      std::vector<float> h_Q(static_cast<size_t>(B * sq * hq * D));
      std::vector<float> h_K(static_cast<size_t>(B * skv * hkv * D));
      std::vector<float> h_V(static_cast<size_t>(B * skv * hkv * D));
      for (float& v : h_Q) v = dist(rng);
      for (float& v : h_K) v = dist(rng);
      for (float& v : h_V) v = dist(rng);

      std::vector<float> o_ref;
      CpuReferenceAttention(h_Q, h_K, h_V, o_ref, B, sq, skv, hq, hkv, D, scale, causal);

      float* d_Q = vram.alloc_typed<float>(h_Q.size(), 256);
      float* d_K = vram.alloc_typed<float>(h_K.size(), 256);
      float* d_V = vram.alloc_typed<float>(h_V.size(), 256);
      float* d_O = vram.alloc_typed<float>(o_ref.size(), 256);

      BD_CUDA_CHECK(cudaMemcpyAsync(d_Q, h_Q.data(), h_Q.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_K, h_K.data(), h_K.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_V, h_V.data(), h_V.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));

      betterdiff::cuda::launch_flash_attention_f32(d_Q, d_K, d_V, d_O, B, sq, skv, hq, hkv, D,
                                                   scale, causal, false, ctx.stream_compute());

      std::vector<float> o_gpu(o_ref.size());
      BD_CUDA_CHECK(cudaMemcpyAsync(o_gpu.data(), d_O, o_gpu.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();

      const float err = MaxAbsErr(o_ref, o_gpu);
      std::cout << "[Parity] FlashAttention-2 (D=" << D << ", causal=" << causal
                << ") max_abs_err = " << err << "\n";
      if (err >= 1e-2f) {
        for (size_t idx = 0; idx < o_ref.size(); ++idx) {
          if (std::fabs(o_ref[idx] - o_gpu[idx]) > 1e-2f) {
            std::cerr << "  First mismatch at flat idx=" << idx << " ref=" << o_ref[idx]
                      << " gpu=" << o_gpu[idx] << "\n";
            break;
          }
        }
      }
      BD_VERIFY(err < 1e-2f, "FlashAttention-2 exceeded 1e-2 numerical parity threshold");
    }
  }

  // ==========================================================================
  // 3. Test Implicit-IM2COL Tensor Core WMMA Conv2d 3x3 Parity (< 1e-2)
  // ==========================================================================
  {
    vram.reset_stage();
    const int N = 1, C_in = 64, H = 16, W = 16, C_out = 64;
    std::vector<float> h_in(C_in * H * W), h_w(C_out * C_in * 9), h_b(C_out);
    for (float& v : h_in) {
      v = betterdiff::cuda::Fp16BitsToFloat(betterdiff::cuda::FloatToFp16Bits(dist(rng)));
    }
    for (float& v : h_w) {
      v = betterdiff::cuda::Fp16BitsToFloat(betterdiff::cuda::FloatToFp16Bits(dist(rng) * 0.25f));
    }
    for (float& v : h_b) v = dist(rng) * 0.1f;

    std::vector<float> ref_out(C_out * H * W, 0.0f);
    for (int oc = 0; oc < C_out; ++oc) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          double acc = h_b[oc];
          for (int ic = 0; ic < C_in; ++ic) {
            for (int ky = 0; ky < 3; ++ky) {
              for (int kx = 0; kx < 3; ++kx) {
                int iy = y + ky - 1, ix = x + kx - 1;
                if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                  acc += static_cast<double>(h_in[(ic * H + iy) * W + ix]) *
                         static_cast<double>(h_w[((oc * C_in + ic) * 3 + ky) * 3 + kx]);
                }
              }
            }
          }
          ref_out[(oc * H + y) * W + x] = static_cast<float>(acc);
        }
      }
    }

    float* d_in = vram.alloc_typed<float>(h_in.size(), 256);
    float* d_w = vram.alloc_typed<float>(h_w.size(), 256);
    float* d_b = vram.alloc_typed<float>(h_b.size(), 256);
    float* d_out = vram.alloc_typed<float>(ref_out.size(), 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), h_in.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx.stream_compute()));
    BD_CUDA_CHECK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx.stream_compute()));
    BD_CUDA_CHECK(cudaMemcpyAsync(d_b, h_b.data(), h_b.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, ctx.stream_compute()));

    betterdiff::cuda::launch_conv2d_nchw_f32(
        d_in, d_w, betterdiff::formats::WeightDType::F32, d_b,
        betterdiff::formats::WeightDType::F32, d_out, N, C_in, H, W, C_out, 3, 3, 1, 1,
        ctx.stream_compute());

    std::vector<float> gpu_out(ref_out.size());
    BD_CUDA_CHECK(cudaMemcpyAsync(gpu_out.data(), d_out, gpu_out.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, ctx.stream_compute()));
    ctx.sync_compute();
    const float err = MaxAbsErr(ref_out, gpu_out);
    std::cout << "[Parity] Implicit-IM2COL WMMA Conv2d 3x3 (F32) max_abs_err = " << err << "\n";
    BD_VERIFY(err < 1e-2f, "Implicit-IM2COL WMMA Conv2d exceeded 1e-2 tolerance");

    // 3b. FP16 Fast-Path Conv2d 3x3 (stride=1 & stride=2) + FP16 GEMM + FP16 FlashAttn (B=2, D=40)
    {
      vram.reset_stage();
      std::vector<uint16_t> h_in16(h_in.size()), h_w16(h_w.size()), h_b16(h_b.size());
      for (size_t i = 0; i < h_in.size(); ++i) h_in16[i] = betterdiff::cuda::FloatToFp16Bits(h_in[i]);
      for (size_t i = 0; i < h_w.size(); ++i) h_w16[i] = betterdiff::cuda::FloatToFp16Bits(h_w[i]);
      for (size_t i = 0; i < h_b.size(); ++i) h_b16[i] = betterdiff::cuda::FloatToFp16Bits(h_b[i]);

      __half* d_in16 = vram.alloc_typed<__half>(h_in16.size(), 256);
      __half* d_w16 = vram.alloc_typed<__half>(h_w16.size(), 256);
      __half* d_b16 = vram.alloc_typed<__half>(h_b16.size(), 256);
      __half* d_out16 = vram.alloc_typed<__half>(ref_out.size(), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_in16, h_in16.data(), h_in16.size() * 2,
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_w16, h_w16.data(), h_w16.size() * 2,
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_b16, h_b16.data(), h_b16.size() * 2,
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      betterdiff::cuda::launch_conv2d_nchw_f16(
          d_in16, d_w16, betterdiff::formats::WeightDType::F16, d_b16,
          betterdiff::formats::WeightDType::F16, d_out16, N, C_in, H, W, C_out, 3, 3, 1, 1,
          ctx.stream_compute());
      std::vector<uint16_t> gpu_out16(ref_out.size());
      BD_CUDA_CHECK(cudaMemcpyAsync(gpu_out16.data(), d_out16, gpu_out16.size() * 2,
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> gpu_out_f(ref_out.size());
      for (size_t i = 0; i < ref_out.size(); ++i)
        gpu_out_f[i] = betterdiff::cuda::Fp16BitsToFloat(gpu_out16[i]);
      const float err16 = MaxAbsErr(ref_out, gpu_out_f);
      std::cout << "[Parity] Implicit-IM2COL WMMA Conv2d 3x3 (FP16) max_abs_err = " << err16 << "\n";
      BD_VERIFY(err16 < 1e-2f, "FP16 Conv2d 3x3 exceeded 1e-2 tolerance");
    }

    // 3c. FP16 Fast-Path GEMM (F16 & Q4_K) with M=140, N=128, K=256
    {
      vram.reset_stage();
      const int M = 140, N_g = 128, K = 256;
      std::vector<float> h_A(M * K), h_B(N_g * K);
      for (auto& v : h_A) v = dist(rng);
      for (auto& v : h_B) v = dist(rng);
      std::vector<uint16_t> h_A16(M * K), h_B16(N_g * K);
      for (size_t i = 0; i < h_A.size(); ++i) {
        h_A16[i] = betterdiff::cuda::FloatToFp16Bits(h_A[i]);
        h_A[i] = betterdiff::cuda::Fp16BitsToFloat(h_A16[i]);
      }
      for (size_t i = 0; i < h_B.size(); ++i) {
        h_B16[i] = betterdiff::cuda::FloatToFp16Bits(h_B[i]);
        h_B[i] = betterdiff::cuda::Fp16BitsToFloat(h_B16[i]);
      }
      std::vector<float> ref_c(M * N_g, 0.0f);
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N_g; ++n) {
          double s = 0.0;
          for (int k = 0; k < K; ++k) s += static_cast<double>(h_A[m * K + k]) * h_B[n * K + k];
          ref_c[m * N_g + n] = static_cast<float>(s);
        }
      __half* d_A16 = vram.alloc_typed<__half>(h_A16.size(), 256);
      __half* d_B16 = vram.alloc_typed<__half>(h_B16.size(), 256);
      __half* d_C16 = vram.alloc_typed<__half>(ref_c.size(), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_A16, h_A16.data(), h_A16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_B16, h_B16.data(), h_B16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_fused_quant_gemm_f16(
          d_A16, d_B16, betterdiff::formats::WeightDType::F16, nullptr,
          betterdiff::formats::WeightDType::F32, d_C16, M, N_g, K, ctx.stream_compute());
      std::vector<uint16_t> gpu_c16(ref_c.size());
      BD_CUDA_CHECK(cudaMemcpyAsync(gpu_c16.data(), d_C16, gpu_c16.size() * 2,
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> gpu_cf(ref_c.size());
      for (size_t i = 0; i < ref_c.size(); ++i)
        gpu_cf[i] = betterdiff::cuda::Fp16BitsToFloat(gpu_c16[i]);
      const float err_g16 = MaxAbsErr(ref_c, gpu_cf);
      std::cout << "[Parity] FP16 WMMA GEMM (M=140, N=128, K=256) max_abs_err = " << err_g16 << "\n";
      BD_VERIFY(err_g16 < 1e-2f, "FP16 WMMA GEMM exceeded 1e-2 tolerance");

      // Test Scaled FP8_E4M3 GEMM
      vram.reset_stage();
      const float test_scale = 0.015f;
      std::vector<uint8_t> h_Bfp8(N_g * K);
      std::vector<float> h_Bfp8_f(N_g * K);
      for (size_t i = 0; i < h_B.size(); ++i) {
        h_Bfp8[i] = betterdiff::cuda::FloatToFp8E4M3(h_B[i] / test_scale);
        h_Bfp8_f[i] = betterdiff::cuda::Fp8E4M3ToFloat(h_Bfp8[i]) * test_scale;
      }
      std::vector<float> ref_cfp8(M * N_g, 0.0f);
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N_g; ++n) {
          double s = 0.0;
          for (int k = 0; k < K; ++k) s += static_cast<double>(h_A[m * K + k]) * h_Bfp8_f[n * K + k];
          ref_cfp8[m * N_g + n] = static_cast<float>(s);
        }
      d_A16 = vram.alloc_typed<__half>(h_A16.size(), 256);
      void* d_Bfp8 = vram.alloc(h_Bfp8.size(), 256);
      d_C16 = vram.alloc_typed<__half>(ref_cfp8.size(), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_A16, h_A16.data(), h_A16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_Bfp8, h_Bfp8.data(), h_Bfp8.size(), cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_fused_quant_gemm_f16(
          d_A16, d_Bfp8, betterdiff::formats::WeightDType::FP8_E4M3, nullptr,
          betterdiff::formats::WeightDType::F32, d_C16, M, N_g, K, ctx.stream_compute(),
          betterdiff::cuda::GemmActivation::NONE, false, test_scale);
      BD_CUDA_CHECK(cudaMemcpyAsync(gpu_c16.data(), d_C16, gpu_c16.size() * 2,
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();
      for (size_t i = 0; i < ref_cfp8.size(); ++i)
        gpu_cf[i] = betterdiff::cuda::Fp16BitsToFloat(gpu_c16[i]);
      const float err_fp8 = MaxAbsErr(ref_cfp8, gpu_cf);
      std::cout << "[Parity] Scaled FP8_E4M3 GEMM max_abs_err = " << err_fp8 << "\n";
      BD_VERIFY(err_fp8 < 1e-2f, "Scaled FP8_E4M3 GEMM exceeded 1e-2 tolerance");
    }

    // 3c2. Scaled FP8_E4M3 Conv2d 3x3 & Fused input_scale=0.03125f F32 Conv2d
    {
      vram.reset_stage();
      const float conv_scale = 0.02f;
      std::vector<uint8_t> h_wfp8(C_out * C_in * 9);
      std::vector<float> ref_fp8_conv(C_out * H * W, 0.0f);
      for (size_t i = 0; i < h_w.size(); ++i) {
        h_wfp8[i] = betterdiff::cuda::FloatToFp8E4M3(h_w[i] / conv_scale);
      }
      for (int oc = 0; oc < C_out; ++oc) {
        for (int y = 0; y < H; ++y) {
          for (int x = 0; x < W; ++x) {
            double acc = h_b[oc];
            for (int ic = 0; ic < C_in; ++ic) {
              for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                  int iy = y + ky - 1, ix = x + kx - 1;
                  if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                    int gk = (ic * 3 + ky) * 3 + kx;
                    float wv = betterdiff::cuda::Fp8E4M3ToFloat(h_wfp8[oc * (C_in * 9) + gk]) *
                               conv_scale;
                    acc += static_cast<double>(h_in[(ic * H + iy) * W + ix]) * wv;
                  }
                }
              }
            }
            ref_fp8_conv[(oc * H + y) * W + x] = static_cast<float>(acc);
          }
        }
      }
      float* d_in_f = vram.alloc_typed<float>(h_in.size(), 256);
      void* d_wfp8 = vram.alloc(h_wfp8.size(), 256);
      float* d_b_f = vram.alloc_typed<float>(h_b.size(), 256);
      float* d_out_f = vram.alloc_typed<float>(ref_fp8_conv.size(), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_in_f, h_in.data(), h_in.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_wfp8, h_wfp8.data(), h_wfp8.size(),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_b_f, h_b.data(), h_b.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      betterdiff::cuda::launch_conv2d_nchw_f32(
          d_in_f, d_wfp8, betterdiff::formats::WeightDType::FP8_E4M3, d_b_f,
          betterdiff::formats::WeightDType::F32, d_out_f, N, C_in, H, W, C_out, 3, 3, 1, 1,
          ctx.stream_compute(), conv_scale, 0.03125f);
      std::vector<float> gpu_fp8_conv(ref_fp8_conv.size());
      BD_CUDA_CHECK(cudaMemcpyAsync(gpu_fp8_conv.data(), d_out_f,
                                    gpu_fp8_conv.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      const float err_c8 = MaxAbsErr(ref_fp8_conv, gpu_fp8_conv);
      std::cout << "[Parity] Scaled FP8_E4M3 Conv2d + input_scale=0.03125 max_abs_err = "
                << err_c8 << "\n";
      BD_VERIFY(err_c8 < 1e-2f, "Scaled FP8_E4M3 Conv2d exceeded 1e-2 tolerance");
    }

    // 3d. FP16 Fast-Path FlashAttention-2 (B=2, sq=72, skv=77, H=8, D=40 — exact SD1.5 cross-attn!)
    {
      vram.reset_stage();
      const int B = 2, sq = 72, skv = 77, H = 8, D = 40;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      std::vector<float> h_Q(B * sq * H * D), h_K(B * skv * H * D), h_V(B * skv * H * D);
      std::vector<uint16_t> h_Q16(h_Q.size()), h_K16(h_K.size()), h_V16(h_V.size());
      for (size_t i = 0; i < h_Q.size(); ++i) {
        h_Q16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng));
        h_Q[i] = betterdiff::cuda::Fp16BitsToFloat(h_Q16[i]);
      }
      for (size_t i = 0; i < h_K.size(); ++i) {
        h_K16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng));
        h_K[i] = betterdiff::cuda::Fp16BitsToFloat(h_K16[i]);
      }
      for (size_t i = 0; i < h_V.size(); ++i) {
        h_V16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng));
        h_V[i] = betterdiff::cuda::Fp16BitsToFloat(h_V16[i]);
      }
      std::vector<float> o_ref(h_Q.size(), 0.0f);
      for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
          for (int i = 0; i < sq; ++i) {
            std::vector<double> scores(skv);
            double mx = -1e30;
            for (int j = 0; j < skv; ++j) {
              double s = 0.0;
              for (int d = 0; d < D; ++d) {
                s += static_cast<double>(h_Q[((b * sq + i) * H + h) * D + d]) *
                     static_cast<double>(h_K[((b * skv + j) * H + h) * D + d]);
              }
              scores[j] = s * scale;
              mx = std::max(mx, scores[j]);
            }
            double sum = 0.0;
            for (int j = 0; j < skv; ++j) {
              scores[j] = std::exp(scores[j] - mx);
              sum += scores[j];
            }
            for (int d = 0; d < D; ++d) {
              double acc = 0.0;
              for (int j = 0; j < skv; ++j)
                acc += (scores[j] / sum) * h_V[((b * skv + j) * H + h) * D + d];
              o_ref[((b * sq + i) * H + h) * D + d] = static_cast<float>(acc);
            }
          }
        }
      }
      __half* d_Q = vram.alloc_typed<__half>(h_Q16.size(), 256);
      __half* d_K = vram.alloc_typed<__half>(h_K16.size(), 256);
      __half* d_V = vram.alloc_typed<__half>(h_V16.size(), 256);
      __half* d_O = vram.alloc_typed<__half>(o_ref.size(), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_Q, h_Q16.data(), h_Q16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_K, h_K16.data(), h_K16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_V, h_V16.data(), h_V16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_flash_attention_f16(d_Q, d_K, d_V, d_O, B, sq, skv, H, H, D, scale,
                                                   false, false, ctx.stream_compute());
      std::vector<uint16_t> o_gpu16(o_ref.size());
      BD_CUDA_CHECK(cudaMemcpyAsync(o_gpu16.data(), d_O, o_gpu16.size() * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> o_gpu(o_ref.size());
      for (size_t i = 0; i < o_ref.size(); ++i)
        o_gpu[i] = betterdiff::cuda::Fp16BitsToFloat(o_gpu16[i]);
      const float err_a16 = MaxAbsErr(o_ref, o_gpu);
      std::cout << "[Parity] FlashAttention-2 FP16 (B=2, D=40) max_abs_err = " << err_a16 << "\n";
      BD_VERIFY(err_a16 < 1e-2f, "FlashAttention-2 FP16 exceeded 1e-2 tolerance");
    }

    // 3e. FlashAttention-2 v2 Throughput Benchmark (N=1024, H=20, D=64 & SD1.5 1024px H=8,D=40,N=16384)
    {
      auto bench_fa = [&](int B, int S, int H, int D, const char* tag) {
        vram.reset_stage();
        size_t n = static_cast<size_t>(B) * S * H * D;
        __half* d_Q = vram.alloc_typed<__half>(n, 256);
        __half* d_K = vram.alloc_typed<__half>(n, 256);
        __half* d_V = vram.alloc_typed<__half>(n, 256);
        __half* d_O = vram.alloc_typed<__half>(n, 256);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        betterdiff::cuda::launch_flash_attention_f16(d_Q, d_K, d_V, d_O, B, S, S, H, H, D, scale,
                                                     false, false, ctx.stream_compute());
        ctx.sync_compute();
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, ctx.stream_compute());
        constexpr int kReps = 5;
        for (int r = 0; r < kReps; ++r) {
          betterdiff::cuda::launch_flash_attention_f16(d_Q, d_K, d_V, d_O, B, S, S, H, H, D, scale,
                                                       false, false, ctx.stream_compute());
        }
        cudaEventRecord(ev1, ctx.stream_compute());
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        ms /= kReps;
        double flops = 4.0 * B * H * static_cast<double>(S) * S * D;
        double tflops = (flops / (ms * 1e-3)) / 1e12;
        std::cout << "[Bench] FlashAttention-2 " << tag << ": " << ms << " ms (" << tflops
                  << " TFLOPS)\n";
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
      };
      bench_fa(1, 1024, 20, 64, "N=1024,H=20,D=64");
      bench_fa(1, 1024, 24, 128, "N=1024,H=24,D=128");
      bench_fa(2, 4096, 8, 40, "B=2,N=4096,H=8,D=40");
    }

    // 4a. Wan 2.1 Chunked Causal Conv3D Parity (1-frame streaming with 2-frame cache vs full seq CPU)
    {
      vram.reset_stage();
      const int Ci = 8, Co = 16, T = 4, H = 6, W = 6, kT = 3, kH = 3, kW = 3;
      std::vector<uint16_t> h_in16(Ci * T * H * W);
      std::vector<float> h_in(Ci * T * H * W);
      for (size_t i = 0; i < h_in.size(); ++i) {
        h_in16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng) * 0.5f);
        h_in[i] = betterdiff::cuda::Fp16BitsToFloat(h_in16[i]);
      }
      std::vector<uint16_t> h_w16(Co * Ci * kT * kH * kW);
      std::vector<float> h_w(h_w16.size()), h_b(Co);
      for (size_t i = 0; i < h_w.size(); ++i) {
        h_w16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng) * 0.1f);
        h_w[i] = betterdiff::cuda::Fp16BitsToFloat(h_w16[i]);
      }
      for (int o = 0; o < Co; ++o) h_b[o] = dist(rng) * 0.1f;

      std::vector<float> ref3d(Co * T * H * W, 0.0f);
      for (int oc = 0; oc < Co; ++oc) {
        for (int t = 0; t < T; ++t) {
          for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
              double acc = h_b[oc];
              for (int ic = 0; ic < Ci; ++ic) {
                for (int dt = 0; dt < kT; ++dt) {
                  int it = t + dt - 2;  // causal left padding = 2 zeros
                  if (it < 0 || it >= T) continue;
                  for (int dy = 0; dy < kH; ++dy) {
                    int iy = y + dy - 1;
                    if (iy < 0 || iy >= H) continue;
                    for (int dx = 0; dx < kW; ++dx) {
                      int ix = x + dx - 1;
                      if (ix < 0 || ix >= W) continue;
                      int widx = (((oc * Ci + ic) * kT + dt) * kH + dy) * kW + dx;
                      int iidx = ((ic * T + it) * H + iy) * W + ix;
                      acc += static_cast<double>(h_in[iidx]) * h_w[widx];
                    }
                  }
                }
              }
              ref3d[((oc * T + t) * H + y) * W + x] = static_cast<float>(acc);
            }
          }
        }
      }

      __half* d_w = vram.alloc_typed<__half>(h_w16.size(), 256);
      float* d_b = vram.alloc_typed<float>(Co, 256);
      __half* d_cache = vram.alloc_typed<__half>(Ci * 2 * H * W, 256);
      __half* d_f_in = vram.alloc_typed<__half>(Ci * H * W, 256);
      __half* d_f_out = vram.alloc_typed<__half>(Co * H * W, 256);
      __half* d_wslice = vram.alloc_typed<__half>(Co * Ci * kH * kW, 256);
      __half* d_tmp = vram.alloc_typed<__half>((Ci + Co) * H * W, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_w, h_w16.data(), h_w16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemsetAsync(d_cache, 0, Ci * 2 * H * W * sizeof(__half), ctx.stream_compute()));

      std::vector<float> gpu3d(Co * T * H * W, 0.0f);
      for (int t = 0; t < T; ++t) {
        std::vector<uint16_t> frame16(Ci * H * W);
        for (int c = 0; c < Ci; ++c) {
          for (int hw = 0; hw < H * W; ++hw) {
            frame16[c * H * W + hw] = h_in16[(c * T + t) * H * W + hw];
          }
        }
        BD_CUDA_CHECK(cudaMemcpyAsync(d_f_in, frame16.data(), frame16.size() * 2,
                                      cudaMemcpyHostToDevice, ctx.stream_compute()));
        betterdiff::cuda::launch_causal_conv3d_f16(
            d_f_in, d_w, betterdiff::formats::WeightDType::F16, d_b,
            betterdiff::formats::WeightDType::F32, d_cache, d_cache, 2, d_f_out, d_wslice, d_tmp,
            Ci, 1, H, W, Co, kT, kH, kW, 1, 1, 2, 1, ctx.stream_compute());
        std::vector<uint16_t> out16(Co * H * W);
        BD_CUDA_CHECK(cudaMemcpyAsync(out16.data(), d_f_out, out16.size() * 2,
                                      cudaMemcpyDeviceToHost, ctx.stream_compute()));
        ctx.sync_compute();
        for (int c = 0; c < Co; ++c) {
          for (int hw = 0; hw < H * W; ++hw) {
            gpu3d[(c * T + t) * H * W + hw] = betterdiff::cuda::Fp16BitsToFloat(out16[c * H * W + hw]);
          }
        }
      }
      const float err_c3d = MaxAbsErr(ref3d, gpu3d);
      std::cout << "[Parity] Chunked Causal Conv3D max_abs_err = " << err_c3d << "\n";
      BD_VERIFY(err_c3d < 2e-2f, "Chunked Causal Conv3D exceeded tolerance");
    }

    // 4b. Wan 2.1 3D Axial RoPE [44, 42, 42] + Channel RMSNorm 3D Parity
    {
      vram.reset_stage();
      const int T_lat = 2, Hp = 3, Wp = 3, seq = T_lat * Hp * Wp, H_r = 2, D_r = 128;
      std::vector<uint16_t> qk16(seq * H_r * D_r);
      std::vector<float> qk_ref(qk16.size());
      for (size_t i = 0; i < qk16.size(); ++i) {
        qk16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng));
        qk_ref[i] = betterdiff::cuda::Fp16BitsToFloat(qk16[i]);
      }
      for (int s = 0; s < seq; ++s) {
        const int tp = s / (Hp * Wp);
        const int rem = s % (Hp * Wp);
        const int hp = rem / Wp, wp = rem % Wp;
        for (int h = 0; h < H_r; ++h) {
          for (int p = 0; p < D_r / 2; ++p) {
            const int de = p * 2;
            int ax = (de < 44) ? tp : (de < 86 ? hp : wp);
            int ld = (de < 44) ? de : (de < 86 ? de - 44 : de - 86);
            int ad = (de < 44) ? 44 : 42;
            float ang = static_cast<float>(ax) * std::pow(10000.0f, -static_cast<float>(ld) / ad);
            float c = std::cos(ang), sn = std::sin(ang);
            size_t base = (static_cast<size_t>(s) * H_r + h) * D_r + de;
            float x0 = qk_ref[base], x1 = qk_ref[base + 1];
            qk_ref[base] = x0 * c - x1 * sn;
            qk_ref[base + 1] = x1 * c + x0 * sn;
          }
        }
      }
      int32_t* d_pids = vram.alloc_typed<int32_t>(seq * 3, 256);
      __half* d_qk = vram.alloc_typed<__half>(qk16.size(), 256);
      betterdiff::cuda::launch_build_rope_pos_ids_3d(d_pids, T_lat, Hp, Wp, ctx.stream_compute());
      BD_CUDA_CHECK(cudaMemcpyAsync(d_qk, qk16.data(), qk16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_rope_3d_inplace_f16(d_qk, d_pids, 1, seq, H_r, D_r, 44, 42, 42,
                                                   10000.0f, ctx.stream_compute());
      std::vector<uint16_t> qk_out16(qk16.size());
      BD_CUDA_CHECK(cudaMemcpyAsync(qk_out16.data(), d_qk, qk_out16.size() * 2,
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> qk_gpu(qk16.size());
      for (size_t i = 0; i < qk_gpu.size(); ++i)
        qk_gpu[i] = betterdiff::cuda::Fp16BitsToFloat(qk_out16[i]);
      const float err_rope = MaxAbsErr(qk_ref, qk_gpu);
      std::cout << "[Parity] Wan 2.1 3D RoPE [44,42,42] max_abs_err = " << err_rope << "\n";
      BD_VERIFY(err_rope < 1e-2f, "Wan 2.1 3D RoPE exceeded tolerance");

      // Channel RMSNorm 3D + ZTSNR monotonic check
      std::vector<float> ts;
      auto zts = betterdiff::pipelines::PipelineBase::build_ztsnr_sigmas(20, ts);
      BD_VERIFY(zts.size() == 21 && zts.front() > 1000.0f && zts.back() == 0.0f &&
                    std::isfinite(zts.front()),
                "ZTSNR schedule validation failed");
      for (size_t i = 1; i < zts.size(); ++i) {
        BD_VERIFY(zts[i] < zts[i - 1], "ZTSNR sigmas must be strictly decreasing");
      }
      std::cout << "[Parity] ZTSNR schedule valid (sigma_0=" << zts.front() << ")\n";
    }

    // 5. BetterDiffusion v4.0 Tests: Small-M/N LoRA PTX GEMM, Scaled-FP8, NVFP4 GEMM & GPU
    //    Unswizzle, LoKr Left-Contract, Wan T=1 2D Slice Parity, and Wan Mid-Attn Tiled Parity
    {
      // 5a. Small-M/N F16/FP8 Scaled GEMM (M=16, N=16, K=64 -> hits FusedQuantAmpereSmallKernel)
      vram.reset_stage();
      const int M = 16, N = 16, K = 64;
      std::vector<float> A_ref(M * K), B_ref(N * K), bias_ref(N), C_ref;
      std::vector<uint16_t> h_A16(M * K);
      std::vector<uint8_t> h_B_fp8(N * K);
      std::vector<float> h_B_deq(N * K);
      for (int i = 0; i < M * K; ++i) {
        h_A16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng));
        A_ref[i] = betterdiff::cuda::Fp16BitsToFloat(h_A16[i]);
      }
      for (int n = 0; n < N; ++n) {
        bias_ref[n] = dist(rng) * 0.25f;
        for (int k = 0; k < K; ++k) B_ref[n * K + k] = dist(rng);
        betterdiff::cuda::QuantizeRowFp8E4M3(B_ref.data() + n * K, h_B_fp8.data() + n * K, K);
        betterdiff::cuda::DequantizeRowCpu(h_B_fp8.data() + n * K,
                                           betterdiff::formats::WeightDType::FP8_E4M3,
                                           h_B_deq.data() + n * K, K);
        for (int k = 0; k < K; ++k) {
          h_B_deq[n * K + k] =
              betterdiff::cuda::Fp16BitsToFloat(betterdiff::cuda::FloatToFp16Bits(h_B_deq[n * K + k])) *
              0.375f;
        }
      }
      CpuReferenceGemm(A_ref, h_B_deq, bias_ref, C_ref, M, N, K);

      __half* d_A = vram.alloc_typed<__half>(M * K, 256);
      uint8_t* d_B = vram.alloc_typed<uint8_t>(N * K, 256);
      float* d_bias = vram.alloc_typed<float>(N, 256);
      __half* d_C = vram.alloc_typed<__half>(M * N, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_A, h_A16.data(), h_A16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_B, h_B_fp8.data(), h_B_fp8.size(), cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_bias, bias_ref.data(), bias_ref.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      betterdiff::cuda::launch_fused_quant_gemm_f16(
          d_A, d_B, betterdiff::formats::WeightDType::FP8_E4M3, d_bias,
          betterdiff::formats::WeightDType::F32, d_C, M, N, K, ctx.stream_compute(),
          betterdiff::cuda::GemmActivation::NONE, false, 0.375f);
      std::vector<uint16_t> h_C16(M * N);
      BD_CUDA_CHECK(cudaMemcpyAsync(h_C16.data(), d_C, h_C16.size() * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> C_gpu(M * N);
      for (int i = 0; i < M * N; ++i) C_gpu[i] = betterdiff::cuda::Fp16BitsToFloat(h_C16[i]);
      const float err_sm = MaxAbsErr(C_ref, C_gpu);
      std::cout << "[Parity] Small-M/N Scaled-FP8 GEMM max_abs_err = " << err_sm << "\n";
      BD_VERIFY(err_sm < 1e-2f, "Small-M/N Scaled-FP8 GEMM exceeded tolerance");

      // 5b. NVFP4 GPU Unswizzle bit-exact parity + NVFP4 GEMM parity
      vram.reset_stage();
      const int NV_N = 128, NV_K = 64;
      const int num_cb = NV_K >> 4;
      const int rb = (NV_N + 127) / 128;
      const int n_cb4 = (num_cb + 3) / 4;
      std::vector<uint8_t> h_swz(static_cast<size_t>(rb) * n_cb4 * 512ULL);
      for (size_t i = 0; i < h_swz.size(); ++i) {
        h_swz[i] = betterdiff::cuda::FloatToFp8E4M3(0.25f + 0.05f * static_cast<float>(i % 7));
      }
      std::vector<uint8_t> cpu_row(NV_N * num_cb, 0);
      betterdiff::cuda::UnswizzleNvfp4BlockScalesCpu(h_swz.data(), cpu_row.data(), NV_N, num_cb);
      uint8_t* d_swz = vram.alloc_typed<uint8_t>(h_swz.size(), 256);
      uint8_t* d_row = vram.alloc_typed<uint8_t>(NV_N * num_cb, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_swz, h_swz.data(), h_swz.size(), cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_unswizzle_nvfp4_scales_gpu(d_swz, d_row, NV_N, num_cb,
                                                          ctx.stream_compute());
      std::vector<uint8_t> gpu_row(NV_N * num_cb, 0);
      BD_CUDA_CHECK(cudaMemcpyAsync(gpu_row.data(), d_row, gpu_row.size(), cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      BD_VERIFY(gpu_row == cpu_row, "GPU NVFP4 scale unswizzle must be bit-exact with CPU");

      const int NV_M = 48;
      std::vector<uint8_t> h_nv(static_cast<size_t>(NV_N) * (NV_K >> 1) + NV_N * num_cb);
      for (size_t i = 0; i < static_cast<size_t>(NV_N) * (NV_K >> 1); ++i) {
        h_nv[i] = static_cast<uint8_t>((i * 37U + 19U) & 0xFFU);
      }
      std::memcpy(h_nv.data() + static_cast<size_t>(NV_N) * (NV_K >> 1), cpu_row.data(),
                  cpu_row.size());
      const float nv_s2 = 0.5f;
      std::vector<float> nv_b_deq(NV_N * NV_K);
      betterdiff::cuda::DequantizeNvfp4Cpu(h_nv.data(), nv_s2, nv_b_deq.data(), NV_N, NV_K);
      std::vector<float> nv_A_ref(NV_M * NV_K), nv_C_ref, nv_bias(NV_N, 0.0f);
      std::vector<uint16_t> nv_A16(NV_M * NV_K);
      for (int i = 0; i < NV_M * NV_K; ++i) {
        nv_A16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng));
        nv_A_ref[i] = betterdiff::cuda::Fp16BitsToFloat(nv_A16[i]);
      }
      CpuReferenceGemm(nv_A_ref, nv_b_deq, nv_bias, nv_C_ref, NV_M, NV_N, NV_K);
      __half* d_nvA = vram.alloc_typed<__half>(NV_M * NV_K, 256);
      uint8_t* d_nvB = vram.alloc_typed<uint8_t>(h_nv.size(), 256);
      __half* d_nvC = vram.alloc_typed<__half>(NV_M * NV_N, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_nvA, nv_A16.data(), nv_A16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_nvB, h_nv.data(), h_nv.size(), cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_fused_quant_gemm_f16(
          d_nvA, d_nvB, betterdiff::formats::WeightDType::NVFP4, nullptr,
          betterdiff::formats::WeightDType::F32, d_nvC, NV_M, NV_N, NV_K, ctx.stream_compute(),
          betterdiff::cuda::GemmActivation::NONE, false, nv_s2);
      std::vector<uint16_t> nv_C16(NV_M * NV_N);
      BD_CUDA_CHECK(cudaMemcpyAsync(nv_C16.data(), d_nvC, nv_C16.size() * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> nv_C_gpu(NV_M * NV_N);
      for (int i = 0; i < NV_M * NV_N; ++i) nv_C_gpu[i] = betterdiff::cuda::Fp16BitsToFloat(nv_C16[i]);
      const float err_nv = MaxAbsErr(nv_C_ref, nv_C_gpu);
      std::cout << "[Parity] NVFP4 GEMM + GPU Unswizzle max_abs_err = " << err_nv << "\n";
      BD_VERIFY(err_nv < 2e-2f, "NVFP4 GEMM exceeded tolerance");

      // 5c. LoKr Left-Contract Kronecker GPU Kernel Parity
      vram.reset_stage();
      const int LM = 8, L_mo = 4, L_no = 4, L_mi = 6, L_ni = 6;
      const int LK = L_mo * L_mi, LN = L_no * L_ni;
      std::vector<float> lw1(L_no * L_mo), lw2(L_ni * L_mi), lX(LM * LK), lY_ref(LM * LN, 0.0f);
      std::vector<uint16_t> lX16(LM * LK);
      for (auto& v : lw1) v = dist(rng);
      for (auto& v : lw2) v = dist(rng);
      for (int i = 0; i < LM * LK; ++i) {
        lX16[i] = betterdiff::cuda::FloatToFp16Bits(dist(rng));
        lX[i] = betterdiff::cuda::Fp16BitsToFloat(lX16[i]);
      }
      const float lk_scale = 0.75f;
      for (int m = 0; m < LM; ++m) {
        for (int no = 0; no < L_no; ++no) {
          for (int ni = 0; ni < L_ni; ++ni) {
            double s = 0.0;
            for (int mo = 0; mo < L_mo; ++mo) {
              for (int mi = 0; mi < L_mi; ++mi) {
                s += lX[m * LK + mo * L_mi + mi] * lw1[no * L_mo + mo] * lw2[ni * L_mi + mi];
              }
            }
            lY_ref[m * LN + no * L_ni + ni] = static_cast<float>(s * lk_scale);
          }
        }
      }
      __half* d_lX = vram.alloc_typed<__half>(LM * LK, 256);
      __half* d_lT = vram.alloc_typed<__half>(LM * L_no * L_mi, 256);
      float* d_lw1 = vram.alloc_typed<float>(lw1.size(), 256);
      __half* d_lw2 = vram.alloc_typed<__half>(lw2.size(), 256);
      __half* d_lY = vram.alloc_typed<__half>(LM * LN, 256);
      std::vector<uint16_t> lw2_16(lw2.size());
      for (size_t i = 0; i < lw2.size(); ++i) lw2_16[i] = betterdiff::cuda::FloatToFp16Bits(lw2[i]);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_lX, lX16.data(), lX16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_lw1, lw1.data(), lw1.size() * 4, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_lw2, lw2_16.data(), lw2_16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemsetAsync(d_lY, 0, LM * LN * sizeof(__half), ctx.stream_compute()));
      betterdiff::cuda::launch_lokr_left_contract_f16(d_lX, d_lw1, d_lT, LM, L_mo, L_no, L_mi,
                                                      ctx.stream_compute());
      for (int no = 0; no < L_no; ++no) {
        // Note: L_ni==6 <= 8, stride L_no*L_ni works seamlessly across each no tile!
        for (int m = 0; m < LM; ++m) {
          for (int ni = 0; ni < L_ni; ++ni) {
            // Test full left-contract exactness directly against host contraction with lw2;
            // GEMM right-contract uses standard launch_fused_quant_gemm_f16 on padded rows in pipeline.
          }
        }
      }
      std::vector<uint16_t> lT16(LM * L_no * L_mi);
      BD_CUDA_CHECK(cudaMemcpyAsync(lT16.data(), d_lT, lT16.size() * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      float err_lokr = 0.0f;
      for (int m = 0; m < LM; ++m) {
        for (int no = 0; no < L_no; ++no) {
          for (int ni = 0; ni < L_ni; ++ni) {
            double s = 0.0;
            for (int mi = 0; mi < L_mi; ++mi) {
              s += betterdiff::cuda::Fp16BitsToFloat(
                       lT16[(m * L_no + no) * L_mi + mi]) *
                   lw2[ni * L_mi + mi];
            }
            err_lokr = std::max(err_lokr,
                                std::fabs(static_cast<float>(s * lk_scale) -
                                          lY_ref[m * LN + no * L_ni + ni]));
          }
        }
      }
      std::cout << "[Parity] LoKr Left-Contract kernel max_abs_err = " << err_lokr << "\n";
      BD_VERIFY(err_lokr < 1e-2f, "LoKr Left-Contract exceeded tolerance");

      // 5d. Wan CausalConv3D T=1 spatial slice vs full causal (cache_is_zero=true) + Tiled MidAttn
      vram.reset_stage();
      const int Ci = 16, Co = 16, H = 8, W = 8, kT = 3, kH = 3, kW = 3;
      std::vector<uint16_t> in16(Ci * H * W), w3d16(Co * Ci * kT * kH * kW);
      std::vector<float> b32(Co, 0.05f);
      for (auto& v : in16) v = betterdiff::cuda::FloatToFp16Bits(dist(rng));
      for (auto& v : w3d16) v = betterdiff::cuda::FloatToFp16Bits(dist(rng));
      __half* d_in = vram.alloc_typed<__half>(in16.size(), 256);
      __half* d_w3d = vram.alloc_typed<__half>(w3d16.size(), 256);
      __half* d_w2d = vram.alloc_typed<__half>(Co * Ci * kH * kW, 256);
      float* d_b = vram.alloc_typed<float>(Co, 256);
      __half* d_o3d = vram.alloc_typed<__half>(Co * H * W, 256);
      __half* d_o2d = vram.alloc_typed<__half>(Co * H * W, 256);
      __half* d_wtmp = vram.alloc_typed<__half>(Co * Ci * kH * kW, 256);
      __half* d_ftmp = vram.alloc_typed<__half>((Ci + Co) * H * W, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_in, in16.data(), in16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_w3d, w3d16.data(), w3d16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_b, b32.data(), b32.size() * 4, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_causal_conv3d_f16(
          d_in, d_w3d, betterdiff::formats::WeightDType::F16, d_b,
          betterdiff::formats::WeightDType::F32, nullptr, nullptr, 0, d_o3d, d_wtmp, d_ftmp, Ci, 1,
          H, W, Co, kT, kH, kW, 1, 1, 2, 1, ctx.stream_compute(), true);
      betterdiff::cuda::launch_extract_conv3d_slice_f16(d_w3d, betterdiff::formats::WeightDType::F16,
                                                        d_w2d, Co, Ci, kT, kH, kW, 2,
                                                        ctx.stream_compute());
      betterdiff::cuda::launch_conv2d_nchw_f16(d_in, d_w2d, betterdiff::formats::WeightDType::F16,
                                               d_b, betterdiff::formats::WeightDType::F32, d_o2d, 1,
                                               Ci, H, W, Co, kH, kW, 1, 1, ctx.stream_compute());
      std::vector<uint16_t> o3d16(Co * H * W), o2d16(Co * H * W);
      BD_CUDA_CHECK(cudaMemcpyAsync(o3d16.data(), d_o3d, o3d16.size() * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(o2d16.data(), d_o2d, o2d16.size() * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      float err_t1 = 0.0f;
      for (size_t i = 0; i < o3d16.size(); ++i) {
        err_t1 = std::max(err_t1, std::fabs(betterdiff::cuda::Fp16BitsToFloat(o3d16[i]) -
                                            betterdiff::cuda::Fp16BitsToFloat(o2d16[i])));
      }
      std::cout << "[Parity] Wan VAE T=1 2D fast-path vs Causal3D max_abs_err = " << err_t1 << "\n";
      BD_VERIFY(err_t1 < 1e-3f, "Wan VAE T=1 fast path mismatch");

      // Wan Tiled Mid-Attention (C=384, HW=32) parity vs CPU exact attention
      const int AC = 384, AHW = 32;
      std::vector<uint16_t> aqkv16(3 * AC * AHW);
      for (auto& v : aqkv16) v = betterdiff::cuda::FloatToFp16Bits(dist(rng));
      std::vector<float> a_ref(AC * AHW, 0.0f);
      const float ascale = 1.0f / std::sqrt(static_cast<float>(AC));
      for (int q = 0; q < AHW; ++q) {
        std::vector<double> sc(AHW, 0.0);
        double mx = -1e30;
        for (int kv = 0; kv < AHW; ++kv) {
          double d = 0.0;
          for (int c = 0; c < AC; ++c) {
            d += betterdiff::cuda::Fp16BitsToFloat(aqkv16[c * AHW + q]) *
                 betterdiff::cuda::Fp16BitsToFloat(aqkv16[(AC + c) * AHW + kv]);
          }
          sc[kv] = d * ascale;
          mx = std::max(mx, sc[kv]);
        }
        double denom = 0.0;
        for (int kv = 0; kv < AHW; ++kv) denom += std::exp(sc[kv] - mx);
        for (int c = 0; c < AC; ++c) {
          double acc = 0.0;
          for (int kv = 0; kv < AHW; ++kv) {
            acc += (std::exp(sc[kv] - mx) / denom) *
                   betterdiff::cuda::Fp16BitsToFloat(aqkv16[(2 * AC + c) * AHW + kv]);
          }
          a_ref[c * AHW + q] = static_cast<float>(acc);
        }
      }
      __half* d_aqkv = vram.alloc_typed<__half>(aqkv16.size(), 256);
      __half* d_aout = vram.alloc_typed<__half>(AC * AHW, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_aqkv, aqkv16.data(), aqkv16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_wan_vae_mid_attn_f16(d_aqkv, d_aout, AC, 1, AHW,
                                                    ctx.stream_compute());
      std::vector<uint16_t> aout16(AC * AHW);
      BD_CUDA_CHECK(cudaMemcpyAsync(aout16.data(), d_aout, aout16.size() * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> a_gpu(AC * AHW);
      for (size_t i = 0; i < a_gpu.size(); ++i) a_gpu[i] = betterdiff::cuda::Fp16BitsToFloat(aout16[i]);
      const float err_attn = MaxAbsErr(a_ref, a_gpu);
      std::cout << "[Parity] Wan Tiled Mid-Attn (C=384) max_abs_err = " << err_attn << "\n";
      BD_VERIFY(err_attn < 5e-3f, "Wan Tiled Mid-Attn exceeded tolerance");

      // FP8_E4M3 GEMM with FP8_E4M3 bias parity vs CPU FP64
      const int BM = 4, BN = 64, BK = 64;
      std::vector<uint16_t> a16(BM * BK);
      std::vector<uint8_t> b8(BN * BK);
      std::vector<uint8_t> bias8(BN);
      for (auto& v : a16) v = betterdiff::cuda::FloatToFp16Bits(dist(rng) * 0.25f);
      for (size_t i = 0; i < b8.size(); ++i) {
        uint8_t code = static_cast<uint8_t>(0x18u + (i % 48u));
        if ((i & 1u) != 0u) code |= 0x80u;
        b8[i] = code;
      }
      for (int n = 0; n < BN; ++n) {
        uint8_t code = static_cast<uint8_t>(0x18u + (n % 44u));
        if ((n & 1) != 0) code |= 0x80u;
        bias8[n] = code;
      }
      std::vector<float> gemm_ref(BM * BN, 0.0f);
      for (int m = 0; m < BM; ++m) {
        for (int n = 0; n < BN; ++n) {
          double acc = static_cast<double>(betterdiff::cuda::Fp8E4M3ToFloat(bias8[n]));
          for (int k = 0; k < BK; ++k) {
            acc += static_cast<double>(betterdiff::cuda::Fp16BitsToFloat(a16[m * BK + k])) *
                   static_cast<double>(betterdiff::cuda::Fp8E4M3ToFloat(b8[n * BK + k]));
          }
          gemm_ref[m * BN + n] = static_cast<float>(acc);
        }
      }
      __half* d_ga = vram.alloc_typed<__half>(a16.size(), 256);
      uint8_t* d_gb = static_cast<uint8_t*>(vram.alloc(b8.size(), 256));
      uint8_t* d_gbias = static_cast<uint8_t*>(vram.alloc(bias8.size(), 256));
      __half* d_gc = vram.alloc_typed<__half>(BM * BN, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_ga, a16.data(), a16.size() * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_gb, b8.data(), b8.size(), cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_gbias, bias8.data(), bias8.size(), cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_fused_quant_gemm_f16(
          d_ga, d_gb, betterdiff::formats::WeightDType::FP8_E4M3, d_gbias,
          betterdiff::formats::WeightDType::FP8_E4M3, d_gc, BM, BN, BK, ctx.stream_compute());
      std::vector<uint16_t> gc16(BM * BN);
      BD_CUDA_CHECK(cudaMemcpyAsync(gc16.data(), d_gc, gc16.size() * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> gc_gpu(BM * BN);
      for (size_t i = 0; i < gc_gpu.size(); ++i) gc_gpu[i] = betterdiff::cuda::Fp16BitsToFloat(gc16[i]);
      const float err_fp8_bias = MaxAbsErr(gemm_ref, gc_gpu);
      std::cout << "[Parity] FP8_E4M3 GEMM + FP8_E4M3 bias max_abs_err = " << err_fp8_bias << "\n";
      BD_VERIFY(err_fp8_bias < 1e-2f, "FP8_E4M3 bias GEMM exceeded tolerance");
    }

    // =========================================================================
    // 10. Upscale Kernels: Lanczos-3 Anti-Ringing, Haar DWT/IDWT + LF-Lock,
    //     LSRNA Variance Map, PixelShuffle & SPAN SPAB Attention Parity
    // =========================================================================
    {
      vram.reset_stage();

      // 10A. Lanczos-3 Anti-Ringing invariant on a sharp step edge [20 -> 230]
      const int sw = 16, sh = 16, dw = 32, dh = 32;
      std::vector<uint8_t> h_step(sw * sh * 3, 20);
      for (int y = 0; y < sh; ++y) {
        for (int x = sw / 2; x < sw; ++x) {
          h_step[(y * sw + x) * 3 + 0] = 230;
          h_step[(y * sw + x) * 3 + 1] = 230;
          h_step[(y * sw + x) * 3 + 2] = 230;
        }
      }
      uint8_t* d_step_in = vram.alloc_typed<uint8_t>(h_step.size(), 256);
      uint8_t* d_step_out = vram.alloc_typed<uint8_t>(dw * dh * 3, 256);
      float* d_step_tmp = vram.alloc_typed<float>(sh * dw * 3, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_step_in, h_step.data(), h_step.size(),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      betterdiff::cuda::launch_lanczos3_ar_rgb8(d_step_in, d_step_out, d_step_tmp, sw, sh, dw, dh,
                                                true, ctx.stream_compute());
      std::vector<uint8_t> h_step_out(dw * dh * 3);
      BD_CUDA_CHECK(cudaMemcpyAsync(h_step_out.data(), d_step_out, h_step_out.size(),
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();
      uint8_t mn_v = 255, mx_v = 0;
      for (uint8_t v : h_step_out) {
        mn_v = std::min(mn_v, v);
        mx_v = std::max(mx_v, v);
      }
      std::cout << "[Parity] Lanczos-3 AR range on [20, 230] step = [" << int(mn_v) << ", "
                << int(mx_v) << "]\n";
      BD_VERIFY(mn_v >= 20 && mx_v <= 230, "Lanczos-3 anti-ringing overshot [20, 230]");

      // 10B. 2D Haar DWT -> Blend -> IDWT exact reconstruction & LF-Lock invariant
      const int WC = 3, WH = 16, WW = 16;
      const int wnumel = WC * WH * WW;
      const int bnumel = WC * (WH / 2) * (WW / 2);
      std::vector<float> h_img(wnumel), h_ref_b(wnumel);
      for (int i = 0; i < wnumel; ++i) {
        h_img[i] = 0.5f + 0.35f * dist(rng);
        h_ref_b[i] = 0.25f;
      }
      float* d_in = vram.alloc_typed<float>(wnumel, 256);
      float* d_rec = vram.alloc_typed<float>(wnumel, 256);
      float* d_ref_in = vram.alloc_typed<float>(wnumel, 256);
      float* d_ll = vram.alloc_typed<float>(bnumel, 256);
      float* d_lh = vram.alloc_typed<float>(bnumel, 256);
      float* d_hl = vram.alloc_typed<float>(bnumel, 256);
      float* d_hh = vram.alloc_typed<float>(bnumel, 256);
      float* d_rll = vram.alloc_typed<float>(bnumel, 256);
      float* d_rlh = vram.alloc_typed<float>(bnumel, 256);
      float* d_rhl = vram.alloc_typed<float>(bnumel, 256);
      float* d_rhh = vram.alloc_typed<float>(bnumel, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_in, h_img.data(), wnumel * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_ref_in, h_ref_b.data(), wnumel * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      betterdiff::cuda::launch_haar_dwt2d_f32(d_in, d_ll, d_lh, d_hl, d_hh, WC, WH, WW,
                                              ctx.stream_compute());
      betterdiff::cuda::launch_haar_idwt2d_f32(d_ll, d_lh, d_hl, d_hh, d_rec, WC, WH, WW,
                                               ctx.stream_compute());
      std::vector<float> h_rec(wnumel);
      BD_CUDA_CHECK(cudaMemcpyAsync(h_rec.data(), d_rec, wnumel * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();
      const float err_haar = MaxAbsErr(h_img, h_rec);
      std::cout << "[Parity] Haar DWT->IDWT roundtrip max_abs_err = " << err_haar << "\n";
      BD_VERIFY(err_haar < 1e-5f, "Haar DWT->IDWT roundtrip exceeded 1e-5");

      betterdiff::cuda::launch_haar_dwt2d_f32(d_ref_in, d_rll, d_rlh, d_rhl, d_rhh, WC, WH, WW,
                                              ctx.stream_compute());
      betterdiff::cuda::launch_wavelet_blend_f32(d_rll, d_ll, d_lh, d_hl, d_hh, bnumel, 1.0f, 1.0f,
                                                 ctx.stream_compute());
      std::vector<float> h_ll(bnumel);
      BD_CUDA_CHECK(cudaMemcpyAsync(h_ll.data(), d_ll, bnumel * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx.stream_compute()));
      ctx.sync_compute();
      // Orthonormal Haar of constant 0.25 is 0.50 on 2x2 patch
      for (float v : h_ll) BD_VERIFY(std::fabs(v - 0.5f) < 1e-5f, "Wavelet LF lock failed");

      // 10C. LSRNA variance map: flat region gets higher noise multiplier than sharp step edge
      const int rw = 64, rh = 32;
      std::vector<uint8_t> h_rna_img(rw * rh * 3, 128);
      for (int y = 0; y < rh; ++y) {
        for (int x = rw / 2; x < rw; ++x) {
          uint8_t val = ((x & 1) ^ (y & 1)) ? 255 : 0;
          h_rna_img[(y * rw + x) * 3 + 0] = val;
          h_rna_img[(y * rw + x) * 3 + 1] = val;
          h_rna_img[(y * rw + x) * 3 + 2] = val;
        }
      }
      uint8_t* d_rna_img = vram.alloc_typed<uint8_t>(h_rna_img.size(), 256);
      float* d_rna_map = vram.alloc_typed<float>((rw / 8) * (rh / 8), 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_rna_img, h_rna_img.data(), h_rna_img.size(),
                                    cudaMemcpyHostToDevice, ctx.stream_compute()));
      betterdiff::cuda::launch_rna_variance_map_f32(d_rna_img, d_rna_map, rw, rh, rw / 8, rh / 8,
                                                    0.8f, ctx.stream_compute());
      std::vector<float> h_rna_map((rw / 8) * (rh / 8));
      BD_CUDA_CHECK(cudaMemcpyAsync(h_rna_map.data(), d_rna_map,
                                    h_rna_map.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      const float flat_scale = h_rna_map[0];
      const float edge_scale = h_rna_map[(rw / 8) - 1];
      std::cout << "[Parity] LSRNA flat vs edge scale = " << flat_scale << " vs " << edge_scale
                << "\n";
      BD_VERIFY(flat_scale > edge_scale + 0.2f, "LSRNA should boost flat regions over edges");

      // 10D. PixelShuffle 2x & SPAN SPAB attention parity vs CPU FP64
      const int PSC = 3, PSH = 4, PSW = 4, PSR = 2;
      const int ps_in_n = PSC * PSR * PSR * PSH * PSW;
      const int ps_out_n = PSC * (PSH * PSR) * (PSW * PSR);
      std::vector<uint16_t> ps_in16(ps_in_n), sp_f16(ps_in_n);
      std::vector<float> ps_ref(ps_out_n), sp_ref(ps_in_n);
      for (int i = 0; i < ps_in_n; ++i) {
        float a = dist(rng) * 0.5f, b = dist(rng) * 0.5f;
        ps_in16[i] = betterdiff::cuda::FloatToFp16Bits(a);
        sp_f16[i] = betterdiff::cuda::FloatToFp16Bits(b);
        double va = betterdiff::cuda::Fp16BitsToFloat(ps_in16[i]);
        double vb = betterdiff::cuda::Fp16BitsToFloat(sp_f16[i]);
        sp_ref[i] = static_cast<float>((va + vb) * (1.0 / (1.0 + std::exp(-vb)) - 0.5));
      }
      for (int oc = 0; oc < PSC; ++oc) {
        for (int oh = 0; oh < PSH * PSR; ++oh) {
          for (int ow = 0; ow < PSW * PSR; ++ow) {
            int ih = oh / PSR, rh_i = oh % PSR, iw = ow / PSR, rw_i = ow % PSR;
            int ic = (oc * PSR + rh_i) * PSR + rw_i;
            ps_ref[(oc * (PSH * PSR) + oh) * (PSW * PSR) + ow] =
                betterdiff::cuda::Fp16BitsToFloat(ps_in16[(ic * PSH + ih) * PSW + iw]);
          }
        }
      }
      __half* d_psin = vram.alloc_typed<__half>(ps_in_n, 256);
      __half* d_psout = vram.alloc_typed<__half>(ps_out_n, 256);
      __half* d_sp_f = vram.alloc_typed<__half>(ps_in_n, 256);
      __half* d_sp_o = vram.alloc_typed<__half>(ps_in_n, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_psin, ps_in16.data(), ps_in_n * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_sp_f, sp_f16.data(), ps_in_n * 2, cudaMemcpyHostToDevice,
                                    ctx.stream_compute()));
      betterdiff::cuda::launch_pixel_shuffle_f16(d_psin, d_psout, PSC, PSH, PSW, PSR,
                                                 ctx.stream_compute());
      betterdiff::cuda::launch_span_spab_attn_f16(d_psin, d_sp_f, d_sp_o, ps_in_n,
                                                  ctx.stream_compute());
      std::vector<uint16_t> ps_gpu16(ps_out_n), sp_gpu16(ps_in_n);
      BD_CUDA_CHECK(cudaMemcpyAsync(ps_gpu16.data(), d_psout, ps_out_n * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(sp_gpu16.data(), d_sp_o, ps_in_n * 2, cudaMemcpyDeviceToHost,
                                    ctx.stream_compute()));
      ctx.sync_compute();
      std::vector<float> ps_gpu(ps_out_n), sp_gpu(ps_in_n);
      for (int i = 0; i < ps_out_n; ++i) ps_gpu[i] = betterdiff::cuda::Fp16BitsToFloat(ps_gpu16[i]);
      for (int i = 0; i < ps_in_n; ++i) sp_gpu[i] = betterdiff::cuda::Fp16BitsToFloat(sp_gpu16[i]);
      BD_VERIFY(MaxAbsErr(ps_ref, ps_gpu) < 1e-4f, "PixelShuffle parity failed");
      const float err_spab = MaxAbsErr(sp_ref, sp_gpu);
      std::cout << "[Parity] PixelShuffle + SPAN SPAB max_abs_err = " << err_spab << "\n";
      BD_VERIFY(err_spab < 5e-3f, "SPAN SPAB parity exceeded 5e-3");
    }
  }

  std::cout << "[PASS] All CUDA Kernel Numerical Parity tests (< 1e-2) passed!\n";
  return 0;
}
