#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace betterdiff::cuda {

// Separable 6-tap Lanczos-3 (a=3) RGB8 resampler with optional local min/max anti-ringing clamp.
// Requires caller-supplied workspace `d_tmp_f32` of size `src_h * dst_w * 3` floats.
void launch_lanczos3_ar_rgb8(const uint8_t* d_src, uint8_t* d_dst, float* d_tmp_f32, int src_w,
                             int src_h, int dst_w, int dst_h, bool anti_ringing,
                             cudaStream_t stream);

// Separable 4-tap Catmull-Rom (a=-0.5) Bicubic RGB8 resampler.
// Requires caller-supplied workspace `d_tmp_f32` of size `src_h * dst_w * 3` floats.
void launch_bicubic_rgb8(const uint8_t* d_src, uint8_t* d_dst, float* d_tmp_f32, int src_w,
                         int src_h, int dst_w, int dst_h, cudaStream_t stream);

// FidelityFX-style Contrast Adaptive Sharpening (CAS) on interleaved RGB8 [H, W, 3].
void launch_cas_sharpen_rgb8(const uint8_t* d_src, uint8_t* d_dst, int w, int h, float strength,
                             cudaStream_t stream);

// Conversions between interleaved RGB8 [H, W, 3] and planar NCHW float/half [3, H, W] in [0, 1].
void launch_rgb8_to_nchw_f32(const uint8_t* d_rgb, float* d_nchw, int H, int W, cudaStream_t stream);
void launch_nchw_f32_to_rgb8(const float* d_nchw, uint8_t* d_rgb, int H, int W, cudaStream_t stream);
void launch_rgb8_to_nchw_f16(const uint8_t* d_rgb, __half* d_nchw, int H, int W, cudaStream_t stream);
void launch_nchw_f16_to_rgb8(const __half* d_nchw, uint8_t* d_rgb, int H, int W, cudaStream_t stream);

// HiWave 2D Orthonormal Haar Wavelet DWT / IDWT on planar NCHW float [C, H, W].
// Subbands have shape [C, H/2, W/2]. H and W must be even.
void launch_haar_dwt2d_f32(const float* d_in, float* d_ll, float* d_lh, float* d_hl, float* d_hh,
                           int C, int H, int W, cudaStream_t stream);
void launch_haar_idwt2d_f32(const float* d_ll, const float* d_lh, const float* d_hl,
                            const float* d_hh, float* d_out, int C, int H, int W,
                            cudaStream_t stream);

// Blends Low-Frequency LL band toward d_ref_ll (lf_lock in [0, 1]) while scaling High-Frequency
// detail bands (LH, HL, HH) by hf_boost.
void launch_wavelet_blend_f32(const float* d_ref_ll, float* d_gen_ll, float* d_gen_lh,
                              float* d_gen_hl, float* d_gen_hh, int numel_band, float lf_lock,
                              float hf_boost, cudaStream_t stream);

// LSRNA Region-wise Adaptive Noise scale map: computes [lat_h, lat_w] multipliers from local
// Sobel edge gradient energy in d_rgb [img_h, img_w, 3]. Smooth/blurry regions get > 1.0,
// crisp structural edges get < 1.0.
void launch_rna_variance_map_f32(const uint8_t* d_rgb, float* d_lat_scale, int img_w, int img_h,
                                 int lat_w, int lat_h, float rna_strength, cudaStream_t stream);

// Neural Super-Resolution primitives (RRDBNet & SPAN):
void launch_leaky_relu_f16(__half* d_x, int64_t numel, float neg_slope, cudaStream_t stream);
void launch_add_scaled_f16(const __half* d_a, const __half* d_b, __half* d_out, int64_t numel,
                           float scale_b, cudaStream_t stream);
// SPAN SPAB parameter-free spatial attention:
// sim_att = sigmoid(d_feat) - 0.5f; d_out = (d_feat + d_in) * sim_att
void launch_span_spab_attn_f16(const __half* d_in, const __half* d_feat, __half* d_out,
                               int64_t numel, cudaStream_t stream);
// PixelShuffle NCHW: [C_out * r * r, H, W] -> [C_out, H * r, W * r]
void launch_pixel_shuffle_f16(const __half* d_in, __half* d_out, int C_out, int H, int W, int r,
                              cudaStream_t stream);

}  // namespace betterdiff::cuda
