#pragma once

#include "betterdiff/core/arena.hpp"
#include "betterdiff/formats/gguf_parser.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace betterdiff::cuda {

// Left-padded Causal Conv3D over [1, C_in, T_in, H, W] NCDHW FP16 tensors using optional 2-frame
// causal history cache d_cache_in ([1, C_in, cache_len, H, W], nullptr => zero padding).
// Updates d_cache_out in-place with the trailing min(cache_len, ...) frames for chunked streaming.
// `d_scratch` must provide at least:
//   (C_out * C_in * kH * kW * sizeof(__half)) + (T_out * C_out * H_out * W_out * sizeof(__half))
// Or call with scratch allocated inside VramArena for zero cudaMalloc overhead.
void launch_extract_conv3d_slice_f16(const void* d_weight, formats::WeightDType weight_dtype,
                                     __half* d_weight_slice_f16, int C_out, int C_in, int kT,
                                     int kH, int kW, int dt, cudaStream_t stream);

void launch_extract_ncdhw_frame_f16(const __half* d_ncdhw, __half* d_nchw_frame, int C, int T,
                                    int HW, int t_idx, cudaStream_t stream);

void launch_insert_ncdhw_frame_f16(const __half* d_nchw_frame, __half* d_ncdhw, int C, int T,
                                   int HW, int t_idx, cudaStream_t stream);

void launch_causal_conv3d_f16(const __half* d_in, const void* d_weight,
                              formats::WeightDType weight_dtype, const void* d_bias,
                              formats::WeightDType bias_dtype, const __half* d_cache_in,
                              __half* d_cache_out, int cache_len, __half* d_out,
                              __half* d_weight_slice_f16, __half* d_tmp_frame_f16, int C_in,
                              int T_in, int H, int W, int C_out, int kT, int kH, int kW,
                              int stride_t, int stride_hw, int pad_t, int pad_hw,
                              cudaStream_t stream, bool cache_is_zero = false);

// Wan 2.1 VAE Channel-Wise RMS_norm (normalizes over channel axis dim=1 per (t, h, w)):
//   y[c, t, h, w] = (x[c, t, h, w] / sqrt(mean_c(x^2) + eps)) * gamma[c] (+ bias[c])
void launch_channel_rmsnorm_3d_f16(const __half* d_in, const float* d_gamma, const float* d_bias,
                                   __half* d_out, int C, int T_H_W, float eps,
                                   cudaStream_t stream);

// 2x Nearest-Neighbor Spatial Upsample on [1, C, T, H, W] -> [1, C, T, 2*H, 2*W]
void launch_spatial_upsample_2x_3d_f16(const __half* d_in, __half* d_out, int C, int T, int H,
                                       int W, cudaStream_t stream);

// Wan 2.1 VAE Temporal Pixel-Shuffle 2x Upsample:
//   [1, 2*C, T, H, W] -> [1, C, 2*T, H, W]
// Matching PyTorch: x.reshape(b, 2, c, t, h, w).permute(0, 2, 3, 1, 4, 5).reshape(b, c, t*2, h, w)
void launch_temporal_shuffle_2x_f16(const __half* d_in, __half* d_out, int C_out, int T, int H,
                                    int W, cudaStream_t stream);

// Shifts/copies the tail of [1, C, T_total, H, W] into [1, C, cache_len, H, W].
void launch_update_causal_cache_f16(const __half* d_in, const __half* d_prev_cache, int prev_len,
                                    __half* d_next_cache, int next_len, int C, int T_in, int HW,
                                    cudaStream_t stream);

//Wan 2.1 1-head spatial self-attention over [1, C, T, H, W] (per frame t in [0..T-1]).
void launch_wan_vae_mid_attn_f16(const __half* d_qkv_nchw_3c, __half* d_out_nchw, int C, int T,
                                  int HW, cudaStream_t stream);

// Builds Wan 2.1 3D Axial RoPE position IDs [T_lat * H_p * W_p, 3] on GPU (t, h, w).
void launch_build_rope_pos_ids_3d(int32_t* d_pos_ids, int T_lat, int H_p, int W_p,
                                  cudaStream_t stream);

}  // namespace betterdiff::cuda
