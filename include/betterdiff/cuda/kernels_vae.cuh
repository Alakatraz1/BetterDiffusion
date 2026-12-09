#pragma once

#include "betterdiff/core/arena.hpp"
#include "betterdiff/formats/gguf_parser.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace betterdiff::cuda {

// Fused Implicit-IM2COL Tensor Core WMMA Conv2d (NCHW input -> NCHW output):
// Supports k=1x1, k=3x3 (stride 1 or 2, pad 0 or 1), k=2x2 patchify (stride 2), with
// compressed or FP16/FP32 weights and optional bias, zero global im2col buffer allocation!
void launch_conv2d_nchw_f16(const __half* d_in, const void* d_weight,
                            formats::WeightDType weight_dtype, const void* d_bias,
                            formats::WeightDType bias_dtype, __half* d_out, int N, int C_in, int H,
                            int W, int C_out, int kH, int kW, int stride, int pad,
                            cudaStream_t stream, float weight_scale = 1.0f,
                            float input_scale = 1.0f);

void launch_conv2d_nchw_f32(const float* d_in, const void* d_weight,
                            formats::WeightDType weight_dtype, const void* d_bias,
                            formats::WeightDType bias_dtype, float* d_out, int N, int C_in, int H,
                            int W, int C_out, int kH, int kW, int stride, int pad,
                            cudaStream_t stream, float weight_scale = 1.0f,
                            float input_scale = 1.0f);

// 2x Nearest-Neighbor Spatial Upsample (NCHW) for UNet & VAE Decoder blocks.
void launch_upsample_nearest2x_nchw_f16(const __half* d_in, __half* d_out, int N, int C, int H,
                                        int W, cudaStream_t stream);
void launch_upsample_nearest2x_nchw_f32(const float* d_in, float* d_out, int N, int C, int H,
                                        int W, cudaStream_t stream);

// Concatenates two NCHW tensors along channel axis C: out = cat(a, b, dim=1) for UNet skip links.
void launch_concat_channels_nchw_f16(const __half* d_a, int C_a, const __half* d_b, int C_b,
                                     __half* d_out, int N, int HxW, cudaStream_t stream);

// 2x2 DiT Patchify / Unpatchify for FLUX, SD3.5 & Qwen-Image:
//   patchify:   [B, C, H, W]       -> [B, (H/2)*(W/2), C*4]
//   unpatchify: [B, (H/2)*(W/2), C*4] -> [B, C, H, W]
void launch_patchify_2x2_f32_to_f16(const float* d_latents, __half* d_tokens, int B, int C, int H,
                                    int W, cudaStream_t stream);
void launch_unpatchify_2x2_f16_to_f32(const __half* d_tokens, float* d_latents, int B, int C, int H,
                                      int W, cudaStream_t stream);

// Fast Linear Latent-to-RGB8 Preview Decoder (SD1.5/SDXL 4ch & FLUX/SD3 16ch -> RGB8 thumbnail)
// Executes on GPU in < 0.05 ms and transfers compact RGB8 buffer over stream_d2h for WebSocket UI.
void launch_latent_preview_rgb8(const float* d_latents, uint8_t* d_rgb_out, int latent_channels,
                                int lat_h, int lat_w, bool is_flux_16ch, cudaStream_t stream);

// Converts decoded VAE output [-1, 1] NCHW float/half tile to clamped interleaved RGB8 [H, W, 3]
// or accumulates overlapping 512x512 tiles with 64px 2D cosine/linear feather blending on host/GPU.
void BlendVaeTileToCanvas(const float* host_tile_nchw, int tile_h, int tile_w, int dst_y, int dst_x,
                          int full_h, int full_w, int overlap_px, std::vector<float>& accum_rgb,
                          std::vector<float>& accum_weight);

void FinalizeBlendedCanvasToRgb8(const std::vector<float>& accum_rgb,
                                 const std::vector<float>& accum_weight, int full_h, int full_w,
                                 std::vector<uint8_t>& out_rgb8);

}  // namespace betterdiff::cuda
