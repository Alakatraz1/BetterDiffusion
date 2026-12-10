#pragma once

#include "betterdiff/formats/gguf_parser.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace betterdiff::cuda {

// Fused LayerNorm + optional AdaLN Modulation:
//   y[b, t, c] = LN(x[b, t, c]) * weight[c] + bias[c]
//   if scale/shift != nullptr: y = y * (1.0f + scale[b, c]) + shift[b, c]
void launch_fused_layernorm_adaln_f32(const float* d_x, const float* d_weight, const float* d_bias,
                                      const float* d_scale, const float* d_shift, float* d_y,
                                      int batch, int tokens, int channels, float eps,
                                      cudaStream_t stream);

void launch_fused_layernorm_adaln_f16(const __half* d_x, const float* d_weight, const float* d_bias,
                                      const float* d_scale, const float* d_shift, __half* d_y,
                                      int batch, int tokens, int channels, float eps,
                                      cudaStream_t stream);

// Fused RMSNorm (for QK-Norm in FLUX / SD3.5 / Qwen-Image and Qwen2.5-VL / T5 layer norms):
//   y[..., d] = (x[..., d] / rms(x)) * weight[d]
void launch_rmsnorm_f32(const float* d_x, const float* d_weight, float* d_y, int rows, int dim,
                        float eps, cudaStream_t stream);

void launch_rmsnorm_f16(const __half* d_x, const float* d_weight, __half* d_y, int rows, int dim,
                        float eps, cudaStream_t stream);

// Head-wise QK RMSNorm on packed [B, N, H, D] tensor.
void launch_qk_rmsnorm_f16(__half* d_qk, const float* d_weight, int total_tokens_heads,
                           int head_dim, float eps, cudaStream_t stream);

// Fused GroupNorm (NCHW) + optional SiLU activation (eliminates global memory round-trip in
// UNet ResBlocks and VAE Decoder ResNet blocks).
void launch_fused_groupnorm_silu_f32(const float* d_x, const float* d_weight, const float* d_bias,
                                     float* d_y, int N, int C, int HxW, int num_groups, float eps,
                                     bool apply_silu, cudaStream_t stream);

void launch_fused_groupnorm_silu_f16(const __half* d_x, const float* d_weight, const float* d_bias,
                                     __half* d_y, int N, int C, int HxW, int num_groups, float eps,
                                     bool apply_silu, cudaStream_t stream);

// In-place 2D / 3D Axial Rotary Position Embeddings (RoPE) for FLUX.1/2 & Qwen-Image.
// pos_ids: [seq_len, 3] integer coordinates (axis0=t, axis1=h, axis2=w) with axes_dim[3] summing
// to head_dim (e.g. [16, 56, 56] = 128 for FLUX).
void launch_rope_3d_inplace_f16(__half* d_qk, const int32_t* d_pos_ids, int batch, int seq_len,
                                int num_heads, int head_dim, int d_axis0, int d_axis1, int d_axis2,
                                float theta, cudaStream_t stream);

void launch_rope_1d_inplace_f16(__half* d_qk, int batch, int seq_len, int num_heads, int head_dim,
                                int pos_offset, float theta, cudaStream_t stream);

// Elementwise & Gated Activations + Residual Ops:
void launch_silu_f32(const float* d_x, float* d_y, int64_t n, cudaStream_t stream);
void launch_silu_f16(const __half* d_x, __half* d_y, int64_t n, cudaStream_t stream);
void launch_gelu_f16(const __half* d_x, __half* d_y, int64_t n, bool exact_erf,
                     cudaStream_t stream);
void launch_geglu_f16(const __half* d_proj_2x, __half* d_out, int rows, int hidden_dim,
                      cudaStream_t stream);
void launch_swiglu_f16(const __half* d_gate, const __half* d_up, __half* d_out, int64_t n,
                       cudaStream_t stream);
void launch_sigmoid_mul_f16(const __half* d_x, const __half* d_gate, __half* d_out, int64_t n,
                            cudaStream_t stream);
void launch_adaln_rmsnorm_f16(const __half* d_x, const float* d_norm_w, const float* d_scale,
                              const float* d_shift, __half* d_y, int batch, int tokens,
                              int channels, float eps, cudaStream_t stream);

// Residual & AdaLN Gate: out[b, t, c] = x[b, t, c] + gate[b, c] * residual[b, t, c]
void launch_adaln_gated_add_f16(const __half* d_x, const __half* d_residual, const float* d_gate,
                                __half* d_out, int batch, int tokens, int channels,
                                cudaStream_t stream);

// Broadcast channel add for UNet timestep embedding: x[b, c, hw] += emb[b, c]
void launch_add_channel_emb_nchw_f16(__half* d_x, const __half* d_emb, int B, int C, int HxW,
                                     cudaStream_t stream);

void launch_residual_add_f16(const __half* d_a, const __half* d_b, __half* d_out, int64_t n,
                             cudaStream_t stream);
void launch_residual_add_f32(const float* d_a, const float* d_b, float* d_out, int64_t n,
                             cudaStream_t stream);

// Sinusoidal Timestep Embedding [B, dim] (used by SD1.5, SDXL, FLUX, SD3.5, Qwen-Image).
void launch_timestep_embedding_f32(const float* d_timesteps, float* d_out, int batch, int dim,
                                   float max_period, cudaStream_t stream);

// Token Embedding Lookup: out[i, d] = weight[token_ids[i], d] + pos_weight[i % max_pos, d]
void launch_token_pos_embedding_f16(const int32_t* d_ids, const void* d_tok_w,
                                    formats::WeightDType tok_dtype, const void* d_pos_w,
                                    formats::WeightDType pos_dtype, __half* d_out, int total_tokens,
                                    int seq_len, int dim, cudaStream_t stream);

// NCHW <-> NHWC / [B, H*W, C] layout conversion for UNet SpatialTransformer blocks.
void launch_nchw_to_blc_f16(const __half* d_nchw, __half* d_blc, int B, int C, int HxW,
                            cudaStream_t stream);
void launch_blc_to_nchw_f16(const __half* d_blc, __half* d_nchw, int B, int C, int HxW,
                            cudaStream_t stream);

// CFG Combination & Euler / DPM++ / FlowMatch Latent Update Helpers:
//   eps = uncond + cfg_scale * (cond - uncond)
void launch_cfg_combine_f32(const float* d_cond_uncond, float* d_eps_out, float cfg_scale,
                            int64_t latent_numel, cudaStream_t stream);
void launch_axpby_f32(float alpha, const float* d_x, float beta, const float* d_y, float* d_out,
                      int64_t n, cudaStream_t stream);

// Kronecker left contraction for LyCORIS LoKr adapters:
//   z[m, i, v] = sum_{u=0}^{q-1} w1[i, u] * x[m, u * s + v]
void launch_lokr_left_contract_f16(const __half* d_x, const float* d_w1, __half* d_z, int M, int p,
                                   int q, int s, cudaStream_t stream);

}  // namespace betterdiff::cuda
