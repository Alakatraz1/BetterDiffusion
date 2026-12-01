#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace betterdiff::cuda {

// Tiled FlashAttention-2 Forward Kernel (SRAM Online Softmax + Tensor Core WMMA, O(N) VRAM).
// Supports:
//   - Self-Attention, Cross-Attention (seq_q != seq_kv), Grouped-Query Attention (h_q != h_kv),
//     and Joint Multimodal Attention (MMDiT concatenated image+text tokens).
//   - Packed [B, N, H, D] token layout directly (zero global transpose overhead!) or
//     head-major [B, H, N, D] layout via head_major flag.
//   - Arbitrary head dimensions (D = 40, 64, 80, 128, 160).
void launch_flash_attention_f16(const __half* d_Q, const __half* d_K, const __half* d_V,
                                __half* d_O, int batch_size, int seq_q, int seq_kv, int num_heads_q,
                                int num_heads_kv, int head_dim, float softmax_scale, bool is_causal,
                                bool head_major, cudaStream_t stream);

void launch_flash_attention_f32(const float* d_Q, const float* d_K, const float* d_V, float* d_O,
                                int batch_size, int seq_q, int seq_kv, int num_heads_q,
                                int num_heads_kv, int head_dim, float softmax_scale, bool is_causal,
                                bool head_major, cudaStream_t stream);

}  // namespace betterdiff::cuda
