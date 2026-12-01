#pragma once

#include "betterdiff/pipelines/pipeline_base.hpp"

namespace betterdiff::pipelines {

// Hardware-Native Qwen-Image Multimodal DiT + Qwen2.5-VL Text Encoder Pipeline.
//   Stage 1: Qwen2.5-VL Decoder Transformer (GQA + 1D RoPE + RMSNorm + SwiGLU) streamed via
//            PingPongStreamer to extract 3584-dim multimodal text conditioning.
//   Stage 2: Qwen-Image Dual-Stream MMDiT (60 blocks, AdaLN, QK RMSNorm, 3D Axial RoPE,
//            Joint FlashAttention-2, FlowMatch Euler + TeaCache) streamed via PingPongStreamer.
//   Stage 3: 16-Channel Spatial Tiled VAE Decoder.
class QwenImagePipeline final : public PipelineBase {
 public:
  QwenImagePipeline(cuda::CudaContext& ctx, core::VramArena& vram, core::PinnedHostArena& pinned);
  ~QwenImagePipeline() override = default;

  formats::ModelArch arch() const noexcept override { return formats::ModelArch::QWEN_IMAGE; }

 protected:
  CachedConditioning run_stage1_encode(formats::ModelTensorStore& store,
                                       const GenerationRequest& req) override;

  void run_stage2_denoise(formats::ModelTensorStore& store,
                          const formats::ModelTensorStore* lora_store, const GenerationRequest& req,
                          const CachedConditioning& cond, std::vector<float>& host_latents_out,
                          int& lat_c, int& lat_h, int& lat_w, int& teacache_skips_out,
                          uint64_t& pcie_bytes_out, ProgressCallback progress_cb) override;

  void run_stage3_tiled_vae(formats::ModelTensorStore& store, const GenerationRequest& req,
                            const std::vector<float>& host_latents, int lat_c, int lat_h, int lat_w,
                            std::vector<uint8_t>& rgb8_out) override;

 private:
  tokenizers::BpeTokenizer qwen_tokenizer_;
};

}  // namespace betterdiff::pipelines
