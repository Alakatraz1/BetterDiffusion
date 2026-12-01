#pragma once

#include "betterdiff/pipelines/pipeline_base.hpp"

namespace betterdiff::pipelines {

// Hardware-Native FLUX.1 (dev / schnell) & FLUX.2 MMDiT + Single-Stream DiT Pipeline.
//   Stage 1: Dual Encoder (CLIP-L pooled 768 + T5-XXL 4096 sequence) streamed sequentially.
//   Stage 2: 19 Double-Stream MMDiT + 38 Single-Stream DiT blocks streamed via PingPongStreamer
//            with 3D Axial RoPE [16, 56, 56], QK RMSNorm, Joint FlashAttention-2 & TeaCache.
//   Stage 3: 16-Channel Spatial Tiled FLUX VAE Decoder (scale=0.3611, shift=0.1159).
class FluxPipeline final : public PipelineBase {
 public:
  FluxPipeline(formats::ModelArch arch, cuda::CudaContext& ctx, core::VramArena& vram,
               core::PinnedHostArena& pinned);
  ~FluxPipeline() override = default;

  formats::ModelArch arch() const noexcept override { return arch_; }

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
  formats::ModelArch arch_;
  tokenizers::BpeTokenizer clip_tokenizer_;
  tokenizers::SpmTokenizer t5_tokenizer_;
};

}  // namespace betterdiff::pipelines
