#pragma once

#include "betterdiff/pipelines/pipeline_base.hpp"

namespace betterdiff::pipelines {

// Hardware-Native Stable Diffusion 3.5 (Medium / Large / Turbo) MMDiT Pipeline.
//   Stage 1: Triple Text Encoder (CLIP-L + OpenCLIP-G + T5-XXL) streamed one encoder at a time.
//   Stage 2: JointBlock MMDiT backbone (with SD3.5 QK-RMSNorm & dual x-attention support)
//            streamed via PingPongStreamer + FlowMatch Euler (shift=3.0) + TeaCache.
//   Stage 3: 16-Channel Spatial Tiled SD3 VAE Decoder (scale=1.5305, shift=0.0609).
class Sd3Pipeline final : public PipelineBase {
 public:
  Sd3Pipeline(cuda::CudaContext& ctx, core::VramArena& vram, core::PinnedHostArena& pinned);
  ~Sd3Pipeline() override = default;

  formats::ModelArch arch() const noexcept override { return formats::ModelArch::SD3_5; }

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
  tokenizers::BpeTokenizer clip_tokenizer_;
  tokenizers::SpmTokenizer t5_tokenizer_;
};

}  // namespace betterdiff::pipelines
