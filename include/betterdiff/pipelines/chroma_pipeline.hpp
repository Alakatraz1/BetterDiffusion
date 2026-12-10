#pragma once

#include "betterdiff/pipelines/pipeline_base.hpp"

namespace betterdiff::pipelines {

// Hardware-Native Chroma1-HD (FlowMatch MMDiT + Approximator) Inference Pipeline:
//   Stage 1: T5-XXL (4096-dim, 512 seq, valid_len attention mask, NO CLIP-L) -> Host RAM.
//   Stage 2: Upfront distilled_guidance_layer (Approximator: 5x RMSNorm+MLPEmbedder -> 344 mods
//            across all steps) -> Wipe Approximator VRAM -> Stream 19 Double + 38 Single DiT
//            blocks via PingPongStreamer with Scaled-FP8, True 2-Pass CFG, & LoRA/LoKr.
//   Stage 3: 16-Channel Spatial Tiled FLUX KL-VAE Decoder (scale=0.3611, shift=0.1159).
class ChromaPipeline final : public PipelineBase {
 public:
  ChromaPipeline(cuda::CudaContext& ctx, core::VramArena& vram, core::PinnedHostArena& pinned);
  ~ChromaPipeline() override = default;

  formats::ModelArch arch() const noexcept override { return formats::ModelArch::CHROMA; }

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
  tokenizers::SpmTokenizer t5_tokenizer_;
};

}  // namespace betterdiff::pipelines
