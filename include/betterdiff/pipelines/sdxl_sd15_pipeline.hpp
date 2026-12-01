#pragma once

#include "betterdiff/pipelines/pipeline_base.hpp"

namespace betterdiff::pipelines {

// Unified Hardware-Native UNet + Cross-Attention Pipeline for SD 1.5 and SDXL 1.0.
// Supports:
//   - Single-Stage CLIP-L (SD 1.5) or Dual CLIP-L + OpenCLIP-G + ADM Vector (SDXL)
//   - Batched [cond, uncond] B=2 UNet execution with PingPongStreamer & Zero-VRAM Host LoRA
//   - Euler, DPM++ 2M Karras, LCM, and FlowMatch Euler solvers + TeaCache
//   - Spatial Tiled 4-Channel KL-VAE Decoder (< 600 MB VRAM at 1024x1024 - 2048x2048)
class SdxlSd15Pipeline final : public PipelineBase {
 public:
  SdxlSd15Pipeline(formats::ModelArch arch, cuda::CudaContext& ctx, core::VramArena& vram,
                   core::PinnedHostArena& pinned);
  ~SdxlSd15Pipeline() override = default;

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
};

}  // namespace betterdiff::pipelines
