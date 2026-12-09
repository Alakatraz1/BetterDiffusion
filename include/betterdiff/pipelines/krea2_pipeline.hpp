#pragma once

#include "betterdiff/pipelines/pipeline_base.hpp"

namespace betterdiff::pipelines {

// Hardware-Native Krea-2 (12B/14B Single-Stream MMDiT, Native NVFP4 + BF16/FP16) Pipeline.
// Strict 3-stage VRAM isolation (<= 3.43 GB VramArena, 0 B residual leak, 0 swap on 16 GB RAM):
//   Stage 1: Qwen3-VL-4B (GGUF Q4_K / safetensors) 12-layer hidden state taps [2,5,8,...,35] ->
//            CPU RAM -> wipe VRAM.
//   Stage 2: TxtFusion (2x layerwise + projector + 2x refiner + txtmlp) once per prompt, followed
//            by 28 SingleStreamBlocks streamed asynchronously via PingPongStreamer (Native NVFP4
//            unswizzling + Tensor Core WMMA on-the-fly dequantization + runtime LoRA/LoKr) -> wipe.
//   Stage 3: Shared Wan 2.1 Causal Conv3D 16-ch VAE Decoder (models/vae/wan_2.1_vae.safetensors)
//            with per-channel latents_mean/latents_std -> crisp PNG image.
class Krea2Pipeline final : public PipelineBase {
 public:
  Krea2Pipeline(cuda::CudaContext& ctx, core::VramArena& vram, core::PinnedHostArena& pinned);
  ~Krea2Pipeline() override = default;

  formats::ModelArch arch() const noexcept override { return formats::ModelArch::KREA_2; }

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
  tokenizers::BpeTokenizer qwen3_tokenizer_;
};

}  // namespace betterdiff::pipelines
