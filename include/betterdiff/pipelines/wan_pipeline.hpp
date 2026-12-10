#pragma once

#include "betterdiff/pipelines/pipeline_base.hpp"

namespace betterdiff::pipelines {

// Hardware-Native Wan 2.1 (1.3B T2V & I2V/InP) 3D Diffusion Transformer Pipeline.
// Strict 3-stage VRAM isolation (<= 3.43 GB VramArena, 0 B residual leak, 0 swap on 16 GB RAM):
//   Stage 1: Quantized UMT5-XXL + SentencePiece Unigram (zero-spike row lookup) -> RAM -> wipe VRAM.
//            (Plus Wan 3D Causal VAE Encoder first-frame encode for I2V checkpoints.)
//   Stage 2: 30-block 3D DiT 100% VRAM-resident via Auto-FP8 / Q4_K .bdq cache, 3D Axial RoPE
//            [44, 42, 42], Ampere PTX FlashAttention-2, CUDA Graphs, FlowMatch Euler/UniPC,
//            TeaCache & CFG-Zero -> RAM latents -> wipe VRAM.
//   Stage 3: Chunked Causal Conv3D VAE Decoder (2-frame feat_cache + global mid-attn + spatial
//            tiling < 600 MB VRAM) -> H.264 MP4 export + middle-frame PNG/UI preview.
class WanPipeline final : public PipelineBase {
 public:
  WanPipeline(cuda::CudaContext& ctx, core::VramArena& vram, core::PinnedHostArena& pinned);
  ~WanPipeline() override = default;

  formats::ModelArch arch() const noexcept override { return formats::ModelArch::WAN_2_1; }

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
  tokenizers::SpmTokenizer umt5_tokenizer_;
};

// Shared 16-ch Wan 2.1 Causal Conv3D VAE Decoder (chunked temporal cache + tiled spatial decode).
// Decodes [lat_c=16, T_lat, lat_h, lat_w] latents into 1 or more RGB8 frames cleanly within <= 600 MB VRAM.
void DecodeWan21VaeLatents(cuda::CudaContext& ctx, core::VramArena& vram,
                           core::PinnedHostArena& pinned, const std::string& vae_file,
                           const std::vector<float>& host_latents, int lat_c, int lat_h, int lat_w,
                           int num_frames, std::vector<std::vector<uint8_t>>& frames_rgb8_out);

void EncodeWan21VaeFrame(cuda::CudaContext& ctx, core::VramArena& vram,
                         core::PinnedHostArena& pinned, const std::string& vae_file,
                         const uint8_t* rgb8, int H, int W,
                         std::vector<float>& host_latents_out, int& lat_c, int& lat_h,
                         int& lat_w);

}  // namespace betterdiff::pipelines
