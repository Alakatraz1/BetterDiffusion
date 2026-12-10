#pragma once

#include "betterdiff/core/arena.hpp"
#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/formats/model_inspector.hpp"
#include "betterdiff/pipelines/pipeline_base.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace betterdiff::pipelines {

enum class UpscaleMode {
  CLEAN_FAST = 0,
  DETAIL_INJECT = 1
};

enum class CleanUpscaleMethod {
  LANCZOS3_AR = 0,
  LANCZOS3_CAS = 1,
  BICUBIC = 2,
  NEURAL_SR = 3
};

struct UpscaleProgress {
  int stage = 1;  // 1: Pre-Upscale/Encode, 2: Tiled Detail/SR, 3: HiWave Blend/Export
  int tile_index = 0;
  int total_tiles = 1;
  int step = 0;
  int total_steps = 1;
  double iterations_per_sec = 0.0;
};

using UpscaleProgressCallback = std::function<void(const UpscaleProgress&)>;

struct UpscaleRequest {
  std::string src_image_path;
  std::vector<uint8_t> src_rgb8;
  int src_w = 0;
  int src_h = 0;

  UpscaleMode mode = UpscaleMode::CLEAN_FAST;
  CleanUpscaleMethod clean_method = CleanUpscaleMethod::LANCZOS3_CAS;
  std::string upscaler_model_path;

  float scale = 2.0f;
  int target_w = 0;  // Optional explicit target width (overrides scale if > 0)
  int target_h = 0;
  float sharpen = 0.35f;  // FidelityFX CAS sharpen strength [0, 1]

  int tile_size = 768;      // Diffusion tile size for Mode 2 (512/768/1024), or Neural SR tile (256)
  int tile_overlap = 128;   // Tile overlap in pixels for Mode 2
  float denoise_strength = 0.35f;
  float detail_daemon = 0.35f;  // 2026 Detail Daemon sigma curve boost [0, 1]
  float wavelet_lock = 0.65f;   // HiWave 2D Haar Low-Frequency structural lock [0, 1]
  float rna_strength = 0.40f;   // LSRNA gradient-adaptive texture noise injection [0, 1]
  bool seam_fix = false;

  // Diffusion refiner settings used when mode == DETAIL_INJECT
  GenerationRequest base_gen;
};

struct UpscaleResult {
  bool success = false;
  bool aborted = false;
  std::string error_message;
  int width = 0;
  int height = 0;
  int tiles_processed = 0;
  double stage1_ms = 0.0;
  double stage2_ms = 0.0;
  double stage3_ms = 0.0;
  double total_ms = 0.0;
  size_t peak_vram_arena_bytes = 0;
  std::vector<uint8_t> rgb8;
};

// Inspects an upscaler .safetensors checkpoint to identify architecture tag ("SPAN", "RRDBNet",
// etc.).
std::string DetectUpscalerArchTag(const formats::ModelTensorStore& store);

// Unified Tiled Upscaling Engine supporting:
//   - Mode 1 (Clean / Fast SR): CUDA Lanczos-3 Anti-Ringing, CAS Sharpen, Bicubic, and native
//     tiled RRDBNet / SPAN neural super-resolution models (models/upscalers/).
//   - Mode 2 (2026 Detail-Injecting Generative SR): Pass-0 pre-upscale + 1x cached Prompt Encode +
//     overlapping tiled img2img with LSRNA region-wise adaptive noise, Detail Daemon sigma
//     modulation, HiWave 2-level Haar Wavelet LF-Lock, and 2D Raised-Cosine Feather Blending.
class UpscalePipeline {
 public:
  UpscalePipeline(cuda::CudaContext& ctx, core::VramArena& vram, core::PinnedHostArena& pinned);

  UpscaleResult execute(const UpscaleRequest& req,
                        const formats::ModelTensorStore* external_diff_store = nullptr,
                        const formats::ModelTensorStore* external_lora_store = nullptr,
                        UpscaleProgressCallback progress_cb = nullptr);

 private:
  void run_clean_fast_gpu(const uint8_t* src_rgb8, int src_w, int src_h, int dst_w, int dst_h,
                          CleanUpscaleMethod method, const std::string& upscaler_model_path,
                          float sharpen, int neural_tile_size, std::vector<uint8_t>& out_rgb8,
                          size_t& peak_vram_out, UpscaleProgressCallback progress_cb);

  void run_neural_sr_tiled_gpu(const uint8_t* src_rgb8, int src_w, int src_h, int dst_w, int dst_h,
                               const std::string& model_path, int tile_size,
                               std::vector<uint8_t>& out_rgb8, size_t& peak_vram_out,
                               UpscaleProgressCallback progress_cb);

  void apply_hiwave_lf_lock_gpu(const uint8_t* ref_rgb8, const uint8_t* gen_rgb8, int w, int h,
                                float lf_lock, float hf_boost, std::vector<uint8_t>& out_rgb8);

  void compute_rna_map_gpu(const uint8_t* rgb8, int img_w, int img_h, int lat_w, int lat_h,
                           float rna_strength, std::vector<float>& out_scale_map);

  cuda::CudaContext& ctx_;
  core::VramArena& vram_;
  core::PinnedHostArena& pinned_;
};

}  // namespace betterdiff::pipelines
