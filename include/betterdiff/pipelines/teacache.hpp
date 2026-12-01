#pragma once

#include "betterdiff/core/arena.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace betterdiff::pipelines {

// TeaCache: Timestep Embedding Aware Adaptive Step-Skipping Cache.
// Measures polynomial-calibrated relative L1 distance of modulated timestep embeddings across
// denoising steps. When accumulated drift stays below rel_l1_thresh, skips full DiT/UNet
// execution and reuses the cached model prediction / residual delta in VRAM (~35-45% speedup).
class TeaCache {
 public:
  explicit TeaCache(float rel_l1_thresh = 0.16f);

  void configure(bool enabled, float rel_l1_thresh = 0.16f);
  void reset(int total_steps, size_t output_numel, core::VramArena& vram);

  // Evaluates whether current `step` can skip backbone execution given `d_mod_emb [emb_dim]`.
  // Step 0 and (total_steps - 1) are never skipped.
  bool should_skip_step(int step, const float* d_mod_emb, int emb_dim, cudaStream_t stream);

  // Stores newly computed backbone output (e.g. noise pred / velocity) into cache in VRAM.
  void update_cache(const float* d_model_output, size_t numel, cudaStream_t stream);

  // Copies cached backbone output into d_model_output_dst when skipping a step (< 0.02 ms).
  void apply_cached_output(float* d_model_output_dst, size_t numel, cudaStream_t stream);

  bool enabled() const noexcept { return enabled_; }
  int skipped_steps() const noexcept { return skipped_steps_; }
  int computed_steps() const noexcept { return computed_steps_; }

 private:
  bool enabled_ = false;
  float rel_l1_thresh_ = 0.16f;
  int total_steps_ = 0;
  float accum_rel_l1_ = 0.0f;
  bool has_cached_output_ = false;
  int skipped_steps_ = 0;
  int computed_steps_ = 0;

  std::vector<float> prev_emb_host_;
  std::vector<float> cur_emb_host_;
  float* d_cached_output_ = nullptr;
  size_t cached_numel_ = 0;
};

}  // namespace betterdiff::pipelines
