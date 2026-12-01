#include "betterdiff/pipelines/teacache.hpp"

#include <algorithm>
#include <cmath>

namespace betterdiff::pipelines {

TeaCache::TeaCache(float rel_l1_thresh) : rel_l1_thresh_(rel_l1_thresh) {}

void TeaCache::configure(bool enabled, float rel_l1_thresh) {
  enabled_ = enabled;
  rel_l1_thresh_ = rel_l1_thresh;
}

void TeaCache::reset(int total_steps, size_t output_numel, core::VramArena& vram) {
  total_steps_ = total_steps;
  accum_rel_l1_ = 0.0f;
  has_cached_output_ = false;
  skipped_steps_ = 0;
  computed_steps_ = 0;
  prev_emb_host_.clear();
  cur_emb_host_.clear();
  cached_numel_ = output_numel;

  if (enabled_ && output_numel > 0) {
    d_cached_output_ = vram.alloc_typed<float>(output_numel, 256);
  } else {
    d_cached_output_ = nullptr;
  }
}

bool TeaCache::should_skip_step(int step, const float* d_mod_emb, int emb_dim,
                                cudaStream_t stream) {
  if (!enabled_ || d_cached_output_ == nullptr || d_mod_emb == nullptr || emb_dim <= 0) {
    ++computed_steps_;
    return false;
  }

  cur_emb_host_.resize(static_cast<size_t>(emb_dim));
  BD_CUDA_CHECK(cudaMemcpyAsync(cur_emb_host_.data(), d_mod_emb,
                                static_cast<size_t>(emb_dim) * sizeof(float),
                                cudaMemcpyDeviceToHost, stream));
  BD_CUDA_CHECK(cudaStreamSynchronize(stream));

  // Never skip first step (step == 0) or final denoising anchor step (step == total_steps - 1).
  if (step == 0 || step + 1 >= total_steps_ || !has_cached_output_ ||
      prev_emb_host_.size() != cur_emb_host_.size()) {
    prev_emb_host_ = cur_emb_host_;
    accum_rel_l1_ = 0.0f;
    ++computed_steps_;
    return false;
  }

  double diff_l1 = 0.0;
  double prev_l1 = 0.0;
  for (int i = 0; i < emb_dim; ++i) {
    diff_l1 += std::fabs(static_cast<double>(cur_emb_host_[i]) -
                         static_cast<double>(prev_emb_host_[i]));
    prev_l1 += std::fabs(static_cast<double>(prev_emb_host_[i]));
  }
  prev_emb_host_ = cur_emb_host_;

  const float raw_rel = static_cast<float>(diff_l1 / std::max(1e-6, prev_l1));
  // Polynomial rescaling from TeaCache (monotonic positive calibration around 0..0.3)
  const float x = std::clamp(raw_rel, 0.0f, 1.0f);
  const float rescaled =
      (((4.98651651e+02f * x - 2.83781631e+02f) * x + 5.58554382e+01f) * x - 3.82021401f) * x +
      0.26f * x;
  const float delta = std::max(raw_rel, std::fabs(rescaled) * 0.25f);

  accum_rel_l1_ += delta;
  if (accum_rel_l1_ < rel_l1_thresh_) {
    ++skipped_steps_;
    return true;
  }

  accum_rel_l1_ = 0.0f;
  ++computed_steps_;
  return false;
}

void TeaCache::update_cache(const float* d_model_output, size_t numel, cudaStream_t stream) {
  if (!enabled_ || d_cached_output_ == nullptr || numel != cached_numel_) {
    return;
  }
  BD_CUDA_CHECK(cudaMemcpyAsync(d_cached_output_, d_model_output, numel * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
  has_cached_output_ = true;
}

void TeaCache::apply_cached_output(float* d_model_output_dst, size_t numel, cudaStream_t stream) {
  if (!enabled_ || !has_cached_output_ || d_cached_output_ == nullptr || numel != cached_numel_) {
    return;
  }
  BD_CUDA_CHECK(cudaMemcpyAsync(d_model_output_dst, d_cached_output_, numel * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream));
}

}  // namespace betterdiff::pipelines
