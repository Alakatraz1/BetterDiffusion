#pragma once

#include "betterdiff/core/arena.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace betterdiff::cuda {

// Manages non-blocking CUDA streams (Compute, H2D_Prefetch, D2H_Preview) and pooled Events.
class CudaContext {
 public:
  explicit CudaContext(int device_id = 0);
  ~CudaContext();

  CudaContext(const CudaContext&) = delete;
  CudaContext& operator=(const CudaContext&) = delete;

  void init();
  void teardown() noexcept;

  int device_id() const noexcept { return device_id_; }
  const cudaDeviceProp& props() const noexcept { return props_; }
  int sm_version() const noexcept { return props_.major * 10 + props_.minor; }

  cudaStream_t stream_compute() const noexcept { return stream_compute_; }
  cudaStream_t stream_h2d() const noexcept { return stream_h2d_; }
  cudaStream_t stream_d2h() const noexcept { return stream_d2h_; }

  cudaEvent_t create_fast_event();
  cudaEvent_t create_timed_event();

  void sync_compute();
  void sync_all();

 private:
  int device_id_ = 0;
  bool initialized_ = false;
  uint64_t teardown_cb_id_ = 0;
  cudaDeviceProp props_{};

  cudaStream_t stream_compute_ = nullptr;
  cudaStream_t stream_h2d_ = nullptr;
  cudaStream_t stream_d2h_ = nullptr;

  std::mutex event_mutex_;
  std::vector<cudaEvent_t> owned_events_;
};

}  // namespace betterdiff::cuda
