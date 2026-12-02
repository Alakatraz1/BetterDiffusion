#include "betterdiff/cuda/cuda_context.cuh"

#include "betterdiff/core/lifecycle.hpp"

namespace betterdiff::cuda {

CudaContext::CudaContext(int device_id) : device_id_(device_id) {
  init();
  teardown_cb_id_ = core::LifecycleManager::instance().register_stream_teardown_callback(
      [this]() { teardown(); });
}

CudaContext::~CudaContext() {
  core::LifecycleManager::instance().unregister_stream_teardown_callback(teardown_cb_id_);
  teardown();
}

void CudaContext::init() {
  if (initialized_) {
    return;
  }
  BD_CUDA_CHECK(cudaSetDevice(device_id_));
  BD_CUDA_CHECK(cudaGetDeviceProperties(&props_, device_id_));

  int least_prio = 0;
  int greatest_prio = 0;
  BD_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));

  BD_CUDA_CHECK(
      cudaStreamCreateWithPriority(&stream_compute_, cudaStreamNonBlocking, greatest_prio));
  BD_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_h2d_, cudaStreamNonBlocking));
  BD_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_d2h_, cudaStreamNonBlocking));
  initialized_ = true;
}

void CudaContext::teardown() noexcept {
  if (!initialized_) {
    return;
  }
  cudaSetDevice(device_id_);
  {
    std::lock_guard<std::mutex> lock(event_mutex_);
    for (cudaEvent_t ev : owned_events_) {
      if (ev != nullptr) {
        cudaEventDestroy(ev);
      }
    }
    owned_events_.clear();
  }
  if (stream_compute_ != nullptr) {
    cudaStreamSynchronize(stream_compute_);
    cudaStreamDestroy(stream_compute_);
    stream_compute_ = nullptr;
  }
  if (stream_h2d_ != nullptr) {
    cudaStreamSynchronize(stream_h2d_);
    cudaStreamDestroy(stream_h2d_);
    stream_h2d_ = nullptr;
  }
  if (stream_d2h_ != nullptr) {
    cudaStreamSynchronize(stream_d2h_);
    cudaStreamDestroy(stream_d2h_);
    stream_d2h_ = nullptr;
  }
  initialized_ = false;
}

cudaEvent_t CudaContext::create_fast_event() {
  cudaEvent_t ev = nullptr;
  BD_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  std::lock_guard<std::mutex> lock(event_mutex_);
  owned_events_.push_back(ev);
  return ev;
}

cudaEvent_t CudaContext::create_timed_event() {
  cudaEvent_t ev = nullptr;
  BD_CUDA_CHECK(cudaEventCreate(&ev));
  std::lock_guard<std::mutex> lock(event_mutex_);
  owned_events_.push_back(ev);
  return ev;
}

void CudaContext::sync_compute() {
  if (stream_compute_ != nullptr) {
    BD_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
  }
}

void CudaContext::sync_all() {
  if (stream_h2d_ != nullptr) {
    BD_CUDA_CHECK(cudaStreamSynchronize(stream_h2d_));
  }
  if (stream_compute_ != nullptr) {
    BD_CUDA_CHECK(cudaStreamSynchronize(stream_compute_));
  }
  if (stream_d2h_ != nullptr) {
    BD_CUDA_CHECK(cudaStreamSynchronize(stream_d2h_));
  }
}

}  // namespace betterdiff::cuda
