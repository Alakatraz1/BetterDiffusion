#include "betterdiff/core/arena.hpp"

#include <algorithm>
#include <stdexcept>

namespace betterdiff::core {

namespace {
inline size_t AlignUp(size_t val, size_t alignment) noexcept {
  if (alignment <= 1) {
    return val;
  }
  return (val + alignment - 1) & ~(alignment - 1);
}
}  // namespace

VramArena::VramArena() = default;

VramArena::VramArena(const Config& cfg) : cfg_(cfg) {}

VramArena::~VramArena() { purge(); }

void VramArena::configure(const Config& cfg) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (master_slab_ != nullptr &&
      (cfg.device_id != cfg_.device_id || cfg.max_cap_bytes != cfg_.max_cap_bytes ||
       cfg.os_reserve_bytes != cfg_.os_reserve_bytes)) {
    cudaDeviceSynchronize();
    cudaFree(master_slab_);
    master_slab_ = nullptr;
    capacity_ = 0;
    offset_.store(0, std::memory_order_relaxed);
    peak_used_.store(0, std::memory_order_relaxed);
  }
  cfg_ = cfg;
}

void VramArena::ensure_initialized() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (master_slab_ != nullptr) {
    return;
  }

  BD_CUDA_CHECK(cudaSetDevice(cfg_.device_id));

  size_t free_bytes = 0;
  size_t total_bytes = 0;
  BD_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

  size_t target = 0;
  if (free_bytes > cfg_.os_reserve_bytes + (64ULL * 1024ULL * 1024ULL)) {
    target = free_bytes - cfg_.os_reserve_bytes;
  } else {
    target = (free_bytes * 88ULL) / 100ULL;
  }

  if (cfg_.max_cap_bytes > 0) {
    // When max_cap_bytes is explicitly configured (e.g. --max-vram-mb or 3.6 GB cap test),
    // honor it as ceiling against physical free memory minus minimal driver margin (32 MB).
    size_t driver_safe = free_bytes > (32ULL * 1024ULL * 1024ULL)
                             ? (free_bytes - 32ULL * 1024ULL * 1024ULL)
                             : free_bytes;
    target = std::min(cfg_.max_cap_bytes, driver_safe);
  }

  // Align down to 2 MiB boundary for TLB efficiency.
  constexpr size_t kTwoMb = 2ULL * 1024ULL * 1024ULL;
  target = (target / kTwoMb) * kTwoMb;
  if (target < 16ULL * 1024ULL * 1024ULL) {
    throw std::runtime_error("Insufficient available VRAM (" +
                             std::to_string(free_bytes / (1024 * 1024)) +
                             " MB free) to initialize VramArena");
  }

  void* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, target);
  // Graceful step-down by 32 MiB increments if fragmented driver pages block exact contiguous slab.
  while (err == cudaErrorMemoryAllocation && target > 64ULL * 1024ULL * 1024ULL) {
    cudaGetLastError();
    target -= 32ULL * 1024ULL * 1024ULL;
    err = cudaMalloc(&ptr, target);
  }
  BD_CUDA_CHECK(err);

  master_slab_ = static_cast<uint8_t*>(ptr);
  capacity_ = target;
  offset_.store(0, std::memory_order_relaxed);
  peak_used_.store(0, std::memory_order_relaxed);
  malloc_calls_.fetch_add(1, std::memory_order_relaxed);
}

void* VramArena::alloc(size_t bytes, size_t alignment) {
  if (master_slab_ == nullptr) {
    ensure_initialized();
  }
  if (bytes == 0) {
    bytes = alignment;
  }

  size_t cur = offset_.load(std::memory_order_relaxed);
  size_t aligned = 0;
  size_t next = 0;
  do {
    aligned = AlignUp(cur, alignment);
    next = aligned + bytes;
    if (next > capacity_) {
      throw std::runtime_error("VramArena capacity exceeded: requested " +
                               std::to_string(bytes / 1024) + " KB at offset " +
                               std::to_string(aligned / (1024 * 1024)) + " MB / " +
                               std::to_string(capacity_ / (1024 * 1024)) + " MB");
    }
  } while (!offset_.compare_exchange_weak(cur, next, std::memory_order_relaxed));

  size_t prev_peak = peak_used_.load(std::memory_order_relaxed);
  while (next > prev_peak &&
         !peak_used_.compare_exchange_weak(prev_peak, next, std::memory_order_relaxed)) {
  }

  return master_slab_ + aligned;
}

void VramArena::rollback(size_t marker) {
  size_t cur = offset_.load(std::memory_order_relaxed);
  if (marker <= cur) {
    offset_.store(marker, std::memory_order_relaxed);
  }
}

void VramArena::reset_stage() noexcept { offset_.store(0, std::memory_order_relaxed); }

void VramArena::purge() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  if (master_slab_ != nullptr) {
    cudaDeviceSynchronize();
    cudaFree(master_slab_);
    master_slab_ = nullptr;
  }
  capacity_ = 0;
  offset_.store(0, std::memory_order_relaxed);
  peak_used_.store(0, std::memory_order_relaxed);
}

// ============================================================================
// PinnedHostArena
// ============================================================================

PinnedHostArena::PinnedHostArena(size_t default_slab_bytes)
    : default_slab_bytes_(default_slab_bytes) {}

PinnedHostArena::~PinnedHostArena() { purge(); }

void* PinnedHostArena::alloc(size_t bytes, size_t alignment, bool write_combined) {
  if (bytes == 0) {
    bytes = alignment;
  }
  std::lock_guard<std::mutex> lock(mutex_);

  for (auto& slab : slabs_) {
    if (slab.write_combined != write_combined) {
      continue;
    }
    size_t aligned = AlignUp(slab.offset, alignment);
    if (aligned + bytes <= slab.capacity) {
      slab.offset = aligned + bytes;
      return slab.ptr + aligned;
    }
  }

  size_t alloc_cap = std::max(default_slab_bytes_, AlignUp(bytes, 4096));
  void* raw = nullptr;
  // Use coherent cudaHostAllocPortable page-locked memory so x86/Zen PCIe snooping guarantees
  // deterministic visibility of host memcpy writes prior to user-mode cudaMemcpyAsync doorbells.
  (void)write_combined;
  unsigned int flags = cudaHostAllocPortable;
  BD_CUDA_CHECK(cudaHostAlloc(&raw, alloc_cap, flags));

  Slab s;
  s.ptr = static_cast<uint8_t*>(raw);
  s.capacity = alloc_cap;
  s.offset = bytes;
  s.write_combined = write_combined;
  slabs_.push_back(s);
  return s.ptr;
}

void PinnedHostArena::reset() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& slab : slabs_) {
    slab.offset = 0;
  }
}

void PinnedHostArena::purge() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& slab : slabs_) {
    if (slab.ptr != nullptr) {
      cudaFreeHost(slab.ptr);
      slab.ptr = nullptr;
    }
  }
  slabs_.clear();
}

size_t PinnedHostArena::total_allocated_bytes() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  size_t total = 0;
  for (const auto& s : slabs_) {
    total += s.capacity;
  }
  return total;
}

size_t PinnedHostArena::used_bytes() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  size_t used = 0;
  for (const auto& s : slabs_) {
    used += s.offset;
  }
  return used;
}

}  // namespace betterdiff::core
