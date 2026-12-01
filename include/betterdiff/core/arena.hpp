#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace betterdiff::core {

inline void CheckCudaError(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    std::string msg = std::string("CUDA error at ") + file + ":" + std::to_string(line) + " (" +
                      expr + "): " + cudaGetErrorString(err);
    throw std::runtime_error(msg);
  }
}

#define BD_CUDA_CHECK(expr) ::betterdiff::core::CheckCudaError((expr), #expr, __FILE__, __LINE__)

// Deterministic Single-Slab VRAM Bump/Stage Allocator.
// Performs at most ONE cudaMalloc per active model session and zero cudaMalloc/cudaFree
// inside the generation loop. Calling purge() frees the master slab and restores VRAM
// byte-for-byte to pre-load baseline.
class VramArena {
 public:
  struct Config {
    size_t os_reserve_bytes = 350ULL * 1024ULL * 1024ULL;  // 350 MB desktop compositor reserve
    size_t max_cap_bytes = 0;                              // Optional strict VRAM ceiling (0 = auto)
    int device_id = 0;
  };

  VramArena();
  explicit VramArena(const Config& cfg);
  ~VramArena();

  VramArena(const VramArena&) = delete;
  VramArena& operator=(const VramArena&) = delete;

  void configure(const Config& cfg);
  const Config& config() const noexcept { return cfg_; }

  // Allocates the single master VRAM slab if not currently initialized.
  void ensure_initialized();

  // Sub-allocates aligned GPU memory from the master slab in O(1) time.
  void* alloc(size_t bytes, size_t alignment = 256);

  template <typename T>
  T* alloc_typed(size_t count, size_t alignment = 256) {
    return static_cast<T*>(alloc(count * sizeof(T), alignment));
  }

  // Stage / scratchpad checkpointing (O(1) pointer bump rewind, zero driver calls).
  size_t mark() const noexcept { return offset_.load(std::memory_order_relaxed); }
  void rollback(size_t marker);

  // Wipes 100% of current stage sub-allocations while keeping the master slab resident.
  void reset_stage() noexcept;

  // Synchronizes GPU and calls cudaFree on the single master slab, restoring 0 MB VRAM usage.
  void purge() noexcept;

  bool is_initialized() const noexcept { return master_slab_ != nullptr; }
  void* base_ptr() const noexcept { return master_slab_; }
  size_t capacity_bytes() const noexcept { return capacity_; }
  size_t used_bytes() const noexcept { return offset_.load(std::memory_order_relaxed); }
  size_t available_bytes() const noexcept {
    size_t u = used_bytes();
    return capacity_ > u ? (capacity_ - u) : 0;
  }
  size_t peak_used_bytes() const noexcept { return peak_used_.load(std::memory_order_relaxed); }
  uint64_t malloc_call_count() const noexcept {
    return malloc_calls_.load(std::memory_order_relaxed);
  }

 private:
  Config cfg_{};
  mutable std::mutex mutex_;
  uint8_t* master_slab_ = nullptr;
  size_t capacity_ = 0;
  std::atomic<size_t> offset_{0};
  std::atomic<size_t> peak_used_{0};
  std::atomic<uint64_t> malloc_calls_{0};
};

// Pinned Host RAM Arena using cudaHostAllocPortable (and optional WriteCombined slabs)
// for maximum PCIe Gen3/Gen4/Gen5 DMA transfer bandwidth.
class PinnedHostArena {
 public:
  explicit PinnedHostArena(size_t default_slab_bytes = 256ULL * 1024ULL * 1024ULL);
  ~PinnedHostArena();

  PinnedHostArena(const PinnedHostArena&) = delete;
  PinnedHostArena& operator=(const PinnedHostArena&) = delete;

  // Sub-allocates page-locked host memory.
  void* alloc(size_t bytes, size_t alignment = 64, bool write_combined = false);

  template <typename T>
  T* alloc_typed(size_t count, size_t alignment = 64, bool write_combined = false) {
    return static_cast<T*>(alloc(count * sizeof(T), alignment, write_combined));
  }

  // Resets slab offsets for reuse without releasing page-locked slabs to the OS.
  void reset() noexcept;

  // Releases all cudaHostAlloc slabs back to the OS/CUDA driver (0 bytes retained).
  void purge() noexcept;

  size_t total_allocated_bytes() const noexcept;
  size_t used_bytes() const noexcept;

 private:
  struct Slab {
    uint8_t* ptr = nullptr;
    size_t capacity = 0;
    size_t offset = 0;
    bool write_combined = false;
  };

  size_t default_slab_bytes_;
  mutable std::mutex mutex_;
  std::vector<Slab> slabs_;
};

}  // namespace betterdiff::core
