#pragma once

#include "betterdiff/core/arena.hpp"
#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/formats/gguf_parser.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace betterdiff::cuda {

enum class QuantMode : int { AUTO = 0, FP16 = 1, FP8_E4M3 = 2, Q4_K = 3 };

// Optional Low-Rank Adapter (LoRA) descriptor fused on host during weight staging (0 VRAM cost).
struct HostLoraPair {
  const formats::TensorInfo* lora_down = nullptr;  // [rank, in_features]
  const formats::TensorInfo* lora_up = nullptr;    // [out_features, rank]
  float scale = 1.0f;                              // (alpha / rank) * strength
};

// Represents one tensor inside a streamable or resident transformer/UNet block.
struct StreamTensorDesc {
  std::string key;
  formats::WeightDType dtype = formats::WeightDType::F16;
  formats::WeightDType src_dtype = formats::WeightDType::F16;
  std::vector<int64_t> shape;
  const void* mmap_src = nullptr;
  size_t byte_size = 0;
  size_t src_byte_size = 0;
  size_t offset_in_block = 0;  // 256-byte aligned offset inside packed block slab
  float weight_scale = 1.0f;   // Per-tensor dequant multiplier (FP8_E4M3 or NVFP4 weight_scale_2)
  const void* nvfp4_scale_src = nullptr;  // Optional swizzled F8_E4M3 block-16 scales for NVFP4
  int64_t nvfp4_out_rows = 0;
  int64_t nvfp4_in_cols = 0;
  std::vector<HostLoraPair> loras;
  bool has_lora() const noexcept { return !loras.empty(); }
  bool auto_quantized = false;
  size_t bdq_file_offset = 0;
};

struct StreamBlockPack {
  std::string block_name;
  std::vector<StreamTensorDesc> tensors;
  std::unordered_map<std::string, size_t> tensor_lookup;
  size_t total_aligned_bytes = 0;

  // Populated by PingPongStreamer::prepare():
  bool is_resident_vram = false;
  uint8_t* resident_vram_ptr = nullptr;
  uint8_t* pinned_host_ptr = nullptr;  // Non-null if staged in PinnedHostArena
};

// Resolved GPU device pointer view returned when a block is acquired on stream_compute.
class ActiveBlockView {
 public:
  ActiveBlockView() = default;
  ActiveBlockView(const StreamBlockPack* pack, const uint8_t* vram_base)
      : pack_(pack), vram_base_(vram_base) {}

  const void* ptr(const std::string& key) const;
  const StreamTensorDesc* desc(const std::string& key) const;
  bool has(const std::string& key) const;

 private:
  const StreamBlockPack* pack_ = nullptr;
  const uint8_t* vram_base_ = nullptr;
};

// Double-Buffered Asynchronous PCIe Weight Streamer (Slot_A / Slot_B).
// Permanently pins as many blocks in VramArena as fit alongside workspace_reserve_bytes,
// and streams all remaining blocks over PCIe using non-blocking stream_h2d overlapped
// against stream_compute via fine-grained cudaEventRecord + cudaStreamWaitEvent.
class PingPongStreamer {
 public:
  PingPongStreamer(CudaContext& ctx, core::VramArena& vram, core::PinnedHostArena& pinned);
  ~PingPongStreamer();

  PingPongStreamer(const PingPongStreamer&) = delete;
  PingPongStreamer& operator=(const PingPongStreamer&) = delete;

  void clear();

  // Registers a block of tensors to be managed by the streamer.
  size_t add_block(const std::string& name, const std::vector<StreamTensorDesc>& tensors);

  // Plans VRAM residency (with optional on-the-fly Auto-FP8 / Q4_K quantization & .bdq cache)
  // vs double-buffered ping-pong slots and stages weights. Returns bytes remaining in VramArena.
  size_t prepare(size_t workspace_reserve_bytes, bool force_ping_pong = false,
                 QuantMode quant_mode = QuantMode::FP16, const std::string& cache_key = "");

  // Kicks off async prefetch for the first streamed block before block 0 compute starts.
  void prime_first_prefetch();

  // Waits on GPU event for block_idx to be ready in VRAM, immediately triggers async H2D
  // prefetch for the next streamed block on stream_h2d, and returns GPU pointer view.
  ActiveBlockView acquire_block(size_t block_idx);

  // Records compute completion event on stream_compute so Slot_A/Slot_B can be reused safely.
  void release_block(size_t block_idx);

  size_t num_blocks() const noexcept { return blocks_.size(); }
  size_t num_resident_blocks() const noexcept { return resident_count_; }
  size_t num_streamed_blocks() const noexcept { return blocks_.size() - resident_count_; }
  size_t slot_bytes() const noexcept { return max_streamed_block_bytes_; }
  uint64_t total_pcie_streamed_bytes() const noexcept { return total_streamed_bytes_; }

  struct BdqCacheStats {
    size_t file_count = 0;
    uint64_t total_bytes = 0;
  };
  static std::string bdq_cache_dir();
  static BdqCacheStats inspect_bdq_cache();
  static BdqCacheStats clear_bdq_cache();

 private:
  void issue_prefetch_async(size_t block_idx);
  void stage_nvfp4_scales_to_vram(const StreamBlockPack& block, const uint8_t* h_swz_src,
                                   uint8_t* vram_dst, size_t swz_bytes);
  static size_t block_nvfp4_swz_bytes(const StreamBlockPack& block);
  static void stage_block_to_host(StreamBlockPack& block, uint8_t* dst_host,
                                  const uint8_t* bdq_mmap = nullptr,
                                  uint8_t* dst_swz_host = nullptr);
  void close_bdq_mmap() noexcept;
  void start_stage_worker();
  void stop_stage_worker();
  void drain_stage_worker();
  void stage_worker_loop();
  void request_bg_stage(size_t block_idx, int slot);
  void ensure_bounce_staged(size_t block_idx, int slot);

  CudaContext& ctx_;
  core::VramArena& vram_;
  core::PinnedHostArena& pinned_;

  std::vector<StreamBlockPack> blocks_;
  size_t resident_count_ = 0;
  size_t max_streamed_block_bytes_ = 0;

  uint8_t* vram_slots_[2] = {nullptr, nullptr};
  uint8_t* bounce_host_slots_[2] = {nullptr, nullptr};
  cudaEvent_t slot_ready_events_[2] = {nullptr, nullptr};
  cudaEvent_t slot_free_events_[2] = {nullptr, nullptr};
  cudaEvent_t bounce_dma_done_[2] = {nullptr, nullptr};
  int64_t slot_loaded_block_[2] = {-1, -1};
  bool slot_has_inflight_compute_[2] = {false, false};
  uint64_t total_streamed_bytes_ = 0;

  uint8_t* d_nvfp4_swz_tmp_ = nullptr;
  uint8_t* h_nvfp4_swz_tmp_[2] = {nullptr, nullptr};
  size_t max_nvfp4_swz_bytes_ = 0;

  int bdq_fd_ = -1;
  const uint8_t* bdq_base_ = nullptr;
  size_t bdq_len_ = 0;

  std::thread stage_worker_;
  std::mutex stage_mu_;
  std::condition_variable stage_cv_;
  bool stage_stop_ = false;
  int64_t stage_req_block_[2] = {-1, -1};
  bool stage_slot_busy_[2] = {false, false};
  int64_t staged_bounce_block_[2] = {-1, -1};
};

}  // namespace betterdiff::cuda
