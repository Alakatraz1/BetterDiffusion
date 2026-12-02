#include "betterdiff/cuda/ping_pong_streamer.cuh"

#include "betterdiff/core/telemetry.hpp"
#include "betterdiff/core/thread_pool.hpp"
#include "betterdiff/cuda/kernels_quant.cuh"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace betterdiff::cuda {

namespace {

inline size_t Align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

size_t QueryAvailableSystemRamBytes() {
#if defined(__linux__)
  std::ifstream meminfo("/proc/meminfo");
  std::string line;
  while (std::getline(meminfo, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      size_t kb = 0;
      iss >> kb;
      return kb * 1024ULL;
    }
  }
#endif
  return 4ULL * 1024ULL * 1024ULL * 1024ULL;
}

// Fuses LoRA delta W' = W + scale * (lora_up @ lora_down) on host CPU threads into dst buffer.
void ApplyHostLoraFusion(const StreamTensorDesc& td, uint8_t* dst) {
  if (!td.has_lora || td.lora.lora_down == nullptr || td.lora.lora_up == nullptr ||
      td.shape.size() < 2) {
    std::memcpy(dst, td.mmap_src, td.byte_size);
    return;
  }

  const int64_t out_features = td.shape[0];
  int64_t in_features = 1;
  for (size_t i = 1; i < td.shape.size(); ++i) {
    in_features *= td.shape[i];
  }
  const auto& down = *td.lora.lora_down;
  const auto& up = *td.lora.lora_up;
  if (down.shape.size() < 2 || up.shape.size() < 2) {
    std::memcpy(dst, td.mmap_src, td.byte_size);
    return;
  }
  const int64_t rank = down.shape[0];
  if (up.shape[0] != out_features || up.shape[1] != rank || down.shape[1] != in_features) {
    std::memcpy(dst, td.mmap_src, td.byte_size);
    return;
  }

  std::vector<float> down_f32(static_cast<size_t>(rank * in_features));
  std::vector<float> up_f32(static_cast<size_t>(out_features * rank));
  const size_t down_row_bytes = down.byte_size / static_cast<size_t>(rank);
  const size_t up_row_bytes = up.byte_size / static_cast<size_t>(out_features);
  for (int64_t r = 0; r < rank; ++r) {
    DequantizeRowCpu(static_cast<const uint8_t*>(down.data) + r * down_row_bytes, down.dtype,
                     down_f32.data() + r * in_features, in_features);
  }
  for (int64_t o = 0; o < out_features; ++o) {
    DequantizeRowCpu(static_cast<const uint8_t*>(up.data) + o * up_row_bytes, up.dtype,
                     up_f32.data() + o * rank, rank);
  }

  const size_t row_bytes = td.byte_size / static_cast<size_t>(out_features);
  const float scale = td.lora.scale;

  core::ThreadPool::global().parallel_for(
      0, static_cast<size_t>(out_features), [&](size_t r0, size_t r1) {
        std::vector<float> row_f32(static_cast<size_t>(in_features));
        for (size_t o = r0; o < r1; ++o) {
          const uint8_t* row_src = static_cast<const uint8_t*>(td.mmap_src) + o * row_bytes;
          uint8_t* row_dst = dst + o * row_bytes;
          DequantizeRowCpu(row_src, td.dtype, row_f32.data(), in_features);

          const float* up_row = up_f32.data() + o * static_cast<size_t>(rank);
          for (int64_t r = 0; r < rank; ++r) {
            const float u = up_row[r] * scale;
            const float* d_row = down_f32.data() + r * in_features;
            for (int64_t k = 0; k < in_features; ++k) {
              row_f32[static_cast<size_t>(k)] += u * d_row[k];
            }
          }

          switch (td.dtype) {
            case formats::WeightDType::F32:
              std::memcpy(row_dst, row_f32.data(), static_cast<size_t>(in_features) * 4);
              break;
            case formats::WeightDType::F16: {
              auto* h_dst = reinterpret_cast<uint16_t*>(row_dst);
              for (int64_t k = 0; k < in_features; ++k) {
                h_dst[k] = FloatToFp16Bits(row_f32[static_cast<size_t>(k)]);
              }
              break;
            }
            case formats::WeightDType::Q8_0:
              QuantizeRowQ8_0(row_f32.data(), reinterpret_cast<BlockQ8_0*>(row_dst), in_features);
              break;
            case formats::WeightDType::Q4_K:
              QuantizeRowQ4_K(row_f32.data(), reinterpret_cast<BlockQ4_K*>(row_dst), in_features);
              break;
            case formats::WeightDType::Q5_K:
              QuantizeRowQ5_K(row_f32.data(), reinterpret_cast<BlockQ5_K*>(row_dst), in_features);
              break;
            case formats::WeightDType::Q6_K:
              QuantizeRowQ6_K(row_f32.data(), reinterpret_cast<BlockQ6_K*>(row_dst), in_features);
              break;
            case formats::WeightDType::FP8_E4M3:
              QuantizeRowFp8E4M3(row_f32.data(), row_dst, in_features);
              break;
            default:
              std::memcpy(row_dst, row_src, row_bytes);
              break;
          }
        }
      });
}

}  // namespace

const void* ActiveBlockView::ptr(const std::string& key) const {
  if (pack_ == nullptr || vram_base_ == nullptr) {
    return nullptr;
  }
  auto it = pack_->tensor_lookup.find(key);
  if (it == pack_->tensor_lookup.end()) {
    return nullptr;
  }
  return vram_base_ + pack_->tensors[it->second].offset_in_block;
}

const StreamTensorDesc* ActiveBlockView::desc(const std::string& key) const {
  if (pack_ == nullptr) {
    return nullptr;
  }
  auto it = pack_->tensor_lookup.find(key);
  if (it == pack_->tensor_lookup.end()) {
    return nullptr;
  }
  return &pack_->tensors[it->second];
}

bool ActiveBlockView::has(const std::string& key) const { return desc(key) != nullptr; }

PingPongStreamer::PingPongStreamer(CudaContext& ctx, core::VramArena& vram,
                                   core::PinnedHostArena& pinned)
    : ctx_(ctx), vram_(vram), pinned_(pinned) {
  ctx_.init();
  for (int i = 0; i < 2; ++i) {
    BD_CUDA_CHECK(cudaEventCreateWithFlags(&slot_ready_events_[i], cudaEventDisableTiming));
    BD_CUDA_CHECK(cudaEventCreateWithFlags(&slot_free_events_[i], cudaEventDisableTiming));
  }
}

PingPongStreamer::~PingPongStreamer() {
  for (int i = 0; i < 2; ++i) {
    if (slot_ready_events_[i] != nullptr) {
      cudaEventDestroy(slot_ready_events_[i]);
      slot_ready_events_[i] = nullptr;
    }
    if (slot_free_events_[i] != nullptr) {
      cudaEventDestroy(slot_free_events_[i]);
      slot_free_events_[i] = nullptr;
    }
  }
}

void PingPongStreamer::clear() {
  blocks_.clear();
  resident_count_ = 0;
  max_streamed_block_bytes_ = 0;
  vram_slots_[0] = nullptr;
  vram_slots_[1] = nullptr;
  bounce_host_slots_[0] = nullptr;
  bounce_host_slots_[1] = nullptr;
  slot_loaded_block_[0] = -1;
  slot_loaded_block_[1] = -1;
  slot_has_inflight_compute_[0] = false;
  slot_has_inflight_compute_[1] = false;
  total_streamed_bytes_ = 0;
}

size_t PingPongStreamer::add_block(const std::string& name,
                                   const std::vector<StreamTensorDesc>& tensors) {
  StreamBlockPack pack;
  pack.block_name = name;
  pack.tensors = tensors;

  size_t running_off = 0;
  for (size_t i = 0; i < pack.tensors.size(); ++i) {
    running_off = Align256(running_off);
    pack.tensors[i].offset_in_block = running_off;
    pack.tensor_lookup[pack.tensors[i].key] = i;
    running_off += pack.tensors[i].byte_size;
  }
  pack.total_aligned_bytes = std::max<size_t>(256, Align256(running_off));
  blocks_.push_back(std::move(pack));
  return blocks_.size() - 1;
}

void PingPongStreamer::stage_block_to_host(StreamBlockPack& block, uint8_t* dst_host) {
  for (const auto& td : block.tensors) {
    if (td.mmap_src == nullptr || td.byte_size == 0) {
      continue;
    }
    if (td.has_lora) {
      ApplyHostLoraFusion(td, dst_host + td.offset_in_block);
    } else {
      std::memcpy(dst_host + td.offset_in_block, td.mmap_src, td.byte_size);
    }
  }
}

size_t PingPongStreamer::prepare(size_t workspace_reserve_bytes, bool force_ping_pong) {
  vram_.ensure_initialized();
  if (blocks_.empty()) {
    return vram_.available_bytes();
  }

  size_t total_all_blocks = 0;
  size_t max_any_block = 0;
  for (const auto& b : blocks_) {
    total_all_blocks += Align256(b.total_aligned_bytes);
    max_any_block = std::max(max_any_block, b.total_aligned_bytes);
  }

  const size_t avail_vram = vram_.available_bytes();
  if (avail_vram < workspace_reserve_bytes + 2 * max_any_block &&
      avail_vram < workspace_reserve_bytes + total_all_blocks) {
    throw std::runtime_error(
        "VramArena budget too small for workspace (" +
        std::to_string(workspace_reserve_bytes / (1024 * 1024)) + " MB) + ping-pong slots (" +
        std::to_string((2 * max_any_block) / (1024 * 1024)) + " MB) in " +
        std::to_string(avail_vram / (1024 * 1024)) + " MB available VRAM");
  }

  // Determine how many blocks can be pinned permanently in VRAM.
  if (!force_ping_pong && total_all_blocks + workspace_reserve_bytes <= avail_vram) {
    resident_count_ = blocks_.size();
  } else {
    // Reserve workspace + 2 ping-pong slots first, then fill remaining VRAM with resident blocks.
    const size_t budget_for_resident =
        (avail_vram > workspace_reserve_bytes + 2 * max_any_block)
            ? (avail_vram - workspace_reserve_bytes - 2 * max_any_block)
            : 0;
    size_t accum = 0;
    resident_count_ = 0;
    for (size_t i = 0; i < blocks_.size(); ++i) {
      if (force_ping_pong && blocks_.size() >= 2 && i + 2 >= blocks_.size()) {
        // Keep at least 2 blocks streamed when force_ping_pong is requested by tests.
        break;
      }
      if (accum + blocks_[i].total_aligned_bytes <= budget_for_resident) {
        accum += blocks_[i].total_aligned_bytes;
        ++resident_count_;
      } else {
        break;
      }
    }
  }

  // Upload permanently resident blocks once using reusable pinned staging buffer.
  if (resident_count_ > 0) {
    size_t max_res_bytes = 0;
    for (size_t i = 0; i < resident_count_; ++i) {
      max_res_bytes = std::max(max_res_bytes, blocks_[i].total_aligned_bytes);
    }
    auto* staging = static_cast<uint8_t*>(pinned_.alloc(max_res_bytes, 256, true));
    for (size_t i = 0; i < resident_count_; ++i) {
      auto& blk = blocks_[i];
      blk.is_resident_vram = true;
      blk.resident_vram_ptr = static_cast<uint8_t*>(vram_.alloc(blk.total_aligned_bytes, 256));
      stage_block_to_host(blk, staging);
      BD_CUDA_CHECK(cudaMemcpyAsync(blk.resident_vram_ptr, staging, blk.total_aligned_bytes,
                                    cudaMemcpyHostToDevice, ctx_.stream_h2d()));
      BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_h2d()));
      core::TelemetryMonitor::instance().record_pcie_transfer(blk.total_aligned_bytes);
    }
  }

  // Configure double-buffered Ping-Pong slots for remaining streamed blocks.
  max_streamed_block_bytes_ = 0;
  for (size_t i = resident_count_; i < blocks_.size(); ++i) {
    max_streamed_block_bytes_ = std::max(max_streamed_block_bytes_, blocks_[i].total_aligned_bytes);
  }

  if (resident_count_ < blocks_.size()) {
    vram_slots_[0] = static_cast<uint8_t*>(vram_.alloc(max_streamed_block_bytes_, 256));
    vram_slots_[1] = static_cast<uint8_t*>(vram_.alloc(max_streamed_block_bytes_, 256));

    // Stage streamed blocks into PinnedHostArena up to 65% of available system RAM; any excess
    // streams directly from mmap via pinned bounce buffers so system RAM never swaps.
    const size_t host_pin_limit = (QueryAvailableSystemRamBytes() * 65ULL) / 100ULL;
    size_t pinned_accum = 0;
    bool need_bounce = false;

    for (size_t i = resident_count_; i < blocks_.size(); ++i) {
      auto& blk = blocks_[i];
      blk.is_resident_vram = false;
      if (pinned_accum + blk.total_aligned_bytes <= host_pin_limit) {
        blk.pinned_host_ptr =
            static_cast<uint8_t*>(pinned_.alloc(blk.total_aligned_bytes, 256, true));
        stage_block_to_host(blk, blk.pinned_host_ptr);
        pinned_accum += blk.total_aligned_bytes;
      } else {
        blk.pinned_host_ptr = nullptr;
        need_bounce = true;
      }
    }

    if (need_bounce) {
      bounce_host_slots_[0] =
          static_cast<uint8_t*>(pinned_.alloc(max_streamed_block_bytes_, 256, true));
      bounce_host_slots_[1] =
          static_cast<uint8_t*>(pinned_.alloc(max_streamed_block_bytes_, 256, true));
    }
  }

  slot_loaded_block_[0] = -1;
  slot_loaded_block_[1] = -1;
  slot_has_inflight_compute_[0] = false;
  slot_has_inflight_compute_[1] = false;
  return vram_.available_bytes();
}

void PingPongStreamer::prime_first_prefetch() {
  if (resident_count_ < blocks_.size()) {
    issue_prefetch_async(resident_count_);
    if (resident_count_ + 1 < blocks_.size()) {
      issue_prefetch_async(resident_count_ + 1);
    }
  }
}

void PingPongStreamer::issue_prefetch_async(size_t block_idx) {
  if (block_idx < resident_count_ || block_idx >= blocks_.size()) {
    return;
  }
  const size_t stream_ord = block_idx - resident_count_;
  const int slot = static_cast<int>(stream_ord & 1ULL);
  if (slot_loaded_block_[slot] == static_cast<int64_t>(block_idx)) {
    return;
  }

  if (slot_has_inflight_compute_[slot]) {
    // Wait on GPU H2D stream until compute stream finishes reading previous occupant of this slot.
    BD_CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream_h2d(), slot_free_events_[slot], 0));
    slot_has_inflight_compute_[slot] = false;
  }

  auto& blk = blocks_[block_idx];
  const uint8_t* src_host = blk.pinned_host_ptr;
  if (src_host == nullptr) {
    // Wait for prior H2D bounce use before refilling host bounce slot from mmap.
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_h2d()));
    stage_block_to_host(blk, bounce_host_slots_[slot]);
    src_host = bounce_host_slots_[slot];
  }

  BD_CUDA_CHECK(cudaMemcpyAsync(vram_slots_[slot], src_host, blk.total_aligned_bytes,
                                cudaMemcpyHostToDevice, ctx_.stream_h2d()));
  BD_CUDA_CHECK(cudaEventRecord(slot_ready_events_[slot], ctx_.stream_h2d()));

  slot_loaded_block_[slot] = static_cast<int64_t>(block_idx);
  total_streamed_bytes_ += blk.total_aligned_bytes;
  core::TelemetryMonitor::instance().record_pcie_transfer(blk.total_aligned_bytes);
}

ActiveBlockView PingPongStreamer::acquire_block(size_t block_idx) {
  if (block_idx >= blocks_.size()) {
    throw std::out_of_range("PingPongStreamer::acquire_block index out of range");
  }

  auto& blk = blocks_[block_idx];
  if (blk.is_resident_vram) {
    if (block_idx == 0 && resident_count_ < blocks_.size()) {
      prime_first_prefetch();
    }
    return ActiveBlockView(&blk, blk.resident_vram_ptr);
  }

  const size_t stream_ord = block_idx - resident_count_;
  const int slot = static_cast<int>(stream_ord & 1ULL);

  if (slot_loaded_block_[slot] != static_cast<int64_t>(block_idx)) {
    issue_prefetch_async(block_idx);
  }

  // Fine-grained GPU-side stream wait (zero CPU stall!).
  BD_CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream_compute(), slot_ready_events_[slot], 0));

  // Immediately overlap H2D transfer of block_idx + 1 into the opposite ping-pong slot!
  if (block_idx + 1 < blocks_.size()) {
    issue_prefetch_async(block_idx + 1);
  }

  return ActiveBlockView(&blk, vram_slots_[slot]);
}

void PingPongStreamer::release_block(size_t block_idx) {
  if (block_idx < resident_count_ || block_idx >= blocks_.size()) {
    return;
  }
  const size_t stream_ord = block_idx - resident_count_;
  const int slot = static_cast<int>(stream_ord & 1ULL);
  BD_CUDA_CHECK(cudaEventRecord(slot_free_events_[slot], ctx_.stream_compute()));
  slot_has_inflight_compute_[slot] = true;
  slot_loaded_block_[slot] = -1;
}

}  // namespace betterdiff::cuda
