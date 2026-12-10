#include "betterdiff/cuda/ping_pong_streamer.cuh"

#include "betterdiff/core/telemetry.hpp"
#include "betterdiff/core/thread_pool.hpp"
#include "betterdiff/cuda/kernels_quant.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <thread>

#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace betterdiff::cuda {

namespace {

inline size_t Align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

uint64_t Fnv1a64(const std::string& s) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

#pragma pack(push, 1)
struct BdqHeader {
  char magic[4];       // "BDQ1"
  uint32_t mode;       // 2=FP8_E4M3, 3=Q4_K
  uint64_t n_tensors;  // Total StreamTensorDesc count across all blocks
};
struct BdqTensorRec {
  uint32_t dtype;
  float weight_scale;
  uint64_t byte_size;
  uint64_t file_offset;
};
#pragma pack(pop)

// Computes per-tensor max_abs across [out_features, in_features] F16/BF16 weights in parallel.
float ComputeMaxAbsCpu(const void* src, formats::WeightDType dtype, int64_t numel) {
  const auto n_thr = std::max<size_t>(1, std::thread::hardware_concurrency());
  std::vector<float> partial(n_thr, 0.0f);
  const size_t chunk = (static_cast<size_t>(numel) + n_thr - 1) / n_thr;
  core::ThreadPool::global().parallel_for(0, n_thr, [&](size_t t0, size_t t1) {
    for (size_t t = t0; t < t1; ++t) {
      const size_t beg = t * chunk;
      const size_t end = std::min(static_cast<size_t>(numel), beg + chunk);
      float mx = 0.0f;
      if (dtype == formats::WeightDType::F16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = beg; i < end; ++i) mx = std::max(mx, std::fabs(Fp16BitsToFloat(p[i])));
      } else if (dtype == formats::WeightDType::BF16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = beg; i < end; ++i) {
          uint32_t bits = static_cast<uint32_t>(p[i]) << 16;
          float f = 0.0f;
          std::memcpy(&f, &bits, 4);
          mx = std::max(mx, std::fabs(f));
        }
      }
      partial[t] = mx;
    }
  });
  float mx = 0.0f;
  for (float v : partial) mx = std::max(mx, v);
  return mx;
}

void QuantizeSrcTensorToHost(const StreamTensorDesc& td, uint8_t* dst) {
  const int64_t out_features = td.shape.empty() ? 1 : td.shape[0];
  int64_t in_features = 1;
  for (size_t i = 1; i < td.shape.size(); ++i) in_features *= td.shape[i];
  const size_t src_row_bytes = td.src_byte_size / static_cast<size_t>(out_features);
  const size_t dst_row_bytes = td.byte_size / static_cast<size_t>(out_features);

  core::ThreadPool::global().parallel_for(
      0, static_cast<size_t>(out_features), [&](size_t r0, size_t r1) {
        std::vector<float> row_f32(static_cast<size_t>(in_features));
        for (size_t o = r0; o < r1; ++o) {
          const uint8_t* row_src = static_cast<const uint8_t*>(td.mmap_src) + o * src_row_bytes;
          uint8_t* row_dst = dst + o * dst_row_bytes;
          DequantizeRowCpu(row_src, td.src_dtype, row_f32.data(), in_features);
          if (td.dtype == formats::WeightDType::FP8_E4M3) {
            const float inv_sc = (td.weight_scale != 0.0f) ? (1.0f / td.weight_scale) : 1.0f;
            for (int64_t k = 0; k < in_features; ++k) row_dst[k] = FloatToFp8E4M3(row_f32[k] * inv_sc);
          } else if (td.dtype == formats::WeightDType::Q4_K) {
            QuantizeRowQ4_K(row_f32.data(), reinterpret_cast<BlockQ4_K*>(row_dst), in_features);
          }
        }
      });
}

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

// Fuses 1+ LoRAs: W' = W + sum_i scale_i * (lora_up_i @ lora_down_i) on CPU threads (0 VRAM cost).
void ApplyHostLoraFusion(const StreamTensorDesc& td, uint8_t* dst) {
  if (!td.has_lora() || td.shape.size() < 2) {
    if (td.auto_quantized) {
      QuantizeSrcTensorToHost(td, dst);
    } else {
      std::memcpy(dst, td.mmap_src, td.byte_size);
    }
    return;
  }

  const int64_t out_features = td.shape[0];
  int64_t in_features = 1;
  for (size_t i = 1; i < td.shape.size(); ++i) {
    in_features *= td.shape[i];
  }

  struct PreloadedLora {
    std::vector<float> down_f32;
    std::vector<float> up_f32;
    int64_t rank = 0;
    float scale = 1.0f;
  };
  std::vector<PreloadedLora> valid_loras;
  for (const auto& lp : td.loras) {
    if (lp.lora_down == nullptr || lp.lora_up == nullptr) continue;
    const auto& down = *lp.lora_down;
    const auto& up = *lp.lora_up;
    if (down.shape.size() < 2 || up.shape.size() < 2) continue;
    const int64_t rank = down.shape[0];
    if (up.shape[0] != out_features || up.shape[1] != rank || down.shape[1] != in_features) continue;

    PreloadedLora pl;
    pl.rank = rank;
    pl.scale = lp.scale;
    pl.down_f32.resize(static_cast<size_t>(rank * in_features));
    pl.up_f32.resize(static_cast<size_t>(out_features * rank));
    const size_t down_row_bytes = down.byte_size / static_cast<size_t>(rank);
    const size_t up_row_bytes = up.byte_size / static_cast<size_t>(out_features);
    for (int64_t r = 0; r < rank; ++r) {
      DequantizeRowCpu(static_cast<const uint8_t*>(down.data) + r * down_row_bytes, down.dtype,
                       pl.down_f32.data() + r * in_features, in_features);
    }
    for (int64_t o = 0; o < out_features; ++o) {
      DequantizeRowCpu(static_cast<const uint8_t*>(up.data) + o * up_row_bytes, up.dtype,
                       pl.up_f32.data() + o * rank, rank);
    }
    valid_loras.push_back(std::move(pl));
  }

  if (valid_loras.empty()) {
    if (td.auto_quantized) {
      QuantizeSrcTensorToHost(td, dst);
    } else {
      std::memcpy(dst, td.mmap_src, td.byte_size);
    }
    return;
  }

  const size_t src_row_bytes = td.src_byte_size / static_cast<size_t>(out_features);
  const size_t dst_row_bytes = td.byte_size / static_cast<size_t>(out_features);
  const float base_scale = (td.src_dtype == formats::WeightDType::FP8_E4M3) ? td.weight_scale : 1.0f;

  core::ThreadPool::global().parallel_for(
      0, static_cast<size_t>(out_features), [&](size_t r0, size_t r1) {
        std::vector<float> row_f32(static_cast<size_t>(in_features));
        for (size_t o = r0; o < r1; ++o) {
          const uint8_t* row_src = static_cast<const uint8_t*>(td.mmap_src) + o * src_row_bytes;
          uint8_t* row_dst = dst + o * dst_row_bytes;
          DequantizeRowCpu(row_src, td.src_dtype, row_f32.data(), in_features);
          if (base_scale != 1.0f) {
            for (int64_t k = 0; k < in_features; ++k) row_f32[k] *= base_scale;
          }

          for (const auto& pl : valid_loras) {
            const float* up_row = pl.up_f32.data() + o * static_cast<size_t>(pl.rank);
            for (int64_t r = 0; r < pl.rank; ++r) {
              const float u = up_row[r] * pl.scale;
              const float* d_row = pl.down_f32.data() + r * in_features;
              for (int64_t k = 0; k < in_features; ++k) {
                row_f32[static_cast<size_t>(k)] += u * d_row[k];
              }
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
            case formats::WeightDType::FP8_E4M3: {
              const float inv_sc = (td.weight_scale != 0.0f) ? (1.0f / td.weight_scale) : 1.0f;
              for (int64_t k = 0; k < in_features; ++k) {
                row_dst[k] = FloatToFp8E4M3(row_f32[k] * inv_sc);
              }
              break;
            }
            default:
              std::memcpy(row_dst, row_src, dst_row_bytes);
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
    BD_CUDA_CHECK(cudaEventCreateWithFlags(&bounce_dma_done_[i], cudaEventDisableTiming));
  }
}

PingPongStreamer::~PingPongStreamer() {
  stop_stage_worker();
  close_bdq_mmap();
  for (int i = 0; i < 2; ++i) {
    if (slot_ready_events_[i] != nullptr) {
      cudaEventDestroy(slot_ready_events_[i]);
      slot_ready_events_[i] = nullptr;
    }
    if (slot_free_events_[i] != nullptr) {
      cudaEventDestroy(slot_free_events_[i]);
      slot_free_events_[i] = nullptr;
    }
    if (bounce_dma_done_[i] != nullptr) {
      cudaEventDestroy(bounce_dma_done_[i]);
      bounce_dma_done_[i] = nullptr;
    }
  }
}

void PingPongStreamer::close_bdq_mmap() noexcept {
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
  if (bdq_base_ != nullptr && bdq_len_ > 0) {
    munmap(const_cast<uint8_t*>(bdq_base_), bdq_len_);
  }
  if (bdq_fd_ >= 0) {
    close(bdq_fd_);
  }
#endif
  bdq_fd_ = -1;
  bdq_base_ = nullptr;
  bdq_len_ = 0;
}

void PingPongStreamer::start_stage_worker() {
  if (!stage_worker_.joinable()) {
    stage_stop_ = false;
    stage_worker_ = std::thread(&PingPongStreamer::stage_worker_loop, this);
  }
}

void PingPongStreamer::stop_stage_worker() {
  if (stage_worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(stage_mu_);
      stage_stop_ = true;
      stage_req_block_[0] = -1;
      stage_req_block_[1] = -1;
    }
    stage_cv_.notify_all();
    stage_worker_.join();
  }
}

void PingPongStreamer::drain_stage_worker() {
  std::unique_lock<std::mutex> lk(stage_mu_);
  stage_req_block_[0] = -1;
  stage_req_block_[1] = -1;
  stage_cv_.wait(lk, [this] { return !stage_slot_busy_[0] && !stage_slot_busy_[1]; });
  staged_bounce_block_[0] = -1;
  staged_bounce_block_[1] = -1;
}

void PingPongStreamer::stage_worker_loop() {
  for (;;) {
    int slot = -1;
    size_t bidx = 0;
    {
      std::unique_lock<std::mutex> lk(stage_mu_);
      stage_cv_.wait(lk, [this] {
        return stage_stop_ || stage_req_block_[0] >= 0 || stage_req_block_[1] >= 0;
      });
      if (stage_stop_) return;
      slot = (stage_req_block_[0] >= 0) ? 0 : 1;
      bidx = static_cast<size_t>(stage_req_block_[slot]);
      stage_req_block_[slot] = -1;
      stage_slot_busy_[slot] = true;
    }

    if (bidx < blocks_.size() && bounce_host_slots_[slot] != nullptr) {
      BD_CUDA_CHECK(cudaEventSynchronize(bounce_dma_done_[slot]));
      stage_block_to_host(blocks_[bidx], bounce_host_slots_[slot], bdq_base_,
                          h_nvfp4_swz_tmp_[slot]);
    }

    {
      std::lock_guard<std::mutex> lk(stage_mu_);
      if (bidx < blocks_.size()) {
        staged_bounce_block_[slot] = static_cast<int64_t>(bidx);
      }
      stage_slot_busy_[slot] = false;
    }
    stage_cv_.notify_all();
  }
}

void PingPongStreamer::request_bg_stage(size_t block_idx, int slot) {
  if (block_idx >= blocks_.size() || blocks_[block_idx].pinned_host_ptr != nullptr ||
      bounce_host_slots_[slot] == nullptr) {
    return;
  }
  start_stage_worker();
  {
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (staged_bounce_block_[slot] == static_cast<int64_t>(block_idx) && !stage_slot_busy_[slot]) {
      return;
    }
    stage_req_block_[slot] = static_cast<int64_t>(block_idx);
  }
  stage_cv_.notify_one();
}

void PingPongStreamer::ensure_bounce_staged(size_t block_idx, int slot) {
  {
    std::unique_lock<std::mutex> lk(stage_mu_);
    // Cancel pending request on this slot if it is for a different block.
    if (stage_req_block_[slot] >= 0 &&
        stage_req_block_[slot] != static_cast<int64_t>(block_idx)) {
      stage_req_block_[slot] = -1;
    }
    stage_cv_.wait(lk, [this, slot] {
      return !stage_slot_busy_[slot] && stage_req_block_[slot] < 0;
    });
    if (staged_bounce_block_[slot] == static_cast<int64_t>(block_idx)) {
      return;
    }
  }
  BD_CUDA_CHECK(cudaEventSynchronize(bounce_dma_done_[slot]));
  stage_block_to_host(blocks_[block_idx], bounce_host_slots_[slot], bdq_base_,
                      h_nvfp4_swz_tmp_[slot]);
  std::lock_guard<std::mutex> lk(stage_mu_);
  staged_bounce_block_[slot] = static_cast<int64_t>(block_idx);
}

void PingPongStreamer::clear() {
  drain_stage_worker();
  close_bdq_mmap();
  blocks_.clear();
  resident_count_ = 0;
  max_streamed_block_bytes_ = 0;
  vram_slots_[0] = nullptr;
  vram_slots_[1] = nullptr;
  bounce_host_slots_[0] = nullptr;
  bounce_host_slots_[1] = nullptr;
  d_nvfp4_swz_tmp_ = nullptr;
  h_nvfp4_swz_tmp_[0] = nullptr;
  h_nvfp4_swz_tmp_[1] = nullptr;
  max_nvfp4_swz_bytes_ = 0;
  slot_loaded_block_[0] = -1;
  slot_loaded_block_[1] = -1;
  staged_bounce_block_[0] = -1;
  staged_bounce_block_[1] = -1;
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
    pack.tensors[i].src_dtype = pack.tensors[i].dtype;
    pack.tensors[i].src_byte_size = pack.tensors[i].byte_size;
    running_off = Align256(running_off);
    pack.tensors[i].offset_in_block = running_off;
    pack.tensor_lookup[pack.tensors[i].key] = i;
    running_off += pack.tensors[i].byte_size;
  }
  pack.total_aligned_bytes = std::max<size_t>(256, Align256(running_off));
  blocks_.push_back(std::move(pack));
  return blocks_.size() - 1;
}

size_t PingPongStreamer::block_nvfp4_swz_bytes(const StreamBlockPack& block) {
  size_t total = 0;
  for (const auto& td : block.tensors) {
    if (td.dtype == formats::WeightDType::NVFP4 && td.nvfp4_scale_src != nullptr &&
        td.nvfp4_out_rows > 0 && td.nvfp4_in_cols >= 16) {
      const int64_t rb = (td.nvfp4_out_rows + 127) / 128;
      const int64_t n_cb4 = ((td.nvfp4_in_cols >> 4) + 3) / 4;
      total += Align256(static_cast<size_t>(rb) * static_cast<size_t>(n_cb4) * 512ULL);
    }
  }
  return total;
}

void PingPongStreamer::stage_nvfp4_scales_to_vram(const StreamBlockPack& block,
                                                   const uint8_t* h_swz_src, uint8_t* vram_dst,
                                                   size_t swz_bytes) {
  if (swz_bytes == 0 || h_swz_src == nullptr || d_nvfp4_swz_tmp_ == nullptr) return;
  BD_CUDA_CHECK(cudaMemcpyAsync(d_nvfp4_swz_tmp_, h_swz_src, swz_bytes, cudaMemcpyHostToDevice,
                                ctx_.stream_h2d()));
  size_t off = 0;
  for (const auto& td : block.tensors) {
    if (td.dtype == formats::WeightDType::NVFP4 && td.nvfp4_scale_src != nullptr &&
        td.nvfp4_out_rows > 0 && td.nvfp4_in_cols >= 16) {
      const size_t q_bytes =
          static_cast<size_t>(td.nvfp4_out_rows) * static_cast<size_t>(td.nvfp4_in_cols >> 1);
      const int64_t num_cb = td.nvfp4_in_cols >> 4;
      const int64_t rb = (td.nvfp4_out_rows + 127) / 128;
      const int64_t n_cb4 = (num_cb + 3) / 4;
      const size_t sb = Align256(static_cast<size_t>(rb) * static_cast<size_t>(n_cb4) * 512ULL);
      launch_unswizzle_nvfp4_scales_gpu(d_nvfp4_swz_tmp_ + off,
                                        vram_dst + td.offset_in_block + q_bytes,
                                        td.nvfp4_out_rows, num_cb, ctx_.stream_h2d());
      off += sb;
    }
  }
}

void PingPongStreamer::stage_block_to_host(StreamBlockPack& block, uint8_t* dst_host,
                                           const uint8_t* bdq_mmap, uint8_t* dst_swz_host) {
  size_t swz_off = 0;
  for (const auto& td : block.tensors) {
    if (td.byte_size == 0) {
      continue;
    }
    if (td.dtype == formats::WeightDType::NVFP4 && td.nvfp4_scale_src != nullptr) {
      const size_t q_bytes =
          static_cast<size_t>(td.nvfp4_out_rows) * static_cast<size_t>(td.nvfp4_in_cols >> 1);
      std::memcpy(dst_host + td.offset_in_block, td.mmap_src, q_bytes);
      if (dst_swz_host != nullptr && td.nvfp4_out_rows > 0 && td.nvfp4_in_cols >= 16) {
        const int64_t rb = (td.nvfp4_out_rows + 127) / 128;
        const int64_t n_cb4 = ((td.nvfp4_in_cols >> 4) + 3) / 4;
        const size_t raw_swz = static_cast<size_t>(rb) * static_cast<size_t>(n_cb4) * 512ULL;
        std::memcpy(dst_swz_host + swz_off, td.nvfp4_scale_src, raw_swz);
        swz_off += Align256(raw_swz);
      } else {
        UnswizzleNvfp4BlockScalesCpu(static_cast<const uint8_t*>(td.nvfp4_scale_src),
                                     dst_host + td.offset_in_block + q_bytes, td.nvfp4_out_rows,
                                     td.nvfp4_in_cols >> 4);
      }
    } else if (td.has_lora()) {
      if (td.mmap_src == nullptr) continue;
      ApplyHostLoraFusion(td, dst_host + td.offset_in_block);
    } else if (bdq_mmap != nullptr && td.bdq_file_offset > 0) {
      std::memcpy(dst_host + td.offset_in_block, bdq_mmap + td.bdq_file_offset, td.byte_size);
    } else if (td.auto_quantized) {
      if (td.mmap_src == nullptr) continue;
      QuantizeSrcTensorToHost(td, dst_host + td.offset_in_block);
    } else if (td.mmap_src != nullptr) {
      std::memcpy(dst_host + td.offset_in_block, td.mmap_src, td.byte_size);
    }
  }
}

size_t PingPongStreamer::prepare(size_t workspace_reserve_bytes, bool force_ping_pong,
                                 QuantMode quant_mode, const std::string& cache_key) {
  drain_stage_worker();
  close_bdq_mmap();
  d_nvfp4_swz_tmp_ = nullptr;
  h_nvfp4_swz_tmp_[0] = nullptr;
  h_nvfp4_swz_tmp_[1] = nullptr;
  vram_.ensure_initialized();
  if (blocks_.empty()) {
    return vram_.available_bytes();
  }

  max_nvfp4_swz_bytes_ = 0;
  for (const auto& b : blocks_) {
    max_nvfp4_swz_bytes_ = std::max(max_nvfp4_swz_bytes_, block_nvfp4_swz_bytes(b));
  }

  size_t total_all_blocks = 0;
  for (const auto& b : blocks_) {
    total_all_blocks += Align256(b.total_aligned_bytes);
  }
  const size_t avail_vram = vram_.available_bytes();
  const size_t eff_workspace_reserve = workspace_reserve_bytes + Align256(max_nvfp4_swz_bytes_);

  // Decide target auto-quantization mode (AUTO keeps FP16 when it already fits cleanly,
  // upgrades to near-lossless FP8_E4M3 when FP16 spills VRAM, or Q4_K if FP8 still spills).
  QuantMode eff_q = QuantMode::FP16;
  auto estimate_blocks_bytes = [&](QuantMode qm) -> size_t {
    size_t tot = 0;
    for (const auto& b : blocks_) {
      size_t run = 0;
      for (const auto& td : b.tensors) {
        run = Align256(run);
        size_t sz = td.src_byte_size;
        const bool is_f16_bf16 = (td.src_dtype == formats::WeightDType::F16 ||
                                  td.src_dtype == formats::WeightDType::BF16);
        int64_t out_f = td.shape.empty() ? 0 : td.shape[0];
        int64_t in_f = 1;
        for (size_t i = 1; i < td.shape.size(); ++i) in_f *= td.shape[i];
        int64_t numel = out_f * in_f;
        if (is_f16_bf16 && td.shape.size() >= 2 && out_f >= 128 && numel >= 65536) {
          if (qm == QuantMode::Q4_K && td.shape.size() == 2 && (in_f % 256) == 0) {
            sz = static_cast<size_t>(out_f * (in_f / 256)) * sizeof(BlockQ4_K);
          } else if (qm == QuantMode::FP8_E4M3 || qm == QuantMode::Q4_K) {
            sz = static_cast<size_t>(numel);
          }
        }
        run += sz;
      }
      tot += std::max<size_t>(256, Align256(run));
    }
    return tot;
  };

  if (quant_mode == QuantMode::FP8_E4M3 || quant_mode == QuantMode::Q4_K) {
    eff_q = quant_mode;
  } else if (quant_mode == QuantMode::AUTO && !force_ping_pong &&
             total_all_blocks + workspace_reserve_bytes > avail_vram) {
    const size_t est_fp8 = estimate_blocks_bytes(QuantMode::FP8_E4M3);
    eff_q = (est_fp8 + workspace_reserve_bytes <= avail_vram) ? QuantMode::FP8_E4M3
                                                              : QuantMode::Q4_K;
  }

  // Optional .bdq disk cache lookup (only when quantizing and no LoRA fusion alters weights).
  bool any_lora = false;
  size_t total_tensors = 0;
  for (const auto& b : blocks_) {
    total_tensors += b.tensors.size();
    for (const auto& td : b.tensors) {
      if (td.has_lora()) any_lora = true;
    }
  }

  const char* no_disk = std::getenv("BETTERDIFF_NO_DISK_CACHE");
  const bool disk_cache_enabled = (no_disk == nullptr || std::string(no_disk) != "1");
  std::string bdq_path;
  if (disk_cache_enabled && eff_q != QuantMode::FP16 && !cache_key.empty() && !any_lora &&
      total_all_blocks > 100ULL * 1024ULL * 1024ULL) {
    std::string cache_dir = bdq_cache_dir();
    std::error_code ec;
    fs::create_directories(cache_dir, ec);
    std::ostringstream ss;
    ss << cache_dir << "/" << std::hex << std::setw(16) << std::setfill('0') << Fnv1a64(cache_key)
       << "_m" << static_cast<int>(eff_q) << ".bdq";
    bdq_path = ss.str();
  }

  // Mmap any existing .bdq cache into streamer member state so streamed blocks can also read from it.
  bool bdq_hit = false;
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
  if (!bdq_path.empty() && fs::exists(bdq_path)) {
    int fd = open(bdq_path.c_str(), O_RDONLY);
    if (fd >= 0) {
      struct stat st {};
      BdqHeader hdr{};
      if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) > sizeof(BdqHeader) &&
          pread(fd, &hdr, sizeof(hdr), 0) == sizeof(hdr) &&
          std::memcmp(hdr.magic, "BDQ1", 4) == 0 &&
          hdr.mode == static_cast<uint32_t>(eff_q) && hdr.n_tensors == total_tensors) {
        size_t need_hdr = sizeof(BdqHeader) + total_tensors * sizeof(BdqTensorRec);
        if (static_cast<size_t>(st.st_size) >= need_hdr) {
          void* m = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
          if (m != MAP_FAILED) {
            bdq_fd_ = fd;
            bdq_base_ = static_cast<const uint8_t*>(m);
            bdq_len_ = static_cast<size_t>(st.st_size);
            const auto* recs = reinterpret_cast<const BdqTensorRec*>(bdq_base_ + sizeof(BdqHeader));
            size_t tidx = 0;
            bool ok = true;
            for (auto& b : blocks_) {
              for (auto& td : b.tensors) {
                const auto& r = recs[tidx++];
                if (r.file_offset + r.byte_size > bdq_len_) {
                  ok = false;
                  break;
                }
                td.dtype = static_cast<formats::WeightDType>(r.dtype);
                td.weight_scale = r.weight_scale;
                td.byte_size = r.byte_size;
                td.bdq_file_offset = r.file_offset;
                td.auto_quantized = (td.dtype != td.src_dtype);
              }
              if (!ok) break;
            }
            bdq_hit = ok;
          }
        }
      }
      if (!bdq_hit) {
        close(fd);
        close_bdq_mmap();
      }
    }
  }
#endif

  if (eff_q != QuantMode::FP16 && !bdq_hit) {
    for (auto& b : blocks_) {
      for (auto& td : b.tensors) {
        const bool is_f16_bf16 = (td.src_dtype == formats::WeightDType::F16 ||
                                  td.src_dtype == formats::WeightDType::BF16);
        int64_t out_f = td.shape.empty() ? 0 : td.shape[0];
        int64_t in_f = 1;
        for (size_t i = 1; i < td.shape.size(); ++i) in_f *= td.shape[i];
        int64_t numel = out_f * in_f;
        if (is_f16_bf16 && td.shape.size() >= 2 && out_f >= 128 && numel >= 65536 &&
            td.mmap_src != nullptr) {
          if (eff_q == QuantMode::Q4_K && td.shape.size() == 2 && (in_f % 256) == 0) {
            td.dtype = formats::WeightDType::Q4_K;
            td.weight_scale = 1.0f;
            td.byte_size = static_cast<size_t>(out_f * (in_f / 256)) * sizeof(BlockQ4_K);
            td.auto_quantized = true;
          } else {
            const float mx = ComputeMaxAbsCpu(td.mmap_src, td.src_dtype, numel);
            td.dtype = formats::WeightDType::FP8_E4M3;
            td.weight_scale = (mx > 1e-6f) ? (mx / 400.0f) : 1.0f;
            td.byte_size = static_cast<size_t>(numel);
            td.auto_quantized = true;
          }
        }
      }
    }
  }

  // Recompute block offsets & sizes cleanly after optional quantization.
  total_all_blocks = 0;
  size_t max_any_block = 0;
  for (auto& b : blocks_) {
    size_t running_off = 0;
    for (auto& td : b.tensors) {
      running_off = Align256(running_off);
      td.offset_in_block = running_off;
      running_off += td.byte_size;
    }
    b.total_aligned_bytes = std::max<size_t>(256, Align256(running_off));
    total_all_blocks += b.total_aligned_bytes;
    max_any_block = std::max(max_any_block, b.total_aligned_bytes);
  }

  if (avail_vram < eff_workspace_reserve + 2 * max_any_block &&
      avail_vram < eff_workspace_reserve + total_all_blocks) {
    throw std::runtime_error(
        "VramArena budget too small for workspace (" +
        std::to_string(eff_workspace_reserve / (1024 * 1024)) + " MB) + ping-pong slots (" +
        std::to_string((2 * max_any_block) / (1024 * 1024)) + " MB) in " +
        std::to_string(avail_vram / (1024 * 1024)) + " MB available VRAM");
  }

  // Determine how many blocks can be pinned permanently in VRAM.
  if (!force_ping_pong && total_all_blocks + eff_workspace_reserve <= avail_vram) {
    resident_count_ = blocks_.size();
  } else {
    // Reserve workspace + 2 ping-pong slots first, then fill remaining VRAM with resident blocks.
    const size_t budget_for_resident =
        (avail_vram > eff_workspace_reserve + 2 * max_any_block)
            ? (avail_vram - eff_workspace_reserve - 2 * max_any_block)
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

  if (max_nvfp4_swz_bytes_ > 0) {
    d_nvfp4_swz_tmp_ = static_cast<uint8_t*>(vram_.alloc(Align256(max_nvfp4_swz_bytes_), 256));
    h_nvfp4_swz_tmp_[0] =
        static_cast<uint8_t*>(pinned_.alloc(Align256(max_nvfp4_swz_bytes_), 256, true));
    h_nvfp4_swz_tmp_[1] =
        static_cast<uint8_t*>(pinned_.alloc(Align256(max_nvfp4_swz_bytes_), 256, true));
  }

  // Populate .bdq cache across ALL blocks (both resident and streamed) on cache miss!
  const bool write_bdq = (!bdq_path.empty() && !bdq_hit);
  std::string bdq_tmp = bdq_path + ".tmp";
  std::ofstream bdq_out;
  std::vector<BdqTensorRec> bdq_recs;
  size_t bdq_data_cursor = sizeof(BdqHeader) + total_tensors * sizeof(BdqTensorRec);
  if (write_bdq) {
    bdq_recs.reserve(total_tensors);
    bdq_out.open(bdq_tmp, std::ios::binary | std::ios::trunc);
    if (bdq_out.is_open()) {
      std::vector<char> zeros(bdq_data_cursor, 0);
      bdq_out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
  }

  auto write_bdq_block = [&](const StreamBlockPack& blk, const uint8_t* host_ptr) {
    if (!write_bdq || !bdq_out.is_open()) return;
    for (const auto& td : blk.tensors) {
      BdqTensorRec r{};
      r.dtype = static_cast<uint32_t>(td.dtype);
      r.weight_scale = td.weight_scale;
      r.byte_size = td.byte_size;
      r.file_offset = bdq_data_cursor;
      bdq_recs.push_back(r);
      if (td.byte_size > 0) {
        bdq_out.write(reinterpret_cast<const char*>(host_ptr + td.offset_in_block),
                      static_cast<std::streamsize>(td.byte_size));
        bdq_data_cursor += td.byte_size;
      }
    }
  };

  // Upload permanently resident blocks using double-buffered pinned staging (overlaps CPU prep + PCIe H2D).
  if (resident_count_ > 0) {
    size_t max_res_bytes = 0;
    for (size_t i = 0; i < resident_count_; ++i) {
      max_res_bytes = std::max(max_res_bytes, blocks_[i].total_aligned_bytes);
    }
    uint8_t* res_staging[2] = {
        static_cast<uint8_t*>(pinned_.alloc(max_res_bytes, 256, true)),
        static_cast<uint8_t*>(pinned_.alloc(max_res_bytes, 256, true)),
    };
    for (size_t i = 0; i < resident_count_; ++i) {
      const int rs = static_cast<int>(i & 1ULL);
      if (i >= 2) {
        BD_CUDA_CHECK(cudaEventSynchronize(bounce_dma_done_[rs]));
      }
      auto& blk = blocks_[i];
      blk.is_resident_vram = true;
      blk.resident_vram_ptr = static_cast<uint8_t*>(vram_.alloc(blk.total_aligned_bytes, 256));
      const size_t swz_bytes = block_nvfp4_swz_bytes(blk);
      uint8_t* h_swz = (swz_bytes > 0) ? h_nvfp4_swz_tmp_[rs] : nullptr;
      stage_block_to_host(blk, res_staging[rs], bdq_base_, h_swz);
      BD_CUDA_CHECK(cudaMemcpyAsync(blk.resident_vram_ptr, res_staging[rs], blk.total_aligned_bytes,
                                    cudaMemcpyHostToDevice, ctx_.stream_h2d()));
      if (swz_bytes > 0) {
        stage_nvfp4_scales_to_vram(blk, h_swz, blk.resident_vram_ptr, swz_bytes);
      }
      BD_CUDA_CHECK(cudaEventRecord(bounce_dma_done_[rs], ctx_.stream_h2d()));
      core::TelemetryMonitor::instance().record_pcie_transfer(blk.total_aligned_bytes);
      write_bdq_block(blk, res_staging[rs]);
    }
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_h2d()));
  }

  // Configure double-buffered Ping-Pong slots for remaining streamed blocks.
  max_streamed_block_bytes_ = 0;
  for (size_t i = resident_count_; i < blocks_.size(); ++i) {
    max_streamed_block_bytes_ = std::max(max_streamed_block_bytes_, blocks_[i].total_aligned_bytes);
  }

  if (resident_count_ < blocks_.size()) {
    vram_slots_[0] = static_cast<uint8_t*>(vram_.alloc(max_streamed_block_bytes_, 256));
    vram_slots_[1] = static_cast<uint8_t*>(vram_.alloc(max_streamed_block_bytes_, 256));

    // Stage streamed blocks into PinnedHostArena up to 45% of available system RAM (capped at 4 GB);
    // any excess or pinned alloc failure falls back cleanly to mmap + 2 pinned bounce buffers.
    const size_t host_pin_limit = std::min<size_t>(
        (QueryAvailableSystemRamBytes() * 45ULL) / 100ULL, 4ULL * 1024ULL * 1024ULL * 1024ULL);
    size_t pinned_accum = 0;
    bool need_bounce = false;
    bool host_pin_exhausted = false;
    uint8_t* bdq_scratch = nullptr;

    for (size_t i = resident_count_; i < blocks_.size(); ++i) {
      auto& blk = blocks_[i];
      blk.is_resident_vram = false;
      bool pinned_ok = false;
      if (!host_pin_exhausted && pinned_accum + blk.total_aligned_bytes <= host_pin_limit) {
        try {
          blk.pinned_host_ptr =
              static_cast<uint8_t*>(pinned_.alloc(blk.total_aligned_bytes, 256, true));
          pinned_ok = (blk.pinned_host_ptr != nullptr);
        } catch (const std::exception&) {
          (void)cudaGetLastError();
          blk.pinned_host_ptr = nullptr;
          host_pin_exhausted = true;
        }
      }
      if (pinned_ok) {
        // Unswizzle NVFP4 scales once on CPU for pinned blocks so per-step H2D is pure raw DMA.
        stage_block_to_host(blk, blk.pinned_host_ptr, bdq_base_, nullptr);
        pinned_accum += blk.total_aligned_bytes;
        write_bdq_block(blk, blk.pinned_host_ptr);
      } else {
        blk.pinned_host_ptr = nullptr;
        need_bounce = true;
        if (write_bdq && bdq_out.is_open()) {
          if (bdq_scratch == nullptr) {
            bdq_scratch = static_cast<uint8_t*>(pinned_.alloc(max_streamed_block_bytes_, 256, true));
          }
          stage_block_to_host(blk, bdq_scratch, bdq_base_, nullptr);
          write_bdq_block(blk, bdq_scratch);
        }
      }
    }

    if (need_bounce) {
      bounce_host_slots_[0] =
          static_cast<uint8_t*>(pinned_.alloc(max_streamed_block_bytes_, 256, true));
      bounce_host_slots_[1] =
          static_cast<uint8_t*>(pinned_.alloc(max_streamed_block_bytes_, 256, true));
    }
  }

  if (write_bdq && bdq_out.is_open()) {
    BdqHeader hdr{};
    std::memcpy(hdr.magic, "BDQ1", 4);
    hdr.mode = static_cast<uint32_t>(eff_q);
    hdr.n_tensors = bdq_recs.size();
    bdq_out.seekp(0);
    bdq_out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    bdq_out.write(reinterpret_cast<const char*>(bdq_recs.data()),
                  static_cast<std::streamsize>(bdq_recs.size() * sizeof(BdqTensorRec)));
    bdq_out.close();
    std::error_code ec;
    fs::rename(bdq_tmp, bdq_path, ec);
  }

  slot_loaded_block_[0] = -1;
  slot_loaded_block_[1] = -1;
  staged_bounce_block_[0] = -1;
  staged_bounce_block_[1] = -1;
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
  bool used_bounce = false;
  size_t swz_bytes = 0;
  if (src_host == nullptr) {
    ensure_bounce_staged(block_idx, slot);
    src_host = bounce_host_slots_[slot];
    used_bounce = true;
    swz_bytes = block_nvfp4_swz_bytes(blk);
  }

  BD_CUDA_CHECK(cudaMemcpyAsync(vram_slots_[slot], src_host, blk.total_aligned_bytes,
                                cudaMemcpyHostToDevice, ctx_.stream_h2d()));
  if (used_bounce && swz_bytes > 0) {
    stage_nvfp4_scales_to_vram(blk, h_nvfp4_swz_tmp_[slot], vram_slots_[slot], swz_bytes);
  }
  if (used_bounce) {
    BD_CUDA_CHECK(cudaEventRecord(bounce_dma_done_[slot], ctx_.stream_h2d()));
    {
      std::lock_guard<std::mutex> lk(stage_mu_);
      staged_bounce_block_[slot] = -1;
    }
    if (block_idx + 2 < blocks_.size()) {
      request_bg_stage(block_idx + 2, slot);
    }
  }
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

static bool IsBdqCacheFilename(const std::string& name) {
  auto ends_with = [&](const char* suf) {
    const size_t sl = std::strlen(suf);
    return name.size() >= sl && name.compare(name.size() - sl, sl, suf) == 0;
  };
  return ends_with(".bdq") || ends_with(".bdq.tmp");
}

std::string PingPongStreamer::bdq_cache_dir() {
  const char* home = std::getenv("HOME");
  return home ? (std::string(home) + "/.cache/betterdiff") : "/tmp/betterdiff";
}

PingPongStreamer::BdqCacheStats PingPongStreamer::inspect_bdq_cache() {
  BdqCacheStats st;
  const fs::path dir(bdq_cache_dir());
  std::error_code ec;
  if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return st;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    if (IsBdqCacheFilename(entry.path().filename().string())) {
      st.file_count++;
      st.total_bytes += entry.file_size(ec);
    }
  }
  return st;
}

PingPongStreamer::BdqCacheStats PingPongStreamer::clear_bdq_cache() {
  BdqCacheStats removed;
  const fs::path dir(bdq_cache_dir());
  std::error_code ec;
  if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return removed;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file(ec)) continue;
    if (IsBdqCacheFilename(entry.path().filename().string())) {
      const uint64_t sz = entry.file_size(ec);
      if (fs::remove(entry.path(), ec)) {
        removed.file_count++;
        removed.total_bytes += sz;
      }
    }
  }
  return removed;
}

}  // namespace betterdiff::cuda
