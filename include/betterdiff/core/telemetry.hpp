#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace betterdiff::core {

struct TelemetrySnapshot {
  std::string gpu_name = "NVIDIA GPU";
  uint32_t gpu_util_percent = 0;
  uint32_t mem_util_percent = 0;
  double vram_used_gb = 0.0;
  double vram_total_gb = 0.0;
  size_t vram_used_bytes = 0;
  size_t vram_total_bytes = 0;
  double pcie_bandwidth_gbs = 0.0;
  uint32_t temperature_c = 0;
  double power_watts = 0.0;
  double cpu_util_percent = 0.0;
  size_t rss_ram_mb = 0;
  bool nvml_active = false;
};

// Dynamic NVML (libnvidia-ml.so.1 / nvml.dll) Telemetry Engine with zero link-time
// NVML dependency, augmented with high-resolution atomic DMA byte-rate counters.
class TelemetryMonitor {
 public:
  static TelemetryMonitor& instance();

  TelemetryMonitor(const TelemetryMonitor&) = delete;
  TelemetryMonitor& operator=(const TelemetryMonitor&) = delete;

  // Records asynchronous PCIe H2D/D2H DMA transfer bytes for sub-100ms bandwidth telemetry.
  void record_pcie_transfer(size_t bytes) noexcept {
    dma_bytes_accum_.fetch_add(bytes, std::memory_order_relaxed);
  }

  // Hint from active compute stream when kernels are executing between NVML polling ticks.
  void set_compute_active(bool active) noexcept {
    compute_active_.store(active, std::memory_order_relaxed);
  }

  TelemetrySnapshot sample(int device_id = 0);

 private:
  TelemetryMonitor();
  ~TelemetryMonitor();

  void init_nvml();
  void shutdown_nvml() noexcept;
  double sample_cpu_percent();
  size_t sample_rss_mb() const;

  void* nvml_lib_ = nullptr;
  void* nvml_device_ = nullptr;
  bool nvml_initialized_ = false;
  std::string cached_gpu_name_;

  // Resolved NVML function pointers
  void* fn_init_ = nullptr;
  void* fn_shutdown_ = nullptr;
  void* fn_get_handle_ = nullptr;
  void* fn_get_name_ = nullptr;
  void* fn_get_util_ = nullptr;
  void* fn_get_mem_ = nullptr;
  void* fn_get_temp_ = nullptr;
  void* fn_get_pcie_ = nullptr;
  void* fn_get_power_ = nullptr;

  std::mutex mutex_;
  std::atomic<uint64_t> dma_bytes_accum_{0};
  std::atomic<bool> compute_active_{false};
  int64_t last_dma_sample_us_ = 0;
  double smoothed_pcie_gbs_ = 0.0;

  uint64_t prev_cpu_total_ = 0;
  uint64_t prev_cpu_idle_ = 0;
};

}  // namespace betterdiff::core
