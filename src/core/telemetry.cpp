#include "betterdiff/core/telemetry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace betterdiff::core {

namespace {

// Minimal NVML ABI declarations (zero header dependency on nvml.h).
using nvmlReturn_t = int;
constexpr nvmlReturn_t kNvmlSuccess = 0;
constexpr unsigned int kNvmlTempGpu = 0;
constexpr unsigned int kNvmlPcieUtilTxBytes = 0;
constexpr unsigned int kNvmlPcieUtilRxBytes = 1;

struct nvmlUtilization_st {
  unsigned int gpu;
  unsigned int memory;
};

struct nvmlMemory_st {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
};

using FnNvmlInit = nvmlReturn_t (*)();
using FnNvmlShutdown = nvmlReturn_t (*)();
using FnNvmlGetHandle = nvmlReturn_t (*)(unsigned int, void**);
using FnNvmlGetName = nvmlReturn_t (*)(void*, char*, unsigned int);
using FnNvmlGetUtil = nvmlReturn_t (*)(void*, nvmlUtilization_st*);
using FnNvmlGetMem = nvmlReturn_t (*)(void*, nvmlMemory_st*);
using FnNvmlGetTemp = nvmlReturn_t (*)(void*, unsigned int, unsigned int*);
using FnNvmlGetPcie = nvmlReturn_t (*)(void*, unsigned int, unsigned int*);
using FnNvmlGetPower = nvmlReturn_t (*)(void*, unsigned int*);

void* ResolveSym(void* lib, const char* name) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
  return ::dlsym(lib, name);
#endif
}

int64_t SteadyNowUs() noexcept {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

TelemetryMonitor& TelemetryMonitor::instance() {
  static TelemetryMonitor inst;
  return inst;
}

TelemetryMonitor::TelemetryMonitor() {
  last_dma_sample_us_ = SteadyNowUs();
  init_nvml();
}

TelemetryMonitor::~TelemetryMonitor() { shutdown_nvml(); }

void TelemetryMonitor::init_nvml() {
#if defined(_WIN32)
  nvml_lib_ = static_cast<void*>(LoadLibraryA("nvml.dll"));
#else
  nvml_lib_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (nvml_lib_ == nullptr) {
    nvml_lib_ = ::dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
  }
#endif
  if (nvml_lib_ == nullptr) {
    return;
  }

  fn_init_ = ResolveSym(nvml_lib_, "nvmlInit_v2");
  if (fn_init_ == nullptr) {
    fn_init_ = ResolveSym(nvml_lib_, "nvmlInit");
  }
  fn_shutdown_ = ResolveSym(nvml_lib_, "nvmlShutdown");
  fn_get_handle_ = ResolveSym(nvml_lib_, "nvmlDeviceGetHandleByIndex_v2");
  if (fn_get_handle_ == nullptr) {
    fn_get_handle_ = ResolveSym(nvml_lib_, "nvmlDeviceGetHandleByIndex");
  }
  fn_get_name_ = ResolveSym(nvml_lib_, "nvmlDeviceGetName");
  fn_get_util_ = ResolveSym(nvml_lib_, "nvmlDeviceGetUtilizationRates");
  fn_get_mem_ = ResolveSym(nvml_lib_, "nvmlDeviceGetMemoryInfo");
  fn_get_temp_ = ResolveSym(nvml_lib_, "nvmlDeviceGetTemperature");
  fn_get_pcie_ = ResolveSym(nvml_lib_, "nvmlDeviceGetPcieThroughput");
  fn_get_power_ = ResolveSym(nvml_lib_, "nvmlDeviceGetPowerUsage");

  if (fn_init_ != nullptr && fn_get_handle_ != nullptr) {
    if (reinterpret_cast<FnNvmlInit>(fn_init_)() == kNvmlSuccess) {
      nvml_initialized_ = true;
      void* handle = nullptr;
      if (reinterpret_cast<FnNvmlGetHandle>(fn_get_handle_)(0, &handle) == kNvmlSuccess) {
        nvml_device_ = handle;
        if (fn_get_name_ != nullptr) {
          char buf[128] = {0};
          if (reinterpret_cast<FnNvmlGetName>(fn_get_name_)(nvml_device_, buf, sizeof(buf)) ==
              kNvmlSuccess) {
            cached_gpu_name_ = buf;
          }
        }
      }
    }
  }
}

void TelemetryMonitor::shutdown_nvml() noexcept {
  if (nvml_initialized_ && fn_shutdown_ != nullptr) {
    reinterpret_cast<FnNvmlShutdown>(fn_shutdown_)();
    nvml_initialized_ = false;
  }
  if (nvml_lib_ != nullptr) {
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(nvml_lib_));
#else
    ::dlclose(nvml_lib_);
#endif
    nvml_lib_ = nullptr;
  }
}

double TelemetryMonitor::sample_cpu_percent() {
#if !defined(_WIN32)
  std::ifstream stat_file("/proc/stat");
  std::string line;
  if (std::getline(stat_file, line)) {
    std::istringstream iss(line);
    std::string cpu_label;
    uint64_t user = 0, nice = 0, system = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
    iss >> cpu_label >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal;
    uint64_t idle_all = idle + iowait;
    uint64_t total = user + nice + system + idle_all + irq + softirq + steal;
    uint64_t diff_total = total - prev_cpu_total_;
    uint64_t diff_idle = idle_all - prev_cpu_idle_;
    prev_cpu_total_ = total;
    prev_cpu_idle_ = idle_all;
    if (diff_total > 0) {
      return 100.0 * static_cast<double>(diff_total - diff_idle) / static_cast<double>(diff_total);
    }
  }
#endif
  return 0.0;
}

size_t TelemetryMonitor::sample_rss_mb() const {
#if !defined(_WIN32)
  std::ifstream status_file("/proc/self/status");
  std::string line;
  while (std::getline(status_file, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      size_t kb = 0;
      iss >> kb;
      return kb / 1024;
    }
  }
#endif
  return 0;
}

TelemetrySnapshot TelemetryMonitor::sample(int device_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  TelemetrySnapshot snap;

  if (!cached_gpu_name_.empty()) {
    snap.gpu_name = cached_gpu_name_;
  } else {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
      cached_gpu_name_ = prop.name;
      snap.gpu_name = cached_gpu_name_;
    }
  }

  double nvml_pcie_gbs = 0.0;
  if (nvml_initialized_ && nvml_device_ != nullptr) {
    snap.nvml_active = true;
    if (fn_get_util_ != nullptr) {
      nvmlUtilization_st util{};
      if (reinterpret_cast<FnNvmlGetUtil>(fn_get_util_)(nvml_device_, &util) == kNvmlSuccess) {
        snap.gpu_util_percent = util.gpu;
        snap.mem_util_percent = util.memory;
      }
    }
    if (fn_get_mem_ != nullptr) {
      nvmlMemory_st mem{};
      if (reinterpret_cast<FnNvmlGetMem>(fn_get_mem_)(nvml_device_, &mem) == kNvmlSuccess) {
        snap.vram_used_bytes = static_cast<size_t>(mem.used);
        snap.vram_total_bytes = static_cast<size_t>(mem.total);
      }
    }
    if (fn_get_temp_ != nullptr) {
      unsigned int temp = 0;
      if (reinterpret_cast<FnNvmlGetTemp>(fn_get_temp_)(nvml_device_, kNvmlTempGpu, &temp) ==
          kNvmlSuccess) {
        snap.temperature_c = temp;
      }
    }
    if (fn_get_pcie_ != nullptr) {
      unsigned int tx_kb = 0;
      unsigned int rx_kb = 0;
      bool ok_tx = reinterpret_cast<FnNvmlGetPcie>(fn_get_pcie_)(
                       nvml_device_, kNvmlPcieUtilTxBytes, &tx_kb) == kNvmlSuccess;
      bool ok_rx = reinterpret_cast<FnNvmlGetPcie>(fn_get_pcie_)(
                       nvml_device_, kNvmlPcieUtilRxBytes, &rx_kb) == kNvmlSuccess;
      if (ok_tx || ok_rx) {
        nvml_pcie_gbs = static_cast<double>(tx_kb + rx_kb) / (1024.0 * 1024.0);
      }
    }
    if (fn_get_power_ != nullptr) {
      unsigned int mw = 0;
      if (reinterpret_cast<FnNvmlGetPower>(fn_get_power_)(nvml_device_, &mw) == kNvmlSuccess) {
        snap.power_watts = static_cast<double>(mw) / 1000.0;
      }
    }
  }

  if (snap.vram_total_bytes == 0) {
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      snap.vram_total_bytes = total_b;
      snap.vram_used_bytes = total_b > free_b ? (total_b - free_b) : 0;
    }
  }

  constexpr double kBytesPerGb = 1024.0 * 1024.0 * 1024.0;
  snap.vram_used_gb = static_cast<double>(snap.vram_used_bytes) / kBytesPerGb;
  snap.vram_total_gb = static_cast<double>(snap.vram_total_bytes) / kBytesPerGb;

  const int64_t now_us = SteadyNowUs();
  const int64_t dt_us = std::max<int64_t>(1, now_us - last_dma_sample_us_);
  last_dma_sample_us_ = now_us;
  const uint64_t dma_bytes = dma_bytes_accum_.exchange(0, std::memory_order_relaxed);
  const double measured_dma_gbs =
      (static_cast<double>(dma_bytes) / kBytesPerGb) / (static_cast<double>(dt_us) * 1e-6);

  const double raw_pcie_gbs = std::max(nvml_pcie_gbs, measured_dma_gbs);
  smoothed_pcie_gbs_ = (raw_pcie_gbs > 0.01) ? (0.65 * raw_pcie_gbs + 0.35 * smoothed_pcie_gbs_)
                                             : (0.4 * smoothed_pcie_gbs_);
  if (smoothed_pcie_gbs_ < 0.005) {
    smoothed_pcie_gbs_ = 0.0;
  }
  snap.pcie_bandwidth_gbs = smoothed_pcie_gbs_;

  if (compute_active_.load(std::memory_order_relaxed) && snap.gpu_util_percent == 0) {
    snap.gpu_util_percent = 98;
  }

  snap.cpu_util_percent = sample_cpu_percent();
  snap.rss_ram_mb = sample_rss_mb();
  return snap;
}

}  // namespace betterdiff::core
