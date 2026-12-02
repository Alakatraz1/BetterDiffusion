#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace betterdiff::core {

class VramArena;
class PinnedHostArena;

struct MappedFileEntry {
  void* addr = nullptr;
  size_t length = 0;
  int fd = -1;
};

// Singleton RAII & Signal-Proof Lifecycle Coordinator.
// Guarantees 0 bytes of orphaned VRAM, pinned RAM, or mmap handles across:
//   - Explicit POST /api/unload or UI "Unload / Purge VRAM"
//   - Automatic idle watchdog timeout (--idle-unload-sec)
//   - Mid-step UI "Interrupt" abort
//   - SIGINT, SIGTERM, SIGQUIT, SIGABRT, SIGSEGV, std::atexit, std::set_terminate
class LifecycleManager {
 public:
  static LifecycleManager& instance();

  LifecycleManager(const LifecycleManager&) = delete;
  LifecycleManager& operator=(const LifecycleManager&) = delete;

  // Installs POSIX / Win32 signal handlers, atexit, and terminate hooks.
  void install_signal_handlers();

  // Registers core memory arenas and custom cleanup/unload callbacks.
  void register_arenas(VramArena* vram, PinnedHostArena* pinned_host);
  uint64_t register_unload_callback(std::function<void()> cb);
  void unregister_unload_callback(uint64_t id);
  uint64_t register_stream_teardown_callback(std::function<void()> cb);
  void unregister_stream_teardown_callback(uint64_t id);

  // Tracks active mmap descriptors so hard cleanup / unload can munmap deterministically.
  void register_mmap(void* addr, size_t length, int fd);
  void unregister_mmap(void* addr);
  void unmap_all() noexcept;

  // Mid-step generation cancellation & fatal signal inspection.
  void request_abort() noexcept { abort_requested_.store(true, std::memory_order_release); }
  void clear_abort() noexcept { abort_requested_.store(false, std::memory_order_release); }
  bool is_abort_requested() const noexcept {
    return abort_requested_.load(std::memory_order_acquire) ||
           signal_received_.load(std::memory_order_acquire) != 0;
  }
  int received_signal() const noexcept { return signal_received_.load(std::memory_order_acquire); }

  // Marks generation active/inactive so idle timer never unloads mid-generation.
  void set_busy(bool busy) noexcept;
  bool is_busy() const noexcept { return busy_.load(std::memory_order_acquire); }
  void touch_activity() noexcept;

  // Starts/stops the automatic idle reclamation watchdog (--idle-unload-sec, 0 = disabled).
  void start_idle_watchdog(uint32_t idle_timeout_sec);
  void stop_idle_watchdog() noexcept;

  // Cleanly unloads loaded model state, unmaps files, purges arenas, and syncs GPU.
  void unload_and_purge() noexcept;

  // Final process teardown: unloads, destroys streams/events, frees slabs, calls cudaDeviceReset().
  void shutdown_hard(bool reset_device = true) noexcept;

  // Invoked by OS signal trampoline.
  void notify_signal(int signum) noexcept;

 private:
  LifecycleManager();
  ~LifecycleManager();

  static int64_t steady_now_ms() noexcept;

  std::atomic<bool> handlers_installed_{false};
  std::atomic<bool> abort_requested_{false};
  std::atomic<int> signal_received_{0};
  std::atomic<bool> busy_{false};
  std::atomic<int64_t> last_activity_ms_{0};
  std::atomic<bool> shutting_down_{false};

  std::mutex mutex_;
  VramArena* vram_arena_ = nullptr;
  PinnedHostArena* pinned_arena_ = nullptr;
  std::vector<MappedFileEntry> mmaps_;
  uint64_t next_cb_id_ = 1;
  std::vector<std::pair<uint64_t, std::function<void()>>> unload_callbacks_;
  std::vector<std::pair<uint64_t, std::function<void()>>> stream_teardown_callbacks_;

  std::mutex watchdog_mutex_;
  std::condition_variable watchdog_cv_;
  std::thread watchdog_thread_;
  bool watchdog_running_ = false;
  uint32_t idle_timeout_sec_ = 0;
};

// Scoped RAII guard for main() and unit tests.
class ContextGuard {
 public:
  ContextGuard(VramArena* vram = nullptr, PinnedHostArena* pinned = nullptr,
               bool reset_device_on_exit = false);
  ~ContextGuard();

  ContextGuard(const ContextGuard&) = delete;
  ContextGuard& operator=(const ContextGuard&) = delete;

 private:
  bool reset_device_on_exit_ = false;
};

}  // namespace betterdiff::core
