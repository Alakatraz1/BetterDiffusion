#include "betterdiff/core/lifecycle.hpp"

#include "betterdiff/core/arena.hpp"

#include <cuda_runtime.h>

#include <csignal>
#include <cstdlib>
#include <exception>
#include <iostream>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace betterdiff::core {

namespace {

void SignalTrampoline(int signum) {
  LifecycleManager::instance().notify_signal(signum);
  if (signum == SIGABRT || signum == SIGSEGV) {
    // Fatal crash signal: execute emergency cleanup and exit immediately.
    LifecycleManager::instance().shutdown_hard(true);
    std::_Exit(128 + signum);
  }
  // For SIGINT / SIGTERM / SIGQUIT: if no busy loop is actively unwinding, perform cleanup & exit.
  if (!LifecycleManager::instance().is_busy()) {
    LifecycleManager::instance().shutdown_hard(true);
    std::_Exit(0);
  }
}

void AtExitHandler() { LifecycleManager::instance().shutdown_hard(false); }

void TerminateHandler() {
  LifecycleManager::instance().shutdown_hard(true);
  std::_Exit(1);
}

#if defined(_WIN32)
BOOL WINAPI ConsoleCtrlHandler(DWORD ctrl_type) {
  (void)ctrl_type;
  LifecycleManager::instance().notify_signal(SIGINT);
  LifecycleManager::instance().shutdown_hard(true);
  return FALSE;
}
#endif

}  // namespace

LifecycleManager& LifecycleManager::instance() {
  static LifecycleManager inst;
  return inst;
}

LifecycleManager::LifecycleManager() { last_activity_ms_.store(steady_now_ms()); }

LifecycleManager::~LifecycleManager() { stop_idle_watchdog(); }

int64_t LifecycleManager::steady_now_ms() noexcept {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void LifecycleManager::install_signal_handlers() {
  bool expected = false;
  if (!handlers_installed_.compare_exchange_strong(expected, true)) {
    return;
  }

  std::atexit(AtExitHandler);
  std::set_terminate(TerminateHandler);

#if defined(_WIN32)
  SetConsoleCtrlHandler(ConsoleCtrlHandler, TRUE);
#else
  struct sigaction sa {};
  sa.sa_handler = SignalTrampoline;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;

  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
#ifdef SIGQUIT
  sigaction(SIGQUIT, &sa, nullptr);
#endif
  sigaction(SIGABRT, &sa, nullptr);
  sigaction(SIGSEGV, &sa, nullptr);
  // Ignore SIGPIPE so closed HTTP/WebSocket sockets never terminate the runtime.
#ifdef SIGPIPE
  std::signal(SIGPIPE, SIG_IGN);
#endif
#endif
}

void LifecycleManager::register_arenas(VramArena* vram, PinnedHostArena* pinned_host) {
  std::lock_guard<std::mutex> lock(mutex_);
  vram_arena_ = vram;
  pinned_arena_ = pinned_host;
}

uint64_t LifecycleManager::register_unload_callback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(mutex_);
  const uint64_t id = next_cb_id_++;
  unload_callbacks_.emplace_back(id, std::move(cb));
  return id;
}

void LifecycleManager::unregister_unload_callback(uint64_t id) {
  if (id == 0) return;
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = unload_callbacks_.begin(); it != unload_callbacks_.end(); ++it) {
    if (it->first == id) {
      unload_callbacks_.erase(it);
      return;
    }
  }
}

uint64_t LifecycleManager::register_stream_teardown_callback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(mutex_);
  const uint64_t id = next_cb_id_++;
  stream_teardown_callbacks_.emplace_back(id, std::move(cb));
  return id;
}

void LifecycleManager::unregister_stream_teardown_callback(uint64_t id) {
  if (id == 0) return;
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = stream_teardown_callbacks_.begin(); it != stream_teardown_callbacks_.end(); ++it) {
    if (it->first == id) {
      stream_teardown_callbacks_.erase(it);
      return;
    }
  }
}

void LifecycleManager::register_mmap(void* addr, size_t length, int fd) {
  if (addr == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  mmaps_.push_back(MappedFileEntry{addr, length, fd});
}

void LifecycleManager::unregister_mmap(void* addr) {
  if (addr == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = mmaps_.begin(); it != mmaps_.end(); ++it) {
    if (it->addr == addr) {
      mmaps_.erase(it);
      return;
    }
  }
}

void LifecycleManager::unmap_all() noexcept {
  std::vector<MappedFileEntry> entries;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    entries.swap(mmaps_);
  }
#if !defined(_WIN32)
  for (const auto& entry : entries) {
    if (entry.addr != nullptr && entry.length > 0) {
      ::munmap(entry.addr, entry.length);
    }
    if (entry.fd >= 0) {
      ::close(entry.fd);
    }
  }
#endif
}

void LifecycleManager::set_busy(bool busy) noexcept {
  busy_.store(busy, std::memory_order_release);
  touch_activity();
}

void LifecycleManager::touch_activity() noexcept {
  last_activity_ms_.store(steady_now_ms(), std::memory_order_relaxed);
}

void LifecycleManager::notify_signal(int signum) noexcept {
  signal_received_.store(signum, std::memory_order_release);
  abort_requested_.store(true, std::memory_order_release);
  watchdog_cv_.notify_all();
}

void LifecycleManager::start_idle_watchdog(uint32_t idle_timeout_sec) {
  stop_idle_watchdog();
  if (idle_timeout_sec == 0) {
    return;
  }

  {
    std::lock_guard<std::mutex> lock(watchdog_mutex_);
    idle_timeout_sec_ = idle_timeout_sec;
    watchdog_running_ = true;
  }
  touch_activity();

  watchdog_thread_ = std::thread([this]() {
    std::unique_lock<std::mutex> lock(watchdog_mutex_);
    while (watchdog_running_) {
      watchdog_cv_.wait_for(lock, std::chrono::seconds(1));
      if (!watchdog_running_) {
        break;
      }
      if (busy_.load(std::memory_order_acquire)) {
        continue;
      }
      const int64_t elapsed_ms =
          steady_now_ms() - last_activity_ms_.load(std::memory_order_relaxed);
      if (elapsed_ms >= static_cast<int64_t>(idle_timeout_sec_) * 1000LL) {
        bool has_alloc = false;
        {
          std::lock_guard<std::mutex> mlock(mutex_);
          has_alloc = (vram_arena_ != nullptr && vram_arena_->is_initialized()) ||
                      (pinned_arena_ != nullptr && pinned_arena_->total_allocated_bytes() > 0) ||
                      !mmaps_.empty();
        }
        if (has_alloc) {
          lock.unlock();
          unload_and_purge();
          touch_activity();
          lock.lock();
        } else {
          touch_activity();
        }
      }
    }
  });
}

void LifecycleManager::stop_idle_watchdog() noexcept {
  {
    std::lock_guard<std::mutex> lock(watchdog_mutex_);
    watchdog_running_ = false;
  }
  watchdog_cv_.notify_all();
  if (watchdog_thread_.joinable()) {
    watchdog_thread_.join();
  }
}

void LifecycleManager::unload_and_purge() noexcept {
  abort_requested_.store(true, std::memory_order_release);

  std::vector<std::function<void()>> callbacks;
  std::vector<std::function<void()>> stream_cbs;
  VramArena* vram = nullptr;
  PinnedHostArena* pinned = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    callbacks.reserve(unload_callbacks_.size());
    for (const auto& kv : unload_callbacks_) {
      callbacks.push_back(kv.second);
    }
    stream_cbs.reserve(stream_teardown_callbacks_.size());
    for (const auto& kv : stream_teardown_callbacks_) {
      stream_cbs.push_back(kv.second);
    }
    vram = vram_arena_;
    pinned = pinned_arena_;
  }

  for (auto& cb : callbacks) {
    try {
      if (cb) {
        cb();
      }
    } catch (...) {
    }
  }

  for (auto& scb : stream_cbs) {
    try {
      if (scb) {
        scb();
      }
    } catch (...) {
    }
  }

  cudaDeviceSynchronize();
  unmap_all();

  if (pinned != nullptr) {
    pinned->purge();
  }
  if (vram != nullptr) {
    vram->purge();
  }
  cudaDeviceSynchronize();
  cudaDeviceReset();
  abort_requested_.store(false, std::memory_order_release);
}

void LifecycleManager::shutdown_hard(bool reset_device) noexcept {
  bool expected = false;
  if (!shutting_down_.compare_exchange_strong(expected, true)) {
    return;
  }

  stop_idle_watchdog();
  unload_and_purge();

  {
    std::lock_guard<std::mutex> lock(mutex_);
    stream_teardown_callbacks_.clear();
    unload_callbacks_.clear();
  }

  if (reset_device) {
    cudaDeviceReset();
  }
}

ContextGuard::ContextGuard(VramArena* vram, PinnedHostArena* pinned, bool reset_device_on_exit)
    : reset_device_on_exit_(reset_device_on_exit) {
  auto& lm = LifecycleManager::instance();
  lm.install_signal_handlers();
  if (vram != nullptr || pinned != nullptr) {
    lm.register_arenas(vram, pinned);
  }
}

ContextGuard::~ContextGuard() {
  auto& lm = LifecycleManager::instance();
  lm.unload_and_purge();
  lm.register_arenas(nullptr, nullptr);
  if (reset_device_on_exit_) {
    lm.shutdown_hard(true);
  }
}

}  // namespace betterdiff::core
