#include "betterdiff/core/thread_pool.hpp"

#include <algorithm>
#include <fstream>
#include <set>
#include <string>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace betterdiff::core {

std::vector<int> ThreadPool::discover_physical_cores() {
  std::vector<int> physical_cores;
#if defined(__linux__)
  std::set<int> seen_first_siblings;
  const unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
  for (unsigned int cpu = 0; cpu < hw * 2; ++cpu) {
    std::string path =
        "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list";
    std::ifstream f(path);
    if (!f.is_open()) {
      continue;
    }
    int first_cpu = -1;
    f >> first_cpu;
    if (first_cpu >= 0 && seen_first_siblings.insert(first_cpu).second) {
      physical_cores.push_back(first_cpu);
    }
  }
#endif
  if (physical_cores.empty()) {
    const unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned int i = 0; i < hw; ++i) {
      physical_cores.push_back(static_cast<int>(i));
    }
  }
  return physical_cores;
}

ThreadPool& ThreadPool::global() {
  static ThreadPool pool(0);
  return pool;
}

ThreadPool::ThreadPool(size_t num_threads) : queue_(4096) {
  auto cores = discover_physical_cores();
  if (num_threads == 0) {
    num_threads = cores.size();
  }
  num_threads = std::max<size_t>(1, num_threads);

  workers_.reserve(num_threads);
  for (size_t i = 0; i < num_threads; ++i) {
    int core_id = cores[i % cores.size()];
    workers_.emplace_back([this, i, core_id]() { worker_loop(i, core_id); });
  }
}

ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_release);
  wake_cv_.notify_all();
  for (auto& t : workers_) {
    if (t.joinable()) {
      t.join();
    }
  }
}

void ThreadPool::worker_loop(size_t /*worker_idx*/, int cpu_core_id) {
#if defined(__linux__)
  if (cpu_core_id >= 0) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_core_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
  }
#else
  (void)cpu_core_id;
#endif

  while (!stop_.load(std::memory_order_acquire)) {
    if (auto task = queue_.try_pop()) {
      pending_.fetch_sub(1, std::memory_order_relaxed);
      (*task)();
      continue;
    }

    std::unique_lock<std::mutex> lock(wake_mutex_);
    wake_cv_.wait_for(lock, std::chrono::milliseconds(5), [this]() {
      return stop_.load(std::memory_order_acquire) ||
             pending_.load(std::memory_order_acquire) > 0;
    });
  }
}

void ThreadPool::enqueue(std::function<void()> task) {
  while (!queue_.try_push(task)) {
    // Queue saturated: assist inline so forward progress is guaranteed.
    if (auto existing = queue_.try_pop()) {
      pending_.fetch_sub(1, std::memory_order_relaxed);
      (*existing)();
    }
  }
  pending_.fetch_add(1, std::memory_order_release);
  wake_cv_.notify_one();
}

void ThreadPool::parallel_for(size_t begin, size_t end,
                              const std::function<void(size_t, size_t)>& chunk_fn) {
  if (end <= begin) {
    return;
  }
  const size_t total = end - begin;
  const size_t n_workers = std::min(workers_.size(), total);
  if (n_workers <= 1) {
    chunk_fn(begin, end);
    return;
  }

  std::atomic<size_t> remaining{n_workers};
  std::mutex done_mutex;
  std::condition_variable done_cv;
  std::exception_ptr captured_exc = nullptr;
  std::mutex exc_mutex;

  const size_t base_chunk = total / n_workers;
  const size_t rem = total % n_workers;

  size_t cur = begin;
  for (size_t w = 0; w < n_workers; ++w) {
    size_t len = base_chunk + (w < rem ? 1 : 0);
    size_t c_begin = cur;
    size_t c_end = cur + len;
    cur = c_end;

    if (w + 1 == n_workers) {
      // Run last chunk on caller thread to avoid an extra context switch.
      try {
        chunk_fn(c_begin, c_end);
      } catch (...) {
        std::lock_guard<std::mutex> elock(exc_mutex);
        if (!captured_exc) {
          captured_exc = std::current_exception();
        }
      }
      if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> dlock(done_mutex);
        done_cv.notify_all();
      }
    } else {
      enqueue([&, c_begin, c_end]() {
        try {
          chunk_fn(c_begin, c_end);
        } catch (...) {
          std::lock_guard<std::mutex> elock(exc_mutex);
          if (!captured_exc) {
            captured_exc = std::current_exception();
          }
        }
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> dlock(done_mutex);
          done_cv.notify_all();
        }
      });
    }
  }

  std::unique_lock<std::mutex> dlock(done_mutex);
  done_cv.wait(dlock, [&]() { return remaining.load(std::memory_order_acquire) == 0; });

  if (captured_exc) {
    std::rethrow_exception(captured_exc);
  }
}

}  // namespace betterdiff::core
