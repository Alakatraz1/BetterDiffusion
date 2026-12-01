#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace betterdiff::core {

// Lock-free Single-Producer Single-Consumer (SPSC) cache-line padded ring buffer.
template <typename T>
class SpscRingBuffer {
 public:
  explicit SpscRingBuffer(size_t capacity_pow2)
      : capacity_(round_up_pow2(capacity_pow2)), mask_(capacity_ - 1), slots_(capacity_) {}

  bool try_push(T item) {
    const size_t head = head_.load(std::memory_order_relaxed);
    const size_t next = head + 1;
    if (next - tail_.load(std::memory_order_acquire) > capacity_) {
      return false;
    }
    slots_[head & mask_] = std::move(item);
    head_.store(next, std::memory_order_release);
    return true;
  }

  std::optional<T> try_pop() {
    const size_t tail = tail_.load(std::memory_order_relaxed);
    if (tail == head_.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    T item = std::move(slots_[tail & mask_]);
    tail_.store(tail + 1, std::memory_order_release);
    return item;
  }

  size_t capacity() const noexcept { return capacity_; }

 private:
  static size_t round_up_pow2(size_t n) {
    size_t p = 2;
    while (p < n) {
      p <<= 1;
    }
    return p;
  }

  const size_t capacity_;
  const size_t mask_;
  std::vector<T> slots_;
  alignas(64) std::atomic<size_t> head_{0};
  alignas(64) std::atomic<size_t> tail_{0};
};

// Lock-free Multi-Producer Multi-Consumer (MPMC) bounded Vyukov ring buffer.
template <typename T>
class MpmcRingBuffer {
 public:
  explicit MpmcRingBuffer(size_t capacity_pow2 = 1024)
      : capacity_(round_up_pow2(capacity_pow2)), mask_(capacity_ - 1), cells_(capacity_) {
    for (size_t i = 0; i < capacity_; ++i) {
      cells_[i].seq.store(i, std::memory_order_relaxed);
    }
  }

  bool try_push(T item) {
    Cell* cell = nullptr;
    size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
    for (;;) {
      cell = &cells_[pos & mask_];
      size_t seq = cell->seq.load(std::memory_order_acquire);
      intptr_t dif = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);
      if (dif == 0) {
        if (enqueue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
          break;
        }
      } else if (dif < 0) {
        return false;
      } else {
        pos = enqueue_pos_.load(std::memory_order_relaxed);
      }
    }
    cell->data = std::move(item);
    cell->seq.store(pos + 1, std::memory_order_release);
    return true;
  }

  std::optional<T> try_pop() {
    Cell* cell = nullptr;
    size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
    for (;;) {
      cell = &cells_[pos & mask_];
      size_t seq = cell->seq.load(std::memory_order_acquire);
      intptr_t dif = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1);
      if (dif == 0) {
        if (dequeue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
          break;
        }
      } else if (dif < 0) {
        return std::nullopt;
      } else {
        pos = dequeue_pos_.load(std::memory_order_relaxed);
      }
    }
    T result = std::move(cell->data);
    cell->seq.store(pos + mask_ + 1, std::memory_order_release);
    return result;
  }

 private:
  struct alignas(64) Cell {
    std::atomic<size_t> seq{0};
    T data{};
  };

  static size_t round_up_pow2(size_t n) {
    size_t p = 2;
    while (p < n) {
      p <<= 1;
    }
    return p;
  }

  const size_t capacity_;
  const size_t mask_;
  std::vector<Cell> cells_;
  alignas(64) std::atomic<size_t> enqueue_pos_{0};
  alignas(64) std::atomic<size_t> dequeue_pos_{0};
};

// Physical-Core-Pinned Worker Pool for zero-copy DMA staging, LoRA host fusion & PNG encoding.
class ThreadPool {
 public:
  explicit ThreadPool(size_t num_threads = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  static ThreadPool& global();

  void enqueue(std::function<void()> task);
  void parallel_for(size_t begin, size_t end, const std::function<void(size_t, size_t)>& chunk_fn);

  size_t num_workers() const noexcept { return workers_.size(); }
  static std::vector<int> discover_physical_cores();

 private:
  void worker_loop(size_t worker_idx, int cpu_core_id);

  MpmcRingBuffer<std::function<void()>> queue_;
  std::vector<std::thread> workers_;
  std::atomic<bool> stop_{false};
  std::atomic<size_t> pending_{0};
  std::mutex wake_mutex_;
  std::condition_variable wake_cv_;
};

}  // namespace betterdiff::core
