// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_MEMORY_PLAN_H_
#define INCLUDE_MINI_LLAMA_MEMORY_PLAN_H_

#include <atomic>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mini_llama {

// A thread-safe pool of reusable raw-memory regions. Storage addresses remain
// stable while a region is live, even when the region table grows.
class MemoryArena {
 public:
  static constexpr std::size_t kInvalidHandle =
      std::numeric_limits<std::size_t>::max();

  MemoryArena() = default;
  MemoryArena(const MemoryArena&) = delete;
  MemoryArena& operator=(const MemoryArena&) = delete;
  MemoryArena(MemoryArena&& other) noexcept;
  MemoryArena& operator=(MemoryArena&& other) noexcept;

  std::size_t Allocate(std::size_t bytes);
  void Release(std::size_t handle);
  void* Data(std::size_t handle);
  const void* Data(std::size_t handle) const;
  std::size_t Size(std::size_t handle) const;
  bool IsLive(std::size_t handle) const;

  std::size_t LiveRegions() const;
  std::size_t LiveBytes() const;
  std::size_t ReservedBytes() const;
  std::size_t PeakBytes() const;
  std::size_t AllocationCount() const;
  std::size_t ReuseCount() const;

 private:
  struct Region {
    std::unique_ptr<char[]> storage;
    std::size_t capacity = 0;
    std::size_t requested = 0;
    bool in_use = false;
  };

  void* DataImpl(std::size_t handle) const;

  std::vector<std::unique_ptr<Region>> regions_;
  std::vector<std::size_t> free_regions_;
  std::size_t live_regions_ = 0;
  std::size_t live_bytes_ = 0;
  std::size_t reserved_bytes_ = 0;
  std::size_t peak_bytes_ = 0;
  std::size_t allocation_count_ = 0;
  std::size_t reuse_count_ = 0;
  mutable std::mutex mutex_;
};

class BufferReusePolicy {
 public:
  static BufferReusePolicy& Instance();
  void Set(bool reuse_released, bool lifo);
  bool ReuseReleased() const { return reuse_.load(); }
  bool Lifo() const { return lifo_.load(); }

 private:
  std::atomic<bool> reuse_{true};
  std::atomic<bool> lifo_{true};
};

// Tracks produced/consumed scratch-buffer keys for lifetime diagnostics.
class LifetimeAnalyzer {
 public:
  static LifetimeAnalyzer& Instance();

  void Produce(const std::string& key);
  void Consume(const std::string& key);
  std::vector<std::string> LiveKeys() const;
  std::size_t KeyCount() const;
  void Clear();

 private:
  struct Entry {
    bool produced = false;
    bool consumed = false;
  };
  std::map<std::string, Entry> entries_;
  mutable std::mutex mutex_;
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_MEMORY_PLAN_H_
