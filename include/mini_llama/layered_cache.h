// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_LAYERED_CACHE_H_
#define INCLUDE_MINI_LLAMA_LAYERED_CACHE_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace mini_llama {

// Hierarchical (CPU + device) cache interface for read-heavy intermediate
// data (weights, KV fragments). A device cache would push data to the
// accelerator; this build provides a CPU-backed cache and an disabled device
// placeholder for future NPU/mobile-GPU delegation.
class LayeredCache {
 public:
  virtual ~LayeredCache() = default;
  virtual bool Enabled() const = 0;
  virtual size_t Size() const = 0;
  virtual size_t Capacity() const = 0;
  virtual bool Contains(const std::string& key) const = 0;
  virtual void Get(const std::string& key, void* out) const = 0;
  virtual void Put(const std::string& key, const void* value, size_t size,
                   size_t ttl_ms = 0) = 0;
};

// CPU-backed hierarchical cache with a size budget; evicts oldest LRU entry
// when capacity is exceeded.
class CpuLayeredCache : public LayeredCache {
 public:
  CpuLayeredCache(size_t capacity_bytes);
  ~CpuLayeredCache();

  bool Enabled() const override { return enabled_; }
  size_t Size() const override;
  size_t Capacity() const override { return capacity_bytes_; }
  bool Contains(const std::string& key) const override;
  void Get(const std::string& key, void* out) const override;
  void Put(const std::string& key, const void* value, size_t size,
           size_t ttl_ms = 0) override;

 private:
  struct Entry {
    std::unique_ptr<char[]> storage;
    size_t size = 0;
    size_t ts = 0;  // monotonic insert timestamp
    bool used = false;
  };
  std::map<std::string, Entry>* entries_ = nullptr;
  size_t capacity_bytes_ = 0;
  size_t used_bytes_ = 0;
  bool enabled_ = true;
  void EvictLru();
  static uint64_t NowMs();

  CpuLayeredCache() = default;
};

// Device placeholder cache (no device access in this build). Enabled only when
// a device delegate is available; otherwise unused.
class DeviceLayeredCache : public LayeredCache {
 public:
  explicit DeviceLayeredCache(bool enabled = false)
      : enabled_(enabled),
        entry_index_(new std::map<std::string, size_t>()) {}
  bool Enabled() const override { return enabled_; }
  size_t Size() const override { return host_size_; }
  size_t Capacity() const override { return capacity_; }
  bool Contains(const std::string& key) const override {
    return entry_index_->find(key) != entry_index_->end();
  }
  void Get(const std::string& key, void* out) const override {
    if (entry_index_->find(key) == entry_index_->end()) {
      throw std::runtime_error("device cache: unknown key");
    }
    (void)out;
  }
  void Put(const std::string& key, const void* value, size_t size,
           size_t ttl_ms = 0) override {
    (void)value;
    (void)ttl_ms;
    throw std::runtime_error("device cache: device path not implemented");
  }

 private:
  bool enabled_ = false;
  size_t host_size_ = 0;
  size_t capacity_ = 0;
  std::map<std::string, size_t>* entry_index_ = nullptr;
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_LAYERED_CACHE_H_
