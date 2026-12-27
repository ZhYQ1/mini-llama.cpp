// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/memory_plan.h"

#include <algorithm>
#include <new>
#include <stdexcept>
#include <utility>

namespace mini_llama {

MemoryArena::MemoryArena(MemoryArena&& other) noexcept {
  std::lock_guard<std::mutex> lock(other.mutex_);
  regions_ = std::move(other.regions_);
  free_regions_ = std::move(other.free_regions_);
  live_regions_ = other.live_regions_;
  live_bytes_ = other.live_bytes_;
  reserved_bytes_ = other.reserved_bytes_;
  peak_bytes_ = other.peak_bytes_;
  allocation_count_ = other.allocation_count_;
  reuse_count_ = other.reuse_count_;
  other.live_regions_ = 0;
  other.live_bytes_ = 0;
  other.reserved_bytes_ = 0;
  other.peak_bytes_ = 0;
  other.allocation_count_ = 0;
  other.reuse_count_ = 0;
}

MemoryArena& MemoryArena::operator=(MemoryArena&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  std::scoped_lock lock(mutex_, other.mutex_);
  regions_ = std::move(other.regions_);
  free_regions_ = std::move(other.free_regions_);
  live_regions_ = other.live_regions_;
  live_bytes_ = other.live_bytes_;
  reserved_bytes_ = other.reserved_bytes_;
  peak_bytes_ = other.peak_bytes_;
  allocation_count_ = other.allocation_count_;
  reuse_count_ = other.reuse_count_;
  other.live_regions_ = 0;
  other.live_bytes_ = 0;
  other.reserved_bytes_ = 0;
  other.peak_bytes_ = 0;
  other.allocation_count_ = 0;
  other.reuse_count_ = 0;
  return *this;
}

std::size_t MemoryArena::Allocate(std::size_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto& policy = BufferReusePolicy::Instance();
  if (policy.ReuseReleased()) {
    if (policy.Lifo()) {
      for (auto it = free_regions_.rbegin(); it != free_regions_.rend(); ++it) {
        Region* region = regions_[*it].get();
        if (region->capacity >= bytes) {
          const std::size_t handle = *it;
          free_regions_.erase(std::next(it).base());
          region->requested = bytes;
          region->in_use = true;
          ++live_regions_;
          live_bytes_ += region->capacity;
          peak_bytes_ = std::max(peak_bytes_, live_bytes_);
          ++reuse_count_;
          return handle;
        }
      }
    } else {
      for (auto it = free_regions_.begin(); it != free_regions_.end(); ++it) {
        Region* region = regions_[*it].get();
        if (region->capacity >= bytes) {
          const std::size_t handle = *it;
          free_regions_.erase(it);
          region->requested = bytes;
          region->in_use = true;
          ++live_regions_;
          live_bytes_ += region->capacity;
          peak_bytes_ = std::max(peak_bytes_, live_bytes_);
          ++reuse_count_;
          return handle;
        }
      }
    }
  }

  std::unique_ptr<char[]> storage;
  if (bytes > 0) {
    storage.reset(new (std::nothrow) char[bytes]);
    if (!storage) {
      return kInvalidHandle;
    }
  }

  try {
    auto region = std::make_unique<Region>();
    region->storage = std::move(storage);
    region->capacity = bytes;
    region->requested = bytes;
    region->in_use = true;
    const std::size_t handle = regions_.size();
    regions_.push_back(std::move(region));
    ++live_regions_;
    live_bytes_ += bytes;
    reserved_bytes_ += bytes;
    peak_bytes_ = std::max(peak_bytes_, live_bytes_);
    ++allocation_count_;
    return handle;
  } catch (const std::bad_alloc&) {
    return kInvalidHandle;
  }
}

void MemoryArena::Release(std::size_t handle) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (handle >= regions_.size()) {
    throw std::out_of_range("memory arena: invalid region handle");
  }
  Region& region = *regions_[handle];
  if (!region.in_use) {
    throw std::logic_error("memory arena: region released twice");
  }
  region.in_use = false;
  region.requested = 0;
  --live_regions_;
  live_bytes_ -= region.capacity;
  if (BufferReusePolicy::Instance().ReuseReleased()) {
    free_regions_.push_back(handle);
  }
}

void* MemoryArena::DataImpl(std::size_t handle) const {
  if (handle >= regions_.size() || !regions_[handle]->in_use) {
    throw std::out_of_range("memory arena: region is not live");
  }
  return regions_[handle]->storage.get();
}

void* MemoryArena::Data(std::size_t handle) {
  std::lock_guard<std::mutex> lock(mutex_);
  return DataImpl(handle);
}

const void* MemoryArena::Data(std::size_t handle) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return DataImpl(handle);
}

std::size_t MemoryArena::Size(std::size_t handle) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (handle >= regions_.size() || !regions_[handle]->in_use) {
    throw std::out_of_range("memory arena: region is not live");
  }
  return regions_[handle]->requested;
}

bool MemoryArena::IsLive(std::size_t handle) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return handle < regions_.size() && regions_[handle]->in_use;
}

std::size_t MemoryArena::LiveRegions() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return live_regions_;
}

std::size_t MemoryArena::LiveBytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return live_bytes_;
}

std::size_t MemoryArena::ReservedBytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return reserved_bytes_;
}

std::size_t MemoryArena::PeakBytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return peak_bytes_;
}

std::size_t MemoryArena::AllocationCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return allocation_count_;
}

std::size_t MemoryArena::ReuseCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return reuse_count_;
}

BufferReusePolicy& BufferReusePolicy::Instance() {
  static BufferReusePolicy policy;
  return policy;
}

void BufferReusePolicy::Set(bool reuse_released, bool lifo) {
  reuse_.store(reuse_released);
  lifo_.store(lifo);
}

LifetimeAnalyzer& LifetimeAnalyzer::Instance() {
  static LifetimeAnalyzer analyzer;
  return analyzer;
}

void LifetimeAnalyzer::Produce(const std::string& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  Entry& entry = entries_[key];
  entry.produced = true;
  entry.consumed = false;
}

void LifetimeAnalyzer::Consume(const std::string& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  entries_[key].consumed = true;
}

std::vector<std::string> LifetimeAnalyzer::LiveKeys() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::string> live;
  for (const auto& kv : entries_) {
    if (kv.second.produced && !kv.second.consumed) {
      live.push_back(kv.first);
    }
  }
  return live;
}

std::size_t LifetimeAnalyzer::KeyCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return entries_.size();
}

void LifetimeAnalyzer::Clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  entries_.clear();
}

}  // namespace mini_llama
