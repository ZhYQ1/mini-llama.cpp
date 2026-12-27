// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/layered_cache.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace mini_llama {

uint64_t CpuLayeredCache::NowMs() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

CpuLayeredCache::CpuLayeredCache(size_t capacity_bytes)
    : capacity_bytes_(capacity_bytes) {
  entries_ = new std::map<std::string, Entry>();
}

CpuLayeredCache::~CpuLayeredCache() { delete entries_; }

size_t CpuLayeredCache::Size() const { return used_bytes_; }

bool CpuLayeredCache::Contains(const std::string& key) const {
  if (entries_ == nullptr) {
    return false;
  }
  return entries_->find(key) != entries_->end();
}

void CpuLayeredCache::Get(const std::string& key, void* out) const {
  if (entries_ == nullptr || !Contains(key)) {
    throw std::runtime_error("cpu cache: unknown key");
  }
  const auto& e = (*entries_)[key];
  if (e.storage == nullptr) {
    throw std::runtime_error("cpu cache: empty entry");
  }
  std::memcpy(out, e.storage.get(), e.size);
}

void CpuLayeredCache::Put(const std::string& key, const void* value, size_t size,
                           size_t ttl_ms) {
  (void)ttl_ms;
  if (entries_ == nullptr) {
    entries_ = new std::map<std::string, Entry>();
  }
  auto it = entries_->find(key);
  if (it != entries_->end()) {
    used_bytes_ -= it->second.size;
    it->second.storage.reset(new char[size]);
    if (size > 0) {
      std::memcpy(it->second.storage.get(), value, size);
    }
    it->second.size = size;
    used_bytes_ += size;
    return;
  }
  if (used_bytes_ + size > capacity_bytes_) {
    EvictLru();
  }
  Entry e;
  e.storage.reset(new char[size]);
  if (size > 0) {
    std::memcpy(e.storage.get(), value, size);
  }
  e.size = size;
  e.ts = NowMs();
  e.used = true;
  entries_->emplace(key, std::move(e));
  used_bytes_ += size;
}

void CpuLayeredCache::EvictLru() {
  if (entries_ == nullptr || entries_->empty()) {
    return;
  }
  // Remove the entry with the smallest insertion timestamp (least recently
  // used approximation).
  auto it = entries_->begin();
  for (auto eit = entries_->begin(); eit != entries_->end(); ++eit) {
    if (eit->second.ts < it->second.ts) {
      it = eit;
    }
  }
  used_bytes_ -= it->second.size;
  entries_->erase(it);
}

}  // namespace mini_llama
