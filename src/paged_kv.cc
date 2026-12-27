// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/paged_kv.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace mini_llama {

KVBlockPool::KVBlockPool(int block_count, int /*kv_heads*/, int /*head_dim*/)
    : blocks_(block_count > 0 ? static_cast<std::size_t>(block_count) : 0) {
  free_blocks_.reserve(blocks_.size());
  for (int i = static_cast<int>(blocks_.size()) - 1; i >= 0; --i) {
    free_blocks_.push_back(i);
  }
}

bool KVBlockPool::IsValid(int block_id) const {
  return block_id >= 0 && block_id < static_cast<int>(blocks_.size());
}

int KVBlockPool::AllocateBlock() {
  if (free_blocks_.empty()) {
    return -1;
  }
  const int block_id = free_blocks_.back();
  free_blocks_.pop_back();
  KvBlock& block = blocks_[block_id];
  block.refcount = 1;
  block.in_use = true;
  ++active_blocks_;
  return block_id;
}

bool KVBlockPool::AcquireBlock(int block_id) {
  if (!IsValid(block_id) || !blocks_[block_id].in_use) {
    return false;
  }
  ++blocks_[block_id].refcount;
  return true;
}

int KVBlockPool::ReleaseBlock(int block_id) {
  if (!IsValid(block_id) || !blocks_[block_id].in_use ||
      blocks_[block_id].refcount <= 0) {
    return -1;
  }
  KvBlock& block = blocks_[block_id];
  --block.refcount;
  if (block.refcount == 0) {
    block.in_use = false;
    free_blocks_.push_back(block_id);
    --active_blocks_;
  }
  return block.refcount;
}

int KVBlockPool::FreeBlocks() const {
  return static_cast<int>(free_blocks_.size());
}

int KVBlockPool::ActiveBlocks() const { return active_blocks_; }

bool KVBlockPool::HasFreeBlock() const { return !free_blocks_.empty(); }

bool KVBlockPool::IsBlockInUse(int block_id) const {
  return IsValid(block_id) && blocks_[block_id].in_use;
}

PagedKvCache::PagedKvCache(int n_layers, int max_seq_len, int n_kv_heads,
                           int head_dim, PagedKvConfig config)
    : n_layers_(n_layers),
      max_seq_len_(max_seq_len),
      n_kv_heads_(n_kv_heads),
      head_dim_(head_dim),
      config_(std::move(config)),
      enabled_(config_.enable) {
  if (!enabled_) {
    KvCache::operator=(KvCache(n_layers, max_seq_len, n_kv_heads, head_dim));
    return;
  }
  if (n_layers <= 0 || max_seq_len <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
    throw std::invalid_argument("PagedKvCache dimensions must be positive");
  }
  if (config_.block_size <= 0) {
    throw std::invalid_argument("PagedKvCache block_size must be positive");
  }

  blocks_per_layer_ =
      (max_seq_len_ + config_.block_size - 1) / config_.block_size;
  const int required_blocks = n_layers_ * blocks_per_layer_;
  const int physical_block_count = config_.max_blocks > 0
                                       ? std::min(config_.max_blocks,
                                                  required_blocks)
                                       : required_blocks;
  pool_ = KVBlockPool(physical_block_count, n_kv_heads, head_dim);
  physical_blocks_.resize(static_cast<std::size_t>(physical_block_count));
  block_table_.resize(
      static_cast<std::size_t>(n_layers_),
      std::vector<int>(static_cast<std::size_t>(blocks_per_layer_), -1));

  keys.shape = {n_layers_, max_seq_len_, n_kv_heads_, head_dim_};
  values.shape = keys.shape;
  block_values_ = static_cast<std::size_t>(config_.block_size) *
                  static_cast<std::size_t>(n_kv_heads_) *
                  static_cast<std::size_t>(head_dim_);
  block_bytes_ = 2 * block_values_ * sizeof(float);
}

void PagedKvCache::ValidatePosition(int layer, int pos, int kv_head) const {
  if (layer < 0 || layer >= n_layers_) {
    throw std::out_of_range("PagedKvCache layer out of range");
  }
  if (pos < 0 || pos >= max_seq_len_) {
    throw std::out_of_range("PagedKvCache position out of range");
  }
  if (kv_head < 0 || kv_head >= n_kv_heads_) {
    throw std::out_of_range("PagedKvCache head out of range");
  }
}

int PagedKvCache::FindBlock(int layer, int pos) const {
  const int logical_block = pos / config_.block_size;
  return block_table_[layer][logical_block];
}

int PagedKvCache::EnsureBlock(int layer, int pos) {
  const int logical_block = pos / config_.block_size;
  int& block_id = block_table_[layer][logical_block];
  if (block_id >= 0) {
    return block_id;
  }

  auto block_keys = std::make_unique<float[]>(block_values_);
  auto block_values = std::make_unique<float[]>(block_values_);
  const int new_block_id = pool_.AllocateBlock();
  if (new_block_id < 0) {
    throw std::runtime_error(
        "PagedKvCache physical block pool exhausted; increase max_blocks or "
        "shorten the context");
  }
  PhysicalBlock& block = physical_blocks_[new_block_id];
  block.keys = std::move(block_keys);
  block.values = std::move(block_values);
  block_id = new_block_id;
  allocated_bytes_ += block_bytes_;
  peak_allocated_bytes_ = std::max(peak_allocated_bytes_, allocated_bytes_);
  return new_block_id;
}

void PagedKvCache::Write(int layer, int pos, const Tensor& k, const Tensor& v) {
  if (!enabled_) {
    KvCache::Write(layer, pos, k, v);
    return;
  }
  ValidatePosition(layer, pos);
  if (k.num_dims() != 2 || v.num_dims() != 2 || k.shape != v.shape ||
      k.shape[0] != n_kv_heads_ || k.shape[1] != head_dim_) {
    throw std::out_of_range(
        "PagedKvCache::Write expected matching [n_kv_heads, head_dim] tensors");
  }

  PhysicalBlock& block = physical_blocks_[EnsureBlock(layer, pos)];
  const int slot = pos % config_.block_size;
  const std::size_t slot_offset =
      static_cast<std::size_t>(slot) * n_kv_heads_ * head_dim_;
  for (int h = 0; h < n_kv_heads_; ++h) {
    const std::size_t offset = slot_offset + h * head_dim_;
    std::memcpy(block.keys.get() + offset, k.data.data() + h * head_dim_,
                head_dim_ * sizeof(float));
    std::memcpy(block.values.get() + offset, v.data.data() + h * head_dim_,
                head_dim_ * sizeof(float));
  }
}

const float* PagedKvCache::Ptr(int layer, int pos, int kv_head, bool key) const {
  ValidatePosition(layer, pos, kv_head);
  const int block_id = FindBlock(layer, pos);
  if (block_id < 0) {
    throw std::logic_error("PagedKvCache position has not been written");
  }
  const PhysicalBlock& block = physical_blocks_[block_id];
  const int slot = pos % config_.block_size;
  const std::size_t offset =
      (static_cast<std::size_t>(slot) * n_kv_heads_ + kv_head) * head_dim_;
  return (key ? block.keys.get() : block.values.get()) + offset;
}

const float* PagedKvCache::KeyPtr(int layer, int pos, int kv_head) const {
  return enabled_ ? Ptr(layer, pos, kv_head, true)
                  : KvCache::KeyPtr(layer, pos, kv_head);
}

const float* PagedKvCache::ValuePtr(int layer, int pos, int kv_head) const {
  return enabled_ ? Ptr(layer, pos, kv_head, false)
                  : KvCache::ValuePtr(layer, pos, kv_head);
}

void PagedKvCache::ReleaseBlock(int layer, int logical_block) {
  int& block_id = block_table_[layer][logical_block];
  if (block_id < 0) {
    return;
  }
  const int old_block_id = block_id;
  block_id = -1;
  if (pool_.ReleaseBlock(old_block_id) != 0) {
    throw std::logic_error("PagedKvCache block has unexpected references");
  }
  PhysicalBlock& block = physical_blocks_[old_block_id];
  block.keys.reset();
  block.values.reset();
  allocated_bytes_ -= block_bytes_;
}

void PagedKvCache::Truncate(int new_seq_len) {
  if (new_seq_len < 0 || new_seq_len > max_seq_len_) {
    throw std::out_of_range("PagedKvCache truncate position out of range");
  }
  if (!enabled_ || new_seq_len == max_seq_len_) {
    return;
  }

  const int first_block = new_seq_len / config_.block_size;
  const int first_slot = new_seq_len % config_.block_size;
  for (int layer = 0; layer < n_layers_; ++layer) {
    if (first_slot > 0) {
      const int block_id = block_table_[layer][first_block];
      if (block_id >= 0) {
        PhysicalBlock& block = physical_blocks_[block_id];
        for (int slot = first_slot; slot < config_.block_size; ++slot) {
          const std::size_t offset =
              static_cast<std::size_t>(slot) * n_kv_heads_ * head_dim_;
          std::fill_n(block.keys.get() + offset,
                      static_cast<std::size_t>(n_kv_heads_) * head_dim_, 0.0f);
          std::fill_n(block.values.get() + offset,
                      static_cast<std::size_t>(n_kv_heads_) * head_dim_, 0.0f);
        }
      }
    }
    const int first_released_block = first_block + (first_slot > 0 ? 1 : 0);
    for (int logical_block = first_released_block;
         logical_block < blocks_per_layer_; ++logical_block) {
      ReleaseBlock(layer, logical_block);
    }
  }
}

int PagedKvCache::FreeBlocks() const { return enabled_ ? pool_.FreeBlocks() : 0; }

int PagedKvCache::ActiveBlocks() const {
  return enabled_ ? pool_.ActiveBlocks() : 0;
}

bool PagedKvCache::HasFreeBlock() const {
  return enabled_ && pool_.HasFreeBlock();
}

std::size_t PagedKvCache::AllocatedBytes() const {
  if (!enabled_) {
    return (keys.size() + values.size()) * sizeof(float);
  }
  return allocated_bytes_;
}

std::size_t PagedKvCache::PeakAllocatedBytes() const {
  return enabled_ ? peak_allocated_bytes_ : AllocatedBytes();
}

std::size_t PagedKvCache::LogicalBytes() const {
  return 2 * static_cast<std::size_t>(n_layers_) *
         static_cast<std::size_t>(max_seq_len_) *
         static_cast<std::size_t>(n_kv_heads_) *
         static_cast<std::size_t>(head_dim_) * sizeof(float);
}

}  // namespace mini_llama
