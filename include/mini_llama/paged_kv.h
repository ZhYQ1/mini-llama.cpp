// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_PAGED_KV_H_
#define INCLUDE_MINI_LLAMA_PAGED_KV_H_

#include <cstddef>
#include <memory>
#include <vector>

#include "mini_llama/kv_cache.h"

namespace mini_llama {

struct KvBlock {
  int refcount = 0;
  bool in_use = false;
};

// Physical KV block IDs with reference counting and O(1) LIFO reuse.
class KVBlockPool {
 public:
  explicit KVBlockPool(int block_count = 0, int kv_heads = 0, int head_dim = 0);
  KVBlockPool(const KVBlockPool&) = delete;
  KVBlockPool& operator=(const KVBlockPool&) = delete;
  KVBlockPool(KVBlockPool&&) noexcept = default;
  KVBlockPool& operator=(KVBlockPool&&) noexcept = default;

  int AllocateBlock();
  bool AcquireBlock(int block_id);
  int ReleaseBlock(int block_id);

  int FreeBlocks() const;
  int ActiveBlocks() const;
  bool HasFreeBlock() const;
  bool IsBlockInUse(int block_id) const;

 private:
  bool IsValid(int block_id) const;
  std::vector<KvBlock> blocks_;
  std::vector<int> free_blocks_;
  int active_blocks_ = 0;
};

struct PagedKvConfig {
  bool enable = false;
  int max_blocks = 0;  // 0 = enough blocks for the configured context window
  int block_size = 16;
};

// KV cache backed by fixed-size physical blocks. Paged mode allocates storage
// only when a layer first writes a position in the corresponding block.
class PagedKvCache : public KvCache {
 public:
  PagedKvCache() = default;
  PagedKvCache(int n_layers, int max_seq_len, int n_kv_heads, int head_dim,
               PagedKvConfig config = {});
  PagedKvCache(const PagedKvCache&) = delete;
  PagedKvCache& operator=(const PagedKvCache&) = delete;
  PagedKvCache(PagedKvCache&&) noexcept = default;
  PagedKvCache& operator=(PagedKvCache&&) noexcept = default;

  const PagedKvCache& GetCache() const { return *this; }

  void Write(int layer, int pos, const Tensor& k, const Tensor& v) override;
  const float* KeyPtr(int layer, int pos, int kv_head) const override;
  const float* ValuePtr(int layer, int pos, int kv_head) const override;

  // Drop KV positions at and after new_seq_len and release whole blocks.
  void Truncate(int new_seq_len);

  int FreeBlocks() const;
  int ActiveBlocks() const;
  bool HasFreeBlock() const;
  bool IsEnabled() const { return enabled_; }
  int BlockSize() const { return config_.block_size; }

  std::size_t AllocatedBytes() const;
  std::size_t PeakAllocatedBytes() const;
  std::size_t LogicalBytes() const;

 private:
  struct PhysicalBlock {
    std::unique_ptr<float[]> keys;
    std::unique_ptr<float[]> values;
  };

  void ValidatePosition(int layer, int pos, int kv_head = 0) const;
  int EnsureBlock(int layer, int pos);
  int FindBlock(int layer, int pos) const;
  void ReleaseBlock(int layer, int logical_block);
  const float* Ptr(int layer, int pos, int kv_head, bool key) const;

  int n_layers_ = 0;
  int max_seq_len_ = 0;
  int n_kv_heads_ = 0;
  int head_dim_ = 0;
  int blocks_per_layer_ = 0;
  PagedKvConfig config_;
  bool enabled_ = false;
  KVBlockPool pool_;
  std::vector<PhysicalBlock> physical_blocks_;
  std::vector<std::vector<int>> block_table_;
  std::size_t block_values_ = 0;
  std::size_t block_bytes_ = 0;
  std::size_t allocated_bytes_ = 0;
  std::size_t peak_allocated_bytes_ = 0;
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_PAGED_KV_H_
