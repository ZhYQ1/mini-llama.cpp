// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "tests/test_main.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_llama/context.h"
#include "mini_llama/forward.h"
#include "mini_llama/layered_cache.h"
#include "mini_llama/loader.h"
#include "mini_llama/memory_plan.h"
#include "mini_llama/paged_kv.h"
#include "mini_llama/tensor.h"

using mini_llama::CpuLayeredCache;
using mini_llama::DeviceLayeredCache;
using mini_llama::KVBlockPool;
using mini_llama::LifetimeAnalyzer;
using mini_llama::MemoryArena;
using mini_llama::MiniLlamaContext;
using mini_llama::PagedKvCache;
using mini_llama::PagedKvConfig;
using mini_llama::Tensor;

TEST("memory_arena_allocate_release_reuse", () {
  MemoryArena arena;
  auto h1 = arena.Allocate(128);
  MINI_LLAMA_ASSERT_TRUE(arena.IsLive(h1));
  MINI_LLAMA_ASSERT_EQ(arena.Size(h1), 128u);
  float* first = static_cast<float*>(arena.Data(h1));
  first[0] = 3.0f;

  auto h2 = arena.Allocate(128);
  MINI_LLAMA_ASSERT_EQ(arena.LiveRegions(), 2u);
  MINI_LLAMA_ASSERT_EQ(arena.PeakBytes(), 256u);
  MINI_LLAMA_ASSERT_EQ(arena.LiveBytes(), 256u);
  MINI_LLAMA_ASSERT_EQ(first, static_cast<float*>(arena.Data(h1)),
                       "live storage remains stable");
  MINI_LLAMA_ASSERT_NEAR(first[0], 3.0f, 1e-6f);

  arena.Release(h1);
  arena.Release(h2);
  MINI_LLAMA_ASSERT_FALSE(arena.IsLive(h1));
  MINI_LLAMA_ASSERT_EQ(arena.LiveRegions(), 0u);
  MINI_LLAMA_ASSERT_EQ(arena.LiveBytes(), 0u);

  auto h3 = arena.Allocate(64);
  MINI_LLAMA_ASSERT_EQ(h3, h2, "most recently released region is reused");
  MINI_LLAMA_ASSERT_EQ(arena.Size(h3), 64u);
  MINI_LLAMA_ASSERT_EQ(arena.LiveRegions(), 1u);
  MINI_LLAMA_ASSERT_EQ(arena.ReservedBytes(), 256u);
  MINI_LLAMA_ASSERT_EQ(arena.PeakBytes(), 256u);
  MINI_LLAMA_ASSERT_EQ(arena.AllocationCount(), 2u);
  MINI_LLAMA_ASSERT_EQ(arena.ReuseCount(), 1u);
  arena.Release(h3);
});

TEST("memory_arena_reuse_policy_disabled", () {
  mini_llama::BufferReusePolicy::Instance().Set(false, true);
  MemoryArena arena;
  auto h1 = arena.Allocate(128);
  arena.Release(h1);
  auto h2 = arena.Allocate(64);
  MINI_LLAMA_ASSERT_TRUE(arena.IsLive(h2));
  MINI_LLAMA_ASSERT_FALSE(h2 == h1, "no reuse when policy disabled");
  MINI_LLAMA_ASSERT_EQ(arena.ReservedBytes(), 192u);
  arena.Release(h2);
  mini_llama::BufferReusePolicy::Instance().Set(true, true);
});

TEST("lifetime_analyzer_live_keys", () {
  LifetimeAnalyzer& analyzer = LifetimeAnalyzer::Instance();
  analyzer.Clear();
  analyzer.Produce("attention.scores");
  analyzer.Produce("attention.probs");
  analyzer.Consume("attention.scores");
  auto live = analyzer.LiveKeys();
  MINI_LLAMA_ASSERT_EQ(live.size(), 1u);
  MINI_LLAMA_ASSERT_EQ(live[0], std::string("attention.probs"));
  MINI_LLAMA_ASSERT_EQ(analyzer.KeyCount(), 2u);
  analyzer.Clear();
});

TEST("kv_block_pool_allocate_refcount_release", () {
  KVBlockPool pool(4, 4, 4);
  MINI_LLAMA_ASSERT_EQ(pool.AllocateBlock(), 0);
  MINI_LLAMA_ASSERT_EQ(pool.AllocateBlock(), 1);
  MINI_LLAMA_ASSERT_EQ(pool.AllocateBlock(), 2);
  MINI_LLAMA_ASSERT_EQ(pool.AllocateBlock(), 3);
  MINI_LLAMA_ASSERT_EQ(pool.AllocateBlock(), -1, "pool full");
  MINI_LLAMA_ASSERT_TRUE(pool.IsBlockInUse(0));
  MINI_LLAMA_ASSERT_EQ(pool.FreeBlocks(), 0);

  MINI_LLAMA_ASSERT_TRUE(pool.AcquireBlock(0));
  MINI_LLAMA_ASSERT_EQ(pool.ReleaseBlock(0), 1);
  MINI_LLAMA_ASSERT_TRUE(pool.IsBlockInUse(0));
  MINI_LLAMA_ASSERT_EQ(pool.ReleaseBlock(0), 0);
  MINI_LLAMA_ASSERT_FALSE(pool.IsBlockInUse(0));
  MINI_LLAMA_ASSERT_EQ(pool.ReleaseBlock(0), -1, "over-release rejected");
});

TEST("kv_block_pool_reuse_after_release", () {
  KVBlockPool pool(2, 2, 2);
  MINI_LLAMA_ASSERT_EQ(pool.AllocateBlock(), 0);
  MINI_LLAMA_ASSERT_EQ(pool.AllocateBlock(), 1);
  MINI_LLAMA_ASSERT_EQ(pool.ReleaseBlock(0), 0);
  MINI_LLAMA_ASSERT_EQ(pool.AllocateBlock(), 0, "released block reused first");
  MINI_LLAMA_ASSERT_EQ(pool.FreeBlocks(), 0);
  MINI_LLAMA_ASSERT_FALSE(pool.HasFreeBlock());
});

TEST("paged_kv_default_off_equals_plain", () {
  PagedKvCache cache(2, 64, 4, 8, PagedKvConfig{});
  MINI_LLAMA_ASSERT_FALSE(cache.IsEnabled());
  cache.Write(0, 0, mini_llama::MakeTensor2D(4, 8),
              mini_llama::MakeTensor2D(4, 8));
  const auto& plain = cache.GetCache();
  MINI_LLAMA_ASSERT_EQ(plain.keys.num_dims(), 4);
  MINI_LLAMA_ASSERT_EQ(plain.values.num_dims(), 4);
  MINI_LLAMA_ASSERT_EQ(cache.FreeBlocks(), 0);
  MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), 0);
  MINI_LLAMA_ASSERT_EQ(cache.AllocatedBytes(), cache.LogicalBytes());
});

TEST("paged_kv_allocates_across_blocks_and_reads_back", () {
  PagedKvConfig config;
  config.enable = true;
  config.block_size = 2;
  PagedKvCache cache(2, 8, 2, 3, config);
  MINI_LLAMA_ASSERT_EQ(cache.AllocatedBytes(), 0u);
  MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), 0);

  for (int pos = 0; pos < 3; ++pos) {
    Tensor k({2, 3}, 0.0f);
    Tensor v({2, 3}, 0.0f);
    for (int i = 0; i < 6; ++i) {
      k[i] = static_cast<float>(pos * 10 + i + 1);
      v[i] = static_cast<float>(100 + pos * 10 + i);
    }
    cache.Write(0, pos, k, v);
    MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), pos < 2 ? 1 : 2);
  }
  cache.Write(1, 2, mini_llama::MakeTensor2D(2, 3, 7.0f),
              mini_llama::MakeTensor2D(2, 3, 9.0f));
  MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), 3);
  MINI_LLAMA_ASSERT_EQ(cache.AllocatedBytes(), 3 * 2 * 2 * 2 * 3 * sizeof(float));
  MINI_LLAMA_ASSERT_TRUE(cache.AllocatedBytes() < cache.LogicalBytes());
  MINI_LLAMA_ASSERT_NEAR(cache.KeyPtr(0, 0, 1)[2], 6.0f, 1e-6f);
  MINI_LLAMA_ASSERT_NEAR(cache.ValuePtr(0, 1, 0)[0], 110.0f, 1e-6f);
  MINI_LLAMA_ASSERT_NEAR(cache.KeyPtr(0, 2, 1)[1], 25.0f, 1e-6f);
  MINI_LLAMA_ASSERT_NEAR(cache.ValuePtr(1, 2, 1)[2], 9.0f, 1e-6f);

  bool threw = false;
  try {
    cache.KeyPtr(1, 0, 0);
  } catch (const std::logic_error&) {
    threw = true;
  }
  MINI_LLAMA_ASSERT_TRUE(threw, "unallocated positions do not expose storage");
});

TEST("paged_kv_truncate_releases_whole_blocks", () {
  PagedKvConfig config;
  config.enable = true;
  config.block_size = 2;
  PagedKvCache cache(1, 8, 1, 2, config);
  for (int pos = 0; pos < 6; ++pos) {
    cache.Write(0, pos, mini_llama::MakeTensor2D(1, 2, pos + 1.0f),
                mini_llama::MakeTensor2D(1, 2, pos + 11.0f));
  }
  MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), 3);
  const std::size_t allocated = cache.AllocatedBytes();
  cache.Truncate(4);
  MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), 2);
  MINI_LLAMA_ASSERT_TRUE(cache.AllocatedBytes() < allocated);
  MINI_LLAMA_ASSERT_EQ(cache.PeakAllocatedBytes(), allocated);
  MINI_LLAMA_ASSERT_NEAR(cache.KeyPtr(0, 3, 0)[0], 4.0f, 1e-6f);

  cache.Truncate(3);
  MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), 2, "partial block stays resident");
  MINI_LLAMA_ASSERT_NEAR(cache.KeyPtr(0, 2, 0)[0], 3.0f, 1e-6f);
  MINI_LLAMA_ASSERT_NEAR(cache.KeyPtr(0, 3, 0)[0], 0.0f, 1e-6f);

  cache.Truncate(2);
  MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), 1);
  cache.Write(0, 2, mini_llama::MakeTensor2D(1, 2, 33.0f),
              mini_llama::MakeTensor2D(1, 2, 44.0f));
  MINI_LLAMA_ASSERT_EQ(cache.ActiveBlocks(), 2);
  MINI_LLAMA_ASSERT_NEAR(cache.KeyPtr(0, 2, 0)[0], 33.0f, 1e-6f);
});

TEST("paged_kv_small_pool_reports_exhaustion", () {
  PagedKvConfig config;
  config.enable = true;
  config.max_blocks = 1;
  config.block_size = 2;
  PagedKvCache cache(1, 8, 1, 2, config);
  cache.Write(0, 0, mini_llama::MakeTensor2D(1, 2),
              mini_llama::MakeTensor2D(1, 2));
  bool threw = false;
  try {
    cache.Write(0, 2, mini_llama::MakeTensor2D(1, 2),
                mini_llama::MakeTensor2D(1, 2));
  } catch (const std::runtime_error&) {
    threw = true;
  }
  MINI_LLAMA_ASSERT_TRUE(threw);
});

TEST("paged_kv_forward_matches_contiguous_and_reuses_arena", () {
  mini_llama::MiniLlamaModel model = mini_llama::LoadModel(
      "models/tiny/model.json", "models/tiny/model.bin");
  MINI_LLAMA_ASSERT_TRUE(model.loaded, model.load_error);
  MiniLlamaContext contiguous(&model);
  PagedKvConfig config;
  config.enable = true;
  config.block_size = 3;
  MiniLlamaContext paged(&model, config);
  const std::vector<int> tokens = {1, 2, 3, 4, 5, 6};
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    contiguous.pos = static_cast<int>(i);
    paged.pos = static_cast<int>(i);
    Tensor expected = mini_llama::ForwardToken(contiguous, model, tokens[i]);
    Tensor actual = mini_llama::ForwardToken(paged, model, tokens[i]);
    MINI_LLAMA_ASSERT_EQ(expected.shape, actual.shape);
    for (std::size_t j = 0; j < expected.size(); ++j) {
      MINI_LLAMA_ASSERT_NEAR(actual.data[j], expected.data[j], 1e-6f);
    }
  }
  MINI_LLAMA_ASSERT_TRUE(paged.kv_cache.ActiveBlocks() > 0);
  MINI_LLAMA_ASSERT_TRUE(paged.kv_cache.AllocatedBytes() <
                         paged.kv_cache.LogicalBytes());
  MINI_LLAMA_ASSERT_TRUE(paged.workspace.ReuseCount() > 0);
  MINI_LLAMA_ASSERT_EQ(paged.workspace.LiveRegions(), 0u);
});

TEST("cpu_layered_cache_put_get_contains", () {
  CpuLayeredCache cache(1024);
  float val = 3.25f;
  char buf[sizeof(float)];
  std::memcpy(buf, &val, sizeof(val));
  cache.Put("k", buf, sizeof(val));
  MINI_LLAMA_ASSERT_TRUE(cache.Contains("k"));
  MINI_LLAMA_ASSERT_EQ(cache.Size(), sizeof(val));
  float out = 0.0f;
  cache.Get("k", &out);
  MINI_LLAMA_ASSERT_NEAR(out, val, 1e-5f);
});

TEST("cpu_layered_cache_capacity_eviction", () {
  CpuLayeredCache cache(64);
  char small[32];
  for (int i = 0; i < 10; ++i) {
    std::memset(small, 0, sizeof(small));
    cache.Put(std::string("k") + std::to_string(i), small, sizeof(small));
  }
  MINI_LLAMA_ASSERT_TRUE(cache.Size() <= 64);
});

TEST("device_layered_cache_unknown_key_throws", () {
  DeviceLayeredCache disabled(false);
  MINI_LLAMA_ASSERT_FALSE(disabled.Enabled());
  bool threw = false;
  try {
    disabled.Get("missing", nullptr);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  MINI_LLAMA_ASSERT_TRUE(threw);
});

TEST("device_layered_cache_enabled_stores_nothing", () {
  DeviceLayeredCache enabled(true);
  MINI_LLAMA_ASSERT_TRUE(enabled.Enabled());
  bool threw = false;
  try {
    enabled.Put("k", nullptr, 0);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  MINI_LLAMA_ASSERT_TRUE(threw);
});
