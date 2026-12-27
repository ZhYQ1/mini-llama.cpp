// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "tests/test_main.h"

#include "mini_llama/debug.h"
#include "mini_llama/metrics.h"

using mini_llama::BenchmarkResult;
using mini_llama::FillPerformanceIndicator;
using mini_llama::PerformanceIndicator;
using mini_llama::ResourceMetrics;

TEST("metrics_report_contains_timing_and_memory", () {
  BenchmarkResult bench;
  bench.n_prompt_tokens = 10;
  bench.n_generated_tokens = 32;
  bench.prefill_ms = 50.0;
  bench.decode_ms = 100.0;
  ResourceMetrics res;
  res.cuda_calls = 42;
  res.cuda_fallbacks = 3;
  res.peak_memory_bytes = 256 * 1024 * 1024;
  res.weight_bytes = 512 * 1024 * 1024;
  res.f32_weight_bytes = 1024 * 1024 * 1024;
  res.quantized_reduction_pct = 50.0;
  res.j_per_token = 1.5;

  auto report = mini_llama::FormatMetricsReport(bench, res);
  MINI_LLAMA_ASSERT_TRUE(report.find("prefill ms") != std::string::npos,
                         "report has prefill timing");
  MINI_LLAMA_ASSERT_TRUE(report.find("peak memory") != std::string::npos,
                         "report has peak memory");
  MINI_LLAMA_ASSERT_TRUE(report.find("cuda fallbacks") != std::string::npos,
                         "report has cuda fallback");
});

TEST("metrics_fill_performance_indicator", () {
  BenchmarkResult bench;
  bench.n_prompt_tokens = 10;
  bench.n_generated_tokens = 32;
  bench.prefill_ms = 50.0;
  bench.decode_ms = 100.0;
  ResourceMetrics res;
  res.weight_bytes = 512 * 1024 * 1024;
  res.peak_memory_bytes = 256 * 1024 * 1024;
  res.f32_weight_bytes = 1024 * 1024 * 1024;
  res.quantized_reduction_pct = 50.0;
  res.power_mw = 3.5;
  res.power_measured = true;

  PerformanceIndicator ind;
  FillPerformanceIndicator(ind, bench, res);
  // 3.5 mW over 150 ms = 5.25e-4 J total, / 32 tokens = 1.640625e-5 J/token.
  MINI_LLAMA_ASSERT_EQ(ind.j_per_token, "0.000016", "j/token from power");
  MINI_LLAMA_ASSERT_EQ(ind.model_weight_mb, "512", "weight mb");
  MINI_LLAMA_ASSERT_EQ(ind.peak_memory_mb, "256", "peak mb");
  MINI_LLAMA_ASSERT_EQ(ind.quantized_reduction_pct, "50", "q reduction %");
  MINI_LLAMA_ASSERT_EQ(ind.power_measured, "yes", "power measured");
  auto row = mini_llama::FormatPerformanceRow(ind);
  MINI_LLAMA_ASSERT_TRUE(row.find("J/token") != std::string::npos,
                         "row has J/token");
  MINI_LLAMA_ASSERT_TRUE(row.find("peak") != std::string::npos,
                         "row has peak memory");
});
