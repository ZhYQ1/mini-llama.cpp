// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_METRICS_H_
#define INCLUDE_MINI_LLAMA_METRICS_H_

#include <string>

#include "mini_llama/debug.h"

namespace mini_llama {

// Resource and execution metrics collected during a run, used by the
// performance / correctness reporting (M5).
struct ResourceMetrics {
  // Execution counters
  size_t cuda_calls = 0;
  size_t cuda_fallbacks = 0;       // weights not uploaded -> CPU linear
  size_t cpu_attention_fallbacks = 0;
  size_t host_to_device_copies = 0;
  size_t device_to_host_copies = 0;
  size_t host_to_device_bytes = 0;
  size_t device_to_host_bytes = 0;

  // Memory footprint
  size_t peak_memory_bytes = 0;    // peak RSS / allocation bytes
  size_t weight_bytes = 0;         // model weights in current format
  size_t f32_weight_bytes = 0;     // weights if stored as F32
  size_t quantized_reduction_pct = 0.0;  // percent reduction vs F32

  // Resource (power) measurement; power is only available on some platforms.
  double power_mw = 0.0;
  bool power_measured = false;

  // J/token derived from timing.
  double j_per_token = 0.0;
};

// Human-readable report combining timing and resource metrics.
std::string FormatMetricsReport(const BenchmarkResult& bench,
                                const ResourceMetrics& res);

// Fill a performance indicator struct (README table) from a run.
struct PerformanceIndicator {
  std::string prefill_tokens_per_sec;
  std::string decode_tokens_per_sec;
  std::string model_weight_mb;
  std::string peak_memory_mb;
  std::string quantized_reduction_pct;
  std::string j_per_token;
  std::string power_mw;
  std::string power_measured;
};

// One-line table row for the README performance indicator section.
std::string FormatPerformanceRow(const PerformanceIndicator& ind);

void FillPerformanceIndicator(PerformanceIndicator& ind,
                              const BenchmarkResult& bench,
                              const ResourceMetrics& res);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_METRICS_H_
