// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/metrics.h"

#include <cmath>
#include <iomanip>
#include <sstream>

namespace mini_llama {

static size_t BytesToMb(size_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

std::string FormatMetricsReport(const BenchmarkResult& bench,
                                const ResourceMetrics& res) {
  std::ostringstream os;
  os << "== mini-llama performance / resource report ==\n";
  os << "timing:\n";
  os << "  prompt tokens        : " << bench.n_prompt_tokens << "\n";
  os << "  generated tokens     : " << bench.n_generated_tokens << "\n";
  os << "  prefill ms           : " << bench.prefill_ms << "\n";
  os << "  decode ms            : " << bench.decode_ms << "\n";
  os << "  total ms             : " << (bench.prefill_ms + bench.decode_ms)
     << "\n";
  os << "  prefill tok/s        : " << (bench.n_prompt_tokens > 0
                                           ? bench.n_prompt_tokens *
                                                   1000.0 / bench.prefill_ms
                                           : 0.0) << "\n";
  os << "  decode tok/s         : " << bench.decode_tokens_per_sec() << "\n";
  os << "  J/token             : " << res.j_per_token << "\n";
  os << "execution counters:\n";
  os << "  cuda calls           : " << res.cuda_calls << "\n";
  os << "  cuda fallbacks       : " << res.cuda_fallbacks << "\n";
  os << "  cpu attention fallback: " << res.cpu_attention_fallbacks << "\n";
  os << "  H2D copies / bytes  : " << res.host_to_device_copies
     << " / " << res.host_to_device_bytes << "\n";
  os << "  D2H copies / bytes  : " << res.device_to_host_copies << " / "
     << res.device_to_host_bytes << "\n";
  os << "memory:\n";
  os << "  peak memory (MB)     : " << BytesToMb(res.peak_memory_bytes) << "\n";
  os << "  weight bytes (MB)    : " << BytesToMb(res.weight_bytes) << "\n";
  os << "  f32 weight bytes (MB): " << BytesToMb(res.f32_weight_bytes)
     << "\n";
  os << "  quantized reduction %: " << res.quantized_reduction_pct << "\n";
  if (res.power_measured) {
    os << "power (mW)             : " << res.power_mw << "\n";
  }
  return os.str();
}

std::string FormatPerformanceRow(const PerformanceIndicator& ind) {
  std::ostringstream os;
  os << ind.prefill_tokens_per_sec << " / " << ind.decode_tokens_per_sec
     << " | weights " << ind.model_weight_mb << " | peak " << ind.peak_memory_mb
     << " | q-red " << ind.quantized_reduction_pct << " | J/token "
     << ind.j_per_token << " | power " << ind.power_mw << ind.power_measured
     << "\n";
  return os.str();
}

void FillPerformanceIndicator(PerformanceIndicator& ind,
                              const BenchmarkResult& bench,
                              const ResourceMetrics& res) {
  double total_ms = bench.prefill_ms + bench.decode_ms;

  ind.prefill_tokens_per_sec =
      (bench.n_prompt_tokens > 0 ? std::to_string(bench.n_prompt_tokens *
                                                 1000.0 / bench.prefill_ms)
                                   : "0");
  ind.decode_tokens_per_sec = std::to_string(bench.decode_tokens_per_sec());
  ind.model_weight_mb = std::to_string(BytesToMb(res.weight_bytes));
  ind.peak_memory_mb = std::to_string(BytesToMb(res.peak_memory_bytes));
  ind.quantized_reduction_pct = std::to_string(res.quantized_reduction_pct);
  // Energy per generated token: power (mW) x elapsed (ms) -> joule, divided by
  // the number of generated tokens. Reported only when power was measured.
  if (res.power_measured && bench.n_generated_tokens > 0 && total_ms > 0.0) {
    const double energy_j = res.power_mw * 1e-3 * (total_ms / 1000.0);
    std::ostringstream jtok;
    jtok << std::fixed << std::setprecision(6)
         << energy_j / static_cast<double>(bench.n_generated_tokens);
    ind.j_per_token = jtok.str();
  } else {
    ind.j_per_token = "n/a";
  }
  ind.power_mw = std::to_string(res.power_mw);
  ind.power_measured = res.power_measured ? "yes" : "no";
}

}  // namespace mini_llama
