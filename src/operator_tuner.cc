// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/operator_tuner.h"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <utility>

namespace mini_llama {

namespace {

// Sorting / comparison cost: measured latency wins over the static estimate.
double CandidateCost(const KernelTuningCandidate& cand) {
  return cand.measured_ms >= 0.0 ? cand.measured_ms : cand.estimated_ms;
}

std::string FormatMs(double ms) {
  std::ostringstream os;
  os.precision(4);
  os << std::fixed << ms;
  return os.str();
}

}  // namespace

OperatorTuner& OperatorTuner::Instance() {
  static OperatorTuner tuner;
  return tuner;
}

std::string OperatorTuner::CacheKey(const std::string& op,
                                    const HardwareProfile& profile) {
  return op + "|" + profile.platform + "|" + HardwareKindName(profile.kind) +
         "|accel=" + (profile.has_accelerator ? "1" : "0") + "|" +
         std::to_string(profile.accelerator_memory_bytes);
}

void OperatorTuner::RegisterCandidate(const std::string& op,
                                      const KernelTuningCandidate& cand) {
  candidates_[op].push_back(cand);
  for (auto it = cache_.begin(); it != cache_.end();) {
    if (it->first.compare(0, op.size() + 1, op + "|") == 0) {
      it = cache_.erase(it);
    } else {
      ++it;
    }
  }
}

double OperatorTuner::TimeMedianMs(const std::function<void()>& fn, int warmup,
                                   int samples) {
  const int n = samples > 0 ? samples : 1;
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  std::vector<double> times;
  times.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const auto begin = std::chrono::steady_clock::now();
    fn();
    const auto end = std::chrono::steady_clock::now();
    times.push_back(
        std::chrono::duration<double, std::milli>(end - begin).count());
  }
  std::sort(times.begin(), times.end());
  return times[static_cast<std::size_t>(n / 2)];
}

KernelTuningResult OperatorTuner::Profile(
    const std::string& op, const HardwareProfile& profile,
    const std::function<void(const std::string& kernel_name)>& run, int warmup,
    int samples) {
  auto it = candidates_.find(op);
  if (it != candidates_.end()) {
    for (auto& cand : it->second) {
      cand.measured_ms = TimeMedianMs(
          [&run, &cand]() { run(cand.kernel_name); }, warmup, samples);
      cand.sample_count = samples > 0 ? samples : 1;
    }
  }
  // Measurements invalidate any earlier plan for this op.
  for (auto cache_it = cache_.begin(); cache_it != cache_.end();) {
    if (cache_it->first.compare(0, op.size() + 1, op + "|") == 0) {
      cache_it = cache_.erase(cache_it);
    } else {
      ++cache_it;
    }
  }
  return Plan(op, profile);
}

KernelTuningResult OperatorTuner::Plan(const std::string& op,
                                       const HardwareProfile& profile) {
  const std::string key = CacheKey(op, profile);
  auto cached = cache_.find(key);
  if (cached != cache_.end()) {
    KernelTuningResult hit = cached->second;
    hit.from_cache = true;
    return hit;
  }

  KernelTuningResult result;
  result.op = op;
  result.profile = profile;
  result.from_cache = false;

  auto it = candidates_.find(op);
  if (it == candidates_.end() || it->second.empty()) {
    // Unknown op: propose a single CPU fallback candidate so the tuner can
    // still report a plan and the engine can pick a safe kernel.
    KernelTuningCandidate fallback;
    fallback.kernel_name = "cpu-fallback";
    fallback.detail = "generic cpu kernel";
    fallback.supported_backends = "cpu";
    fallback.estimated_ms = 1.0;
    result.considered.push_back(fallback);
    result.chosen_kernel = fallback.kernel_name;
    result.selection_reasons.push_back("unknown op: cpu fallback");
    cache_[key] = result;
    return result;
  }

  result.considered = it->second;
  const auto& chosen = *std::min_element(
      result.considered.begin(), result.considered.end(),
      [](const KernelTuningCandidate& a, const KernelTuningCandidate& b) {
        if (CandidateCost(a) != CandidateCost(b)) {
          return CandidateCost(a) < CandidateCost(b);
        }
        return a.supported_backends < b.supported_backends;
      });
  result.chosen_kernel = chosen.kernel_name;
  if (chosen.measured_ms >= 0.0) {
    result.selection_reasons.push_back(
        "min measured_ms=" + FormatMs(chosen.measured_ms));
  } else {
    result.selection_reasons.push_back(
        "min estimated_ms=" + FormatMs(chosen.estimated_ms) +
        " (candidates not profiled)");
  }
  for (const auto& c : result.considered) {
    if (c.kernel_name == result.chosen_kernel) {
      result.selection_reasons.push_back("supported backends: " +
                                         c.supported_backends);
    }
  }
  cache_[key] = result;
  return result;
}

KernelTuningCandidate OperatorTuner::Choose(
    const KernelTuningResult& plan, const HardwareProfile& profile,
    const std::vector<BackerKind>& allowed_backends) {
  (void)profile;
  const KernelTuningCandidate* best = nullptr;
  for (const auto& cand : plan.considered) {
    bool allowed = false;
    for (const auto& b : allowed_backends) {
      if (cand.supported_backends.find(BackerKindName(b)) !=
          std::string::npos) {
        allowed = true;
        break;
      }
    }
    if (!allowed) {
      continue;
    }
    if (best == nullptr || CandidateCost(cand) < CandidateCost(*best)) {
      best = &cand;
    }
  }
  if (best != nullptr) {
    return *best;
  }
  return plan.considered.empty()
             ? KernelTuningCandidate{"", "no candidates", ""}
             : plan.considered.front();
}

std::string OperatorTuner::FormatTuningTable(const KernelTuningResult& result) {
  std::ostringstream os;
  os << "op=" << result.op << " platform=" << result.profile.platform;
  if (result.from_cache) {
    os << " (cached)";
  }
  os << "\n";
  os << "    kernel            backends      cost(ms)   source\n";
  for (const auto& cand : result.considered) {
    const bool chosen = cand.kernel_name == result.chosen_kernel;
    os << "  " << (chosen ? "*" : " ") << " " << cand.kernel_name;
    for (std::size_t i = cand.kernel_name.size(); i < 16; ++i) {
      os << " ";
    }
    os << "  " << cand.supported_backends;
    for (std::size_t i = cand.supported_backends.size(); i < 12; ++i) {
      os << " ";
    }
    os << "  " << FormatMs(CandidateCost(cand)) << "   "
       << (cand.measured_ms >= 0.0 ? "measured" : "estimate") << "\n";
  }
  return os.str();
}

void OperatorTuner::ClearCache() { cache_.clear(); }

std::size_t OperatorTuner::CacheSize() const { return cache_.size(); }

}  // namespace mini_llama
