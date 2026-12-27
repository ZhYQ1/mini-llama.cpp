// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_OPERATOR_TUNER_H_
#define INCLUDE_MINI_LLAMA_OPERATOR_TUNER_H_

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "mini_llama/backer.h"
#include "mini_llama/hardware_profile.h"
#include "mini_llama/operator_registry.h"

namespace mini_llama {

// Candidate kernel configurations for a single op (e.g. CPU vs CUDA vs device
// kernels, different chunking/threading options). Used by kernel auto-tuning.
struct KernelTuningCandidate {
  std::string kernel_name;       // e.g. "cpu-silu", "cuda-linear"
  std::string detail;            // short description
  std::string supported_backends;  // comma-separated, e.g. "cpu,cuda"
  double estimated_ms = 0.0;     // static estimate, lower is better
  double measured_ms = -1.0;     // median measured latency, <0 = not profiled
  int sample_count = 0;          // timing samples taken for measured_ms
};

// Kernel auto-tuning result for one op under a workload profile.
struct KernelTuningResult {
  std::string op;
  HardwareProfile profile;
  std::string chosen_kernel;
  std::vector<KernelTuningCandidate> considered;
  std::vector<std::string> selection_reasons;
  bool from_cache = false;  // true when served from the profile cache
};

// Profiling kernel auto-tuner. Candidates are either timed on the current host
// (Profile) or taken from static estimates, and the resulting choice is cached
// per (op, hardware profile).
class OperatorTuner {
 public:
  static OperatorTuner& Instance();

  // Register a candidate kernel template for an op.
  void RegisterCandidate(const std::string& op,
                         const KernelTuningCandidate& cand);

  // Time every registered candidate for `op` on the current host. `run` is
  // invoked once per sample with the candidate name; the median wall-clock
  // time is stored in the candidate's measured_ms and the plan is cached.
  KernelTuningResult Profile(
      const std::string& op, const HardwareProfile& profile,
      const std::function<void(const std::string& kernel_name)>& run,
      int warmup = 1, int samples = 5);

  // Propose a tuned kernel plan for an op under a profile. Uses measured_ms
  // when available, otherwise estimated_ms. Cached per (op, profile).
  KernelTuningResult Plan(const std::string& op, const HardwareProfile& profile);

  // Choose the best candidate from a plan considering profile constraints.
  // Cost = measured_ms when profiled, else estimated_ms; profile constraints
  // restrict candidates that only target unsupported backends.
  KernelTuningCandidate Choose(const KernelTuningResult& plan,
                               const HardwareProfile& profile,
                               const std::vector<BackerKind>& allowed_backends);

  // Median wall-clock time of `fn` over `samples` runs after `warmup` runs.
  static double TimeMedianMs(const std::function<void()>& fn, int warmup = 1,
                             int samples = 5);

  // Human-readable candidate table (kernel, backends, cost, chosen marker).
  static std::string FormatTuningTable(const KernelTuningResult& result);

  // Drop all cached plans (profiling invalidates device-specific choices).
  void ClearCache();

  // Number of cached plans.
  std::size_t CacheSize() const;

 private:
  std::map<std::string, std::vector<KernelTuningCandidate>> candidates_;
  std::map<std::string, KernelTuningResult> cache_;

  static std::string CacheKey(const std::string& op,
                              const HardwareProfile& profile);
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_OPERATOR_TUNER_H_
