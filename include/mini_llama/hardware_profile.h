// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_HARDWARE_PROFILE_H_
#define INCLUDE_MINI_LLAMA_HARDWARE_PROFILE_H_

#include <string>

namespace mini_llama {

// Hardware abstraction for endpoint-side platforms (CPU / ARM CPU / mobile GPU / NPU).
enum class HardwareKind {
  kUnknown,
  kCpu,
  kArmCpu,
  kMobileGpu,
  kNpu,
};

std::string HardwareKindName(HardwareKind kind);

// Workload profile describes the compute/memory characteristics of the current
// inference path, used by the backer selector and kernel tuner to pick the
// best execution strategy.
enum class WorkloadProfile {
  kUnknown,
  kComputeBound,  // compute-bound: prefer optimized compute kernels
  kMemoryBound,   // memory-bound: prefer cache-friendly / device-resident paths
  kBalanced,      // mixed: balance compute and memory
};

std::string WorkloadProfileName(WorkloadProfile profile);

struct HardwareProfile {
  HardwareKind kind = HardwareKind::kUnknown;
  std::string platform = "unknown";  // e.g. "cpu", "arm-cpu", "mobile-gpu", "npu"
  bool has_accelerator = false;
  size_t accelerator_memory_bytes = 0;  // device memory budget (0 = unknown)

  // Detect the current hardware profile on this host.
  static HardwareProfile Detect();

  // Query helper flags.
  bool IsArmCpu() const { return kind == HardwareKind::kArmCpu; }
  bool IsMobileGpu() const { return kind == HardwareKind::kMobileGpu; }
  bool IsNpu() const { return kind == HardwareKind::kNpu; }
  bool IsCpu() const { return kind == HardwareKind::kCpu; }

  std::string Describe() const;
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_HARDWARE_PROFILE_H_
