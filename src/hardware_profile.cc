// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/hardware_profile.h"

#include <cstdlib>
#include <string>

namespace mini_llama {

std::string HardwareKindName(HardwareKind kind) {
  switch (kind) {
    case HardwareKind::kUnknown:
      return "unknown";
    case HardwareKind::kCpu:
      return "cpu";
    case HardwareKind::kArmCpu:
      return "arm-cpu";
    case HardwareKind::kMobileGpu:
      return "mobile-gpu";
    case HardwareKind::kNpu:
      return "npu";
  }
  return "unknown";
}

std::string WorkloadProfileName(WorkloadProfile profile) {
  switch (profile) {
    case WorkloadProfile::kUnknown:
      return "unknown";
    case WorkloadProfile::kComputeBound:
      return "compute-bound";
    case WorkloadProfile::kMemoryBound:
      return "memory-bound";
    case WorkloadProfile::kBalanced:
      return "balanced";
  }
  return "unknown";
}

HardwareProfile HardwareProfile::Detect() {
  // In this build the host is CPU-based; endpoint platforms (ARM CPU / mobile
  // GPU / NPU) are detected by their runtime capability flags.
  HardwareProfile profile;
  profile.kind = HardwareKind::kCpu;
  profile.platform = HardwareKindName(profile.kind);
  profile.has_accelerator = false;
  profile.accelerator_memory_bytes = 0;
  return profile;
}

std::string HardwareProfile::Describe() const {
  return std::string(HardwareKindName(kind)) + " platform, " + platform +
         (has_accelerator ? ", accelerator=" : ", no accelerator");
}

}  // namespace mini_llama
