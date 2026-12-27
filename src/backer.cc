// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/backer.h"

#include <algorithm>
#include <memory>

#include "mini_llama/backend.h"
#include "mini_llama/operator_registry.h"

namespace mini_llama {

std::string BackerKindName(BackerKind kind) {
  switch (kind) {
    case BackerKind::kCpu:
      return "cpu";
    case BackerKind::kCuda:
      return "cuda";
    case BackerKind::kDelegate:
      return "device-delegate";
  }
  return "unknown";
}

bool CpuBacker::CanRunOp(const std::string& op) const {
  if (!OperatorRegistry::Instance().HasOp(op)) {
    return false;
  }
  if (!OperatorRegistry::Instance().HasExecutor(op)) {
    return false;
  }
  return true;
}

bool CpuBacker::RunOp(const std::string& op,
                      const std::vector<Tensor>& inputs, Tensor& outputs) const {
  auto& reg = OperatorRegistry::Instance();
  if (!reg.HasExecutor(op)) {
    return false;
  }
  try {
    auto result = reg.GetExecutor(op)(op, inputs);
    if (result.empty()) {
      return false;
    }
    outputs = result.front();
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

CpuBacker::CpuBacker() = default;

bool CudaBacker::CanRunOp(const std::string& op) const {
  if (!OperatorRegistry::Instance().HasOp(op)) {
    return false;
  }
  if (!OperatorRegistry::Instance().HasExecutor(op)) {
    return false;
  }
  return true;
}

bool CudaBacker::RunOp(const std::string& op,
                       const std::vector<Tensor>& inputs,
                       Tensor& outputs) const {
  if (!cuda_built_) {
    return false;  // CUDA backend not built in this configuration
  }
  auto& reg = OperatorRegistry::Instance();
  if (!reg.HasExecutor(op)) {
    return false;
  }
  try {
    auto result = reg.GetExecutor(op)(op, inputs);
    if (result.empty()) {
      return false;
    }
    outputs = result.front();
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

CudaBacker::CudaBacker(bool cuda_built) : cuda_built_(cuda_built) {}

bool DeviceDelegateBacker::CanRunOp(const std::string& op) const {
  // Device delegate runs an op only when the device backend declares capability
  // for it; engine wires concrete device executors here.
  return true;
}

bool DeviceDelegateBacker::RunOp(
    const std::string& op, const std::vector<Tensor>& inputs,
    Tensor& outputs) const {
  (void)op;
  (void)inputs;
  (void)outputs;
  return false;  // device executors are wired per-delegate in endpoint phase
}

DeviceDelegateBacker::DeviceDelegateBacker(std::string name,
                                            const BackerCapability& cap)
    : name_(std::move(name)), cap_(cap) {}

std::vector<std::shared_ptr<const Backer>> BuildBackers(bool include_cuda) {
  std::vector<std::shared_ptr<const Backer>> backers;
  backers.push_back(std::make_shared<CpuBacker>());
  if (include_cuda) {
    backers.push_back(std::make_shared<CudaBacker>(CudaBackendBuilt()));
  }
  return backers;
}

std::shared_ptr<const Backer> SelectBacker(
    const HardwareProfile& profile, size_t memory_budget_bytes,
    const std::vector<std::shared_ptr<const Backer>>& backers,
    bool allow_fallback_to_cpu) {
  std::shared_ptr<const Backer> fallback;
  if (allow_fallback_to_cpu) {
    fallback = std::make_shared<CpuBacker>();
  }

  // Order of preference: device delegates (device-resident allowed), CUDA
  // (only when built), CPU (safe fallback).
  std::vector<std::shared_ptr<const Backer>> candidates;
  for (const auto& b : backers) {
    if (auto* cuda = dynamic_cast<const CudaBacker*>(b.get())) {
      if (!cuda->IsBuilt()) {
        continue;  // CUDA backend not compiled in: cannot execute kernels
      }
      if (cuda->capability().device_resident_allowed &&
          cuda->capability().profile.accelerator_memory_bytes > 0 &&
          cuda->capability().profile.accelerator_memory_bytes >
              memory_budget_bytes) {
        continue;  // device resident weights exceed memory budget
      }
      candidates.push_back(b);
    } else if (auto* d = dynamic_cast<const DeviceDelegateBacker*>(b.get())) {
      if (d->capability().device_resident_allowed &&
          d->capability().profile.has_accelerator) {
        candidates.push_back(b);
      }
    }
  }

  if (!candidates.empty()) {
    return candidates.front();
  }
  // CPU is the safe fallback; when no other candidate qualifies, CPU is chosen
  // implicitly via fallback.
  return fallback;
}

}  // namespace mini_llama
