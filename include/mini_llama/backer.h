// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_BACKER_H_
#define INCLUDE_MINI_LLAMA_BACKER_H_

#include <memory>
#include <string>
#include <vector>

#include "mini_llama/hardware_profile.h"
#include "mini_llama/tensor.h"

namespace mini_llama {

// Backend kind for unified operator execution.
enum class BackerKind {
  kCpu,
  kCuda,
  kDelegate,  // pluggable endpoint device delegate (ARM CPU / mobile GPU / NPU)
};

std::string BackerKindName(BackerKind kind);

// Capability of a single backer.
struct BackerCapability {
  BackerKind kind = BackerKind::kCpu;
  HardwareProfile profile;
  bool device_resident_allowed = false;
  bool supports_quantized_linear = false;
  bool supports_gpu_kv_cache = false;
  bool supports_device_fallback = false;  // fall back to CPU when device fails
};

// Unified backend interface. A backer executes named ops on host-resident
// tensors. Device backers may keep weights resident on the accelerator when
// device_resident_allowed is true.
class Backer {
 public:
  virtual ~Backer() = default;
  virtual BackerKind kind() const = 0;
  virtual const BackerCapability& capability() const = 0;
  // Return true if this backer can execute the op (by name) on the current
  // capability profile.
  virtual bool CanRunOp(const std::string& op) const = 0;
  // Execute an op; returns false when the op cannot be executed by this
  // backer, in which case the caller may fall back to another backer.
  virtual bool RunOp(const std::string& op, const std::vector<Tensor>& inputs,
                     Tensor& outputs) const = 0;
};

// CPU backer backed by the existing CPU operator paths.
class CpuBacker : public Backer {
 public:
  CpuBacker();
  BackerKind kind() const override { return BackerKind::kCpu; }
  const BackerCapability& capability() const override {
    static BackerCapability cap{};
    cap.kind = BackerKind::kCpu;
    cap.profile = HardwareProfile::Detect();
    return cap;
  }
  bool CanRunOp(const std::string& op) const override;
  bool RunOp(const std::string& op, const std::vector<Tensor>& inputs,
             Tensor& outputs) const override;
};

// CUDA backer backed by the existing CUDA paths (only meaningful when the CUDA
// backend is built and available).
class CudaBacker : public Backer {
 public:
  CudaBacker(bool cuda_built = false);
  BackerKind kind() const override { return BackerKind::kCuda; }
  const BackerCapability& capability() const override {
    static BackerCapability cap{};
    cap.kind = BackerKind::kCuda;
    cap.profile = HardwareProfile::Detect();
    cap.device_resident_allowed = cuda_built_;
    return cap;
  }
  bool CanRunOp(const std::string& op) const override;
  bool RunOp(const std::string& op, const std::vector<Tensor>& inputs,
             Tensor& outputs) const override;

  // True when this build actually contains the CUDA backend, i.e. when the
  // backer can execute kernels instead of only reporting capability.
  bool IsBuilt() const { return cuda_built_; }

 private:
  bool cuda_built_ = false;
};

// Delegate backer for an endpoint device (ARM CPU / mobile GPU / NPU).
class DeviceDelegateBacker : public Backer {
 public:
  DeviceDelegateBacker(std::string name, const BackerCapability& cap);
  BackerKind kind() const override { return BackerKind::kDelegate; }
  const BackerCapability& capability() const override { return cap_; }
  bool CanRunOp(const std::string& op) const override;
  bool RunOp(const std::string& op, const std::vector<Tensor>& inputs,
             Tensor& outputs) const override;

 private:
  std::string name_;
  BackerCapability cap_;
};

// Factory: build a set of backers for the current host.
std::vector<std::shared_ptr<const Backer>> BuildBackers(
    bool include_cuda = false);

// Select the best backer for a workload profile under a memory budget.
// Preference: device delegates (when allowed), then CUDA, then CPU. When no
// suitable backer matches, CPU is the safe fallback.
std::shared_ptr<const Backer> SelectBacker(
    const HardwareProfile& profile, size_t memory_budget_bytes,
    const std::vector<std::shared_ptr<const Backer>>& backers,
    bool allow_fallback_to_cpu = true);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_BACKER_H_
