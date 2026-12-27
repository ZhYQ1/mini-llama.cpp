// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_COVERAGE_H_
#define INCLUDE_MINI_LLAMA_COVERAGE_H_

#include <map>
#include <string>
#include <vector>

namespace mini_llama {

// Per-op coverage for a given backer set: which backers can execute the op.
struct OpCoverage {
  std::string op;
  std::vector<std::string> backends;  // sorted, e.g. {"cpu","cuda","device"}
  bool cuda_device_resident = false;  // linear can stay on GPU
  bool device_allowed = false;        // endpoint delegate may run it
};

// Operator coverage registry used by M4 backend-adaptation checks: reports
// which ops are covered by which backends and any uncovered ops.
class OperatorCoverage {
 public:
  static OperatorCoverage& Instance();

  void RegisterCoverage(const OpCoverage& cov);
  void RegisterOpCoverage(const std::string& op, const std::vector<std::string>& backends,
                          bool cuda_device_resident = false,
                          bool device_allowed = false);

  bool HasOp(const std::string& op) const;
  const OpCoverage* GetOp(const std::string& op) const;

  // Build a coverage report listing every op and its covered backends; ops
  // with empty backends are flagged as uncovered.
  std::string CoverageReport(const std::vector<std::string>& backends) const;

  // List ops that are NOT covered by any of the given backends (uncovered set).
  std::vector<std::string> UncoveredOps(const std::vector<std::string>& backends) const;

 private:
  std::map<std::string, OpCoverage>* ops_ = nullptr;

  OperatorCoverage() {
    ops_ = new std::map<std::string, OpCoverage>();
    RegisterOpCoverage("matmul", {"cpu", "cuda", "device"}, true, true);
    RegisterOpCoverage("linear", {"cpu", "cuda", "device"}, true, true);
    RegisterOpCoverage("rmsnorm", {"cpu", "cuda", "device"}, false, true);
    RegisterOpCoverage("softmax", {"cpu", "cuda", "device"}, false, true);
    RegisterOpCoverage("rope", {"cpu", "cuda", "device"}, false, true);
    RegisterOpCoverage("silu", {"cpu", "cuda", "device"}, false, true);
    RegisterOpCoverage("swiglu", {"cpu", "cuda", "device"}, false, true);
    RegisterOpCoverage("elementwise_mul", {"cpu", "cuda", "device"}, false, true);
    RegisterOpCoverage("argmax", {"cpu", "cuda", "device"}, false, true);
  }
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_COVERAGE_H_
