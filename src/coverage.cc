// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/coverage.h"

#include <algorithm>
#include <set>
#include <sstream>

namespace mini_llama {

OperatorCoverage& OperatorCoverage::Instance() {
  static OperatorCoverage cov;
  return cov;
}

void OperatorCoverage::RegisterOpCoverage(const std::string& op,
                                          const std::vector<std::string>& backends,
                                          bool cuda_device_resident,
                                          bool device_allowed) {
  OpCoverage c;
  c.op = op;
  std::vector<std::string> sorted = backends;
  std::sort(sorted.begin(), sorted.end());
  c.backends = sorted;
  c.cuda_device_resident = cuda_device_resident;
  c.device_allowed = device_allowed;
  ops_->emplace(op, c);
}

void OperatorCoverage::RegisterCoverage(const OpCoverage& cov) {
  ops_->emplace(cov.op, cov);
}

bool OperatorCoverage::HasOp(const std::string& op) const {
  return ops_ != nullptr && ops_->find(op) != ops_->end();
}

const OpCoverage* OperatorCoverage::GetOp(const std::string& op) const {
  if (ops_ == nullptr) {
    return nullptr;
  }
  auto it = ops_->find(op);
  return it == ops_->end() ? nullptr : &it->second;
}

std::string OperatorCoverage::CoverageReport(const std::vector<std::string>& backends) const {
  std::set<std::string> allowed(backends.begin(), backends.end());
  std::ostringstream os;
  std::string bk_list;
  for (const auto& b : backends) {
    if (bk_list.empty()) {
      bk_list = b;
    } else {
      bk_list += ", ";
      bk_list += b;
    }
  }
  os << "operator coverage report (backends: " << bk_list << ")\n";
  if (ops_ == nullptr) {
    os << "  no ops registered\n";
    return os.str();
  }
  bool any_uncovered = false;
  for (const auto& kv : *ops_) {
    const OpCoverage& c = kv.second;
    std::string covered;
    for (const auto& b : c.backends) {
      if (allowed.count(b)) {
        covered += b + " ";
      }
    }
    if (c.backends.empty()) {
      covered = "UNCOVERED ";
    }
    if (any_uncovered || c.backends.empty()) {
      any_uncovered = true;
    }
    os << "  " << c.op << ": " << (c.backends.empty() ? "UNCOVERED"
                                                     : covered);
    if (c.cuda_device_resident) {
      os << " (device-resident linear)";
    }
    if (c.device_allowed) {
      os << " (device-delegate allowed)";
    }
    os << "\n";
  }
  if (!any_uncovered) {
    os << "  all ops covered\n";
  }
  return os.str();
}

std::vector<std::string> OperatorCoverage::UncoveredOps(
    const std::vector<std::string>& backends) const {
  std::vector<std::string> uncovered;
  std::set<std::string> allowed(backends.begin(), backends.end());
  if (ops_ == nullptr) {
    return uncovered;
  }
  for (const auto& kv : *ops_) {
    const OpCoverage& c = kv.second;
    bool covered = false;
    for (const auto& b : c.backends) {
      if (allowed.count(b)) {
        covered = true;
        break;
      }
    }
    if (!covered && !c.backends.empty()) {
      uncovered.push_back(c.op);
    }
  }
  return uncovered;
}

}  // namespace mini_llama
