// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_OPERATOR_REGISTRY_H_
#define INCLUDE_MINI_LLAMA_OPERATOR_REGISTRY_H_

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "mini_llama/tensor.h"

namespace mini_llama {

// A callable that executes an op by name. The executor receives the op name
// and the input/output tensor list and returns the (possibly updated) output
// tensors. The existing engine operator paths register their executors here.
using OpExecutor = std::function<std::vector<Tensor>(const std::string&,
                                                  const std::vector<Tensor>&)>;

// Metadata describing a single operator in the unified operator registry.
struct OpMeta {
  std::string name;
  std::string kind;  // e.g. "matmul", "linear", "rmsnorm", "softmax", ...
  std::vector<std::string> input_dtypes;  // allowed input dtypes
  std::vector<std::string> output_dtypes; // allowed output dtypes
  std::vector<std::string> supported_backends;  // "cpu", "cuda", "device"
};

class OperatorRegistry {
 public:
  static OperatorRegistry& Instance();

  // Register (or overwrite) an operator meta entry.
  void RegisterOp(const OpMeta& op);

  // Look up operator meta by name; returns false if not registered.
  bool HasOp(const std::string& name) const;
  const OpMeta& GetOp(const std::string& name) const;

  // All registered operator names.
  std::vector<std::string> ListOps() const;

  // Register all built-in mini-llama operators so callers don't have to.
  void RegisterBuiltinOps();

  // Register an executable for an op (used by engine operator paths).
  void RegisterExecutor(const std::string& name, OpExecutor executor);

  // Look up an executable for an op, false if none registered.
  bool HasExecutor(const std::string& name) const;
  const OpExecutor& GetExecutor(const std::string& name) const;

 private:
  std::map<std::string, OpMeta> ops_;
  std::map<std::string, OpExecutor> executors_;
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_OPERATOR_REGISTRY_H_
