// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/operator_registry.h"

#include <map>
#include <stdexcept>
#include <utility>

namespace mini_llama {

OperatorRegistry& OperatorRegistry::Instance() {
  static OperatorRegistry reg;
  return reg;
}

void OperatorRegistry::RegisterOp(const OpMeta& op) {
  std::string name = op.name.empty() ? "unnamed" : op.name;
  ops_[name] = OpMeta{
      name, op.kind, op.input_dtypes, op.output_dtypes,
      op.supported_backends,
  };
}

bool OperatorRegistry::HasOp(const std::string& name) const {
  return ops_.find(name) != ops_.end();
}

const OpMeta& OperatorRegistry::GetOp(const std::string& name) const {
  auto it = ops_.find(name);
  if (it == ops_.end()) {
    throw std::runtime_error("operator registry: unknown operator '" + name + "'");
  }
  return it->second;
}

std::vector<std::string> OperatorRegistry::ListOps() const {
  std::vector<std::string> names;
  for (const auto& kv : ops_) {
    names.push_back(kv.first);
  }
  return names;
}

void OperatorRegistry::RegisterBuiltinOps() {
  RegisterOp(OpMeta{
      "matmul",
      "matmul",
      {"f32", "f16", "q8_0", "q4_0", "q4_1"},
      {"f32", "f16", "q8_0", "q4_0", "q4_1"},
      {"cpu", "cuda", "device"},
  });
  RegisterOp(OpMeta{
      "linear",
      "linear",
      {"f32", "f16", "q8_0", "q4_0", "q4_1"},
      {"f32", "f16", "q8_0", "q4_0", "q4_1"},
      {"cpu", "cuda", "device"},
  });
  RegisterOp(OpMeta{
      "rmsnorm",
      "rmsnorm",
      {"f32", "f16"},
      {"f32", "f16"},
      {"cpu", "cuda", "device"},
  });
  RegisterOp(OpMeta{
      "softmax",
      "softmax",
      {"f32", "f16"},
      {"f32", "f16"},
      {"cpu", "cuda", "device"},
  });
  RegisterOp(OpMeta{
      "rope",
      "rope",
      {"f32"},
      {"f32"},
      {"cpu", "cuda", "device"},
  });
  RegisterOp(OpMeta{
      "silu",
      "silu",
      {"f32", "f16"},
      {"f32", "f16"},
      {"cpu", "cuda", "device"},
  });
  RegisterOp(OpMeta{
      "swiglu",
      "swiglu",
      {"f32", "f16"},
      {"f32", "f16"},
      {"cpu", "cuda", "device"},
  });
  RegisterOp(OpMeta{
      "elementwise_mul",
      "elementwise_mul",
      {"f32", "f16"},
      {"f32", "f16"},
      {"cpu", "cuda", "device"},
  });
  RegisterOp(OpMeta{
      "argmax",
      "argmax",
      {"f32", "f16"},
      {"f32", "f16"},
      {"cpu", "cuda", "device"},
  });
}

void OperatorRegistry::RegisterExecutor(const std::string& name,
                                        OpExecutor executor) {
  executors_[name] = std::move(executor);
}

bool OperatorRegistry::HasExecutor(const std::string& name) const {
  return executors_.find(name) != executors_.end();
}

const OpExecutor& OperatorRegistry::GetExecutor(const std::string& name) const {
  auto it = executors_.find(name);
  if (it == executors_.end()) {
    throw std::runtime_error("operator registry: missing executor '" + name +
                             "'");
  }
  return it->second;
}

}  // namespace mini_llama
