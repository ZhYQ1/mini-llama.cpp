// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/operator_registry.h"

#include <map>
#include <stdexcept>
#include <utility>

#include "mini_llama/ops.h"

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

namespace {
// Matches MiniLlamaConfig::rms_norm_eps for the models this engine targets.
constexpr float kDefaultRmsNormEps = 1e-6f;
}  // namespace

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

  // CPU executors. Only ops that are expressible as pure tensor->tensor calls
  // are registered here: `rope` needs a position and `argmax` returns a scalar,
  // so they stay metadata-only until they get dedicated executor interfaces.
  RegisterExecutor("matmul", [](const std::string&, const std::vector<Tensor>& in) {
    if (in.size() != 2) {
      throw std::runtime_error("matmul expects 2 inputs");
    }
    return std::vector<Tensor>{Matmul(in[0], in[1])};
  });
  RegisterExecutor("linear", [](const std::string&, const std::vector<Tensor>& in) {
    if (in.size() != 2) {
      throw std::runtime_error("linear expects 2 inputs (x, f32 weight)");
    }
    return std::vector<Tensor>{Linear(in[0], in[1])};
  });
  RegisterExecutor("rmsnorm", [](const std::string&, const std::vector<Tensor>& in) {
    if (in.size() != 2) {
      throw std::runtime_error("rmsnorm expects 2 inputs (x, weight)");
    }
    return std::vector<Tensor>{RmsNorm(in[0], in[1], kDefaultRmsNormEps)};
  });
  RegisterExecutor("softmax", [](const std::string&, const std::vector<Tensor>& in) {
    if (in.size() != 1) {
      throw std::runtime_error("softmax expects 1 input");
    }
    return std::vector<Tensor>{Softmax(in[0])};
  });
  RegisterExecutor("silu", [](const std::string&, const std::vector<Tensor>& in) {
    if (in.size() != 1) {
      throw std::runtime_error("silu expects 1 input");
    }
    return std::vector<Tensor>{Silu(in[0])};
  });
  RegisterExecutor("swiglu", [](const std::string&, const std::vector<Tensor>& in) {
    if (in.size() != 2) {
      throw std::runtime_error("swiglu expects 2 inputs (gate, up)");
    }
    return std::vector<Tensor>{SwiGlu(in[0], in[1])};
  });
  RegisterExecutor("elementwise_mul",
                   [](const std::string&, const std::vector<Tensor>& in) {
                     if (in.size() != 2) {
                       throw std::runtime_error(
                           "elementwise_mul expects 2 inputs");
                     }
                     return std::vector<Tensor>{ElementwiseMul(in[0], in[1])};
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
