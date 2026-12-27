// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/graph_executor.h"

#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mini_llama/operator_registry.h"

namespace mini_llama {

GraphExecutor::GraphExecutor(OperatorGraph& graph) : graph_(graph) {}

GraphExecutor::~GraphExecutor() {
  delete produced_;
  delete topo_;
}

std::vector<std::string>* GraphExecutor::TopoOrder() const { return topo_; }

void GraphExecutor::SetNodeExecutor(const std::string& id,
                                    OpExecutor executor) {
  node_executors_[id] = std::move(executor);
}

bool GraphExecutor::Execute() {
  delete produced_;
  produced_ = nullptr;
  delete topo_;
  topo_ = nullptr;

  topo_ = graph_.ValidateDag();
  if (topo_ == nullptr) {
    return false;
  }
  produced_ = new std::unordered_map<std::string, Tensor>();

  auto& reg = OperatorRegistry::Instance();
  for (const auto& id : *topo_) {
    const GraphNode* node = graph_.GetNode(id);
    if (node == nullptr) {
      throw std::runtime_error("graph executor: unknown node '" + id + "'");
    }
    std::vector<Tensor> inputs;
    inputs.reserve(node->input_ids.size());
    for (const auto& in : node->input_ids) {
      auto it = produced_->find(in);
      if (it == produced_->end()) {
        throw std::runtime_error("graph executor: node '" + id +
                                 "' input '" + in + "' has no tensor");
      }
      inputs.push_back(it->second);
    }

    OpExecutor fn;
    auto bound = node_executors_.find(id);
    if (bound != node_executors_.end()) {
      fn = bound->second;
    } else if (reg.HasExecutor(node->op)) {
      fn = reg.GetExecutor(node->op);
    } else {
      throw std::runtime_error("operator registry: missing executor '" +
                               node->op + "'");
    }

    std::vector<Tensor> outs = fn(node->op, inputs);
    if (outs.empty()) {
      throw std::runtime_error("graph executor: node '" + id +
                               "' produced no output");
    }
    produced_->emplace(id, outs.front());
  }
  return true;
}

const Tensor& GraphExecutor::ProducedTensor(const std::string& id) const {
  if (produced_ == nullptr) {
    throw std::runtime_error("graph executor: graph has not been executed");
  }
  auto it = produced_->find(id);
  if (it == produced_->end()) {
    throw std::runtime_error("graph executor: no tensor for node '" + id + "'");
  }
  return it->second;
}

}  // namespace mini_llama
