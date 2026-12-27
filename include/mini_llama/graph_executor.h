// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_GRAPH_EXECUTOR_H_
#define INCLUDE_MINI_LLAMA_GRAPH_EXECUTOR_H_

#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "mini_llama/operator_graph.h"
#include "mini_llama/operator_registry.h"
#include "mini_llama/tensor.h"

namespace mini_llama {

// Executes an Operator Graph by running its nodes in topological order. A node
// is executed by the executor bound to its id, falling back to the op executor
// registered under its op name in the OperatorRegistry.
class GraphExecutor {
 public:
  explicit GraphExecutor(OperatorGraph& graph);
  ~GraphExecutor();

  GraphExecutor(const GraphExecutor&) = delete;
  GraphExecutor& operator=(const GraphExecutor&) = delete;

  // Bind an executor to a specific node id. This takes precedence over the
  // name-based registry lookup and lets a graph carry per-node state (layer
  // weights, inference context) that a name-keyed registry cannot express.
  void SetNodeExecutor(const std::string& id, OpExecutor executor);

  // Execute the graph; throws std::runtime_error on a cycle, a missing input
  // tensor, or a missing op executor.
  bool Execute();

  // Topological execution order (validated DAG).
  std::vector<std::string>* TopoOrder() const;

  // First output tensor produced by a node. Throws std::runtime_error if the
  // graph has not been executed or the node produced nothing.
  const Tensor& ProducedTensor(const std::string& id) const;

 private:
  OperatorGraph& graph_;
  std::vector<std::string>* topo_ = nullptr;
  std::unordered_map<std::string, Tensor>* produced_ = nullptr;
  std::map<std::string, OpExecutor> node_executors_;
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_GRAPH_EXECUTOR_H_
