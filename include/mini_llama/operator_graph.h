// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_TENSOR_SPEC_H_
#define INCLUDE_MINI_LLAMA_TENSOR_SPEC_H_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "mini_llama/tensor.h"

namespace mini_llama {

// A typed tensor description used for graph shape/dtype derivation.
struct TensorSpec {
  std::string dtype;  // e.g. "f32"
  std::vector<int64_t> shape;  // element shape (may be empty for scalar)

  bool is_scalar() const { return shape.empty(); }
  int64_t num_elements() const;
  std::string ShapeString() const;
};

// One node in an Operator Graph: a named op producing an output spec, with
// inputs referencing other node ids.
struct GraphNode {
  std::string id;
  std::string op;
  std::vector<std::string> input_ids;  // node ids this op consumes
  TensorSpec outputs;
};

// Graph node ownership: the graph owns the shape vectors of each node's
// output spec.
class OperatorGraph {
 public:
  OperatorGraph() = default;
  ~OperatorGraph();
  OperatorGraph(const OperatorGraph&) = delete;
  OperatorGraph& operator=(const OperatorGraph&) = delete;

  // Add a node. input_ids reference existing nodes or will be appended.
  void AddNode(const std::string& id, const std::string& op,
               const std::vector<std::string>& input_ids,
               const TensorSpec& outputs);

  bool HasNode(const std::string& id) const;
  const GraphNode& GetNode(const std::string& id) const;
  GraphNode* GetNode(const std::string& id);

  // All node ids in registration order.
  std::vector<std::string>* NodeIds() const;

  // Input ids of a node.
  std::vector<std::string>* InputIds(const std::string& id) const;

  // Output spec of a node.
  const TensorSpec& OutputSpec(const std::string& id) const;
  TensorSpec& OutputSpec(const std::string& id);

  // Derive output spec of a node from its inputs using the operator's known
  // dtype/shape mapping. Returns false if the mapping is unknown (the caller
  // should then propagate the input spec with the op dtype).
  bool DeriveOutputSpec(const std::string& id,
                        const std::vector<std::string>& input_ids,
                        TensorSpec& out) const;

  // Validate that the graph is a DAG (no cycles) and return the topological
  // order; throws std::runtime_error on a cycle.
  std::vector<std::string>* ValidateDag() const;

  // Remove dead nodes (nodes not referenced as input by any other node).
  std::vector<std::string>* RemoveRedundantNodes();

  // Fold identity / no-op nodes: a node whose output spec equals one of its
  // input specs (same dtype + shape) can be removed in favor of that input.
  std::vector<std::string>* ConstantFoldIdentity();

  // Remove duplicate nodes that produce identical op + input spec + output
  // spec. Keeps the first occurrence.
  std::vector<std::string>* RemoveDuplicateNodes();

  // Fuse silu -> elementwise_mul pairs into a single swiglu node.
  std::vector<std::string>* FuseActivationPairs();

  // Optimize the graph with the configured passes.
  std::vector<std::string>* Optimize(bool run_folding = true,
                                      bool run_redundancy = true,
                                      bool run_fusion = false);

 private:
  struct Node {
    GraphNode node;
    std::vector<std::vector<int64_t>> shapes;  // output shapes owned
  };

  std::vector<std::string>* node_ids_ = nullptr;
  std::map<std::string, Node>* nodes_ = nullptr;

  explicit OperatorGraph(std::vector<std::string>* ids,
                         std::map<std::string, Node>* nodes);

  static bool MatchesSpec(const TensorSpec& a, const TensorSpec& b);

  // Redirect every input edge pointing at `from` to `to`.
  void RewireInputs(const std::string& from, const std::string& to);

  // Drop nodes no longer present in nodes_ from the registration-order list.
  void SyncNodeIds();

  // True for ops that are semantically no-ops (output == input), the only ops
  // that identity folding may delete.
  static bool IsNoOpOperator(const std::string& op);
};

// Materialize a TensorSpec into a dense f32 Tensor for execution tests.
Tensor MaterializeTensor(const TensorSpec& spec);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_TENSOR_SPEC_H_
