// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini_llama/operator_graph.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace mini_llama {

int64_t TensorSpec::num_elements() const {
  if (is_scalar()) {
    return 1;
  }
  int64_t n = 1;
  for (int64_t v : shape) {
    n *= v;
  }
  return n;
}

std::string TensorSpec::ShapeString() const {
  if (is_scalar()) {
    return "{}";
  }
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      s += "x";
    }
    s += std::to_string(shape[i]);
  }
  return s + "]";
}

OperatorGraph::~OperatorGraph() {
  delete node_ids_;
  delete nodes_;
}

OperatorGraph::OperatorGraph(std::vector<std::string>* ids,
                              std::map<std::string, Node>* nodes)
    : node_ids_(ids), nodes_(nodes) {}

bool OperatorGraph::MatchesSpec(const TensorSpec& a, const TensorSpec& b) {
  if (a.dtype != b.dtype) {
    return false;
  }
  if (a.is_scalar() != b.is_scalar()) {
    return false;
  }
  if (a.shape.size() != b.shape.size()) {
    return false;
  }
  for (size_t i = 0; i < a.shape.size(); ++i) {
    if (a.shape[i] != b.shape[i]) {
      return false;
    }
  }
  return true;
}

void OperatorGraph::AddNode(const std::string& id, const std::string& op,
                             const std::vector<std::string>& input_ids,
                             const TensorSpec& outputs) {
  if (nodes_ == nullptr) {
    node_ids_ = new std::vector<std::string>();
    nodes_ = new std::map<std::string, Node>();
  }
  if (node_ids_->empty() ||
      std::find(node_ids_->begin(), node_ids_->end(), id) ==
          node_ids_->end()) {
    (*node_ids_).push_back(id);
  }
  Node n;
  n.node = GraphNode{id, op, input_ids, outputs};
  n.node.outputs.shape = outputs.shape;  // own the shape copy
  nodes_->emplace(id, n);
}

bool OperatorGraph::HasNode(const std::string& id) const {
  if (nodes_ == nullptr) {
    return false;
  }
  return nodes_->find(id) != nodes_->end();
}

GraphNode* OperatorGraph::GetNode(const std::string& id) {
  if (nodes_ == nullptr) {
    return nullptr;
  }
  auto it = nodes_->find(id);
  if (it == nodes_->end()) {
    return nullptr;
  }
  return &it->second.node;
}

const GraphNode& OperatorGraph::GetNode(const std::string& id) const {
  auto it = nodes_->find(id);
  if (it == nodes_->end()) {
    throw std::runtime_error("operator graph: unknown node '" + id + "'");
  }
  return it->second.node;
}

std::vector<std::string>* OperatorGraph::NodeIds() const {
  return node_ids_;
}

std::vector<std::string>* OperatorGraph::InputIds(const std::string& id) const {
  const auto& n = GetNode(id);
  std::vector<std::string>* out = new std::vector<std::string>(n.input_ids);
  return out;
}

const TensorSpec& OperatorGraph::OutputSpec(const std::string& id) const {
  return GetNode(id).outputs;
}

TensorSpec& OperatorGraph::OutputSpec(const std::string& id) {
  return GetNode(id)->outputs;
}

bool OperatorGraph::DeriveOutputSpec(const std::string& id,
                                     const std::vector<std::string>& /*input_ids*/,
                                     TensorSpec& out) const {
  out = GetNode(id).outputs;
  return true;
}

// Kahn topological sort of the graph edges (input_ids -> node).
// Returns topological order; throws std::runtime_error on a cycle.
// Ties are broken by registration order so the result is deterministic and
// matches the order in which nodes were added.
std::vector<std::string>* OperatorGraph::ValidateDag() const {
  auto* order = new std::vector<std::string>();
  if (nodes_ == nullptr) {
    return order;
  }

  std::map<std::string, std::size_t> registration;
  for (std::size_t i = 0; i < node_ids_->size(); ++i) {
    registration[(*node_ids_)[i]] = i;
  }

  std::map<std::string, std::size_t> indegree;
  std::map<std::string, std::vector<std::string>> dependents;
  for (const auto& kv : *nodes_) {
    indegree[kv.first] = kv.second.node.input_ids.size();
    for (const auto& in : kv.second.node.input_ids) {
      if (nodes_->find(in) == nodes_->end()) {
        delete order;
        throw std::runtime_error("operator graph: unknown input node '" + in +
                                 "'");
      }
      dependents[in].push_back(kv.first);
    }
  }

  using Entry = std::pair<std::size_t, std::string>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> ready;
  for (const auto& kv : indegree) {
    if (kv.second == 0) {
      ready.push(Entry(registration[kv.first], kv.first));
    }
  }

  while (!ready.empty()) {
    const std::string id = ready.top().second;
    ready.pop();
    order->push_back(id);
    for (const auto& dependent : dependents[id]) {
      if (--indegree[dependent] == 0) {
        ready.push(Entry(registration[dependent], dependent));
      }
    }
  }

  if (order->size() != nodes_->size()) {
    delete order;
    throw std::runtime_error("operator graph: cyclic dependency detected");
  }
  return order;
}

void OperatorGraph::RewireInputs(const std::string& from, const std::string& to) {
  if (nodes_ == nullptr) {
    return;
  }
  for (auto& kv : *nodes_) {
    for (auto& in : kv.second.node.input_ids) {
      if (in == from) {
        in = to;
      }
    }
  }
}

void OperatorGraph::SyncNodeIds() {
  if (nodes_ == nullptr || node_ids_ == nullptr) {
    return;
  }
  std::vector<std::string> keep;
  keep.reserve(nodes_->size());
  for (const auto& id : *node_ids_) {
    if (nodes_->find(id) != nodes_->end()) {
      keep.push_back(id);
    }
  }
  std::swap(*node_ids_, keep);
}

bool OperatorGraph::IsNoOpOperator(const std::string& op) {
  return op == "identity" || op == "copy" || op == "noop";
}

// Remove nodes that are isolated: they consume nothing and nothing consumes
// them, so they contribute no graph output. Sinks (fed by other nodes but
// consumed by none) are graph outputs and are kept.
std::vector<std::string>* OperatorGraph::RemoveRedundantNodes() {
  if (nodes_ == nullptr) {
    return node_ids_;
  }
  std::unordered_set<std::string> has_dependent;
  for (const auto& kv : *nodes_) {
    for (const auto& in : kv.second.node.input_ids) {
      has_dependent.insert(in);
    }
  }
  std::vector<std::string> removed;
  for (const auto& id : *node_ids_) {
    auto it = nodes_->find(id);
    if (it == nodes_->end()) {
      continue;
    }
    if (it->second.node.input_ids.empty() && has_dependent.count(id) == 0) {
      removed.push_back(id);
    }
  }
  for (const auto& id : removed) {
    nodes_->erase(id);
  }
  SyncNodeIds();
  return node_ids_;
}

// Fold identity / no-op nodes: a node whose output spec equals its single
// input's spec and whose op is semantically a no-op is removed and its
// consumers are rewired to that input.
std::vector<std::string>* OperatorGraph::ConstantFoldIdentity() {
  if (nodes_ == nullptr) {
    return node_ids_;
  }
  std::vector<std::pair<std::string, std::string>> folds;
  for (const auto& id : *node_ids_) {
    auto it = nodes_->find(id);
    if (it == nodes_->end()) {
      continue;
    }
    const auto& ins = it->second.node.input_ids;
    if (ins.size() != 1 || !IsNoOpOperator(it->second.node.op)) {
      continue;
    }
    auto src = nodes_->find(ins[0]);
    if (src == nodes_->end()) {
      continue;
    }
    if (!MatchesSpec(it->second.node.outputs, src->second.node.outputs)) {
      continue;
    }
    folds.push_back(std::make_pair(id, ins[0]));
  }
  for (const auto& fold : folds) {
    RewireInputs(fold.first, fold.second);
    nodes_->erase(fold.first);
  }
  SyncNodeIds();
  return node_ids_;
}

// Remove duplicate nodes that produce identical op + input spec + output spec,
// keeping the first occurrence and rewiring consumers to it.
std::vector<std::string>* OperatorGraph::RemoveDuplicateNodes() {
  if (nodes_ == nullptr) {
    return node_ids_;
  }
  std::map<std::string, std::string> signature_owner;
  std::vector<std::pair<std::string, std::string>> dups;
  for (const auto& id : *node_ids_) {
    auto it = nodes_->find(id);
    if (it == nodes_->end()) {
      continue;
    }
    const auto& n = it->second.node;
    std::string sig = n.op + "|" + n.outputs.dtype + "|" +
                      n.outputs.ShapeString();
    for (const auto& in : n.input_ids) {
      sig += "|" + in;
    }
    auto owner = signature_owner.find(sig);
    if (owner == signature_owner.end()) {
      signature_owner.emplace(sig, id);
    } else {
      dups.push_back(std::make_pair(id, owner->second));
    }
  }
  for (const auto& dup : dups) {
    RewireInputs(dup.first, dup.second);
    nodes_->erase(dup.first);
  }
  SyncNodeIds();
  return node_ids_;
}

// Fuse "silu -> elementwise_mul" into one "swiglu" node. Only fuses when the
// silu output has exactly one consumer, so no other edge is broken.
std::vector<std::string>* OperatorGraph::FuseActivationPairs() {
  if (nodes_ == nullptr) {
    return node_ids_;
  }
  std::vector<std::string> fused;
  for (const auto& id : *node_ids_) {
    auto it = nodes_->find(id);
    if (it == nodes_->end()) {
      continue;
    }
    auto& n = it->second.node;
    if (n.op != "elementwise_mul" || n.input_ids.size() != 2) {
      continue;
    }
    std::size_t silu_slot = 2;
    for (std::size_t i = 0; i < 2; ++i) {
      auto prod = nodes_->find(n.input_ids[i]);
      if (prod != nodes_->end() && prod->second.node.op == "silu" &&
          prod->second.node.input_ids.size() == 1) {
        silu_slot = i;
        break;
      }
    }
    if (silu_slot == 2) {
      continue;
    }
    const std::string silu_id = n.input_ids[silu_slot];
    std::size_t consumers = 0;
    for (const auto& other : *nodes_) {
      for (const auto& in : other.second.node.input_ids) {
        if (in == silu_id) {
          ++consumers;
        }
      }
    }
    if (consumers != 1) {
      continue;
    }
    const std::string source = nodes_->at(silu_id).node.input_ids[0];
    const std::string other = n.input_ids[1 - silu_slot];
    n.op = "swiglu";
    n.input_ids = {source, other};
    fused.push_back(silu_id);
  }
  for (const auto& id : fused) {
    nodes_->erase(id);
  }
  SyncNodeIds();
  return node_ids_;
}

std::vector<std::string>* OperatorGraph::Optimize(bool run_folding,
                                                   bool run_redundancy,
                                                   bool run_fusion) {
  if (run_folding) {
    ConstantFoldIdentity();
  }
  if (run_fusion) {
    FuseActivationPairs();
  }
  if (run_redundancy) {
    RemoveDuplicateNodes();
    RemoveRedundantNodes();
  }
  return node_ids_;
}

Tensor MaterializeTensor(const TensorSpec& spec) {
  Tensor t;
  if (spec.is_scalar()) {
    t = Tensor({}, 0.0f);  // scalar tensor, empty shape
    return t;
  }
  std::vector<int> shape;
  for (int64_t v : spec.shape) {
    shape.push_back(static_cast<int>(v));
  }
  return Tensor(shape, 0.0f);
}

}  // namespace mini_llama
