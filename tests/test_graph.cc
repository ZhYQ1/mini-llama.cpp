// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "tests/test_main.h"

#include <algorithm>
#include <unordered_map>

#include "mini_llama/graph_executor.h"
#include "mini_llama/operator_graph.h"
#include "mini_llama/operator_registry.h"
#include "mini_llama/tensor.h"

using mini_llama::GraphExecutor;
using mini_llama::MaterializeTensor;
using mini_llama::OperatorGraph;
using mini_llama::TensorSpec;
using mini_llama::Tensor;

TEST("graph_validate_dag_topological_order", () {
  OperatorGraph graph;
  graph.AddNode("a", "rmsnorm", {}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("b", "linear", {"a"}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("c", "linear", {"a", "b"}, TensorSpec{"f32", {2, 2, 2}});
  auto order = graph.ValidateDag();
  MINI_LLAMA_ASSERT_EQ(order->size(), 3u, "3 nodes");
  // b depends on a, c depends on a and b -> order must start with a (only
  // source), end with c.
  MINI_LLAMA_ASSERT_TRUE(!order->empty() && (*order)[0] == "a",
                         "a is the source node");
  MINI_LLAMA_ASSERT_TRUE(!order->empty() && (*order)[2] == "c",
                         "c is the last node");
  MINI_LLAMA_ASSERT_TRUE(std::count(order->begin(), order->end(), "c") == 1,
                         "c present");
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("c"));
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("a"));
});

TEST("graph_validate_dag_detects_cycle", () {
  OperatorGraph graph;
  graph.AddNode("a", "linear", {"b"}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("b", "linear", {"a"}, TensorSpec{"f32", {2, 2, 2}});
  bool threw = false;
  try {
    graph.ValidateDag();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  MINI_LLAMA_ASSERT_TRUE(threw, "cycle should throw");
});

TEST("graph_remove_redundant_dead_nodes", () {
  OperatorGraph graph;
  graph.AddNode("a", "linear", {}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("b", "linear", {"a"}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("dangling", "linear", {}, TensorSpec{"f32", {3, 3, 3}});
  auto order = graph.RemoveRedundantNodes();
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("a"));
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("b"));
  MINI_LLAMA_ASSERT_FALSE(graph.HasNode("dangling"), "dead node removed");
});

TEST("graph_remove_duplicate_nodes", () {
  OperatorGraph graph;
  graph.AddNode("a", "linear", {}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("b", "linear", {"a"}, TensorSpec{"f32", {2, 2, 2}});
  // Same op + same inputs + same output spec as b, different node id.
  graph.AddNode("b_dup", "linear", {"a"}, TensorSpec{"f32", {2, 2, 2}});
  auto order = graph.NodeIds();
  MINI_LLAMA_ASSERT_EQ(order->size(), 3u, "3 nodes before dedup");
  graph.RemoveDuplicateNodes();
  MINI_LLAMA_ASSERT_EQ(graph.NodeIds()->size(), 2u, "2 nodes after dedup");
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("a"));
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("b"));
  MINI_LLAMA_ASSERT_FALSE(graph.HasNode("b_dup"), "duplicate dropped");
  auto b_count = std::count(graph.NodeIds()->begin(), graph.NodeIds()->end(), "b");
  MINI_LLAMA_ASSERT_EQ(b_count, 1, "single b after dedup");
});

TEST("graph_constant_fold_identity", () {
  OperatorGraph graph;
  graph.AddNode("base", "linear", {}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("identity", "argmax", {"base"},
                TensorSpec{"f32", {1, 1, 1}});  // identity over base? shape differs
  // A true identity: output spec equals input spec and the op is a no-op.
  graph.AddNode("copy", "identity", {"base"},
                TensorSpec{"f32", {2, 2, 2}});  // same as base output -> foldable
  graph.ConstantFoldIdentity();
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("base"));
  MINI_LLAMA_ASSERT_FALSE(graph.HasNode("copy"), "identity node folded");
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("identity"), "shape-changing op kept");
});

TEST("graph_optimize_end_to_end", () {
  OperatorGraph graph;
  graph.AddNode("a", "linear", {}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("b", "linear", {"a"}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("dangling", "linear", {}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("dup", "linear", {"a"}, TensorSpec{"f32", {2, 2, 2}});
  auto order = graph.Optimize(true, true, false);
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("a"));
  MINI_LLAMA_ASSERT_FALSE(graph.HasNode("dangling"));
  MINI_LLAMA_ASSERT_EQ(graph.NodeIds()->size(), 2u, "only a and b remain");
});

TEST("graph_executor_execute_with_registered_op", () {
  auto& reg = mini_llama::OperatorRegistry::Instance();
  reg.RegisterBuiltinOps();
  // Register a simple identity executor for graph execution.
  reg.RegisterExecutor("copy", [](const std::string&,
                                 const std::vector<Tensor>& in) {
    return std::vector<Tensor>{in.empty() ? MakeTensor1D(1) : in[0]};
  });

  OperatorGraph graph;
  graph.AddNode("a", "copy", {}, TensorSpec{"f32", {2, 2, 2}});
  graph.AddNode("b", "copy", {"a"}, TensorSpec{"f32", {2, 2, 2}});

  GraphExecutor executor(graph);
  bool ok = executor.Execute();
  MINI_LLAMA_ASSERT_TRUE(ok, "executor should succeed");
  auto* out = executor.TopoOrder();
  MINI_LLAMA_ASSERT_EQ(out->size(), 2u, "two nodes executed");

  // Final output node is b; check its produced tensor shape via materialize.
  auto spec = graph.OutputSpec("b");
  Tensor materialized = MaterializeTensor(spec);
  MINI_LLAMA_ASSERT_EQ(materialized.shape.size(), 3u, "materialized 3D");
  MINI_LLAMA_ASSERT_EQ(materialized.shape[0], 2, "shape[0]");
});

TEST("graph_executor_missing_executor_throws", () {
  auto& reg = mini_llama::OperatorRegistry::Instance();
  reg.RegisterBuiltinOps();
  OperatorGraph graph;
  graph.AddNode("a", "no-such-exec-op", {},
                TensorSpec{"f32", {2, 2, 2}});
  GraphExecutor executor(graph);
  bool threw = false;
  try {
    executor.Execute();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  MINI_LLAMA_ASSERT_TRUE(threw, "missing executor should throw");
});

TEST("graph_fuse_silu_elementwise_mul", () {
  OperatorGraph graph;
  graph.AddNode("x", "linear", {}, TensorSpec{"f32", {4}});
  graph.AddNode("silu", "silu", {"x"}, TensorSpec{"f32", {4}});
  graph.AddNode("up", "linear", {"x"}, TensorSpec{"f32", {4}});
  graph.AddNode("mul", "elementwise_mul", {"silu", "up"},
                TensorSpec{"f32", {4}});
  graph.FuseActivationPairs();
  MINI_LLAMA_ASSERT_FALSE(graph.HasNode("silu"), "silu fused away");
  MINI_LLAMA_ASSERT_TRUE(graph.HasNode("mul"));
  const mini_llama::GraphNode* fused = graph.GetNode("mul");
  MINI_LLAMA_ASSERT_TRUE(fused != nullptr, "fused node exists");
  MINI_LLAMA_ASSERT_EQ(fused->op, std::string("swiglu"), "mul became swiglu");
  auto inputs = graph.InputIds("mul");
  MINI_LLAMA_ASSERT_EQ(inputs->size(), 2u, "two swiglu inputs");
  MINI_LLAMA_ASSERT_TRUE((*inputs)[0] == "x" || (*inputs)[1] == "x",
                         "swiglu reads x directly");
});

TEST("graph_executor_bound_node_executor", () {
  OperatorGraph graph;
  // Op names are intentionally unregistered so only bound executors can run.
  graph.AddNode("a", "bound-only-op", {}, TensorSpec{"f32", {4}});
  graph.AddNode("b", "bound-only-op", {"a"}, TensorSpec{"f32", {4}});
  GraphExecutor executor(graph);
  executor.SetNodeExecutor(
      "a", [](const std::string&, const std::vector<Tensor>&) {
        return std::vector<Tensor>{MakeTensor1D(4, 2.0f)};
      });
  executor.SetNodeExecutor(
      "b", [](const std::string&, const std::vector<Tensor>& in) {
        return std::vector<Tensor>{in.at(0)};
      });
  MINI_LLAMA_ASSERT_TRUE(executor.Execute(), "bound executors run");
  MINI_LLAMA_ASSERT_EQ(executor.ProducedTensor("b").data[0], 2.0f,
                       "tensor flowed through the edge");
});
