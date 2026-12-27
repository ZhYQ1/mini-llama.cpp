// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "tests/test_main.h"
#include "tests/test_names.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "mini_llama/backer.h"
#include "mini_llama/hardware_profile.h"
#include "mini_llama/operator_registry.h"
#include "mini_llama/operator_tuner.h"
#include "mini_llama/ops.h"
#include "mini_llama/tensor.h"
#include "mini_llama/thread_pool.h"

using mini_llama::CpuBacker;
using mini_llama::CudaBacker;
using mini_llama::DeviceDelegateBacker;
using mini_llama::HardwareKind;
using mini_llama::HardwareProfile;
using mini_llama::KernelTuningCandidate;
using mini_llama::KernelTuningResult;
using mini_llama::OperatorRegistry;
using mini_llama::OperatorTuner;
using mini_llama::WorkloadProfile;

#define TEST_BACKER_REGISTRY() \
  ::mini_llama::OperatorRegistry::Instance().RegisterBuiltinOps();

TEST("operator_registry_builtin_ops", () {
  TEST_BACKER_REGISTRY();
  auto& reg = OperatorRegistry::Instance();
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("matmul"));
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("linear"));
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("rmsnorm"));
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("softmax"));
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("rope"));
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("silu"));
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("swiglu"));
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("elementwise_mul"));
  MINI_LLAMA_ASSERT_TRUE(reg.HasOp("argmax"));
  auto names = reg.ListOps();
  MINI_LLAMA_ASSERT_EQ(names.size(), 9u, "builtin op count");
});

TEST("operator_registry_has_op_unknown", () {
  auto& reg = OperatorRegistry::Instance();
  MINI_LLAMA_ASSERT_FALSE(reg.HasOp("no-such-op"));
  bool threw = false;
  try {
    reg.GetOp("no-such-op");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  MINI_LLAMA_ASSERT_TRUE(threw, "unknown op should throw");
});

TEST("operator_registry_has_executor", () {
  auto& reg = OperatorRegistry::Instance();
  reg.RegisterBuiltinOps();
  TEST_BACKER_REGISTRY();
  MINI_LLAMA_ASSERT_TRUE(reg.HasExecutor("matmul"));
  MINI_LLAMA_ASSERT_FALSE(reg.HasExecutor("no-such-exec"));
});

TEST("cpu_backer_can_run_builtin_ops", () {
  TEST_BACKER_REGISTRY();
  CpuBacker cpu;
  MINI_LLAMA_ASSERT_TRUE(cpu.CanRunOp("matmul"));
  MINI_LLAMA_ASSERT_TRUE(cpu.CanRunOp("rmsnorm"));
  MINI_LLAMA_ASSERT_TRUE(cpu.CanRunOp("softmax"));
  MINI_LLAMA_ASSERT_FALSE(cpu.CanRunOp("no-such-op"));
  MINI_LLAMA_ASSERT_EQ(cpu.kind(), mini_llama::BackerKind::kCpu);
  MINI_LLAMA_ASSERT_EQ(cpu.capability().kind, mini_llama::BackerKind::kCpu);
});

TEST("cpu_backer_executes_real_rmsnorm", () {
  TEST_BACKER_REGISTRY();
  mini_llama::Tensor x({64}, 0.5f);
  mini_llama::Tensor w({64}, 1.0f);
  CpuBacker cpu;

  mini_llama::Tensor out;
  MINI_LLAMA_ASSERT_TRUE(cpu.RunOp("rmsnorm", {x, w}, out));

  const auto expected = mini_llama::RmsNorm(x, w, 1e-6f);
  MINI_LLAMA_ASSERT_EQ(out.size(), expected.size());
  double max_diff = 0.0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    max_diff = std::max(max_diff,
                        std::fabs(static_cast<double>(out.data[i]) -
                                  static_cast<double>(expected.data[i])));
  }
  MINI_LLAMA_ASSERT_TRUE(max_diff < 1e-6);

  // Full dispatch path: backer -> registry lookup -> executor.
  constexpr int kIters = 2000;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kIters; ++i) {
    mini_llama::Tensor sink;
    cpu.RunOp("rmsnorm", {x, w}, sink);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double per_call_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
  std::printf("[measure] cpu backer dispatch rmsnorm(64): %.2f us/call\n",
              per_call_us);
});

TEST("cpu_backer_run_op_dispatch", () {
  auto& reg = OperatorRegistry::Instance();
  reg.RegisterBuiltinOps();
  reg.RegisterExecutor(
      "matmul", [](const std::string& op,
                   const std::vector<mini_llama::Tensor>& in) {
        return std::vector<mini_llama::Tensor>{
            mini_llama::MakeTensor2D(2, 4)};
      });
  CpuBacker cpu;
  mini_llama::Tensor a = mini_llama::MakeTensor2D(2, 3);
  mini_llama::Tensor b = mini_llama::MakeTensor2D(3, 4);
  mini_llama::Tensor out;
  MINI_LLAMA_ASSERT_TRUE(cpu.RunOp("matmul", {a, b}, out));
  MINI_LLAMA_ASSERT_EQ(out.shape.size(), 2u, "out 2D");
  MINI_LLAMA_ASSERT_EQ(out.shape[0], 2, "out rows");
  MINI_LLAMA_ASSERT_EQ(out.shape[1], 4, "out cols");
});

TEST("cpu_backer_run_op_unsupported_returns_false", () {
  CpuBacker cpu;
  mini_llama::Tensor in = mini_llama::MakeTensor1D(4);
  mini_llama::Tensor out;
  MINI_LLAMA_ASSERT_FALSE(cpu.RunOp("no-such-op", {in}, out));
});

TEST("hardware_profile_detect_is_cpu", () {
  auto profile = HardwareProfile::Detect();
  MINI_LLAMA_ASSERT_EQ(profile.kind, HardwareKind::kCpu);
  MINI_LLAMA_ASSERT_TRUE(profile.platform == "cpu");
  MINI_LLAMA_ASSERT_FALSE(profile.has_accelerator);
});

TEST("workload_profile_name_roundtrip", () {
  MINI_LLAMA_ASSERT_EQ(mini_llama::WorkloadProfileName(mini_llama::WorkloadProfile::kComputeBound),
                       "compute-bound", "name");
  MINI_LLAMA_ASSERT_EQ(mini_llama::WorkloadProfileName(mini_llama::WorkloadProfile::kMemoryBound),
                       "memory-bound", "name");
  MINI_LLAMA_ASSERT_EQ(mini_llama::WorkloadProfileName(mini_llama::WorkloadProfile::kBalanced),
                       "balanced", "name");
});

TEST("backer_selection_prefer_cpu_fallback", () {
  auto& reg = OperatorRegistry::Instance();
  reg.RegisterBuiltinOps();
  std::vector<std::shared_ptr<const mini_llama::Backer>> backers;
  backers.push_back(std::make_shared<mini_llama::CpuBacker>());
  backers.push_back(std::make_shared<mini_llama::CudaBacker>(false));
  auto selected = mini_llama::SelectBacker(HardwareProfile::Detect(),
                                           std::size_t(1024 * 1024), backers);
  MINI_LLAMA_ASSERT_EQ(selected->kind(), mini_llama::BackerKind::kCpu);
});

TEST("backer_selection_cuda_when_built", () {
  auto& reg = OperatorRegistry::Instance();
  reg.RegisterBuiltinOps();
  std::vector<std::shared_ptr<const mini_llama::Backer>> backers;
  backers.push_back(std::make_shared<mini_llama::CpuBacker>());
  backers.push_back(std::make_shared<mini_llama::CudaBacker>(true));
  auto selected = mini_llama::SelectBacker(HardwareProfile::Detect(),
                                           std::size_t(1024 * 1024), backers);
  MINI_LLAMA_ASSERT_EQ(selected->kind(), mini_llama::BackerKind::kCuda);
});

TEST("device_delegate_backer_capability", () {
  mini_llama::BackerCapability cap;
  cap.kind = mini_llama::BackerKind::kDelegate;
  cap.profile = HardwareProfile::Detect();
  cap.device_resident_allowed = true;
  cap.profile.has_accelerator = true;
  cap.profile.accelerator_memory_bytes = 512 * 1024 * 1024;
  mini_llama::DeviceDelegateBacker delegate("arm-cpu", cap);
  MINI_LLAMA_ASSERT_EQ(delegate.kind(), mini_llama::BackerKind::kDelegate);
  MINI_LLAMA_ASSERT_TRUE(delegate.CanRunOp("matmul"));
  mini_llama::Tensor dummy_out{};
  MINI_LLAMA_ASSERT_FALSE(delegate.RunOp("matmul", {}, dummy_out));
});

TEST("operator_tuner_plan_and_choose", () {
  OperatorTuner::Instance();
  auto& tuner = OperatorTuner::Instance();
  tuner.RegisterCandidate("silu", KernelTuningCandidate{
      "cpu-silu", "cpu elementwise", "cpu", 0.5,
  });
  tuner.RegisterCandidate("silu", KernelTuningCandidate{
      "cuda-silu", "cuda linear", "cuda", 0.2,
  });
  auto profile = HardwareProfile::Detect();
  auto result = tuner.Plan("silu", profile);
  MINI_LLAMA_ASSERT_EQ(result.chosen_kernel, "cuda-silu");
  MINI_LLAMA_ASSERT_EQ(result.considered.size(), 2u, "two candidates");

  auto chosen = tuner.Choose(result, profile,
                              {mini_llama::BackerKind::kCpu,
                               mini_llama::BackerKind::kCuda});
  MINI_LLAMA_ASSERT_EQ(chosen.kernel_name, "cuda-silu");
});

TEST("operator_tuner_unknown_op_fallback", () {
  OperatorTuner::Instance();
  auto result = OperatorTuner::Instance().Plan("no-such-op", HardwareProfile::Detect());
  MINI_LLAMA_ASSERT_EQ(result.chosen_kernel, "cpu-fallback");
  MINI_LLAMA_ASSERT_EQ(result.considered.size(), 1u, "one fallback candidate");
});

TEST("operator_tuner_profiles_candidates", () {
  auto& tuner = OperatorTuner::Instance();
  tuner.ClearCache();
  tuner.RegisterCandidate("bench-silu", KernelTuningCandidate{
      "serial-silu", "single threaded sigmoid", "cpu", 0.0});
  tuner.RegisterCandidate("bench-silu", KernelTuningCandidate{
      "parallel-silu", "thread pool sigmoid", "cpu", 0.0});

  constexpr int kElems = 1 << 18;
  mini_llama::Tensor buf = mini_llama::MakeTensor1D(kElems);
  auto run = [&buf](const std::string& kernel_name) {
    if (kernel_name == "serial-silu") {
      for (int i = 0; i < kElems; ++i) {
        buf.data[i] = 1.0f / (1.0f + std::exp(-buf.data[i]));
      }
      return;
    }
    mini_llama::ParallelFor(kElems, [&buf](int begin, int end) {
      for (int i = begin; i < end; ++i) {
        buf.data[i] = 1.0f / (1.0f + std::exp(-buf.data[i]));
      }
    });
  };

  const auto profile = HardwareProfile::Detect();
  auto result = tuner.Profile("bench-silu", profile, run, 1, 5);
  MINI_LLAMA_ASSERT_EQ(result.considered.size(), 2u, "two candidates profiled");
  for (const auto& cand : result.considered) {
    MINI_LLAMA_ASSERT_TRUE(cand.measured_ms >= 0.0, "candidate was timed");
    MINI_LLAMA_ASSERT_EQ(cand.sample_count, 5, "five timing samples");
  }
  MINI_LLAMA_ASSERT_TRUE(!result.from_cache, "first plan is not cached");

  // The chosen kernel must be the fastest measured candidate.
  double best = -1.0;
  for (const auto& cand : result.considered) {
    if (best < 0.0 || cand.measured_ms < best) {
      best = cand.measured_ms;
    }
  }
  double chosen_ms = -1.0;
  for (const auto& cand : result.considered) {
    if (cand.kernel_name == result.chosen_kernel) {
      chosen_ms = cand.measured_ms;
    }
  }
  MINI_LLAMA_ASSERT_TRUE(chosen_ms >= 0.0, "chosen candidate measured");
  MINI_LLAMA_ASSERT_TRUE(chosen_ms <= best + 1e-9, "chosen is fastest");

  auto cached = tuner.Plan("bench-silu", profile);
  MINI_LLAMA_ASSERT_TRUE(cached.from_cache, "second plan served from cache");
  MINI_LLAMA_ASSERT_EQ(cached.chosen_kernel, result.chosen_kernel);

  const std::string table = OperatorTuner::FormatTuningTable(result);
  std::printf("%s", table.c_str());
  MINI_LLAMA_ASSERT_TRUE(table.find("measured") != std::string::npos,
                         "table marks measured rows");
  MINI_LLAMA_ASSERT_TRUE(table.find(result.chosen_kernel) != std::string::npos,
                         "table lists chosen kernel");
});

