// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "tests/test_main.h"

#include <algorithm>

#include "mini_llama/coverage.h"

using mini_llama::OperatorCoverage;

TEST("operator_coverage_builtin_ops_registered", () {
  auto& cov = OperatorCoverage::Instance();
  MINI_LLAMA_ASSERT_TRUE(cov.HasOp("matmul"));
  MINI_LLAMA_ASSERT_TRUE(cov.HasOp("linear"));
  MINI_LLAMA_ASSERT_TRUE(cov.HasOp("rmsnorm"));
  MINI_LLAMA_ASSERT_TRUE(cov.HasOp("rope"));
  MINI_LLAMA_ASSERT_TRUE(cov.HasOp("argmax"));
  auto* matmul = cov.GetOp("matmul");
  MINI_LLAMA_ASSERT_TRUE(matmul->cuda_device_resident);
  MINI_LLAMA_ASSERT_TRUE(matmul->device_allowed);
});

TEST("operator_coverage_uncovered_ops", () {
  auto& cov = OperatorCoverage::Instance();
  // cpu only: every op should be covered by cpu.
  auto uncovered = cov.UncoveredOps({"cpu"});
  MINI_LLAMA_ASSERT_EQ(uncovered.size(), 0u, "cpu covers all builtins");
  // device-only set: none of the builtin ops lists device-only... all list
  // device, so no uncovered.
  auto uncovered2 = cov.UncoveredOps({"device"});
  MINI_LLAMA_ASSERT_EQ(uncovered2.size(), 0u, "device covers all builtins");
});

TEST("operator_coverage_report_mentions_uncovered", () {
  auto& cov = OperatorCoverage::Instance();
  auto report = cov.CoverageReport({"cpu"});
  MINI_LLAMA_ASSERT_TRUE(report.find("operator coverage report") != std::string::npos,
                         "report header");
  MINI_LLAMA_ASSERT_TRUE(report.find("matmul") != std::string::npos,
                         "report lists matmul");
});

TEST("operator_coverage_register_custom_op", () {
  auto& cov = OperatorCoverage::Instance();
  cov.RegisterOpCoverage("new_op", {"cpu"}, false, false);
  MINI_LLAMA_ASSERT_TRUE(cov.HasOp("new_op"));
  auto uncovered = cov.UncoveredOps({"cuda"});
  bool found_new = false;
  for (const auto& o : uncovered) {
    if (o == "new_op") {
      found_new = true;
    }
  }
  MINI_LLAMA_ASSERT_TRUE(found_new, "new_op uncovered by cuda");
});
