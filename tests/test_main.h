// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef TESTS_TEST_MAIN_H_
#define TESTS_TEST_MAIN_H_

// Minimal c++ test runner header (declarations only)

#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/test_names.h"

// Test registry
struct TestCase {
  std::string name;
  std::function<bool()> fn;
};

std::vector<TestCase>& TestRegistry();
void RegisterTest(const std::string& name, std::function<bool()> fn);

// Assertion helpers (inlined to avoid duplicate symbols)
inline bool AssertTrue(bool cond, const char* expr, const char* file,
                       int line) {
  if (!cond) {
    std::cerr << "  ASSERTION FAILED: " << expr << " at " << file << ":" << line
              << std::endl;
    return false;
  }
  return true;
}

inline bool AssertEqFloat(float a, float b, float tol, const char* expr_a,
                          const char* expr_b, const char* file, int line) {
  if (std::fabs(a - b) > tol) {
    std::cerr << "  ASSERTION FAILED: |" << expr_a << " - " << expr_b << "| = |"
              << a << " - " << b << "| = " << std::fabs(a - b) << " > " << tol
              << " at " << file << ":" << line << std::endl;
    return false;
  }
  return true;
}

class TestAssertionFailure : public std::runtime_error {
 public:
  TestAssertionFailure() : std::runtime_error("test assertion failed") {}
};

inline void PrintTestDetail() {}
inline void PrintTestDetail(const char* message) {
  std::cerr << "  " << message << std::endl;
}
inline void PrintTestDetail(const std::string& message) {
  std::cerr << "  " << message << std::endl;
}

#define MINI_LLAMA_ASSERT_TRUE(cond, ...)                       \
  do {                                                          \
    if (!AssertTrue((cond), #cond, __FILE__, __LINE__)) {       \
      PrintTestDetail(__VA_ARGS__);                             \
      throw TestAssertionFailure();                             \
    }                                                           \
  } while (0)
#define MINI_LLAMA_ASSERT_FALSE(cond, ...) \
  MINI_LLAMA_ASSERT_TRUE(!(cond), __VA_ARGS__)
#define MINI_LLAMA_ASSERT(cond, ...) MINI_LLAMA_ASSERT_TRUE(cond, __VA_ARGS__)
#define MINI_LLAMA_ASSERT_EQ(a, b, ...)                                  \
  do {                                                                   \
    if (!AssertTrue((a) == (b), #a " == " #b, __FILE__, __LINE__)) {    \
      PrintTestDetail(__VA_ARGS__);                                      \
      throw TestAssertionFailure();                                      \
    }                                                                    \
  } while (0)
#define MINI_LLAMA_ASSERT_NEAR(a, b, tol, ...)                           \
  do {                                                                   \
    if (!AssertEqFloat((a), (b), (tol), #a, #b, __FILE__, __LINE__)) {  \
      PrintTestDetail(__VA_ARGS__);                                      \
      throw TestAssertionFailure();                                      \
    }                                                                    \
  } while (0)
#define MINI_LLAMA_ASSERT_FAIL(msg)                                       \
  do {                                                                    \
    std::cerr << "  ASSERTION FAILED: " << msg << " at " << __FILE__      \
              << ":" << __LINE__ << std::endl;                            \
    throw TestAssertionFailure();                                         \
  } while (0)

#define MINI_LLAMA_TEST_JOIN_IMPL(a, b) a##b
#define MINI_LLAMA_TEST_JOIN(a, b) MINI_LLAMA_TEST_JOIN_IMPL(a, b)
#define TEST(name, ...)                                                       \
  static const int MINI_LLAMA_TEST_JOIN(mini_llama_test_, __LINE__) =         \
      []() -> int {                                                           \
        RegisterTest(name, []() -> bool {                                     \
          auto test_fn = [] __VA_ARGS__;                                      \
          test_fn();                                                          \
          return true;                                                        \
        });                                                                   \
        return 0;                                                             \
      }()

#endif  // TESTS_TEST_MAIN_H_
