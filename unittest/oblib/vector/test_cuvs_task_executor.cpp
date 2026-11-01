#include "lib/vector/cuvs_task_executor.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

#ifndef CUVS_EXECUTOR_STANDALONE
#include <gtest/gtest.h>
#endif

namespace cuvs_executor_test {
using oceanbase::common::obvsag::CuvsTaskExecutor;
struct Counter {
  std::atomic<int> count{0};
  pthread_t worker{};
  bool initialized = false;
  int wrong_thread = 0;
};
static void *increment(void *argument)
{
  auto &counter = *static_cast<Counter *>(argument);
  if (!counter.initialized) {
    counter.worker = pthread_self(); counter.initialized = true;
  } else if (!pthread_equal(counter.worker, pthread_self())) { ++counter.wrong_thread; }
  ++counter.count;
  return nullptr;
}
static void *large_stack(void *)
{
  volatile char stack[4UL * 1024 * 1024];
  for (size_t i = 0; i < sizeof(stack); i += 4096) { stack[i] = 1; }
  return nullptr;
}
static void *throw_exception(void *) { throw std::runtime_error("test callback failure"); }
struct Nested { CuvsTaskExecutor *executor; Counter *counter; bool success = false; };
static void *nested(void *argument)
{
  auto *task = static_cast<Nested *>(argument);
  task->success = task->executor->run(increment, task->counter);
  return nullptr;
}
static void *no_op(void *) { return nullptr; }
static int run_tests()
{
  Counter counter;
  CuvsTaskExecutor executor;
  if (!executor.run(large_stack, nullptr)) return 1;
  std::atomic<int> errors{0};
  std::vector<std::thread> callers;
  for (int t = 0; t < 8; ++t) {
    callers.emplace_back([&] {
      for (int i = 0; i < 1000; ++i) {
        if (!executor.run(increment, &counter)) ++errors;
      }
    });
  }
  for (auto &caller : callers) caller.join();
  if (counter.count != 8000 || counter.wrong_thread || errors) return 2;
  Nested task{&executor, &counter};
  if (!executor.run(nested, &task) || !task.success || counter.count != 8001) return 3;
  if (executor.run(throw_exception, nullptr) || !executor.run(increment, &counter)) return 4;
  if (executor.run(nullptr, nullptr)) return 5;
  { CuvsTaskExecutor unavailable(1); if (unavailable.run(no_op, nullptr)) return 6; }
  for (int i = 0; i < 8; ++i) {
    CuvsTaskExecutor transient;
    if (!transient.run(no_op, nullptr)) return 7;
  }
  std::puts("executor: 8000 concurrent jobs, one thread, nested dispatch, 4 MiB stack, exception recovery and shutdown passed");
#ifdef CUVS_EXECUTOR_STANDALONE
  // Host dispatch only; these timings do not predict end-to-end GPU speedup.
  using Clock = std::chrono::steady_clock;
  const int iterations = 2000;
  auto start = Clock::now();
  for (int i = 0; i < iterations; ++i) executor.run(no_op, nullptr);
  auto resident_us = std::chrono::duration<double, std::micro>(Clock::now()-start).count()/iterations;
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  pthread_attr_setstacksize(&attr, 32UL * 1024 * 1024);
  start = Clock::now();
  for (int i = 0; i < iterations; ++i) {
    pthread_t thread;
    if (pthread_create(&thread, &attr, no_op, nullptr) || pthread_join(thread, nullptr)) return 8;
  }
  auto transient_us = std::chrono::duration<double, std::micro>(Clock::now()-start).count()/iterations;
  pthread_attr_destroy(&attr);
  std::printf("host dispatch only: resident=%.3f us, create/join=%.3f us, ratio=%.3fx\n",
              resident_us, transient_us, transient_us/resident_us);
#endif
  return 0;
}

} // namespace cuvs_executor_test

#ifdef CUVS_EXECUTOR_STANDALONE
int main() { return cuvs_executor_test::run_tests(); }
#else
TEST(CuvsTaskExecutorTest, concurrent_dispatch_and_lifetime)
{
  EXPECT_EQ(0, cuvs_executor_test::run_tests());
}
#endif
