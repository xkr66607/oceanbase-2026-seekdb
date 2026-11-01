#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <pthread.h>

namespace oceanbase {
namespace common {
namespace obvsag {

// Synchronous FIFO for the fixed hipVS implementation. The large stack is needed
// by its CAGRA build/search call chain; one resident thread also retains the
// runtime's per-thread state between SQL calls. This does not implement ANN.
class CuvsTaskExecutor final {
public:
  explicit CuvsTaskExecutor(size_t stack_bytes = 32UL * 1024 * 1024)
  {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) { return; }
    int rc = pthread_attr_setstacksize(&attr, stack_bytes);
    if (rc == 0) { rc = pthread_create(&worker_, &attr, &CuvsTaskExecutor::entry, this); }
    pthread_attr_destroy(&attr);
    ready_ = rc == 0;
  }

  ~CuvsTaskExecutor()
  {
    if (ready_) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
      }
      work_ready_.notify_one();
      pthread_join(worker_, nullptr);
    }
  }

  CuvsTaskExecutor(const CuvsTaskExecutor &) = delete;
  CuvsTaskExecutor &operator=(const CuvsTaskExecutor &) = delete;

  bool run(void *(*function)(void *), void *argument)
  {
    if (!ready_ || function == nullptr) { return false; }
    // A nested synchronous operation must not queue behind its own caller.
    if (pthread_equal(pthread_self(), worker_)) {
      try { function(argument); return true; } catch (...) { return false; }
    }
    Task task(function, argument);
    std::unique_lock<std::mutex> lock(mutex_);
    if (stopping_) { return false; }
    if (tail_ != nullptr) { tail_->next = &task; } else { head_ = &task; }
    tail_ = &task;
    work_ready_.notify_one();
    completed_.wait(lock, [&task] { return task.done; });
    return task.success;
  }

private:
  struct Task {
    Task(void *(*fn)(void *), void *arg) : function(fn), argument(arg) {}
    void *(*function)(void *);
    void *argument;
    Task *next = nullptr;
    bool done = false;
    bool success = false;
  };

  static void *entry(void *argument)
  {
    static_cast<CuvsTaskExecutor *>(argument)->work();
    return nullptr;
  }

  void work()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      work_ready_.wait(lock, [this] { return head_ != nullptr || stopping_; });
      if (head_ == nullptr) { return; }
      Task *task = head_;
      head_ = task->next;
      if (head_ == nullptr) { tail_ = nullptr; }
      lock.unlock();
      bool success = true;
      try { task->function(task->argument); } catch (...) { success = false; }
      lock.lock();
      task->success = success;
      task->done = true;
      // The caller owns task on its stack and cannot return before this point.
      completed_.notify_all();
    }
  }

  pthread_t worker_{};
  bool ready_ = false;
  bool stopping_ = false;
  Task *head_ = nullptr;
  Task *tail_ = nullptr;
  std::mutex mutex_;
  std::condition_variable work_ready_;
  std::condition_variable completed_;
};

} // namespace obvsag
} // namespace common
} // namespace oceanbase
