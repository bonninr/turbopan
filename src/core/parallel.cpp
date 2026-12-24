#include "turbopan/parallel.h"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace turbopan {

namespace {

// One parallel_run call. Workers hold a shared_ptr, so a worker that wakes up
// late finds an exhausted job instead of claiming into the next one.
struct Job {
  const std::function<void(int)>* fn = nullptr;
  int tasks = 0;
  std::atomic<int> next{0};
  std::atomic<int> helpers{0};  // worker slots still available
  std::atomic<int> done{0};
  std::mutex error_mutex;
  std::exception_ptr error;
};

// True while this thread executes a task: nested calls run inline.
thread_local bool t_in_task = false;

class ThreadPool {
 public:
  static ThreadPool& instance() {
    static ThreadPool pool;
    return pool;
  }

  int size() const { return static_cast<int>(threads_.size()) + 1; }

  // Tasks are claimed dynamically, so `tasks` may exceed the thread count.
  void run(int tasks, int max_threads, const std::function<void(int)>& fn) {
    if (tasks <= 0) return;
    if (tasks == 1 || max_threads <= 1 || size() == 1 || t_in_task) {
      for (int t = 0; t < tasks; ++t) fn(t);
      return;
    }
    auto job = std::make_shared<Job>();
    job->fn = &fn;
    job->tasks = tasks;
    job->helpers.store(std::min({tasks, max_threads, size()}) - 1, std::memory_order_relaxed);

    std::unique_lock<std::mutex> caller(caller_mutex_);  // one job at a time
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_ = job;
      ++generation_;
    }
    cv_.notify_all();
    work(*job);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      done_cv_.wait(lock, [&] { return job->done.load(std::memory_order_acquire) == tasks; });
      job_.reset();
    }
    caller.unlock();
    if (job->error) std::rethrow_exception(job->error);
  }

 private:
  ThreadPool() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    const int extra = static_cast<int>(hw) - 1;
    threads_.reserve(static_cast<std::size_t>(extra));
    for (int i = 0; i < extra; ++i) threads_.emplace_back([this] { worker(); });
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  void work(Job& job) {
    t_in_task = true;
    int finished = 0;
    for (int t = job.next.fetch_add(1); t < job.tasks; t = job.next.fetch_add(1)) {
      try {
        (*job.fn)(t);
      } catch (...) {
        std::lock_guard<std::mutex> lock(job.error_mutex);
        if (!job.error) job.error = std::current_exception();
      }
      ++finished;
    }
    t_in_task = false;
    if (finished > 0 &&
        job.done.fetch_add(finished, std::memory_order_acq_rel) + finished == job.tasks) {
      std::lock_guard<std::mutex> lock(mutex_);
      done_cv_.notify_all();
    }
  }

  void worker() {
    std::uint64_t seen = 0;
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return generation_ != seen || stop_; });
        if (stop_) return;
        seen = generation_;
        job = job_;
      }
      if (job && job->helpers.fetch_sub(1, std::memory_order_relaxed) > 0) work(*job);
    }
  }

  std::vector<std::thread> threads_;
  std::mutex caller_mutex_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::shared_ptr<Job> job_;
  bool stop_ = false;
  std::uint64_t generation_ = 0;
};

std::atomic<int>& override_threads() {
  static std::atomic<int> value{0};
  return value;
}

int env_threads() {
  static const int value = [] {
    if (const char* env = std::getenv("TURBOPAN_THREADS")) {
      const int n = std::atoi(env);
      if (n > 0) return n;
    }
    return 0;
  }();
  return value;
}

}  // namespace

int num_threads() {
  const int override = override_threads().load(std::memory_order_relaxed);
  if (override > 0) return override;
  const int env = env_threads();
  if (env > 0) return env;
  return ThreadPool::instance().size();
}

void set_num_threads(int n) {
  override_threads().store(n > 0 ? n : 0, std::memory_order_relaxed);
}

void parallel_run(int tasks, const std::function<void(int)>& job) {
  ThreadPool::instance().run(tasks, num_threads(), job);
}

}  // namespace turbopan
