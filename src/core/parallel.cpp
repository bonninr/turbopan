#include "turbopan/parallel.h"

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#if !defined(_WIN32)
#include <pthread.h>
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

namespace turbopan {

namespace {

inline void pause() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_pause();
#elif defined(__aarch64__) && defined(__GNUC__)
  __asm__ __volatile__("yield");
#endif
}

// The processors in a row, those that share a last cache side by side.
//
// Task t of a job goes to the processor at the same place in that row if it
// is free. Loops over one column cut it the same way every time, so its parts
// are found in the cache that read them before: on processors with several
// last caches that is many times faster than memory, and than the cache of
// others.
class Seats {
 public:
  struct Seat {
    int at = 0, first = 0, last = 1;  // its place; those of the cache it belongs to
  };

  static const Seats& instance() {
    static const Seats seats;
    return seats;
  }

  int count() const { return count_; }
  int caches() const { return caches_; }

  // That of the processor this thread runs on, or the one with this number
  // where the system does not tell.
  Seat mine(int number) const {
#if defined(__linux__)
    const int cpu = sched_getcpu();
    if (cpu >= 0 && cpu < static_cast<int>(of_cpu_.size()) && of_cpu_[static_cast<std::size_t>(cpu)].at >= 0)
      return of_cpu_[static_cast<std::size_t>(cpu)];
#endif
    return {number % count_, 0, count_};
  }

 private:
  Seats() {
    count_ = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#if defined(__linux__)
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return;
    // Processors by the first one that shares their last cache, then by the
    // first one of their core.
    const auto first_of = [](int cpu, const char* list) {
      std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + list);
      int first = 0;
      return file >> first ? first : -1;
    };
    std::map<std::pair<int, std::pair<int, int>>, int> row;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &allowed)) continue;
      const int cache = first_of(cpu, "/cache/index3/shared_cpu_list");
      const int core = first_of(cpu, "/topology/thread_siblings_list");
      row[{cache, {core < 0 ? cpu : core, cpu}}] = cpu;
      of_cpu_.resize(static_cast<std::size_t>(cpu) + 1, Seat{-1, 0, 1});
    }
    if (row.empty()) return;
    count_ = static_cast<int>(row.size());
    caches_ = 0;
    int at = 0;
    for (auto it = row.begin(); it != row.end();) {
      const int first = at;
      auto end = it;
      for (; end != row.end() && end->first.first == it->first.first; ++end) ++at;
      int k = first;
      ++caches_;
      for (; it != end; ++it) of_cpu_[static_cast<std::size_t>(it->second)] = {k++, first, at};
    }
#endif
  }

  int count_ = 1, caches_ = 1;
  std::vector<Seat> of_cpu_;
};

// One parallel_run call. Workers hold a shared_ptr, so a worker that wakes up
// late finds an exhausted job instead of claiming into the next one.
struct Job {
  Job(const std::function<void(int)>& f, int count) : fn(&f), tasks(count), taken(new std::atomic<char>[static_cast<std::size_t>(count)]) {
    for (int t = 0; t < count; ++t) taken[static_cast<std::size_t>(t)].store(0, std::memory_order_relaxed);
  }

  const std::function<void(int)>* fn;
  int tasks;
  std::unique_ptr<std::atomic<char>[]> taken;
  std::atomic<int> left{0};     // tasks nobody has claimed
  std::atomic<int> helpers{0};  // worker slots still available
  std::atomic<int> done{0};
  std::mutex error_mutex;
  std::exception_ptr error;

  bool claim(int t) {
    auto& flag = taken[static_cast<std::size_t>(t)];
    if (flag.load(std::memory_order_relaxed) || flag.exchange(1, std::memory_order_relaxed)) return false;
    left.fetch_sub(1, std::memory_order_relaxed);
    return true;
  }
};

// Goes through the tasks of a job from a seat on: first those from its own
// place to the end of its cache's share, then the rest of that share, then
// those of the other caches, one after the other.
class Claims {
 public:
  Claims(Job& job, Seats::Seat seat) : job_(job) {
    const std::int64_t count = Seats::instance().count(), tasks = job.tasks;
    const auto place = [&](int at) { return static_cast<int>(tasks * at / count); };
    first_ = place(seat.first);
    end_ = place(seat.last);
    from_ = at_ = place(seat.at);
  }

  int next() {  // -1: none left
    while (job_.left.load(std::memory_order_relaxed) > 0) {
      if (at_ < end_) {
        if (job_.claim(at_++)) return at_ - 1;
      } else if (from_ > first_) {  // back to what lies before the seat
        end_ = from_;
        at_ = from_ = first_;
      } else if (!outside_) {
        outside_ = true;
        at_ = from_ = first_ = 0;
        end_ = job_.tasks;
      } else {
        return -1;
      }
    }
    return -1;
  }

 private:
  Job& job_;
  int first_ = 0, end_ = 0, from_ = 0, at_ = 0;
  bool outside_ = false;
};

// True while this thread executes a task: nested calls run inline.
thread_local bool t_in_task = false;

class ThreadPool {
 public:
  // Never destroyed: joining threads while the process unloads can hang. A
  // process made by fork has none of the threads, and maybe a lock that one of
  // them held, so it starts over with a pool of its own.
  static ThreadPool& instance() {
    ThreadPool* pool = current().load(std::memory_order_acquire);
    if (pool) return *pool;
    static std::mutex making;
    std::lock_guard<std::mutex> lock(making);
    if (pool = current().load(std::memory_order_acquire); !pool) {
#if !defined(_WIN32)
      static const int noted = pthread_atfork(nullptr, nullptr, [] { current().store(nullptr, std::memory_order_release); });
      (void)noted;
#endif
      current().store(pool = new ThreadPool, std::memory_order_release);
    }
    return *pool;
  }

  int size() const { return static_cast<int>(threads_.size()) + 1; }

  // Tasks are claimed dynamically, so `tasks` may exceed the thread count.
  void run(int tasks, int max_threads, const std::function<void(int)>& fn) {
    if (tasks <= 0) return;
    if (tasks == 1 || max_threads <= 1 || size() == 1 || t_in_task) {
      for (int t = 0; t < tasks; ++t) fn(t);
      return;
    }
    auto job = std::make_shared<Job>(fn, tasks);
    job->left.store(tasks, std::memory_order_relaxed);
    job->helpers.store(std::min({tasks, max_threads, size()}) - 1, std::memory_order_relaxed);

    std::unique_lock<std::mutex> caller(caller_mutex_);  // one job at a time
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_ = job;
      ++generation_;
    }
    cv_.notify_all();
    work(*job, 0);
    // The others are about to finish as well: asleep, it would take longer to
    // hear of it.
    for (int k = 0; k < kSpins && job->done.load(std::memory_order_acquire) != tasks; ++k) pause();
    {
      std::unique_lock<std::mutex> lock(mutex_);
      done_cv_.wait(lock, [&] { return job->done.load(std::memory_order_acquire) == tasks; });
      job_.reset();
    }
    caller.unlock();
    if (job->error) std::rethrow_exception(job->error);
  }

 private:
  static constexpr int kSpins = 2000;

  static std::atomic<ThreadPool*>& current() {
    static std::atomic<ThreadPool*> pool{nullptr};
    return pool;
  }

  ThreadPool() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    const int extra = static_cast<int>(hw) - 1;
    threads_.reserve(static_cast<std::size_t>(extra));
    try {
      for (int i = 0; i < extra; ++i) threads_.emplace_back([this, i] { worker(i + 1); });
    } catch (const std::system_error&) {  // the system has no more threads to give
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  void work(Job& job, int number) {
    t_in_task = true;
    int finished = 0;
    Claims claims(job, Seats::instance().mine(number));
    for (int t = claims.next(); t >= 0; t = claims.next()) {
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

  void worker(int number) {
    std::uint64_t seen = 0;
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return generation_ != seen; });
        seen = generation_;
        job = job_;
      }
      if (job && job->helpers.fetch_sub(1, std::memory_order_relaxed) > 0) work(*job, number);
    }
  }

  std::vector<std::thread> threads_;
  std::mutex caller_mutex_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::shared_ptr<Job> job_;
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

int last_caches() { return Seats::instance().caches(); }

void parallel_run(int tasks, const std::function<void(int)>& job) {
  ThreadPool::instance().run(tasks, num_threads(), job);
}

}  // namespace turbopan
