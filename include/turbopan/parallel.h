// Parallel execution helpers (persistent thread pool).
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace turbopan {

// Number of threads used by parallel ops: explicit override, TURBOPAN_THREADS env
// var, or hardware concurrency.
int num_threads();
void set_num_threads(int n);  // 0 = automatic

// How many last-level caches the processors of this process have; 1 where the
// system does not tell.
int last_caches();

// Runs job(0..tasks-1) across the pool (including the calling thread),
// returning when all tasks are done. Tasks are claimed dynamically, so there
// may be more tasks than threads; nested calls run inline on the caller; the
// first exception thrown by a task is rethrown here.
//
// Task t of a job runs near where task t of an earlier one ran, if both have
// as many: loops that cut the same data in the same way find it in the cache.
void parallel_run(int tasks, const std::function<void(int)>& job);

// Parallel loop over [0, n) with a minimum grain size.
template <class F>
void parallel_for(std::int64_t n, std::int64_t grain, F&& f) {
  if (n <= 0) return;
  if (grain <= 0) grain = 1;
  const int threads = num_threads();
  if (threads <= 1 || n < grain) {
    f(std::int64_t{0}, n);
    return;
  }
  const int tasks = static_cast<int>(
      std::min<std::int64_t>(threads, (n + grain - 1) / grain));
  if (tasks <= 1) {
    f(std::int64_t{0}, n);
    return;
  }
  parallel_run(tasks, [&](int t) {
    const std::int64_t lo = n * t / tasks;
    const std::int64_t hi = n * (t + 1) / tasks;
    f(lo, hi);
  });
}

}  // namespace turbopan
