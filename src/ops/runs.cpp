// Groups whose rows lie together: numbers of groups that never fall. Each task
// takes the groups that begin in its part of the rows.
#include <atomic>
#include <cmath>

#include "algo_detail.h"

namespace turbopan::algo {
namespace {

using namespace detail;

// The sum as numpy adds up a row: in halves, down to 128 numbers in 8 lanes.
double pairwise(const double* a, i64 n) {
  if (n < 8) {
    double sum = -0.0;
    for (i64 i = 0; i < n; ++i) sum += a[i];
    return sum;
  }
  if (n <= 128) {
    double r[8];
    std::copy(a, a + 8, r);
    i64 i = 8;
    for (; i + 8 <= n; i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    double sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) sum += a[i];
    return sum;
  }
  i64 half = n / 2;
  half -= half % 8;
  return pairwise(a, half) + pairwise(a + half, n - half);
}

inline bool falls(const i64* ids, i64 lo, i64 hi) {  // whether an item of [lo, hi) is below the one before it
  bool bad = false;
  for (i64 i = std::max<i64>(lo, 1); i < hi; ++i) bad |= ids[i] < ids[i - 1];
  return bad;
}

// f(first row, last row, first group, last group) over parts that hold whole groups.
template <class F>
bool over_groups(const i64* ids, i64 n, i64 groups, i64 grain, F&& f) {
  if (n <= 0) return false;
  if (ids[0] < 0 || ids[n - 1] >= groups || !never_falls(ids, n)) return false;
  const int chunks = chunk_count(n, grain);
  const auto edge = [&](int t) {
    i64 at = n * t / chunks;
    while (at > 0 && at < n && ids[at] == ids[at - 1]) ++at;
    return at;
  };
  std::atomic<bool> good{true};
  parallel_run(chunks, [&](int t) {
    const i64 lo = edge(t), hi = edge(t + 1);
    if (lo >= hi) return;
    if (!f(lo, hi, lo == 0 ? 0 : ids[lo - 1] + 1, hi == n ? groups : ids[hi - 1] + 1)) good = false;
  });
  return good;
}

template <class T>
T sum_of(const T* v, i64 n) {
  if constexpr (std::is_same_v<T, double>) {
    return n == 1 ? v[0] : v[0] + pairwise(v + 1, n - 1);
  } else {
    u64 sum = 0;
    for (i64 i = 0; i < n; ++i) sum += static_cast<u64>(v[i]);
    return static_cast<T>(sum);
  }
}

template <class T>
bool aggregate_runs(Runs how, const i64* ids, const T* values, i64 cols, i64 n, i64 groups, void* out) {
  return over_groups(ids, n, groups, 1 << 13, [&](i64 lo, i64 hi, i64 from, i64 to) {
    bool good = true;
    std::vector<double> as_double;
    for (i64 c = 0; c < cols && good; ++c) {
      const T* v = values + c * n;
      T* sums = static_cast<T*>(out) + c * groups;
      double* means = static_cast<double*>(out) + c * groups;
      i64 next = from;
      const auto gap = [&](i64 g) {
        if (next < g && how != Runs::sum) good = false;
        for (; next < g; ++next) sums[next] = T{0};
      };
      for (i64 i = lo; i < hi;) {
        const i64 g = ids[i];
        i64 end = i + 1;
        while (end < hi && ids[end] == g) ++end;
        gap(g);
        T found = v[i];
        if (how == Runs::sum) {
          found = sum_of(v + i, end - i);
        } else if (how == Runs::mean) {
          double sum;
          if constexpr (std::is_same_v<T, double>) {
            sum = sum_of(v + i, end - i);
          } else {  // numpy turns the numbers into float64 first
            as_double.assign(v + i, v + end);
            sum = sum_of(as_double.data(), end - i);
          }
          good &= sum == sum;
          means[g] = sum / static_cast<double>(end - i);
          next = g + 1;
          i = end;
          continue;
        } else if (how == Runs::least) {
          for (i64 k = i + 1; k < end; ++k) found = v[k] < found || v[k] != v[k] ? v[k] : found;
        } else {
          for (i64 k = i + 1; k < end; ++k) found = v[k] > found || v[k] != v[k] ? v[k] : found;
        }
        good &= found == found;
        sums[g] = found;
        next = g + 1;
        i = end;
      }
      gap(to);
    }
    return good;
  });
}

}  // namespace

bool never_falls(const i64* ids, i64 n) {
  if (falls(ids, 0, std::min<i64>(n, 512))) return false;
  std::atomic<bool> good{true};
  run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
    for (i64 at = lo; at < hi && good; at += 1 << 14)
      if (falls(ids, at, std::min<i64>(hi, at + (1 << 14)))) good = false;
  });
  return good;
}

bool group_runs(Runs how, const i64* ids, const void* values, bool is_float, i64 cols, i64 n, i64 groups, void* out) {
  if (is_float) return aggregate_runs(how, ids, static_cast<const double*>(values), cols, n, groups, out);
  return aggregate_runs(how, ids, static_cast<const i64*>(values), cols, n, groups, out);
}

bool shift_runs(const i64* ids, i64 n, i64 by, const u64* values, bool to_float, u64 missing, u64* out) {
  if (n <= 0 || ids[0] < 0 || !never_falls(ids, n)) return false;
  parallel_for(n, kGrain, [&](i64 lo, i64 hi) {
    // rows whose source would lie outside the table
    const i64 first = by > 0 ? std::clamp(by, lo, hi) : lo, last = by < 0 ? std::clamp(n + by, first, hi) : hi;
    for (i64 i = lo; i < first; ++i) out[i] = missing;
    if (to_float) {
      for (i64 i = first; i < last; ++i) {
        const double x = static_cast<double>(static_cast<i64>(values[i - by]));
        out[i] = ids[i - by] == ids[i] ? std::bit_cast<u64>(x) : missing;
      }
    } else {
      for (i64 i = first; i < last; ++i) out[i] = ids[i - by] == ids[i] ? values[i - by] : missing;
    }
    for (i64 i = last; i < hi; ++i) out[i] = missing;
  });
  return true;
}

bool cumsum_runs(const i64* ids, i64 n, i64 groups, const void* values, bool is_float, void* out) {
  return over_groups(ids, n, groups, 1 << 14, [&](i64 lo, i64 hi, i64, i64) {
    if (!is_float) {
      const auto* v = static_cast<const u64*>(values);
      auto* to = static_cast<u64*>(out);
      u64 sum = 0;
      for (i64 i = lo; i < hi; ++i) {
        sum = i > lo && ids[i] == ids[i - 1] ? sum + v[i] : v[i];
        to[i] = sum;
      }
      return true;
    }
    const auto* v = static_cast<const double*>(values);
    auto* to = static_cast<double*>(out);
    double sum = 0, lost = 0;
    bool good = true;
    for (i64 i = lo; i < hi; ++i) {
      if (i == lo || ids[i] != ids[i - 1]) sum = 0, lost = 0;
      if (v[i] != v[i]) {
        to[i] = v[i];
        continue;
      }
      const double y = v[i] - lost, t = sum + y;
      lost = t - sum - y;
      sum = t;
      to[i] = t;
      good &= std::isfinite(t);
    }
    return good;
  });
}

}  // namespace turbopan::algo
