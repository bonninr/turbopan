// Medians of moving windows.
//
// The numbers of the window lie in order in a row of memory. One that enters
// takes the place of one that leaves, and only those between the two move.
#include <algorithm>
#include <cstring>
#include <vector>

#include "algo_detail.h"

namespace turbopan::algo {
namespace {

using namespace detail;

constexpr i64 kWidest = 1 << 12;  // beyond it, moves cost more than a tree

inline i64 place_of(const double* v, i64 n, double x) {  // how many lie below x
  const double* at = v;
  while (n > 1) {
    const i64 half = n / 2;
    at += at[half - 1] < x ? half : 0;
    n -= half;
  }
  return at - v + (n == 1 && *at < x ? 1 : 0);
}

struct Ordered {
  std::vector<double> held;
  i64 n = 0;
  explicit Ordered(i64 room) : held(static_cast<size_t>(room) + 1) {}
  void move(i64 to, i64 from, i64 count) { std::memmove(held.data() + to, held.data() + from, static_cast<size_t>(count) * 8); }
  void enter(double x) {
    const i64 at = place_of(held.data(), n, x);
    move(at + 1, at, n - at);
    held[static_cast<size_t>(at)] = x;
    ++n;
  }
  void leave(double x) {
    const i64 at = place_of(held.data(), n, x);
    --n;
    move(at, at + 1, n - at);
  }
  void replace(double old, double x) {
    i64 gone = place_of(held.data(), n, old), at = place_of(held.data(), n, x);
    if (at > gone) {
      --at;
      move(gone, gone + 1, at - gone);
    } else {
      move(at + 1, at, gone - at);
    }
    held[static_cast<size_t>(at)] = x;
  }
  double median() const {
    const double* v = held.data() + n / 2;
    return n % 2 ? *v : (*v + v[-1]) / 2;
  }
};

void medians(const double* v, const i64* start, const i64* end, i64 lo, i64 hi, i64 widest, i64 least, double* out) {
  Ordered window(widest);
  const auto there = [](double x) { return x == x; };
  i64 a = start[lo], b = a;
  for (; b < end[lo]; ++b)
    if (there(v[b])) window.held[static_cast<size_t>(window.n++)] = v[b];
  std::sort(window.held.begin(), window.held.begin() + window.n);
  for (i64 i = lo; i < hi; ++i) {
    if (a >= start[i]) {
    } else if (start[i] >= b) {  // nothing stays
      window.n = 0;
      a = b = start[i];
    } else if (start[i] == a + 1 && end[i] == b + 1 && there(v[a]) && there(v[b])) {
      window.replace(v[a++], v[b]);
      ++b;
    } else {
      for (; a < start[i]; ++a)
        if (there(v[a])) window.leave(v[a]);
    }
    for (; b < end[i]; ++b)
      if (there(v[b])) window.enter(v[b]);
    out[i] = window.n && window.n >= least ? window.median() : std::numeric_limits<double>::quiet_NaN();
  }
}

}  // namespace

bool roll_median(const double* values, i64 n, const i64* start, const i64* end, i64 windows, i64 least, double* out) {
  if (windows <= 0) return true;
  const int scan = chunk_count(windows);
  std::vector<i64> widest(static_cast<size_t>(scan), 0);  // -1: windows that do not move on
  run_chunks(scan, windows, [&](int t, i64 lo, i64 hi) {
    bool good = true;
    i64 most = 0;
    for (i64 i = lo; i < hi; ++i) {
      good &= start[i] >= 0 && start[i] <= end[i] && end[i] <= n;
      if (i > 0) good &= start[i] >= start[i - 1] && end[i] >= end[i - 1];
      most = std::max(most, end[i] - start[i]);
    }
    widest[static_cast<size_t>(t)] = good ? most : -1;
  });
  if (*std::min_element(widest.begin(), widest.end()) < 0) return false;
  const i64 most = *std::max_element(widest.begin(), widest.end());
  if (most > kWidest) return false;
  run_chunks(chunk_count(windows, std::max<i64>(1 << 10, 8 * most)), windows,
             [&](int, i64 lo, i64 hi) { medians(values, start, end, lo, hi, most, least, out); });
  return true;
}

}  // namespace turbopan::algo
