// What one group holds while values are added to it.
#pragma once

#include <limits>
#include <type_traits>

#include "algo_detail.h"
#include "turbopan/two.h"

namespace turbopan::algo::detail {

struct IntSumCell {
  u64 s = 0;  // unsigned: wraps like numpy
  i64 n = 0;
  void add(i64 v) {
    s += static_cast<u64>(v);
    ++n;
  }
  void merge(const IntSumCell& o) {
    s += o.s;
    n += o.n;
  }
};
template <class T>
struct MinCell {
  T v = std::is_floating_point_v<T> ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max();
  i64 n = 0;
  void add(T x) {
    v = x < v ? x : v;
    ++n;
  }
  void merge(const MinCell& o) {
    v = o.v < v ? o.v : v;
    n += o.n;
  }
};
template <class T>
struct MaxCell {
  T v = std::is_floating_point_v<T> ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::min();
  i64 n = 0;
  void add(T x) {
    v = x > v ? x : v;
    ++n;
  }
  void merge(const MaxCell& o) {
    v = o.v > v ? o.v : v;
    n += o.n;
  }
};
template <class T>
struct FirstCell {
  T v = 0;
  i64 n = 0;
  void add(T x) {
    if (n++ == 0) v = x;
  }
  void merge(const FirstCell& o) {
    if (n == 0) v = o.v;
    n += o.n;
  }
};
template <class T>
struct LastCell {
  T v = 0;
  i64 n = 0;
  void add(T x) {
    v = x;
    ++n;
  }
  void merge(const LastCell& o) {
    if (o.n > 0) v = o.v;
    n += o.n;
  }
};
struct VarCell {  // Welford, merged with Chan's formula
  double mean = 0, m2 = 0;
  i64 n = 0;
  void add(double v) {
    ++n;
    const double d = v - mean;
    mean += d / static_cast<double>(n);
    m2 += d * (v - mean);
  }
  void merge(const VarCell& o) {
    if (o.n == 0) return;
    const double na = static_cast<double>(n), nb = static_cast<double>(o.n);
    const double d = o.mean - mean;
    mean += d * nb / (na + nb);
    m2 += o.m2 + d * d * na * nb / (na + nb);
    n += o.n;
  }
};

// SumCell, MeanCell and VarCell for two columns at a time, bit for bit; NaN is
// skipped.
template <bool kMean>
struct SumTwo {
  Two s, c, n;
  TURBOPAN_INLINE void add_raw(Two v, Two counts) {
    const Two y = v - c, t = s + y, lost = t - s - y;
    c = pick(counts, lost & (kMean ? lost == lost : t - t == Two(0.0)), c);
    s = pick(counts, t, s);
  }
  TURBOPAN_INLINE void add(Two v) {
    const Two ok = v == v;
    add_raw(v, ok);
    n = n + (ok & Two(1.0));
  }
  void merge(const SumTwo& o) {
    const Two all = Two(0.0) == Two(0.0);
    add_raw(o.s, all);
    add_raw(-o.c, all);
    n = n + o.n;
  }
};

struct VarTwo {
  Two mean, m2, n;
  TURBOPAN_INLINE void add(Two v) {
    const Two ok = v == v, d = v - mean;
    n = n + (ok & Two(1.0));
    const Two next = mean + d / n;
    m2 = pick(ok, m2 + d * (v - next), m2);
    mean = pick(ok, next, mean);
  }
  void merge(const VarTwo& o) {
    const Two ok = o.n > Two(0.0), d = o.mean - mean, both = n + o.n;
    m2 = pick(ok, m2 + (o.m2 + d * d * n * o.n / both), m2);
    mean = pick(ok, mean + d * o.n / both, mean);
    n = both;
  }
};

// Feeds value v to a cell, skipping NaN.
template <class Cell, class V>
void feed(Cell& cell, V v) {
  if constexpr (std::is_floating_point_v<V>) {
    if (v != v) return;
  }
  if constexpr (std::is_same_v<Cell, SumCell> || std::is_same_v<Cell, MeanCell> || std::is_same_v<Cell, VarCell>) cell.add(static_cast<double>(v));
  else cell.add(v);
}

}  // namespace turbopan::algo::detail
