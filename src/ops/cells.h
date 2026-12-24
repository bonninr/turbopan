// What one group holds while values are added to it.
#pragma once

#include <limits>
#include <type_traits>

#include "algo_detail.h"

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

// Feeds value v to a cell, skipping NaN.
template <class Cell, class V>
void feed(Cell& cell, V v) {
  if constexpr (std::is_floating_point_v<V>) {
    if (v != v) return;
  }
  if constexpr (std::is_same_v<Cell, SumCell> || std::is_same_v<Cell, VarCell>) cell.add(static_cast<double>(v));
  else cell.add(v);
}

}  // namespace turbopan::algo::detail
