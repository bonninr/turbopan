// Up to eight columns that a loop takes through its rows together. Each value
// of a running sum waits for the one before; side by side, several columns
// take hardly longer than one.
#pragma once

#include <type_traits>

#include "algo_detail.h"
#include "turbopan/two.h"

namespace turbopan::algo::detail {

constexpr i64 kLanes = 8;

// The columns, filled up to a whole number of pairs with the last one.
struct Lanes {
  const double* in[kLanes];
  double* out[kLanes];
  size_t pairs;

  // `count` columns of n values each, one after the other; `each` is the
  // distance of their results.
  Lanes(const double* values, i64 n, double* results, i64 each, i64 count) : pairs(static_cast<size_t>((count + 1) / 2)) {
    for (i64 k = 0; k < static_cast<i64>(2 * pairs); ++k) {
      in[k] = values + std::min(k, count - 1) * n;
      out[k] = results + std::min(k, count - 1) * each;
    }
  }
  Two load(size_t pair, i64 i) const { return load_two(in[2 * pair], in[2 * pair + 1], i); }
  void store(size_t pair, i64 i, Two v) const { store_two(v, out[2 * pair], out[2 * pair + 1], i); }
};

// f(a constant of the number of pairs).
template <class F>
void with_pairs(size_t pairs, F&& f) {
  switch (pairs) {
    case 1: f(std::integral_constant<size_t, 1>{}); break;
    case 2: f(std::integral_constant<size_t, 2>{}); break;
    case 3: f(std::integral_constant<size_t, 3>{}); break;
    default: f(std::integral_constant<size_t, 4>{}); break;
  }
}

}  // namespace turbopan::algo::detail
