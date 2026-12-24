// Sums over cache-resident blocks: every caller gets the same bits for the
// same values.
#pragma once

#include <algorithm>
#include <vector>

#include "algo_detail.h"
#include "turbopan/algo.h"
#include "turbopan/simd.h"

namespace turbopan::algo::detail {

constexpr i64 kBlock = 1024;

struct Values {
  const double* data;
  i64 n;
};

// The sum of up to kBlock values that are not NaN, whose number is added to
// `count`; `sum` is that of simd::Loops.
inline double sum_block(double (*sum)(const double*, i64), const double* v, i64 n, i64& count) {
  double s = sum(v, n);
  if (s == s) {
    count += n;
    return s;
  }
  s = 0;
  for (i64 i = 0; i < n; ++i) {
    if (v[i] != v[i]) continue;
    s += v[i];
    ++count;
  }
  return s;
}

// nansum of n values that come in blocks: block() makes a thread's source, and
// source(at, m) gives what is left of the m values from `at`.
template <class Block>
Reduced sum_blocks(i64 n, Block block) {
  const auto fn = simd::loops().sum;
  const i64 blocks = (n + kBlock - 1) / kBlock;
  std::vector<double> sums(static_cast<size_t>(blocks));
  const int chunks = chunk_count(blocks, kGrain / kBlock);
  std::vector<i64> counts(static_cast<size_t>(chunks), 0);
  run_chunks(chunks, blocks, [&](int t, i64 lo, i64 hi) {
    i64 count = 0;
    auto source = block();
    for (i64 b = lo; b < hi; ++b) {
      const auto [q, m] = source(b * kBlock, std::min(kBlock, n - b * kBlock));
      sums[static_cast<size_t>(b)] = sum_block(fn, q, m, count);
    }
    counts[static_cast<size_t>(t)] = count;
  });
  SumCell total;
  for (const double s : sums) total.add_raw(s);
  Reduced r{total.s, 0};
  for (const i64 c : counts) r.count += c;
  return r;
}

}  // namespace turbopan::algo::detail
