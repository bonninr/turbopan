#include "turbopan/algo.h"

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "grouping.h"
#include "sum_blocks.h"
#include "turbopan/simd.h"

namespace turbopan::algo {

namespace detail {
i64 last_cache_bytes() {
  static const i64 bytes = [] {
#if defined(_SC_LEVEL3_CACHE_SIZE)
    const long found = sysconf(_SC_LEVEL3_CACHE_SIZE);
    if (found > 0) return static_cast<i64>(found);
#endif
    return i64{8} << 20;
  }();
  return bytes;
}
}  // namespace detail

using namespace detail;

namespace {

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------
// Min/max over cache-resident blocks. A block whose sum is NaN (it holds a
// NaN, or infinities of both signs) goes through the scalar loop.
template <bool Min>
Reduced minmax_impl(const double* p, i64 n) {
  const auto& k = simd::loops();
  const auto fn = Min ? k.min : k.max;
  constexpr double kInf = std::numeric_limits<double>::infinity();
  const double init = Min ? kInf : -kInf;
  const auto pick = [](double a, double b) { return Min ? (b < a ? b : a) : (b > a ? b : a); };
  const int chunks = chunk_count(n);
  std::vector<Reduced> parts(static_cast<size_t>(chunks));
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    double best = init;
    i64 count = 0;
    for (i64 i = lo; i < hi; i += kBlock) {
      const i64 m = std::min(kBlock, hi - i);
      const double s = k.sum(p + i, m);
      if (s == s) {
        best = pick(best, fn(p + i, m));
        count += m;
      } else {
        for (i64 j = i; j < i + m; ++j) {
          if (p[j] != p[j]) continue;
          best = pick(best, p[j]);
          ++count;
        }
      }
    }
    parts[static_cast<size_t>(t)] = Reduced{best, count};
  });
  Reduced r{init, 0};
  for (const Reduced& x : parts) {
    r.value = pick(r.value, x.value);
    r.count += x.count;
  }
  return r;
}

}  // namespace

Reduced nansum(const double* p, i64 n) {
  if (n <= 0) return {};
  return sum_blocks(n, [p] { return [p](i64 at, i64 m) { return Values{p + at, m}; }; });
}

Reduced nanmin(const double* p, i64 n) { return n > 0 ? minmax_impl<true>(p, n) : Reduced{}; }
Reduced nanmax(const double* p, i64 n) { return n > 0 ? minmax_impl<false>(p, n) : Reduced{}; }

i64 int_reduce(IntReduce op, const i64* p, i64 n) {
  if (n <= 0) throw Error("int_reduce: empty input");
  const int chunks = chunk_count(n);
  std::vector<i64> parts(static_cast<size_t>(chunks));
  // Four independent lanes so the loops vectorise.
  const auto fold = [&](auto combine, i64 init) {
    run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
      i64 acc[4] = {init, init, init, init};
      i64 i = lo;
      for (; i + 4 <= hi; i += 4)
        for (int l = 0; l < 4; ++l) acc[l] = combine(acc[l], p[i + l]);
      for (; i < hi; ++i) acc[0] = combine(acc[0], p[i]);
      parts[static_cast<size_t>(t)] = combine(combine(acc[0], acc[1]), combine(acc[2], acc[3]));
    });
    i64 r = init;
    for (const i64 x : parts) r = combine(r, x);
    return r;
  };
  switch (op) {
    case IntReduce::Sum:
      return fold([](i64 a, i64 b) { return static_cast<i64>(static_cast<u64>(a) + static_cast<u64>(b)); }, 0);
    case IntReduce::Min:
      return fold([](i64 a, i64 b) { return b < a ? b : a; }, std::numeric_limits<i64>::max());
    default:
      return fold([](i64 a, i64 b) { return b > a ? b : a; }, std::numeric_limits<i64>::min());
  }
}

bool elementwise(int op, bool integer, const void* a, bool a_scalar, const void* b, bool b_scalar, i64 n, void* out) {
  const auto fn = (integer ? simd::loops().i64 : simd::loops().f64)[op];
  if (!fn || (a_scalar && b_scalar)) return false;
  const bool cmp = simd::compares(op);
  const bool scalar = a_scalar || b_scalar;
  const i64 out_size = cmp ? 1 : 8;
  // What does not fit in the last cache leaves it before anybody reads it
  // again: such results are written past it, which saves reading their memory.
  const bool stream = !cmp && n * 8 * (scalar ? 2 : 3) > last_cache_bytes() && line_aligned(out);
  // In cache, two-array arithmetic is not worth the threads.
  const int chunks = !cmp && !scalar && !stream ? 1 : chunk_count(n, 1 << 16);
  alignas(64) u64 fixed[kBlock];
  if (scalar) {
    u64 v;
    std::memcpy(&v, a_scalar ? a : b, 8);
    std::fill(fixed, fixed + kBlock, v);
  }
  parallel_run(chunks, [&](int t) {
    // 64-element edges keep every chunk's output on its own cache lines.
    const auto edge = [&](int c) { return c >= chunks ? n : (n * c / chunks) & ~i64{63}; };
    const i64 lo = edge(t), hi = edge(t + 1);
    const i64 step = scalar || stream ? kBlock : i64{1} << 19;  // longer runs the kernels would stream
    alignas(64) u64 stage[kBlock];
    for (i64 i = lo; i < hi; i += step) {
      const bool staged = stream && hi - i >= kBlock;
      fn(a_scalar ? static_cast<const void*>(fixed) : static_cast<const std::byte*>(a) + i * 8,
         b_scalar ? static_cast<const void*>(fixed) : static_cast<const std::byte*>(b) + i * 8,
         staged ? static_cast<void*>(stage) : static_cast<std::byte*>(out) + i * out_size, std::min(step, hi - i));
      if (staged) stream_lines(static_cast<std::byte*>(out) + i * 8, stage, sizeof(stage) / 64);
    }
    if (stream) stream_fence();
  });
  return true;
}

}  // namespace turbopan::algo
