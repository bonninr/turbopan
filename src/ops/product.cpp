// Products of matrices of whole numbers.
//
// Both matrices are copied into strips that fit the cache, and the result is
// made in tiles. Sums of whole numbers are the same in any order.
#include <algorithm>
#include <atomic>

#include "algo_detail.h"
#include "simd/product.h"

namespace turbopan::algo {
namespace {

using namespace detail;

// Strips of `wide` lines side by side, the last one filled up with zeros. Gives
// the bits that tell whether all items fit 32 with their sign.
u64 strip(const i64* from, i64 across, i64 along, i64 lines, i64 k, i64 wide, u64* to) {
  u64 seen = 0;
  for (i64 i = 0; i < k; ++i, to += wide) {
    for (i64 j = 0; j < lines; ++j) {
      to[j] = static_cast<u64>(from[i * along + j * across]);
      seen |= to[j] + 0x80000000u;
    }
    for (i64 j = lines; j < wide; ++j) to[j] = 0;
  }
  return seen >> 32;
}

constexpr i64 kStretch = 256;  // of k: a strip of it fits the first cache

}  // namespace

bool product(const Matrix& a, const Matrix& b, i64 m, i64 k, i64 n, i64* out) {
  const simd::Products* kernels = simd::products();
  if (!kernels || m <= 0 || k <= 0 || n <= 0) return false;
  const i64 threads = num_threads();
  const simd::Tiles* tiles = &kernels->wide;
  const i64 wide = tiles->columns, columns = (n + wide - 1) / wide;
  const auto cut = [](i64 all, i64 t, i64 count) { return all * t / count; };
  std::atomic<u64> seen{0};
  Buffer right = make<u64>(columns * wide * k);
  u64* const r = as<u64>(right);
  const i64 b_tasks = std::clamp<i64>(columns * wide * k >> 13, 1, std::min(columns, 2 * threads));
  const i64 looks = std::clamp<i64>(m * k >> 14, 1, std::min(m, 2 * threads));
  parallel_run(static_cast<int>(b_tasks + looks), [&](int t) {
    u64 mine = 0;
    if (t < b_tasks) {
      for (i64 j = cut(columns, t, b_tasks); j < cut(columns, t + 1, b_tasks); ++j)
        mine |= strip(b.items + j * wide * b.column, b.column, b.row, std::min(wide, n - j * wide), k, wide, r + j * k * wide);
    } else {
      for (i64 i = cut(m, t - b_tasks, looks); i < cut(m, t - b_tasks + 1, looks); ++i)
        for (i64 x = 0; x < k; ++x) mine |= static_cast<u64>(a.items[i * a.row + x * a.column]) + 0x80000000u;
      mine >>= 32;
    }
    if (mine) seen |= mine;
  });
  if (!seen) tiles = &kernels->narrow;
  const i64 high = tiles->rows, rows = (m + high - 1) / high;
  const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  const i64 blocks = std::clamp<i64>(static_cast<i64>(work / 1e5), 1, 3 * threads);
  const i64 down = std::min(rows, std::max(blocks, (rows + 15) / 16)), across = std::min(columns, std::max<i64>(1, (blocks + down - 1) / down));
  parallel_run(static_cast<int>(down * across), [&](int t) {
    const i64 y = t / across, x = t % across, i0 = cut(rows, y, down), i1 = cut(rows, y + 1, down), j0 = cut(columns, x, across), j1 = cut(columns, x + 1, across);
    const i64 broad = (j1 - j0) * wide;
    Buffer left = make<u64>((i1 - i0) * high * std::min(k, kStretch)), sums = make<u64>((i1 - i0) * high * broad);
    u64 *const l = as<u64>(left), *const s = as<u64>(sums);
    std::fill_n(s, (i1 - i0) * high * broad, u64{0});
    for (i64 at = 0; at < k; at += kStretch) {
      const i64 size = std::min(kStretch, k - at);
      for (i64 i = i0; i < i1; ++i) strip(a.items + i * high * a.row + at * a.column, a.row, a.column, std::min(high, m - i * high), size, high, l + (i - i0) * size * high);
      for (i64 j = j0; j < j1; ++j)
        for (i64 i = i0; i < i1; ++i) tiles->tile(size, l + (i - i0) * size * high, r + (j * k + at) * wide, s + (i - i0) * high * broad + (j - j0) * wide, broad);
    }
    const i64 many = std::min(n, j1 * wide) - j0 * wide;
    for (i64 i = i0 * high; i < std::min(m, i1 * high); ++i) std::memcpy(out + i * n + j0 * wide, s + (i - i0 * high) * broad, static_cast<size_t>(many) * 8);
  });
  return true;
}

}  // namespace turbopan::algo
