// Ranks, over everything and inside groups.
#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

#include "sorting.h"

namespace turbopan::algo {

using namespace detail;

namespace {

using u32 = std::uint32_t;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Ranks travel as twice their value, an integer also for the mean of a tie.
// Writes those of n sorted pairs, from 2 (rank 1) on, to twice[idx]. Returns
// the number of distinct keys.
i64 rank_sorted(const Pair* p, i64 n, RankTies ties, u32* twice) {
  i64 distinct = 0;
  for (i64 i = 0, j = 0; i < n; i = j) {
    for (j = i + 1; j < n && p[j].key == p[i].key;) ++j;
    ++distinct;
    i64 r = 0;
    switch (ties) {
      case RankTies::Average: r = i + 1 + j; break;
      case RankTies::Min: r = 2 * (i + 1); break;
      case RankTies::Max: r = 2 * j; break;
      case RankTies::Dense: r = 2 * distinct; break;
      case RankTies::First: break;
    }
    for (i64 k = i; k < j; ++k) twice[p[k].idx] = static_cast<u32>(ties == RankTies::First ? 2 * (k + 1) : r);
  }
  return distinct;
}

// The same for n keys in any order.
i64 rank_unsorted(const u64* keys, i64 n, RankTies ties, u32* twice) {
  PairScratch scratch(n);
  for (i64 i = 0; i < n; ++i) scratch.a[i] = Pair{keys[i], i};
  return rank_sorted(sort_bucket(scratch.a, scratch.b, n), n, ties, twice);
}

// Rows dealt out in key order: the rank of a row is that inside its cluster
// plus what the clusters before it hold.
struct RankedRows {
  Clusters rows;            // the last cluster takes the rows without a key
  Buffer twice;             // u32 per stream position: twice the rank inside the cluster
  std::vector<i64> before;  // what the ranks of a cluster start from; the last item is the total

  template <class Key, class Missing>
  RankedRows(i64 n, RankTies ties, Key&& key, Missing&& missing) : twice(make<u32>(n)) {
    const Splitters splitters(n, cluster_bits(n), key);
    const i64 buckets = splitters.buckets();
    rows.assign_ranges(n, buckets + 1, [&](i64 lo, i64 hi, Clusters::Part* part) {
      splitters.classify(lo, hi, part, key, [&](i64 i, size_t bucket) {
        return missing(i) ? static_cast<size_t>(buckets) : bucket;
      });
    });
    const Buffer dealt = rows.scatter<u64>(key);
    const u64* keys = static_cast<const u64*>(dealt.data());
    u32* out = as<u32>(twice);
    before.assign(static_cast<size_t>(buckets) + 1, 0);
    parallel_run(static_cast<int>(buckets), [&](int c) {
      const i64 lo = rows.start[static_cast<size_t>(c)], m = rows.size(c);
      const i64 distinct = rank_unsorted(keys + lo, m, ties, out + lo);
      before[static_cast<size_t>(c) + 1] = ties == RankTies::Dense ? distinct : m;
    });
    std::partial_sum(before.begin(), before.end(), before.begin());
    std::fill(out + rows.start[static_cast<size_t>(buckets)], out + n, 0u);
  }
};

template <class Key, class Missing>
void rank_all(i64 n, Key&& key, Missing&& missing, RankTies ties, bool pct, double* out) {
  const RankedRows ranked(n, ties, key, missing);
  const double size = static_cast<double>(ranked.before.back());
  std::vector<double> before;
  for (const i64 b : ranked.before) before.push_back(static_cast<double>(b));
  before.back() = kNaN;  // the rows without a key
  const auto* twice = static_cast<const u32*>(ranked.twice.data());
  const auto rank = [b = before.data()](i64 c, u32 x) { return b[c] + 0.5 * x; };
  if (pct) ranked.rows.collect(twice, out, [=](i64 c, u32 x) { return rank(c, x) / size; });
  else ranked.rows.collect(twice, out, rank);
}

// Up to a few thousand groups: a cluster each.
template <class Key, class Skip>
void rank_few_groups(i64 n, const i64* labels, i64 ngroups, Key&& key, Skip&& skip, RankTies ties, bool pct,
                     double* out) {
  // A group beyond the cache is ranked by all cores together.
  constexpr i64 kLarge = i64{1} << 17;
  Clusters rows;
  rows.assign(n, ngroups + 1, [&](i64 i) { return skip(i) ? ngroups : labels[i]; });
  const Buffer dealt = rows.scatter<u64>(key);
  const u64* keys = static_cast<const u64*>(dealt.data());
  Buffer twice_buf = make<u32>(n);
  u32* twice = as<u32>(twice_buf);
  std::vector<double> size(static_cast<size_t>(ngroups) + 1, 1);
  const auto set_size = [&](size_t g, i64 distinct, i64 m) {
    size[g] = static_cast<double>(ties == RankTies::Dense ? distinct : m);
  };
  parallel_run(static_cast<int>(ngroups), [&](int g) {
    const i64 lo = rows.start[static_cast<size_t>(g)], m = rows.size(g);
    if (m <= kLarge) set_size(static_cast<size_t>(g), rank_unsorted(keys + lo, m, ties, twice + lo), m);
  });
  for (i64 g = 0; g < ngroups; ++g) {
    const i64 lo = rows.start[static_cast<size_t>(g)], m = rows.size(g);
    if (m <= kLarge) continue;
    const RankedRows ranked(m, ties, [k = keys + lo](i64 i) { return k[i]; }, [](i64) { return false; });
    ranked.rows.collect(static_cast<const u32*>(ranked.twice.data()), twice + lo,
                        [b = ranked.before.data()](i64 c, u32 x) { return static_cast<u32>(2 * b[c]) + x; });
    set_size(static_cast<size_t>(g), ranked.before.back(), m);
  }
  std::fill(twice + rows.start[static_cast<size_t>(ngroups)], twice + n, 0u);
  const auto rank = [ngroups](i64 g, u32 x) { return g == ngroups ? kNaN : 0.5 * x; };
  if (pct) rows.collect(static_cast<const u32*>(twice), out, [=, s = size.data()](i64 g, u32 x) { return rank(g, x) / s[g]; });
  else rows.collect(static_cast<const u32*>(twice), out, rank);
}

// Many groups: a cluster takes a range of labels.
template <class Key, class Skip>
void rank_many_groups(i64 n, const i64* labels, i64 ngroups, Key&& key, Skip&& skip, RankTies ties, bool pct,
                      double* out) {
  int shift = 0;
  while (((ngroups - 1) >> shift) >= 1024) ++shift;
  const i64 ranges = ((ngroups - 1) >> shift) + 1;
  Clusters rows;
  rows.assign(n, ranges + 1, [&](i64 i) { return skip(i) ? ranges : labels[i] >> shift; });
  const Buffer key_buf = rows.scatter<u64>(key), label_buf = rows.scatter<i64>([labels](i64 i) { return labels[i]; });
  const u64* keys = static_cast<const u64*>(key_buf.data());
  const i64* label = static_cast<const i64*>(label_buf.data());
  Buffer rank_buf = make<double>(n);
  double* rank = as<double>(rank_buf);
  std::fill(rank + rows.start[static_cast<size_t>(ranges)], rank + n, kNaN);
  parallel_run(static_cast<int>(ranges), [&](int r) {
    const i64 lo = rows.start[static_cast<size_t>(r)], m = rows.size(r), first = static_cast<i64>(r) << shift;
    // The rows of the cluster by label, in order.
    std::vector<i64> at(static_cast<size_t>(std::min(ngroups - first, i64{1} << shift)) + 2, 0);
    for (i64 i = lo; i < lo + m; ++i) ++at[static_cast<size_t>(label[i] - first) + 2];
    for (size_t g = 2; g < at.size(); ++g) at[g] += at[g - 1];
    PairScratch scratch(m);
    for (i64 i = 0; i < m; ++i) scratch.a[at[static_cast<size_t>(label[lo + i] - first) + 1]++] = Pair{keys[lo + i], i};
    std::vector<u32> twice(static_cast<size_t>(m));
    for (size_t g = 0; g + 2 < at.size(); ++g) {
      const i64 size = at[g + 1] - at[g];
      if (size == 0) continue;
      const Pair* p = sort_bucket(scratch.a + at[g], scratch.b, size);
      const i64 distinct = rank_sorted(p, size, ties, twice.data());
      const double divisor = pct ? static_cast<double>(ties == RankTies::Dense ? distinct : size) : 1;
      for (i64 k = 0; k < size; ++k) rank[lo + p[k].idx] = 0.5 * twice[static_cast<size_t>(p[k].idx)] / divisor;
    }
  });
  rows.collect(static_cast<const double*>(rank), out, [](i64, double x) { return x; });
}

}  // namespace

void rank(KeyKind kind, const void* values, const i64* labels, i64 n, i64 ngroups, RankTies ties, bool ascending,
          bool pct, double* out) {
  if (n <= 0) return;
  with_key(kind, [&](auto k) {
    using K = decltype(k);
    const auto* v = static_cast<const typename K::T*>(values);
    // Complementing the keys reverses their order.
    const u64 flip = ascending ? 0 : ~u64{0};
    const auto key = [v, flip](i64 i) { return K::ord(v[i]) ^ flip; };
    const auto missing = [v](i64 i) { return K::missing(v[i]); };
    if (!labels) return rank_all(n, key, missing, ties, pct, out);
    if (ngroups <= 0) return std::fill(out, out + n, kNaN);
    const auto skip = [=](i64 i) { return labels[i] < 0 || missing(i); };
    if (ngroups < Clusters::kMax) rank_few_groups(n, labels, ngroups, key, skip, ties, pct, out);
    else rank_many_groups(n, labels, ngroups, key, skip, ties, pct, out);
  });
}

}  // namespace turbopan::algo
