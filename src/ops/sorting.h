// Stable sorts of 8-byte keys. Internal.
#pragma once

#include "clusters.h"

namespace turbopan::algo::detail {

// One stable pass on the top 12 varying bits of the keys, then an insertion
// pass that moves pairs only within their group: three passes where a radix
// sort of long keys takes a dozen. False, with `a` untouched, when a group is
// too big for insertion.
inline bool sort_by_top(Pair*& a, Pair*& tmp, i64 n, u64 varying) {
  constexpr int kBits = 12;
  constexpr std::uint32_t kMaxGroup = 32;
  const int top = 63 - std::countl_zero(varying);
  const int shift = top + 1 > kBits ? top + 1 - kBits : 0;
  constexpr u64 kMask = (u64{1} << kBits) - 1;
  std::uint32_t pos[1 << kBits] = {};
  for (i64 i = 0; i < n; ++i) ++pos[(a[i].key >> shift) & kMask];
  std::uint32_t sum = 0, most = 0;
  for (std::uint32_t& p : pos) {
    const std::uint32_t c = p;
    most = std::max(most, c);
    p = sum;
    sum += c;
  }
  if (most > kMaxGroup) return false;
  for (i64 i = 0; i < n; ++i) tmp[pos[(a[i].key >> shift) & kMask]++] = a[i];
  std::swap(a, tmp);
  for (i64 i = 1; i < n; ++i) {
    const Pair p = a[i];
    i64 j = i;
    for (; j > 0 && a[j - 1].key > p.key; --j) a[j] = a[j - 1];
    a[j] = p;
  }
  return true;
}

// Sorts n pairs by key, keeping the order of equal keys, whose indices ascend:
// insertion sort when there are few, else sort_by_top or LSD radix over the
// key bytes that vary. Returns the array that holds them, `a` or `tmp`.
inline Pair* sort_bucket(Pair* a, Pair* tmp, i64 n) {
  if (n <= 48) {
    for (i64 i = 1; i < n; ++i) {
      const Pair p = a[i];
      i64 j = i;
      for (; j > 0 && a[j - 1].key > p.key; --j) a[j] = a[j - 1];
      a[j] = p;
    }
    return a;
  }
  u64 varying = 0;
  bool sorted = true;
  for (i64 i = 1; i < n; ++i) {
    varying |= a[i].key ^ a[0].key;
    sorted &= a[i - 1].key <= a[i].key;
  }
  if (sorted) return a;
  int digits = 0;
  for (int shift = 0; shift < 64; shift += 8) digits += ((varying >> shift) & 0xFF) != 0 ? 1 : 0;
  if (n < 64 * digits) {
    // Small bucket, long keys: comparisons beat that many radix passes.
    std::sort(a, a + n, [](const Pair& x, const Pair& y) { return x.key != y.key ? x.key < y.key : x.idx < y.idx; });
    return a;
  }
  if (sort_by_top(a, tmp, n, varying)) return a;
  for (int shift = 0; shift < 64; shift += 8) {
    if (((varying >> shift) & 0xFF) == 0) continue;
    i64 pos[256] = {};
    for (i64 i = 0; i < n; ++i) ++pos[(a[i].key >> shift) & 0xFF];
    i64 sum = 0;
    for (i64& p : pos) {
      const i64 c = p;
      p = sum;
      sum += c;
    }
    for (i64 i = 0; i < n; ++i) tmp[pos[(a[i].key >> shift) & 0xFF]++] = a[i];
    std::swap(a, tmp);
  }
  return a;
}

// Room for 2 * n pairs that belongs to this thread and stays in its cache.
// Runs that would not fit there, and scratches made while another one is in
// use, get memory of their own.
class PairScratch {
 public:
  explicit PairScratch(i64 n) : shared_(n <= kKept && !kept().busy) {
    if (shared_) kept().busy = true;
    else own_ = make<Pair>(2 * n);
    a = shared_ ? kept().pairs.data() : as<Pair>(own_);
    b = a + n;
  }
  ~PairScratch() {
    if (shared_) kept().busy = false;
  }
  PairScratch(const PairScratch&) = delete;
  PairScratch& operator=(const PairScratch&) = delete;

  Pair *a, *b;  // n pairs each

 private:
  static constexpr i64 kKept = i64{1} << 14;
  struct Kept {
    std::vector<Pair> pairs = std::vector<Pair>(size_t{2} * kKept);
    bool busy = false;
  };
  static Kept& kept() {
    thread_local Kept k;
    return k;
  }

  Buffer own_;
  bool shared_;
};

struct Nothing {
  template <class... Args>
  void operator()(const Args&...) const {}
};

// Sample sort of the pairs get(0..n): one splitter-based partition pass, then
// cache-sized buckets. Indices must ascend within equal keys. out receives
// them in order, and emit(i, pair, stream) every pair; stream is true when its
// writes may bypass the cache. Before that, settle(pairs, m) may reorder the
// equal keys of a sorted bucket.
template <class Get, class Emit = Nothing, class Settle = Nothing>
void sort_source(i64 n, Get get, i64* out, Emit emit = {}, Settle settle = {}) {
  const int bits = cluster_bits(n);
  if (bits < 2) {
    PairScratch scratch(n);
    for (i64 i = 0; i < n; ++i) scratch.a[i] = get(i);
    Pair* p = sort_bucket(scratch.a, scratch.b, n);
    settle(p, n);
    for (i64 i = 0; i < n; ++i) {
      out[i] = p[i].idx;
      emit(i, p[i], false);
    }
    return;
  }

  const auto key = [&get](i64 i) { return get(i).key; };
  const Splitters splitters(n, bits, key);
  const i64 buckets = splitters.buckets();
  Clusters rows;
  rows.assign_ranges(n, buckets, [&](i64 lo, i64 hi, Clusters::Part* part) {
    splitters.classify(lo, hi, part, key, [](i64, size_t bucket) { return bucket; });
  });
  Buffer dealt = rows.scatter<Pair>(get);
  Pair* pairs = as<Pair>(dealt);
  const bool stream = should_stream(n);
  parallel_run(static_cast<int>(buckets), [&](int b) {
    const i64 lo = rows.start[static_cast<size_t>(b)], m = rows.size(b);
    if (m == 0) return;
    PairScratch scratch(m);
    Pair* p = sort_bucket(pairs + lo, scratch.a, m);
    settle(p, m);
    for (i64 i = 0; i < m; ++i) {
      if (stream) stream_store(out + lo + i, p[i].idx);
      else out[lo + i] = p[i].idx;
    }
    for (i64 i = 0; i < m; ++i) emit(lo + i, p[i], stream);
    if (stream) stream_fence();
  });
}

}  // namespace turbopan::algo::detail
