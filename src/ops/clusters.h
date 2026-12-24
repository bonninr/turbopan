// Clustered access: sequential memory traffic where a plain loop would miss
// the cache once per row. Internal.
//
// A kernel that reads memory in the order of a key or an index, or writes
// results back to the rows they came from, touches a new cache line for every
// row once the data outgrows the cache. Clusters deals the rows out first:
// each row gets a cluster, small enough to work on inside the cache, and each
// cluster a stream of its rows' items in row order. Whatever is computed for
// those items, in the same positions, goes back with collect(): the result of
// a row is the next one of its cluster's stream, so every stream is read from
// front to back and the output is written in order.
#pragma once

#include <cstdlib>

#include "algo_detail.h"

namespace turbopan::algo::detail {

// From how many rows, and how many bytes of randomly read data, clustering
// pays. TURBOPAN_CLUSTER_ROWS=1 sends small inputs through it, for tests.
struct ClusterLimits {
  i64 rows = i64{1} << 19;
  i64 bytes = i64{10} << 20;  // about a last-level cache
};

inline const ClusterLimits& cluster_limits() {
  static const ClusterLimits limits = [] {
    ClusterLimits l;
    if (const char* env = std::getenv("TURBOPAN_CLUSTER_ROWS")) {
      const i64 rows = std::atoll(env);
      if (rows > 0) l = ClusterLimits{rows, 0};
    }
    return l;
  }();
  return limits;
}

class Clusters {
 public:
  using Part = std::uint16_t;
  static constexpr i64 kMax = i64{1} << 12;  // one staged line each: 256 KB

  i64 n = 0;      // rows
  i64 count = 0;  // clusters
  int chunks = 1;
  std::vector<i64> start;  // cluster c holds stream positions [start[c], start[c + 1])

  // Rows are read and written in `chunks` ranges, one per task. Steps of 64
  // rows keep them on separate cache lines.
  i64 edge(int t) const { return t >= chunks ? n : (n * t / chunks) & ~i64{63}; }
  i64 size(i64 c) const { return start[static_cast<size_t>(c) + 1] - start[static_cast<size_t>(c)]; }
  // Where the rows of chunk t begin in the stream of cluster c.
  i64 begin(int t, i64 c) const {
    return t >= chunks ? start[static_cast<size_t>(c) + 1] : pos_[static_cast<size_t>(t * count + c)];
  }
  const Part* part() const { return static_cast<const Part*>(part_.data()); }

  // of(i) is the cluster of row i, below `clusters`.
  template <class Of>
  void assign(i64 rows, i64 clusters, Of&& of) {
    assign_ranges(rows, clusters, [&of](i64 lo, i64 hi, Part* part) {
      for (i64 i = lo; i < hi; ++i) part[i - lo] = static_cast<Part>(of(i));
    });
  }

  // fill(lo, hi, part) writes the clusters of the rows [lo, hi) to part[0..].
  template <class Fill>
  void assign_ranges(i64 rows, i64 clusters, Fill&& fill) {
    n = rows;
    count = clusters;
    chunks = chunk_count(n);
    part_ = make<Part>(n);
    Part* part = as<Part>(part_);
    pos_.assign(static_cast<size_t>(chunks * count), 0);
    parallel_run(chunks, [&](int t) {
      std::vector<i64> found(static_cast<size_t>(count), 0);
      i64* c = found.data();
      constexpr i64 kStep = 2048;
      for (i64 lo = edge(t), end = edge(t + 1); lo < end; lo += kStep) {
        const i64 hi = std::min(end, lo + kStep);
        fill(lo, hi, part + lo);
        for (i64 i = lo; i < hi; ++i) ++c[part[i]];
      }
      std::copy(found.begin(), found.end(), pos_.begin() + t * count);
    });
    start = scatter_positions(pos_, chunks, count);
  }

  // The streams, one after another: item(i) of every row.
  template <class T, class Item>
  Buffer scatter(Item&& item) const {
    Buffer out = make<T>(n);
    const Part* p = part();
    parallel_run(chunks, [&](int t) {
      Scatter<T> w(as<T>(out), pos_.data() + t * count, count, n * static_cast<i64>(sizeof(T)) >= kStreamBytes);
      for (i64 i = edge(t), hi = edge(t + 1); i < hi; ++i) w.put(p[i], static_cast<T>(item(i)));
      w.finish();
    });
    return out;
  }

  // f(i, c, k) for the rows of chunk t in order: row i is item k of the
  // streams, in cluster c.
  template <class F>
  void walk(int t, F&& f) const {
    std::vector<i64> next(pos_.begin() + t * count, pos_.begin() + (t + 1) * count);
    i64* at = next.data();
    const Part* p = part();
    for (i64 i = edge(t), hi = edge(t + 1); i < hi; ++i) f(i, static_cast<i64>(p[i]), at[p[i]]++);
  }

  // out[i] = map(c, item) for every row: its cluster and its item in `stream`.
  template <class T, class U, class Map>
  void collect(const T* stream, U* out, Map&& map) const {
    constexpr i64 kAhead = 128 / static_cast<i64>(sizeof(T));  // two lines
    const bool past = line_aligned(out) && n * static_cast<i64>(sizeof(U)) >= kStreamBytes;
    const Part* p = part();
    parallel_run(chunks, [&](int t) {
      std::vector<i64> next(pos_.begin() + t * count, pos_.begin() + (t + 1) * count);
      i64* at = next.data();
      for (i64 c = 0; c < count; ++c) {
        TURBOPAN_PREFETCH(stream + at[c]);
        TURBOPAN_PREFETCH(stream + at[c] + kAhead / 2);
      }
      write_lines(out, edge(t), edge(t + 1), past, [&](i64 i) {
        const size_t c = p[i];
        const i64 k = at[c]++;
        TURBOPAN_PREFETCH(stream + k + kAhead);
        return static_cast<U>(map(static_cast<i64>(c), stream[k]));
      });
      if (past) stream_fence();
    });
  }

 private:
  Buffer part_;           // the cluster of every row
  std::vector<i64> pos_;  // chunks x clusters
};

// Cuts n keys into 2^bits buckets of about equal size, in key order, at
// splitters taken from a sample. Equal keys share a bucket.
class Splitters {
 public:
  template <class Key>
  Splitters(i64 n, int bits, Key&& key) : bits_(bits), tree_(size_t{1} << bits) {
    constexpr i64 kPer = 16;  // sampled keys to a bucket
    std::vector<u64> sample(tree_.size() * static_cast<size_t>(kPer));
    const auto m = static_cast<i64>(sample.size());
    // One key out of every m-th part of the rows, at a random place in it.
    run_chunks(chunk_count(m, 1024), m, [&](int, i64 lo, i64 hi) {
      const u64 whole = static_cast<u64>(n / m), rest = static_cast<u64>(n % m);
      for (i64 j = lo; j < hi; ++j) {
        const u64 part = static_cast<u64>(j), step = whole + 1;
        const u64 row = whole * part + std::min(part, rest) + mix(part + 1) % step;
        sample[static_cast<size_t>(j)] = key(static_cast<i64>(std::min(row, static_cast<u64>(n - 1))));
      }
    });
    std::sort(sample.begin(), sample.end());
    // An implicit binary tree: node j has children 2j and 2j + 1.
    for (int level = 0; level < bits; ++level) {
      const i64 nodes = i64{1} << level;
      for (i64 k = 0; k < nodes; ++k) {
        const i64 rank = (2 * k + 1) * (buckets() >> (level + 1));
        tree_[static_cast<size_t>(nodes + k)] = sample[static_cast<size_t>(rank * kPer)];
      }
    }
  }

  i64 buckets() const { return i64{1} << bits_; }

  // part[i - lo] = map(i, bucket of key(i)) for the rows [lo, hi). Searches
  // go several at a time, so that they overlap.
  template <class Key, class Map>
  void classify(i64 lo, i64 hi, Clusters::Part* part, Key&& key, Map&& map) const {
    constexpr int kLanes = 8;
    const u64* nodes = tree_.data();
    const auto leaves = static_cast<size_t>(buckets());
    u64 k[kLanes] = {};
    size_t j[kLanes];
    for (i64 i = lo; i < hi; i += kLanes) {
      const int m = static_cast<int>(std::min<i64>(kLanes, hi - i));
      for (int q = 0; q < m; ++q) k[q] = key(i + q);
      for (int q = 0; q < kLanes; ++q) j[q] = 1;
      for (int l = 0; l < bits_; ++l)
        for (int q = 0; q < kLanes; ++q) j[q] = 2 * j[q] + static_cast<size_t>(nodes[j[q]] < k[q]);
      for (int q = 0; q < m; ++q) part[i - lo + q] = static_cast<Clusters::Part>(map(i + q, j[q] - leaves));
    }
  }

 private:
  int bits_;
  std::vector<u64> tree_;
};

// log2 of the clusters that leave about 4096 of n rows in each.
inline int cluster_bits(i64 n) {
  int bits = 0;
  while (bits < 10 && (i64{4096} << bits) < n) ++bits;
  return bits;
}

// ---------------------------------------------------------------------------
// Gather
// ---------------------------------------------------------------------------

constexpr u64 kNoRow = ~u64{0};  // the index -1

// Whether index(i) mostly jumps further than hardware prefetchers follow, for
// items of that many bytes.
template <class Index>
bool jumps(Index&& index, i64 n, size_t item) {
  constexpr i64 kSample = 512;
  if (n < 2 * kSample) return n > 1;
  const u64 near_rows = 1024 / item;
  i64 far = 0;
  for (i64 s = 0; s < kSample; ++s) {
    const i64 i = (n - 1) / kSample * s;
    const u64 a = index(i), b = index(i + 1);
    far += (a > b ? a - b : b - a) > near_rows ? 1 : 0;
  }
  return far > kSample / 2;
}

// A gather out of columns too large for the cache, planned once for all of
// them. The rows are clustered by the region of the source they read; a
// region fits in the L2 cache.
class Gather {
 public:
  // Whether n random reads of `item` bytes each, out of n_src rows of so many
  // columns, are worth it.
  static bool pays(i64 n, i64 n_src, size_t item, i64 columns = 1) {
    const ClusterLimits& limits = cluster_limits();
    const i64 bytes = n_src * static_cast<i64>(item);
    return n >= limits.rows && n >= n_src / 8 && n_src > 0 && (bytes > limits.bytes || bytes * columns > 3 * limits.bytes) &&
           ((n_src - 1) >> kMaxBits) < Clusters::kMax - 2;
  }

  // index(i) is the source row of output row i, or kNoRow.
  template <class Index>
  TakeStatus plan(i64 n, i64 n_src, Index&& index) {
    n_src_ = n_src;
    bits_ = kMinBits;
    while (bits_ < kMaxBits && ((n_src - 1) >> bits_) >= 1024) ++bits_;
    regions_ = ((n_src - 1) >> bits_) + 1;
    const auto rows = static_cast<u64>(n_src), none = static_cast<u64>(regions_), outside = none + 1;
    rows_.assign(n, regions_ + 2, [&, bits = bits_](i64 i) {
      const u64 k = index(i);
      return k < rows ? k >> bits : k == kNoRow ? none : outside;
    });
    if (rows_.size(regions_ + 1) > 0) return TakeStatus::OutOfBounds;
    const u64 low = (u64{1} << bits_) - 1;
    offsets_ = rows_.scatter<std::uint16_t>([&](i64 i) { return index(i) & low; });
    // Every line of a region is read, unless rows are much rarer than lines.
    dense_ = n >= n_src / 8;
    return rows_.size(regions_) > 0 ? TakeStatus::Missing : TakeStatus::Ok;
  }

  // out[i] = map(item at index(i)), or fill without an index.
  // source(first) points to source row `first`, the start of a region.
  template <class T, class Source, class Map>
  void column(Source&& source, T fill, T* out, Map&& map) const {
    Buffer found = make<T>(rows_.n);
    T* tmp = as<T>(found);
    const auto* offsets = static_cast<const std::uint16_t*>(offsets_.data());
    const bool past = rows_.n * static_cast<i64>(sizeof(T)) >= kStreamBytes;
    parallel_run(static_cast<int>(regions_ + 1), [&](int r) {
      const i64 lo = rows_.start[static_cast<size_t>(r)], hi = rows_.start[static_cast<size_t>(r) + 1];
      if (lo == hi) return;
      if (r == regions_) return std::fill(tmp + lo, tmp + hi, fill);
      const i64 first = static_cast<i64>(r) << bits_;
      const T* s = source(first);
      if (dense_) {
        const i64 m = std::min(i64{1} << bits_, n_src_ - first);
        for (i64 j = 0; j < m; j += 64 / static_cast<i64>(sizeof(T))) TURBOPAN_PREFETCH(s + j);
      }
      write_lines(tmp, lo, hi, past, [&](i64 k) { return map(s[offsets[k]]); });
      if (past) stream_fence();
    });
    rows_.collect(static_cast<const T*>(tmp), out, [](i64, T x) { return x; });
  }

 private:
  static constexpr int kMinBits = 14, kMaxBits = 16;
  Clusters rows_;   // by region; then those without an index, then those outside
  Buffer offsets_;  // uint16 place inside the region
  i64 n_src_ = 0, regions_ = 0;
  int bits_ = 0;
  bool dense_ = false;
};

}  // namespace turbopan::algo::detail
