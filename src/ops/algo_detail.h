// Shared machinery of the algo kernels: chunked loops, buffers, writes past
// the cache and the order of keys. Internal.
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#define TURBOPAN_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#elif defined(__GNUC__)
#define TURBOPAN_PREFETCH(p) __builtin_prefetch(p)
#else
#define TURBOPAN_PREFETCH(p) ((void)0)
#endif

#include "turbopan/algo.h"
#include "turbopan/copy.h"
#include "turbopan/parallel.h"

namespace turbopan::algo::detail {

using i64 = std::int64_t;
using u64 = std::uint64_t;
using std::size_t;

constexpr i64 kGrain = 1 << 15;
constexpr u64 kSign = u64{1} << 63;

inline int chunk_count(i64 n, i64 grain = kGrain) {
  return static_cast<int>(std::clamp<i64>(n / grain, 1, num_threads()));
}

// f(chunk, lo, hi) over `chunks` contiguous ranges.
template <class F>
void run_chunks(int chunks, i64 n, F&& f) {
  parallel_run(chunks, [&](int t) { f(t, n * t / chunks, n * (t + 1) / chunks); });
}

// The least and the most of n > 0 integers.
inline std::pair<i64, i64> ends_of(const i64* v, i64 n) {
  const int chunks = chunk_count(n);
  std::vector<std::pair<i64, i64>> ends(static_cast<size_t>(chunks));
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    i64 a = v[lo], b = a;
    for (i64 i = lo; i < hi; ++i) a = std::min(a, v[i]), b = std::max(b, v[i]);
    ends[static_cast<size_t>(t)] = {a, b};
  });
  auto [least, most] = ends[0];
  for (const auto& [a, b] : ends) least = std::min(least, a), most = std::max(most, b);
  return {least, most};
}

template <class T>
T* as(Buffer& b) {
  return static_cast<T*>(b.data());
}

template <class T>
Buffer make(i64 n) {
  return Buffer(static_cast<size_t>(n) * sizeof(T));
}

// Turns per-chunk bucket counts (chunks x buckets) into write positions that
// keep chunk order inside each bucket. Returns the bucket boundaries.
inline std::vector<i64> scatter_positions(std::vector<i64>& counts, i64 chunks, i64 buckets) {
  std::vector<i64> start(static_cast<size_t>(buckets) + 1, 0);
  i64 sum = 0;
  for (i64 b = 0; b < buckets; ++b) {
    start[static_cast<size_t>(b)] = sum;
    for (i64 t = 0; t < chunks; ++t) {
      i64& p = counts[static_cast<size_t>(t * buckets + b)];
      const i64 c = p;
      p = sum;
      sum += c;
    }
  }
  start[static_cast<size_t>(buckets)] = sum;
  return start;
}

// Copies 64-byte lines past the cache. Both sides are 64-byte aligned.
inline void stream_lines(void* dst, const void* src, size_t lines) {
#if defined(_M_X64) || defined(__x86_64__)
  auto* d = static_cast<__m128i*>(dst);
  const auto* s = static_cast<const __m128i*>(src);
  for (size_t i = 0; i < lines * 4; ++i) _mm_stream_si128(d + i, _mm_load_si128(s + i));
#else
  std::memcpy(dst, src, lines * 64);
#endif
}

inline void stream_fence() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_sfence();
#endif
}

// Writes 8 bytes past the cache; stream_fence() before another thread reads.
template <class T>
inline void stream_store(T* dst, T value) {
  static_assert(sizeof(T) == 8);
#if defined(_M_X64) || defined(__x86_64__)
  _mm_stream_si64(reinterpret_cast<long long*>(dst), std::bit_cast<long long>(value));
#else
  *dst = value;
#endif
}

// Size of the last-level cache that a core can use, and of all of them.
i64 last_cache_bytes();
i64 all_cache_bytes();

// Output of this many bytes is written past the cache.
constexpr i64 kStreamBytes = i64{4} << 20;

inline bool line_aligned(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 64 == 0; }

// out[i] = item(i) over [lo, hi), past the cache where `stream` says so: that
// takes an `out` whose element 0 starts a cache line. A fence is left to the
// caller.
template <class T, class Item>
void write_lines(T* out, i64 lo, i64 hi, bool stream, Item&& item) {
  constexpr i64 kPer = 64 / static_cast<i64>(sizeof(T));
  i64 i = lo;
  if (stream) {
    for (const i64 head = std::min(hi, (lo + kPer - 1) / kPer * kPer); i < head; ++i) out[i] = item(i);
    alignas(64) T line[kPer];
    for (; i + kPer <= hi; i += kPer) {
      for (i64 j = 0; j < kPer; ++j) line[j] = item(i + j);
      stream_lines(out + i, line, 1);
    }
  }
  for (; i < hi; ++i) out[i] = item(i);
}

// Writes records to many buckets at once. Records gather in one cache line per
// bucket and leave a line at a time, which saves the TLB misses and the
// read-for-ownership of a direct scatter.
template <class T>
class Scatter {
  static_assert(64 % sizeof(T) == 0);
  static constexpr i64 kPer = 64 / static_cast<i64>(sizeof(T));  // records to a line

 public:
  // Bucket b starts writing at dst[begin[b]]; dst is 64-byte aligned.
  Scatter(T* dst, const i64* begin, i64 buckets, bool stream)
      : dst_(dst), begin_(begin), pos_(begin, begin + buckets), lines_(make<T>(buckets * kPer)), stream_(stream) {}

  void put(size_t b, const T& v) {
    const i64 p = pos_[b]++;
    T* line = as<T>(lines_) + b * static_cast<size_t>(kPer);
    line[p & (kPer - 1)] = v;
    if ((p & (kPer - 1)) == kPer - 1) flush(b, line, p - (kPer - 1));
  }

  void finish() {
    for (size_t b = 0; b < pos_.size(); ++b) {
      const i64 base = pos_[b] & ~(kPer - 1);
      const T* line = as<T>(lines_) + b * static_cast<size_t>(kPer);
      for (i64 p = std::max(base, begin_[b]); p < pos_[b]; ++p) dst_[p] = line[p & (kPer - 1)];
    }
    if (stream_) stream_fence();
  }

 private:
  void flush(size_t b, const T* line, i64 base) {
    if (base < begin_[b]) {  // the first line may belong to another thread too
      for (i64 p = begin_[b]; p < base + kPer; ++p) dst_[p] = line[p & (kPer - 1)];
    } else if (stream_) {
      stream_lines(dst_ + base, line, 1);
    } else {
      std::memcpy(dst_ + base, line, 64);
    }
  }

  T* dst_;
  const i64* begin_;
  std::vector<i64> pos_;
  Buffer lines_;
  bool stream_;
};

// Scattered output of n records leaves the last-level cache.
inline bool should_stream(i64 n) { return n >= (i64{1} << 18); }

// A Kahan-compensated sum, like pandas' group_sum, or its group_mean, which
// keeps an infinite correction: a mean whose sum overflows is NaN there.
template <bool kMean>
struct SumCellOf {
  double s = 0, c = 0;
  i64 n = 0;
  void add_raw(double v) {
    const double y = v - c;
    const double t = s + y;
    const double lost = (t - s) - y;  // finite where t is
    c = (kMean ? lost == lost : t - t == 0) ? lost : 0;
    s = t;
  }
  void add(double v) {
    add_raw(v);
    ++n;
  }
  void merge(const SumCellOf& o) {
    add_raw(o.s);
    add_raw(-o.c);
    n += o.n;
  }
};
using SumCell = SumCellOf<false>;
using MeanCell = SumCellOf<true>;

// ---------------------------------------------------------------------------
// Keys: every kind maps to a u64 whose unsigned order is the value order.
// ---------------------------------------------------------------------------
struct KeyI64 {
  using T = i64;
  static constexpr bool kInteger = true;
  static bool missing(T) { return false; }
  static u64 ord(T v) { return static_cast<u64>(v) ^ kSign; }
  static T unord(u64 k) { return static_cast<T>(k ^ kSign); }
};
struct KeyDateTime : KeyI64 {
  static bool missing(T v) { return v == std::numeric_limits<i64>::min(); }
};
struct KeyCode : KeyI64 {
  static bool missing(T v) { return v < 0; }
};
struct KeyF64 {
  using T = double;
  static constexpr bool kInteger = false;
  static bool missing(T v) { return v != v; }
  static u64 ord(T v) {
    if (v != v) return ~u64{0};  // one canonical NaN, above every number
    if (v == 0) v = 0.0;         // -0.0 -> 0.0
    const u64 b = std::bit_cast<u64>(v);
    return b ^ (static_cast<u64>(static_cast<i64>(b) >> 63) | kSign);
  }
  // The value of a key; a zero comes back as 0.0, whatever its sign was.
  static T unord(u64 k) { return std::bit_cast<T>((k & kSign) ? k ^ kSign : ~k); }
};

template <class F>
auto with_key(KeyKind kind, F&& f) {
  switch (kind) {
    case KeyKind::F64: return f(KeyF64{});
    case KeyKind::DateTime: return f(KeyDateTime{});
    default: return f(KeyI64{});
  }
}

inline u64 mix(u64 x) {
  x *= 0x9E3779B97F4A7C15ull;
  x ^= x >> 32;
  x *= 0xD6E8FEB86659FD93ull;
  return x ^ (x >> 32);
}

struct Pair {
  u64 key;
  i64 idx;
};

}  // namespace turbopan::algo::detail
