// Order statistics, moments, rolling windows and calendar fields over raw
// buffers.
#include <algorithm>
#include <cstring>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "calendar.h"
#include "grouping.h"
#include "lanes.h"
#include "turbopan/simd.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr i64 kBlock = 1024;

inline double median3(double a, double b, double c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }

// std::nth_element for doubles without NaN, about 3x faster: the partition
// swaps without branches, so a random order costs no mispredictions. v[k] is
// then the k-th smallest of v[0, m), nothing before it is larger and nothing
// after it is smaller.
void select_kth(double* v, i64 m, i64 k) {
  i64 lo = 0, hi = m;
  for (int round = 0; hi - lo > 16; ++round) {
    if (round > 64) {  // a pathological order: the library's guaranteed bound
      std::nth_element(v + lo, v + k, v + hi);
      return;
    }
    double* a = v + lo;
    const i64 n = hi - lo;
    double pivot;
    if (n >= 256) {
      const i64 s = n / 8;
      pivot = median3(median3(a[0], a[s], a[2 * s]), median3(a[3 * s], a[4 * s], a[5 * s]),
                      median3(a[6 * s], a[7 * s], a[n - 1]));
    } else {
      pivot = median3(a[0], a[n / 2], a[n - 1]);
    }
    i64 j = 0;  // a[0, j) < pivot
    for (i64 i = 0; i < n; ++i) {
      const double x = a[i];
      a[i] = a[j];
      a[j] = x;
      j += x < pivot ? 1 : 0;
    }
    if (k < lo + j) {
      hi = lo + j;
      continue;
    }
    lo += j;
    if (j * 8 > n) continue;  // a fair split
    // Few values were smaller: set those equal to the pivot apart, so that
    // many equal values cannot keep the range from shrinking.
    a = v + lo;
    const i64 r = hi - lo;
    j = 0;
    for (i64 i = 0; i < r; ++i) {
      const double x = a[i];
      a[i] = a[j];
      a[j] = x;
      j += x <= pivot ? 1 : 0;
    }
    if (k < lo + j) return;  // v[k] equals the pivot
    lo += j;
  }
  for (i64 i = lo + 1; i < hi; ++i) {
    const double x = v[i];
    i64 j = i;
    for (; j > lo && v[j - 1] > x; --j) v[j] = v[j - 1];
    v[j] = x;
  }
}

double max_of(const double* v, i64 n) {
  double a = v[0], b = a, c = a, d = a;
  i64 i = 0;
  for (; i + 4 <= n; i += 4) {
    a = std::max(a, v[i]);
    b = std::max(b, v[i + 1]);
    c = std::max(c, v[i + 2]);
    d = std::max(d, v[i + 3]);
  }
  for (; i < n; ++i) a = std::max(a, v[i]);
  return std::max(std::max(a, b), std::max(c, d));
}

// Median of v[0, m), m > 0, no NaN. Reorders v.
double median_of(double* v, i64 m) {
  const i64 k = m / 2;
  select_kth(v, m, k);
  if (m % 2 != 0) return v[k];
  return (v[k] + max_of(v, k)) / 2;
}

}  // namespace

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------
Reduced nanmedian(const double* p, i64 n) {
  if (n <= 0) return {};
  double lo = -std::numeric_limits<double>::infinity(), hi = -lo;
  double share = 1;  // expected share of the values in [lo, hi]
  if (n >= i64{1} << 17) {
    // Two sample quantiles that almost surely enclose the median: 5 standard
    // deviations of the sample rank on either side.
    constexpr i64 kSample = 4096, kAhead = 16;
    const i64 stride = n / kSample;
    std::vector<double> sample(static_cast<size_t>(kSample));
    i64 m = 0;
    for (i64 i = 0; i < kSample; ++i) {
      TURBOPAN_PREFETCH(p + stride * std::min(i + kAhead, kSample - 1));
      const double v = p[stride * i];
      sample[static_cast<size_t>(m)] = v;
      m += v == v ? 1 : 0;
    }
    const i64 margin = static_cast<i64>(2.5 * std::sqrt(static_cast<double>(m))) + 2;
    if (m > 4 * margin) {
      const auto first = sample.begin(), last = sample.begin() + m;
      const auto a = first + (m / 2 - margin), b = first + (m / 2 + margin);
      std::nth_element(first, a, last);
      std::nth_element(a + 1, b, last);
      lo = *a;
      hi = *b;
      share = 2.0 * static_cast<double>(margin) / static_cast<double>(m);
    }
  }

  // One pass counts the values below lo and keeps those in [lo, hi]; each
  // part then makes a histogram of its kept values over kBuckets equal steps
  // when the band is finite. The bucket of a value never decreases with the
  // value. Parts are several per thread, for balance, and reuse the calling
  // thread's buffers while they stay small.
  constexpr i64 kBuckets = 1024;
  constexpr size_t kKeep = size_t{1} << 16;  // doubles a part's buffer may keep between calls
  struct Part {
    std::vector<double> inside, picked;
    std::vector<std::uint32_t> hist;
    i64 below = 0, valid = 0;
  };
  thread_local std::vector<Part> pool;
  const int chunks = static_cast<int>(std::clamp<i64>(n / 32768, 1, 4 * i64{num_threads()}));
  if (pool.size() < static_cast<size_t>(chunks)) pool.resize(static_cast<size_t>(chunks));
  const std::span<Part> parts(pool.data(), static_cast<size_t>(chunks));
  struct Trim {
    std::span<Part> parts;
    ~Trim() {
      for (Part& part : parts) {
        if (part.inside.capacity() > kKeep) part.inside = {};
        if (part.picked.capacity() > kKeep) part.picked = {};
      }
    }
  } trim{parts};
  for (;;) {
    for (Part& part : parts) {
      part.inside.clear();
      part.picked.clear();
    }
    const double scale = static_cast<double>(kBuckets) / (hi - lo);
    const bool bucketed = std::isfinite(lo) && std::isfinite(hi) && std::isfinite(scale) && scale > 0;
    const auto bucket = [&](double v) { return std::min<i64>(kBuckets - 1, static_cast<i64>((v - lo) * scale)); };
    run_chunks(chunks, n, [&](int t, i64 begin, i64 end) {
      Part& part = parts[static_cast<size_t>(t)];
      const double expect = static_cast<double>(end - begin) * std::min(1.0, 1.5 * share) + 64;
      part.inside.reserve(static_cast<size_t>(expect));
      double stage[kBlock];
      i64 valid = 0, below = 0;
      for (i64 i = begin; i < end; i += kBlock) {
        const i64 stop = std::min(end, i + kBlock);
        i64 k = 0, j = i;
#if defined(_M_X64) || defined(__x86_64__)
        // Lanes count up by subtracting the all-ones (-1) of a true compare.
        const __m128d vlo = _mm_set1_pd(lo), vhi = _mm_set1_pd(hi);
        __m128i nvalid = _mm_setzero_si128(), nbelow = _mm_setzero_si128();
        for (; j + 2 <= stop; j += 2) {
          const __m128d x = _mm_loadu_pd(p + j);
          nvalid = _mm_sub_epi64(nvalid, _mm_castpd_si128(_mm_cmpord_pd(x, x)));
          nbelow = _mm_sub_epi64(nbelow, _mm_castpd_si128(_mm_cmplt_pd(x, vlo)));
          const int keep = _mm_movemask_pd(_mm_and_pd(_mm_cmpge_pd(x, vlo), _mm_cmple_pd(x, vhi)));
          _mm_store_sd(stage + k, x);
          k += keep & 1;
          _mm_storeh_pd(stage + k, x);
          k += keep >> 1;
        }
        alignas(16) i64 lanes[2];
        _mm_store_si128(reinterpret_cast<__m128i*>(lanes), nvalid);
        valid += lanes[0] + lanes[1];
        _mm_store_si128(reinterpret_cast<__m128i*>(lanes), nbelow);
        below += lanes[0] + lanes[1];
#endif
        for (; j < stop; ++j) {
          const double v = p[j];
          valid += v == v ? 1 : 0;
          below += v < lo ? 1 : 0;
          stage[k] = v;
          k += (v >= lo) & (v <= hi) ? 1 : 0;
        }
        part.inside.insert(part.inside.end(), stage, stage + k);
      }
      part.valid = valid;
      part.below = below;
      if (bucketed) {
        part.hist.assign(kBuckets, 0);
        for (const double v : part.inside) ++part.hist[static_cast<size_t>(bucket(v))];
      }
    });
    i64 below = 0, valid = 0, inside = 0;
    for (const Part& part : parts) {
      below += part.below;
      valid += part.valid;
      inside += static_cast<i64>(part.inside.size());
    }
    if (valid == 0) return {};
    const i64 k0 = (valid - 1) / 2 - below, k1 = valid / 2 - below;  // ranks among the kept values
    if (k0 >= 0 && k1 < inside) {
      if (lo == hi) return {lo, valid};  // every kept value is lo
      // Values of the buckets that hold ranks k0 and k1, `before` kept values ahead of them.
      std::vector<double> in;
      i64 before = 0;
      if (bucketed) {
        std::vector<i64> hist(kBuckets, 0);
        for (const Part& part : parts)
          for (i64 b = 0; b < kBuckets; ++b) hist[static_cast<size_t>(b)] += part.hist[static_cast<size_t>(b)];
        i64 b0 = 0;
        while (before + hist[static_cast<size_t>(b0)] <= k0) before += hist[static_cast<size_t>(b0++)];
        i64 b1 = b0, upto = before + hist[static_cast<size_t>(b0)];
        while (upto <= k1) upto += hist[static_cast<size_t>(++b1)];
        parallel_run(chunks, [&](int t) {
          Part& part = parts[static_cast<size_t>(t)];
          // One unsigned compare: a bucket below b0 wraps to a large value.
          const u64 width = static_cast<u64>(b1 - b0);
          for (const double v : part.inside)
            if (static_cast<u64>(bucket(v) - b0) <= width) part.picked.push_back(v);
        });
        in.reserve(static_cast<size_t>(upto - before));
        for (const Part& part : parts) in.insert(in.end(), part.picked.begin(), part.picked.end());
      } else {
        in.reserve(static_cast<size_t>(inside));
        for (const Part& part : parts) in.insert(in.end(), part.inside.begin(), part.inside.end());
      }
      const i64 r1 = k1 - before;
      std::nth_element(in.begin(), in.begin() + r1, in.end());
      double median = in[static_cast<size_t>(r1)];
      if (k0 != k1) median = (median + *std::max_element(in.begin(), in.begin() + r1)) / 2;
      return {median, valid};
    }
    lo = -std::numeric_limits<double>::infinity();  // the sample misled; take everything
    hi = -lo;
    share = 1;
  }
}

Reduced nansumsq(const double* p, i64 n) {
  const Reduced sum = nansum(p, n);
  if (sum.count == 0) return {};
  const double mean = sum.value / static_cast<double>(sum.count);
  const auto& k = simd::loops();
  const auto sub = k.f64[static_cast<int>(simd::Op::Sub)];
  const int chunks = chunk_count(n);
  std::vector<double> parts(static_cast<size_t>(chunks), 0.0);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    alignas(64) double means[kBlock], d[kBlock];
    std::fill(means, means + kBlock, mean);
    double total = 0;
    for (i64 i = lo; i < hi; i += kBlock) {
      const i64 m = std::min(kBlock, hi - i);
      sub(p + i, means, d, m);
      double s = k.dot(d, d, m);
      if (s != s) {
        s = 0;
        for (i64 j = 0; j < m; ++j) s += p[i + j] == p[i + j] ? d[j] * d[j] : 0;
      }
      total += s;
    }
    parts[static_cast<size_t>(t)] = total;
  });
  return {std::accumulate(parts.begin(), parts.end(), 0.0), sum.count};
}

bool comoments(const double* const* columns, i64 k, i64 n, double* out) {
  if (n <= 0 || k <= 0) return false;
  const auto& loops = simd::loops();
  const auto sub = loops.f64[static_cast<int>(simd::Op::Sub)];
  const size_t cells = static_cast<size_t>(k * k);
  // Count, means and co-moments (lower triangle) of a run of rows.
  struct Moments {
    double count = 0;
    std::vector<double> mean, m;
  };
  // Folds the moments of `count` more rows into acc (Chan et al.).
  const auto merge = [&](Moments& acc, double count, const double* mean, const double* m) {
    if (count == 0) return;
    const double total = acc.count + count, f = acc.count * count / total;
    for (i64 a = 0; a < k; ++a) {
      const double da = mean[a] - acc.mean[static_cast<size_t>(a)];
      for (i64 b = 0; b <= a; ++b) {
        const double db = mean[b] - acc.mean[static_cast<size_t>(b)];
        acc.m[static_cast<size_t>(a * k + b)] += m[a * k + b] + da * db * f;
      }
    }
    for (i64 a = 0; a < k; ++a) acc.mean[static_cast<size_t>(a)] += (mean[a] - acc.mean[static_cast<size_t>(a)]) * (count / total);
    acc.count = total;
  };
  const int chunks = chunk_count(n);
  std::vector<Moments> parts(static_cast<size_t>(chunks));
  std::atomic<bool> finite{true};
  // One read of the data: each block's own means and co-moments, from
  // deviations that stay in L1, fold into the chunk's running moments. The
  // values are taken relative to each column's first one, which keeps the
  // block means precise when the values sit far from zero.
  std::vector<double> shift(static_cast<size_t>(k));
  for (i64 a = 0; a < k; ++a) shift[static_cast<size_t>(a)] = columns[a][0];
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    const i64 step = std::clamp<i64>(16384 / k & ~i64{63}, 64, kBlock);
    Buffer dev_buf = make<double>(k * kBlock);
    double* dev = as<double>(dev_buf);
    alignas(64) double fill[kBlock], centre[kBlock];
    std::vector<double> mean(static_cast<size_t>(k)), m(cells, 0.0);
    Moments acc;
    acc.mean.assign(static_cast<size_t>(k), 0.0);
    acc.m.assign(cells, 0.0);
    for (i64 i = lo; i < hi; i += step) {
      const i64 len = std::min(step, hi - i);
      for (i64 a = 0; a < k; ++a) {
        double* d = dev + a * kBlock;
        std::fill(fill, fill + len, shift[static_cast<size_t>(a)]);
        sub(columns[a] + i, fill, d, len);
        const double s = loops.sum(d, len);
        if (!std::isfinite(s)) {  // a NaN or an infinity
          finite.store(false, std::memory_order_relaxed);
          return;
        }
        mean[static_cast<size_t>(a)] = s / static_cast<double>(len);
        std::fill(centre, centre + len, mean[static_cast<size_t>(a)]);
        sub(d, centre, d, len);
        for (i64 b = 0; b <= a; ++b)
          m[static_cast<size_t>(a * k + b)] = loops.dot(dev + a * kBlock, dev + b * kBlock, len);
      }
      merge(acc, static_cast<double>(len), mean.data(), m.data());
    }
    parts[static_cast<size_t>(t)] = std::move(acc);
  });
  if (!finite.load()) return false;
  Moments total = std::move(parts[0]);
  for (size_t t = 1; t < parts.size(); ++t) merge(total, parts[t].count, parts[t].mean.data(), parts[t].m.data());
  for (i64 a = 0; a < k; ++a) {
    for (i64 b = 0; b <= a; ++b) {
      const double s = total.m[static_cast<size_t>(a * k + b)];
      if (!std::isfinite(s)) return false;
      out[a * k + b] = out[b * k + a] = s;
    }
  }
  return true;
}

namespace {

// out[i] = values[i] is one of the M values of set, by comparing with each.
template <int M>
void isin_few(const i64* values, i64 n, const i64* set, std::uint8_t* out) {
  i64 s[M];
  std::copy(set, set + M, s);
  run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      const i64 v = values[i];
      bool hit = false;
      for (int j = 0; j < M; ++j) hit |= v == s[j];
      out[i] = hit ? 1 : 0;
    }
  });
}

}  // namespace

void isin(const i64* values, i64 n, const i64* set, i64 m, std::uint8_t* out) {
  switch (m) {
    case 1: return isin_few<1>(values, n, set, out);
    case 2: return isin_few<2>(values, n, set, out);
    case 3: return isin_few<3>(values, n, set, out);
    case 4: return isin_few<4>(values, n, set, out);
    case 5: return isin_few<5>(values, n, set, out);
    case 6: return isin_few<6>(values, n, set, out);
    case 7: return isin_few<7>(values, n, set, out);
    case 8: return isin_few<8>(values, n, set, out);
    default: break;
  }
  const auto [least, most] = ends_of(set, m);
  const u64 span = static_cast<u64>(most) - static_cast<u64>(least);
  if (span < static_cast<u64>(32 * (n + m))) {  // a bit for each number between the ends
    std::vector<std::atomic<u64>> there(static_cast<size_t>(span / 64 + 1));
    parallel_for(m, 1 << 14, [&](i64 lo, i64 hi) {
      for (i64 i = lo; i < hi; ++i) {
        const u64 at = static_cast<u64>(set[i]) - static_cast<u64>(least), bit = u64{1} << (at & 63);
        auto& word = there[at >> 6];
        if (!(word.load(std::memory_order_relaxed) & bit)) word.fetch_or(bit, std::memory_order_relaxed);
      }
    });
    run_chunks(chunk_count(n, 1 << 14), n, [&](int, i64 lo, i64 hi) {
      for (i64 i = lo; i < hi; ++i) {
        const u64 at = static_cast<u64>(values[i]) - static_cast<u64>(least);
        out[i] = at <= span && (there[at >> 6].load(std::memory_order_relaxed) >> (at & 63) & 1);
      }
    });
    return;
  }
  Buffer keys = make<u64>(m);
  KeySet wanted;
  wanted.reset(as<u64>(keys), m);
  for (i64 i = 0; i < m; ++i) wanted.insert(static_cast<u64>(set[i]));
  run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
    wanted.find_all(lo, hi, [values](i64 i) { return static_cast<u64>(values[i]); },
                    [out](i64 i, std::uint32_t x) { out[i] = x != KeySet::kNone ? 1 : 0; });
  });
}

// ---------------------------------------------------------------------------
// Grouped median
// ---------------------------------------------------------------------------
namespace {

// f(g) over [0, ngroups), split so that tasks hold similar numbers of items.
template <class F>
void for_groups(const i64* offset, i64 ngroups, F&& f) {
  const i64 items = offset[ngroups];
  const int tasks = static_cast<int>(std::clamp<i64>((items + ngroups) / 8192, 1, 8 * num_threads()));
  parallel_run(tasks, [&](int t) {
    const auto edge = [&](i64 c) {
      if (c >= tasks) return ngroups;
      // Items plus groups, so that runs of empty groups are split as well.
      const i64 target = (items + ngroups) * c / tasks;
      i64 lo = 0, hi = ngroups;
      while (lo < hi) {
        const i64 mid = (lo + hi) / 2;
        if (offset[mid] + mid < target) lo = mid + 1;
        else hi = mid;
      }
      return lo;
    };
    for (i64 g = edge(t), end = edge(t + 1); g < end; ++g) f(g);
  });
}

// Median of every group from one read pass, for groups of a few hundred rows
// and more: a sample of the rows brackets each group's median, the pass
// counts the values below and above the bracket and keeps those inside
// (about a fifth), and the median is selected among those. Groups whose
// bracket missed are gathered whole in a second pass. False: not worth it.
bool group_median_banded(const i64* labels, const double* values, i64 n, i64 ngroups, i64 need, double* out) {
  constexpr i64 kPer = 256;  // samples per group, aimed at
  constexpr i64 kLine = 8;   // rows per sampled block: one cache line
  constexpr double inf = std::numeric_limits<double>::infinity();
  // The sample costs as much as a fortieth of the rows per group it brackets.
  if (n < (i64{1} << 16) || ngroups * kPer * 16 > n) return false;
  const i64 blocks = ngroups * kPer / kLine;
  const i64 step = n / blocks;
  const i64 S = blocks * kLine;

  // 1. Sample, bucket the sample by group, bracket each group's median.
  Buffer sl_buf = make<i64>(S), sv_buf = make<double>(S);
  i64* sl = as<i64>(sl_buf);
  double* sv = as<double>(sv_buf);
  run_chunks(num_threads(), blocks, [&](int, i64 lo, i64 hi) {  // latency bound: all threads
    for (i64 b = lo; b < hi; ++b) {
      const i64 at = b * step;
      if (b + 16 < hi) {
        TURBOPAN_PREFETCH(labels + at + 16 * step);
        TURBOPAN_PREFETCH(values + at + 16 * step);
      }
      std::memcpy(sl + b * kLine, labels + at, kLine * sizeof(i64));
      std::memcpy(sv + b * kLine, values + at, kLine * sizeof(double));
    }
  });
  Buffer s_off_buf, s_items;
  bucket_by_label<double>(
      sl, S, ngroups, [&](i64 i) { return sv[i] == sv[i]; }, [&](i64 i) { return sv[i]; }, s_off_buf, s_items);
  const i64* s_off = as<i64>(s_off_buf);
  double* smp = as<double>(s_items);
  std::vector<double> lo_v(static_cast<size_t>(ngroups)), hi_v(static_cast<size_t>(ngroups));
  for_groups(s_off, ngroups, [&](i64 g) {
    double* p = smp + s_off[g];
    const i64 m = s_off[g + 1] - s_off[g];
    double lo = -inf, hi = inf;
    if (m >= 32) {
      const i64 d = static_cast<i64>(std::ceil(1.75 * std::sqrt(static_cast<double>(m)))) + 1;  // 3.5 sigma
      const i64 r0 = m / 2 - d, r1 = m / 2 + d;
      const i64 top = std::min(r1, m - 1);
      std::nth_element(p, p + top, p + m);
      if (r1 < m) hi = p[top];
      if (r0 >= 0) {
        std::nth_element(p, p + r0, p + top);
        lo = p[r0];
      }
    }
    lo_v[static_cast<size_t>(g)] = lo;
    hi_v[static_cast<size_t>(g)] = hi;
  });
  s_items = Buffer();
  sl_buf = Buffer();
  sv_buf = Buffer();

  // 2. One pass: valid / below / above counts per thread, values inside kept.
  struct Kept {
    i64 g;
    double x;
  };
  const int chunks = chunk_count(n);
  const size_t G = static_cast<size_t>(ngroups);
  std::vector<i64> valid(chunks * G, 0), below(chunks * G, 0), above(chunks * G, 0), kept_n(chunks, 0);
  std::vector<Buffer> kept(static_cast<size_t>(chunks));
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    Buffer& kb = kept[static_cast<size_t>(t)];
    kb = make<Kept>(hi - lo + 1);
    Kept* k = as<Kept>(kb);
    i64* va = valid.data() + t * G;
    i64* be = below.data() + t * G;
    i64* ab = above.data() + t * G;
    const double* lov = lo_v.data();
    const double* hiv = hi_v.data();
    i64 c = 0;
    for (i64 i = lo; i < hi; ++i) {
      const i64 g = labels[i];
      const double x = values[i];
      if (g < 0 || x != x) continue;
      const bool low = x < lov[g], high = x > hiv[g];
      va[g] += 1;
      be[g] += low;
      ab[g] += high;
      k[c] = Kept{g, x};
      c += !(low | high);
    }
    kept_n[static_cast<size_t>(t)] = c;
  });

  // 3. Gather the kept values by group.
  std::vector<i64> pos(chunks * G);
  for (size_t j = 0; j < pos.size(); ++j) pos[j] = valid[j] - below[j] - above[j];
  const std::vector<i64> start = scatter_positions(pos, chunks, ngroups);
  Buffer band_buf = make<double>(std::max<i64>(start.back(), 1));
  double* band = as<double>(band_buf);
  parallel_run(chunks, [&](int t) {
    const Kept* k = as<Kept>(kept[static_cast<size_t>(t)]);
    i64* w = pos.data() + t * G;
    for (i64 c = 0; c < kept_n[static_cast<size_t>(t)]; ++c) band[w[k[c].g]++] = k[c].x;
  });
  kept.clear();

  // 4. Select inside the band; note the groups whose bracket missed.
  std::vector<std::uint8_t> missed(G, 0);
  std::atomic<bool> any_missed{false};
  for_groups(start.data(), ngroups, [&](i64 g) {
    i64 m = 0, b = 0;
    for (int t = 0; t < chunks; ++t) {
      m += valid[t * G + static_cast<size_t>(g)];
      b += below[t * G + static_cast<size_t>(g)];
    }
    if (m < need) {
      out[g] = kNaN;
      return;
    }
    const i64 k = m / 2, inside = start[static_cast<size_t>(g) + 1] - start[static_cast<size_t>(g)];
    const bool even = m % 2 == 0;
    if (k - (even ? 1 : 0) < b || k >= b + inside) {
      missed[static_cast<size_t>(g)] = 1;
      any_missed.store(true, std::memory_order_relaxed);
      return;
    }
    double* p = band + start[static_cast<size_t>(g)];
    const i64 r = k - b;
    select_kth(p, inside, r);
    out[g] = even ? (p[r] + max_of(p, r)) / 2 : p[r];
  });
  if (!any_missed.load()) return true;

  // 5. Rare: the groups whose bracket missed, gathered whole.
  std::vector<std::vector<double>> whole(G);
  for (i64 i = 0; i < n; ++i) {
    const i64 g = labels[i];
    if (g >= 0 && missed[static_cast<size_t>(g)] && values[i] == values[i]) whole[static_cast<size_t>(g)].push_back(values[i]);
  }
  for (size_t g = 0; g < G; ++g)
    if (missed[g]) out[g] = median_of(whole[g].data(), static_cast<i64>(whole[g].size()));
  return true;
}

// Median of every group when a table of counts per thread fits in cache:
// each thread buckets its own rows, right after counting them, while they are
// still in cache, and a group is put together from the threads' runs. Half the
// memory traffic of bucketing all rows into one array. False: too many groups.
bool group_median_local(const i64* labels, const double* values, i64 n, i64 ngroups, i64 need, double* out) {
  const int chunks = chunk_count(n);
  if (chunks > 1 && ngroups > std::min<i64>(n / (4 * chunks), 16384)) return false;
  const size_t G = static_cast<size_t>(ngroups);
  std::vector<i64> offset(static_cast<size_t>(chunks) * (G + 1));  // per chunk: where each group's run starts
  std::vector<Buffer> runs(static_cast<size_t>(chunks));
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    i64* off = offset.data() + static_cast<size_t>(t) * (G + 1);
    std::vector<i64> w(G, 0);
    for (i64 i = lo; i < hi; ++i)
      if (labels[i] >= 0) ++w[static_cast<size_t>(labels[i])];
    i64 sum = 0;
    for (size_t g = 0; g < G; ++g) {
      off[g] = sum;
      sum += std::exchange(w[g], sum);
    }
    off[G] = sum;
    runs[static_cast<size_t>(t)] = make<double>(std::max<i64>(sum, 1));
    double* mine = as<double>(runs[static_cast<size_t>(t)]);
    for (i64 i = lo; i < hi; ++i)
      if (labels[i] >= 0) mine[w[static_cast<size_t>(labels[i])]++] = values[i];
  });
  std::vector<i64> total(G + 1, 0);  // rows before each group, over all chunks
  for (int t = 0; t < chunks; ++t) {
    const i64* off = offset.data() + static_cast<size_t>(t) * (G + 1);
    for (size_t g = 0; g < G; ++g) total[g + 1] += off[g + 1] - off[g];
  }
  for (size_t g = 0; g < G; ++g) total[g + 1] += total[g];
  for_groups(total.data(), ngroups, [&](i64 group) {
    const size_t g = static_cast<size_t>(group);
    thread_local std::vector<double> scratch;
    scratch.resize(static_cast<size_t>(total[g + 1] - total[g]));
    double* p = scratch.data();
    i64 m = 0;
    for (int t = 0; t < chunks; ++t) {
      const i64* off = offset.data() + static_cast<size_t>(t) * (G + 1);
      const double* run = as<double>(runs[static_cast<size_t>(t)]);
      for (i64 i = off[g]; i < off[g + 1]; ++i) {  // NaN is dropped here, in cache
        p[m] = run[i];
        m += run[i] == run[i] ? 1 : 0;
      }
    }
    out[group] = m >= need ? median_of(p, m) : kNaN;
    if (scratch.capacity() > (size_t{1} << 16)) std::vector<double>().swap(scratch);
  });
  return true;
}

}  // namespace

void group_median(const i64* labels, const double* values, i64 n, i64 ngroups, i64 min_count, double* out) {
  if (ngroups <= 0) return;
  const i64 at_least = std::max<i64>(1, min_count);
  if (group_median_banded(labels, values, n, ngroups, at_least, out)) return;
  if (group_median_local(labels, values, n, ngroups, at_least, out)) return;
  // NaN travels along and is dropped per group, in cache: the counting pass
  // then reads only the labels (the pass is memory bound).
  Buffer offset, items;
  bucket_by_label<double>(
      labels, n, ngroups, [](i64) { return true; }, [&](i64 i) { return values[i]; }, offset, items);
  const i64* off = as<i64>(offset);
  double* v = as<double>(items);
  const i64 need = std::max<i64>(1, min_count);
  for_groups(off, ngroups, [&](i64 g) {
    double* p = v + off[g];
    const i64 m = std::partition(p, v + off[g + 1], [](double x) { return x == x; }) - p;
    out[g] = m >= need ? median_of(p, m) : kNaN;
  });
}

// ---------------------------------------------------------------------------
// Rolling windows
// ---------------------------------------------------------------------------
namespace {

// Length of the current run of equal values. A window inside one run has an
// exact answer, which hides the rounding left by earlier values.
struct SameRun {
  double prev = kNaN;
  i64 length = 0;
  void add(double v) {
    length = v == prev ? length + 1 : 1;
    prev = v;
  }
};

struct KahanSum {
  double s = 0, add_c = 0, sub_c = 0;
  void add(double v) {
    const double y = v - add_c, t = s + y;
    add_c = t - s - y;
    s = t;
  }
  void remove(double v) {
    const double y = -v - sub_c, t = s + y;
    sub_c = t - s - y;
    s = t;
  }
};

struct RollSum {
  static constexpr bool kDeque = false;
  KahanSum sum;
  SameRun run;
  i64 n = 0, negative = 0;
  void add(double v) {
    ++n;
    negative += std::signbit(v) ? 1 : 0;
    sum.add(v);
    run.add(v);
  }
  void remove(double v) {
    --n;
    negative -= std::signbit(v) ? 1 : 0;
    sum.remove(v);
  }
  double get(i64 minp, int) const {
    if (n == 0 && minp == 0) return 0;
    if (n < minp || n == 0) return kNaN;
    return run.length >= n ? run.prev * static_cast<double>(n) : sum.s;
  }
};

struct RollMean : RollSum {
  double get(i64 minp, int) const {
    if (n < minp || n == 0) return kNaN;
    if (run.length >= n) return run.prev;
    const double r = sum.s / static_cast<double>(n);
    if (negative == 0 && r < 0) return 0;
    if (negative == n && r > 0) return 0;
    return r;
  }
};

// Welford's updates. Where the sum of squares falls below the rounding of what
// it was, the window is taken anew, as pandas does it.
struct RollVar {
  static constexpr bool kDeque = false;
  double mean = 0, ssq = 0, add_c = 0, sub_c = 0;
  i64 n = 0;
  bool unstable = false;
  void check(double before) { unstable |= before * (std::numeric_limits<double>::epsilon() * 1e3) > ssq; }
  void add(double v) {
    ++n;
    const double old = ssq, before = mean - add_c, y = v - add_c, d = y - mean;
    add_c = d + mean - y;
    mean += d / static_cast<double>(n);
    ssq += (v - before) * (v - mean);
    check(old);
  }
  void remove(double v) {
    if (--n == 0) {
      mean = ssq = 0;
      unstable = false;
      return;
    }
    const double old = ssq, before = mean - sub_c, y = v - sub_c, d = y - mean;
    sub_c = d + mean - y;
    mean -= d / static_cast<double>(n);
    ssq -= (v - before) * (v - mean);
    check(old);
  }
  double get(i64 minp, int ddof) const {
    return n >= std::max<i64>(minp, 1) && n > ddof ? ssq / static_cast<double>(n - ddof) : kNaN;
  }
};

// A present value: neither NaN nor infinite.
inline bool present(double x) { return x - x == 0; }

struct ArrayBounds {
  const i64 *s, *e;
  i64 start(i64 i) const { return s[i]; }
  i64 end(i64 i) const { return e[i]; }
};

struct FixedBounds {
  i64 n, a, b;  // window i is [i + a, i + b) clipped to [0, n]
  i64 start(i64 i) const { return std::clamp<i64>(i + a, 0, n); }
  i64 end(i64 i) const { return std::clamp<i64>(i + b, 0, n); }
};

template <class State, class Bounds>
void roll_chunk(const double* v, Bounds bounds, i64 lo, i64 hi, i64 minp, int ddof, double* out) {
  State state;
  i64 a = bounds.start(lo), b = a;  // the state holds v[a, b)
  for (i64 i = lo; i < hi; ++i) {
    const i64 start = bounds.start(i), end = bounds.end(i);
    if (start >= b) {
      state = State{};
      a = b = start;
    }
    for (; a < start; ++a)
      if (present(v[a])) state.remove(v[a]);
    for (; b < end; ++b)
      if (present(v[b])) state.add(v[b]);
    if constexpr (requires { state.unstable; }) {
      if (state.unstable) {
        state = State{};
        for (i64 j = a; j < b; ++j)
          if (present(v[j])) state.add(v[j]);
        state.unstable = false;
      }
    }
    out[i] = state.get(minp, ddof);
  }
}

// ---------------------------------------------------------------------------
// The same states for the columns of a frame, two and two: every step waits for
// the one before, so several columns take hardly longer than one. The steps are
// those above, bit for bit.
// ---------------------------------------------------------------------------
// `after` where the value counts, else `before`. Whole: every value does.
template <bool Whole>
TURBOPAN_INLINE Two step(Two counts, Two after, Two before) {
  if constexpr (Whole) return after;
  else return pick(counts, after, before);
}

template <bool Whole>
struct SumLane {
  // balance: values with a plus less those with a minus.
  Two s, add_c, sub_c, prev = Two(kNaN), length, n, balance;
  TURBOPAN_INLINE void add(Two v, Two ok) {
    const Two y = v - add_c, t = s + y;
    add_c = step<Whole>(ok, t - s - y, add_c);
    s = step<Whole>(ok, t, s);
    n = n + (ok & Two(1.0));
    balance = balance + (ok & sign(v));
    length = step<Whole>(ok, ((v == prev) & length) + Two(1.0), length);
    prev = step<Whole>(ok, v, prev);
  }
  TURBOPAN_INLINE void remove(Two v, Two ok) {
    const Two y = -v - sub_c, t = s + y;
    sub_c = step<Whole>(ok, t - s - y, sub_c);
    s = step<Whole>(ok, t, s);
    n = n - (ok & Two(1.0));
    balance = balance - (ok & sign(v));
  }
  TURBOPAN_INLINE Two get(double minp, double) const {
    const Two r = pick(length >= n, prev * n, s);
    const Two none = n == Two(0.0);
    const Two short_of = minp == 0 ? Two(0.0) : (n < Two(minp)) | none;
    return pick(short_of, Two(kNaN), minp == 0 ? without(none, r) : r);
  }
};

template <bool Whole>
struct MeanLane : SumLane<Whole> {
  TURBOPAN_INLINE Two get(double minp, double) const {
    const Two n = this->n, balance = this->balance, zero(0.0);
    Two r = this->s / n;
    r = without(((balance == n) & (r < zero)) | ((balance == -n) & (r > zero)), r);
    r = pick(this->length >= n, this->prev, r);
    return pick((n < Two(minp)) | (n == zero), Two(kNaN), r);
  }
};

template <bool Whole>
struct VarLane {
  Two mean, ssq, add_c, sub_c, n, unstable;
  TURBOPAN_INLINE Two check(Two before) const { return before * Two(std::numeric_limits<double>::epsilon() * 1e3) > ssq; }
  TURBOPAN_INLINE void add(Two v, Two ok) {
    n = n + (ok & Two(1.0));
    const Two old = ssq, before = mean - add_c, y = v - add_c, d = y - mean;
    const Two next = mean + d / n;
    add_c = step<Whole>(ok, d + mean - y, add_c);
    ssq = step<Whole>(ok, ssq + (v - before) * (v - next), ssq);
    mean = step<Whole>(ok, next, mean);
    unstable = unstable | (ok & check(old));
  }
  TURBOPAN_INLINE void remove(Two v, Two ok) {
    n = n - (ok & Two(1.0));
    const Two empty = ok & (n == Two(0.0)), goes_on = without(empty, ok);
    const Two old = ssq, before = mean - sub_c, y = v - sub_c, d = y - mean;
    const Two next = mean - d / n;
    sub_c = pick(goes_on, d + mean - y, sub_c);
    ssq = without(empty, pick(goes_on, ssq - (v - before) * (v - next), ssq));
    mean = without(empty, pick(goes_on, next, mean));
    unstable = without(empty, unstable | (goes_on & check(old)));
  }
  // The window a..b anew, for the columns where the rounding has grown.
  void again(const double* x, const double* y, i64 a, i64 b) {
    const int which = bits(unstable);
    RollVar anew[2];
    const double* from[2] = {x, y};
    for (int k = 0; k < 2; ++k)
      for (i64 i = a; (which >> k & 1) && i < b; ++i)
        if (present(from[k][i])) anew[k].add(from[k][i]);
    const auto put = [&](Two& at, double RollVar::*what) {
      at = pick(unstable, Two::of(anew[0].*what, anew[1].*what), at);
    };
    put(mean, &RollVar::mean), put(ssq, &RollVar::ssq), put(add_c, &RollVar::add_c), put(sub_c, &RollVar::sub_c);
    n = pick(unstable, Two::of(static_cast<double>(anew[0].n), static_cast<double>(anew[1].n)), n);
    unstable = Two(0.0);
  }
  TURBOPAN_INLINE Two get(double minp, double ddof) const {
    const Two enough = (n >= Two(minp > 1 ? minp : 1)) & (n > Two(ddof));
    return pick(enough, ssq / (n - Two(ddof)), Two(kNaN));
  }
};

template <template <bool> class Lane, bool Whole, size_t P>
void roll_lanes(const Lanes& at, FixedBounds bounds, i64 lo, i64 hi, double minp, double ddof) {
  using State = Lane<Whole>;
  const Two all = Two(0.0) == Two(0.0);
  State state[P];
  i64 a = bounds.start(lo), b = a;
  for (i64 i = lo; i < hi; ++i) {
    const i64 start = bounds.start(i), end = bounds.end(i);
    if (start >= b) {
      for (State& s : state) s = State{};
      a = b = start;
    }
    for (; a < start; ++a)
      for (size_t p = 0; p < P; ++p) {
        const Two v = at.load(p, a);
        state[p].remove(v, Whole ? all : present(v));
      }
    for (; b < end; ++b)
      for (size_t p = 0; p < P; ++p) {
        const Two v = at.load(p, b);
        state[p].add(v, Whole ? all : present(v));
      }
    if constexpr (requires { state[0].unstable; })
      for (size_t p = 0; p < P; ++p)
        if (bits(state[p].unstable)) state[p].again(at.in[2 * p], at.in[2 * p + 1], a, b);
    for (size_t p = 0; p < P; ++p) at.store(p, i, state[p].get(minp, ddof));
  }
}

// Whether the values lo..hi of the columns are all there and finite.
inline bool all_present(const Lanes& at, i64 lo, i64 hi) {
  Two bad;
  for (size_t p = 0; p < at.pairs; ++p)
    for (i64 i = lo; i < hi; ++i) {
      const Two v = at.load(p, i);
      bad = bad | (v - v != Two(0.0));
    }
  return !bits(bad);
}

// f(lanes, first row, last row) for the columns of a block of n rows, which are
// cut into `chunks`; on several threads if there are `share` values for each.
template <class F>
void each_lanes(const double* values, i64 columns, i64 n, double* out, i64 share, i64 chunks, F&& f) {
  const i64 threads = chunk_count(columns * n, share);
  i64 width = kLanes;
  while (width > 2 && (columns + width - 1) / width * chunks < threads) width /= 2;
  parallel_for((columns + width - 1) / width * chunks, threads == 1 ? std::numeric_limits<i64>::max() : 1, [&](i64 from, i64 to) {
    for (i64 task = from; task < to; ++task) {
      const i64 first = task / chunks * width, chunk = task % chunks;
      const Lanes at(values + first * n, n, out + first * n, n, std::min(width, columns - first));
      f(at, n * chunk / chunks, n * (chunk + 1) / chunks);
    }
  });
}

// Monotonic queue of candidate positions.
template <bool Min, class Bounds>
void roll_extreme(const double* v, Bounds bounds, i64 lo, i64 hi, i64 minp, double* out) {
  i64 widest = 1;
  for (i64 i = lo; i < hi; ++i) widest = std::max(widest, bounds.end(i) - bounds.start(i));
  const size_t capacity = std::bit_ceil(static_cast<size_t>(widest) + 1), mask = capacity - 1;
  std::vector<i64> queue(capacity);
  size_t head = 0, tail = 0;
  i64 a = bounds.start(lo), b = a, n = 0;
  for (i64 i = lo; i < hi; ++i) {
    const i64 start = bounds.start(i), end = bounds.end(i);
    for (; a < start && a < b; ++a) n -= present(v[a]) ? 1 : 0;
    if (start > a) a = start;
    if (a > b) b = a;
    while (head != tail && queue[head & mask] < a) ++head;
    for (; b < end; ++b) {
      const double x = v[b];
      if (!present(x)) continue;
      ++n;
      while (head != tail && (Min ? v[queue[(tail - 1) & mask]] >= x : v[queue[(tail - 1) & mask]] <= x)) --tail;
      queue[tail++ & mask] = b;
    }
    out[i] = n >= minp && head != tail ? v[queue[head & mask]] : kNaN;
  }
}

// Fixed windows of `length` values (van Herk / Gil-Werman): over blocks of
// `length` values, the running extreme from each block's start and from its
// end; a window spans at most two blocks. Of equal values the last one wins,
// as in the queue.
// x as block x / length and offset x % length (C++ division), kept up to date
// as x grows.
struct BlockPos {
  i64 x, q, r;
  BlockPos(i64 at, i64 length) : x(at), q(at / length), r(at % length) {}
  void advance(i64 to, i64 length) {
    if (to - x > 4) {
      *this = BlockPos(to, length);
      return;
    }
    while (x < to) {
      ++x;
      if (++r == length) {
        r = 0;
        ++q;
      }
    }
  }
};

template <bool Min>
void roll_extreme_blocks(const double* v, FixedBounds bounds, i64 length, i64 lo, i64 hi, i64 minp, double* out) {
  constexpr double kNone = Min ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
  // x wins over the earlier y on ties.
  const auto later = [](double x, double y) { return Min ? x <= y : x >= y; };
  thread_local std::vector<double> from_start, to_end;
  thread_local std::vector<i64> count;
  const i64 tile = std::max<i64>(4096, 4 * length);
  for (i64 i0 = lo; i0 < hi; i0 += tile) {
    const i64 i1 = std::min(hi, i0 + tile);
    const i64 a = bounds.start(i0), m = bounds.end(i1 - 1) - a;  // values [a, a + m)
    if (m <= 0) {
      std::fill(out + i0, out + i1, kNaN);
      continue;
    }
    from_start.resize(static_cast<size_t>(m));
    to_end.resize(static_cast<size_t>(m));
    count.resize(static_cast<size_t>(m) + 1);
    double* f = from_start.data();
    double* t = to_end.data();
    i64* c = count.data();
    const double* x = v + a;
    c[0] = 0;
    for (i64 k = 0; k < m; k += length) {
      const i64 e = std::min(m, k + length);
      double run = kNone;
      for (i64 j = k; j < e; ++j) {
        const bool ok = present(x[j]);
        const double y = ok ? x[j] : kNone;
        run = later(y, run) ? y : run;
        f[j] = run;
        c[j + 1] = c[j] + (ok ? 1 : 0);
      }
      run = kNone;
      for (i64 j = e; j-- > k;) {
        const double y = present(x[j]) ? x[j] : kNone;
        run = later(run, y) ? run : y;
        t[j] = run;
      }
    }
    // Block and offset of s and of e - 1 follow the window without dividing:
    // both move by at most one per row.
    BlockPos ps(bounds.start(i0) - a, length), pe(bounds.end(i0) - a - 1, length);
    for (i64 i = i0; i < i1; ++i) {
      const i64 s = bounds.start(i) - a, e = bounds.end(i) - a;
      ps.advance(s, length);
      pe.advance(e - 1, length);
      const i64 n = e > s ? c[e] - c[s] : 0;
      if (n == 0 || n < minp) {
        out[i] = kNaN;
        continue;
      }
      double r;
      if (ps.q != pe.q) r = later(f[e - 1], t[s]) ? f[e - 1] : t[s];
      else if (ps.r == 0) r = f[e - 1];
      else if (e == std::min(m, (ps.q + 1) * length)) r = t[s];
      else {  // inside one block, touching neither end: not a fixed window
        r = kNone;
        for (i64 j = s; j < e; ++j)
          if (present(x[j]) && later(x[j], r)) r = x[j];
      }
      out[i] = r;
    }
  }
}

// Extreme of each full window [i + a, i + a + w) for outputs [i0, i1), by
// doubling: after the pass of step s, P[j] covers [j, j + 2s); two such
// spans, overlapping if need be, cover a window. Ties go to the later value,
// as in roll_extreme_blocks (MAXPD/MINPD return their second operand on
// ties). False when an input is NaN or infinite: those need counting.
template <bool Min>
bool window_extreme(const double* v, i64 a, i64 w, i64 i0, i64 i1, double* out) {
  thread_local std::vector<double> buffer;
  const i64 m = (i1 - i0) + w - 1;
  buffer.resize(static_cast<size_t>(m));
  double* P = buffer.data();
  const double* x = v + i0 + a;
  const auto pick = [](double earlier, double later) {
    return Min ? (earlier < later ? earlier : later) : (earlier > later ? earlier : later);
  };
  i64 j = 0;
#if defined(_M_X64) || defined(__x86_64__)
  const auto pick2 = [](__m128d earlier, __m128d later) {
    return Min ? _mm_min_pd(earlier, later) : _mm_max_pd(earlier, later);
  };
  __m128d bad = _mm_setzero_pd();
  for (; j + 2 <= m; j += 2) {
    const __m128d y = _mm_loadu_pd(x + j);
    bad = _mm_or_pd(bad, _mm_cmpneq_pd(_mm_sub_pd(y, y), _mm_setzero_pd()));  // y - y is 0 unless NaN or inf
    _mm_storeu_pd(P + j, y);
  }
  if (_mm_movemask_pd(bad)) return false;
#endif
  for (; j < m; ++j) {
    if (!present(x[j])) return false;
    P[j] = x[j];
  }
  i64 span = 1;
  for (; span * 2 <= w; span *= 2) {
    const i64 count = m - 2 * span + 1;
    i64 k = 0;
#if defined(_M_X64) || defined(__x86_64__)
    for (; k + 2 <= count; k += 2) _mm_storeu_pd(P + k, pick2(_mm_loadu_pd(P + k), _mm_loadu_pd(P + k + span)));
#endif
    for (; k < count; ++k) P[k] = pick(P[k], P[k + span]);
  }
  const i64 d = w - span, count = i1 - i0;
  double* o = out + i0;
  i64 k = 0;
#if defined(_M_X64) || defined(__x86_64__)
  for (; k + 2 <= count; k += 2) _mm_storeu_pd(o + k, pick2(_mm_loadu_pd(P + k), _mm_loadu_pd(P + k + d)));
#endif
  for (; k < count; ++k) o[k] = pick(P[k], P[k + d]);
  return true;
}

// Fixed windows of up to 1024: full windows over NaN-free stretches by
// doubling, everything else (edges, missing values) by blocks.
template <bool Min>
void roll_extreme_fixed(const double* v, FixedBounds bounds, i64 length, i64 lo, i64 hi, i64 minp, double* out) {
  const i64 full_lo = std::max(lo, -bounds.a), full_hi = std::min(hi, bounds.n - bounds.b + 1);
  if (length > 1024 || length < minp || full_lo >= full_hi) {
    roll_extreme_blocks<Min>(v, bounds, length, lo, hi, minp, out);
    return;
  }
  if (lo < full_lo) roll_extreme_blocks<Min>(v, bounds, length, lo, full_lo, minp, out);
  const i64 tile = std::max<i64>(4096, 4 * length);
  for (i64 i0 = full_lo; i0 < full_hi; i0 += tile) {
    const i64 i1 = std::min(full_hi, i0 + tile);
    if (!window_extreme<Min>(v, bounds.a, length, i0, i1, out)) roll_extreme_blocks<Min>(v, bounds, length, i0, i1, minp, out);
  }
  if (full_hi < hi) roll_extreme_blocks<Min>(v, bounds, length, full_hi, hi, minp, out);
}

template <class Bounds>
void roll_with(Roll op, const double* values, Bounds bounds, i64 lo, i64 hi, i64 min_periods, int ddof, double* out) {
  switch (op) {
    case Roll::Sum: roll_chunk<RollSum>(values, bounds, lo, hi, min_periods, ddof, out); break;
    case Roll::Mean: roll_chunk<RollMean>(values, bounds, lo, hi, min_periods, ddof, out); break;
    case Roll::Var: roll_chunk<RollVar>(values, bounds, lo, hi, min_periods, ddof, out); break;
    case Roll::Min: roll_extreme<true>(values, bounds, lo, hi, min_periods, out); break;
    case Roll::Max: roll_extreme<false>(values, bounds, lo, hi, min_periods, out); break;
  }
}

}  // namespace

bool roll(Roll op, const double* values, i64 n, const i64* start, const i64* end, i64 windows, i64 min_periods,
          int ddof, double* out) {
  if (windows <= 0) return true;
  const int scan = chunk_count(windows);
  std::vector<std::uint8_t> ok(static_cast<size_t>(scan), 0);
  std::vector<i64> covered(static_cast<size_t>(scan), 0);
  run_chunks(scan, windows, [&](int t, i64 lo, i64 hi) {
    bool good = true;
    i64 sum = 0;
    for (i64 i = lo; i < hi; ++i) {
      good &= start[i] >= 0 && start[i] <= end[i] && end[i] <= n;
      if (i > 0) good &= start[i] >= start[i - 1] && end[i] >= end[i - 1];
      sum += (end[i] - start[i]) >> 10;
    }
    ok[static_cast<size_t>(t)] = good ? 1 : 0;
    covered[static_cast<size_t>(t)] = sum;
  });
  if (!std::all_of(ok.begin(), ok.end(), [](std::uint8_t x) { return x != 0; })) return false;

  // Every chunk first loads its opening window, which only pays off while
  // windows are short against the chunk.
  const i64 mean_window = (std::accumulate(covered.begin(), covered.end(), i64{0}) << 10) / windows;
  const int chunks = mean_window > windows / 64 ? 1 : chunk_count(windows, 1 << 13);
  run_chunks(chunks, windows, [&](int, i64 lo, i64 hi) {
    roll_with(op, values, ArrayBounds{start, end}, lo, hi, min_periods, ddof, out);
  });
  return true;
}

void roll_fixed(Roll op, const double* values, i64 n, i64 window, i64 start_shift, i64 end_shift, i64 min_periods,
                int ddof, double* out) {
  if (n <= 0) return;
  const FixedBounds bounds{n, 1 - window + start_shift, 1 + end_shift};
  const i64 length = bounds.b - bounds.a;
  if ((op == Roll::Min || op == Roll::Max) && length > 0) {
    run_chunks(chunk_count(n, std::max<i64>(1 << 13, length)), n, [&](int, i64 lo, i64 hi) {
      if (op == Roll::Min) roll_extreme_fixed<true>(values, bounds, length, lo, hi, min_periods, out);
      else roll_extreme_fixed<false>(values, bounds, length, lo, hi, min_periods, out);
    });
    return;
  }
  // Every chunk first loads its opening window.
  const int chunks = length > n / 64 ? 1 : chunk_count(n, 1 << 13);
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) { roll_with(op, values, bounds, lo, hi, min_periods, ddof, out); });
}

void roll_fixed_columns(Roll op, const double* values, i64 columns, i64 n, i64 window, i64 start_shift, i64 end_shift,
                        i64 min_periods, int ddof, double* out) {
  if (n <= 0 || columns <= 0) return;
  const i64 share = op == Roll::Var ? 1 << 13 : 1 << 14;
  if (columns == 1 || op == Roll::Min || op == Roll::Max) {
    const auto run = [&](i64 lo, i64 hi) {
      for (i64 c = lo; c < hi; ++c) roll_fixed(op, values + c * n, n, window, start_shift, end_shift, min_periods, ddof, out + c * n);
    };
    // A few long columns: the threads share the rows of each.
    if (columns < 8 && n >= i64{1} << 16) run(0, columns);
    else parallel_for(columns, std::max<i64>(1, share / 2 / n), run);
    return;
  }
  const FixedBounds bounds{n, 1 - window + start_shift, 1 + end_shift};
  const int chunks = bounds.b - bounds.a > n / 64 ? 1 : chunk_count(n, 1 << 13);  // as in roll_fixed
  each_lanes(values, columns, n, out, share, chunks, [&](const Lanes& at, i64 lo, i64 hi) {
    const bool whole = all_present(at, std::min(bounds.start(lo), lo), std::max(bounds.end(hi - 1), hi));
    with_pairs(at.pairs, [&](auto pairs) {
      constexpr size_t P = decltype(pairs)::value;
      const auto minp = static_cast<double>(min_periods), dof = static_cast<double>(ddof);
      const auto go = [&]<template <bool> class Lane>() {
        if (whole) roll_lanes<Lane, true, P>(at, bounds, lo, hi, minp, dof);
        else roll_lanes<Lane, false, P>(at, bounds, lo, hi, minp, dof);
      };
      if (op == Roll::Sum) go.template operator()<SumLane>();
      else if (op == Roll::Mean) go.template operator()<MeanLane>();
      else go.template operator()<VarLane>();
    });
  });
}

void bins_of(const double* v, i64 n, const double* edges, i64 m, bool right, bool lowest, std::int8_t* out) {
  parallel_for(n, 1 << 15, [&](i64 lo, i64 hi) {
    constexpr i64 kPart = 256;
    alignas(16) double below[kPart];  // how many edges lie below each value
    for (i64 i = lo; i < hi; i += kPart) {
      const double* x = v + i;
      const i64 count = std::min(kPart, hi - i);
      std::fill(below, below + count, 0.0);
      const auto pass = [&](double edge, bool with) {
        const Two e(edge), one(1.0);
        i64 k = 0;
        for (; k + 2 <= count; k += 2) {
          const Two y = load_two(x + k, x + k + 1, 0), b = load_two(below + k, below + k + 1, 0);
          store_two(b + ((with ? y >= e : y > e) & one), below + k, below + k + 1, 0);
        }
        for (; k < count; ++k) below[k] += (with ? x[k] >= edge : x[k] > edge) ? 1 : 0;
      };
      for (i64 j = 0; j < m; ++j) pass(edges[j], !right || (lowest && j == 0));
      for (i64 k = 0; k < count; ++k) {
        const auto b = static_cast<i64>(below[k]);
                out[i + k] = static_cast<std::int8_t>(b == m ? -1 : b - 1);
      }
    }
  });
}

namespace {

// Welford's moments of the pairs first..last of columns, row by row. Pair p is
// columns (x[p], y[p]). As long as no row has lost only some of its values, the
// pairs share the moments of the columns; from then on each has its own.
void correlate(const double* v, i64 row_step, i64 column_step, i64 n, i64 k, const std::vector<i64>& x, const std::vector<i64>& y, i64 first,
               i64 last, bool cov, i64 min_rows, double* result) {
  const auto pairs = static_cast<size_t>(last - first), columns = static_cast<size_t>(k);
  std::vector<double> held(8 * columns + 10 * pairs);
  double* at = held.data();
  const auto take = [&](size_t size) { return std::exchange(at, at + size); };
  double *row = take(columns), *mean = take(columns), *square = take(columns), *away = take(columns), *rest = take(columns);
  double* both = take(pairs);
  double count = 0;
  i64 i = 0;
  for (; i < n; ++i) {
    i64 there = 0;
    for (i64 c = 0; c < k; ++c) {
      row[c] = v[i * row_step + c * column_step];
      there += present(row[c]);
    }
    if (!there) continue;
    if (there < k) break;
    count += 1;
    const double share = 1. / count;
    for (i64 c = 0; c < k; ++c) {
      away[c] = row[c] - mean[c];
      mean[c] += share * away[c];
      rest[c] = row[c] - mean[c];
      square[c] += rest[c] * away[c];
    }
    for (size_t p = 0; p < pairs; ++p) both[p] += rest[x[static_cast<size_t>(first) + p]] * away[y[static_cast<size_t>(first) + p]];
  }
  double *counts = take(pairs), *mean_x = take(pairs), *mean_y = take(pairs), *square_x = take(pairs), *square_y = take(pairs);
  double *vx = take(pairs), *vy = take(pairs), *here = take(pairs);
  for (size_t p = 0; p < pairs; ++p) {
    const i64 a = x[static_cast<size_t>(first) + p], b = y[static_cast<size_t>(first) + p];
    counts[p] = count, mean_x[p] = mean[a], mean_y[p] = mean[b], square_x[p] = square[a], square_y[p] = square[b];
  }
  for (; i < n; ++i) {
    for (i64 c = 0; c < k; ++c) {
      const double value = v[i * row_step + c * column_step];
      row[c] = value;
      away[c] = present(value) ? 1 : 0;
    }
    for (size_t p = 0; p < pairs; ++p) {
      const i64 a = x[static_cast<size_t>(first) + p], b = y[static_cast<size_t>(first) + p];
      vx[p] = row[a], vy[p] = row[b], here[p] = away[a] * away[b];
    }
    for (size_t p = 0; p < pairs; ++p) {
      const bool ok = here[p] > 0;
      const double c = counts[p] + here[p], share = 1. / c;
      const double dx = vx[p] - mean_x[p], dy = vy[p] - mean_y[p];
      const double mx = mean_x[p] + share * dx, my = mean_y[p] + share * dy;
      const double sx = square_x[p] + (vx[p] - mx) * dx, sy = square_y[p] + (vy[p] - my) * dy, s = both[p] + (vx[p] - mx) * dy;
      counts[p] = c;
      mean_x[p] = ok ? mx : mean_x[p];
      mean_y[p] = ok ? my : mean_y[p];
      square_x[p] = ok ? sx : square_x[p];
      square_y[p] = ok ? sy : square_y[p];
      both[p] = ok ? s : both[p];
    }
  }
  for (size_t p = 0; p < pairs; ++p) {
    const i64 a = x[static_cast<size_t>(first) + p], b = y[static_cast<size_t>(first) + p];
    double r = kNaN;
    if (counts[p] >= static_cast<double>(min_rows)) {
      const double by = cov ? counts[p] - 1 : std::sqrt(square_x[p] * square_y[p]);
      if (by != 0) {
        r = both[p] / by;
        if (!cov) r = r > 1 ? 1 : r < -1 ? -1 : r;
      }
    }
    result[a * k + b] = result[b * k + a] = r;
  }
}

}  // namespace

void correlations(const double* v, i64 row_step, i64 column_step, i64 n, i64 k, bool cov, i64 min_rows, double* out) {
  std::vector<i64> x, y;
  for (i64 a = 0; a < k; ++a)
    for (i64 b = 0; b <= a; ++b) x.push_back(a), y.push_back(b);
  const auto pairs = static_cast<i64>(x.size());
  parallel_for(pairs, std::max<i64>(8, (1 << 16) / std::max<i64>(n, 1)), [&](i64 lo, i64 hi) {
    correlate(v, row_step, column_step, n, k, x, y, lo, hi, cov, min_rows, out);
  });
}

void ewm(const double* v, i64 n, double com, i64 min_periods, bool adjust, bool ignore_missing, bool mean, double* out) {
  if (n <= 0) return;
  const double alpha = 1 / (1 + com), keep = 1 - alpha, fresh = adjust ? 1 : alpha;
  double held = present(v[0]) ? v[0] : kNaN, weight = 1;
  i64 seen = held == held ? 1 : 0;
  out[0] = seen >= min_periods ? held : kNaN;
  for (i64 i = 1; i < n; ++i) {
    const double x = v[i];
    const bool here = present(x);
    seen += here;
    if (held == held) {
      if (here || !ignore_missing) {
        if (mean) weight *= keep;
        else held = keep * held;
        if (here && mean) {
          if (held != x) held = (weight * held + fresh * x) / (weight + fresh);
          weight = adjust ? weight + fresh : 1;
        } else if (here) {
          held += x;
        }
      }
    } else if (here) {
      held = x;
    }
    out[i] = seen >= min_periods ? held : kNaN;
  }
}

void ewm_columns(const double* values, i64 columns, i64 n, double com, i64 min_periods, bool adjust, bool ignore_missing, bool mean,
                 double* out) {
  if (n <= 0 || columns <= 0) return;
  if (columns == 1) {
    ewm(values, n, com, min_periods, adjust, ignore_missing, mean, out);
    return;
  }
  const double alpha = 1 / (1 + com), retain = 1 - alpha;
  const Two keep(retain), fresh(adjust ? 1 : alpha), one(1.0), nan(kNaN), least(static_cast<double>(min_periods));
  each_lanes(values, columns, n, out, 1 << 13, 1, [&](const Lanes& at, i64, i64) {
    with_pairs(at.pairs, [&](auto pairs) {
      constexpr size_t P = decltype(pairs)::value;
      Two held[P], weight[P], seen[P];
      for (size_t p = 0; p < P; ++p) held[p] = nan, weight[p] = one;
      for (i64 i = 0; i < n; ++i)
        for (size_t p = 0; p < P; ++p) {
          const Two x = at.load(p, i), h = held[p], w = weight[p];
          const Two here = present(x), begun = h == h, both = begun & here, moves = ignore_missing ? both : begun;
          seen[p] = seen[p] + (here & one);
          Two next;
          if (mean) {
            const Two less = pick(moves, w * keep, w), total = less + fresh;
            next = pick(both & (h != x), (less * h + fresh * x) / total, h);
            weight[p] = pick(both, adjust ? total : one, less);
          } else {
            const Two less = pick(moves, keep * h, h);
            next = pick(both, less + x, less);
          }
          held[p] = pick(without(begun, here), x, next);
          at.store(p, i, pick(seen[p] >= least, held[p], nan));
        }
    });
  });
}

// ---------------------------------------------------------------------------
// Values by their place in the order
// ---------------------------------------------------------------------------
namespace {

// Bounds that almost surely enclose each place come from a sample; one pass
// then counts the values below them and on them and keeps those inside.
template <class T>
void order_statistics_impl(const T* v, i64 n, const std::vector<i64>& at, T* out) {
  if (at.empty()) return;
  struct Band {
    T lo, hi;
    size_t first, last;  // of the places in it
  };
  std::vector<Band> bands;
  const i64 taken = std::clamp<i64>(n / 64, 1024, 8192);
  if (n >= 32 * taken) {
    std::vector<T> sample(static_cast<size_t>(taken));
    for (i64 i = 0; i < taken; ++i) sample[static_cast<size_t>(i)] = v[n / taken * i + n / taken / 2];
    std::sort(sample.begin(), sample.end());
    const double share = static_cast<double>(taken) / static_cast<double>(n);
    for (size_t k = 0; k < at.size(); ++k) {
      const double place = static_cast<double>(at[k]) * share;
      const double spread = 6 * std::sqrt(std::max(place * (1 - place / static_cast<double>(taken)), 1.0)) + 4;
      const i64 a = static_cast<i64>(place - spread), b = static_cast<i64>(place + spread);
      constexpr T kLow = std::numeric_limits<T>::has_infinity ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::lowest();
      constexpr T kHigh = std::numeric_limits<T>::has_infinity ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max();
      const Band band{a < 0 ? kLow : sample[static_cast<size_t>(a)], b >= taken ? kHigh : sample[static_cast<size_t>(b)], k, k + 1};
      if (!bands.empty() && band.lo <= bands.back().hi) bands.back().hi = band.hi, bands.back().last = k + 1;
      else bands.push_back(band);
    }
  }
  const auto whole = [&](size_t first, size_t last) {  // no use of bounds
    std::vector<T> all(v, v + n);
    i64 from = 0;
    for (size_t k = first; k < last; ++k) {
      std::nth_element(all.begin() + from, all.begin() + at[k], all.end());
      out[k] = all[static_cast<size_t>(at[k])];
      from = at[k];
    }
  };
  if (bands.empty()) return whole(0, at.size());
  const int chunks = chunk_count(n);
  const size_t count = bands.size();
  std::vector<std::vector<T>> inside(static_cast<size_t>(chunks) * count);
  struct Count {
    i64 below = 0, low = 0, high = 0;  // values below the band and on its bounds
  };
  std::vector<Count> counts(static_cast<size_t>(chunks) * count);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    constexpr i64 kStep = 1024;
    T kept[kStep + 1];
    for (i64 i = lo; i < hi; i += kStep) {
      const i64 m = std::min(kStep, hi - i);
      for (size_t b = 0; b < count; ++b) {
        const T low = bands[b].lo, high = bands[b].hi;
        i64 under = 0, on_low = 0, on_high = 0, w = 0;
        for (i64 j = 0; j < m; ++j) under += v[i + j] < low ? 1 : 0;
        for (i64 j = 0; j < m; ++j) on_low += v[i + j] == low ? 1 : 0;
        for (i64 j = 0; j < m; ++j) on_high += v[i + j] == high ? 1 : 0;
        const size_t slot = static_cast<size_t>(t) * count + b;
        counts[slot].below += under, counts[slot].low += on_low, counts[slot].high += on_high;
        if (under + on_low == m) continue;
        for (i64 j = 0; j < m; ++j) {
          kept[w] = v[i + j];
          w += (v[i + j] > low) & (v[i + j] < high) ? 1 : 0;
        }
        inside[slot].insert(inside[slot].end(), kept, kept + w);
      }
    }
  });
  parallel_run(static_cast<int>(count), [&](int b) {
    const Band& band = bands[static_cast<size_t>(b)];
    std::vector<T> all;
    Count sum;
    for (size_t t = 0; t < static_cast<size_t>(chunks); ++t) {
      const auto& part = inside[t * count + static_cast<size_t>(b)];
      const Count& mine = counts[t * count + static_cast<size_t>(b)];
      sum.below += mine.below, sum.low += mine.low, sum.high += band.lo < band.hi ? mine.high : 0;
      all.insert(all.end(), part.begin(), part.end());
    }
    const i64 low_end = sum.below + sum.low, high_start = low_end + static_cast<i64>(all.size());
    if (at[band.first] < sum.below || at[band.last - 1] >= high_start + sum.high) return whole(band.first, band.last);
    i64 from = 0;
    for (size_t k = band.first; k < band.last; ++k) {
      if (at[k] < low_end || at[k] >= high_start) {
        out[k] = at[k] < low_end ? band.lo : band.hi;
        continue;
      }
      const i64 place = at[k] - low_end;
      std::nth_element(all.begin() + from, all.begin() + place, all.end());
      out[k] = all[static_cast<size_t>(place)];
      from = place;
    }
  });
}

template <class T>
void place_among_impl(const T* v, i64 n, const T* bounds, i64 count, bool right, i64* out) {
  const auto fill = [&](auto&& place) {
    const int chunks = chunk_count(n);
    const bool past = n * 8 >= kStreamBytes && line_aligned(out);
    parallel_run(chunks, [&](int t) {
      const auto edge = [&](int k) { return k >= chunks ? n : (n * k / chunks) & ~i64{63}; };
      write_lines(out, edge(t), edge(t + 1), past, [&](i64 i) { return place(v[i]); });
      if (past) stream_fence();
    });
  };
  if (count <= 24) {
    const auto among = [&](auto&& before) {
      constexpr i64 kStep = 256;
      run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
        for (i64 at = lo; at < hi; at += kStep) {
          const i64 m = std::min(kStep, hi - at);
          i64 found[kStep] = {};
          for (i64 k = 0; k < count; ++k) {
            const T bound = bounds[k];
            for (i64 j = 0; j < m; ++j) found[j] += before(bound, v[at + j]) ? 1 : 0;
          }
          std::copy(found, found + m, out + at);
        }
      });
    };
    // Not "bound < value": a NaN is after every bound.
    if (right) among([](T bound, T x) { return !(bound > x); });
    else among([](T bound, T x) { return !(bound >= x); });
    return;
  }
  const auto after = [](T a, T b) { return a < b || (b != b && a == a); };
  if (right) fill([&](T x) { return static_cast<i64>(std::upper_bound(bounds, bounds + count, x, after) - bounds); });
  else fill([&](T x) { return static_cast<i64>(std::lower_bound(bounds, bounds + count, x, after) - bounds); });
}

}  // namespace

void order_statistics(const double* v, i64 n, const std::vector<i64>& at, double* out) { order_statistics_impl(v, n, at, out); }
void order_statistics(const i64* v, i64 n, const std::vector<i64>& at, i64* out) { order_statistics_impl(v, n, at, out); }
void place_among(const double* v, i64 n, const double* bounds, i64 count, bool right, i64* out) {
  place_among_impl(v, n, bounds, count, right, out);
}
void place_among(const i64* v, i64 n, const i64* bounds, i64 count, bool right, i64* out) {
  place_among_impl(v, n, bounds, count, right, out);
}

// ---------------------------------------------------------------------------
// A column in a few numbers
// ---------------------------------------------------------------------------
namespace {

// The sum of get(0) .. get(n - 1) with the rounding of numpy: halves down to
// 128 numbers, which are added in eight lanes.
template <class Get>
double sum_in_halves(i64 n, const Get& get, i64 from = 0) {
  if (n < 8) {
    double sum = 0;
    for (i64 i = 0; i < n; ++i) sum += get(from + i);
    return sum;
  }
  if (n <= 128) {
    double lane[8];
    for (int k = 0; k < 8; ++k) lane[k] = get(from + k);
    i64 i = 8;
    for (; i < n - n % 8; i += 8)
      for (int k = 0; k < 8; ++k) lane[k] += get(from + i + k);
    double sum = ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
    for (; i < n; ++i) sum += get(from + i);
    return sum;
  }
  i64 half = n / 2;
  half -= half % 8;
  return sum_in_halves(half, get, from) + sum_in_halves(n - half, get, from + half);
}

struct Piece {
  i64 count = 0;
  double sum = 0, low = std::numeric_limits<double>::infinity(), high = -std::numeric_limits<double>::infinity();
  bool negative_zero = false;
};

// Whether numpy's result for a + (b - a) * t is kept: it goes from the nearer end.
double between(double a, double b, double t) { return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t; }

constexpr i64 kPiece = 1 << 15;

// v: n numbers, NaN where one is missing. out: count, mean, deviation, least,
// the quantiles, most.
bool describe_numbers(const double* v, i64 n, const double* shares, i64 asked, double* out) {
  const i64 pieces = (n + kPiece - 1) / kPiece;
  std::vector<Piece> found(static_cast<size_t>(pieces));
  const int chunks = chunk_count(n);
  const auto each_piece = [&](auto&& f) {
    run_chunks(chunks, pieces, [&](int, i64 lo, i64 hi) {
      for (i64 k = lo; k < hi; ++k) f(k, v + k * kPiece, std::min(kPiece, n - k * kPiece));
    });
  };
  each_piece([&](i64 k, const double* x, i64 m) {
    Piece mine;
    i64 zeros = 0;
    for (i64 i = 0; i < m; ++i) {
      mine.count += x[i] == x[i];
      mine.low = x[i] < mine.low ? x[i] : mine.low;
      mine.high = x[i] > mine.high ? x[i] : mine.high;
      zeros += std::bit_cast<u64>(x[i]) == kSign;
    }
    mine.negative_zero = zeros > 0;
    mine.sum = sum_in_halves(m, [x](i64 i) { return x[i] == x[i] ? x[i] : 0.0; });
    found[static_cast<size_t>(k)] = mine;
  });
  Piece all = found[0];
  for (i64 k = 1; k < pieces; ++k) {
    const Piece& p = found[static_cast<size_t>(k)];
    all.count += p.count, all.sum += p.sum;
    all.low = std::min(all.low, p.low), all.high = std::max(all.high, p.high);
    all.negative_zero |= p.negative_zero;
  }
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  out[0] = static_cast<double>(all.count);
  if (!all.count) {
    std::fill(out + 1, out + 5 + asked, kNaN);
    return true;
  }
  if (all.negative_zero && (all.low == 0 || all.high == 0)) return false;
  const double mean = all.sum / static_cast<double>(all.count);
  std::vector<double> squares(static_cast<size_t>(pieces));
  each_piece([&](i64 k, const double* x, i64 m) {
    squares[static_cast<size_t>(k)] = sum_in_halves(m, [x, mean](i64 i) {
      const double away = mean - x[i];
      return x[i] == x[i] ? away * away : 0.0;
    });
  });
  double square = 0;
  for (const double s : squares) square += s;
  if (!std::isfinite(square)) return false;
  out[1] = mean;
  out[2] = all.count > 1 ? std::sqrt(square / static_cast<double>(all.count - 1)) : kNaN;
  out[3] = all.low;
  out[4 + asked] = all.high;
  if (!asked) return true;

  Buffer held;
  if (all.count < n) {
    held = make<double>(all.count + 1);
    std::vector<i64> start(static_cast<size_t>(pieces));
    for (i64 k = 1; k < pieces; ++k) start[static_cast<size_t>(k)] = start[static_cast<size_t>(k - 1)] + found[static_cast<size_t>(k - 1)].count;
    each_piece([&](i64 k, const double* x, i64 m) {
      double* to = as<double>(held) + start[static_cast<size_t>(k)];
      double* const end = to + found[static_cast<size_t>(k)].count;
      for (i64 i = 0; to < end; ++i) {
        *to = x[i];
        to += x[i] == x[i];
      }
      static_cast<void>(m);
    });
    v = as<double>(held);
  }
  const double last = static_cast<double>(all.count - 1);
  std::vector<i64> at;
  for (i64 j = 0; j < asked; ++j) {
    const double place = last * shares[j];
    if (!(place >= 0 && place <= last)) return false;
    const i64 low = static_cast<i64>(place);
    at.push_back(low);
    if (low + 1 < all.count) at.push_back(low + 1);
  }
  std::sort(at.begin(), at.end());
  at.erase(std::unique(at.begin(), at.end()), at.end());
  std::vector<double> values(at.size());
  order_statistics(v, all.count, at, values.data());
  for (i64 j = 0; j < asked; ++j) {
    const double place = last * shares[j];
    const i64 low = static_cast<i64>(place);
    const size_t k = static_cast<size_t>(std::lower_bound(at.begin(), at.end(), low) - at.begin());
    const double a = values[k], b = low + 1 < all.count ? values[k + 1] : a;
    if (all.negative_zero && (a == 0 || b == 0)) return false;
    out[4 + j] = between(a, b, place - static_cast<double>(low));
    if (!std::isfinite(out[4 + j])) return false;
  }
  return true;
}

}  // namespace

bool describe(const void* values, bool whole, i64 column_step, i64 step, i64 columns, i64 n, const double* shares, i64 asked, double* out) {
  if (n <= 0) return false;
  std::atomic<bool> good{true};
  const auto one = [&](i64 c) {
    const char* at = static_cast<const char*>(values) + c * column_step;
    double* to = out + c * (5 + asked);
    const bool ready = !whole && step == 8;
    Buffer held;
    if (!ready) held = make<double>(n);
    if (whole) {
      const i64 most = static_cast<i64>(1) << 53;
      std::atomic<u64> far{0};
      run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
        u64 mine = 0;
        double* d = as<double>(held);
        for (i64 i = lo; i < hi; ++i) {
          const i64 x = *reinterpret_cast<const i64*>(at + i * step);
          mine |= static_cast<u64>(x < 0 ? ~x : x);
          d[i] = static_cast<double>(x);
        }
        far |= mine;
      });
      if (far >= static_cast<u64>(most / n)) return false;  // the sum may round
    } else if (!ready) {
      run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
        for (i64 i = lo; i < hi; ++i) as<double>(held)[i] = *reinterpret_cast<const double*>(at + i * step);
      });
    }
    return describe_numbers(ready ? reinterpret_cast<const double*>(at) : as<double>(held), n, shares, asked, to);
  };
  if (n <= kPiece || columns >= 4) {  // a call within a task runs on its thread alone
    parallel_for(columns, std::max<i64>(1, 2 * kPiece / n), [&](i64 lo, i64 hi) {
      for (i64 c = lo; c < hi; ++c)
        if (!one(c)) good = false;
    });
  } else {
    for (i64 c = 0; c < columns && good; ++c)
      if (!one(c)) good = false;
  }
  return good;
}

bool column_total(const double* v, i64 n, int how, i64 ddof, double* out) {
  if (n <= 0 || n > kPiece) return false;
  Piece all;
  i64 zeros = 0;
  if (how == 2 || how == 3) {
    for (i64 i = 0; i < n; ++i) {
      all.count += v[i] == v[i];
      all.low = v[i] < all.low ? v[i] : all.low;
      all.high = v[i] > all.high ? v[i] : all.high;
      zeros += std::bit_cast<u64>(v[i]) == kSign;
    }
    *out = how == 2 ? all.low : all.high;
    return all.count > 0 && !(zeros > 0 && *out == 0);
  }
  for (i64 i = 0; i < n; ++i) all.count += v[i] == v[i];
  const bool whole = all.count == n;
  all.sum = whole ? sum_in_halves(n, [v](i64 i) { return v[i]; }) : sum_in_halves(n, [v](i64 i) { return v[i] == v[i] ? v[i] : 0.0; });
  if (!all.count || !std::isfinite(all.sum) || (how <= 1 && all.sum == 0)) return false;
  *out = how == 0 ? all.sum : all.sum / static_cast<double>(all.count);
  if (how != 4) return true;
  if (all.count <= ddof) return false;
  const double mean = *out;
  const auto square = [v, mean](i64 i) {
    const double away = mean - v[i];
    return away * away;
  };
  const double squares = whole ? sum_in_halves(n, square) : sum_in_halves(n, [&](i64 i) { return v[i] == v[i] ? square(i) : 0.0; });
  *out = squares / static_cast<double>(all.count - ddof);
  return std::isfinite(squares);
}

void one_hot(const i64* codes, i64 n, i64 groups, std::uint8_t* out) {
  const bool narrow = groups < 255;
  run_chunks(chunk_count(narrow ? n * (1 + groups / 8) : n + n * groups / 64), n, [&](int, i64 lo, i64 hi) {
    if (!narrow) {
      for (i64 g = 0; g < groups; ++g) std::memset(out + g * n + lo, 0, static_cast<size_t>(hi - lo));
      for (i64 i = lo; i < hi; ++i)
        if (codes[i] >= 0) out[codes[i] * n + i] = 1;
      return;
    }
    constexpr i64 kStep = 4096;
    std::uint8_t small[kStep];
    for (i64 at = lo; at < hi; at += kStep) {
      const i64 m = std::min(kStep, hi - at);
      for (i64 i = 0; i < m; ++i) small[i] = static_cast<std::uint8_t>(codes[at + i]);  // -1 is 255
      for (i64 g = 0; g < groups; ++g) {
        const auto want = static_cast<std::uint8_t>(g);
        std::uint8_t* to = out + g * n + at;
        for (i64 i = 0; i < m; ++i) to[i] = small[i] == want;
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Calendar fields
// ---------------------------------------------------------------------------
namespace {

constexpr int kDaysBefore[] = {0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
constexpr int kMonthDays[] = {0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};

// v / by, rounded down, and what is left. The product is off by one at most,
// which `rest` tells; a division takes several times as long.
inline i64 divide(i64 v, i64 by, double part, i64& rest) {
  i64 q = static_cast<i64>(static_cast<double>(v) * part);
  rest = v - q * by;
  const i64 less = rest < 0 ? 1 : 0;
  q -= less, rest += less ? by : 0;
  const i64 more = rest >= by ? 1 : 0;
  q += more, rest -= more ? by : 0;
  return q;
}

// out[i] = f(days since 0000-03-01, ticks of the day), the days as uint32 or
// int64; `missing` for NaT.
template <class Out, class F>
void each_date(const i64* values, i64 n, i64 per_day, Out missing, Out* out, F&& f) {
  constexpr i64 kStep = 512, kNaT = std::numeric_limits<i64>::min();
  run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
    const double part = 1.0 / static_cast<double>(per_day);
    std::uint32_t day[kStep];
    i64 tick[kStep];
    for (i64 at = lo; at < hi; at += kStep) {
      const i64 m = std::min(kStep, hi - at);
      const i64* v = values + at;
      bool none = false;
      u64 far = 0;
      for (i64 i = 0; i < m; ++i) {
        const bool nat = v[i] == kNaT;
        none |= nat;
        const i64 d = divide(nat ? 0 : v[i], per_day, part, tick[i]) + kEpoch;
        far |= static_cast<u64>(d);
        day[i] = static_cast<std::uint32_t>(d);
      }
      if (far >> 31) {
        for (i64 i = 0; i < m; ++i) out[at + i] = static_cast<Out>(f(divide(v[i], per_day, part, tick[i]) + kEpoch, tick[i]));
      } else {
        for (i64 i = 0; i < m; ++i) out[at + i] = static_cast<Out>(f(day[i], tick[i]));
      }
      if (none)
        for (i64 i = 0; i < m; ++i)
          if (v[i] == kNaT) out[at + i] = missing;
    }
  });
}

}  // namespace

bool period_number(PeriodUnit unit, const i64* values, i64 n, i64 ticks_per_second, i64* out) {
  constexpr i64 kNaT = std::numeric_limits<i64>::min();
  const i64 per_day = 86400 * ticks_per_second;
  const auto dates = [&](auto&& f) { each_date<i64>(values, n, per_day, kNaT, out, f); };
  const auto whole = [&](i64 per_second_part, i64 seconds) {  // of `seconds`, or 1/part of one
    if (per_second_part > ticks_per_second) return false;
    const i64 by = ticks_per_second / per_second_part * seconds;
    const double part = 1.0 / static_cast<double>(by);
    run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
      i64 rest;
      if (by == 1) std::copy(values + lo, values + hi, out + lo);
      else
        for (i64 i = lo; i < hi; ++i) out[i] = values[i] == kNaT ? kNaT : divide(values[i], by, part, rest);
    });
    return true;
  };
  switch (unit) {
    case PeriodUnit::Year: dates([](auto d, i64) { return civil(d).year - 1970; }); return true;
    case PeriodUnit::Quarter:
      dates([](auto d, i64) {
        const Civil c = civil(d);
        return (c.year - 1970) * 4 + (c.month - 1) / 3;
      });
      return true;
    case PeriodUnit::Month:
      dates([](auto d, i64) {
        const Civil c = civil(d);
        return (c.year - 1970) * 12 + c.month - 1;
      });
      return true;
    case PeriodUnit::Week:  // Monday to Sunday; 1970-01-01 lies in week 1
      dates([](auto d, i64) {
        const i64 day = static_cast<i64>(d) - kEpoch + 3;
        return (day >= 0 ? day : day - 6) / 7 + 1;
      });
      return true;
    case PeriodUnit::Day: return whole(1, 86400);
    case PeriodUnit::Hour: return whole(1, 3600);
    case PeriodUnit::Minute: return whole(1, 60);
    case PeriodUnit::Second: return whole(1, 1);
    case PeriodUnit::Milli: return whole(1000, 1);
    case PeriodUnit::Micro: return whole(1000000, 1);
    case PeriodUnit::Nano: return whole(1000000000, 1);
  }
  return false;
}

void date_field(DateField field, const i64* values, i64 n, i64 ticks_per_second, std::int32_t* out) {
  const i64 per_day = 86400 * ticks_per_second;
  const auto fill = [&](auto&& f) { each_date<std::int32_t>(values, n, per_day, -1, out, f); };
  // Hours, minutes and seconds: whole `unit`s of a day, wrapped at 60 if asked.
  const auto clock = [&](i64 unit, bool wrap) {
    fill([=, part = 1.0 / static_cast<double>(unit)](auto, i64 t) {
      i64 rest;
      const auto q = static_cast<std::uint32_t>(divide(t, unit, part, rest));
      return wrap ? q % 60 : q;
    });
  };
  switch (field) {
    case DateField::Year: fill([](auto d, i64) { return civil(d).year; }); break;
    case DateField::Month: fill([](auto d, i64) { return civil(d).month; }); break;
    case DateField::Day: fill([](auto d, i64) { return civil(d).day; }); break;
    case DateField::Hour: clock(3600 * ticks_per_second, false); break;
    case DateField::Minute: clock(60 * ticks_per_second, true); break;
    case DateField::Second: clock(ticks_per_second, true); break;
    case DateField::DayOfWeek: fill([](auto d, i64) { return ((d + 2) % 7 + 7) % 7; }); break;  // Monday is 0
    case DateField::DayOfYear:
      fill([](auto d, i64) {
        const Civil c = civil(d);
        return kDaysBefore[c.month] + c.day + (c.month > 2 && leap(c.year) ? 1 : 0);
      });
      break;
    case DateField::Quarter: fill([](auto d, i64) { return (civil(d).month + 2) / 3; }); break;
    case DateField::DaysInMonth:
      fill([](auto d, i64) {
        const Civil c = civil(d);
        return kMonthDays[c.month] + (c.month == 2 && leap(c.year) ? 1 : 0);
      });
      break;
  }
}

}  // namespace turbopan::algo
