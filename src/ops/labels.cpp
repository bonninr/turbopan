// Rows told apart by group numbers or by several columns at once.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <utility>
#include <vector>

#include "grouping.h"
#include "turbopan/labels.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr i64 kStep = 512;

template <class F>
auto with_label_key(KeyKind kind, F&& f) {
  if (kind == KeyKind::Code) return f(KeyCode{});
  return with_key(kind, f);
}

void fill_zero(void* p, i64 bytes) {
  run_chunks(chunk_count(bytes, 1 << 18), bytes, [&](int, i64 lo, i64 hi) {
    std::memset(static_cast<char*>(p) + lo, 0, static_cast<size_t>(hi - lo));
  });
}

// Whether a label is the number of a group.
bool inside(i64 label, i64 ngroups) { return static_cast<u64>(label) < static_cast<u64>(ngroups); }

// Edges on 64-row steps, so that the results per row can be streamed.
i64 row_edge(i64 n, int t, int chunks) { return t >= chunks ? n : (n * t / chunks) & ~i64{63}; }

}  // namespace

void combine_labels(const std::vector<LabelColumn>& columns, i64 n, bool pass_missing, i64* out) {
  const int chunks = chunk_count(n);
  const bool past = n * 8 >= kStreamBytes && line_aligned(out);
  parallel_run(chunks, [&](int t) {
    i64 sum[kStep];
    for (i64 lo = row_edge(n, t, chunks), end = row_edge(n, t + 1, chunks); lo < end; lo += kStep) {
      const i64 m = std::min(kStep, end - lo);
      std::fill(sum, sum + m, i64{0});
      bool missing = false;
      for (const LabelColumn& c : columns) {
        const i64* label = c.labels + lo;
        i64 any = 0;
        if (c.stride == 1) {
          for (i64 j = 0; j < m; ++j) sum[j] += label[j] + c.lift, any |= label[j];
        } else {
          for (i64 j = 0; j < m; ++j) sum[j] += (label[j] + c.lift) * c.stride, any |= label[j];
        }
        missing |= any < 0;
      }
      if (pass_missing && missing) {
        for (const LabelColumn& c : columns)
          for (i64 j = 0; j < m; ++j)
            if (c.labels[lo + j] < 0) sum[j] = -1;
      }
      write_lines(out, lo, lo + m, past, [&](i64 i) { return sum[i - lo]; });
    }
    if (past) stream_fence();
  });
}

void split_labels(const i64* ids, i64 n, const std::vector<i64>& sizes, const std::vector<i64*>& out) {
  const int chunks = chunk_count(n);
  parallel_run(chunks, [&](int t) {
    i64 rest[kStep];
    for (i64 lo = row_edge(n, t, chunks), end = row_edge(n, t + 1, chunks); lo < end; lo += kStep) {
      const i64 m = std::min(kStep, end - lo);
      std::copy(ids + lo, ids + lo + m, rest);
      for (std::size_t k = sizes.size(); k-- > 0;) {
        const i64 size = sizes[k];
        const double by = static_cast<double>(size);
        i64* to = out[k] + lo;
        for (i64 j = 0; j < m; ++j) {  // the quotient of numbers below 2^52 is exact when cut off
          const i64 id = rest[j], up = static_cast<i64>(static_cast<double>(id) / by);
          to[j] = id < 0 ? -1 : id - up * size;
          rest[j] = id < 0 ? id : up;
        }
      }
    }
  });
}

namespace {

template <class T>
i64 number_runs_impl(const T* v, i64 n, i64* codes, Buffer& first_rows) {
  if (n <= 0) return 0;
  const auto rising = [v](i64 lo, i64 hi) {  // whether no item of [lo, hi) is below the one before it
    bool ok = true;
    for (i64 i = std::max<i64>(lo, 1); i < hi; ++i) ok &= v[i - 1] <= v[i];
    return ok;
  };
  if (v[0] != v[0] || !rising(0, std::min<i64>(n, 256)) || !rising(n - std::min<i64>(n, 256), n)) return -1;
  const int chunks = chunk_count(n);
  std::vector<i64> before(static_cast<size_t>(chunks) + 1, 0);
  std::atomic<bool> falls{false};
  parallel_run(chunks, [&](int t) {
    i64 found = 0;
    for (i64 lo = row_edge(n, t, chunks), end = row_edge(n, t + 1, chunks); lo < end; lo += kStep) {
      if (falls.load(std::memory_order_relaxed)) return;
      const i64 hi = std::min(end, lo + kStep);
      if (!rising(lo, hi)) return falls.store(true, std::memory_order_relaxed);
      for (i64 i = std::max<i64>(lo, 1); i < hi; ++i) found += v[i] != v[i - 1] ? 1 : 0;
    }
    before[static_cast<size_t>(t) + 1] = found;
  });
  if (falls.load()) return -1;
  for (size_t t = 0; t + 1 < before.size(); ++t) before[t + 1] += before[t];
  const i64 groups = before.back() + 1;
  first_rows = make<i64>(groups);
  i64* first = as<i64>(first_rows);
  first[0] = 0;
  const bool past = n * 8 >= kStreamBytes && line_aligned(codes);
  parallel_run(chunks, [&](int t) {
    i64 g = before[static_cast<size_t>(t)];
    write_lines(codes, row_edge(n, t, chunks), row_edge(n, t + 1, chunks), past, [&](i64 i) {
      if (i > 0 && v[i] != v[i - 1]) first[++g] = i;
      return g;
    });
    if (past) stream_fence();
  });
  return groups;
}

}  // namespace

i64 number_runs(KeyKind kind, const void* values, i64 n, i64* codes, Buffer& first_rows) {
  if (kind == KeyKind::F64) return number_runs_impl(static_cast<const double*>(values), n, codes, first_rows);
  if (kind == KeyKind::DateTime && n > 0 && KeyDateTime::missing(static_cast<const i64*>(values)[0])) return -1;
  return number_runs_impl(static_cast<const i64*>(values), n, codes, first_rows);
}

namespace {

// f(i, k): row i is number k of its group, for rows with a label. Numbers
// count down to 0 at the end of the group if `down`.
template <class F>
void each_in_group(const i64* labels, i64 n, i64 ngroups, bool down, F&& f) {
  const int chunks = static_cast<int>(std::clamp<i64>(n / (4 * std::max<i64>(ngroups, 1)), 1, chunk_count(n)));
  std::vector<i64> next(static_cast<size_t>(chunks * ngroups), 0);
  if (chunks > 1 || down) {
    parallel_run(chunks, [&](int t) {
      std::vector<i64> count(static_cast<size_t>(ngroups), 0);
      for (i64 i = row_edge(n, t, chunks), hi = row_edge(n, t + 1, chunks); i < hi; ++i)
        if (inside(labels[i], ngroups)) ++count[static_cast<size_t>(labels[i])];
      std::copy(count.begin(), count.end(), next.begin() + t * ngroups);
    });
    for (i64 g = 0; g < ngroups; ++g) {
      i64 sum = 0;
      for (int k = 0; k < chunks; ++k) {
        i64& x = next[static_cast<size_t>((down ? chunks - 1 - k : k) * ngroups + g)];
        const i64 count = x;
        x = down ? sum + count - 1 : sum;  // the number of the chunk's first row
        sum += count;
      }
    }
  }
  const i64 way = down ? -1 : 1;
  parallel_run(chunks, [&](int t) {
    std::vector<i64> number(next.begin() + t * ngroups, next.begin() + (t + 1) * ngroups);
    for (i64 i = row_edge(n, t, chunks), hi = row_edge(n, t + 1, chunks); i < hi; ++i) {
      if (!inside(labels[i], ngroups)) {
        f(i, i64{-1});
        continue;
      }
      i64& k = number[static_cast<size_t>(labels[i])];
      f(i, k);
      k += way;
    }
  });
}

}  // namespace

void number_in_group(const i64* labels, i64 n, i64 ngroups, bool down, i64* out) {
  each_in_group(labels, n, ngroups, down, [out](i64 i, i64 k) { out[i] = k; });
}

void ends_of_groups(const i64* labels, i64 n, i64 ngroups, i64 most, bool last, std::uint8_t* out) {
  each_in_group(labels, n, ngroups, last, [=](i64 i, i64 k) { out[i] = k >= 0 && k < most ? 1 : 0; });
}

namespace {

// Counts the distinct values of every group with a bit for each pair of them.
template <class Place>
void count_marks(const i64* labels, i64 n, i64 ngroups, i64 values, Place&& place, i64* out) {
  const i64 words = (values + 63) / 64;
  Buffer marks = make<u64>(ngroups * words);
  u64* m = as<u64>(marks);
  fill_zero(m, ngroups * words * 8);
  run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      const i64 k = place(i);
      if (k < 0 || !inside(labels[i], ngroups)) continue;
      std::atomic_ref<u64> word(m[labels[i] * words + k / 64]);
      const u64 bit = u64{1} << (k % 64);
      if (!(word.load(std::memory_order_relaxed) & bit)) word.fetch_or(bit, std::memory_order_relaxed);
    }
  });
  run_chunks(chunk_count(ngroups * words), ngroups, [&](int, i64 lo, i64 hi) {
    for (i64 g = lo; g < hi; ++g) {
      i64 sum = 0;
      for (i64 w = g * words; w < (g + 1) * words; ++w) sum += std::popcount(m[w]);
      out[g] = sum;
    }
  });
}

template <class K>
void nunique_impl(const i64* labels, const typename K::T* v, i64 n, i64 ngroups, KeyKind kind, i64* out) {
  // Words for every group: 16 bytes a row, or up to 64 while the marks fit in the last cache.
  const i64 room = (std::max(2 * n, std::min<i64>(8 * n, i64{1} << 22)) + 4096) / ngroups;
  if constexpr (K::kInteger) {
    const DenseRange range = room ? dense_range<K>(v, n, room * 64) : DenseRange{};
    if (range.ok)
      return count_marks(labels, n, ngroups, range.size,
                         [&](i64 i) { return K::missing(v[i]) ? i64{-1} : v[i] - range.min; }, out);
  }
  Buffer code_buf = make<i64>(n), uniques;
  i64* codes = as<i64>(code_buf);
  const i64 values = factorize(kind, v, n, false, codes, uniques);
  if (values <= room * 64) return count_marks(labels, n, ngroups, values, [codes](i64 i) { return codes[i]; }, out);
  // Many of both: the distinct pairs, found cluster by cluster.
  fill_zero(out, ngroups * 8);
  run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) codes[i] = codes[i] < 0 || !inside(labels[i], ngroups) ? -1 : labels[i] * values + codes[i];
  });
  const int bits = cluster_bits(n);
  const i64 clusters = i64{1} << bits;
  KeyGroups pairs;
  pairs.build(n, clusters, [codes](i64 i) { return static_cast<u64>(codes[i]); }, [&](i64 i) {
    return codes[i] < 0 ? static_cast<u64>(clusters) : hash_cluster(static_cast<u64>(codes[i]), bits);
  });
  parallel_run(static_cast<int>(clusters), [&](int c) {
    const u64* pair = pairs.keys_of(c);
    for (i64 k = 0, m = pairs.size(c); k < m; ++k)
      std::atomic_ref<i64>(out[pair[k] / static_cast<u64>(values)]).fetch_add(1, std::memory_order_relaxed);
  });
}

}  // namespace

void group_nunique(const i64* labels, i64 n, i64 ngroups, KeyKind kind, const void* values, i64* out) {
  if (ngroups <= 0) return;
  if (n <= 0) return fill_zero(out, ngroups * 8);
  with_label_key(kind, [&](auto k) {
    using K = decltype(k);
    nunique_impl<K>(labels, static_cast<const typename K::T*>(values), n, ngroups, kind, out);
  });
}

bool repeated_rows(const std::vector<RowColumn>& columns, i64 n, Repeats keep, std::uint8_t* out) {
  // A slot holds a part of the row's hash, whether several rows have its
  // values, and 1 + the row that stands for them.
  constexpr int kRowBits = 40;
  constexpr u64 kRow = (u64{1} << kRowBits) - 1, kSeveral = u64{1} << kRowBits;
  constexpr int kTagShift = kRowBits + 1;
  if (columns.empty() || n >= i64{1} << 31) return false;
  if (n <= 0) return true;
  const auto hash_rows = [&](i64 lo, i64 m, u64* h) {
    std::fill(h, h + m, u64{0x9E3779B97F4A7C15});
    for (const RowColumn& c : columns) {
      with_label_key(c.kind, [&](auto key) {
        using K = decltype(key);
        const auto* v = static_cast<const typename K::T*>(c.values) + lo;
        for (i64 j = 0; j < m; ++j) {
          h[j] = (h[j] ^ K::ord(v[j])) * 0xD6E8FEB86659FD93ull;
          h[j] ^= h[j] >> 32;
        }
      });
    }
    for (i64 j = 0; j < m; ++j) h[j] = mix(h[j]);
  };
  const auto same = [&](i64 a, i64 b) {
    return std::all_of(columns.begin(), columns.end(), [&](const RowColumn& c) {
      return with_label_key(c.kind, [&](auto key) {
        using K = decltype(key);
        const auto* v = static_cast<const typename K::T*>(c.values);
        return K::ord(v[a]) == K::ord(v[b]);
      });
    });
  };
  if (columns.size() == 1 && n <= 1 << 17) {  // few whole numbers: a flag for each
    const bool done = with_label_key(columns[0].kind, [&](auto key) {
      using K = decltype(key);
      if constexpr (K::kInteger) {
        const auto* v = static_cast<const typename K::T*>(columns[0].values);
        const DenseRange range = dense_range<K>(v, n, 4 * n + 1024);
        if (!range.ok) return false;
        std::vector<std::uint8_t> seen(static_cast<size_t>(range.size) + 1);
        const auto flag = [&](i64 i) -> std::uint8_t& { return seen[static_cast<size_t>(K::missing(v[i]) ? range.size : v[i] - range.min)]; };
        if (keep == Repeats::All) {
          for (i64 i = 0; i < n; ++i) {
            auto& f = flag(i);
            f = static_cast<std::uint8_t>(f ? 2 : 1);
          }
          for (i64 i = 0; i < n; ++i) out[i] = flag(i) == 2;
        } else {
          const bool back = keep == Repeats::ButLast;
          for (i64 k = 0; k < n; ++k) {
            const i64 i = back ? n - 1 - k : k;
            out[i] = std::exchange(flag(i), std::uint8_t{1});
          }
        }
        return true;
      }
      return false;
    });
    if (done) return true;
  }
  const u64 slots = std::bit_ceil(static_cast<u64>(n) / 3 * 4 + 64), mask = slots - 1;
  Buffer table_buf = make<u64>(static_cast<i64>(slots)), place_buf = make<std::uint32_t>(n);
  u64* table = as<u64>(table_buf);
  auto* place = as<std::uint32_t>(place_buf);
  fill_zero(table, static_cast<i64>(slots) * 8);
  const int chunks = chunk_count(n);
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) {
    constexpr i64 kBatch = 64;
    u64 h[kBatch];
    for (i64 at = lo; at < hi; at += kBatch) {
      const i64 m = std::min(kBatch, hi - at);
      hash_rows(at, m, h);
      for (i64 j = 0; j < m; ++j) TURBOPAN_PREFETCH(table + (h[j] & mask));
      for (i64 j = 0; j < m; ++j) {
        const i64 i = at + j;
        const u64 tag = h[j] >> kTagShift;
        for (u64 s = h[j] & mask;; s = (s + 1) & mask) {
          const std::atomic_ref<u64> slot(table[s]);
          u64 x = slot.load(std::memory_order_acquire);
          if (x == 0 && slot.compare_exchange_strong(x, tag << kTagShift | static_cast<u64>(i + 1), std::memory_order_acq_rel)) {
            place[i] = static_cast<std::uint32_t>(s);
            break;
          }
          // After a lost exchange x is the winner's.
          if (x >> kTagShift != tag || !same(static_cast<i64>(x & kRow) - 1, i)) continue;
          for (;;) {
            const i64 r = static_cast<i64>(x & kRow) - 1;
            const u64 y = tag << kTagShift | kSeveral | static_cast<u64>((keep == Repeats::ButLast ? std::max(r, i) : std::min(r, i)) + 1);
            if (x == y || slot.compare_exchange_weak(x, y, std::memory_order_acq_rel)) break;
          }
          place[i] = static_cast<std::uint32_t>(s);
          break;
        }
      }
    }
  });
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      if (i + 32 < hi) TURBOPAN_PREFETCH(table + place[i + 32]);
      const u64 x = table[place[i]];
      out[i] = keep == Repeats::All ? (x & kSeveral) != 0 : (x & kRow) != static_cast<u64>(i + 1);
    }
  });
  return true;
}

}  // namespace turbopan::algo
