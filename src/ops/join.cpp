// Equi-joins: by key in the order of the left rows, and by group number.
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "grouping.h"

namespace turbopan::algo {

using namespace detail;

namespace {

using u32 = std::uint32_t;

// What every left row matches. While no right key repeats, of_left holds its
// right row or -1. With repeats it holds a run of `rows`, the right rows by
// key: start << 32 | length.
struct Matches {
  Buffer of_left;
  Buffer rows;  // u32
  bool repeats = false;
  std::atomic<i64> found{0};  // left rows with a match, while no key repeats

  static i64 run(i64 start, i64 length) { return static_cast<i64>(static_cast<u64>(start) << 32 | static_cast<u64>(length)); }
};

// of_left[i] = match(i) for every left row.
template <class Match>
void write_matches(i64 nl, Matches& m, Match&& match) {
  m.of_left = make<i64>(nl);
  i64* out = as<i64>(m.of_left);
  const bool past = nl * 8 >= kStreamBytes;
  const int chunks = chunk_count(nl);
  const auto edge = [&](int t) { return t >= chunks ? nl : (nl * t / chunks) & ~i64{63}; };
  parallel_run(chunks, [&](int t) {
    i64 found = 0;
    write_lines(out, edge(t), edge(t + 1), past, [&](i64 i) {
      const i64 x = match(i);
      found += x >= 0 ? 1 : 0;
      return x;
    });
    if (past) stream_fence();
    m.found += found;
  });
}

// The right rows by their group: group g owns rows[start[g], start[g + 1]).
void run_rows(const i64* group, i64 nr, i64 groups, Buffer& start, Buffer& rows) {
  bucket_by_label<u32>(group, nr, groups, [](i64) { return true; }, [](i64 j) { return static_cast<u32>(j); }, start,
                       rows);
}

// Right keys inside a small range: a table with a row for every value.
template <class K>
void match_dense(const i64* l, i64 nl, const i64* r, i64 nr, const DenseRange& range, Matches& m) {
  const u64 min = static_cast<u64>(range.min), size = static_cast<u64>(range.size);
  const auto place = [min](i64 v) { return static_cast<u64>(v) - min; };
  Buffer row_buf = make<u32>(range.size);
  u32* row = as<u32>(row_buf);
  std::memset(row, 0, static_cast<size_t>(range.size) * sizeof(u32));
  // Each value keeps one of its rows. A key repeats when a row was not kept.
  const int chunks = chunk_count(nr);
  run_chunks(chunks, nr, [&](int, i64 lo, i64 hi) {
    for (i64 j = lo; j < hi; ++j)
      std::atomic_ref<u32>(row[place(r[j])]).store(static_cast<u32>(j + 1), std::memory_order_relaxed);
  });
  std::atomic<bool> lost{false};
  run_chunks(chunks, nr, [&](int, i64 lo, i64 hi) {
    bool kept = true;
    for (i64 j = lo; j < hi; ++j) kept &= row[place(r[j])] == static_cast<u32>(j + 1);
    if (!kept) lost.store(true, std::memory_order_relaxed);
  });
  if (!lost.load()) {
    return write_matches(nl, m, [=](i64 i) {
      const u64 d = place(l[i]);
      return d < size ? static_cast<i64>(row[d]) - 1 : i64{-1};
    });
  }
  m.repeats = true;
  Buffer group_buf = make<i64>(nr), start_buf;
  i64* group = as<i64>(group_buf);
  run_chunks(chunks, nr, [&](int, i64 lo, i64 hi) {
    for (i64 j = lo; j < hi; ++j) group[j] = static_cast<i64>(place(r[j]));
  });
  run_rows(group, nr, range.size, start_buf, m.rows);
  write_matches(nl, m, [=, start = as<i64>(start_buf)](i64 i) {
    const u64 d = place(l[i]);
    return d < size ? Matches::run(start[d], start[d + 1] - start[d]) : i64{0};
  });
}

// Few right rows: one table for all of them.
template <class K>
void match_table(const typename K::T* l, i64 nl, const typename K::T* r, i64 nr, Matches& m) {
  Buffer key_buf = make<u64>(nr), group_buf = make<i64>(nr), start_buf;
  i64* group = as<i64>(group_buf);
  KeySet set;
  set.reset(as<u64>(key_buf), nr);
  for (i64 j = 0; j < nr; ++j) group[j] = set.insert(K::ord(r[j]));
  const i64 groups = set.size();
  m.repeats = groups < nr;  // else group j is row j
  if (m.repeats) run_rows(group, nr, groups, start_buf, m.rows);
  const i64* start = as<i64>(start_buf);
  m.of_left = make<i64>(nl);
  i64* out = as<i64>(m.of_left);
  run_chunks(chunk_count(nl), nl, [&](int, i64 lo, i64 hi) {
    const auto key = [l](i64 i) { return K::ord(l[i]); };
    i64 found = 0;
    if (m.repeats) {
      set.find_all(lo, hi, key, [&](i64 i, u32 x) { out[i] = x == 0 ? 0 : Matches::run(start[x - 1], start[x] - start[x - 1]); });
    } else {
      set.find_all(lo, hi, key, [&](i64 i, u32 x) {
        found += x != 0 ? 1 : 0;
        out[i] = static_cast<i64>(x) - 1;
      });
    }
    m.found += found;
  });
}

// Both sides in clusters by the hash of the key, each with its own table.
template <class K>
void match_clusters(const typename K::T* l, i64 nl, const typename K::T* r, i64 nr, Matches& m) {
  const int bits = cluster_bits(nr);
  const i64 clusters = i64{1} << bits;
  const auto left_key = [l](i64 i) { return K::ord(l[i]); };
  const auto right_key = [r](i64 j) { return K::ord(r[j]); };
  Clusters left, right;
  left.assign(nl, clusters, [&](i64 i) { return hash_cluster(left_key(i), bits); });
  right.assign(nr, clusters, [&](i64 j) { return hash_cluster(right_key(j), bits); });
  Buffer lk_buf = left.scatter<u64>(left_key), rk_buf = right.scatter<u64>(right_key);
  Buffer row_buf = right.scatter<u32>([](i64 j) { return j; });
  const u64* lk = as<u64>(lk_buf);
  u64* rk = as<u64>(rk_buf);
  const u32* row = as<u32>(row_buf);
  m.of_left = make<i64>(nl);

  // As if no key repeats: then the numbers of a cluster's keys are the places
  // of its rows. The first repeat calls it off.
  {
    Buffer found_buf = make<u32>(nl);  // 1 + right row, or 0
    u32* found = as<u32>(found_buf);
    std::atomic<bool> repeat{false};
    parallel_run(static_cast<int>(clusters), [&](int c) {
      if (repeat.load(std::memory_order_relaxed)) return;
      const i64 first = right.start[static_cast<size_t>(c)], size = right.size(c);
      thread_local KeySet set;
      set.reset(rk + first, size);
      for (i64 k = 0; k < size; ++k) {
        if (set.insert(rk[first + k]) != static_cast<u32>(k)) return repeat.store(true, std::memory_order_relaxed);
      }
      i64 hits = 0;
      for (i64 k = left.start[static_cast<size_t>(c)], hi = left.start[static_cast<size_t>(c) + 1]; k < hi; ++k) {
        const u32 x = set.find(lk[k]);
        found[k] = x == 0 ? 0 : row[first + x - 1] + 1;
        hits += x != 0 ? 1 : 0;
      }
      m.found += hits;
    });
    if (!repeat.load())
      return left.collect(static_cast<const u32*>(found), as<i64>(m.of_left),
                          [](i64, u32 x) { return static_cast<i64>(x) - 1; });
  }

  m.repeats = true;
  m.rows = make<u32>(nr);
  u32* rows = as<u32>(m.rows);
  Buffer run_buf = make<i64>(nl);
  i64* run = as<i64>(run_buf);
  parallel_run(static_cast<int>(clusters), [&](int c) {
    const i64 first = right.start[static_cast<size_t>(c)], size = right.size(c);
    thread_local KeySet set;
    set.reset(rk + first, size);
    std::vector<u32> id(static_cast<size_t>(size));
    for (size_t k = 0; k < id.size(); ++k) id[k] = set.insert(rk[first + static_cast<i64>(k)]);
    std::vector<i64> start(static_cast<size_t>(set.size()) + 2, 0);
    for (const u32 g : id) ++start[g + 2];
    for (size_t g = 2; g < start.size(); ++g) start[g] += start[g - 1];
    for (size_t k = 0; k < id.size(); ++k) rows[first + start[id[k] + 1]++] = row[first + static_cast<i64>(k)];
    for (i64 k = left.start[static_cast<size_t>(c)], hi = left.start[static_cast<size_t>(c) + 1]; k < hi; ++k) {
      const u32 x = set.find(lk[k]);
      run[k] = x == 0 ? 0 : Matches::run(first + start[x - 1], start[x] - start[x - 1]);
    }
  });
  left.collect(static_cast<const i64*>(run), as<i64>(m.of_left), [](i64, i64 x) { return x; });
}

template <class K>
i64 join_impl(const typename K::T* l, i64 nl, const typename K::T* r, i64 nr, bool left_outer, Buffer& left_idx,
              Buffer& right_idx) {
  constexpr i64 kOneTable = i64{1} << 16;
  const ClusterLimits& limits = cluster_limits();
  Matches m;
  bool dense = false;
  if constexpr (K::kInteger) {
    // The table must stay in cache.
    const i64 most = std::min(std::max<i64>(4 * nr, 1 << 16), limits.bytes / static_cast<i64>(sizeof(u32)));
    const DenseRange range = dense_range<K>(r, nr, most);
    dense = range.ok;
    if (dense) match_dense<K>(l, nl, r, nr, range, m);
  }
  if (!dense) {
    if (nr <= kOneTable && limits.bytes > 0) match_table<K>(l, nl, r, nr, m);
    else match_clusters<K>(l, nl, r, nr, m);
  }

  if (!m.repeats && (left_outer || m.found.load() == nl)) {
    left_idx = make<i64>(nl);  // every left row once, in order
    i64* li = as<i64>(left_idx);
    const bool past = nl * 8 >= kStreamBytes;
    const int parts = chunk_count(nl);
    const auto edge = [&](int t) { return t >= parts ? nl : (nl * t / parts) & ~i64{63}; };
    parallel_run(parts, [&](int t) {
      write_lines(li, edge(t), edge(t + 1), past, [](i64 i) { return i; });
      if (past) stream_fence();
    });
    right_idx = std::move(m.of_left);
    return nl;
  }
  const i64* of = as<i64>(m.of_left);
  const auto length = [&](i64 i) -> i64 {
    if (!m.repeats) return of[i] >= 0 ? 1 : 0;
    const i64 matched = static_cast<u32>(of[i]);
    return matched == 0 && left_outer ? 1 : matched;
  };
  const int chunks = chunk_count(nl);
  std::vector<i64> start(static_cast<size_t>(chunks) + 1, 0);
  run_chunks(chunks, nl, [&](int t, i64 lo, i64 hi) {
    i64 count = 0;
    for (i64 i = lo; i < hi; ++i) count += length(i);
    start[static_cast<size_t>(t) + 1] = count;
  });
  for (size_t t = 0; t + 1 < start.size(); ++t) start[t + 1] += start[t];
  const i64 total = start.back();
  left_idx = make<i64>(total);
  right_idx = make<i64>(total);
  i64 *li = as<i64>(left_idx), *ri = as<i64>(right_idx);
  const u32* rows = as<u32>(m.rows);
  run_chunks(chunks, nl, [&](int t, i64 lo, i64 hi) {
    i64 w = start[static_cast<size_t>(t)];
    for (i64 i = lo; i < hi; ++i) {
      if (!m.repeats) {
        if (of[i] < 0) continue;
        li[w] = i;
        ri[w++] = of[i];
        continue;
      }
      const u64 run = static_cast<u64>(of[i]);
      const u32* row = rows + (run >> 32);
      for (u32 k = 0, count = static_cast<u32>(run); k < count; ++k) {
        li[w] = i;
        ri[w++] = row[k];
      }
      if (static_cast<u32>(run) == 0 && left_outer) {
        li[w] = i;
        ri[w++] = -1;
      }
    }
  });
  return total;
}

}  // namespace

i64 join(KeyKind kind, const void* left, i64 nl, const void* right, i64 nr, bool left_outer, Buffer& left_idx,
         Buffer& right_idx) {
  if (nl <= 0 || nr <= 0) throw Error("join: empty side");
  if (std::max(nl, nr) >= std::numeric_limits<u32>::max()) throw Error("join: too many rows");
  // Missing keys join each other, so NaT is an ordinary integer here.
  if (kind == KeyKind::F64)
    return join_impl<KeyF64>(static_cast<const double*>(left), nl, static_cast<const double*>(right), nr, left_outer,
                             left_idx, right_idx);
  return join_impl<KeyI64>(static_cast<const i64*>(left), nl, static_cast<const i64*>(right), nr, left_outer, left_idx,
                           right_idx);
}

// ---------------------------------------------------------------------------
// Join ordered by key
// ---------------------------------------------------------------------------
namespace {

// Many-to-one: each right group holds at most one row. The output is then the
// left rows by group, in row order inside a group, with the right-only groups
// in place: one count pass and one scatter that writes both indexers. False
// (nothing written) when a right group repeats or labels are too many.
bool join_codes_to_one(const i64* left, i64 nl, const i64* right, i64 nr, i64 ngroups, bool keep_left,
                       bool keep_right, Buffer& left_idx, Buffer& right_idx, i64& total) {
  const int chunks = chunk_count(nl);
  if (ngroups <= 0 || (chunks > 1 && ngroups > std::min<i64>(nl / (4 * chunks), 16384))) return false;
  const size_t groups = static_cast<size_t>(ngroups);
  std::vector<i64> match(groups, -1);
  for (i64 j = 0; j < nr; ++j) {
    if (right[j] < 0) continue;
    i64& m = match[static_cast<size_t>(right[j])];
    if (m >= 0) return false;
    m = j;
  }
  std::vector<i64> pos(static_cast<size_t>(chunks) * groups, 0);
  run_chunks(chunks, nl, [&](int t, i64 lo, i64 hi) {
    i64* count = pos.data() + static_cast<size_t>(t) * groups;
    for (i64 i = lo; i < hi; ++i)
      if (left[i] >= 0) ++count[static_cast<size_t>(left[i])];
  });
  // Each chunk's write position per group; a group whose left rows are dropped gets none.
  std::vector<std::uint8_t> emit(groups, 0);
  std::vector<i64> alone;  // output row of each right-only group
  i64 w = 0;
  for (size_t g = 0; g < groups; ++g) {
    i64 rows = 0;
    for (int t = 0; t < chunks; ++t) rows += pos[static_cast<size_t>(t) * groups + g];
    const bool has_right = match[g] >= 0;
    if (rows > 0 && (has_right || keep_left)) {
      emit[g] = 1;
      for (int t = 0; t < chunks; ++t) {
        i64& p = pos[static_cast<size_t>(t) * groups + g];
        const i64 c = p;
        p = w;
        w += c;
      }
    } else if (rows == 0 && has_right && keep_right) {
      alone.push_back(static_cast<i64>(g));
      alone.push_back(w++);
    }
  }
  total = w;
  left_idx = make<i64>(total);
  right_idx = make<i64>(total);
  i64 *li = as<i64>(left_idx), *ri = as<i64>(right_idx);
  run_chunks(chunks, nl, [&](int t, i64 lo, i64 hi) {
    i64* at = pos.data() + static_cast<size_t>(t) * groups;
    for (i64 i = lo; i < hi; ++i) {
      const i64 g = left[i];
      if (g < 0 || !emit[static_cast<size_t>(g)]) continue;
      const i64 p = at[g]++;
      li[p] = i;
      ri[p] = match[static_cast<size_t>(g)];
    }
  });
  for (size_t k = 0; k < alone.size(); k += 2) {
    li[alone[k + 1]] = -1;
    ri[alone[k + 1]] = match[static_cast<size_t>(alone[k])];
  }
  return true;
}

}  // namespace

i64 join_codes(const i64* left, i64 nl, const i64* right, i64 nr, i64 ngroups, bool keep_left, bool keep_right,
               Buffer& left_idx, Buffer& right_idx) {
  if (i64 total = 0; join_codes_to_one(left, nl, right, nr, ngroups, keep_left, keep_right, left_idx, right_idx, total))
    return total;
  const auto all = [](i64) { return true; };
  const auto row = [](i64 i) { return i; };
  Buffer lo_buf, lr_buf, ro_buf, rr_buf;
  bucket_by_label<i64>(left, nl, ngroups, all, row, lo_buf, lr_buf);
  bucket_by_label<i64>(right, nr, ngroups, all, row, ro_buf, rr_buf);
  const i64 *lo = as<i64>(lo_buf), *lr = as<i64>(lr_buf), *ro = as<i64>(ro_buf), *rr = as<i64>(rr_buf);
  const auto size = [&](i64 g) {
    const i64 l = lo[g + 1] - lo[g], r = ro[g + 1] - ro[g];
    if (l > 0 && r > 0) return l * r;
    return (keep_left ? l : 0) + (keep_right ? r : 0);
  };
  const int chunks = chunk_count(std::max(ngroups, nl + nr));
  std::vector<i64> start(static_cast<size_t>(chunks) + 1, 0);
  run_chunks(chunks, ngroups, [&](int t, i64 g0, i64 g1) {
    i64 s = 0;
    for (i64 g = g0; g < g1; ++g) s += size(g);
    start[static_cast<size_t>(t) + 1] = s;
  });
  for (size_t t = 0; t + 1 < start.size(); ++t) start[t + 1] += start[t];
  const i64 total = start.back();
  left_idx = make<i64>(total);
  right_idx = make<i64>(total);
  i64 *li = as<i64>(left_idx), *ri = as<i64>(right_idx);
  run_chunks(chunks, ngroups, [&](int t, i64 g0, i64 g1) {
    i64 w = start[static_cast<size_t>(t)];
    for (i64 g = g0; g < g1; ++g) {
      const bool has_left = lo[g] < lo[g + 1], has_right = ro[g] < ro[g + 1];
      if (has_left && !has_right && !keep_left) continue;
      if (!has_left && has_right && !keep_right) continue;
      if (has_left && has_right) {
        for (i64 a = lo[g]; a < lo[g + 1]; ++a) {
          for (i64 b = ro[g]; b < ro[g + 1]; ++b, ++w) {
            li[w] = lr[a];
            ri[w] = rr[b];
          }
        }
        continue;
      }
      for (i64 a = lo[g]; a < lo[g + 1]; ++a, ++w) {
        li[w] = lr[a];
        ri[w] = -1;
      }
      for (i64 b = ro[g]; b < ro[g + 1]; ++b, ++w) {
        li[w] = -1;
        ri[w] = rr[b];
      }
    }
  });
  return total;
}

}  // namespace turbopan::algo
