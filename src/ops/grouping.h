// Rows grouped by key or by label. Internal.
#pragma once

#include <memory>

#include "sorting.h"

namespace turbopan::algo::detail {

// Numbers distinct keys by first appearance. They live in an array of the
// caller, in order of their numbers, so a slot only holds the number.
class KeySet {
 public:
  static constexpr std::uint32_t kNone = 0;

  // Starts over with room at `keys` for every key to come, about `expected`.
  // The array may be the one the keys are read from, front to back.
  void reset(u64* keys, i64 expected) {
    slots_.assign(std::bit_ceil(static_cast<size_t>(std::clamp<i64>(2 * expected, 64, 16384))), kNone);
    mask_ = slots_.size() - 1;
    keys_ = keys;
    size_ = 0;
  }
  std::uint32_t size() const { return size_; }

  std::uint32_t insert(u64 key) {
    const std::uint32_t* slots = slots_.data();
    u64 s = mix(key) & mask_;
    for (std::uint32_t x = slots[s]; x != kNone; x = slots[s]) {
      if (keys_[x - 1] == key) return x - 1;
      s = (s + 1) & mask_;
    }
    keys_[size_] = key;
    slots_[s] = ++size_;
    if (size_ * size_t{2} > slots_.size()) grow();
    return size_ - 1;
  }

  // 1 + the number of the key, or kNone.
  std::uint32_t find(u64 key) const { return find_from(key, mix(key) & mask_); }

  // out(i, 1 + the number of key(i), or kNone) for the rows [lo, hi). Slots
  // are fetched a batch ahead, so that their misses overlap.
  template <class Key, class Out>
  void find_all(i64 lo, i64 hi, Key&& key, Out&& out) const {
    constexpr i64 kBatch = 32;
    u64 k[kBatch], s[kBatch];
    for (i64 i = lo; i < hi; i += kBatch) {
      const i64 m = std::min(kBatch, hi - i);
      for (i64 j = 0; j < m; ++j) {
        k[j] = key(i + j);
        s[j] = mix(k[j]) & mask_;
        TURBOPAN_PREFETCH(slots_.data() + s[j]);
      }
      for (i64 j = 0; j < m; ++j) out(i + j, find_from(k[j], s[j]));
    }
  }

 private:
  std::uint32_t find_from(u64 key, u64 s) const {
    const std::uint32_t* slots = slots_.data();
    for (;; s = (s + 1) & mask_) {
      const std::uint32_t x = slots[s];
      if (x == kNone || keys_[x - 1] == key) return x;
    }
  }

  void grow() {
    slots_.assign(slots_.size() * 4, kNone);
    mask_ = slots_.size() - 1;
    for (std::uint32_t id = 0; id < size_; ++id) {
      u64 s = mix(keys_[id]) & mask_;
      while (slots_[s] != kNone) s = (s + 1) & mask_;
      slots_[s] = id + 1;
    }
  }

  std::vector<std::uint32_t> slots_;  // 1 + the number of the key
  u64 mask_ = 0;
  u64* keys_ = nullptr;
  std::uint32_t size_ = 0;
};

// The cluster of a key: the top `bits` bits of its hash.
inline u64 hash_cluster(u64 key, int bits) { return bits == 0 ? 0 : mix(key) >> (64 - bits); }

// The groups of rows with equal keys, found cluster by cluster: equal keys
// share a cluster, and the table of a cluster fits in cache.
class KeyGroups {
 public:
  Clusters rows;          // the last cluster takes the rows without a key
  Buffer keys;            // u64: those of the groups in cluster c begin at rows.start[c]
  Buffer ids;             // u32 per stream position: the number of its group in the cluster
  std::vector<i64> base;  // groups in the clusters before
  i64 groups = 0;

  i64 clusters() const { return rows.count - 1; }
  i64 size(i64 c) const { return base[static_cast<size_t>(c) + 1] - base[static_cast<size_t>(c)]; }
  const u64* keys_of(i64 c) const {
    return static_cast<const u64*>(keys.data()) + rows.start[static_cast<size_t>(c)];
  }

  // key(i) is the key of row i, cluster(i) its cluster; `clusters` is that of
  // a row without a key. Groups are numbered by first appearance inside their
  // cluster.
  template <class Key, class Cluster>
  void build(i64 n, i64 clusters, Key&& key, Cluster&& cluster) {
    rows.assign(n, clusters + 1, cluster);
    number(clusters, key, false);
  }

  // The same with clusters in key order, and groups numbered in that order.
  template <class Key, class Missing>
  void build_sorted(i64 n, Key&& key, Missing&& missing) {
    const Splitters splitters(n, cluster_bits(n), key);
    const i64 clusters = splitters.buckets();
    rows.assign_ranges(n, clusters + 1, [&](i64 lo, i64 hi, Clusters::Part* part) {
      splitters.classify(lo, hi, part, key, [&](i64 i, size_t bucket) {
        return missing(i) ? static_cast<size_t>(clusters) : bucket;
      });
    });
    number(clusters, key, true);
  }

  // codes[i] = the number of row i's group, counting through the clusters; -1
  // without a key.
  void write_codes(i64* codes) const {
    std::vector<i64> from = base;
    from.back() = -1;
    rows.collect(static_cast<const std::uint32_t*>(ids.data()), codes,
                 [b = from.data()](i64 c, std::uint32_t id) { return b[c] + static_cast<i64>(id); });
  }

  // Numbers the groups by first appearance over all rows, unless they were
  // sorted: codes[i] is the number of row i's group, -1 without a key.
  // first(g, i, key, place) is told the first row of each group, and its place
  // among the groups counted through the clusters. codes may be null.
  template <class First>
  void write_codes_by_row(i64* codes, First&& first) const {
    // A chunk's own new groups come after those of the chunks before it.
    const i64 m = clusters();
    std::vector<i64> next(static_cast<size_t>(rows.chunks) + 1, 0);
    for (int t = 0; t < rows.chunks; ++t) {
      i64 found = 0;
      for (i64 c = 0; c < m; ++c) found += known(t + 1, c) - known(t, c);
      next[static_cast<size_t>(t) + 1] = next[static_cast<size_t>(t)] + found;
    }
    Buffer rank_buf = make<std::uint32_t>(groups + 1);
    auto* rank = as<std::uint32_t>(rank_buf);
    rank[groups] = kNoCode;
    const auto* id = static_cast<const std::uint32_t*>(ids.data());
    const u64* k = static_cast<const u64*>(keys.data());
    parallel_run(rows.chunks, [&](int t) {
      // Inside a cluster numbers count up, so a new group shows by its number.
      std::vector<i64> seen(static_cast<size_t>(m) + 1, -1);
      for (i64 c = 0; c < m; ++c) seen[static_cast<size_t>(c)] = known(t, c);
      i64 g = next[static_cast<size_t>(t)];
      rows.walk(t, [&](i64 i, i64 c, i64 at) {
        const auto x = static_cast<i64>(id[at]);
        if (x != seen[static_cast<size_t>(c)]) return;
        ++seen[static_cast<size_t>(c)];
        rank[base[static_cast<size_t>(c)] + x] = static_cast<std::uint32_t>(g);
        first(g++, i, k[rows.start[static_cast<size_t>(c)] + x], base[static_cast<size_t>(c)] + x);
      });
    });
    if (!codes) return;
    rows.collect(id, codes, [rank, b = base.data()](i64 c, std::uint32_t x) {
      const std::uint32_t r = rank[b[c] + static_cast<i64>(x)];
      return r == kNoCode ? i64{-1} : static_cast<i64>(r);
    });
  }

 private:
  static constexpr std::uint32_t kNoCode = ~std::uint32_t{0};

  template <class Key>
  void number(i64 clusters, Key&& key, bool sort) {
    const i64 n = rows.n;
    keys = rows.scatter<u64>(key);
    ids = make<std::uint32_t>(n);
    u64* k = as<u64>(keys);
    auto* id = as<std::uint32_t>(ids);
    std::fill(id + rows.start[static_cast<size_t>(clusters)], id + n, 0u);
    known_.assign(static_cast<size_t>((rows.chunks + 1) * clusters), 0);
    parallel_run(static_cast<int>(clusters), [&](int c) {
      const i64 lo = rows.start[static_cast<size_t>(c)];
      thread_local KeySet set;
      set.reset(k + lo, rows.size(c));
      i64 i = lo;
      for (int t = 0; t < rows.chunks; ++t) {
        known_[static_cast<size_t>(t * clusters + c)] = set.size();
        for (const i64 end = rows.begin(t + 1, c); i < end; ++i) id[i] = set.insert(k[i]);
      }
      known_[static_cast<size_t>(rows.chunks * clusters + c)] = set.size();
      if (sort) sort_groups(k + lo, set.size(), id + lo, rows.size(c));
    });
    base.assign(static_cast<size_t>(clusters) + 1, 0);
    for (i64 c = 0; c < clusters; ++c)
      base[static_cast<size_t>(c) + 1] =
          base[static_cast<size_t>(c)] + known_[static_cast<size_t>(rows.chunks * clusters + c)];
    groups = base.back();
  }

  // Groups of cluster c among the rows of the chunks before t.
  i64 known(int t, i64 c) const { return known_[static_cast<size_t>(t * clusters() + c)]; }

  // Renumbers the m groups of a cluster in key order.
  static void sort_groups(u64* keys, i64 m, std::uint32_t* ids, i64 n) {
    if (m < 2) return;
    thread_local std::vector<std::uint32_t> kept;
    if (kept.size() < static_cast<size_t>(m)) kept.resize(static_cast<size_t>(m));
    std::uint32_t* rank = kept.data();
    PairScratch scratch(m);
    for (i64 g = 0; g < m; ++g) scratch.a[g] = Pair{keys[g], g};
    const Pair* p = sort_bucket(scratch.a, scratch.b, m);
    for (i64 r = 0; r < m; ++r) {
      keys[r] = p[r].key;
      rank[p[r].idx] = static_cast<std::uint32_t>(r);
    }
    for (i64 i = 0; i < n; ++i) ids[i] = rank[ids[i]];
  }

  std::vector<std::uint32_t> known_;
};

// Value range of an integer column when it is small enough (< limit) to index
// a table directly.
struct DenseRange {
  bool ok = false;
  i64 min = 0;
  i64 size = 0;
};

template <class K>
DenseRange dense_range(const i64* v, i64 n, i64 limit) {
  // A sample settles most columns that are not dense.
  i64 low = std::numeric_limits<i64>::max(), high = std::numeric_limits<i64>::min();
  for (i64 i = 0, step = n / 256 + 1; i < n; i += step) {
    if (K::missing(v[i])) continue;
    low = std::min(low, v[i]);
    high = std::max(high, v[i]);
  }
  if (low <= high && static_cast<u64>(high) - static_cast<u64>(low) >= static_cast<u64>(limit)) return {};
  const int chunks = chunk_count(n);
  std::vector<i64> mins(static_cast<size_t>(chunks)), maxs(static_cast<size_t>(chunks));
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    i64 mn = std::numeric_limits<i64>::max(), mx = std::numeric_limits<i64>::min();
    for (i64 i = lo; i < hi; ++i) {
      if (K::missing(v[i])) continue;
      mn = std::min(mn, v[i]);
      mx = std::max(mx, v[i]);
    }
    mins[static_cast<size_t>(t)] = mn;
    maxs[static_cast<size_t>(t)] = mx;
  });
  const i64 mn = *std::min_element(mins.begin(), mins.end());
  const i64 mx = *std::max_element(maxs.begin(), maxs.end());
  if (mn > mx) return {};  // nothing but missing values
  const u64 span = static_cast<u64>(mx) - static_cast<u64>(mn);
  if (span >= static_cast<u64>(limit)) return {};
  return {true, mn, static_cast<i64>(span) + 1};
}

// Distinct keys, at most `most`, with the first row of each.
struct FirstRows {
  Buffer kept_keys, kept_first;  // unwritten: only what is used is touched
  u64* keys;
  i64* first;
  KeySet set;

  explicit FirstRows(i64 most) : kept_keys(make<u64>(most)), kept_first(make<i64>(most)), keys(as<u64>(kept_keys)), first(as<i64>(kept_first)) {
    set.reset(keys, 512);
  }
  std::uint32_t insert(u64 key, i64 row) {
    const std::uint32_t before = set.size(), id = set.insert(key);
    if (id == before) first[id] = row;
    return id;
  }
};

// The groups of rows with few distinct keys: one small table per chunk of the
// rows, merged in row order, so the rows are read once.
struct FewGroups {
  static constexpr std::uint16_t kMissing = 0xFFFF;
  static constexpr i64 kMost = 8192;  // groups in a chunk

  int chunks = 1;
  i64 n = 0;
  std::unique_ptr<FirstRows> all;           // by first appearance
  std::vector<std::vector<i64>> number_of;  // per chunk: the group of each of its numbers

  // Edges fall on 64-row steps, so that a result per row can be streamed.
  i64 edge(int t) const { return t >= chunks ? n : (n * t / chunks) & ~i64{63}; }
  i64 groups() const { return all->set.size(); }

  // visit(t, i, id): row i, in chunk t, has the chunk's key number id, or
  // kMissing. False, after some of the visits, when there are too many keys.
  template <class K, class Visit>
  bool find(const typename K::T* v, i64 rows, Visit&& visit) {
    constexpr i64 kSample = 4096, kStep = 4096;
    if (rows < 16 * kSample) return false;
    {
      FirstRows seen(kSample);
      for (i64 i = 0; i < kSample; ++i) {
        const typename K::T x = v[rows / kSample * i];
        if (!K::missing(x)) seen.insert(K::ord(x), i);
      }
      if (seen.set.size() > 2600) return false;  // expected from 4096 groups
    }
    n = rows;
    chunks = chunk_count(n);
    std::vector<std::unique_ptr<FirstRows>> parts;
    for (int t = 0; t < chunks; ++t) parts.push_back(std::make_unique<FirstRows>(kMost + kStep));
    std::atomic<bool> too_many{false};
    parallel_run(chunks, [&](int t) {
      FirstRows* part = parts[static_cast<size_t>(t)].get();
      const i64 hi = edge(t + 1);
      for (i64 lo = edge(t); lo < hi; lo += kStep) {
        if (too_many.load(std::memory_order_relaxed)) return;
        for (i64 i = lo, end = std::min(hi, lo + kStep); i < end; ++i)
          visit(t, i, K::missing(v[i]) ? kMissing : static_cast<std::uint16_t>(part->insert(K::ord(v[i]), i)));
        if (part->set.size() > kMost) too_many.store(true, std::memory_order_relaxed);
      }
    });
    if (too_many.load()) return false;
    i64 most = 0;
    for (const auto& part : parts) most += part->set.size();
    all = std::make_unique<FirstRows>(std::max<i64>(most, 1));
    number_of.resize(static_cast<size_t>(chunks));
    for (size_t t = 0; t < number_of.size(); ++t) {
      for (std::uint32_t id = 0; id < parts[t]->set.size(); ++id)
        number_of[t].push_back(all->insert(parts[t]->keys[id], parts[t]->first[id]));
    }
    return true;
  }

  // codes[i] = number_of for the chunk's key number local[i], -1 for a missing key.
  void write_codes(const std::uint16_t* local, i64* codes) const {
    const bool past = n * 8 >= kStreamBytes && line_aligned(codes);
    parallel_run(chunks, [&](int t) {
      const i64* number = number_of[static_cast<size_t>(t)].data();
      write_lines(codes, edge(t), edge(t + 1), past, [&](i64 i) { return local[i] == kMissing ? i64{-1} : number[local[i]]; });
      if (past) stream_fence();
    });
  }
};

// Writes a group number per row and the first row of each group when there
// are few distinct keys. Returns -1 when there are too many.
template <class K>
i64 group_rows_few(const typename K::T* v, i64 n, bool sort, i64* codes, Buffer& first_rows) {
  Buffer local_buf = make<std::uint16_t>(n);
  auto* local = as<std::uint16_t>(local_buf);
  FewGroups found;
  if (!found.find<K>(v, n, [local](int, i64 i, std::uint16_t id) { local[i] = id; })) return -1;
  const i64 groups = found.groups();
  first_rows = make<i64>(groups);
  i64* first = as<i64>(first_rows);
  if (sort) {
    PairScratch scratch(groups);
    std::vector<i64> rank(static_cast<size_t>(groups));
    for (i64 g = 0; g < groups; ++g) scratch.a[g] = Pair{found.all->keys[static_cast<size_t>(g)], g};
    const Pair* p = sort_bucket(scratch.a, scratch.b, groups);
    for (i64 r = 0; r < groups; ++r) {
      rank[static_cast<size_t>(p[r].idx)] = r;
      first[r] = found.all->first[static_cast<size_t>(p[r].idx)];
    }
    for (auto& numbers : found.number_of)
      for (i64& g : numbers) g = rank[static_cast<size_t>(g)];
  } else {
    std::copy_n(found.all->first, groups, first);
  }
  found.write_codes(local, codes);
  return groups;
}

// Writes a group number per row, by first appearance (-1 for missing keys),
// and the first row of each group.
template <class K>
i64 group_rows(const typename K::T* v, i64 n, i64* codes, Buffer& first_rows) {
  if (n == 0) return 0;
  const i64 few = group_rows_few<K>(v, n, false, codes, first_rows);
  if (few >= 0) return few;
  const int bits = cluster_bits(n);
  const i64 clusters = i64{1} << bits;
  KeyGroups groups;
  groups.build(n, clusters, [v](i64 i) { return K::ord(v[i]); }, [&](i64 i) {
    return K::missing(v[i]) ? static_cast<u64>(clusters) : hash_cluster(K::ord(v[i]), bits);
  });
  first_rows = make<i64>(groups.groups);
  groups.write_codes_by_row(codes, [first = as<i64>(first_rows)](i64 g, i64 i, u64, i64) { first[g] = i; });
  return groups.groups;
}

// Moves payload(i) of every row into per-label runs: label g owns
// items[offset[g], offset[g + 1]), in row order. Negative labels are dropped,
// as are rows for which keep(i) is false.
template <class V, class Keep, class Payload>
void bucket_by_label(const i64* labels, i64 n, i64 ngroups, Keep&& keep, Payload&& payload, Buffer& offset,
                     Buffer& items) {
  offset = make<i64>(ngroups + 1);
  items = make<V>(n);
  i64* off = as<i64>(offset);
  V* out = as<V>(items);
  const int chunks = chunk_count(n);
  // One scatter pass while each thread's write positions fit in L2 (measured
  // faster than two passes up to 16 Ki labels at 1 M rows).
  if (chunks == 1 || ngroups <= std::min<i64>(n / (4 * chunks), 16384)) {
    std::vector<i64> pos(static_cast<size_t>(chunks * ngroups), 0);
    run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
      std::vector<i64> count(static_cast<size_t>(ngroups), 0);
      for (i64 i = lo; i < hi; ++i)
        if (labels[i] >= 0 && keep(i)) ++count[static_cast<size_t>(labels[i])];
      std::copy(count.begin(), count.end(), pos.begin() + t * ngroups);
    });
    const std::vector<i64> start = scatter_positions(pos, chunks, ngroups);
    std::copy(start.begin(), start.end(), off);
    run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
      std::vector<i64> w(pos.begin() + t * ngroups, pos.begin() + (t + 1) * ngroups);
      for (i64 i = lo; i < hi; ++i)
        if (labels[i] >= 0 && keep(i)) out[w[static_cast<size_t>(labels[i])]++] = payload(i);
    });
    return;
  }

  // Many labels: first by label range, then by label inside each range.
  struct Row {
    i64 label, row;
  };
  int shift = 0;
  while ((ngroups >> shift) > 256) ++shift;
  const i64 np = ((ngroups - 1) >> shift) + 1;
  std::vector<i64> pos(static_cast<size_t>(chunks * np), 0);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    std::vector<i64> count(static_cast<size_t>(np), 0);
    for (i64 i = lo; i < hi; ++i)
      if (labels[i] >= 0 && keep(i)) ++count[static_cast<size_t>(labels[i] >> shift)];
    std::copy(count.begin(), count.end(), pos.begin() + t * np);
  });
  const std::vector<i64> start = scatter_positions(pos, chunks, np);
  Buffer row_buf = make<Row>(n);
  Row* rows = as<Row>(row_buf);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    Scatter<Row> w(rows, pos.data() + t * np, np, should_stream(n));
    for (i64 i = lo; i < hi; ++i)
      if (labels[i] >= 0 && keep(i)) w.put(static_cast<size_t>(labels[i] >> shift), Row{labels[i], i});
    w.finish();
  });
  off[ngroups] = start.back();
  parallel_run(static_cast<int>(np), [&](int p) {
    const i64 g0 = static_cast<i64>(p) << shift;
    const i64 g1 = std::min(ngroups, g0 + (i64{1} << shift));
    const i64 lo = start[static_cast<size_t>(p)], hi = start[static_cast<size_t>(p) + 1];
    std::vector<i64> w(static_cast<size_t>(g1 - g0), 0);
    for (i64 i = lo; i < hi; ++i) ++w[static_cast<size_t>(rows[i].label - g0)];
    i64 sum = lo;
    for (i64 g = g0; g < g1; ++g) {
      off[g] = sum;
      sum += std::exchange(w[static_cast<size_t>(g - g0)], sum);
    }
    for (i64 i = lo; i < hi; ++i) out[w[static_cast<size_t>(rows[i].label - g0)]++] = payload(rows[i].row);
  });
}

}  // namespace turbopan::algo::detail
