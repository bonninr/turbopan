// Distinct values: their numbers row by row, and how often each occurs.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <vector>

#include "grouping.h"

namespace turbopan::algo {

using namespace detail;

namespace {

// Integers inside a small range: tables with an item for every value of it.
template <class K>
i64 factorize_dense(const i64* v, i64 n, bool sort, const DenseRange& range, i64* codes, Buffer& uniques) {
  using u32 = std::uint32_t;
  constexpr u32 kNever = ~u32{0};
  const int chunks = chunk_count(n), parts = chunk_count(range.size, 1 << 14);
  Buffer number_buf = make<u32>(range.size);
  u32* number = as<u32>(number_buf);  // of every value: first a mark or its first row
  run_chunks(parts, range.size, [&](int, i64 lo, i64 hi) { std::fill(number + lo, number + hi, kNever); });
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      if (K::missing(v[i])) continue;
      std::atomic_ref<u32> x(number[v[i] - range.min]);
      const u32 row = sort ? 0 : static_cast<u32>(i);
      for (u32 now = x.load(std::memory_order_relaxed); row < now;)
        if (x.compare_exchange_weak(now, row, std::memory_order_relaxed)) break;
    }
  });
  i64 groups = 0;
  if (sort) {
    std::vector<i64> before(static_cast<size_t>(parts) + 1, 0);
    run_chunks(parts, range.size, [&](int t, i64 lo, i64 hi) {
      before[static_cast<size_t>(t) + 1] = std::count_if(number + lo, number + hi, [](u32 x) { return x != kNever; });
    });
    for (size_t t = 0; t + 1 < before.size(); ++t) before[t + 1] += before[t];
    groups = before.back();
    uniques = make<i64>(groups);
    run_chunks(parts, range.size, [&, u = as<i64>(uniques)](int t, i64 lo, i64 hi) {
      i64 g = before[static_cast<size_t>(t)];
      for (i64 k = lo; k < hi; ++k) {
        if (number[k] == kNever) continue;
        number[k] = static_cast<u32>(g);
        u[g++] = range.min + k;
      }
    });
  } else {
    // A bit for every row that is the first of its value: counting the bits
    // before it gives the value's number.
    const i64 words = n / 64 + 1;
    std::vector<u64> bits(static_cast<size_t>(words), 0);
    std::vector<u32> before(static_cast<size_t>(words), 0);
    run_chunks(parts, range.size, [&](int, i64 lo, i64 hi) {
      for (i64 k = lo; k < hi; ++k) {
        if (number[k] != kNever)
          std::atomic_ref<u64>(bits[number[k] / 64]).fetch_or(u64{1} << (number[k] % 64), std::memory_order_relaxed);
      }
    });
    for (size_t w = 0; w < bits.size(); ++w) {
      before[w] = static_cast<u32>(groups);
      groups += std::popcount(bits[w]);
    }
    uniques = make<i64>(groups);
    run_chunks(parts, range.size, [&, u = as<i64>(uniques)](int, i64 lo, i64 hi) {
      for (i64 k = lo; k < hi; ++k) {
        const u32 row = number[k];
        if (row == kNever) continue;
        number[k] = before[row / 64] + static_cast<u32>(std::popcount(bits[row / 64] & ((u64{1} << (row % 64)) - 1)));
        u[number[k]] = range.min + k;
      }
    });
  }
  const bool past = n * 8 >= kStreamBytes && line_aligned(codes);
  const auto edge = [&](int t) { return t >= chunks ? n : (n * t / chunks) & ~i64{63}; };
  parallel_run(chunks, [&](int t) {
    write_lines(codes, edge(t), edge(t + 1), past,
                [&](i64 i) { return K::missing(v[i]) ? i64{-1} : static_cast<i64>(number[v[i] - range.min]); });
    if (past) stream_fence();
  });
  return groups;
}

// The value of a group's key. A zero has the sign of the group's first one,
// which `row` finds.
template <class K, class Row>
typename K::T value_of(u64 key, const typename K::T* v, Row&& row) {
  const typename K::T x = K::unord(key);
  if constexpr (!K::kInteger) {
    if (x == 0) return v[row()];
  }
  return x;
}

template <class K>
i64 factorize_impl(const typename K::T* v, i64 n, bool sort, i64* codes, Buffer& uniques) {
  using T = typename K::T;
  if (n == 0) return 0;
  Buffer first_rows;
  const i64 few = group_rows_few<K>(v, n, sort, codes, first_rows);
  if (few >= 0) {
    uniques = make<T>(few);
    for (i64 g = 0; g < few; ++g) as<T>(uniques)[g] = v[as<i64>(first_rows)[g]];
    return few;
  }
  if constexpr (K::kInteger) {
    // The tables must stay in cache.
    const DenseRange range = dense_range<K>(v, n, std::min(std::max<i64>(2 * n, 1 << 16), cluster_limits().bytes / 4));
    if (range.ok) return factorize_dense<K>(v, n, sort, range, codes, uniques);
  }
  const auto key = [v](i64 i) { return K::ord(v[i]); };
  KeyGroups groups;
  if (!sort) {
    const int bits = cluster_bits(n);
    const i64 clusters = i64{1} << bits;
    groups.build(n, clusters, key, [&](i64 i) {
      return K::missing(v[i]) ? static_cast<u64>(clusters) : hash_cluster(K::ord(v[i]), bits);
    });
    uniques = make<T>(groups.groups);
    groups.write_codes_by_row(codes, [&, u = as<T>(uniques)](i64 g, i64 i, u64 k, i64) {
      u[g] = value_of<K>(k, v, [i] { return i; });
    });
    return groups.groups;
  }
  // Clusters in key order leave no groups to sort across them.
  groups.build_sorted(n, key, [v](i64 i) { return K::missing(v[i]); });
  uniques = make<T>(groups.groups);
  parallel_run(static_cast<int>(groups.clusters()), [&](int c) {
    const u64* k = groups.keys_of(c);
    T* u = as<T>(uniques) + groups.base[static_cast<size_t>(c)];
    for (i64 g = 0, m = groups.size(c); g < m; ++g)
      u[g] = value_of<K>(k[g], v, [&] { return std::find(v, v + n, typename K::T{0}) - v; });
  });
  groups.write_codes(codes);
  return groups.groups;
}

// Puts groups in the order of their counts; equal counts keep their order.
void order_by_count(i64 groups, bool descending, Buffer& uniques, Buffer& counts) {
  const i64* count = as<i64>(counts);
  const u64* value = as<u64>(uniques);
  const auto [least, most] = std::minmax_element(count, count + groups);
  if (*most - *least < Clusters::kMax) {
    Clusters rows;  // one for each count
    rows.assign(groups, *most - *least + 1, [&, low = *least, high = *most](i64 g) {
      return descending ? high - count[g] : count[g] - low;
    });
    Buffer values = rows.scatter<u64>([value](i64 g) { return value[g]; });
    Buffer sorted = rows.scatter<i64>([count](i64 g) { return count[g]; });
    uniques = std::move(values);
    counts = std::move(sorted);
    return;
  }
  Buffer order = make<i64>(groups), sorted = make<i64>(groups), values = make<u64>(groups);
  argsort(KeyKind::I64, count, groups, !descending, true, as<i64>(order), sorted.data());
  take(value, 8, 1, groups, as<i64>(order), groups, false, nullptr, values.data());
  uniques = std::move(values);
  counts = std::move(sorted);
}

template <class K>
i64 count_impl(const typename K::T* v, i64 n, Buffer& uniques, Buffer& counts, i64& missing) {
  using T = typename K::T;
  FewGroups found;
  std::vector<std::vector<i64>> tables(static_cast<size_t>(chunk_count(n)));
  for (auto& table : tables) table.resize(size_t{1} << 16);
  if (found.find<K>(v, n, [&](int t, i64, std::uint16_t id) { ++tables[static_cast<size_t>(t)][id]; })) {
    const i64 groups = found.groups();
    uniques = make<T>(groups);
    counts = make<i64>(groups);
    i64* total = as<i64>(counts);
    std::fill(total, total + groups, i64{0});
    for (i64 g = 0; g < groups; ++g) as<T>(uniques)[g] = v[found.all->first[static_cast<size_t>(g)]];
    for (size_t t = 0; t < found.number_of.size(); ++t) {
      for (size_t id = 0; id < found.number_of[t].size(); ++id) total[found.number_of[t][id]] += tables[t][id];
      missing += tables[t][FewGroups::kMissing];
    }
    return groups;
  }
  const int bits = cluster_bits(n);
  const i64 clusters = i64{1} << bits;
  KeyGroups groups;
  groups.build(n, clusters, [v](i64 i) { return K::ord(v[i]); }, [&](i64 i) {
    return K::missing(v[i]) ? static_cast<u64>(clusters) : hash_cluster(K::ord(v[i]), bits);
  });
  missing = groups.rows.size(clusters);
  Buffer in_place = make<i64>(groups.groups);  // counts, groups counted through the clusters
  i64* count = as<i64>(in_place);
  const auto* id = static_cast<const std::uint32_t*>(groups.ids.data());
  parallel_run(static_cast<int>(clusters), [&](int c) {
    i64* mine = count + groups.base[static_cast<size_t>(c)];
    std::fill(mine, mine + groups.size(c), i64{0});
    for (i64 k = groups.rows.start[static_cast<size_t>(c)], hi = k + groups.rows.size(c); k < hi; ++k) ++mine[id[k]];
  });
  uniques = make<T>(groups.groups);
  counts = make<i64>(groups.groups);
  groups.write_codes_by_row(nullptr, [&, u = as<T>(uniques), total = as<i64>(counts)](i64 g, i64 i, u64 k, i64 place) {
    u[g] = value_of<K>(k, v, [i] { return i; });
    total[g] = count[place];
  });
  return groups.groups;
}

}  // namespace

namespace {

// Marks seen[x] for every x of v; false once a value is outside [0, 65536).
constexpr i64 kLabelLimit = i64{1} << 16;

bool mark_labels(const i64* v, i64 n, std::vector<std::uint8_t>& table) {
  constexpr i64 kStep = 4096;
  if (n <= 0) return true;
  // The first rows decide for most columns that are not labels.
  u64 any = 0;
  for (i64 i = 0, m = std::min(n, kStep); i < m; ++i) any |= static_cast<u64>(v[i]);
  if (any >= static_cast<u64>(kLabelLimit)) return false;

  const int chunks = chunk_count(n);
  std::vector<std::vector<std::uint8_t>> seen(static_cast<size_t>(chunks));
  std::atomic<u64> all{any};
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    std::vector<std::uint8_t>& mine = seen[static_cast<size_t>(t)];
    mine.assign(static_cast<size_t>(kLabelLimit), 0);
    std::uint8_t* s = mine.data();
    u64 bits = 0;
    for (i64 at = lo; at < hi && bits < static_cast<u64>(kLabelLimit); at += kStep) {
      if (all.load(std::memory_order_relaxed) >= static_cast<u64>(kLabelLimit)) return;
      for (i64 i = at, end = std::min(hi, at + kStep); i < end; ++i) {
        const u64 x = static_cast<u64>(v[i]);
        bits |= x;
        s[x & (kLabelLimit - 1)] = 1;
      }
    }
    all.fetch_or(bits, std::memory_order_relaxed);
  });
  const u64 bits = all.load();
  if (bits >= static_cast<u64>(kLabelLimit)) return false;
  const size_t used = std::bit_ceil(bits + 1);  // no label from here on
  for (const auto& part : seen)
    for (size_t k = 0; k < used; ++k) table[k] |= part[k];
  return true;
}

}  // namespace

i64 dense_labels(const i64* v, i64 n, const i64* other, i64 n_other) {
  if (n <= 0 && n_other <= 0) return -1;
  std::vector<std::uint8_t> all(static_cast<size_t>(kLabelLimit), 0);
  if (!mark_labels(v, n, all) || !mark_labels(other, n_other, all)) return -1;
  i64 groups = 0;
  while (groups < kLabelLimit && all[static_cast<size_t>(groups)]) ++groups;
  for (i64 k = groups; k < kLabelLimit; ++k)
    if (all[static_cast<size_t>(k)]) return -1;  // a gap
  return groups;
}

i64 value_counts(KeyKind kind, const void* values, i64 n, CountOrder order, Buffer& uniques, Buffer& counts,
                 i64& missing) {
  missing = 0;
  if (n <= 0) return 0;
  const i64 groups = with_key(kind, [&](auto k) {
    using K = decltype(k);
    return count_impl<K>(static_cast<const typename K::T*>(values), n, uniques, counts, missing);
  });
  if (order == CountOrder::Appearance || groups < 2) return groups;
  order_by_count(groups, order == CountOrder::Descending, uniques, counts);
  return groups;
}

i64 factorize(KeyKind kind, const void* values, i64 n, bool sort, i64* codes, Buffer& uniques) {
  if (kind == KeyKind::Code) return factorize_impl<KeyCode>(static_cast<const i64*>(values), n, sort, codes, uniques);
  return with_key(kind, [&](auto k) {
    using K = decltype(k);
    return factorize_impl<K>(static_cast<const typename K::T*>(values), n, sort, codes, uniques);
  });
}

}  // namespace turbopan::algo
