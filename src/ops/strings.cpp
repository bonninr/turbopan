#include "turbopan/strings.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "grouping.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr i64 kBlock = 256;

// ---------------------------------------------------------------------------
// Single strings
// ---------------------------------------------------------------------------
std::uint32_t code_point(const StrRef& s, i64 i) {
  switch (s.width) {
    case 1: return static_cast<const std::uint8_t*>(s.data)[i];
    case 2: return static_cast<const std::uint16_t*>(s.data)[i];
    default: return static_cast<const std::uint32_t*>(s.data)[i];
  }
}

const std::uint8_t* bytes(const StrRef& s) { return static_cast<const std::uint8_t*>(s.data); }

template <class T>
u64 load(const std::uint8_t* p) {
  T x;
  std::memcpy(&x, p, sizeof(T));
  return x;
}

// 1 to 7 bytes in one word: those of one length differ where the bytes do.
u64 few_bytes(const std::uint8_t* p, i64 n) {
  if (n >= 4) return load<std::uint32_t>(p) | load<std::uint32_t>(p + n - 4) << 32;
  return p[0] | static_cast<u64>(p[n / 2]) << 8 | static_cast<u64>(p[n - 1]) << 16;
}

bool equal(const StrRef& a, const StrRef& b) {
  if (a.length != b.length || a.width != b.width) return false;
  if (a.data == b.data) return true;
  const i64 n = a.length * a.width;
  const std::uint8_t *x = bytes(a), *y = bytes(b);
  if (n > 16) return std::memcmp(x, y, static_cast<size_t>(n)) == 0;
  if (n >= 8) return load<u64>(x) == load<u64>(y) && load<u64>(x + n - 8) == load<u64>(y + n - 8);
  return n == 0 || few_bytes(x, n) == few_bytes(y, n);
}

// <0, 0 or >0 by code point, given that the first `from` code points agree.
int compare(const StrRef& a, const StrRef& b, i64 from) {
  const i64 n = std::min(a.length, b.length);
  if (a.width == 1 && b.width == 1) {
    const int c = n > from ? std::memcmp(bytes(a) + from, bytes(b) + from, static_cast<size_t>(n - from)) : 0;
    if (c != 0) return c;
  } else {
    for (i64 i = from; i < n; ++i) {
      const std::uint32_t x = code_point(a, i), y = code_point(b, i);
      if (x != y) return x < y ? -1 : 1;
    }
  }
  return a.length < b.length ? -1 : a.length > b.length ? 1 : 0;
}

// Equality of `needle` with the code points of s from position `at`.
bool matches_at(const StrRef& s, i64 at, const StrRef& needle) {
  if (s.width == needle.width)
    return std::memcmp(bytes(s) + at * s.width, needle.data, static_cast<size_t>(needle.length * needle.width)) == 0;
  for (i64 i = 0; i < needle.length; ++i)
    if (code_point(s, at + i) != code_point(needle, i)) return false;
  return true;
}

bool contains(const StrRef& s, const StrRef& needle) {
  const i64 last = s.length - needle.length;
  if (last < 0) return false;
  if (needle.length == 0) return true;
  if (s.width == 1 && needle.width == 1) {
    const std::uint8_t *p = bytes(s), *end = p + last + 1, *q = bytes(needle);
    while (p < end) {
      p = static_cast<const std::uint8_t*>(std::memchr(p, q[0], static_cast<size_t>(end - p)));
      if (!p) return false;
      if (std::memcmp(p, q, static_cast<size_t>(needle.length)) == 0) return true;
      ++p;
    }
    return false;
  }
  for (i64 i = 0; i <= last; ++i)
    if (matches_at(s, i, needle)) return true;
  return false;
}

bool match(StrMatch op, const StrRef& s, const StrRef& needle) {
  switch (op) {
    case StrMatch::Equal: return equal(s, needle);
    case StrMatch::StartsWith: return s.length >= needle.length && matches_at(s, 0, needle);
    case StrMatch::EndsWith: return s.length >= needle.length && matches_at(s, s.length - needle.length, needle);
    default: return contains(s, needle);
  }
}

u64 hash_string(const StrRef& s) {
  const std::uint8_t* p = bytes(s);
  i64 n = s.length * s.width;
  u64 h = mix(static_cast<u64>(n) * 8 + static_cast<u64>(s.width));
  const auto absorb = [&h](u64 w) {
    h = (h ^ w) * 0xD6E8FEB86659FD93ull;
    h ^= h >> 32;
  };
  u64 w = 0;
  for (; n >= 8; n -= 8, p += 8) {
    std::memcpy(&w, p, 8);
    absorb(w);
  }
  if (n > 0) absorb(few_bytes(p, n));
  return mix(h);
}

// The code points from `from` as UTF-8, first eight bytes, big-endian and zero
// padded: integer order agrees with string order wherever keys differ.
u64 prefix_key(const StrRef& s, i64 from) {
  std::uint8_t buf[12] = {};
  if (s.width == 1) {
    const i64 m = std::min<i64>(8, s.length - from);
    if (m > 0) std::memcpy(buf, bytes(s) + from, static_cast<size_t>(m));
    u64 w;
    std::memcpy(&w, buf, 8);
    if ((w & 0x8080808080808080ull) == 0) {
      u64 key = 0;
      for (int i = 0; i < 8; ++i) key = key << 8 | buf[i];
      return key;
    }
    std::memset(buf, 0, sizeof(buf));
  }
  int k = 0;
  for (i64 i = from; i < s.length && k < 8; ++i) {
    const std::uint32_t c = code_point(s, i);
    if (c < 0x80) {
      buf[k++] = static_cast<std::uint8_t>(c);
    } else if (c < 0x800) {
      buf[k++] = static_cast<std::uint8_t>(0xC0 | c >> 6);
      buf[k++] = static_cast<std::uint8_t>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      buf[k++] = static_cast<std::uint8_t>(0xE0 | c >> 12);
      buf[k++] = static_cast<std::uint8_t>(0x80 | (c >> 6 & 0x3F));
      buf[k++] = static_cast<std::uint8_t>(0x80 | (c & 0x3F));
    } else {
      buf[k++] = static_cast<std::uint8_t>(0xF0 | c >> 18);
      buf[k++] = static_cast<std::uint8_t>(0x80 | (c >> 12 & 0x3F));
      buf[k++] = static_cast<std::uint8_t>(0x80 | (c >> 6 & 0x3F));
      buf[k++] = static_cast<std::uint8_t>(0x80 | (c & 0x3F));
    }
  }
  u64 key = 0;
  for (int i = 0; i < 8; ++i) key = key << 8 | buf[i];
  return key;
}

// ---------------------------------------------------------------------------
// Columns
// ---------------------------------------------------------------------------

// f(first row, refs, count) over resolved blocks, in parallel. False when an
// object does not resolve.
template <class F>
bool for_blocks(const void* const* objects, i64 n, StrResolver resolve, F&& f) {
  std::atomic<bool> bad{false};
  run_chunks(chunk_count(n, 1 << 13), n, [&](int, i64 lo, i64 hi) {
    StrRef refs[kBlock];
    for (i64 i = lo; i < hi; i += kBlock) {
      if (bad.load(std::memory_order_relaxed)) return;
      const i64 m = std::min(kBlock, hi - i);
      for (i64 j = 0; j < m; ++j) TURBOPAN_PREFETCH(objects[i + j]);
      for (i64 j = 0; j < m; ++j) {
        if (!resolve(objects[i + j], &refs[j])) {
          bad.store(true, std::memory_order_relaxed);
          return;
        }
      }
      f(i, static_cast<const StrRef*>(refs), m);
    }
  });
  return !bad.load();
}

bool resolve_all(const void* const* objects, i64 n, StrResolver resolve, Buffer& refs) {
  refs = make<StrRef>(n);
  StrRef* out = as<StrRef>(refs);
  return for_blocks(objects, n, resolve, [&](i64 i, const StrRef* r, i64 m) { std::copy(r, r + m, out + i); });
}

void sort_refs(const StrRef* refs, const i64* rows, i64 n, bool ascending, i64* out);

// Groups strings by hash, then checks every row against its group's first
// string. Returns -1 on a hash collision.
i64 factorize_refs(const StrRef* refs, i64 n, bool sort, i64* codes, Buffer& first_rows) {
  Buffer hash_buf = make<i64>(n);
  i64* hashes = as<i64>(hash_buf);
  constexpr i64 kMissing = std::numeric_limits<i64>::min();
  const int chunks = chunk_count(n);
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      if (i + 16 < hi) TURBOPAN_PREFETCH(refs[i + 16].data);
      const i64 h = refs[i].missing() ? kMissing : static_cast<i64>(hash_string(refs[i]));
      hashes[i] = h == kMissing && !refs[i].missing() ? h + 1 : h;
    }
  });
  const i64 groups = group_rows<KeyDateTime>(hashes, n, codes, first_rows);
  i64* first = as<i64>(first_rows);
  std::atomic<bool> collision{false};
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) {
    bool same = true;
    for (i64 i = lo; i < hi; ++i)
      if (codes[i] >= 0 && first[codes[i]] != i) same &= equal(refs[i], refs[first[codes[i]]]);
    if (!same) collision.store(true, std::memory_order_relaxed);
  });
  if (collision.load()) return -1;
  if (!sort || groups < 2) return groups;

  std::vector<i64> sorted(static_cast<size_t>(groups)), rank(static_cast<size_t>(groups));
  sort_refs(refs, first, groups, true, sorted.data());  // first rows in string order
  for (i64 r = 0; r < groups; ++r) rank[static_cast<size_t>(codes[sorted[static_cast<size_t>(r)]])] = r;
  std::copy(sorted.begin(), sorted.end(), first);
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i)
      if (codes[i] >= 0) codes[i] = rank[static_cast<size_t>(codes[i])];
  });
  return groups;
}

// Writes rows[0, n) ordered by string; ties keep the order of `rows`, which
// must ascend. No row is missing.
void sort_refs(const StrRef* refs, const i64* rows, i64 n, bool ascending, i64* out) {
  if (n == 0) return;
  // Skip the prefix that all strings share, so that the keys tell them apart.
  const StrRef& head = refs[rows[0]];
  const int chunks = chunk_count(n, 1 << 13);
  std::vector<i64> shared(static_cast<size_t>(chunks), head.length);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    i64 k = head.length;
    for (i64 i = lo; i < hi && k > 0; ++i) {
      const StrRef& s = refs[rows[i]];
      const i64 m = std::min(k, s.length);
      i64 j = 0;
      while (j < m && code_point(s, j) == code_point(head, j)) ++j;
      k = j;
    }
    shared[static_cast<size_t>(t)] = k;
  });
  const i64 from = *std::min_element(shared.begin(), shared.end());

  const u64 flip = ascending ? 0 : ~u64{0};
  Buffer pair_buf = make<Pair>(n), key_buf = make<u64>(n), order_buf = make<i64>(n);
  Pair* pairs = as<Pair>(pair_buf);
  u64* keys = as<u64>(key_buf);
  i64* order = as<i64>(order_buf);  // positions in `rows`
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      keys[i] = prefix_key(refs[rows[i]], from) ^ flip;
      pairs[i] = Pair{keys[i], i};
    }
  });
  sort_source(n, [pairs](i64 i) { return pairs[i]; }, order);

  // Order the runs of equal keys by the whole string. Long runs recurse,
  // which skips the prefix they share.
  const auto run_start = [&](i64 p) {
    while (p > 0 && p < n && keys[order[p]] == keys[order[p - 1]]) ++p;
    return p;
  };
  const auto less = [&](i64 x, i64 y) {
    const int c = compare(refs[rows[x]], refs[rows[y]], from);
    return c != 0 ? (c < 0) == ascending : x < y;
  };
  constexpr i64 kLongRun = 1 << 15;
  std::vector<std::vector<std::pair<i64, i64>>> long_runs(static_cast<size_t>(chunks));
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    for (i64 i = run_start(lo), end = run_start(hi); i < end;) {
      const u64 key = keys[order[i]];
      i64 j = i + 1;
      while (j < n && keys[order[j]] == key) ++j;
      if (j - i >= kLongRun && j - i < n) long_runs[static_cast<size_t>(t)].emplace_back(i, j);
      else if (j - i > 1) std::sort(order + i, order + j, less);
      i = j;
    }
  });
  run_chunks(chunks, n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) out[i] = rows[order[i]];
  });
  for (const auto& runs : long_runs) {
    for (const auto& [lo, hi] : runs) {
      const std::vector<i64> part(out + lo, out + hi);
      sort_refs(refs, part.data(), hi - lo, ascending, out + lo);
    }
  }
}

// Numbers strings in one pass over a table, for one thread: rows that share an
// object with one of the last few are not read.
i64 factorize_on_one(const void* const* objects, i64 n, StrResolver resolve, bool sort, i64* codes, Buffer& first_rows) {
  struct Entry {
    u64 hash;
    i64 code;  // -1: free
  };
  struct Seen {
    const void* object;
    i64 code;
  };
  std::vector<Entry> table(256, Entry{0, -1});
  std::vector<StrRef> strings;
  std::vector<i64> first;
  Seen seen[256] = {};
  const auto place_of = [](const void* object) { return (reinterpret_cast<std::uintptr_t>(object) >> 4) * 0x9E3779B97F4A7C15ull >> 56; };
  const auto code_of = [&](const StrRef& s, i64 row) {
    const u64 hash = hash_string(s);
    size_t mask = table.size() - 1, at = hash & mask;
    for (; table[at].code >= 0; at = (at + 1) & mask)
      if (table[at].hash == hash && equal(s, strings[static_cast<size_t>(table[at].code)])) return table[at].code;
    const i64 code = static_cast<i64>(strings.size());
    strings.push_back(s);
    first.push_back(row);
    table[at] = {hash, code};
    if (strings.size() * 2 > table.size()) {
      // most rows so far are new strings: the rest will be, too
      const bool many = static_cast<i64>(strings.size()) * 2 > row;
      std::vector<Entry> wider(many ? std::bit_ceil(static_cast<size_t>(n) * 2) : table.size() * 4, Entry{0, -1});
      mask = wider.size() - 1;
      for (const Entry& e : table) {
        if (e.code < 0) continue;
        size_t to = e.hash & mask;
        while (wider[to].code >= 0) to = (to + 1) & mask;
        wider[to] = e;
      }
      table.swap(wider);
    }
    return code;
  };
  for (i64 i = 0; i < n; i += kBlock) {
    const i64 m = std::min(kBlock, n - i);
    for (i64 j = 0; j < m; ++j) TURBOPAN_PREFETCH(objects[i + j]);
    for (i64 j = i; j < i + m; ++j) {
      Seen& last = seen[place_of(objects[j])];
      if (last.object == objects[j] && last.object) {
        codes[j] = last.code;
        continue;
      }
      StrRef s;
      if (!resolve(objects[j], &s)) return -1;
      codes[j] = s.missing() ? -1 : code_of(s, j);
      last = {objects[j], codes[j]};
    }
  }
  const i64 groups = static_cast<i64>(strings.size());
  first_rows = make<i64>(std::max<i64>(groups, 1));
  i64* rows = as<i64>(first_rows);
  if (!sort || groups < 2) {
    std::copy(first.begin(), first.end(), rows);
    return groups;
  }
  std::vector<i64> each(static_cast<size_t>(groups)), sorted(each), rank(each);
  std::iota(each.begin(), each.end(), i64{0});
  sort_refs(strings.data(), each.data(), groups, true, sorted.data());
  for (i64 r = 0; r < groups; ++r) {
    rank[static_cast<size_t>(sorted[static_cast<size_t>(r)])] = r;
    rows[r] = first[static_cast<size_t>(sorted[static_cast<size_t>(r)])];
  }
  for (i64 i = 0; i < n; ++i)
    if (codes[i] >= 0) codes[i] = rank[static_cast<size_t>(codes[i])];
  return groups;
}

}  // namespace

double repeated_share(const void* const* objects, i64 n) {
  // Few values show in a small sample already.
  for (const i64 most : {i64{1024}, i64{16384}}) {
    const i64 m = std::min<i64>(n, most);
    if (m < 2) return 0;
    std::vector<std::uintptr_t> sample(static_cast<size_t>(m));
    for (i64 i = 0; i < m; ++i) sample[static_cast<size_t>(i)] = reinterpret_cast<std::uintptr_t>(objects[n / m * i]);
    std::sort(sample.begin(), sample.end());
    double pairs = 0;  // pairs of equal pointers; m^2 / 2d are expected among d values
    for (size_t i = 0; i < sample.size();) {
      size_t j = i + 1;
      while (j < sample.size() && sample[j] == sample[i]) ++j;
      pairs += static_cast<double>(j - i) * static_cast<double>(j - i - 1) / 2;
      i = j;
    }
    if (pairs < 64 && m < n && m == 1024) continue;
    if (pairs < 4) return 0;
    const double distinct = static_cast<double>(m) * static_cast<double>(m) / (2 * pairs);
    return std::clamp(1 - distinct / static_cast<double>(n), 0.0, 1.0);
  }
  return 0;
}

i64 factorize_strings(const void* const* objects, i64 n, StrResolver resolve, bool sort, i64* codes,
                      Buffer& first_rows) {
  if (n <= 0) return 0;
  if (n <= 1 << 15 || num_threads() == 1) return factorize_on_one(objects, n, resolve, sort, codes, first_rows);
  Buffer refs;
  const bool repeated = repeated_share(objects, n) >= 0.3;
  if (repeated && n <= 1 << 17) return factorize_on_one(objects, n, resolve, sort, codes, first_rows);
  if (!repeated) {
    if (!resolve_all(objects, n, resolve, refs)) return -1;
    return factorize_refs(as<StrRef>(refs), n, sort, codes, first_rows);
  }

  // Repeated objects: group by address first, then read each string once.
  static_assert(sizeof(void*) == sizeof(i64));
  const auto* places = reinterpret_cast<const i64*>(objects);
  Buffer first_buf, local_buf = make<std::uint16_t>(n);
  auto* local = as<std::uint16_t>(local_buf);
  FewGroups found;
  const bool few = found.find<KeyI64>(places, n, [local](int, i64 i, std::uint16_t id) { local[i] = id; });
  const i64 distinct = few ? found.groups() : group_rows<KeyI64>(places, n, codes, first_buf);
  const i64* first = few ? found.all->first : as<i64>(first_buf);
  std::vector<const void*> unique(static_cast<size_t>(distinct));
  for (i64 g = 0; g < distinct; ++g) unique[static_cast<size_t>(g)] = objects[first[g]];
  if (!resolve_all(unique.data(), distinct, resolve, refs)) return -1;
  std::vector<i64> map(static_cast<size_t>(distinct));
  const i64 groups = factorize_refs(as<StrRef>(refs), distinct, sort, map.data(), first_rows);
  if (groups < 0) return -1;
  i64* rows = as<i64>(first_rows);
  for (i64 g = 0; g < groups; ++g) rows[g] = first[rows[g]];
  if (few) {
    for (auto& numbers : found.number_of)
      for (i64& g : numbers) g = map[static_cast<size_t>(g)];
    found.write_codes(local, codes);
    return groups;
  }
  run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) codes[i] = map[static_cast<size_t>(codes[i])];
  });
  return groups;
}

namespace {

u64 key_hash(const StrRef& s) { return s.missing() ? 0x9E3779B97F4A7C15ull : hash_string(s); }

bool key_equal(const StrRef& a, const StrRef& b) {
  if (a.missing() || b.missing()) return a.missing() && b.missing();
  return equal(a, b);
}

}  // namespace

bool match_string_keys(const void* const* build, i64 nb, const void* const* probe, i64 np, StrResolver resolve,
                       i64* build_codes, i64* probe_codes, bool* distinct, i64* unmatched) {
  if (nb <= 0 || nb >= (i64{1} << 40) || np < 0) return false;
  Buffer ref_buf;
  if (!resolve_all(build, nb, resolve, ref_buf)) return false;
  const StrRef* refs = as<StrRef>(ref_buf);
  Buffer hash_buf = make<u64>(nb);
  u64* hashes = as<u64>(hash_buf);
  run_chunks(chunk_count(nb), nb, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      if (i + 16 < hi) TURBOPAN_PREFETCH(refs[i + 16].data);
      hashes[i] = key_hash(refs[i]);
    }
  });
  const auto zero = [](u64* p, u64 count) {
    run_chunks(chunk_count(static_cast<i64>(count)), static_cast<i64>(count), [&](int, i64 lo, i64 hi) {
      std::memset(p + lo, 0, static_cast<size_t>(hi - lo) * sizeof(u64));
    });
  };

  // A slot holds the top 24 bits of the hash and 1 + the build row that got
  // there first.
  constexpr u64 kRow = (u64{1} << 40) - 1;
  const u64 slots = std::bit_ceil(static_cast<u64>(nb) * 2 + 16), mask = slots - 1;
  Buffer table_buf = make<u64>(static_cast<i64>(slots));
  u64* table = as<u64>(table_buf);
  zero(table, slots);
  std::atomic<bool> repeats{false};
  run_chunks(chunk_count(nb), nb, [&](int, i64 lo, i64 hi) {
    bool again = false;
    for (i64 i = lo; i < hi; ++i) {
      if (i + 16 < hi) TURBOPAN_PREFETCH(table + (hashes[i + 16] & mask));
      const u64 h = hashes[i], tag = h >> 40;
      for (u64 j = h & mask;; j = (j + 1) & mask) {
        const std::atomic_ref<u64> slot(table[j]);
        u64 v = slot.load(std::memory_order_acquire);
        if (v == 0 && slot.compare_exchange_strong(v, tag << 40 | static_cast<u64>(i + 1), std::memory_order_acq_rel)) {
          build_codes[i] = i;
          break;
        }
        if (v >> 40 != tag) continue;  // after a lost exchange v is the winner's
        const i64 r = static_cast<i64>(v & kRow) - 1;
        if (build[r] == build[i] || key_equal(refs[r], refs[i])) {
          build_codes[i] = r;
          again = true;
          break;
        }
      }
    }
    if (again) repeats.store(true, std::memory_order_relaxed);
  });

  // The build rows of up to kBatch objects, -1 where the build side has no
  // such string. Three rounds, so that the cache misses of a batch overlap.
  constexpr i64 kBatch = 32;
  const auto lookup = [&](const void* const* objects, i64 m, i64* out) {
    StrRef s[kBatch];
    u64 h[kBatch], v[kBatch];
    for (i64 k = 0; k < m; ++k) {
      if (!resolve(objects[k], &s[k])) return false;
      h[k] = key_hash(s[k]);
      TURBOPAN_PREFETCH(table + (h[k] & mask));
    }
    for (i64 k = 0; k < m; ++k) {
      v[k] = table[h[k] & mask];
      if (v[k]) {
        TURBOPAN_PREFETCH(build + ((v[k] & kRow) - 1));
        TURBOPAN_PREFETCH(refs + ((v[k] & kRow) - 1));
      }
    }
    for (i64 k = 0; k < m; ++k) {
      const u64 tag = h[k] >> 40, home = h[k] & mask;
      i64 code = -1;
      for (u64 j = home;; j = (j + 1) & mask) {
        const u64 x = j == home ? v[k] : table[j];
        if (x == 0) break;
        if (x >> 40 != tag) continue;
        const i64 r = static_cast<i64>(x & kRow) - 1;
        if (build[r] == objects[k] || key_equal(refs[r], s[k])) {
          code = r;
          break;
        }
      }
      out[k] = code;
    }
    return true;
  };

  std::atomic<bool> bad{false};
  std::atomic<i64> missed{0};
  // Rows that share their objects: the distinct addresses go to a set, one
  // lookup per address follows, and every row takes the answer of its address.
  bool by_address = false;
  const double share = np >= (i64{1} << 16) ? repeated_share(probe, np) : 0;
  if (share >= 0.5) {
    const u64 expected = static_cast<u64>((1 - share) * static_cast<double>(np)) + 1;
    const u64 places = std::bit_ceil(std::max<u64>(expected * 2, u64{1} << 16)), wrap = places - 1;
    Buffer set_buf = make<u64>(static_cast<i64>(places));
    u64* set = as<u64>(set_buf);
    zero(set, places);
    std::atomic<u64> used{0};
    std::atomic<bool> full{false};  // more addresses than expected, or a null one
    const auto place = [&](const void* object) { return mix(reinterpret_cast<u64>(object)) & wrap; };
    run_chunks(chunk_count(np, 1 << 13), np, [&](int, i64 lo, i64 hi) {
      u64 mine = 0;
      for (i64 i = lo; i < hi; ++i) {
        if (i + 16 < hi) TURBOPAN_PREFETCH(set + place(probe[i + 16]));
        const u64 p = reinterpret_cast<u64>(probe[i]);
        if (p == 0 || full.load(std::memory_order_relaxed)) {
          full.store(true, std::memory_order_relaxed);
          return;
        }
        u64 j = place(probe[i]);
        for (;; j = (j + 1) & wrap) {
          const std::atomic_ref<u64> slot(set[j]);
          u64 v = slot.load(std::memory_order_relaxed);
          if (v == p) break;
          if (v != 0) continue;
          if (slot.compare_exchange_strong(v, p, std::memory_order_relaxed)) {
            // Counted in steps: the set stays far from full meanwhile.
            if ((++mine & 255) == 0 && used.fetch_add(256, std::memory_order_relaxed) + 256 > places / 4 * 3)
              full.store(true, std::memory_order_relaxed);
            break;
          }
          if (v == p) break;
        }
        probe_codes[i] = static_cast<i64>(j);
      }
    });
    if (!full.load()) {
      by_address = true;
      // Each place gets the answer for its address.
      run_chunks(chunk_count(static_cast<i64>(places), 1 << 12), static_cast<i64>(places), [&](int, i64 lo, i64 hi) {
        const void* objects[kBatch];
        i64 where[kBatch], codes[kBatch], m = 0;
        const auto flush = [&] {
          if (!lookup(objects, m, codes)) bad.store(true, std::memory_order_relaxed);
          else
            for (i64 k = 0; k < m; ++k) set[where[k]] = static_cast<u64>(codes[k]);
          m = 0;
        };
        for (i64 j = lo; j < hi && !bad.load(std::memory_order_relaxed); ++j) {
          if (set[j] == 0) continue;
          objects[m] = reinterpret_cast<const void*>(set[j]);
          TURBOPAN_PREFETCH(objects[m]);
          where[m++] = j;
          if (m == kBatch) flush();
        }
        if (m && !bad.load(std::memory_order_relaxed)) flush();
      });
      if (!bad.load()) {
        run_chunks(chunk_count(np, 1 << 13), np, [&](int, i64 lo, i64 hi) {
          i64 none = 0;
          for (i64 i = lo; i < hi; ++i) {
            if (i + 16 < hi) TURBOPAN_PREFETCH(set + probe_codes[i + 16]);
            const i64 code = static_cast<i64>(set[probe_codes[i]]);
            probe_codes[i] = code;
            none += code < 0 ? 1 : 0;
          }
          missed.fetch_add(none, std::memory_order_relaxed);
        });
      }
    }
  }
  if (!by_address) {
    run_chunks(chunk_count(np, 1 << 13), np, [&](int, i64 lo, i64 hi) {
      i64 none = 0;
      for (i64 k = lo; k < std::min(hi, lo + kBatch); ++k) TURBOPAN_PREFETCH(probe[k]);
      for (i64 i = lo; i < hi; i += kBatch) {
        if (bad.load(std::memory_order_relaxed)) return;
        const i64 m = std::min(kBatch, hi - i);
        for (i64 k = i + kBatch; k < std::min(hi, i + 2 * kBatch); ++k) TURBOPAN_PREFETCH(probe[k]);
        if (!lookup(probe + i, m, probe_codes + i)) {
          bad.store(true, std::memory_order_relaxed);
          return;
        }
        for (i64 k = 0; k < m; ++k) none += probe_codes[i + k] < 0 ? 1 : 0;
      }
      missed.fetch_add(none, std::memory_order_relaxed);
    });
  }
  if (bad.load()) return false;
  if (distinct) *distinct = !repeats.load();
  if (unmatched) *unmatched = missed.load();
  return true;
}

bool argsort_strings(const void* const* objects, i64 n, StrResolver resolve, bool ascending, bool na_last, i64* out) {
  if (n <= 0) return true;
  if (repeated_share(objects, n) > 0.5) {
    Buffer code_buf = make<i64>(n), first_rows;
    i64* codes = as<i64>(code_buf);
    if (factorize_strings(objects, n, resolve, true, codes, first_rows) < 0) return false;
    for (i64 i = 0; i < n; ++i)
      if (codes[i] < 0) codes[i] = std::numeric_limits<i64>::min();
    argsort(KeyKind::DateTime, codes, n, ascending, na_last, out);
    return true;
  }
  Buffer ref_buf;
  if (!resolve_all(objects, n, resolve, ref_buf)) return false;
  const StrRef* refs = as<StrRef>(ref_buf);
  Buffer row_buf = make<i64>(n);
  i64* rows = as<i64>(row_buf);
  i64 missing = 0;
  for (i64 i = 0; i < n; ++i) missing += refs[i].missing() ? 1 : 0;
  i64* na = na_last ? out + (n - missing) : out;
  i64 k = 0;
  for (i64 i = 0; i < n; ++i) {
    if (refs[i].missing()) *na++ = i;
    else rows[k++] = i;
  }
  sort_refs(refs, rows, k, ascending, na_last ? out : out + missing);
  return true;
}

bool string_lengths(const void* const* objects, i64 n, StrResolver resolve, i64* out, i64* missing) {
  std::atomic<i64> absent{0};
  const bool ok = for_blocks(objects, n, resolve, [&](i64 i, const StrRef* r, i64 m) {
    i64 a = 0;
    for (i64 j = 0; j < m; ++j) {
      out[i + j] = r[j].length;
      a += r[j].length < 0 ? 1 : 0;
    }
    if (a) absent.fetch_add(a, std::memory_order_relaxed);
  });
  if (missing) *missing = absent.load();
  return ok;
}

bool missing_strings(const void* const* objects, i64 n, StrResolver resolve, std::uint8_t* out) {
  return for_blocks(objects, n, resolve, [&](i64 i, const StrRef* r, i64 m) {
    for (i64 j = 0; j < m; ++j) out[i + j] = r[j].missing() ? 1 : 0;
  });
}

bool match_strings(StrMatch op, const void* const* objects, i64 n, StrResolver resolve, const StrRef& needle,
                   std::uint8_t missing, std::uint8_t* out) {
  return for_blocks(objects, n, resolve, [&](i64 i, const StrRef* r, i64 m) {
    for (i64 j = 0; j < m; ++j) out[i + j] = r[j].missing() ? missing : match(op, r[j], needle) ? 1 : 0;
  });
}

bool equal_strings(const void* const* a, const void* const* b, i64 n, StrResolver resolve, std::uint8_t missing,
                   std::uint8_t* out) {
  std::atomic<bool> bad{false};
  const bool ok = for_blocks(a, n, resolve, [&](i64 i, const StrRef* r, i64 m) {
    for (i64 j = 0; j < m; ++j) TURBOPAN_PREFETCH(b[i + j]);
    for (i64 j = 0; j < m; ++j) {
      StrRef other;
      if (!resolve(b[i + j], &other)) {
        bad.store(true, std::memory_order_relaxed);
        return;
      }
      out[i + j] = r[j].missing() || other.missing() ? missing : equal(r[j], other) ? 1 : 0;
    }
  });
  return ok && !bad.load();
}

}  // namespace turbopan::algo
