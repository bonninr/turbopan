// Orders of rows by one key or by several.
#include <atomic>
#include <bit>
#include <limits>
#include <vector>

#include "sorting.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr i64 kNat = std::numeric_limits<i64>::min();

template <class K>
void argsort_impl(const typename K::T* v, i64 n, bool ascending, bool na_last, i64* out,
                  typename K::T* sorted = nullptr) {
  const int chunks = chunk_count(n);
  std::vector<i64> na(static_cast<size_t>(chunks) + 1, 0);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    i64 c = 0;
    for (i64 i = lo; i < hi; ++i) c += K::missing(v[i]) ? 1 : 0;
    na[static_cast<size_t>(t) + 1] = c;
  });
  for (size_t t = 0; t + 1 < na.size(); ++t) na[t + 1] += na[t];
  const i64 missing = na.back();
  const i64 valid = n - missing;
  i64* na_out = na_last ? out + valid : out;
  i64* val_out = na_last ? out : out + missing;

  // Complementing the key reverses the order and keeps ties stable.
  const u64 flip = ascending ? 0 : ~u64{0};
  using T = typename K::T;
  T* val_sorted = sorted ? (na_last ? sorted : sorted + missing) : nullptr;
  // Each bucket writes its values back from the keys as it finishes, while
  // they are in cache: no gather of v by the order, no second pass.
  const auto run = [&](auto get) {
    if (!sorted) return sort_source(valid, get, val_out);
    sort_source(valid, get, val_out, [v, flip, val_sorted](i64 i, const Pair& q, bool stream) {
      T x = K::unord(q.key ^ flip);
      if constexpr (!K::kInteger) {
        if (x == 0) x = v[q.idx];  // the zero's own sign
      }
      if (stream) stream_store(val_sorted + i, x);
      else val_sorted[i] = x;
    });
  };
  if (missing == 0) {
    // Keys straight from the values: no pass that writes the pairs first.
    run([v, flip](i64 i) { return Pair{K::ord(v[i]) ^ flip, i}; });
  } else {
    Buffer pairs = make<Pair>(valid);
    Pair* p = as<Pair>(pairs);
    run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
      i64 wn = na[static_cast<size_t>(t)];
      i64 wv = lo - wn;
      for (i64 i = lo; i < hi; ++i) {
        if (K::missing(v[i])) na_out[wn++] = i;
        else p[wv++] = Pair{K::ord(v[i]) ^ flip, i};
      }
    });
    if (valid > 0) run([p](i64 i) { return p[i]; });
  }
  if (!sorted) return;
  T* na_sorted = na_last ? sorted + valid : sorted;
  for (i64 j = 0; j < missing; ++j) na_sorted[j] = v[na_out[j]];
}

// A key as a bit field of a packed one: numbers from 0 on in the order asked
// for, missing values at their end of it.
struct Field {
  KeyKind kind;
  const void* values;
  u64 flip;        // complements the keys of a descending order
  u64 low = 0;     // the lowest key...
  u64 first = 0;   // ...and its number
  u64 missing = 0; // the number of a missing value
  int bits = 0;    // of the numbers
  int drop = 0;    // low bits that the packed key leaves out

  template <class K>
  u64 number(const typename K::T* v, i64 i) const {
    return K::missing(v[i]) ? missing : (K::ord(v[i]) ^ flip) - low + first;
  }
  u64 number(i64 i) const {
    return with_key(kind, [&](auto k) {
      using K = decltype(k);
      return number<K>(static_cast<const typename K::T*>(values), i);
    });
  }
};

constexpr int kTooWide = 65;

Field measure(const SortKey& key, i64 n, bool na_last) {
  Field f{key.kind, key.values, key.ascending ? u64{0} : ~u64{0}};
  const int chunks = chunk_count(n);
  std::vector<u64> low(static_cast<size_t>(chunks)), high(static_cast<size_t>(chunks));
  std::atomic<bool> any_missing{false};
  with_key(key.kind, [&](auto k) {
    using K = decltype(k);
    const auto* v = static_cast<const typename K::T*>(key.values);
    run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
      u64 least = ~u64{0}, most = 0;
      bool missing = false;
      for (i64 i = lo; i < hi; ++i) {
        const bool none = K::missing(v[i]);
        const u64 x = K::ord(v[i]) ^ f.flip;
        missing |= none;
        least = !none && x < least ? x : least;
        most = !none && x > most ? x : most;
      }
      low[static_cast<size_t>(t)] = least;
      high[static_cast<size_t>(t)] = most;
      if (missing) any_missing.store(true, std::memory_order_relaxed);
    });
  });
  const u64 least = *std::min_element(low.begin(), low.end()), most = *std::max_element(high.begin(), high.end());
  const bool missing = any_missing.load();
  const u64 span = least <= most ? most - least : 0;
  if (missing && span == ~u64{0}) {
    f.bits = kTooWide;
    return f;
  }
  f.low = least <= most ? least : 0;
  f.first = missing && !na_last ? 1 : 0;
  f.missing = na_last ? span + 1 : 0;
  f.bits = std::bit_width(span + (missing ? 1 : 0));
  return f;
}

// The fields side by side in one key, the first one on top.
Buffer pack(const std::vector<Field>& fields, i64 n) {
  Buffer out = make<u64>(n);
  u64* packed = as<u64>(out);
  const bool past = n * 8 >= kStreamBytes;
  const int chunks = chunk_count(n);
  const auto edge = [&](int t) { return t >= chunks ? n : (n * t / chunks) & ~i64{63}; };
  parallel_run(chunks, [&](int t) {
    constexpr i64 kStep = 1024;
    alignas(64) u64 step[kStep];
    for (i64 lo = edge(t), end = edge(t + 1); lo < end; lo += kStep) {
      const i64 m = std::min(kStep, end - lo);
      std::fill(step, step + m, u64{0});
      for (const Field& f : fields) {
        if (f.bits == 0) continue;
        const int width = f.bits - f.drop;
        with_key(f.kind, [&, f](auto k) {
          using K = decltype(k);
          const auto* v = static_cast<const typename K::T*>(f.values) + lo;
          for (i64 i = 0; i < m; ++i) step[i] = (width < 64 ? step[i] << width : 0) | f.template number<K>(v, i) >> f.drop;
        });
      }
      write_lines(packed, lo, lo + m, past, [&](i64 i) { return step[i - lo]; });
    }
    if (past) stream_fence();
  });
  return out;
}

// The same order in as few bits as the distinct keys take. The numbers live in
// `kept`.
Field condense(KeyKind kind, const void* values, u64 flip, i64 n, bool na_last, std::vector<Buffer>& kept) {
  Buffer codes_buf = make<i64>(n), uniques;
  i64* codes = as<i64>(codes_buf);
  factorize(kind, values, n, true, codes, uniques);
  run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) codes[i] = codes[i] < 0 ? kNat : codes[i];
  });
  kept.push_back(std::move(codes_buf));
  return measure(SortKey{KeyKind::DateTime, codes, flip == 0}, n, na_last);
}

// Whether a sample of the rows hardly repeats a packed key.
bool mostly_distinct(const std::vector<Field>& fields, i64 n) {
  constexpr i64 kSample = 2048;
  const i64 m = std::min(n, kSample);
  std::vector<u64> sample(static_cast<size_t>(m));
  for (i64 j = 0; j < m; ++j) {
    u64& x = sample[static_cast<size_t>(j)];
    for (const Field& f : fields) x = mix(x) ^ f.number(n / m * j);
  }
  std::sort(sample.begin(), sample.end());
  return std::unique(sample.begin(), sample.end()) - sample.begin() > m / 4 * 3;
}

// Orders the runs of equal keys among m sorted pairs by the fields from
// `level` on, which are looked up by row.
void settle(Pair* p, i64 m, const std::vector<Field>& rest, size_t level) {
  if (level == rest.size()) return;
  for (i64 i = 0, j = 0; i < m; i = j) {
    for (j = i + 1; j < m && p[j].key == p[i].key;) ++j;
    if (j - i == 1) continue;
    PairScratch run(j - i);
    for (i64 q = i; q < j; ++q) run.a[q - i] = Pair{rest[level].number(p[q].idx), p[q].idx};
    Pair* sorted = sort_bucket(run.a, run.b, j - i);
    settle(sorted, j - i, rest, level + 1);
    for (i64 q = i; q < j; ++q) p[q].idx = sorted[q - i].idx;
  }
}

}  // namespace

void argsort(KeyKind kind, const void* values, i64 n, bool ascending, bool na_last, i64* out, void* sorted) {
  if (n <= 0) return;
  with_key(kind, [&](auto k) {
    using K = decltype(k);
    argsort_impl<K>(static_cast<const typename K::T*>(values), n, ascending, na_last, out,
                    static_cast<typename K::T*>(sorted));
  });
}

void argsort_keys(const SortKey* keys, int nkeys, i64 n, bool na_last, i64* out) {
  if (n <= 0) return;
  if (nkeys == 1) return argsort(keys[0].kind, keys[0].values, n, keys[0].ascending, na_last, out);
  std::vector<Field> fields;  // side by side in the packed key
  std::vector<Field> rest;    // for the rows whose packed keys are equal
  std::vector<Buffer> kept;
  int used = 0;
  for (int k = 0; k < nkeys; ++k) {
    constexpr int kRoom = 24;  // bits of a key that tell most of its values apart
    Field f = measure(keys[k], n, na_last);
    if (f.bits == kTooWide) f = condense(f.kind, f.values, f.flip, n, na_last, kept);
    if (rest.empty() && used + f.bits > 64 && 64 - used < kRoom) {
      if (mostly_distinct(fields, n)) {
        rest.push_back(f);
        continue;
      }
      Buffer packed = pack(fields, n);
      u64* p = as<u64>(packed);
      run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
        for (i64 i = lo; i < hi; ++i) p[i] ^= kSign;  // as int64 values in the same order
      });
      fields = {condense(KeyKind::I64, p, 0, n, na_last, kept)};
      used = fields[0].bits;
    }
    if (!rest.empty()) {
      rest.push_back(f);
      continue;
    }
    if (used + f.bits > 64 && !mostly_distinct({f}, n)) f = condense(f.kind, f.values, f.flip, n, na_last, kept);
    f.drop = std::max(0, used + f.bits - 64);
    used += f.bits - f.drop;
    fields.push_back(f);
    if (f.drop > 0) rest.push_back(f);
  }
  Buffer packed = pack(fields, n);
  const auto pair = [p = static_cast<const u64*>(packed.data())](i64 i) { return Pair{p[i], i}; };
  if (rest.empty()) sort_source(n, pair, out);
  else sort_source(n, pair, out, Nothing{}, [&](Pair* p, i64 m) { settle(p, m, rest, 0); });
}

}  // namespace turbopan::algo
