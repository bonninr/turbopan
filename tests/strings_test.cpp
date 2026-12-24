// String kernels and order statistics against naive references.
#include <turbopan/algo.h>
#include <turbopan/strings.h>
#include "check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace turbopan;

namespace {

using i64 = std::int64_t;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// A string object: code points stored at the narrowest width.
struct Str {
  std::u32string text;
  std::vector<std::uint8_t> raw;
  i64 width = 1;
  bool missing = false;

  explicit Str(std::u32string t, bool is_missing = false) : text(std::move(t)), missing(is_missing) {
    char32_t top = 0;
    for (const char32_t c : text) top = std::max(top, c);
    width = top < 0x100 ? 1 : top < 0x10000 ? 2 : 4;
    for (const char32_t c : text)
      for (i64 b = 0; b < width; ++b) raw.push_back(static_cast<std::uint8_t>(c >> (8 * b)));
  }
};

bool resolve(const void* object, algo::StrRef* out) {
  if (!object) return false;
  const auto& s = *static_cast<const Str*>(object);
  *out = s.missing ? algo::StrRef{} : algo::StrRef{s.raw.data(), static_cast<i64>(s.text.size()), s.width};
  return true;
}

struct Data {
  std::vector<Str> pool;
  std::vector<const void*> rows;
  const Str& at(i64 i) const { return *static_cast<const Str*>(rows[static_cast<std::size_t>(i)]); }
};

// kind 0: short mixed-width, 1: long shared prefixes, 2: few repeated objects,
// 3: identical long runs of keys with late differences.
Data make_strings(i64 n, int kind, unsigned seed = 5) {
  std::mt19937_64 rng(seed);
  Data d;
  const i64 objects = kind == 2 ? std::min<i64>(n, 50) : n;
  const std::u32string alphabet{0x61, 0x62, 0, 0x7A, 0x7F, 0xE9, 0xFF, 0x100, 0x7FF, 0x800, 0xD7FF, 0xFFFF, 0x10000, 0x10FFFF};
  d.pool.reserve(static_cast<std::size_t>(objects));
  for (i64 i = 0; i < objects; ++i) {
    std::u32string s;
    if (kind == 1) s = U"a-long-common-prefix/" + std::u32string(rng() % 3, U'x');
    if (kind == 3) s = rng() % 2 ? U"left-side-" : U"right-side-of-it-";
    const std::size_t len = rng() % (kind == 0 ? 6 : 14);
    for (std::size_t k = 0; k < len; ++k)
      s.push_back(kind == 0 || kind == 2 ? alphabet[rng() % 14] : U'a' + static_cast<char32_t>(rng() % 4));
    d.pool.emplace_back(s, rng() % 17 == 0);
  }
  for (i64 i = 0; i < n; ++i) d.rows.push_back(&d.pool[kind == 2 ? rng() % d.pool.size() : static_cast<std::size_t>(i)]);
  return d;
}

const std::vector<i64> kSizes = {1, 2, 300, 20000, 200000};

}  // namespace

TEST(string_factorize) {
  for (const i64 n : kSizes) {
    for (int kind = 0; kind < 4; ++kind) {
      const Data d = make_strings(n, kind);
      for (const bool sort : {false, true}) {
        std::map<std::u32string, i64> want;
        std::vector<i64> first;
        for (i64 i = 0; i < n; ++i)
          if (!d.at(i).missing && want.emplace(d.at(i).text, static_cast<i64>(want.size())).second) first.push_back(i);
        if (sort) {
          i64 r = 0;
          std::vector<i64> sorted;
          for (auto& [text, code] : want) {
            sorted.push_back(first[static_cast<std::size_t>(code)]);
            code = r++;
          }
          first = sorted;
        }
        std::vector<i64> codes(static_cast<std::size_t>(n));
        Buffer rows;
        const i64 groups = algo::factorize_strings(d.rows.data(), n, resolve, sort, codes.data(), rows);
        CHECK_EQ(groups, static_cast<i64>(want.size()));
        CHECK(std::equal(first.begin(), first.end(), static_cast<const i64*>(rows.data())));
        bool ok = true;
        for (i64 i = 0; i < n; ++i)
          ok &= codes[static_cast<std::size_t>(i)] == (d.at(i).missing ? -1 : want[d.at(i).text]);
        CHECK(ok);
      }
    }
  }
}

// Equal strings get equal keys across both sides, and a probe key is a build
// key exactly when the strings are equal.
TEST(string_join_keys) {
  for (const i64 nb : kSizes) {
    for (const i64 np : {i64{1}, i64{500}, i64{150000}}) {
      for (int kind = 0; kind < 5; ++kind) {
        const Data b = make_strings(nb, kind % 4, 7);
        Data p = make_strings(np, kind % 4, 9);
        if (kind == 4)  // rows that share the objects of the build side
          for (auto& row : p.rows) row = b.rows[static_cast<std::size_t>(&row - p.rows.data()) * 7919 % b.rows.size()];
        std::vector<i64> bc(static_cast<std::size_t>(nb)), pc(static_cast<std::size_t>(np));
        bool distinct = false;
        i64 unmatched = -1;
        CHECK(algo::match_string_keys(b.rows.data(), nb, p.rows.data(), np, resolve, bc.data(), pc.data(), &distinct, &unmatched));
        const auto key = [](const Str& s) { return s.missing ? std::u32string(1, char32_t{0x110000}) : s.text; };
        std::map<std::u32string, i64> seen;
        bool ok = true, repeats = false;
        for (i64 i = 0; i < nb; ++i) {
          const i64 code = bc[static_cast<std::size_t>(i)];
          const auto [at, fresh] = seen.emplace(key(b.at(i)), code);
          repeats |= !fresh;
          ok &= at->second == code && code >= 0 && code < nb && bc[static_cast<std::size_t>(code)] == code;
          ok &= key(b.at(code)) == key(b.at(i));
        }
        i64 none = 0;
        for (i64 i = 0; i < np; ++i) {
          const auto at = seen.find(key(p.at(i)));
          ok &= pc[static_cast<std::size_t>(i)] == (at == seen.end() ? -1 : at->second);
          none += at == seen.end() ? 1 : 0;
        }
        CHECK(ok);
        CHECK_EQ(distinct, !repeats);
        CHECK_EQ(unmatched, none);
      }
    }
  }
  std::vector<const void*> bad(10, nullptr);
  const Data d = make_strings(10, 0);
  std::vector<i64> x(10), y(10);
  CHECK(!algo::match_string_keys(d.rows.data(), 10, bad.data(), 10, resolve, x.data(), y.data()));
  CHECK(!algo::match_string_keys(bad.data(), 10, d.rows.data(), 10, resolve, x.data(), y.data()));
}

TEST(string_argsort) {
  for (const i64 n : kSizes) {
    for (int kind = 0; kind < 4; ++kind) {
      const Data d = make_strings(n, kind, 11);
      for (int mode = 0; mode < 4; ++mode) {
        const bool asc = mode & 1, na_last = mode & 2;
        std::vector<i64> want(static_cast<std::size_t>(n)), got(static_cast<std::size_t>(n));
        std::iota(want.begin(), want.end(), i64{0});
        std::stable_sort(want.begin(), want.end(), [&](i64 a, i64 b) {
          const Str &x = d.at(a), &y = d.at(b);
          if (x.missing || y.missing) return x.missing != y.missing && y.missing == na_last;
          return asc ? x.text < y.text : y.text < x.text;
        });
        CHECK(algo::argsort_strings(d.rows.data(), n, resolve, asc, na_last, got.data()));
        CHECK(want == got);
      }
    }
  }
}

TEST(string_matching) {
  const i64 n = 20000;
  const std::vector<std::u32string> needles = {U"", U"a", U"ab", U"é", U"zĀ", U"\U00010000", U"a-long-common-prefix/x"};
  for (int kind = 0; kind < 2; ++kind) {
    const Data d = make_strings(n, kind, 3);
    std::vector<i64> len(static_cast<std::size_t>(n));
    std::vector<std::uint8_t> got(static_cast<std::size_t>(n));
    CHECK(algo::string_lengths(d.rows.data(), n, resolve, len.data()));
    bool ok = true;
    for (i64 i = 0; i < n; ++i)
      ok &= len[static_cast<std::size_t>(i)] == (d.at(i).missing ? -1 : static_cast<i64>(d.at(i).text.size()));
    for (const auto& text : needles) {
      const Str needle(text);
      algo::StrRef ref;
      resolve(&needle, &ref);
      for (int op = 0; op < 4; ++op) {
        CHECK(algo::match_strings(static_cast<algo::StrMatch>(op), d.rows.data(), n, resolve, ref, 1, got.data()));
        for (i64 i = 0; i < n; ++i) {
          const auto& t = d.at(i).text;
          const bool want = d.at(i).missing ? true
                            : op == 0       ? t == text
                            : op == 1       ? t.starts_with(text)
                            : op == 2       ? t.ends_with(text)
                                            : t.find(text) != std::u32string::npos;
          ok &= got[static_cast<std::size_t>(i)] == (want ? 1 : 0);
        }
      }
    }
    const Data e = make_strings(n, 0, 4);
    CHECK(algo::equal_strings(d.rows.data(), e.rows.data(), n, resolve, 0, got.data()));
    for (i64 i = 0; i < n; ++i)
      ok &= got[static_cast<std::size_t>(i)] == (!d.at(i).missing && !e.at(i).missing && d.at(i).text == e.at(i).text);
    CHECK(ok);
  }
  std::vector<const void*> bad(10, nullptr);  // unresolvable objects
  std::vector<i64> out(10);
  Buffer rows;
  CHECK(!algo::string_lengths(bad.data(), 10, resolve, out.data()));
  CHECK(!algo::argsort_strings(bad.data(), 10, resolve, true, true, out.data()));
  CHECK_EQ(algo::factorize_strings(bad.data(), 10, resolve, false, out.data(), rows), i64{-1});
}

TEST(medians_and_membership) {
  std::mt19937_64 rng(9);
  const auto median = [](std::vector<double> v) {
    if (v.empty()) return kNaN;
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  };
  for (const i64 n : {i64{1}, i64{2}, i64{101}, i64{50000}, i64{400000}}) {
    for (const i64 span : {i64{3}, i64{1000000}}) {
      const i64 ngroups = n / 7 + 1;
      std::vector<double> v, kept;
      std::vector<i64> ints, labels, set;
      std::vector<std::vector<double>> per(static_cast<std::size_t>(ngroups));
      for (i64 i = 0; i < n; ++i) {
        ints.push_back(static_cast<i64>(rng() % static_cast<std::uint64_t>(span)) - span / 2);
        v.push_back(rng() % 9 == 0 ? kNaN : static_cast<double>(ints.back()));
        labels.push_back(static_cast<i64>(rng() % static_cast<std::uint64_t>(ngroups + 1)) - 1);
        if (v.back() != v.back()) continue;
        kept.push_back(v.back());
        if (labels.back() >= 0) per[static_cast<std::size_t>(labels.back())].push_back(v.back());
      }
      const auto r = algo::nanmedian(v.data(), n);
      CHECK_EQ(r.count, static_cast<i64>(kept.size()));
      if (!kept.empty()) CHECK_EQ(r.value, median(kept));
      std::vector<double> out(static_cast<std::size_t>(ngroups));
      algo::group_median(labels.data(), v.data(), n, ngroups, 0, out.data());
      bool ok = true;
      for (std::size_t g = 0; g < out.size(); ++g) {
        const double want = median(per[g]);
        ok &= want != want ? out[g] != out[g] : out[g] == want;
      }
      for (int i = 0; i < 100; ++i) set.push_back(ints[rng() % ints.size()] + (i % 2) * span);
      std::vector<std::uint8_t> in(static_cast<std::size_t>(n));
      algo::isin(ints.data(), n, set.data(), static_cast<i64>(set.size()), in.data());
      std::sort(set.begin(), set.end());
      for (std::size_t i = 0; i < in.size(); ++i)
        ok &= in[i] == (std::binary_search(set.begin(), set.end(), ints[i]) ? 1 : 0);
      CHECK(ok);
    }
  }
}

TEST(rolling_windows) {
  std::mt19937_64 rng(13);
  const i64 n = 150000;
  std::vector<double> v;
  for (i64 i = 0; i < n; ++i) v.push_back(rng() % 10 == 0 ? kNaN : static_cast<double>(rng() % 2001) / 8 - 100);
  for (const i64 w : {i64{1}, i64{2}, i64{7}, i64{60}}) {
    std::vector<i64> start, end;
    for (i64 i = 0; i < n; ++i) {
      start.push_back(std::max<i64>(0, i + 1 - w));
      end.push_back(i + 1);
    }
    std::vector<double> out(v.size());
    for (int op = 0; op < 5; ++op) {
      CHECK(algo::roll(static_cast<algo::Roll>(op), v.data(), n, start.data(), end.data(), n, 1, 1, out.data()));
      bool ok = true;
      for (std::size_t i = 0; i < v.size(); ++i) {
        double sum = 0, lo = INFINITY, hi = -INFINITY, sq = 0;
        i64 c = 0;
        for (i64 j = start[i]; j < end[i]; ++j) {
          const double x = v[static_cast<std::size_t>(j)];
          if (x != x) continue;
          sum += x;
          lo = std::min(lo, x);
          hi = std::max(hi, x);
          ++c;
        }
        const double mean = c ? sum / static_cast<double>(c) : kNaN;
        for (i64 j = start[i]; j < end[i]; ++j) {
          const double x = v[static_cast<std::size_t>(j)];
          if (x == x) sq += (x - mean) * (x - mean);
        }
        const double want = c == 0    ? kNaN
                            : op == 0 ? sum
                            : op == 1 ? mean
                            : op == 2 ? (c > 1 ? sq / static_cast<double>(c - 1) : kNaN)
                            : op == 3 ? lo
                                      : hi;
        ok &= want != want ? out[i] != out[i] : std::fabs(out[i] - want) <= 1e-7 * (1 + std::fabs(want));
      }
      CHECK(ok);
    }
  }
}

int main() { return test::run_all(); }
