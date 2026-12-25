// Kernels over group numbers and rows of columns against naive references.
#include <turbopan/labels.h>
#include "check.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <vector>

using namespace turbopan;

namespace {

using i64 = std::int64_t;
const std::vector<i64> kSizes = {1, 2, 63, 1000, 70000, 400000};
constexpr i64 kNaT = std::numeric_limits<i64>::min();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::vector<i64> labels_of(i64 n, i64 groups, bool missing, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::vector<i64> v(static_cast<std::size_t>(n));
  for (i64& x : v) x = missing && rng() % 9 == 0 ? -1 : static_cast<i64>(rng() % static_cast<std::uint64_t>(groups));
  return v;
}

const i64* items(const Buffer& b) { return static_cast<const i64*>(b.data()); }

}  // namespace

TEST(combine) {
  for (const i64 n : kSizes)
    for (const bool pass : {true, false}) {
      const auto a = labels_of(n, 7, true, 1), b = labels_of(n, 1000, false, 2), c = labels_of(n, 50, true, 3);
      const i64 lift = pass ? 0 : 1;
      std::vector<i64> out(static_cast<std::size_t>(n));
      algo::combine_labels({{a.data(), 51000, lift}, {b.data(), 51, 0}, {c.data(), 1, lift}}, n, pass, out.data());
      bool same = true;
      for (std::size_t i = 0; i < out.size(); ++i) {
        const bool none = pass && (a[i] < 0 || c[i] < 0);
        same &= out[i] == (none ? -1 : (a[i] + lift) * 51000 + b[i] * 51 + c[i] + lift);
      }
      CHECK(same);
    }
}

TEST(runs) {
  for (const i64 n : kSizes) {
    std::vector<i64> v(static_cast<std::size_t>(n)), codes(v.size());
    std::vector<double> f(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<i64>(i * i / 977), f[i] = static_cast<double>(v[i]) / 4;
    Buffer first;
    for (const bool real : {false, true}) {
      const i64 groups = real ? algo::number_runs(algo::KeyKind::F64, f.data(), n, codes.data(), first)
                              : algo::number_runs(algo::KeyKind::I64, v.data(), n, codes.data(), first);
      i64 g = 0;
      bool same = items(first)[0] == 0;
      for (std::size_t i = 0; i < v.size(); ++i) {
        if (i && v[i] != v[i - 1]) same &= items(first)[++g] == static_cast<i64>(i);
        same &= codes[i] == g;
      }
      CHECK(same);
      CHECK_EQ(groups, g + 1);
    }
    if (n < 3) continue;
    for (const std::size_t at : {std::size_t{0}, v.size() / 2, v.size() - 2}) {
      auto fallen = v;
      fallen[at] = v.back() + 1;
      CHECK_EQ(algo::number_runs(algo::KeyKind::I64, fallen.data(), n, codes.data(), first), -1);
      auto hole = f;
      hole[at] = kNaN;
      CHECK_EQ(algo::number_runs(algo::KeyKind::F64, hole.data(), n, codes.data(), first), -1);
    }
    v[0] = kNaT;
    CHECK_EQ(algo::number_runs(algo::KeyKind::DateTime, v.data(), n, codes.data(), first), -1);
  }
}

TEST(rows_of_groups) {
  for (const i64 n : kSizes)
    for (const i64 groups : {i64{1}, i64{30}, i64{90000}}) {
      const auto labels = labels_of(n, groups, true, 4);
      std::vector<i64> size(static_cast<std::size_t>(groups), 0), up(labels.size()), down(labels.size()), out(labels.size());
      for (std::size_t i = 0; i < labels.size(); ++i) up[i] = labels[i] < 0 ? -1 : size[static_cast<std::size_t>(labels[i])]++;
      for (std::size_t i = 0; i < labels.size(); ++i)
        down[i] = labels[i] < 0 ? -1 : size[static_cast<std::size_t>(labels[i])] - 1 - up[i];
      algo::number_in_group(labels.data(), n, groups, false, out.data());
      CHECK(out == up);
      algo::number_in_group(labels.data(), n, groups, true, out.data());
      CHECK(out == down);
      std::vector<std::uint8_t> marked(labels.size());
      for (const i64 most : {0, 1, 5}) {
        for (const bool last : {false, true}) {
          algo::ends_of_groups(labels.data(), n, groups, most, last, marked.data());
          bool same = true;
          for (std::size_t i = 0; i < labels.size(); ++i) {
            const i64 k = last ? down[i] : up[i];
            same &= marked[i] == (k >= 0 && k < most ? 1 : 0);
          }
          CHECK(same);
        }
      }
    }
}

TEST(distinct_values) {
  for (const i64 n : kSizes)
    for (const i64 groups : {i64{1}, i64{40}, i64{50000}})
      for (const i64 span : {i64{3}, i64{5000}, i64{1} << 60}) {
        const auto labels = labels_of(n, groups, true, 5);
        std::mt19937_64 rng(6);
        std::vector<i64> whole(labels.size());
        std::vector<double> real(labels.size());
        for (std::size_t i = 0; i < whole.size(); ++i) {
          whole[i] = static_cast<i64>(rng() % static_cast<std::uint64_t>(span)) - 2;
          if (rng() % 11 == 0) whole[i] = kNaT;
          real[i] = whole[i] == kNaT ? kNaN : static_cast<double>(whole[i]);
          if (real[i] == 0 && rng() % 2) real[i] = -0.0;
        }
        const auto naive = [&](auto&& key, auto&& skip) {
          std::vector<std::set<decltype(key(std::size_t{0}))>> seen(static_cast<std::size_t>(groups));
          for (std::size_t i = 0; i < labels.size(); ++i)
            if (labels[i] >= 0 && !skip(i)) seen[static_cast<std::size_t>(labels[i])].insert(key(i));
          std::vector<i64> counts;
          for (const auto& s : seen) counts.push_back(static_cast<i64>(s.size()));
          return counts;
        };
        std::vector<i64> out(static_cast<std::size_t>(groups));
        const auto as_is = [&](std::size_t i) { return whole[i]; };
        algo::group_nunique(labels.data(), n, groups, algo::KeyKind::I64, whole.data(), out.data());
        CHECK(out == naive(as_is, [](std::size_t) { return false; }));
        algo::group_nunique(labels.data(), n, groups, algo::KeyKind::DateTime, whole.data(), out.data());
        CHECK(out == naive(as_is, [&](std::size_t i) { return whole[i] == kNaT; }));
        algo::group_nunique(labels.data(), n, groups, algo::KeyKind::Code, whole.data(), out.data());
        CHECK(out == naive(as_is, [&](std::size_t i) { return whole[i] < 0; }));
        algo::group_nunique(labels.data(), n, groups, algo::KeyKind::F64, real.data(), out.data());
        CHECK(out == naive([&](std::size_t i) { return real[i]; }, [&](std::size_t i) { return real[i] != real[i]; }));
      }
}

TEST(rows_that_repeat) {
  for (const i64 n : kSizes)
    for (const i64 span : {i64{1}, i64{60}, i64{1} << 40}) {
      const auto a = labels_of(n, span, true, 7), b = labels_of(n, 3, true, 8);
      std::mt19937_64 rng(9);
      std::vector<double> c(a.size());
      for (double& x : c) x = std::vector<double>{0.0, -0.0, kNaN, -kNaN, 2.5}[rng() % 5];
      using Row = std::vector<i64>;
      const auto row = [&](std::size_t i) { return Row{a[i], b[i], c[i] != c[i] ? 9 : static_cast<i64>(c[i] * 2)}; };
      std::map<Row, std::vector<std::size_t>> seen;
      for (std::size_t i = 0; i < a.size(); ++i) seen[row(i)].push_back(i);
      for (const auto keep : {algo::Repeats::ButFirst, algo::Repeats::ButLast, algo::Repeats::All}) {
        std::vector<std::uint8_t> expected(a.size(), 1), out(a.size());
        for (const auto& [key, rows] : seen) {
          if (keep == algo::Repeats::ButFirst) expected[rows.front()] = 0;
          else if (keep == algo::Repeats::ButLast) expected[rows.back()] = 0;
          else if (rows.size() == 1) expected[rows[0]] = 0;
        }
        CHECK(algo::repeated_rows({{algo::KeyKind::I64, a.data()}, {algo::KeyKind::Code, b.data()}, {algo::KeyKind::F64, c.data()}},
                                  n, keep, out.data()));
        CHECK(out == expected);
      }
    }
}

int main() { return test::run_all(); }
