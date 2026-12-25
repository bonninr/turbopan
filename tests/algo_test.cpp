// Sort, hash, group-by, join and take kernels against naive references.
#include <turbopan/algo.h>
#include <turbopan/parallel.h>
#include <turbopan/simd.h>
#include "check.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace turbopan;

namespace {

using i64 = std::int64_t;
const std::vector<i64> kSizes = {1, 2, 47, 49, 1000, 20000, 300000, 1100000};
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// span 0: the full int64 range.
std::vector<i64> random_ints(i64 n, i64 span, unsigned seed = 1) {
  std::mt19937_64 rng(seed);
  std::vector<i64> v(static_cast<std::size_t>(n));
  for (i64& x : v) x = span ? static_cast<i64>(rng() % static_cast<std::uint64_t>(span)) - span / 2 : static_cast<i64>(rng());
  return v;
}

std::vector<double> random_doubles(i64 n, unsigned seed = 2) {
  std::mt19937_64 rng(seed);
  std::vector<double> v(static_cast<std::size_t>(n));
  for (double& x : v) {
    switch (rng() % 12) {
      case 0: x = kNaN; break;
      case 1: x = 0.0; break;
      case 2: x = -0.0; break;
      case 3: x = std::numeric_limits<double>::infinity(); break;
      case 4: x = -std::numeric_limits<double>::infinity(); break;
      default: x = static_cast<double>(static_cast<i64>(rng() % 2000) - 1000) / 8;
    }
  }
  return v;
}

template <class T>
void check_argsort(algo::KeyKind kind, const std::vector<T>& v) {
  for (const bool ascending : {true, false}) {
    for (const bool na_last : {true, false}) {
      std::vector<i64> expected(v.size()), actual(v.size());
      std::iota(expected.begin(), expected.end(), i64{0});
      std::stable_sort(expected.begin(), expected.end(), [&](i64 a, i64 b) {
        const T x = v[static_cast<std::size_t>(a)], y = v[static_cast<std::size_t>(b)];
        const bool nx = x != x, ny = y != y;
        if (nx || ny) return na_last ? !nx && ny : nx && !ny;
        return ascending ? x < y : x > y;
      });
      algo::argsort(kind, v.data(), static_cast<i64>(v.size()), ascending, na_last, actual.data());
      CHECK(actual == expected);
    }
  }
}

template <class T>
void check_factorize(algo::KeyKind kind, const std::vector<T>& v) {
  for (const bool sort : {true, false}) {
    std::map<T, i64> ids;  // -0.0 and 0.0 compare equal
    std::vector<T> order;
    for (const T x : v)
      if (x == x && ids.emplace(x, static_cast<i64>(order.size())).second) order.push_back(x);
    if (sort) {
      i64 next = 0;
      for (auto& [key, id] : ids) id = next++;
      std::sort(order.begin(), order.end());
    }
    std::vector<i64> codes(v.size());
    Buffer uniques;
    const i64 groups = algo::factorize(kind, v.data(), static_cast<i64>(v.size()), sort, codes.data(), uniques);
    CHECK_EQ(groups, static_cast<i64>(order.size()));
    const T* u = static_cast<const T*>(uniques.data());
    CHECK(std::equal(order.begin(), order.end(), u));
    bool same = true;
    for (std::size_t i = 0; i < v.size(); ++i) same &= codes[i] == (v[i] == v[i] ? ids.at(v[i]) : -1);
    CHECK(same);
  }
}

}  // namespace

TEST(parallel_run_more_tasks_than_threads) {
  std::vector<std::atomic<int>> hits(1000);
  parallel_run(1000, [&](int t) { ++hits[static_cast<std::size_t>(t)]; });
  CHECK(std::all_of(hits.begin(), hits.end(), [](const auto& h) { return h.load() == 1; }));
}

TEST(parallel_run_nested_and_throwing) {
  std::atomic<int> total{0};
  parallel_run(8, [&](int) { parallel_run(8, [&](int) { ++total; }); });
  CHECK_EQ(total.load(), 64);
  bool threw = false;
  try {
    parallel_run(16, [](int t) {
      if (t == 7) throw std::runtime_error("task");
    });
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  parallel_run(8, [&](int) { ++total; });
  CHECK_EQ(total.load(), 72);
}

TEST(argsort_matches_stable_sort) {
  for (const i64 n : kSizes) {
    check_argsort(algo::KeyKind::I64, random_ints(n, 0));
    check_argsort(algo::KeyKind::I64, random_ints(n, 100));
    check_argsort(algo::KeyKind::I64, std::vector<i64>(static_cast<std::size_t>(n), 5));
    check_argsort(algo::KeyKind::F64, random_doubles(n));
  }
}

TEST(argsort_datetime_missing) {
  const i64 nat = std::numeric_limits<i64>::min();
  const std::vector<i64> v = {3, nat, 1, nat, 2};
  std::vector<i64> out(5);
  algo::argsort(algo::KeyKind::DateTime, v.data(), 5, false, true, out.data());
  CHECK(out == (std::vector<i64>{0, 4, 2, 1, 3}));
  algo::argsort(algo::KeyKind::DateTime, v.data(), 5, true, false, out.data());
  CHECK(out == (std::vector<i64>{1, 3, 2, 4, 0}));
}

TEST(factorize_matches_map) {
  for (const i64 n : kSizes) {
    check_factorize(algo::KeyKind::I64, random_ints(n, 0));      // all distinct, hashed
    check_factorize(algo::KeyKind::I64, random_ints(n, 10));     // dense
    check_factorize(algo::KeyKind::I64, random_ints(n, 50000));  // dense, many groups
    auto sparse = random_ints(n, 3000);
    for (i64& x : sparse) x *= 1000000007;
    check_factorize(algo::KeyKind::I64, sparse);
    check_factorize(algo::KeyKind::F64, random_doubles(n));
  }
  check_factorize(algo::KeyKind::F64, std::vector<double>(100, kNaN));
}

TEST(group_aggregates) {
  using algo::Agg;
  for (const i64 n : kSizes) {
    for (const i64 ngroups : {i64{1}, i64{7}, i64{90000}}) {
      std::vector<i64> labels = random_ints(n, 2 * ngroups, 3);
      for (i64& l : labels) l = l < 0 ? (l % 8 == 0 ? -1 : l + ngroups) : l;  // some rows dropped
      std::vector<double> v = random_doubles(n);
      for (double& x : v)
        if (std::isinf(x)) x = 1;
      const std::vector<i64> iv = random_ints(n, 0);
      const auto g_size = static_cast<std::size_t>(ngroups);
      std::vector<std::vector<double>> members(g_size);
      std::vector<std::uint64_t> isum(g_size, 0);
      for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] < 0) continue;
        isum[static_cast<std::size_t>(labels[i])] += static_cast<std::uint64_t>(iv[i]);
        if (v[i] == v[i]) members[static_cast<std::size_t>(labels[i])].push_back(v[i]);
      }
      for (const Agg op : {Agg::Sum, Agg::Mean, Agg::Min, Agg::Max, Agg::Var, Agg::Std}) {
        std::vector<double> out(g_size);
        std::vector<i64> counts(g_size);
        CHECK(algo::group_agg(op, labels.data(), n, ngroups, v.data(), true, 1, 0, 1, out.data(), counts.data()));
        bool ok = true;
        for (std::size_t g = 0; g < g_size; ++g) {
          const auto& m = members[g];
          const double k = static_cast<double>(m.size());
          const double sum = std::accumulate(m.begin(), m.end(), 0.0);
          double ss = 0;
          for (const double x : m) ss += (x - sum / k) * (x - sum / k);
          double want = kNaN;
          if (op == Agg::Sum) want = sum;
          else if (op == Agg::Mean && !m.empty()) want = sum / k;
          else if (op == Agg::Min && !m.empty()) want = *std::min_element(m.begin(), m.end());
          else if (op == Agg::Max && !m.empty()) want = *std::max_element(m.begin(), m.end());
          else if (op == Agg::Var && k > 1) want = ss / (k - 1);
          else if (op == Agg::Std && k > 1) want = std::sqrt(ss / (k - 1));
          const bool same = want != want ? out[g] != out[g] : std::fabs(out[g] - want) <= 1e-9 * (1 + std::fabs(want));
          ok &= same && counts[g] == static_cast<i64>(m.size());
        }
        CHECK(ok);
      }
      std::vector<i64> iout(g_size), counts(g_size);
      CHECK(algo::group_agg(Agg::Sum, labels.data(), n, ngroups, iv.data(), false, 1, 0, 1, iout.data(), counts.data()));
      bool ok = true;
      for (std::size_t g = 0; g < g_size; ++g) ok &= iout[g] == static_cast<i64>(isum[g]);
      CHECK(ok);
    }
  }
}

TEST(group_sums_past_the_largest_number) {
  using algo::Agg;
  const double most = std::numeric_limits<double>::max(), inf = std::numeric_limits<double>::infinity();
  for (const i64 n : {i64{30}, i64{300000}}) {
    for (const i64 cols : {i64{1}, i64{3}}) {
      std::vector<i64> labels(static_cast<std::size_t>(n));
      for (std::size_t i = 0; i < labels.size(); ++i) labels[i] = static_cast<i64>(i % 3);
      std::vector<double> v(static_cast<std::size_t>(n * cols));
      for (std::size_t i = 0; i < v.size(); ++i) v[i] = i % 3 == 0 ? most : i % 3 == 1 ? -most : 1.0;
      std::vector<double> out(static_cast<std::size_t>(3 * cols));
      std::vector<i64> counts(out.size());
      CHECK(algo::group_agg(Agg::Sum, labels.data(), n, 3, v.data(), true, cols, 0, 1, out.data(), counts.data()));
      for (std::size_t g = 0; g < out.size(); g += 3) CHECK(out[g] == inf && out[g + 1] == -inf && out[g + 2] == static_cast<double>(n / 3));
      CHECK(algo::group_agg(Agg::Mean, labels.data(), n, 3, v.data(), true, cols, 0, 1, out.data(), counts.data()));
      for (std::size_t g = 0; g < out.size(); g += 3) CHECK(out[g] != out[g] && out[g + 1] != out[g + 1] && out[g + 2] == 1.0);
    }
  }
}

TEST(join_matches_nested_loop_order) {
  struct Shape {
    i64 nl, nr, span, scale;
  };
  const Shape shapes[] = {{1, 1, 1, 1}, {500, 300, 100, 1}, {100000, 50000, 200000, 1},
                          {100000, 40000, 60000, 1000000007}, {40, 100000, 100, 1},
                          {300000, 200000, 10000000, 1000000007}, {300000, 1000, 2000, 1000000007}};
  for (const Shape& s : shapes) {
    auto l = random_ints(s.nl, s.span, 5), r = random_ints(s.nr, s.span, 6);
    for (i64& x : l) x *= s.scale;
    for (i64& x : r) x *= s.scale;
    std::map<i64, std::vector<i64>> rows;
    for (std::size_t i = 0; i < r.size(); ++i) rows[r[i]].push_back(static_cast<i64>(i));
    for (const bool outer : {false, true}) {
      std::vector<i64> el, er;
      for (std::size_t i = 0; i < l.size(); ++i) {
        const auto it = rows.find(l[i]);
        if (it == rows.end()) {
          if (!outer) continue;
          el.push_back(static_cast<i64>(i));
          er.push_back(-1);
          continue;
        }
        for (const i64 j : it->second) {
          el.push_back(static_cast<i64>(i));
          er.push_back(j);
        }
      }
      Buffer li, ri;
      const i64 total = algo::join(algo::KeyKind::I64, l.data(), s.nl, r.data(), s.nr, outer, li, ri);
      CHECK_EQ(total, static_cast<i64>(el.size()));
      CHECK(std::equal(el.begin(), el.end(), static_cast<const i64*>(li.data())));
      CHECK(std::equal(er.begin(), er.end(), static_cast<const i64*>(ri.data())));
    }
  }
}

TEST(join_nan_matches_nan) {
  const std::vector<double> l = {kNaN, 0.0, 2}, r = {-0.0, kNaN, kNaN};
  Buffer li, ri;
  const i64 total = algo::join(algo::KeyKind::F64, l.data(), 3, r.data(), 3, true, li, ri);
  const std::vector<i64> el = {0, 0, 1, 2}, er = {1, 2, 0, -1};
  CHECK_EQ(total, i64{4});
  CHECK(std::equal(el.begin(), el.end(), static_cast<const i64*>(li.data())));
  CHECK(std::equal(er.begin(), er.end(), static_cast<const i64*>(ri.data())));
}

TEST(take_statuses) {
  const std::vector<std::int32_t> src = {10, 11, 12, 20, 21, 22};  // 2 x 3
  const std::int32_t fill = -7;
  std::vector<i64> idx = {2, 0};
  std::vector<std::int32_t> out(4);
  CHECK(algo::take(src.data(), 4, 2, 3, idx.data(), 2, true, &fill, out.data()) == algo::TakeStatus::Ok);
  CHECK(out == (std::vector<std::int32_t>{12, 10, 22, 20}));
  idx = {-1, 1};
  CHECK(algo::take(src.data(), 4, 2, 3, idx.data(), 2, true, &fill, out.data()) == algo::TakeStatus::Missing);
  CHECK(out == (std::vector<std::int32_t>{-7, 11, -7, 21}));
  CHECK(algo::take(src.data(), 4, 2, 3, idx.data(), 2, false, nullptr, out.data()) == algo::TakeStatus::OutOfBounds);
  idx = {0, 3};
  CHECK(algo::take(src.data(), 4, 2, 3, idx.data(), 2, true, &fill, out.data()) == algo::TakeStatus::OutOfBounds);
  idx = {1, 1};
  std::vector<std::int32_t> rows(6);
  CHECK(algo::take_records(src.data(), 12, 2, idx.data(), 2, rows.data()) == algo::TakeStatus::Ok);
  CHECK(rows == (std::vector<std::int32_t>{20, 21, 22, 20, 21, 22}));
  idx = {0, -1};
  CHECK(algo::take_records(src.data(), 12, 2, idx.data(), 2, rows.data()) == algo::TakeStatus::OutOfBounds);
}

TEST(dense_labels_finds_codes) {
  for (const i64 n : {i64{1}, i64{5000}, i64{300000}}) {
    for (const i64 groups : {i64{1}, i64{7}, i64{1000}, i64{65536}}) {
      if (groups > n) continue;
      std::mt19937_64 rng(4);
      std::vector<i64> v(static_cast<std::size_t>(n));
      for (i64 i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = i < groups ? i : static_cast<i64>(rng() % static_cast<std::uint64_t>(groups));
      std::shuffle(v.begin(), v.end(), rng);
      CHECK_EQ(algo::dense_labels(v.data(), n), groups);
      const std::size_t at = static_cast<std::size_t>(rng() % static_cast<std::uint64_t>(n));
      const i64 kept = v[at];
      for (const i64 other : {i64{-1}, groups + 1, i64{65536}, i64{1} << 40, std::numeric_limits<i64>::min()}) {
        v[at] = other;  // a value outside, or a gap before it
        CHECK_EQ(algo::dense_labels(v.data(), n), i64{-1});
      }
      v[at] = kept;
      // Two arrays are numbered together.
      const i64 half = n / 2;
      CHECK_EQ(algo::dense_labels(v.data(), half, v.data() + half, n - half), groups);
      std::vector<i64> more = {groups, groups + 1};
      CHECK_EQ(algo::dense_labels(v.data(), n, more.data(), 2), groups + 2 <= 65536 ? groups + 2 : i64{-1});
      CHECK_EQ(algo::dense_labels(v.data(), n, more.data() + 1, 1), i64{-1});
    }
  }
  CHECK_EQ(algo::dense_labels(nullptr, 0), i64{-1});
}

TEST(take_either_side) {
  for (const i64 n : {i64{1}, i64{1000}, i64{200000}}) {
    std::mt19937_64 rng(9);
    const std::vector<i64> left = random_ints(977, 0, 3), right = random_ints(31, 0, 4);
    std::vector<i64> li(static_cast<std::size_t>(n)), ri(li.size()), out(li.size()), expect(li.size());
    for (std::size_t k = 0; k < li.size(); ++k) {
      li[k] = rng() % 3 ? static_cast<i64>(rng() % left.size()) : -1;
      ri[k] = rng() % 4 ? static_cast<i64>(rng() % right.size()) : -1;
      expect[k] = li[k] >= 0 ? left[static_cast<std::size_t>(li[k])] : ri[k] >= 0 ? right[static_cast<std::size_t>(ri[k])] : 0;
    }
    CHECK(algo::take_either(left.data(), 977, li.data(), right.data(), 31, ri.data(), n, out.data()));
    CHECK(out == expect);
    const std::size_t at = static_cast<std::size_t>(rng() % static_cast<std::uint64_t>(n));
    li[at] = 977;
    CHECK(!algo::take_either(left.data(), 977, li.data(), right.data(), 31, ri.data(), n, out.data()));
    li[at] = -1;
    ri[at] = -2;
    CHECK(!algo::take_either(left.data(), 977, li.data(), right.data(), 31, ri.data(), n, out.data()));
    li[at] = -3;
    ri[at] = 0;
    CHECK(!algo::take_either(left.data(), 977, li.data(), right.data(), 31, ri.data(), n, out.data()));
  }
}

TEST(mask_kernels) {
  for (const i64 n : kSizes) {
    for (const i64 span : {i64{2}, i64{100}, i64{1000000}}) {
      const auto v = random_ints(n, 0), r = random_ints(n, span, 9);
      std::vector<std::uint8_t> mask(v.size());
      std::vector<i64> pos, kept;
      for (std::size_t i = 0; i < v.size(); ++i) {
        mask[i] = r[i] == 0 ? 1 : 0;
        if (!mask[i]) continue;
        pos.push_back(static_cast<i64>(i));
        kept.push_back(v[i]);
      }
      Buffer a, b;
      CHECK_EQ(algo::nonzero(mask.data(), n, a), static_cast<i64>(pos.size()));
      CHECK(std::equal(pos.begin(), pos.end(), static_cast<const i64*>(a.data())));
      CHECK_EQ(algo::filter8(v.data(), mask.data(), 1, n, b), static_cast<i64>(kept.size()));
      CHECK(std::equal(kept.begin(), kept.end(), static_cast<const i64*>(b.data())));
      auto two = v;  // two rows, the second one negated
      for (const i64 x : v) two.push_back(~x);
      for (std::size_t i = 0, m = kept.size(); i < m; ++i) kept.push_back(~kept[i]);
      CHECK_EQ(algo::filter8(two.data(), mask.data(), 2, n, b), static_cast<i64>(pos.size()));
      CHECK(std::equal(kept.begin(), kept.end(), static_cast<const i64*>(b.data())));
      // Columns apart, the visited one off the cache line.
      std::vector<algo::Filter8> columns = {{two.data(), false, nullptr}, {two.data() + n, true, nullptr}, {v.data(), false, nullptr}};
      std::vector<std::vector<i64>> outs(3, std::vector<i64>(pos.size() + 2, 9));
      std::atomic<i64> seen{0};
      const auto allocate = [&](i64 items) {
        CHECK_EQ(items, static_cast<i64>(pos.size()));
        for (std::size_t c = 0; c < 3; ++c) columns[c].out = outs[c].data() + c % 2;
        return true;
      };
      const auto visitor = [&]() -> algo::Filter8Visitor {
        return [&seen](const i64* items, i64 count) {
          for (i64 i = 0; i < count; ++i) seen += items[i] & 0xFF;
        };
      };
      CHECK_EQ(algo::filter8(columns, mask.data(), n, allocate, visitor), static_cast<i64>(pos.size()));
      i64 want = 0;
      for (std::size_t i = 0; i < pos.size(); ++i) want += ~kept[i] & 0xFF;
      CHECK_EQ(seen.load(), want);
      for (std::size_t c = 0; c < 3; ++c) {
        const auto first = kept.begin() + static_cast<i64>(c == 1 ? pos.size() : 0);
        CHECK(std::equal(first, first + static_cast<i64>(pos.size()), outs[c].begin() + c % 2));
        CHECK_EQ(outs[c][pos.size() + c % 2], 9);  // nothing written past the end
      }
      CHECK_EQ(algo::filter8(columns, mask.data(), n, [](i64) { return false; }, visitor), -1);
    }
  }
}

TEST(values_within_a_bound) {
  for (const i64 n : kSizes) {
    std::vector<double> v = random_doubles(n);
    std::vector<i64> w(v.size());
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = static_cast<i64>(i * 2654435761u % 1000) - 500;
    const double bound = n ? (v[0] == v[0] ? v[0] : 0.1) : 0.0;
    const i64 limit = n ? w[static_cast<std::size_t>(n / 2)] : 0;
    for (const bool above : {false, true}) {
      std::vector<i64> x, y;
      for (i64 i = 0; i < n; ++i) {
        const auto k = static_cast<std::size_t>(i);
        if (above ? v[k] >= bound : v[k] <= bound) x.push_back(i);
        if (above ? w[k] >= limit : w[k] <= limit) y.push_back(i);
      }
      CHECK(algo::within(v.data(), false, n, &bound, above) == x);
      CHECK(algo::within(w.data(), true, n, &limit, above) == y);
    }
  }
}

TEST(nan_skipping_reductions) {
  for (const i64 n : kSizes) {
    std::vector<double> v = random_doubles(n);
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    i64 count = 0;
    for (const double x : v) {
      if (x != x) continue;
      lo = std::min(lo, x);
      hi = std::max(hi, x);
      ++count;
    }
    CHECK_EQ(algo::nanmin(v.data(), n).count, count);
    if (count > 0) {
      CHECK_EQ(algo::nanmin(v.data(), n).value, lo);
      CHECK_EQ(algo::nanmax(v.data(), n).value, hi);
    }
    double sum = 0;
    for (double& x : v) {
      if (std::isinf(x)) x = 3;
      if (x == x) sum += x;
    }
    CHECK(std::fabs(algo::nansum(v.data(), n).value - sum) <= 1e-9 * (1 + std::fabs(sum)));
    CHECK_EQ(algo::nansum(v.data(), n).count, count);
  }
}

TEST(elementwise_scalar_broadcast) {
  for (const i64 n : kSizes) {
    const auto a = random_doubles(n);
    const double s = 1.25;
    Buffer out_buf(a.size() * 8), flag_buf(a.size());
    auto* out = static_cast<double*>(out_buf.data());
    auto* flags = static_cast<std::uint8_t*>(flag_buf.data());
    const int sub = static_cast<int>(simd::Op::Sub), lt = static_cast<int>(simd::Op::Lt);
    CHECK(algo::elementwise(sub, false, &s, true, a.data(), false, n, out));
    CHECK(algo::elementwise(lt, false, a.data(), false, &s, true, n, flags));
    bool ok = true;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const double want = s - a[i];
      ok &= want != want ? out[i] != out[i] : out[i] == want;
      ok &= flags[i] == (a[i] < s ? 1 : 0);
    }
    CHECK(ok);
  }
}

int main() { return test::run_all(); }

TEST(argsort_by_several_keys) {
  for (const i64 n : kSizes) {
    const std::vector<i64> a = random_ints(n, 10), b = random_ints(n, 0);
    const std::vector<double> c = random_doubles(n);
    const algo::SortKey keys[] = {{algo::KeyKind::I64, a.data(), true},
                                  {algo::KeyKind::F64, c.data(), false},
                                  {algo::KeyKind::I64, b.data(), true}};
    std::vector<i64> want(static_cast<std::size_t>(n)), got(want.size());
    for (std::size_t i = 0; i < want.size(); ++i) want[i] = static_cast<i64>(i);
    std::stable_sort(want.begin(), want.end(), [&](i64 x, i64 y) {
      const auto i = static_cast<std::size_t>(x), j = static_cast<std::size_t>(y);
      if (a[i] != a[j]) return a[i] < a[j];
      const bool ni = c[i] != c[i], nj = c[j] != c[j];
      if (ni != nj) return nj;  // missing values go last
      if (!ni && c[i] != c[j]) return c[i] > c[j];
      return b[i] < b[j];
    });
    algo::argsort_keys(keys, 3, n, true, got.data());
    CHECK(got == want);
  }
}

TEST(value_counts_orders) {
  const std::vector<i64> v = {7, 5, 7, 9, 5, 8};
  for (const auto& [order, u, c] : std::vector<std::tuple<algo::CountOrder, std::vector<i64>, std::vector<i64>>>{
           {algo::CountOrder::Appearance, {7, 5, 9, 8}, {2, 2, 1, 1}},
           {algo::CountOrder::Descending, {7, 5, 9, 8}, {2, 2, 1, 1}},
           {algo::CountOrder::Ascending, {9, 8, 7, 5}, {1, 1, 2, 2}}}) {
    Buffer uniques, counts;
    i64 missing = -1;
    CHECK_EQ(algo::value_counts(algo::KeyKind::I64, v.data(), 6, order, uniques, counts, missing), i64{4});
    CHECK_EQ(missing, i64{0});
    CHECK(std::equal(u.begin(), u.end(), static_cast<const i64*>(uniques.data())));
    CHECK(std::equal(c.begin(), c.end(), static_cast<const i64*>(counts.data())));
  }
}

TEST(take_columns_promotes_only_when_missing) {
  const std::vector<i64> src = {10, -20, 30};
  for (const bool missing : {false, true}) {
    const std::vector<i64> idx = {2, missing ? -1 : 0, 1};
    std::vector<i64> out(3);
    const algo::TakeColumn column{src.data(), out.data(), 8, 0, 'i'};
    const auto status = algo::take_columns(&column, 1, 3, idx.data(), 3, true);
    CHECK(status == (missing ? algo::TakeStatus::Missing : algo::TakeStatus::Ok));
    if (missing) {
      const double* d = reinterpret_cast<const double*>(out.data());
      CHECK(d[0] == 30.0 && d[1] != d[1] && d[2] == -20.0);
    } else {
      CHECK(out == (std::vector<i64>{30, 10, -20}));
    }
  }
}
