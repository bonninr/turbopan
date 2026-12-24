// Compact columns and scans against plain loops over the rows.
#include <turbopan/algo.h>
#include <turbopan/packed.h>
#include <turbopan/parallel.h>
#include <turbopan/scan.h>
#include <turbopan/simd.h>
#include "check.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace turbopan;
using namespace turbopan::algo;
using simd::Op;

namespace {

using i64 = std::int64_t;
using u64 = std::uint64_t;
using std::size_t;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
const std::vector<i64> kSizes = {1, 7, 1023, 1024, 1025, 5000, 70001, 300000};

bool same(double x, double y) { return std::bit_cast<i64>(x) == std::bit_cast<i64>(y) || (x != x && y != y); }

// Columns of many kinds, by number.
constexpr int kFloatKinds = 8, kIntKinds = 6;
std::vector<double> floats(int kind, i64 n, unsigned seed) {
  std::mt19937_64 random(seed * 97u + static_cast<unsigned>(kind));
  std::vector<double> v(static_cast<size_t>(n));
  const double odd[] = {kNaN, kInf, -kInf, 0.0, -0.0, 1e300, -1e300, 5e-324};
  for (size_t i = 0; i < v.size(); ++i) {
    const auto r = random();
    const double unit = static_cast<double>(r >> 11) * 0x1p-53;
    switch (kind) {
      case 0: v[i] = unit; break;
      case 1: v[i] = r % 9 == 0 ? odd[r / 9 % 8] : (unit - 0.5) * 100; break;
      case 2: v[i] = static_cast<double>(r % 20000) / 100; break;                   // prices
      case 3: v[i] = r % 11 == 0 ? kNaN : static_cast<double>(r % 200) - 100; break;  // small whole numbers
      case 4: v[i] = i / 1024 % 40 == 7 ? unit : static_cast<double>(r % 5000) / 10; break;  // blocks that do not fit
      case 5: v[i] = 3.25; break;
      case 6: v[i] = r % 10 == 0 ? kNaN : std::sin(static_cast<double>(r % 50)); break;  // few values
      default: v[i] = static_cast<double>(i) * 0.5 + unit; break;                      // ascending
    }
  }
  return v;
}
std::vector<i64> ints(int kind, i64 n, unsigned seed) {
  std::mt19937_64 random(seed * 89u + static_cast<unsigned>(kind));
  std::vector<i64> v(static_cast<size_t>(n));
  for (size_t i = 0; i < v.size(); ++i) {
    const auto r = random();
    switch (kind) {
      case 0: v[i] = static_cast<i64>(r % 100); break;
      case 1: v[i] = static_cast<i64>(r % 3000) - 1500; break;
      case 2: v[i] = static_cast<i64>(r); break;
      case 3: v[i] = i / 1024 % 50 == 3 && r % 2 ? static_cast<i64>(r) : static_cast<i64>(r % 200) + 1000000; break;
      case 4: v[i] = static_cast<i64>(r % 7) + (i64{1} << 62); break;  // float64 cannot tell these apart
      default: v[i] = static_cast<i64>(r % 100000) * 1000; break;
    }
  }
  return v;
}

// A row by row version of a scan.
struct Plain {
  const Scan& scan;
  std::vector<std::unordered_map<i64, i64>> rows_of;  // per join

  std::vector<i64> found(i64 i) const {
    std::vector<i64> f;
    for (size_t j = 0; j < scan.joins.size(); ++j) {
      const auto at = rows_of[j].find(whole(scan.joins[j].key, i, f));
      f.push_back(at == rows_of[j].end() ? -1 : at->second);
    }
    return f;
  }
  static i64 row(const Column& c, i64 i, const std::vector<i64>& f) {
    return c.join >= 0 ? f[static_cast<size_t>(c.join)] : c.rows ? c.rows[i] : i;
  }
  static i64 whole(const Column& c, i64 i, const std::vector<i64>& f) {
    const i64 r = row(c, i, f);
    return r < 0 ? 0 : static_cast<const i64*>(c.data)[r];
  }
  static double number(const Column& c, i64 i, const std::vector<i64>& f) {
    const i64 r = row(c, i, f);
    if (r < 0) return kNaN;
    return c.integer ? static_cast<double>(static_cast<const i64*>(c.data)[r]) : static_cast<const double*>(c.data)[r];
  }
  static double value(const Expression& e, i64 i, const std::vector<i64>& f) {
    std::vector<double> v;
    for (const Column& c : e.columns) v.push_back(number(c, i, f));
    for (const double s : e.scalars) v.push_back(s);
    for (const auto& s : e.steps) {
      const double x = v[static_cast<size_t>(s.a)], y = v[static_cast<size_t>(s.b)];
      v.push_back(s.op == 0 ? x + y : s.op == 1 ? x - y : s.op == 2 ? x * y : s.op == 3 ? x / y : compare(s.op, x, y));
    }
    return v.back();
  }
  template <class T>
  static bool compare(int op, T x, T y) {
    switch (static_cast<Op>(op)) {
      case Op::Eq: return x == y;
      case Op::Ne: return x != y;
      case Op::Lt: return x < y;
      case Op::Le: return x <= y;
      case Op::Gt: return x > y;
      default: return x >= y;
    }
  }
  static bool holds(const Condition& c, i64 i, const std::vector<i64>& f) {
    if (c.mask) return c.mask[i];
    if (c.expression) return value(*c.expression, i, f) != 0;
    return c.is_whole ? compare(c.op, whole(c.column, i, f), c.whole) : compare(c.op, number(c.column, i, f), c.bound);
  }
  bool keeps(i64 i, const std::vector<i64>& f) const {
    for (const Clause& clause : scan.where) {
      std::vector<bool> stack;
      for (const int step : clause.program) {
        if (step >= 0) {
          stack.push_back(holds(clause.conditions[static_cast<size_t>(step)], i, f));
        } else if (step == Clause::kNot) {
          stack.back() = !stack.back();
        } else {
          const bool top = stack.back();
          stack.pop_back();
          stack.back() = step == Clause::kAnd ? stack.back() && top : stack.back() || top;
        }
      }
      if (!stack.back()) return false;
    }
    for (size_t j = 0; j < scan.joins.size(); ++j)
      if (scan.joins[j].required && f[j] < 0) return false;
    return true;
  }
};

// Frames to scan: columns with their compact forms.
struct Source {
  std::vector<double> f;
  std::vector<i64> i;
  std::shared_ptr<const Codes> codes;
  std::shared_ptr<const Narrow> narrow;
  bool integer = false;

  Source(int kind, i64 n, unsigned seed) : integer(kind >= kFloatKinds) {
    if (integer) i = ints(kind - kFloatKinds, n, seed);
    else f = floats(kind, n, seed);
    codes = Codes::make(data(), integer, n);
    narrow = Narrow::make(data(), integer, n);
    if (!narrow && !integer) narrow = Narrow::make(codes);
  }
  const void* data() const { return integer ? static_cast<const void*>(i.data()) : f.data(); }
  Column column(bool packed) const { return {data(), integer, nullptr, packed ? narrow.get() : nullptr, -1}; }
};

double item(const Source& s, i64 row) {
  return s.integer ? static_cast<double>(s.i[static_cast<size_t>(row)]) : s.f[static_cast<size_t>(row)];
}

// Runs f with several numbers of threads.
template <class F>
void with_threads(F&& f) {
  for (const int threads : {1, 3, 0}) {
    set_num_threads(threads);
    f();
  }
  set_num_threads(0);
}

}  // namespace

TEST(codes_keep_the_order) {
  for (const i64 n : kSizes) {
    for (int kind = 0; kind < kFloatKinds + kIntKinds; ++kind) {
      const Source s(kind, n, 1);
      const auto& c = s.codes;
      const bool any = s.integer || std::any_of(s.f.begin(), s.f.end(), [](double x) { return std::isfinite(x); });
      if (!c) {
        CHECK(!any || n < 10);
        continue;
      }
      CHECK_EQ(c->size(), n);
      std::map<int, std::pair<double, double>> ends;
      std::map<int, i64> counts;
      bool right = true;
      for (i64 i = 0; i < n; ++i) {
        const int code = c->data()[i];
        const double x = item(s, i);
        right &= (code == Codes::kNan) == (x != x);
        right &= code >= c->least(i / kScanBlock) && code <= c->most(i / kScanBlock);
        ++counts[code];
        if (x != x) continue;
        const auto [at, fresh] = ends.emplace(code, std::pair{x, x});
        if (!fresh) at->second = {std::min(at->second.first, x), std::max(at->second.second, x)};
        if (c->floats()) right &= same(c->floats()[code], x);
      }
      CHECK(right);
      double last = -kInf;
      for (const auto& [code, e] : ends) {
        CHECK(e.first >= last);
        last = e.second;
      }
      for (const auto& [code, count] : counts) CHECK_EQ(c->count(code), count);
      if (kind == 5 || (kind == 6 && n > 5000) || (kind == 3 && n > 5000)) CHECK(c->floats() != nullptr);
      if (kind == 0 && n > 5000) CHECK(counts.size() > 100);  // all values take part
    }
  }
}

// Blocks in bits: every width, rare large values, NaN, sorted values.
TEST(bits_are_exact) {
  const char* const before = std::getenv("TURBOPAN_BITS");
  const std::string kept = before ? before : "";
  const auto wish = [](const char* how) {
#ifdef _WIN32
    _putenv_s("TURBOPAN_BITS", how);
#else
    setenv("TURBOPAN_BITS", how, 1);
#endif
  };
  int used = 0;
  std::mt19937_64 random(5);
  for (const i64 n : {i64{9}, i64{1024}, i64{70001}}) {
    for (int width = 9; width <= 31; ++width) {
      for (int kind = 0; kind < 8; ++kind) {
        const bool gaps = kind & 1, rare = kind & 2, rising = kind & 4;
        std::vector<i64> v(static_cast<size_t>(n));
        std::vector<double> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
          v[i] = static_cast<i64>(random() & ((u64{1} << width) - 1)) - 5000;
          if (rising) v[i] = static_cast<i64>(i << width) / n + static_cast<i64>(random() % 5);
          if (rare && random() % 97) v[i] = static_cast<i64>(random() % 700);
          f[i] = gaps && random() % 9 == 0 ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(v[i]) / 100;
        }
        wish("1");
        const auto ints = Narrow::make(v.data(), true, n), floats = Narrow::make(f.data(), false, n);
        wish("0");
        const auto bytes = Narrow::make(v.data(), true, n);
        CHECK(!bytes || !bytes->in_bits());
        bool right = true;
        std::vector<i64> w(1024);
        std::vector<std::uint32_t> o(1024);
        std::vector<double> x(1024);
        for (i64 at = 0; at < n; at += kScanBlock) {
          const i64 m = std::min(kScanBlock, n - at);
          if (ints && ints->holds(at)) {
            ints->ints(at, m, w.data());
            if (ints->whole()) ints->offsets(at, m, ints->least(), o.data());
            for (i64 i = 0; i < m; ++i) {
              const i64 want = v[static_cast<size_t>(at + i)];
              right &= w[static_cast<size_t>(i)] == want && ints->integer_at(at + i) == want;
              if (ints->whole()) right &= ints->least() + static_cast<i64>(o[static_cast<size_t>(i)]) == want;
            }
          }
          if (floats && floats->holds(at)) {
            floats->floats(at, m, x.data());
            for (i64 i = 0; i < m; ++i) {
              const i64 want = std::bit_cast<i64>(f[static_cast<size_t>(at + i)]);
              right &= std::bit_cast<i64>(x[static_cast<size_t>(i)]) == want && std::bit_cast<i64>(floats->float_at(at + i)) == want;
            }
          }
        }
        CHECK(right);
        used += (ints && ints->in_bits()) + (floats && floats->in_bits());
      }
    }
  }
  CHECK(used > 200);
  wish(kept.c_str());
}

TEST(narrow_columns_are_exact) {
  for (const i64 n : kSizes) {
    for (int kind = 0; kind < kFloatKinds + kIntKinds; ++kind) {
      const Source s(kind, n, 2);
      const auto& p = s.narrow;
      if (n >= 70001) {
        const int width = p ? p->width() : 0;
        const int want[] = {0, 0, 2, 1, 2, 1, 1, 0, 1, 2, 0, 1, 1, 4};
        CHECK_EQ(width, want[kind]);
        if (width != want[kind]) std::cerr << "  kind " << kind << ", width " << width << '\n';
      }
      if (!p) continue;
      CHECK_EQ(p->integer(), s.integer);
      i64 held = 0;
      bool right = true;
      std::vector<double> f(1024);
      std::vector<i64> w(1024);
      std::vector<std::uint32_t> o(1024);
      for (i64 at = 0; at < n; at += kScanBlock) {
        if (!p->holds(at)) continue;
        ++held;
        const i64 m = std::min(kScanBlock, n - at);
        if (s.integer) {
          p->ints(at, m, w.data());
          if (p->whole()) p->offsets(at, m, p->least(), o.data());
        } else {
          p->floats(at, m, f.data());
        }
        for (i64 i = 0; i < m; ++i) {
          const auto k = static_cast<size_t>(i);
          if (s.integer) {
            const i64 x = s.i[static_cast<size_t>(at + i)];
            right &= w[k] == x && p->integer_at(at + i) == x && x >= p->least() && x <= p->most();
            if (p->whole()) right &= p->least() + static_cast<i64>(o[k]) == x;
          } else {
            const double x = s.f[static_cast<size_t>(at + i)];
            right &= std::bit_cast<i64>(f[k]) == std::bit_cast<i64>(x) && same(p->float_at(at + i), x);
          }
        }
      }
      CHECK(right);
      CHECK(held * 16 >= (n + kScanBlock - 1) / kScanBlock * 15);
      CHECK_EQ(p->whole(), held == (n + kScanBlock - 1) / kScanBlock);
    }
  }
}

TEST(lookup_finds_rows) {
  for (const i64 n : kSizes) {
    std::vector<i64> keys(static_cast<size_t>(2 * n));
    std::iota(keys.begin(), keys.end(), i64{-5});
    std::shuffle(keys.begin(), keys.end(), std::mt19937_64(3));
    const std::vector<i64> missing(keys.begin() + n, keys.end());
    keys.resize(static_cast<size_t>(n));
    const auto t = Lookup::make(keys.data(), n);
    CHECK(t != nullptr);
    if (!t) continue;
    bool right = true;
    for (i64 i = 0; i < n; ++i) right &= t->row(keys[static_cast<size_t>(i)]) == i && t->row(missing[static_cast<size_t>(i)]) == -1;
    CHECK(right);
    CHECK_EQ(t->row(std::numeric_limits<i64>::min()), -1);
    CHECK_EQ(t->row(std::numeric_limits<i64>::max()), -1);
    CHECK_EQ(t->rows()[t->span()], -1);
    CHECK_EQ(t->full(), static_cast<i64>(t->span()) == n);
    if (n < 2) continue;
    keys.back() = keys.front();
    CHECK(!Lookup::make(keys.data(), n));
    keys.back() = std::numeric_limits<i64>::max();
    CHECK(!Lookup::make(keys.data(), n));
  }
}

TEST(columns_by_key) {
  for (const i64 n : kSizes) {
    std::vector<i64> keys(static_cast<size_t>(2 * n));
    std::iota(keys.begin(), keys.end(), i64{-5});
    std::shuffle(keys.begin(), keys.end(), std::mt19937_64(4));
    keys.resize(static_cast<size_t>(n));
    const auto t = Lookup::make(keys.data(), n);
    CHECK(t != nullptr);
    if (!t) continue;
    for (int kind = 0; kind < kFloatKinds + kIntKinds; ++kind) {
      const Source s(kind, n, 17);
      const auto b = ByKey::make(s.data(), s.integer, *t);
      bool near = true;
      if (s.integer) {
        const auto [least, most] = std::minmax_element(s.i.begin(), s.i.end());
        near = static_cast<u64>(*most) - static_cast<u64>(*least) < std::numeric_limits<std::uint32_t>::max();
      }
      CHECK_EQ(b != nullptr, near);
      if (!b) continue;
      CHECK(b->belongs(*t) && b->integer() == s.integer);
      bool right = true;
      for (i64 k = 0; k <= t->span(); ++k) {
        const i64 row = t->rows()[k];
        if (!s.integer) {
          right &= same(static_cast<const double*>(b->data())[k], row < 0 ? kNaN : s.f[static_cast<size_t>(row)]);
          continue;
        }
        const u64 x = b->width() == 1   ? static_cast<const std::uint8_t*>(b->data())[k]
                      : b->width() == 2 ? static_cast<const std::uint16_t*>(b->data())[k]
                                        : static_cast<const std::uint32_t*>(b->data())[k];
        const u64 none = (u64{1} << 8 * b->width()) - 1;
        right &= row < 0 ? x == none : x != none && b->least() + static_cast<i64>(x) == s.i[static_cast<size_t>(row)];
      }
      CHECK(right);
      if (s.integer) CHECK(b->least() == *std::min_element(s.i.begin(), s.i.end()) && b->most() == *std::max_element(s.i.begin(), s.i.end()));
    }
  }
}

TEST(comparisons_with_codes) {
  for (const i64 n : {i64{5}, i64{1024}, i64{70001}}) {
    for (int kind = 0; kind < kFloatKinds + kIntKinds; ++kind) {
      const Source s(kind, n, 4);
      std::vector<double> bounds = {0.0, -0.0, 0.5, kInf, -kInf, kNaN, 3.25, 1e301, -1e301, 0x1p62};
      std::vector<i64> wholes = {0, 1, (i64{1} << 62) + 3, std::numeric_limits<i64>::min(), std::numeric_limits<i64>::max()};
      std::mt19937_64 random(5);
      for (int k = 0; k < 6; ++k) {
        const auto at = static_cast<i64>(random() % static_cast<std::uint64_t>(n));
        bounds.push_back(item(s, at));
        if (s.integer) wholes.push_back(s.i[static_cast<size_t>(at)]);
      }
      const auto check = [&](Condition c) {
        const Column plain = s.column(false);
        for (const bool codes : {false, true}) {
          for (const bool packed : {false, true}) {
            c.column = s.column(packed);
            c.codes = codes ? s.codes.get() : nullptr;
            const Scan scan{n, {}, {Clause{{c}, {0}}}};
            std::vector<std::uint8_t> kept(static_cast<size_t>(n), 9);
            const i64 count = keep_rows(scan, kept.data());
            i64 want = 0;
            bool right = true;
            for (i64 i = 0; i < n; ++i) {
              const bool x = Plain::holds({plain, nullptr, c.op, c.whole, c.bound, c.is_whole, {}, nullptr}, i, {});
              want += x;
              right &= kept[static_cast<size_t>(i)] == x;
            }
            CHECK(right);
            CHECK_EQ(count, want);
            CHECK_EQ(keep_rows(scan), want);
          }
        }
      };
      for (int op = static_cast<int>(Op::Eq); op <= static_cast<int>(Op::Ge); ++op) {
        for (const double b : bounds) check({{}, nullptr, op, 0, b, false, {}, nullptr});
        if (s.integer)
          for (const i64 b : wholes) check({{}, nullptr, op, b, 0, true, {}, nullptr});
      }
    }
  }
}

TEST(scans_match_plain_loops) {
  std::mt19937_64 random(6);
  const auto pick = [&](auto n) { return static_cast<int>(random() % static_cast<std::uint64_t>(n)); };
  for (int round = 0; round < 260; ++round) {
    const i64 n = kSizes[static_cast<size_t>(round % 7)];
    std::vector<Source> s;
    for (int k = 0; k < 3; ++k) s.emplace_back(pick(kFloatKinds), n, static_cast<unsigned>(random()));
    for (const int kind : {0, 1, pick(kIntKinds)}) s.emplace_back(kFloatKinds + kind, n, static_cast<unsigned>(random()));
    // A joined frame of 3000 rows, or of all 4000 keys, and one more, joined by
    // a column of the first.
    const i64 m = round % 4 < 2 ? 3000 : 4000;
    std::vector<i64> keys(4000), more(100);
    std::iota(keys.begin(), keys.end(), i64{-2000});
    std::shuffle(keys.begin(), keys.end(), random);
    keys.resize(static_cast<size_t>(m));
    std::iota(more.begin(), more.end(), i64{0});
    std::shuffle(more.begin(), more.end(), random);
    const Source v(pick(kFloatKinds), m, static_cast<unsigned>(random())), w(kFloatKinds, m, static_cast<unsigned>(random())),
        x(pick(kFloatKinds), 100, static_cast<unsigned>(random()));
    const auto table = Lookup::make(keys.data(), m), other = Lookup::make(more.data(), 100);
    const auto v_by_key = ByKey::make(v.data(), false, *table), w_by_key = ByKey::make(w.data(), true, *table),
               x_by_key = ByKey::make(x.data(), false, *other);
    const bool ordered = round % 5 > 1;  // the joined columns by key as well
    std::vector<i64> rows(static_cast<size_t>(n));
    for (i64& r : rows) r = static_cast<i64>(random() % static_cast<std::uint64_t>(n + 1)) - 1;
    std::vector<i64> sure = rows;
    for (i64& r : sure) r = std::max<i64>(r, 0);
    std::vector<std::uint8_t> mask(static_cast<size_t>(n));
    for (auto& m : mask) m = random() % 3 ? static_cast<std::uint8_t>(1 + random() % 200) : 0;

    // One scan, made the plain way and with compact columns.
    const bool joined = round % 3 == 0, required = round % 2 == 0;
    const std::uint64_t seed = random();
    const auto build = [&](bool packed, std::vector<Output>& outputs, Column& key) {
      std::mt19937_64 same_every_time(seed);
      const auto choose = [&](int m) { return static_cast<int>(same_every_time() % static_cast<std::uint64_t>(m)); };
      Scan scan{n, {}, {}};
      const auto joined_column = [&](const Source& from, const std::shared_ptr<const ByKey>& by_key, int join, bool compact) -> Column {
        return {from.data(), from.integer, nullptr, compact ? from.narrow.get() : nullptr, join, compact && ordered ? by_key.get() : nullptr};
      };
      if (joined) {
        scan.joins.push_back({s[4].column(packed), table.get(), required});
        scan.joins.push_back({joined_column(w, w_by_key, 0, packed), other.get(), false});
      }
      const auto column = [&]() -> Column {
        Column c = s[static_cast<size_t>(choose(6))].column(packed);
        const int how = choose(8);
        if (how == 0) c.rows = c.integer ? sure.data() : rows.data();
        if (joined && how == 1) c = joined_column(v, v_by_key, 0, packed);
        if (joined && how == 2) c = joined_column(x, x_by_key, 1, packed);
        return c;
      };
      const auto expression = [&](bool test) {
        Expression e;
        const int columns = 1 + choose(3), steps = (test ? 1 : 0) + choose(4);
        for (int k = 0; k < columns; ++k) e.columns.push_back(column());
        if (!steps) e.columns.resize(1);
        else if (choose(2)) e.scalars.push_back(choose(100) * 0.25);
        for (int k = 0; k < steps; ++k) {
          const int given = static_cast<int>(e.columns.size() + e.scalars.size()) + k;
          e.steps.push_back({test && k + 1 == steps ? 4 + choose(6) : choose(4), k ? given - 1 : choose(given), choose(given)});
        }
        return e;
      };
      for (int k = choose(4); k > 0; --k) {
        Clause clause;
        const int conditions = 1 + choose(3);
        for (int j = 0; j < conditions; ++j) {
          Condition c;
          const int how = choose(6);
          if (how == 0) {
            c.mask = mask.data();
          } else if (how == 1) {
            c.expression = expression(true);
          } else {
            const auto at = static_cast<size_t>(choose(6));
            c.column = s[at].column(packed);
            c.op = 4 + choose(6);
            c.bound = item(s[at], choose(static_cast<int>(n)));
            if (s[at].integer && choose(2)) c.is_whole = true, c.whole = s[at].i[static_cast<size_t>(choose(static_cast<int>(n)))];
            const bool coded = choose(4) > 0;
            if (packed && coded) c.codes = s[at].codes.get();
            if (how == 2) c.column = column(), c.codes = nullptr, c.is_whole = c.is_whole && c.column.integer;
          }
          clause.conditions.push_back(c);
          clause.program.push_back(j);
          if (choose(4) == 0) clause.program.push_back(Clause::kNot);
          if (j) clause.program.push_back(choose(2) ? Clause::kAnd : Clause::kOr);
        }
        scan.where.push_back(std::move(clause));
      }
      for (int k = 1 + choose(3); k > 0; --k) outputs.push_back({expression(false), static_cast<Agg>(choose(4))});
      key = s[static_cast<size_t>(3 + choose(2))].column(packed);
      if (joined && required && choose(2)) key = joined_column(w, w_by_key, 0, packed);
      if (choose(6) == 0) key.rows = key.join < 0 ? sure.data() : nullptr;
      return scan;
    };

    std::vector<Output> outputs, packed_outputs;
    Column key, packed_key;
    const Scan scan = build(false, outputs, key), packed = build(true, packed_outputs, packed_key);
    Plain plain{scan, {}};
    if (joined) {
      plain.rows_of.resize(2);
      for (size_t i = 0; i < keys.size(); ++i) plain.rows_of[0][keys[i]] = static_cast<i64>(i);
      for (size_t i = 0; i < more.size(); ++i) plain.rows_of[1][more[i]] = static_cast<i64>(i);
    }
    std::vector<std::vector<i64>> found;
    std::vector<i64> kept;
    std::vector<std::uint8_t> flags(static_cast<size_t>(n));
    for (i64 i = 0; i < n; ++i) {
      found.push_back(plain.found(i));
      if (!plain.keeps(i, found.back())) continue;
      flags[static_cast<size_t>(i)] = 1;
      kept.push_back(i);
    }

    with_threads([&] {
      std::vector<std::vector<Total>> totals;
      std::vector<std::vector<i64>> bits;
      for (const auto& [q, outs, by] : {std::tuple{&scan, &outputs, &key}, std::tuple{&packed, &packed_outputs, &packed_key}}) {
        std::vector<std::uint8_t> got(static_cast<size_t>(n), 9);
        CHECK_EQ(keep_rows(*q, got.data()), static_cast<i64>(kept.size()));
        CHECK(got == flags);

        std::vector<Output> plain_outputs = *outs;
        for (Output& o : plain_outputs)
          if (o.op == Agg::Mean) o.op = Agg::Sum;
        std::vector<Total> t;
        CHECK(reduce(*q, plain_outputs, t));
        for (size_t c = 0; c < t.size(); ++c) {
          const Expression& e = outputs[c].value;
          const bool whole = e.steps.empty() && e.columns[0].integer;
          double sum = 0, lo = kInf, hi = -kInf;
          i64 total = 0, least = std::numeric_limits<i64>::max(), most = std::numeric_limits<i64>::min(), count = 0;
          for (const i64 i : kept) {
            const auto& f = found[static_cast<size_t>(i)];
            if (whole) {
              const i64 y = Plain::whole(e.columns[0], i, f);
              total = static_cast<i64>(static_cast<std::uint64_t>(total) + static_cast<std::uint64_t>(y));
              least = std::min(least, y), most = std::max(most, y);
              ++count;
            } else if (const double y = Plain::value(e, i, f); y == y) {
              sum += y, lo = std::min(lo, y), hi = std::max(hi, y);
              ++count;
            }
          }
          const Agg op = plain_outputs[c].op;
          CHECK_EQ(t[c].count, count);
          if (whole) CHECK_EQ(t[c].whole, op == Agg::Sum ? total : op == Agg::Min ? least : most);
          else if (op != Agg::Sum) CHECK(t[c].value == (op == Agg::Min ? lo : hi));
          else if (!count) CHECK_EQ(t[c].value, 0.0);
          else if (std::max(-lo, hi) < 1e200) CHECK(std::fabs(t[c].value - sum) <= 1e-9 * (1 + std::max(-lo, hi)) * static_cast<double>(count));
        }
        totals.push_back(t);

        Buffer groups;
        std::vector<Buffer> out;
        std::vector<Output> by_group = *outs;
        by_group.push_back({{{s[2].column(q == &packed)}, {}, {}}, round % 2 ? Agg::First : Agg::Last});
        by_group.push_back({{{s[5].column(q == &packed)}, {}, {}}, round % 4 < 2 ? Agg::First : Agg::Last});
        CHECK(group(*q, *by, by_group, groups, out));
        std::map<i64, std::vector<i64>> members;
        for (const i64 i : kept) members[Plain::whole(key, i, found[static_cast<size_t>(i)])].push_back(i);
        CHECK_EQ(groups.size(), members.size() * 8);
        CHECK_EQ(out.size(), by_group.size());
        if (groups.size() != members.size() * 8 || out.size() != by_group.size()) continue;
        size_t g = 0;
        bool right = true;
        for (const auto& [k, in] : members) {
          right &= static_cast<const i64*>(groups.data())[g] == k;
          for (size_t c = 0; c < by_group.size(); ++c) {
            const Expression& e = c < outputs.size() ? outputs[c].value : by_group[c].value;
            const Agg op = by_group[c].op;
            const bool whole = e.steps.empty() && e.columns[0].integer;
            if (whole && op != Agg::Mean) {
              const i64 y = static_cast<const i64*>(out[c].data())[g];
              std::vector<i64> all;
              for (const i64 i : in) all.push_back(Plain::whole(e.columns[0], i, found[static_cast<size_t>(i)]));
              i64 sum = 0;
              for (const i64 z : all) sum = static_cast<i64>(static_cast<std::uint64_t>(sum) + static_cast<std::uint64_t>(z));
              right &= y == (op == Agg::Sum     ? sum
                             : op == Agg::Min   ? *std::min_element(all.begin(), all.end())
                             : op == Agg::Max   ? *std::max_element(all.begin(), all.end())
                             : op == Agg::First ? all.front()
                                                : all.back());
            } else {
              const double y = static_cast<const double*>(out[c].data())[g];
              std::vector<double> all;
              for (const i64 i : in)
                if (const double z = Plain::value(e, i, found[static_cast<size_t>(i)]); z == z) all.push_back(z);
              if (all.empty()) {
                right &= op == Agg::Sum ? y == 0 : y != y;
                continue;
              }
              double sum = 0, size = 0;
              for (const double z : all) sum += z, size += std::fabs(z);
              if (op == Agg::Mean) sum /= static_cast<double>(all.size());
              if (op == Agg::Sum || op == Agg::Mean) right &= !(size < 1e200) || std::fabs(y - sum) <= 1e-9 * (1 + size);
              else right &= y == (op == Agg::Min     ? *std::min_element(all.begin(), all.end())
                                  : op == Agg::Max   ? *std::max_element(all.begin(), all.end())
                                  : op == Agg::First ? all.front()
                                                     : all.back());
            }
          }
          ++g;
        }
        CHECK(right);
        std::vector<i64> all;
        for (const Buffer& b : out) all.insert(all.end(), static_cast<const i64*>(b.data()), static_cast<const i64*>(b.data()) + g);
        bits.push_back(all);
      }
      // The compact columns change no bit.
      bool equal = totals.size() == 2;
      for (size_t c = 0; equal && c < totals[0].size(); ++c)
        equal = same(totals[0][c].value, totals[1][c].value) && totals[0][c].whole == totals[1][c].whole;
      CHECK(equal);
      CHECK(bits.size() == 2 && (bits[0] == bits[1] || std::equal(bits[0].begin(), bits[0].end(), bits[1].begin(), bits[1].end(), [](i64 a, i64 b) {
        return a == b || same(std::bit_cast<double>(a), std::bit_cast<double>(b));
      })));
    });
  }
}

TEST(groups_in_the_order_of_a_column) {
  std::mt19937_64 random(7);
  for (int round = 0; round < 160; ++round) {
    const i64 n = kSizes[static_cast<size_t>(round % 7)];
    const Source by(static_cast<int>(random() % (kFloatKinds + kIntKinds)), n, static_cast<unsigned>(random())), k(kFloatKinds + round % 2, n, 8),
        a(1, n, static_cast<unsigned>(random())), b(kFloatKinds + 2, n, 9), c(0, n, 10);
    const bool ascending = round % 4 < 2, last = round % 8 < 4;
    const Clause half{{Condition{c.column(true), c.codes.get(), static_cast<int>(Op::Gt), 0, 0.5, false, {}, nullptr}}, {0}};
    Scan scan{n, {}, {}};
    if (round % 3) scan.where.push_back(half);
    std::vector<i64> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), i64{0});
    std::stable_sort(order.begin(), order.end(), [&](i64 i, i64 j) {
      const auto p = static_cast<size_t>(i), q = static_cast<size_t>(j);
      if (by.integer) return ascending ? by.i[p] < by.i[q] : by.i[p] > by.i[q];
      const double x = by.f[p], y = by.f[q];
      if (x != x || y != y) return x == x && y != y;
      return ascending ? x < y : x > y;
    });
    std::map<i64, std::pair<double, i64>> want;
    std::map<i64, std::pair<bool, bool>> seen;
    if (last) std::reverse(order.begin(), order.end());
    for (const i64 i : order) {
      const auto p = static_cast<size_t>(i);
      if (round % 3 && !(c.f[p] > 0.5)) continue;
      auto& [x, y] = want.emplace(k.i[p], std::pair{kNaN, i64{0}}).first->second;
      auto& [sx, sy] = seen[k.i[p]];
      if (!sx && a.f[p] == a.f[p]) x = a.f[p], sx = true;
      if (!sy) y = b.i[p], sy = true;
    }
    with_threads([&] {
      for (const bool packed : {false, true}) {
        if (packed && !by.codes) continue;
        Buffer groups;
        std::vector<Buffer> out;
        CHECK(group_in_order(scan, k.column(packed), {by.column(false), packed ? by.codes.get() : nullptr, ascending}, last,
                             {a.column(false), b.column(false)}, groups, out));
        CHECK_EQ(groups.size(), want.size() * 8);
        if (groups.size() != want.size() * 8) continue;
        size_t g = 0;
        bool right = true;
        for (const auto& [key, v] : want) {
          right &= static_cast<const i64*>(groups.data())[g] == key && same(static_cast<const double*>(out[0].data())[g], v.first) &&
                   static_cast<const i64*>(out[1].data())[g] == v.second;
          ++g;
        }
        CHECK(right);
      }
      const i64 numbers = by.integer ? n : n - static_cast<i64>(std::count_if(by.f.begin(), by.f.end(), [](double x) { return x != x; }));
      if (last) return;
      for (const i64 count : {i64{1}, i64{100}, numbers, numbers + 1}) {
        if (count < 1 || count > n) continue;
        std::vector<i64> rows(static_cast<size_t>(count));
        if (by.codes) {
          const bool done = first_in_order(by.data(), by.integer, n, by.codes.get(), ascending, count, rows.data());
          CHECK_EQ(done, count <= numbers);
          if (done) CHECK(std::equal(rows.begin(), rows.end(), order.begin()));
        }
        rows.assign(rows.size(), -1);
        const bool done = first_in_order(by.data(), by.integer, n, nullptr, ascending, count, rows.data());
        CHECK(!done || count <= numbers);
        CHECK(done || count > numbers || count * 16 * num_threads() > n);
        if (done) CHECK(std::equal(rows.begin(), rows.end(), order.begin()));
      }
    });
  }
}

TEST(expressions_give_columns) {
  for (const i64 n : {i64{1}, i64{1023}, i64{1024}, i64{5000}, i64{(1 << 20) + 77}}) {
    const Source a(1, n, 11), b(0, n, 12), k(kFloatKinds, n, 13);
    // ((a * 2.5) + b) / k - (a * 2.5): step 0 has two readers
    Expression e{{a.column(false), b.column(false), k.column(true)}, {2.5}, {{2, 0, 3}, {0, 4, 1}, {3, 5, 2}, {1, 6, 4}}};
    Buffer out(static_cast<size_t>(n * 8)), flags(static_cast<size_t>(n));
    CHECK(evaluate(e, n, out.data()));
    const auto* got = static_cast<const double*>(out.data());
    bool right = true;
    for (i64 i = 0; i < n; ++i) right &= same(got[i], Plain::value(e, i, {}));
    CHECK(right);
    std::vector<Total> total;
    CHECK(reduce({n, {}, {}}, {{e, Agg::Sum}}, total));
    const Reduced whole = nansum(got, n);
    CHECK_EQ(total[0].count, whole.count);
    CHECK(same(total[0].value, whole.value));
    e.steps.push_back({6, 7, 1});
    CHECK(evaluate(e, n, flags.data()));
    CHECK(!reduce({n, {}, {}}, {{e, Agg::Sum}}, total));
    for (i64 i = 0; i < n; ++i) right &= static_cast<const std::uint8_t*>(flags.data())[i] == (got[i] < b.f[static_cast<size_t>(i)]);
    CHECK(right);
    e.steps = {{0, 0, 9}};
    CHECK(!evaluate(e, n, out.data()));
  }
}

TEST(wrong_scans_are_refused) {
  const Source a(0, 100, 14), k(kFloatKinds, 100, 15);
  const Condition c{a.column(false), nullptr, static_cast<int>(Op::Lt), 0, 0.5, false, {}, nullptr};
  CHECK_EQ(keep_rows({100, {}, {Clause{{c}, {1}}}}), -1);
  CHECK_EQ(keep_rows({100, {}, {Clause{{c}, {0, Clause::kAnd}}}}), -1);
  CHECK_EQ(keep_rows({100, {}, {Clause{{c, c}, {0, 1}}}}), -1);
  CHECK_EQ(keep_rows({100, {}, {Clause{{c}, {}}}}), -1);
  Condition bad = c;
  bad.is_whole = true;
  CHECK_EQ(keep_rows({100, {}, {Clause{{bad}, {0}}}}), -1);
  bad = c;
  bad.column.join = 0;
  CHECK_EQ(keep_rows({100, {}, {Clause{{bad}, {0}}}}), -1);
  bad = c;
  bad.op = 2;
  CHECK_EQ(keep_rows({100, {}, {Clause{{bad}, {0}}}}), -1);
  Buffer groups;
  std::vector<Buffer> out;
  CHECK(!group({100, {}, {}}, a.column(false), {{{{a.column(false)}, {}, {}}, Agg::Sum}}, groups, out));
  CHECK(!group({100, {}, {}}, k.column(false), {{{{a.column(false)}, {}, {}}, Agg::Var}}, groups, out));
  CHECK(!group({100, {}, {}}, k.column(false), {}, groups, out));
  const Source wide(kFloatKinds + 2, 5000, 16);
  CHECK(!group({5000, {}, {}}, wide.column(false), {{{{wide.column(false)}, {}, {}}, Agg::Sum}}, groups, out));
  // A key that a sample misses.
  std::vector<i64> keys(300000, 5);
  keys[1234] = 30000;
  CHECK(group({300000, {}, {}}, {keys.data(), true, nullptr, nullptr, -1}, {{{{{keys.data(), true, nullptr, nullptr, -1}}, {}, {}}, Agg::Sum}}, groups, out));
  CHECK_EQ(groups.size(), size_t{16});
  keys[1234] = i64{1} << 40;
  CHECK(!group({300000, {}, {}}, {keys.data(), true, nullptr, nullptr, -1}, {{{{{keys.data(), true, nullptr, nullptr, -1}}, {}, {}}, Agg::Sum}}, groups, out));
}

int main() { return test::run_all(); }
