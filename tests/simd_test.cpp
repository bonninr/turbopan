// Every version of the loops against plain C++, bit for bit.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "check.h"
#include "turbopan/simd.h"

using namespace turbopan::simd;
using i64 = std::int64_t;

namespace {

const i64 kSizes[] = {0, 1, 7, 8, 9, 31, 32, 33, 64, 100, 1000, 1027, (1 << 20) + 13};

template <class T>
bool same(const std::vector<T>& x, const std::vector<T>& y) {
  return x.empty() || !std::memcmp(x.data(), y.data(), x.size() * sizeof(T));
}

template <class T>
std::vector<T> numbers(i64 n, unsigned seed) {
  std::mt19937_64 random(seed);
  std::vector<T> v(static_cast<std::size_t>(n));
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN(), kInf = std::numeric_limits<double>::infinity();
  for (T& x : v) {
    const auto r = random();
    if constexpr (std::is_same_v<T, double>) {
      const double odd[] = {kNan, kInf, -kInf, 0.0, -0.0};
      x = r % 16 < 5 ? odd[r % 16] : r % 16 < 9 ? 1.0 : static_cast<double>(static_cast<i64>(r)) * 1e-9;
    } else {
      x = r % 4 == 0 ? static_cast<T>(r % 3) : static_cast<T>(r);
    }
  }
  return v;
}

double calc(int op, double x, double y) { return op == 0 ? x + y : op == 1 ? x - y : op == 2 ? x * y : x / y; }
i64 calc(int op, i64 x, i64 y) {
  const auto a = static_cast<std::uint64_t>(x), b = static_cast<std::uint64_t>(y);
  return static_cast<i64>(op == 0 ? a + b : op == 1 ? a - b : a * b);
}
template <class T>
bool holds(int op, T x, T y) {
  return op == 4 ? x == y : op == 5 ? x != y : op == 6 ? x < y : op == 7 ? x <= y : op == 8 ? x > y : x >= y;
}

template <class T>
void check_binary(const Binary* table) {
  for (const i64 n : kSizes) {
    const auto a = numbers<T>(n + 1, 1), b = numbers<T>(n + 1, 2);
    for (int op = 0; op < kOps; ++op) {
      if (!table[op]) continue;
      for (const std::size_t shift : {0, 1}) {  // also off the cache line
        const T *x = a.data() + shift, *y = b.data() + 1 - shift;
        if (compares(op)) {
          std::vector<std::uint8_t> got(static_cast<std::size_t>(n) + 1, 9), want = got;
          for (i64 i = 0; i < n; ++i) want[static_cast<std::size_t>(i)] = holds(op, x[i], y[i]);
          table[op](x, y, got.data(), n);
          CHECK(same(got, want));
        } else {
          std::vector<T> got(static_cast<std::size_t>(n) + 2, T(9)), want = got;
          for (i64 i = 0; i < n; ++i) want[static_cast<std::size_t>(i) + shift] = calc(op, x[i], y[i]);
          table[op](x, y, got.data() + shift, n);
          if constexpr (std::is_same_v<T, double>) {  // the sign of a NaN is open
            for (auto* v : {&got, &want})
              for (T& i : *v)
                if (i != i) i = std::numeric_limits<double>::quiet_NaN();
          }
          CHECK(same(got, want));
        }
      }
    }
  }
}

template <class F>
std::vector<std::uint64_t> bits_of(i64 n, F&& f) {
  std::vector<std::uint64_t> out(static_cast<std::size_t>((n + 63) / 64));
  for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) out[i / 64] |= static_cast<std::uint64_t>(f(i)) << (i % 64);
  return out;
}

template <class T, class Table>
void check_bits(const Table& table, i64 n) {
  const auto v = numbers<T>(n, 6);
  for (const T bound : {T(0), T(1), T(-5), n ? v[static_cast<std::size_t>(n / 2)] : T(2)})
    for (int op = 4; op < kOps; ++op) {
      std::vector<std::uint64_t> got(static_cast<std::size_t>((n + 63) / 64), 9);
      table[op - 4](v.data(), &bound, n, got.data());
      CHECK(got == bits_of(n, [&](std::size_t i) { return holds(op, v[i], bound); }));
    }
}

template <class U>
void check_narrow(const Loops& l, int width, i64 n) {
  std::mt19937_64 random(7);
  std::vector<U> v(static_cast<std::size_t>(n) + 64);
  constexpr U kMissing = sizeof(U) == 4 ? static_cast<U>(0x7FFFFFFF) : std::numeric_limits<U>::max();
  for (U& x : v) x = random() % 8 ? static_cast<U>(random()) : kMissing;
  const auto size = static_cast<std::size_t>(n);
  std::vector<i64> wide(size), wide_want(size);
  l.widen[width](v.data(), -77, n, wide.data());
  for (std::size_t i = 0; i < size; ++i) wide_want[i] = static_cast<i64>(v[i]) - 77;
  CHECK(wide == wide_want);
  std::vector<std::uint32_t> at(size), at_want(size);
  l.offsets[width](v.data(), 1000, n, at.data());
  for (std::size_t i = 0; i < size; ++i) at_want[i] = v[i] + 1000u;
  CHECK(at == at_want);
  if constexpr (sizeof(U) == 4)
    for (U& x : v) x &= 0x7FFFFFFF;
  std::vector<double> f(size), f_want(size);
  l.decimals[width](v.data(), -5000, 100, n, f.data());
  for (std::size_t i = 0; i < size; ++i)
    f_want[i] = v[i] == kMissing ? std::numeric_limits<double>::quiet_NaN() : (-5000 + static_cast<double>(v[i])) / 100;
  CHECK(same(f, f_want));
  if constexpr (sizeof(U) == 1) {
    for (const auto& [first, last] : {std::pair{0, 255}, std::pair{10, 20}, std::pair{200, 200}, std::pair{255, 255}, std::pair{9, 3}}) {
      std::vector<std::uint64_t> got((size + 63) / 64, 9);
      l.between(v.data(), static_cast<std::uint8_t>(first), static_cast<std::uint8_t>(last), n, got.data());
      CHECK(got == bits_of(n, [&, a = first, b = last](std::size_t i) { return v[i] >= a && v[i] <= b; }));
    }
  }
}

// Blocks of bits, as the scans use them.
void check_blocks(const Loops& l) {
  std::mt19937_64 random(13);
  constexpr i64 kWords = 16, kItems = 64 * kWords;
  std::vector<std::uint32_t> v(kItems + 8);
  for (auto& x : v) x = static_cast<std::uint32_t>(random());
  for (int part = 0; part <= 8; ++part) {
    std::vector<std::uint64_t> bits(kWords), more(kWords);
    for (auto* words : {&bits, &more})
      for (auto& word : *words)
        for (int i = 0; i < 64; ++i) word |= static_cast<std::uint64_t>(static_cast<int>(random() % 8) < part) << i;
    if (part == 4) bits[3] = ~std::uint64_t{0}, bits[5] = 0;
    for (const i64 n : {kItems, i64{1000}, i64{7}, i64{0}}) {
      std::vector<std::uint32_t> got(kItems + 8, 9), want;
      std::vector<std::uint64_t> in = bits;
      for (i64 i = 0; i < kItems; ++i)
        if (i >= n) in[static_cast<std::size_t>(i / 64)] &= ~(std::uint64_t{1} << i % 64);
        else if (in[static_cast<std::size_t>(i / 64)] >> i % 64 & 1) want.push_back(v[static_cast<std::size_t>(i)]);
      CHECK_EQ(l.keep_bits32(v.data(), in.data(), n, got.data()), static_cast<i64>(want.size()));
      got.resize(want.size());
      CHECK(got == want);
    }
    std::vector<std::uint16_t> at(kItems + 8, 9), at_want;
    for (i64 i = 0; i < kItems; ++i)
      if (bits[static_cast<std::size_t>(i / 64)] >> i % 64 & 1) at_want.push_back(static_cast<std::uint16_t>(i));
    CHECK_EQ(l.places(bits.data(), kWords, at.data()), static_cast<i64>(at_want.size()));
    at.resize(at_want.size());
    CHECK(at == at_want);
    std::vector<std::uint64_t> both = bits;
    i64 count = 0;
    for (std::size_t w = 0; w < both.size(); ++w)
      for (int i = 0; i < 64; ++i) count += static_cast<i64>(bits[w] >> i & more[w] >> i & 1);
    CHECK_EQ(l.both(both.data(), more.data(), kWords), count);
    for (std::size_t w = 0; w < both.size(); ++w) CHECK(both[w] == (bits[w] & more[w]));
  }
  constexpr i64 kLow = std::numeric_limits<i64>::min(), kHigh = std::numeric_limits<i64>::max();
  for (const i64 n : {i64{0}, i64{1}, i64{7}, i64{8}, i64{1000}, i64{1024}})
    for (const i64 base : {i64{0}, i64{-3}, i64{1} << 40, kLow, kHigh - 10})
      for (const std::uint32_t most : {0u, 9u, 70000u, 0x7FFFFFFFu, 0xFFFFFFFEu}) {
        std::vector<i64> keys(static_cast<std::size_t>(n));
        for (i64& x : keys) {
          const i64 near[] = {base, static_cast<i64>(static_cast<std::uint64_t>(base) + most), static_cast<i64>(static_cast<std::uint64_t>(base) - 1),
                              static_cast<i64>(static_cast<std::uint64_t>(base) + random() % (std::uint64_t{most} + 3)), kLow, kHigh,
                              static_cast<i64>(random()), static_cast<i64>(static_cast<std::uint64_t>(base) + (std::uint64_t{1} << 32))};
          x = near[random() % (n > 8 && n % 3 ? 8 : 4)];
        }
        std::vector<std::uint32_t> got(keys.size(), 9), want(keys.size());
        std::uint32_t largest = 0;
        for (std::size_t i = 0; i < keys.size(); ++i) {
          const std::uint64_t d = static_cast<std::uint64_t>(keys[i]) - static_cast<std::uint64_t>(base);
          want[i] = d < most ? static_cast<std::uint32_t>(d) : most;
          largest = std::max(largest, want[i]);
        }
        CHECK_EQ(l.slots(keys.data(), base, most, n, got.data()), largest);
        CHECK(got == want);
      }
}

void check_unbits(const Loops& l) {
  std::mt19937_64 random(11);
  for (int width = 1; width <= 25; ++width) {
    constexpr i64 kItems = 1024;
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(kItems / 8 * width) + 16);
    std::vector<std::uint32_t> want(kItems), got(kItems, 9);
    for (std::size_t i = 0; i < want.size(); ++i) {
      want[i] = static_cast<std::uint32_t>(random()) & ((1u << width) - 1);
      if (random() % 16 == 0) want[i] = (1u << width) - 1;
      for (int k = 0; k < width; ++k) {
        const std::size_t bit = i * static_cast<std::size_t>(width) + static_cast<std::size_t>(k);
        packed[bit / 8] = static_cast<std::uint8_t>(packed[bit / 8] | (want[i] >> k & 1) << bit % 8);
      }
    }
    l.unbits(packed.data(), width, kItems, got.data());
    CHECK(got == want);
  }
}

void check(const char* name) {
  const Loops* l = loops_named(name);
  if (l) check_unbits(*l), check_blocks(*l);
  if (!l) {
    std::cout << "        " << name << " is not available here\n";
    return;
  }
  const Loops& basic = *loops_named("basic");
  check_binary<double>(l->f64);
  check_binary<i64>(l->i64);
  for (const i64 n : kSizes) {
    std::vector<double> v = numbers<double>(n, 3), w = numbers<double>(n, 4);
    std::vector<double> got(v.size()), want(v.size());
    for (double& x : v) x = std::fabs(x);
    l->sqrt(v.data(), got.data(), n);
    for (std::size_t i = 0; i < v.size(); ++i) want[i] = std::sqrt(v[i]);
    CHECK(same(got, want));
    std::vector<float> f(v.begin(), v.end());
    std::vector<std::uint8_t> nans(v.size()), nans_want(v.size());
    l->isnan32(f.data(), nans.data(), n);
    for (std::size_t i = 0; i < f.size(); ++i) nans_want[i] = f[i] != f[i];
    CHECK(same(nans, nans_want));
    for (auto* x : {&v, &w})
      for (double& i : *x)
        if (!std::isfinite(i)) i = 0.1;
    // The same sum on every processor.
    CHECK_EQ(l->sum(v.data(), n), basic.sum(v.data(), n));
    CHECK_EQ(l->dot(v.data(), w.data(), n), basic.dot(v.data(), w.data(), n));
    double total = 0, size = 0, lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (const double x : w) total += x, size += std::fabs(x), lo = std::fmin(lo, x), hi = std::fmax(hi, x);
    CHECK(std::fabs(l->sum(w.data(), n) - total) <= 1e-12 * size);
    CHECK_EQ(l->min(w.data(), n), lo);
    CHECK_EQ(l->max(w.data(), n), hi);
    for (const unsigned part : {0u, 1u, 50u, 99u, 100u}) {
      std::mt19937 random(part);
      std::vector<std::uint8_t> pick(v.size());
      std::vector<double> kept(v.size()), kept_want;
      for (std::size_t i = 0; i < v.size(); ++i) {
        pick[i] = random() % 100 < part ? static_cast<std::uint8_t>(1 + random() % 255) : 0;
        if (pick[i]) kept_want.push_back(w[i]);
      }
      const i64 count = l->keep(w.data(), pick.data(), n, kept.data());
      CHECK_EQ(count, static_cast<i64>(kept_want.size()));
      kept.resize(kept_want.size());
      CHECK(same(kept, kept_want));
      const std::vector<std::uint64_t> bits = bits_of(n, [&](std::size_t i) { return pick[i] != 0; });
      std::vector<std::uint64_t> got_bits(bits.size(), 9);
      l->bits(pick.data(), n, got_bits.data());
      CHECK(got_bits == bits);
      kept.assign(v.size(), 0);
      CHECK_EQ(l->keep_bits(w.data(), bits.data(), n, kept.data()), count);
      kept.resize(kept_want.size());
      CHECK(same(kept, kept_want));
    }
    check_bits<double>(l->f64_where, n);
    check_bits<i64>(l->i64_where, n);
    check_narrow<std::uint8_t>(*l, 0, n);
    check_narrow<std::uint16_t>(*l, 1, n);
    check_narrow<std::uint32_t>(*l, 2, n);
    std::vector<double> x = numbers<double>(n, 5);
    std::vector<std::int32_t> bin(x.size()), bin_want(x.size());
    for (const double scale : {0.5, 1e-9, 1e300}) {
      l->bins(x.data(), -3.5, scale, 1000, n, bin.data());
      for (std::size_t i = 0; i < x.size(); ++i) {
        const double at = (x[i] - -3.5) * scale;
        bin_want[i] = x[i] != x[i] ? 1001 : at >= 1000 ? 1000 : at > 0 ? static_cast<std::int32_t>(at) : 0;
      }
      CHECK(bin == bin_want);
    }
  }
}

}  // namespace

TEST(basic) { check("basic"); }
TEST(avx2) { check("avx2"); }
TEST(avx512) { check("avx512"); }
// Those for SSE4 and NEON are not run here yet, and nothing takes them by itself.
TEST(in_use) {
  CHECK(loops_named(loops().name) == &loops());
  if (!std::getenv("TURBOPAN_SIMD"))
    for (const char* untested : {"sse4", "neon"}) CHECK(std::strcmp(loops().name, untested) != 0);
}

int main() { return test::run_all(); }
