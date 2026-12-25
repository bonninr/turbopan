// Two float64 numbers that go through the same steps at the same time: two
// columns whose running values each depend on the one before. Every processor
// of this kind has them, so nothing is chosen at run time.
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#define TURBOPAN_TWO_SSE2 1
#endif

// Steps of a loop that stay in it: a call for each would undo the gain.
#if defined(_MSC_VER)
#define TURBOPAN_INLINE __forceinline
#else
#define TURBOPAN_INLINE [[gnu::always_inline]] inline
#endif

namespace turbopan {

// A comparison gives a mask: all bits of a number set, or none.
struct Two {
#if defined(TURBOPAN_TWO_SSE2)
  __m128d x;
  Two() : x(_mm_setzero_pd()) {}
  Two(double v) : x(_mm_set1_pd(v)) {}  // NOLINT: a number stands for a pair of it
  explicit Two(__m128d v) : x(v) {}
  static Two of(double a, double b) { return Two(_mm_set_pd(b, a)); }
  double first() const { return _mm_cvtsd_f64(x); }
  double second() const { return _mm_cvtsd_f64(_mm_unpackhi_pd(x, x)); }

  friend Two operator+(Two a, Two b) { return Two(_mm_add_pd(a.x, b.x)); }
  friend Two operator-(Two a, Two b) { return Two(_mm_sub_pd(a.x, b.x)); }
  friend Two operator-(Two a) { return Two(_mm_xor_pd(a.x, _mm_set1_pd(-0.0))); }
  friend Two operator*(Two a, Two b) { return Two(_mm_mul_pd(a.x, b.x)); }
  friend Two operator/(Two a, Two b) { return Two(_mm_div_pd(a.x, b.x)); }
  friend Two operator&(Two a, Two b) { return Two(_mm_and_pd(a.x, b.x)); }
  friend Two operator|(Two a, Two b) { return Two(_mm_or_pd(a.x, b.x)); }
  friend Two operator==(Two a, Two b) { return Two(_mm_cmpeq_pd(a.x, b.x)); }
  friend Two operator!=(Two a, Two b) { return Two(_mm_cmpneq_pd(a.x, b.x)); }
  friend Two operator<(Two a, Two b) { return Two(_mm_cmplt_pd(a.x, b.x)); }
  friend Two operator>(Two a, Two b) { return Two(_mm_cmpgt_pd(a.x, b.x)); }
  friend Two operator>=(Two a, Two b) { return Two(_mm_cmpge_pd(a.x, b.x)); }
  // b where the mask is not set, else 0.
  friend Two without(Two mask, Two b) { return Two(_mm_andnot_pd(mask.x, b.x)); }
  // a > b ? a : b and a < b ? a : b, of each number.
  friend Two larger(Two a, Two b) { return Two(_mm_max_pd(a.x, b.x)); }
  friend Two smaller(Two a, Two b) { return Two(_mm_min_pd(a.x, b.x)); }
  friend Two root(Two a) { return Two(_mm_sqrt_pd(a.x)); }
  // One bit per number of a mask.
  friend int bits(Two mask) { return _mm_movemask_pd(mask.x); }
#else
  double a, b;
  Two() : a(0), b(0) {}
  Two(double v) : a(v), b(v) {}  // NOLINT: a number stands for a pair of it
  static Two of(double a, double b) {
    Two r;
    r.a = a, r.b = b;
    return r;
  }
  double first() const { return a; }
  double second() const { return b; }

  static double mask(bool on) { return std::bit_cast<double>(on ? ~std::uint64_t{0} : std::uint64_t{0}); }
  static std::uint64_t word(double v) { return std::bit_cast<std::uint64_t>(v); }
  static double number(std::uint64_t v) { return std::bit_cast<double>(v); }
  friend Two operator+(Two x, Two y) { return of(x.a + y.a, x.b + y.b); }
  friend Two operator-(Two x, Two y) { return of(x.a - y.a, x.b - y.b); }
  friend Two operator-(Two x) { return of(-x.a, -x.b); }
  friend Two operator*(Two x, Two y) { return of(x.a * y.a, x.b * y.b); }
  friend Two operator/(Two x, Two y) { return of(x.a / y.a, x.b / y.b); }
  friend Two operator&(Two x, Two y) { return of(number(word(x.a) & word(y.a)), number(word(x.b) & word(y.b))); }
  friend Two operator|(Two x, Two y) { return of(number(word(x.a) | word(y.a)), number(word(x.b) | word(y.b))); }
  friend Two operator==(Two x, Two y) { return of(mask(x.a == y.a), mask(x.b == y.b)); }
  friend Two operator!=(Two x, Two y) { return of(mask(x.a != y.a), mask(x.b != y.b)); }
  friend Two operator<(Two x, Two y) { return of(mask(x.a < y.a), mask(x.b < y.b)); }
  friend Two operator>(Two x, Two y) { return of(mask(x.a > y.a), mask(x.b > y.b)); }
  friend Two operator>=(Two x, Two y) { return of(mask(x.a >= y.a), mask(x.b >= y.b)); }
  friend Two without(Two m, Two y) { return of(number(~word(m.a) & word(y.a)), number(~word(m.b) & word(y.b))); }
  friend Two larger(Two x, Two y) { return of(x.a > y.a ? x.a : y.a, x.b > y.b ? x.b : y.b); }
  friend Two smaller(Two x, Two y) { return of(x.a < y.a ? x.a : y.a, x.b < y.b ? x.b : y.b); }
  friend Two root(Two x) { return of(std::sqrt(x.a), std::sqrt(x.b)); }
  friend int bits(Two m) { return static_cast<int>(word(m.a) >> 63 | word(m.b) >> 63 << 1); }
#endif

  // a where the mask is set, else b.
  friend Two pick(Two mask, Two a, Two b) { return (mask & a) | without(mask, b); }
  // Neither missing nor infinite.
  friend Two present(Two v) { return v - v == Two(0.0); }
  // 1 or -1, with the sign of each number.
  friend Two sign(Two v) { return (v & Two(-0.0)) | Two(1.0); }
};

// Row i of two columns.
inline Two load_two(const double* a, const double* b, std::int64_t i) { return Two::of(a[i], b[i]); }
inline void store_two(Two v, double* a, double* b, std::int64_t i) {
  a[i] = v.first();
  b[i] = v.second();
}

}  // namespace turbopan
