// Plain C++ in packs of eight, which compilers turn into the vectors that
// every processor of the kind has: SSE2, or NEON on ARM.
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "copy.h"
#include "turbopan/simd.h"

namespace turbopan::simd {
namespace {

template <class T>
struct Eight {
  T v[8];
  static Eight load(const T* p) {
    Eight x;
    TURBOPAN_COPY(x.v, p, sizeof x.v);
    return x;
  }
  static Eight all(T value) {
    Eight x;
    for (T& i : x.v) i = value;
    return x;
  }
  void store(T* p) const { TURBOPAN_COPY(p, v, sizeof v); }
  void stream(T* p) const { store(p); }
};
inline void fence() {}
inline int ones(std::uint64_t x) { return std::popcount(x); }

template <class T, class F>
inline Eight<T> each(const Eight<T>& x, const Eight<T>& y, F f) {
  Eight<T> r;
  for (int i = 0; i < 8; ++i) r.v[i] = f(x.v[i], y.v[i]);
  return r;
}
using U = std::uint64_t;
template <class T>
using Free = std::conditional_t<std::is_same_v<T, double>, double, U>;  // integers wrap
template <class T>
inline Eight<T> operator+(const Eight<T>& x, const Eight<T>& y) {
  return each(x, y, [](T a, T b) { return static_cast<T>(static_cast<Free<T>>(a) + static_cast<Free<T>>(b)); });
}
template <class T>
inline Eight<T> operator-(const Eight<T>& x, const Eight<T>& y) {
  return each(x, y, [](T a, T b) { return static_cast<T>(static_cast<Free<T>>(a) - static_cast<Free<T>>(b)); });
}
template <class T>
inline Eight<T> operator*(const Eight<T>& x, const Eight<T>& y) {
  return each(x, y, [](T a, T b) { return static_cast<T>(static_cast<Free<T>>(a) * static_cast<Free<T>>(b)); });
}
inline Eight<double> operator/(const Eight<double>& x, const Eight<double>& y) {
  return each(x, y, [](double a, double b) { return a / b; });
}
inline Eight<double> least(const Eight<double>& x, const Eight<double>& y) {
  return each(x, y, [](double a, double b) { return b < a ? b : a; });
}
inline Eight<double> most(const Eight<double>& x, const Eight<double>& y) {
  return each(x, y, [](double a, double b) { return b > a ? b : a; });
}
inline Eight<double> root(const Eight<double>& x) {
  return each(x, x, [](double a, double) { return std::sqrt(a); });
}

template <Op op, class T>
inline bool holds(T x, T y);
template <Op op, class T>
inline unsigned bits(const Eight<T>& x, const Eight<T>& y) {
  unsigned r = 0;
  for (int i = 0; i < 8; ++i) r |= static_cast<unsigned>(holds<op>(x.v[i], y.v[i])) << i;
  return r;
}

std::int64_t keep_items(const void* pv, const std::uint8_t* pick, std::int64_t n, void* po) {
  const auto* v = static_cast<const std::uint64_t*>(pv);
  auto* out = static_cast<std::uint64_t*>(po);
  std::int64_t at = 0;
  for (std::int64_t i = 0; i < n; ++i) {  // no branch: a mask is often random
    out[at] = v[i];
    at += pick[i] != 0;
  }
  return at;
}

template <class T>
inline std::int64_t keep_eight(const T* v, unsigned m, T* out) {
  std::int64_t at = 0;
  for (unsigned i = 0; i < 8; ++i) {
    out[at] = v[i];
    at += m >> i & 1;
  }
  return at;
}

inline std::uint64_t inside(const std::uint8_t* v, std::uint8_t first, std::uint8_t span) {
  std::uint8_t in[64];
  for (int i = 0; i < 64; ++i) in[i] = static_cast<std::uint8_t>(v[i] - first) <= span;
  std::uint64_t r = 0;
  for (int k = 0; k < 8; ++k) {
    std::uint64_t eight = 0;  // byte i holds bit i, on any byte order
    for (int i = 0; i < 8; ++i) eight |= static_cast<std::uint64_t>(in[8 * k + i]) << (8 * i);
    r |= (eight * 0x0102040810204080ull >> 56) << (8 * k);
  }
  return r;
}

void unbits(const std::uint8_t* p, int width, std::int64_t n, std::uint32_t* out) {
  const std::uint32_t mask = (std::uint32_t{1} << width) - 1;
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t bit = i * width;
    std::uint32_t x;
    TURBOPAN_COPY(&x, p + bit / 8, sizeof x);
    out[i] = x >> (bit % 8) & mask;
  }
}
std::uint32_t slots(const std::int64_t* v, std::int64_t base, std::uint32_t top, std::int64_t n, std::uint32_t* out) {
  const auto from = static_cast<std::uint64_t>(base);
  std::uint32_t largest = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    const std::uint64_t x = static_cast<std::uint64_t>(v[i]) - from;
    const auto low = static_cast<std::uint32_t>(x);
    const std::uint32_t slot = (x >> 32) == 0 && low < top ? low : top;
    out[i] = slot;
    largest = slot > largest ? slot : largest;
  }
  return largest;
}

#include "loops.inl"

}  // namespace

extern const Loops kBasic;
constexpr Loops kTable = table("basic");
const Loops kBasic = kTable;

}  // namespace turbopan::simd
