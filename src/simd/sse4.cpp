// For x86-64-v2: SSE4.2 and POPCNT. Not tested yet, so only TURBOPAN_SIMD=sse4
// gets here.
#include <nmmintrin.h>

#include <cstdint>
#include <limits>
#include <type_traits>

#include "copy.h"
#include "turbopan/simd.h"

namespace turbopan::simd {
namespace {

template <class T>
struct Eight;

template <>
struct Eight<double> {
  __m128d a, b, c, d;
  static Eight load(const double* p) { return {_mm_loadu_pd(p), _mm_loadu_pd(p + 2), _mm_loadu_pd(p + 4), _mm_loadu_pd(p + 6)}; }
  static Eight all(double x) {
    const __m128d v = _mm_set1_pd(x);
    return {v, v, v, v};
  }
  void store(double* p) const { _mm_storeu_pd(p, a), _mm_storeu_pd(p + 2, b), _mm_storeu_pd(p + 4, c), _mm_storeu_pd(p + 6, d); }
  void stream(double* p) const { _mm_stream_pd(p, a), _mm_stream_pd(p + 2, b), _mm_stream_pd(p + 4, c), _mm_stream_pd(p + 6, d); }
};
template <>
struct Eight<std::int64_t> {
  __m128i a, b, c, d;
  static __m128i get(const std::int64_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
  static __m128i* at(std::int64_t* p) { return reinterpret_cast<__m128i*>(p); }
  static Eight load(const std::int64_t* p) { return {get(p), get(p + 2), get(p + 4), get(p + 6)}; }
  void store(std::int64_t* p) const {
    _mm_storeu_si128(at(p), a), _mm_storeu_si128(at(p + 2), b), _mm_storeu_si128(at(p + 4), c), _mm_storeu_si128(at(p + 6), d);
  }
  void stream(std::int64_t* p) const {
    _mm_stream_si128(at(p), a), _mm_stream_si128(at(p + 2), b), _mm_stream_si128(at(p + 4), c), _mm_stream_si128(at(p + 6), d);
  }
};
using D = Eight<double>;
using I = Eight<std::int64_t>;
inline void fence() { _mm_sfence(); }
inline int ones(std::uint64_t x) { return static_cast<int>(_mm_popcnt_u64(x)); }

template <class V, class F>
inline V each(const V& x, const V& y, F f) {
  return {f(x.a, y.a), f(x.b, y.b), f(x.c, y.c), f(x.d, y.d)};
}
inline D operator+(const D& x, const D& y) { return each(x, y, [](__m128d p, __m128d q) { return _mm_add_pd(p, q); }); }
inline D operator-(const D& x, const D& y) { return each(x, y, [](__m128d p, __m128d q) { return _mm_sub_pd(p, q); }); }
inline D operator*(const D& x, const D& y) { return each(x, y, [](__m128d p, __m128d q) { return _mm_mul_pd(p, q); }); }
inline D operator/(const D& x, const D& y) { return each(x, y, [](__m128d p, __m128d q) { return _mm_div_pd(p, q); }); }
inline D least(const D& x, const D& y) { return each(x, y, [](__m128d p, __m128d q) { return _mm_min_pd(q, p); }); }
inline D most(const D& x, const D& y) { return each(x, y, [](__m128d p, __m128d q) { return _mm_max_pd(q, p); }); }
inline D root(const D& x) { return each(x, x, [](__m128d p, __m128d) { return _mm_sqrt_pd(p); }); }

inline I operator+(const I& x, const I& y) { return each(x, y, [](__m128i p, __m128i q) { return _mm_add_epi64(p, q); }); }
inline I operator-(const I& x, const I& y) { return each(x, y, [](__m128i p, __m128i q) { return _mm_sub_epi64(p, q); }); }
// low * low + ((high * low + low * high) << 32)
inline I operator*(const I& x, const I& y) {
  return each(x, y, [](__m128i p, __m128i q) {
    const __m128i cross = _mm_mullo_epi32(p, _mm_shuffle_epi32(q, 0xB1));
    const __m128i high = _mm_slli_epi64(_mm_add_epi32(cross, _mm_srli_epi64(cross, 32)), 32);
    return _mm_add_epi64(_mm_mul_epu32(p, q), high);
  });
}

inline unsigned mask(__m128d x) { return static_cast<unsigned>(_mm_movemask_pd(x)); }
inline unsigned mask(__m128i x) { return mask(_mm_castsi128_pd(x)); }
template <class V, class F>
inline unsigned gather(const V& x, const V& y, F f) {
  return mask(f(x.a, y.a)) | mask(f(x.b, y.b)) << 2 | mask(f(x.c, y.c)) << 4 | mask(f(x.d, y.d)) << 6;
}

template <Op op>
inline unsigned bits(const D& x, const D& y) {
  if constexpr (op == Op::Eq) return gather(x, y, [](__m128d p, __m128d q) { return _mm_cmpeq_pd(p, q); });
  if constexpr (op == Op::Ne) return gather(x, y, [](__m128d p, __m128d q) { return _mm_cmpneq_pd(p, q); });
  if constexpr (op == Op::Lt) return gather(x, y, [](__m128d p, __m128d q) { return _mm_cmplt_pd(p, q); });
  if constexpr (op == Op::Le) return gather(x, y, [](__m128d p, __m128d q) { return _mm_cmple_pd(p, q); });
  if constexpr (op == Op::Gt) return bits<Op::Lt>(y, x);
  if constexpr (op == Op::Ge) return bits<Op::Le>(y, x);
}
template <Op op>
inline unsigned bits(const I& x, const I& y) {
  if constexpr (op == Op::Eq) return gather(x, y, [](__m128i p, __m128i q) { return _mm_cmpeq_epi64(p, q); });
  if constexpr (op == Op::Gt) return gather(x, y, [](__m128i p, __m128i q) { return _mm_cmpgt_epi64(p, q); });
  if constexpr (op == Op::Lt) return bits<Op::Gt>(y, x);
  if constexpr (op == Op::Ne) return bits<Op::Eq>(x, y) ^ 0xFF;
  if constexpr (op == Op::Le) return bits<Op::Gt>(x, y) ^ 0xFF;
  if constexpr (op == Op::Ge) return bits<Op::Gt>(y, x) ^ 0xFF;
}

#include "moves.inl"

template <class T>
inline __m128i get(const T* p) {
  return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}
template <class T>
inline void put(T* p, __m128i x) {
  _mm_storeu_si128(reinterpret_cast<__m128i*>(p), x);
}

inline std::int64_t keep_eight(const std::int64_t* v, unsigned m, std::int64_t* out) {
  std::int64_t at = 0;
  for (int k = 0; k < 8; k += 2, m >>= 2) {
    put(out + at, _mm_shuffle_epi8(get(v + k), get(kMoves.of8[m & 3])));
    at += kCount[m & 3];
  }
  return at;
}
inline std::int64_t keep_eight(const std::uint32_t* v, unsigned m, std::uint32_t* out) {
  const __m128i low = _mm_shuffle_epi8(get(v), get(kMoves.of4[m & 15])), high = _mm_shuffle_epi8(get(v + 4), get(kMoves.of4[m >> 4]));
  put(out, low);
  put(out + kCount[m & 15], high);
  return kCount[m & 15] + kCount[m >> 4];
}

inline std::uint64_t inside(const std::uint8_t* v, std::uint8_t first, std::uint8_t span) {
  const __m128i from = _mm_set1_epi8(static_cast<char>(first)), last = _mm_set1_epi8(static_cast<char>(span));
  std::uint64_t r = 0;
  for (int k = 0; k < 64; k += 16) {
    const __m128i x = _mm_sub_epi8(get(v + k), from);
    r |= static_cast<std::uint64_t>(static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(x, last), last)))) << k;
  }
  return r;
}

// There is no shift by a different count per item: a product moves each number
// up to bit 7, from where all go down together. 25 + 7 bits just fit.
template <int W>
void unbits_of(const std::uint8_t* p, std::int64_t n, std::uint32_t* out) {
  static constexpr Spread<W> kSpread;
  __m128i pick[2], up[2];
  for (int h = 0; h < 2; ++h) {
    const std::int32_t* below = kSpread.below[h];
    pick[h] = get(kSpread.pick[h]);
    up[h] = _mm_setr_epi32(1 << (7 - below[0]), 1 << (7 - below[1]), 1 << (7 - below[2]), 1 << (7 - below[3]));
  }
  const __m128i mask = _mm_set1_epi32((1 << W) - 1);
  for (std::int64_t i = 0; i < n; i += 8, p += W)
    for (int h = 0; h < 2; ++h) {
      const __m128i x = _mm_mullo_epi32(_mm_shuffle_epi8(get(p + h * Spread<W>::kHalf), pick[h]), up[h]);
      put(out + i + 4 * h, _mm_and_si128(_mm_srli_epi32(x, 7), mask));
    }
}

std::uint32_t slots(const std::int64_t* v, std::int64_t base, std::uint32_t top, std::int64_t n, std::uint32_t* out) {
  const __m128i from = _mm_set1_epi64x(base), last = _mm_set1_epi32(static_cast<int>(top)), zero = _mm_setzero_si128();
  __m128i largest = zero;
  std::int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m128 a = _mm_castsi128_ps(_mm_sub_epi64(get(v + i), from)), b = _mm_castsi128_ps(_mm_sub_epi64(get(v + i + 2), from));
    const __m128i low = _mm_castps_si128(_mm_shuffle_ps(a, b, 0x88)), high = _mm_castps_si128(_mm_shuffle_ps(a, b, 0xDD));
    const __m128i slot = _mm_min_epu32(_mm_blendv_epi8(last, low, _mm_cmpeq_epi32(high, zero)), last);
    put(out + i, slot);
    largest = _mm_max_epu32(largest, slot);
  }
  std::uint32_t four[4], found = 0;
  put(four, largest);
  for (const std::uint32_t x : four) found = x > found ? x : found;
  for (; i < n; ++i) {
    out[i] = slot_of(v[i], base, top);
    found = out[i] > found ? out[i] : found;
  }
  return found;
}

#include "loops.inl"

}  // namespace

extern const Loops kSse4;
constexpr Loops kTable = table("sse4");
const Loops kSse4 = kTable;

}  // namespace turbopan::simd
