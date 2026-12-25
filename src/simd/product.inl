// Products of matrices of 64-bit whole numbers, for the instructions that the
// file including this is compiled for; quicker where all items fit 32 bits.
#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "simd/product.h"

namespace turbopan::simd::TURBOPAN_PRODUCT {
namespace {

#ifdef __AVX2__
using V = __m256i;
inline V zero() { return _mm256_setzero_si256(); }
inline V load(const void* p) { return _mm256_loadu_si256(static_cast<const V*>(p)); }
inline void store(void* p, V v) { _mm256_storeu_si256(static_cast<V*>(p), v); }
inline V all8(std::uint64_t v) { return _mm256_set1_epi64x(static_cast<long long>(v)); }
inline V add4(V a, V b) { return _mm256_add_epi32(a, b); }
inline V add8(V a, V b) { return _mm256_add_epi64(a, b); }
inline V times4(V a, V b) { return _mm256_mullo_epi32(a, b); }
inline V times_low(V a, V b) { return _mm256_mul_epu32(a, b); }
inline V times_signed(V a, V b) { return _mm256_mul_epi32(a, b); }
inline V halves_swapped(V a) { return _mm256_shuffle_epi32(a, 0xB1); }
inline V high(V a) { return _mm256_slli_epi64(a, 32); }
#else
using V = __m128i;
inline V zero() { return _mm_setzero_si128(); }
inline V load(const void* p) { return _mm_loadu_si128(static_cast<const V*>(p)); }
inline void store(void* p, V v) { _mm_storeu_si128(static_cast<V*>(p), v); }
inline V all8(std::uint64_t v) { return _mm_set1_epi64x(static_cast<long long>(v)); }
inline V add4(V a, V b) { return _mm_add_epi32(a, b); }
inline V add8(V a, V b) { return _mm_add_epi64(a, b); }
inline V times4(V a, V b) { return _mm_mullo_epi32(a, b); }
inline V times_low(V a, V b) { return _mm_mul_epu32(a, b); }
inline V times_signed(V a, V b) { return _mm_mul_epi32(a, b); }
inline V halves_swapped(V a) { return _mm_shuffle_epi32(a, 0xB1); }
inline V high(V a) { return _mm_slli_epi64(a, 32); }
#endif

// Tiles of kRows by two vectors: out += a @ b along k items.
struct Narrow {
  using T = std::uint64_t;
  static constexpr std::int64_t kRows = 6;
  static V all(T v) { return all8(v); }
  static V add(V a, V b) { return add8(a, b); }
  static V step(V sum, V a, V b) { return add8(sum, times_signed(a, b)); }
};
struct Wide {
  using T = std::uint64_t;
  static constexpr std::int64_t kRows = 3;
};

template <class K>
void tile(std::int64_t k, const typename K::T* a, const typename K::T* b, typename K::T* out, std::int64_t row) {
  constexpr std::int64_t w = sizeof(V) / sizeof(typename K::T);
  if constexpr (K::kRows == 6) {
    V c00 = zero(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00, c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
    for (std::int64_t i = 0; i < k; ++i, a += 6, b += 2 * w) {
      const V x = load(b), y = load(b + w);
      V v = K::all(a[0]);
      c00 = K::step(c00, v, x), c01 = K::step(c01, v, y);
      v = K::all(a[1]);
      c10 = K::step(c10, v, x), c11 = K::step(c11, v, y);
      v = K::all(a[2]);
      c20 = K::step(c20, v, x), c21 = K::step(c21, v, y);
      v = K::all(a[3]);
      c30 = K::step(c30, v, x), c31 = K::step(c31, v, y);
      v = K::all(a[4]);
      c40 = K::step(c40, v, x), c41 = K::step(c41, v, y);
      v = K::all(a[5]);
      c50 = K::step(c50, v, x), c51 = K::step(c51, v, y);
    }
    const auto put = [&](std::int64_t r, V x, V y) {
      typename K::T* to = out + r * row;
      store(to, K::add(load(to), x));
      store(to + w, K::add(load(to + w), y));
    };
    put(0, c00, c01), put(1, c10, c11), put(2, c20, c21), put(3, c30, c31), put(4, c40, c41), put(5, c50, c51);
  } else {
    // The low halves make 64 bits each; the mixed products count from bit 32
    // on, so that their sums need no more than 32.
    V l00 = zero(), l01 = l00, l10 = l00, l11 = l00, l20 = l00, l21 = l00, m00 = l00, m01 = l00, m10 = l00, m11 = l00, m20 = l00, m21 = l00;
    for (std::int64_t i = 0; i < k; ++i, a += 3, b += 2 * w) {
      const V x = load(b), y = load(b + w), xs = halves_swapped(x), ys = halves_swapped(y);
      V v = all8(a[0]);
      l00 = add8(l00, times_low(v, x)), l01 = add8(l01, times_low(v, y)), m00 = add4(m00, times4(v, xs)), m01 = add4(m01, times4(v, ys));
      v = all8(a[1]);
      l10 = add8(l10, times_low(v, x)), l11 = add8(l11, times_low(v, y)), m10 = add4(m10, times4(v, xs)), m11 = add4(m11, times4(v, ys));
      v = all8(a[2]);
      l20 = add8(l20, times_low(v, x)), l21 = add8(l21, times_low(v, y)), m20 = add4(m20, times4(v, xs)), m21 = add4(m21, times4(v, ys));
    }
    const auto put = [&](std::int64_t r, std::int64_t at, V low, V mixed) {
      std::uint64_t* to = out + r * row + at;
      store(to, add8(load(to), add8(low, high(add4(mixed, halves_swapped(mixed))))));
    };
    put(0, 0, l00, m00), put(0, w, l01, m01), put(1, 0, l10, m10), put(1, w, l11, m11), put(2, 0, l20, m20), put(2, w, l21, m21);
  }
}

template <class K>
Tiles tiles_of() {
  return {K::kRows, 2 * static_cast<std::int64_t>(sizeof(V) / sizeof(typename K::T)), &tile<K>};
}

}  // namespace

Products products() { return {tiles_of<Narrow>(), tiles_of<Wide>()}; }

}  // namespace turbopan::simd::TURBOPAN_PRODUCT
