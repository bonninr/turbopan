#include <immintrin.h>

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
  __m256d a, b;
  static Eight load(const double* p) { return {_mm256_loadu_pd(p), _mm256_loadu_pd(p + 4)}; }
  static Eight all(double x) { return {_mm256_set1_pd(x), _mm256_set1_pd(x)}; }
  void store(double* p) const { _mm256_storeu_pd(p, a), _mm256_storeu_pd(p + 4, b); }
  void stream(double* p) const { _mm256_stream_pd(p, a), _mm256_stream_pd(p + 4, b); }
};
template <>
struct Eight<std::int64_t> {
  __m256i a, b;
  static __m256i get(const std::int64_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
  static __m256i* at(std::int64_t* p) { return reinterpret_cast<__m256i*>(p); }
  static Eight load(const std::int64_t* p) { return {get(p), get(p + 4)}; }
  void store(std::int64_t* p) const { _mm256_storeu_si256(at(p), a), _mm256_storeu_si256(at(p + 4), b); }
  void stream(std::int64_t* p) const { _mm256_stream_si256(at(p), a), _mm256_stream_si256(at(p + 4), b); }
};
using D = Eight<double>;
using I = Eight<std::int64_t>;
inline void fence() { _mm_sfence(); }
inline int ones(std::uint64_t x) { return static_cast<int>(_mm_popcnt_u64(x)); }

inline D operator+(D x, D y) { return {_mm256_add_pd(x.a, y.a), _mm256_add_pd(x.b, y.b)}; }
inline D operator-(D x, D y) { return {_mm256_sub_pd(x.a, y.a), _mm256_sub_pd(x.b, y.b)}; }
inline D operator*(D x, D y) { return {_mm256_mul_pd(x.a, y.a), _mm256_mul_pd(x.b, y.b)}; }
inline D operator/(D x, D y) { return {_mm256_div_pd(x.a, y.a), _mm256_div_pd(x.b, y.b)}; }
inline D least(D x, D y) { return {_mm256_min_pd(y.a, x.a), _mm256_min_pd(y.b, x.b)}; }
inline D most(D x, D y) { return {_mm256_max_pd(y.a, x.a), _mm256_max_pd(y.b, x.b)}; }
inline D root(D x) { return {_mm256_sqrt_pd(x.a), _mm256_sqrt_pd(x.b)}; }

inline I operator+(I x, I y) { return {_mm256_add_epi64(x.a, y.a), _mm256_add_epi64(x.b, y.b)}; }
inline I operator-(I x, I y) { return {_mm256_sub_epi64(x.a, y.a), _mm256_sub_epi64(x.b, y.b)}; }
// low * low + ((high * low + low * high) << 32)
inline __m256i times(__m256i x, __m256i y) {
  const __m256i cross = _mm256_mullo_epi32(x, _mm256_shuffle_epi32(y, 0xB1));
  const __m256i high = _mm256_slli_epi64(_mm256_add_epi32(cross, _mm256_srli_epi64(cross, 32)), 32);
  return _mm256_add_epi64(_mm256_mul_epu32(x, y), high);
}
inline I operator*(I x, I y) { return {times(x.a, y.a), times(x.b, y.b)}; }

inline unsigned mask(__m256d x) { return static_cast<unsigned>(_mm256_movemask_pd(x)); }
inline unsigned mask(__m256i x) { return mask(_mm256_castsi256_pd(x)); }

template <Op op>
inline unsigned bits(D x, D y) {
  constexpr int how = op == Op::Eq ? _CMP_EQ_OQ : op == Op::Ne ? _CMP_NEQ_UQ : op == Op::Lt ? _CMP_LT_OQ
                    : op == Op::Le ? _CMP_LE_OQ : op == Op::Gt ? _CMP_GT_OQ : _CMP_GE_OQ;
  return mask(_mm256_cmp_pd(x.a, y.a, how)) | mask(_mm256_cmp_pd(x.b, y.b, how)) << 4;
}
template <Op op>
inline unsigned bits(I x, I y) {
  if constexpr (op == Op::Eq) return mask(_mm256_cmpeq_epi64(x.a, y.a)) | mask(_mm256_cmpeq_epi64(x.b, y.b)) << 4;
  if constexpr (op == Op::Gt) return mask(_mm256_cmpgt_epi64(x.a, y.a)) | mask(_mm256_cmpgt_epi64(x.b, y.b)) << 4;
  if constexpr (op == Op::Lt) return bits<Op::Gt>(y, x);
  if constexpr (op == Op::Ne) return bits<Op::Eq>(x, y) ^ 0xFF;
  if constexpr (op == Op::Le) return bits<Op::Gt>(x, y) ^ 0xFF;
  if constexpr (op == Op::Ge) return bits<Op::Gt>(y, x) ^ 0xFF;
}

// Per set of four: the 4-byte halves of the items picked, moved to the front.
struct Moves {
  alignas(32) std::uint32_t at[16][8];
  constexpr Moves() : at{} {
    for (unsigned m = 0; m < 16; ++m) {
      unsigned k = 0;
      for (unsigned i = 0; i < 4; ++i)
        if (m >> i & 1) at[m][k++] = 2 * i, at[m][k++] = 2 * i + 1;
    }
  }
};
constexpr Moves kMoves;
constexpr std::uint8_t kCount[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};

std::int64_t keep_items(const void* pv, const std::uint8_t* pick, std::int64_t n, void* po) {
  const auto* v = static_cast<const std::int64_t*>(pv);
  auto* out = static_cast<std::int64_t*>(po);
  std::int64_t at = 0, i = 0;
  const auto four = [&](const std::int64_t* from, unsigned m) {
    const __m256i order = _mm256_load_si256(reinterpret_cast<const __m256i*>(kMoves.at[m]));
    _mm256_storeu_si256(I::at(out + at), _mm256_permutevar8x32_epi32(I::get(from), order));  // at <= i: fits
    at += kCount[m];
  };
  const __m256i none = _mm256_setzero_si256();
  for (; i + 32 <= n; i += 32) {
    const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pick + i));
    unsigned m = ~static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(p, none)));
    for (int k = 0; k < 8; ++k, m >>= 4) four(v + i + 4 * k, m & 15);
  }
  for (; i < n; ++i) {
    const std::int64_t x = v[i];
    if (pick[i]) out[at++] = x;
  }
  return at;
}

inline std::int64_t keep_eight(const std::int64_t* v, unsigned m, std::int64_t* out) {
  std::int64_t at = 0;
  for (int k = 0; k < 8; k += 4, m >>= 4) {
    const __m256i order = _mm256_load_si256(reinterpret_cast<const __m256i*>(kMoves.at[m & 15]));
    _mm256_storeu_si256(I::at(out + at), _mm256_permutevar8x32_epi32(I::get(v + k), order));
    at += kCount[m & 15];
  }
  return at;
}

inline std::int64_t keep_eight(const std::uint32_t* v, unsigned m, std::uint32_t* out);

inline std::uint64_t inside(const std::uint8_t* v, std::uint8_t first, std::uint8_t span) {
  const __m256i from = _mm256_set1_epi8(static_cast<char>(first)), most = _mm256_set1_epi8(static_cast<char>(span));
  const auto half = [&](const std::uint8_t* p) {
    const __m256i x = _mm256_sub_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), from);
    return static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(x, most), most)));
  };
  return half(v) | static_cast<std::uint64_t>(half(v + 32)) << 32;
}

#include "unbits.inl"
#include "loops.inl"

inline std::int64_t keep_eight(const std::uint32_t* v, unsigned m, std::uint32_t* out) {
  const __m256i order = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(kBitPlaces.at[m])));
  const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_permutevar8x32_epi32(x, order));
  return ones(m);
}

}  // namespace

extern const Loops kAvx2;
constexpr Loops kTable = table("avx2");
const Loops kAvx2 = kTable;

}  // namespace turbopan::simd
