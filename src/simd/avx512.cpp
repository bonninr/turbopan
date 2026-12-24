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
  __m512d a;
  static Eight load(const double* p) { return {_mm512_loadu_pd(p)}; }
  static Eight all(double x) { return {_mm512_set1_pd(x)}; }
  void store(double* p) const { _mm512_storeu_pd(p, a); }
  void stream(double* p) const { _mm512_stream_pd(p, a); }
};
template <>
struct Eight<std::int64_t> {
  __m512i a;
  static Eight load(const std::int64_t* p) { return {_mm512_loadu_si512(p)}; }
  void store(std::int64_t* p) const { _mm512_storeu_si512(p, a); }
  void stream(std::int64_t* p) const { _mm512_stream_si512(reinterpret_cast<__m512i*>(p), a); }
};
using D = Eight<double>;
using I = Eight<std::int64_t>;
inline void fence() { _mm_sfence(); }
inline int ones(std::uint64_t x) { return static_cast<int>(_mm_popcnt_u64(x)); }

inline D operator+(D x, D y) { return {_mm512_add_pd(x.a, y.a)}; }
inline D operator-(D x, D y) { return {_mm512_sub_pd(x.a, y.a)}; }
inline D operator*(D x, D y) { return {_mm512_mul_pd(x.a, y.a)}; }
inline D operator/(D x, D y) { return {_mm512_div_pd(x.a, y.a)}; }
inline D least(D x, D y) { return {_mm512_min_pd(y.a, x.a)}; }
inline D most(D x, D y) { return {_mm512_max_pd(y.a, x.a)}; }
inline D root(D x) { return {_mm512_sqrt_pd(x.a)}; }
inline I operator+(I x, I y) { return {_mm512_add_epi64(x.a, y.a)}; }
inline I operator-(I x, I y) { return {_mm512_sub_epi64(x.a, y.a)}; }
inline I operator*(I x, I y) { return {_mm512_mullo_epi64(x.a, y.a)}; }

template <Op op>
inline unsigned bits(D x, D y) {
  constexpr int how = op == Op::Eq ? _CMP_EQ_OQ : op == Op::Ne ? _CMP_NEQ_UQ : op == Op::Lt ? _CMP_LT_OQ
                    : op == Op::Le ? _CMP_LE_OQ : op == Op::Gt ? _CMP_GT_OQ : _CMP_GE_OQ;
  return _mm512_cmp_pd_mask(x.a, y.a, how);
}
template <Op op>
inline unsigned bits(I x, I y) {
  constexpr auto how = op == Op::Eq ? _MM_CMPINT_EQ : op == Op::Ne ? _MM_CMPINT_NE : op == Op::Lt ? _MM_CMPINT_LT
                     : op == Op::Le ? _MM_CMPINT_LE : op == Op::Gt ? _MM_CMPINT_NLE : _MM_CMPINT_NLT;
  return _mm512_cmp_epi64_mask(x.a, y.a, how);
}

std::int64_t keep_items(const void* pv, const std::uint8_t* pick, std::int64_t n, void* po) {
  const auto* v = static_cast<const std::int64_t*>(pv);
  auto* out = static_cast<std::int64_t*>(po);
  std::int64_t at = 0, i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i p = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pick + i));
    const auto m = static_cast<__mmask8>(_mm_test_epi8_mask(p, p));
    // Packed in a register first: the instruction that packs into memory is slow on some.
    _mm512_storeu_si512(out + at, _mm512_maskz_compress_epi64(m, _mm512_loadu_si512(v + i)));
    at += _mm_popcnt_u32(m);
  }
  for (; i < n; ++i) {
    const std::int64_t x = v[i];
    if (pick[i]) out[at++] = x;
  }
  return at;
}

inline std::int64_t keep_eight(const std::int64_t* v, unsigned m, std::int64_t* out) {
  _mm512_storeu_si512(out, _mm512_maskz_compress_epi64(static_cast<__mmask8>(m), _mm512_loadu_si512(v)));
  return _mm_popcnt_u32(m);
}

inline std::int64_t keep_eight(const std::uint32_t* v, unsigned m, std::uint32_t* out) {
  const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_maskz_compress_epi32(static_cast<__mmask8>(m), x));
  return _mm_popcnt_u32(m);
}

inline std::uint64_t inside(const std::uint8_t* v, std::uint8_t first, std::uint8_t span) {
  const __m512i x = _mm512_sub_epi8(_mm512_loadu_si512(v), _mm512_set1_epi8(static_cast<char>(first)));
  return _mm512_cmple_epu8_mask(x, _mm512_set1_epi8(static_cast<char>(span)));
}

#include "unbits.inl"
#include "loops.inl"

}  // namespace

extern const Loops kAvx512;
constexpr Loops kTable = table("avx512");
const Loops kAvx512 = kTable;

}  // namespace turbopan::simd
