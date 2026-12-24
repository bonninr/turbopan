// For every 64-bit ARM processor (ARMv8.0-A): the Raspberry Pi 3 and 4 as well
// as the Cortex-A76 of the Pi 5. Not tested yet, so only TURBOPAN_SIMD=neon
// gets here.
#include <arm_neon.h>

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
  float64x2_t a, b, c, d;
  static Eight load(const double* p) { return {vld1q_f64(p), vld1q_f64(p + 2), vld1q_f64(p + 4), vld1q_f64(p + 6)}; }
  static Eight all(double x) {
    const float64x2_t v = vdupq_n_f64(x);
    return {v, v, v, v};
  }
  void store(double* p) const { vst1q_f64(p, a), vst1q_f64(p + 2, b), vst1q_f64(p + 4, c), vst1q_f64(p + 6, d); }
  // These processors notice long runs of stores themselves.
  void stream(double* p) const { store(p); }
};
template <>
struct Eight<std::int64_t> {
  int64x2_t a, b, c, d;
  static Eight load(const std::int64_t* p) { return {vld1q_s64(p), vld1q_s64(p + 2), vld1q_s64(p + 4), vld1q_s64(p + 6)}; }
  void store(std::int64_t* p) const { vst1q_s64(p, a), vst1q_s64(p + 2, b), vst1q_s64(p + 4, c), vst1q_s64(p + 6, d); }
  void stream(std::int64_t* p) const { store(p); }
};
using D = Eight<double>;
using I = Eight<std::int64_t>;
inline void fence() {}
inline int ones(std::uint64_t x) { return vaddv_u8(vcnt_u8(vcreate_u8(x))); }

template <class V, class F>
inline V each(const V& x, const V& y, F f) {
  return {f(x.a, y.a), f(x.b, y.b), f(x.c, y.c), f(x.d, y.d)};
}
inline D operator+(const D& x, const D& y) { return each(x, y, [](float64x2_t p, float64x2_t q) { return vaddq_f64(p, q); }); }
inline D operator-(const D& x, const D& y) { return each(x, y, [](float64x2_t p, float64x2_t q) { return vsubq_f64(p, q); }); }
inline D operator*(const D& x, const D& y) { return each(x, y, [](float64x2_t p, float64x2_t q) { return vmulq_f64(p, q); }); }
inline D operator/(const D& x, const D& y) { return each(x, y, [](float64x2_t p, float64x2_t q) { return vdivq_f64(p, q); }); }
// Chosen by a comparison: vminq and vmaxq order the two zeros, the others do not.
inline D least(const D& x, const D& y) {
  return each(x, y, [](float64x2_t p, float64x2_t q) { return vbslq_f64(vcltq_f64(q, p), q, p); });
}
inline D most(const D& x, const D& y) {
  return each(x, y, [](float64x2_t p, float64x2_t q) { return vbslq_f64(vcgtq_f64(q, p), q, p); });
}
inline D root(const D& x) { return each(x, x, [](float64x2_t p, float64x2_t) { return vsqrtq_f64(p); }); }

inline I operator+(const I& x, const I& y) { return each(x, y, [](int64x2_t p, int64x2_t q) { return vaddq_s64(p, q); }); }
inline I operator-(const I& x, const I& y) { return each(x, y, [](int64x2_t p, int64x2_t q) { return vsubq_s64(p, q); }); }
// low * low + ((high * low + low * high) << 32)
inline I operator*(const I& x, const I& y) {
  return each(x, y, [](int64x2_t p, int64x2_t q) {
    const uint64x2_t u = vreinterpretq_u64_s64(p), w = vreinterpretq_u64_s64(q);
    const uint32x4_t cross = vmulq_u32(vreinterpretq_u32_u64(u), vrev64q_u32(vreinterpretq_u32_u64(w)));
    const uint64x2_t high = vshlq_n_u64(vpaddlq_u32(cross), 32);
    return vreinterpretq_s64_u64(vmlal_u32(high, vmovn_u64(u), vmovn_u64(w)));
  });
}

// One bit per item out of eight masks of 64 bits.
template <class V, class F>
inline unsigned gather(const V& x, const V& y, F f) {
  const auto half = [](uint64x2_t p, uint64x2_t q) { return vuzp1q_u32(vreinterpretq_u32_u64(p), vreinterpretq_u32_u64(q)); };
  const uint32x4_t low = half(f(x.a, y.a), f(x.b, y.b)), high = half(f(x.c, y.c), f(x.d, y.d));
  const uint16x8_t both = vuzp1q_u16(vreinterpretq_u16_u32(low), vreinterpretq_u16_u32(high));
  static constexpr std::uint16_t kBit[8] = {1, 2, 4, 8, 16, 32, 64, 128};
  return vaddvq_u16(vandq_u16(both, vld1q_u16(kBit)));
}

template <Op op>
inline unsigned bits(const D& x, const D& y) {
  if constexpr (op == Op::Eq) return gather(x, y, [](float64x2_t p, float64x2_t q) { return vceqq_f64(p, q); });
  if constexpr (op == Op::Ne) return bits<Op::Eq>(x, y) ^ 0xFF;
  if constexpr (op == Op::Lt) return gather(x, y, [](float64x2_t p, float64x2_t q) { return vcltq_f64(p, q); });
  if constexpr (op == Op::Le) return gather(x, y, [](float64x2_t p, float64x2_t q) { return vcleq_f64(p, q); });
  if constexpr (op == Op::Gt) return bits<Op::Lt>(y, x);
  if constexpr (op == Op::Ge) return bits<Op::Le>(y, x);
}
template <Op op>
inline unsigned bits(const I& x, const I& y) {
  if constexpr (op == Op::Eq) return gather(x, y, [](int64x2_t p, int64x2_t q) { return vceqq_s64(p, q); });
  if constexpr (op == Op::Ne) return bits<Op::Eq>(x, y) ^ 0xFF;
  if constexpr (op == Op::Lt) return gather(x, y, [](int64x2_t p, int64x2_t q) { return vcltq_s64(p, q); });
  if constexpr (op == Op::Le) return gather(x, y, [](int64x2_t p, int64x2_t q) { return vcleq_s64(p, q); });
  if constexpr (op == Op::Gt) return bits<Op::Lt>(y, x);
  if constexpr (op == Op::Ge) return bits<Op::Le>(y, x);
}

#include "moves.inl"

inline std::int64_t keep_eight(const std::int64_t* v, unsigned m, std::int64_t* out) {
  std::int64_t at = 0;
  for (int k = 0; k < 8; k += 2, m >>= 2) {
    const uint8x16_t x = vqtbl1q_u8(vreinterpretq_u8_s64(vld1q_s64(v + k)), vld1q_u8(kMoves.of8[m & 3]));
    vst1q_s64(out + at, vreinterpretq_s64_u8(x));
    at += kCount[m & 3];
  }
  return at;
}
inline std::int64_t keep_eight(const std::uint32_t* v, unsigned m, std::uint32_t* out) {
  const auto four = [](const std::uint32_t* from, unsigned some) {
    return vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vld1q_u32(from)), vld1q_u8(kMoves.of4[some])));
  };
  const uint32x4_t low = four(v, m & 15), high = four(v + 4, m >> 4);
  vst1q_u32(out, low);
  vst1q_u32(out + kCount[m & 15], high);
  return kCount[m & 15] + kCount[m >> 4];
}

inline std::uint64_t inside(const std::uint8_t* v, std::uint8_t first, std::uint8_t span) {
  static constexpr std::uint8_t kBit[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t from = vdupq_n_u8(first), last = vdupq_n_u8(span), bit = vld1q_u8(kBit);
  const auto part = [&](int k) { return vandq_u8(vcleq_u8(vsubq_u8(vld1q_u8(v + k), from), last), bit); };
  // Three rounds of adding neighbours: 64 bytes of one bit each to 8 full ones.
  const uint8x16_t halves = vpaddq_u8(vpaddq_u8(part(0), part(16)), vpaddq_u8(part(32), part(48)));
  return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(halves, halves)), 0);
}

template <int W>
void unbits_of(const std::uint8_t* p, std::int64_t n, std::uint32_t* out) {
  static constexpr Spread<W> kSpread;
  const uint8x16_t pick[2] = {vld1q_u8(kSpread.pick[0]), vld1q_u8(kSpread.pick[1])};
  const int32x4_t down[2] = {vnegq_s32(vld1q_s32(kSpread.below[0])), vnegq_s32(vld1q_s32(kSpread.below[1]))};  // up by minus so many
  const uint32x4_t mask = vdupq_n_u32((std::uint32_t{1} << W) - 1);
  for (std::int64_t i = 0; i < n; i += 8, p += W)
    for (int h = 0; h < 2; ++h) {
      const uint32x4_t x = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(p + h * Spread<W>::kHalf), pick[h]));
      vst1q_u32(out + i + 4 * h, vandq_u32(vshlq_u32(x, down[h]), mask));
    }
}

std::uint32_t slots(const std::int64_t* v, std::int64_t base, std::uint32_t top, std::int64_t n, std::uint32_t* out) {
  const int64x2_t from = vdupq_n_s64(base);
  const uint32x4_t last = vdupq_n_u32(top);
  const auto two = [&](std::int64_t i) { return vreinterpretq_u64_s64(vsubq_s64(vld1q_s64(v + i), from)); };
  uint32x4_t largest = vdupq_n_u32(0);
  std::int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    // What does not fit 32 bits becomes the largest number that does.
    const uint32x4_t slot = vminq_u32(vqmovn_high_u64(vqmovn_u64(two(i)), two(i + 2)), last);
    vst1q_u32(out + i, slot);
    largest = vmaxq_u32(largest, slot);
  }
  std::uint32_t found = vmaxvq_u32(largest);
  for (; i < n; ++i) {
    out[i] = slot_of(v[i], base, top);
    found = out[i] > found ? out[i] : found;
  }
  return found;
}

#include "loops.inl"

}  // namespace

extern const Loops kNeon;
constexpr Loops kTable = table("neon");
const Loops kNeon = kTable;

}  // namespace turbopan::simd
