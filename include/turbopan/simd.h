// Loops over whole blocks of 8-byte numbers, compiled once per instruction
// set; the best one this processor has is picked at the first call.
//
// Every version adds up in the same order (eight running sums), so a result
// does not depend on the processor.
#pragma once

#include <cstdint>

namespace turbopan::simd {

// Comparisons, from Eq on, write one byte (0 or 1) per item.
enum class Op { Add, Sub, Mul, Div, Eq, Ne, Lt, Le, Gt, Ge };
inline constexpr int kOps = 10;
constexpr bool compares(int op) { return op >= static_cast<int>(Op::Eq); }

// out[i] = a[i] op b[i]
using Binary = void (*)(const void* a, const void* b, void* out, std::int64_t n);

struct Loops {
  const char* name;
  Binary f64[kOps];
  Binary i64[kOps];  // Div is null: pandas divides integers as floats
  double (*sum)(const double* v, std::int64_t n);
  double (*dot)(const double* a, const double* b, std::int64_t n);
  // For numbers without NaN; +inf and -inf when n is 0.
  double (*min)(const double* v, std::int64_t n);
  double (*max)(const double* v, std::int64_t n);
  void (*sqrt)(const double* v, double* out, std::int64_t n);
  void (*isnan32)(const float* v, std::uint8_t* out, std::int64_t n);
  // Copies the 8-byte items whose byte in `pick` is not 0 and returns how
  // many. `out` needs room for all n.
  std::int64_t (*keep)(const void* v, const std::uint8_t* pick, std::int64_t n, void* out);
  // The same with bit i of `pick` for item i.
  std::int64_t (*keep_bits)(const void* v, const std::uint64_t* pick, std::int64_t n, void* out);
  std::int64_t (*keep_bits32)(const std::uint32_t* v, const std::uint64_t* pick, std::int64_t n, std::uint32_t* out);
  // The numbers of the bits set in `words`, ascending. `out` needs room for 8 more.
  std::int64_t (*places)(const std::uint64_t* bits, std::int64_t words, std::uint16_t* out);
  // bits &= more; returns how many are left.
  std::int64_t (*both)(std::uint64_t* bits, const std::uint64_t* more, std::int64_t words);

  // These write bit i for item i, and 0 for what is left of the last word.
  // v[i] op *bound, by the op from Eq on:
  void (*f64_where[kOps - 4])(const void* v, const void* bound, std::int64_t n, std::uint64_t* out);
  void (*i64_where[kOps - 4])(const void* v, const void* bound, std::int64_t n, std::uint64_t* out);
  // first <= v[i] <= last. Reads whole sets of 64 bytes.
  void (*between)(const std::uint8_t* v, std::uint8_t first, std::uint8_t last, std::int64_t n, std::uint64_t* out);
  // v[i] is not 0:
  void (*bits)(const std::uint8_t* v, std::int64_t n, std::uint64_t* out);

  // Items of 1, 2 or 4 bytes, unsigned. out[i] = base + v[i]:
  void (*widen[3])(const void* v, std::int64_t base, std::int64_t n, std::int64_t* out);
  void (*offsets[3])(const void* v, std::uint32_t base, std::int64_t n, std::uint32_t* out);
  // out[i] = v[i] - base, or `most` where that is more or does not fit.
  // Returns the largest of them.
  std::uint32_t (*slots)(const std::int64_t* v, std::int64_t base, std::uint32_t most, std::int64_t n, std::uint32_t* out);
  // out[i] = (base + v[i]) / unit, or NaN where v[i] is the largest item (of
  // 4 bytes: 2^31 - 1, the largest there is).
  void (*decimals[3])(const void* v, double base, double unit, std::int64_t n, double* out);
  // n numbers, a multiple of 8, of `width` bits (1 to 25) one after the other,
  // the lowest bits first. Reads up to 16 bytes past their end.
  void (*unbits)(const std::uint8_t* v, int width, std::int64_t n, std::uint32_t* out);
  // out[i] = (v[i] - low) * scale, cut to [0, top] and rounded down; top + 1 for NaN.
  void (*bins)(const double* v, double low, double scale, std::int32_t top, std::int64_t n, std::int32_t* out);
};

// Those in use. TURBOPAN_SIMD=basic, avx2 or avx512 asks for a lower one, and
// sse4 likewise; neon is for loops that are not tested yet and never the default.
const Loops& loops();

// Those of one name, or null if the processor or the build lacks them.
const Loops* loops_named(const char* name);

}  // namespace turbopan::simd
