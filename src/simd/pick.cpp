// Which loops this processor can run.
#include <cstdlib>
#include <cstring>

#include "simd/product.h"
#include "turbopan/simd.h"

#if defined(TURBOPAN_X86) && defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace turbopan::simd {

extern const Loops kBasic;
#if defined(TURBOPAN_X86)
extern const Loops kSse4, kAvx2, kAvx512;
#elif defined(TURBOPAN_ARM64)
extern const Loops kNeon;
#endif

namespace {

#if defined(TURBOPAN_X86)
#if defined(_MSC_VER) && !defined(__clang__)
struct Has {
  bool sse4 = false, avx2 = false, avx512 = false;
  Has() {
    int r[4];  // eax, ebx, ecx, edx
    __cpuid(r, 0);
    const int most = r[0];
    __cpuid(r, 1);
    constexpr int kSse4Bits = 1 << 9 | 1 << 19 | 1 << 20 | 1 << 23;  // SSSE3, SSE4.1, SSE4.2, POPCNT
    sse4 = (r[2] & kSse4Bits) == kSse4Bits;
    if (most < 7) return;
    if (!(r[2] >> 27 & 1)) return;  // the system does not say which registers it saves
    const unsigned long long saved = _xgetbv(0);
    __cpuidex(r, 7, 0);
    const auto b = static_cast<unsigned>(r[1]);
    constexpr unsigned kF = 1u << 16, kDq = 1u << 17, kBw = 1u << 30, kVl = 1u << 31;
    avx2 = (saved & 0x06) == 0x06 && b >> 5 & 1;
    avx512 = avx2 && (saved & 0xE6) == 0xE6 && (b & (kF | kDq | kBw | kVl)) == (kF | kDq | kBw | kVl);
  }
};
#else
struct Has {
  bool sse4, avx2, avx512;
  Has() {
    __builtin_cpu_init();
    sse4 = __builtin_cpu_supports("ssse3") && __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("popcnt");
    avx2 = __builtin_cpu_supports("avx2");
    avx512 = avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
             __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
  }
};
#endif
#endif

// Loops that nobody has tested are left out: those for NEON, and those for SSE4
// as MSVC compiles them.
const Loops& best() {
#if defined(TURBOPAN_X86)
  static const Has has;
  if (has.avx512) return kAvx512;
  if (has.avx2) return kAvx2;
#if defined(__GNUC__)
  if (has.sse4) return kSse4;
#endif
#endif
  return kBasic;
}

}  // namespace

const Loops* loops_named(const char* name) {
  if (!std::strcmp(name, "basic")) return &kBasic;
#if defined(TURBOPAN_X86)
  static const Has has;
  if (!std::strcmp(name, "sse4") && has.sse4) return &kSse4;
  if (!std::strcmp(name, "avx2") && has.avx2) return &kAvx2;
  if (!std::strcmp(name, "avx512") && has.avx512) return &kAvx512;
#elif defined(TURBOPAN_ARM64)
  if (!std::strcmp(name, "neon")) return &kNeon;
#endif
  return nullptr;
}

const Loops& loops() {
  static const Loops& chosen = [&]() -> const Loops& {
    const char* wish = std::getenv("TURBOPAN_SIMD");
    const Loops* found = wish ? loops_named(wish) : nullptr;
    return found ? *found : best();
  }();
  return chosen;
}

const Products* products() {
#if defined(TURBOPAN_X86)
  static const Products* const chosen = []() -> const Products* {
    static Products found;
    if (&loops() == &kAvx2 || &loops() == &kAvx512) return &(found = avx2_product::products());
    if (&loops() == &kSse4) return &(found = sse4_product::products());
    return nullptr;
  }();
  return chosen;
#else
  return nullptr;
#endif
}

}  // namespace turbopan::simd
