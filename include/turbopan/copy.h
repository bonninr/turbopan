// Copies of plain bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

namespace turbopan {

// memcpy for pieces of a few pages. There the C library may use the processor's
// own copy instruction, which on some AMD processors takes more than ten times
// as long where the two places are not a multiple of 32 bytes apart.
inline void copy_bytes(void* to, const void* from, std::size_t bytes) {
#if defined(_M_X64) || defined(__x86_64__)
  const auto apart = reinterpret_cast<std::uintptr_t>(to) - reinterpret_cast<std::uintptr_t>(from);
  if (bytes >= 2048 && bytes < std::size_t{1} << 20 && apart % 32) {
    auto* t = static_cast<char*>(to);
    const auto* f = static_cast<const char*>(from);
    const auto move = [&](std::size_t at) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(t + at), _mm_loadu_si128(reinterpret_cast<const __m128i*>(f + at)));
    };
    std::size_t at = 0;
    for (; at + 64 <= bytes; at += 64) move(at), move(at + 16), move(at + 32), move(at + 48);
    std::memcpy(t + at, f + at, bytes - at);
    return;
  }
#endif
  std::memcpy(to, from, bytes);
}

}  // namespace turbopan
