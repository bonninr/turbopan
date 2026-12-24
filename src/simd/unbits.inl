// For processors with AVX2.

// Numbers of 1 to 25 bits, one after the other, to 32 bits each. Eight of
// them take `W` whole bytes.
template <int W>
struct Spread {  // where the four bytes around each number are, and how far to shift them
  alignas(32) std::uint8_t pick[32];
  alignas(32) std::int32_t shift[8];
  static constexpr int kHalf = 4 * W / 8;  // the byte where the second four begin
  constexpr Spread() : pick{}, shift{} {
    for (int i = 0; i < 8; ++i) {
      const int byte = i * W / 8 - (i < 4 ? 0 : kHalf);
      shift[i] = i * W % 8;
      for (int k = 0; k < 4; ++k) pick[4 * i + k] = static_cast<std::uint8_t>(byte + k);
    }
  }
};

template <int W>
void unbits_of(const std::uint8_t* p, std::int64_t n, std::uint32_t* out) {
  static constexpr Spread<W> kSpread;
  const __m256i pick = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSpread.pick));
  const __m256i shift = _mm256_load_si256(reinterpret_cast<const __m256i*>(kSpread.shift));
  const __m256i mask = _mm256_set1_epi32((1 << W) - 1);
  for (std::int64_t i = 0; i < n; i += 8, p += W) {
    const __m128i low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + Spread<W>::kHalf));
    const __m256i x = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1), pick);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_and_si256(_mm256_srlv_epi32(x, shift), mask));
  }
}

void unbits(const std::uint8_t* p, int width, std::int64_t n, std::uint32_t* out) {
#define FIVE(K) unbits_of<K>, unbits_of<K + 1>, unbits_of<K + 2>, unbits_of<K + 3>, unbits_of<K + 4>
  static constexpr void (*kOf[])(const std::uint8_t*, std::int64_t, std::uint32_t*) = {FIVE(1), FIVE(6), FIVE(11), FIVE(16), FIVE(21)};
#undef FIVE
  kOf[width - 1](p, n, out);
}

std::uint32_t slots(const std::int64_t* v, std::int64_t base, std::uint32_t top, std::int64_t n, std::uint32_t* out) {
  const __m256i from = _mm256_set1_epi64x(base), most = _mm256_set1_epi32(static_cast<int>(top)), zero = _mm256_setzero_si256();
  const auto four = [&](std::int64_t i) {
    return _mm256_castsi256_ps(_mm256_sub_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i)), from));
  };
  __m256i largest = zero;
  std::int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 a = four(i), b = four(i + 4);
    const __m256i low = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)), high = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));
    const __m256i fits = _mm256_cmpeq_epi32(high, zero);
    const __m256i slot = _mm256_permute4x64_epi64(_mm256_min_epu32(_mm256_blendv_epi8(most, low, fits), most), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), slot);
    largest = _mm256_max_epu32(largest, slot);
  }
  std::uint32_t each[8], found = 0;
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(each), largest);
  for (const std::uint32_t x : each) found = x > found ? x : found;
  for (; i < n; ++i) {
    const std::uint64_t x = static_cast<std::uint64_t>(v[i]) - static_cast<std::uint64_t>(base);
    out[i] = x < top ? static_cast<std::uint32_t>(x) : top;
    found = out[i] > found ? out[i] : found;
  }
  return found;
}
