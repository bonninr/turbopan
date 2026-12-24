// Numbers of 1 to 25 bits, one after the other, to 32 bits each, for
// processors with AVX2. Eight of them take `W` whole bytes.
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
