// For vectors of 16 bytes: what brings the items picked to the front.
template <unsigned kMasks>
constexpr void fill_moves(std::uint8_t (&table)[kMasks][16], unsigned items) {
  const unsigned size = 16 / items;
  for (unsigned m = 0; m < kMasks; ++m) {
    unsigned k = 0;
    for (unsigned i = 0; i < items; ++i)
      if (m >> i & 1)
        for (unsigned byte = 0; byte < size; ++byte) table[m][k++] = static_cast<std::uint8_t>(i * size + byte);
  }
}
struct Moves {
  alignas(16) std::uint8_t of4[16][16];  // four items of 4 bytes
  alignas(16) std::uint8_t of8[4][16];   // two items of 8 bytes
  constexpr Moves() : of4{}, of8{} { fill_moves(of4, 4), fill_moves(of8, 2); }
};
constexpr Moves kMoves;
constexpr std::uint8_t kCount[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};

inline std::uint64_t inside(const std::uint8_t* v, std::uint8_t first, std::uint8_t span);
inline std::int64_t keep_eight(const std::int64_t* v, unsigned m, std::int64_t* out);

std::int64_t keep_items(const void* pv, const std::uint8_t* pick, std::int64_t n, void* po) {
  const auto* v = static_cast<const std::int64_t*>(pv);
  auto* out = static_cast<std::int64_t*>(po);
  std::int64_t at = 0, i = 0;
  for (; i + 64 <= n; i += 64) {
    const std::uint64_t word = inside(pick + i, 1, 254);
    if (!word) continue;
    for (int k = 0; k < 64; k += 8) at += keep_eight(v + i + k, static_cast<unsigned>(word >> k) & 0xFF, out + at);
  }
  for (; i < n; ++i) {
    const std::int64_t x = v[i];
    if (pick[i]) out[at++] = x;
  }
  return at;
}

// Eight numbers of `W` bits take `W` whole bytes: where the four bytes around
// each are, for either half, and how many bits lie below it.
template <int W>
struct Spread {
  static constexpr int kHalf = 4 * W / 8;  // the byte where the second four begin
  alignas(16) std::uint8_t pick[2][16];
  alignas(16) std::int32_t below[2][4];
  constexpr Spread() : pick{}, below{} {
    for (int i = 0; i < 8; ++i) {
      const int byte = i * W / 8 - (i < 4 ? 0 : kHalf);
      below[i / 4][i % 4] = i * W % 8;
      for (int k = 0; k < 4; ++k) pick[i / 4][4 * (i % 4) + k] = static_cast<std::uint8_t>(byte + k);
    }
  }
};

template <int W>
void unbits_of(const std::uint8_t* p, std::int64_t n, std::uint32_t* out);

void unbits(const std::uint8_t* p, int width, std::int64_t n, std::uint32_t* out) {
#define FIVE(K) unbits_of<K>, unbits_of<K + 1>, unbits_of<K + 2>, unbits_of<K + 3>, unbits_of<K + 4>
  static constexpr void (*kOf[])(const std::uint8_t*, std::int64_t, std::uint32_t*) = {FIVE(1), FIVE(6), FIVE(11), FIVE(16), FIVE(21)};
#undef FIVE
  kOf[width - 1](p, n, out);
}

// The place of one item, for what the vectors leave over.
inline std::uint32_t slot_of(std::int64_t v, std::int64_t base, std::uint32_t top) {
  const std::uint64_t x = static_cast<std::uint64_t>(v) - static_cast<std::uint64_t>(base);
  return x < top ? static_cast<std::uint32_t>(x) : top;
}
