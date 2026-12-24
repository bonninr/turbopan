// The loops of simd.h over `Eight`, a pack of eight 8-byte numbers. The file
// that includes this defines, in its own unnamed namespace:
//
//   struct Eight<T>: load, store, stream, all; + - * /; least, most; root
//   bits(Op, x, y)  one bit per item for a comparison
//   keep_items      the filter
//   keep_eight      the same for eight items of 8 or of 4 bytes, and eight bits
//   inside          one bit per byte, of 64, that lies in a range
//   unbits          numbers of a few bits each
//   slots           places in a table
//   ones            how many bits are set in a word
//
// Everything here has internal linkage: the linker must never swap the
// version for one processor with that for another.

// Which bits of a byte are set, one after the other.
struct BitPlaces {
  alignas(64) std::uint8_t at[256][8];
  constexpr BitPlaces() : at{} {
    for (unsigned b = 0; b < 256; ++b) {
      unsigned k = 0;
      for (unsigned i = 0; i < 8; ++i)
        if (b >> i & 1) at[b][k++] = static_cast<std::uint8_t>(i);
    }
  }
};
constexpr BitPlaces kBitPlaces;

constexpr std::int64_t kLongStore = std::int64_t{1} << 20;  // items; past the caches from here on

template <class T, class F>
inline void map(const T* a, const T* b, T* out, std::int64_t n, F f) {
  std::int64_t i = 0;
  if (n >= kLongStore) {  // around the caches, which spares reading `out` first
    for (; reinterpret_cast<std::uintptr_t>(out + i) % 64 != 0; ++i) out[i] = f(a[i], b[i]);
    for (; i + 8 <= n; i += 8) f(Eight<T>::load(a + i), Eight<T>::load(b + i)).stream(out + i);
    fence();
  }
  for (; i + 8 <= n; i += 8) f(Eight<T>::load(a + i), Eight<T>::load(b + i)).store(out + i);
  for (; i < n; ++i) out[i] = f(a[i], b[i]);
}

template <class T>
inline T wrap(std::uint64_t x) {
  return static_cast<T>(x);
}

template <class T, Op op>
struct Calc {
  template <class X>
  X operator()(X x, X y) const {
    if constexpr (std::is_same_v<X, std::int64_t>) {  // signed overflow wraps, as in numpy
      const auto u = static_cast<std::uint64_t>(x), v = static_cast<std::uint64_t>(y);
      if constexpr (op == Op::Add) return wrap<X>(u + v);
      if constexpr (op == Op::Sub) return wrap<X>(u - v);
      if constexpr (op == Op::Mul) return wrap<X>(u * v);
    } else {
      if constexpr (op == Op::Add) return x + y;
      if constexpr (op == Op::Sub) return x - y;
      if constexpr (op == Op::Mul) return x * y;
      if constexpr (op == Op::Div) return x / y;
    }
  }
};

template <Op op, class T>
inline bool holds(T x, T y) {
  if constexpr (op == Op::Eq) return x == y;
  if constexpr (op == Op::Ne) return x != y;
  if constexpr (op == Op::Lt) return x < y;
  if constexpr (op == Op::Le) return x <= y;
  if constexpr (op == Op::Gt) return x > y;
  if constexpr (op == Op::Ge) return x >= y;
}

// Bit i of `bits` to byte i.
inline std::uint64_t spread(unsigned bits) {
  // Seven shifted copies put bit i at the bottom of byte i; bit 7 has no
  // room among them and goes in by itself.
  return (((bits & 0x7F) * 0x0002040810204081ull) & 0x0001010101010101ull) | static_cast<std::uint64_t>(bits >> 7) << 56;
}

template <class T, Op op>
void binary(const void* pa, const void* pb, void* po, std::int64_t n) {
  const T *a = static_cast<const T*>(pa), *b = static_cast<const T*>(pb);
  if constexpr (op < Op::Eq) {
    map(a, b, static_cast<T*>(po), n, Calc<T, op>{});
  } else {
    auto* out = static_cast<std::uint8_t*>(po);
    std::int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
      const std::uint64_t bytes = spread(bits<op>(Eight<T>::load(a + i), Eight<T>::load(b + i)));
      TURBOPAN_COPY(out + i, &bytes, 8);
    }
    for (; i < n; ++i) out[i] = holds<op>(a[i], b[i]);
  }
}

using D8 = Eight<double>;

// Folds eight running values in a fixed order.
template <class F>
inline double fold(D8 x, F f) {
  double v[8];
  x.store(v);
  return f(f(f(v[0], v[4]), f(v[2], v[6])), f(f(v[1], v[5]), f(v[3], v[7])));
}

inline double add(double x, double y) { return x + y; }

double sum(const double* v, std::int64_t n) {
  D8 s[4] = {D8::all(0), D8::all(0), D8::all(0), D8::all(0)};
  std::int64_t i = 0;
  for (; i + 32 <= n; i += 32)
    for (int k = 0; k < 4; ++k) s[k] = s[k] + D8::load(v + i + 8 * k);
  for (; i + 8 <= n; i += 8) s[0] = s[0] + D8::load(v + i);
  double total = fold((s[0] + s[1]) + (s[2] + s[3]), add);
  for (; i < n; ++i) total += v[i];
  return total;
}

double dot(const double* a, const double* b, std::int64_t n) {
  D8 s[2] = {D8::all(0), D8::all(0)};
  std::int64_t i = 0;
  for (; i + 16 <= n; i += 16)
    for (int k = 0; k < 2; ++k) s[k] = s[k] + D8::load(a + i + 8 * k) * D8::load(b + i + 8 * k);
  double total = fold(s[0] + s[1], add);
  for (; i < n; ++i) total += a[i] * b[i];
  return total;
}

template <bool kLeast>
double extreme(const double* v, std::int64_t n) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  const auto pick = [](double x, double y) { return kLeast ? (y < x ? y : x) : (y > x ? y : x); };
  const auto pack = [](D8 x, D8 y) { return kLeast ? least(x, y) : most(x, y); };
  const D8 start = D8::all(kLeast ? kInf : -kInf);
  D8 s[2] = {start, start};
  std::int64_t i = 0;
  for (; i + 16 <= n; i += 16)
    for (int k = 0; k < 2; ++k) s[k] = pack(s[k], D8::load(v + i + 8 * k));
  double best = fold(pack(s[0], s[1]), pick);
  for (; i < n; ++i) best = pick(best, v[i]);
  return best;
}

void root(const double* v, double* out, std::int64_t n) {
  std::int64_t i = 0;
  for (; i + 8 <= n; i += 8) root(D8::load(v + i)).store(out + i);
  if (i < n) {
    double last[8] = {};
    TURBOPAN_COPY(last, v + i, static_cast<std::size_t>(n - i) * 8);
    root(D8::load(last)).store(last);
    TURBOPAN_COPY(out + i, last, static_cast<std::size_t>(n - i) * 8);
  }
}

// On the bits, so that no option of the compiler can drop it.
void isnan32(const float* v, std::uint8_t* out, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) {
    std::uint32_t b;
    TURBOPAN_COPY(&b, v + i, 4);
    out[i] = (b & 0x7FFFFFFFu) > 0x7F800000u;
  }
}

template <class T>
inline std::int64_t keep_by_bits_of(const T* v, const std::uint64_t* pick, std::int64_t n, T* out) {
  std::int64_t at = 0, i = 0;
  for (; i + 64 <= n; i += 64) {
    const std::uint64_t word = pick[i / 64];
    if (!word) continue;
    if (!~word) {
      TURBOPAN_COPY(out + at, v + i, 64 * sizeof(T));
      at += 64;
      continue;
    }
    for (int k = 0; k < 64; k += 8) at += keep_eight(v + i + k, static_cast<unsigned>(word >> k) & 0xFF, out + at);
  }
  for (; i < n; ++i) {
    const T x = v[i];
    if (pick[i / 64] >> (i % 64) & 1) out[at++] = x;
  }
  return at;
}
std::int64_t keep_by_bits(const void* v, const std::uint64_t* pick, std::int64_t n, void* out) {
  return keep_by_bits_of(static_cast<const std::int64_t*>(v), pick, n, static_cast<std::int64_t*>(out));
}
std::int64_t keep_by_bits32(const std::uint32_t* v, const std::uint64_t* pick, std::int64_t n, std::uint32_t* out) {
  return keep_by_bits_of(v, pick, n, out);
}

std::int64_t places(const std::uint64_t* bits, std::int64_t words, std::uint16_t* out) {
  std::int64_t at = 0;
  for (std::int64_t w = 0; w < words; ++w) {
    std::uint64_t word = bits[w];
    for (auto base = static_cast<unsigned>(64 * w); word; word >>= 8, base += 8) {
      const auto byte = static_cast<unsigned>(word & 0xFF);
      const std::uint8_t* found = kBitPlaces.at[byte];
      for (int i = 0; i < 8; ++i) out[at + i] = static_cast<std::uint16_t>(base + found[i]);
      at += ones(byte);
    }
  }
  return at;
}

std::int64_t both(std::uint64_t* bits, const std::uint64_t* more, std::int64_t words) {
  std::int64_t count = 0;
  for (std::int64_t w = 0; w < words; ++w) {
    bits[w] &= more[w];
    count += ones(bits[w]);
  }
  return count;
}

template <class T, Op op>
void where(const void* pv, const void* pb, std::int64_t n, std::uint64_t* out) {
  const T* v = static_cast<const T*>(pv);
  T limit[8];
  for (T& x : limit) TURBOPAN_COPY(&x, pb, sizeof x);
  const auto bound = Eight<T>::load(limit);
  std::int64_t i = 0;
  for (; i + 64 <= n; i += 64) {
    std::uint64_t word = 0;
    for (int k = 0; k < 64; k += 8) word |= static_cast<std::uint64_t>(bits<op>(Eight<T>::load(v + i + k), bound)) << k;
    out[i / 64] = word;
  }
  if (i < n) {
    std::uint64_t word = 0;
    for (std::int64_t k = i; k < n; ++k) word |= static_cast<std::uint64_t>(holds<op>(v[k], limit[0])) << (k - i);
    out[i / 64] = word;
  }
}

inline std::uint64_t first_bits(std::int64_t n) { return n < 64 ? (std::uint64_t{1} << n) - 1 : ~std::uint64_t{0}; }

void between(const std::uint8_t* v, std::uint8_t first, std::uint8_t last, std::int64_t n, std::uint64_t* out) {
  for (std::int64_t i = 0; i < n; i += 64)
    out[i / 64] = first > last ? 0 : inside(v + i, first, static_cast<std::uint8_t>(last - first)) & first_bits(n - i);
}

void bytes_to_bits(const std::uint8_t* v, std::int64_t n, std::uint64_t* out) {
  std::int64_t i = 0;
  for (; i + 64 <= n; i += 64) out[i / 64] = inside(v + i, 1, 254);
  if (i < n) {
    std::uint8_t last[64] = {};
    TURBOPAN_COPY(last, v + i, static_cast<std::size_t>(n - i));
    out[i / 64] = inside(last, 1, 254);
  }
}

template <class U>
void widen(const void* pv, std::int64_t base, std::int64_t n, std::int64_t* out) {
  const U* v = static_cast<const U*>(pv);
  const auto from = static_cast<std::uint64_t>(base);
  for (std::int64_t i = 0; i < n; ++i) out[i] = static_cast<std::int64_t>(from + v[i]);
}

template <class U>
void offsets(const void* pv, std::uint32_t base, std::int64_t n, std::uint32_t* out) {
  const U* v = static_cast<const U*>(pv);
  for (std::int64_t i = 0; i < n; ++i) out[i] = base + v[i];
}

template <class U>
void decimals(const void* pv, double base, double unit, std::int64_t n, double* out) {
  const U* v = static_cast<const U*>(pv);
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  constexpr std::int32_t kMissing = sizeof(U) == 4 ? 0x7FFFFFFF : static_cast<std::int32_t>(std::numeric_limits<U>::max());
  for (std::int64_t i = 0; i < n; ++i) {
    const auto x = static_cast<std::int32_t>(v[i]);
    const double y = (base + x) / unit;
    out[i] = x == kMissing ? kNan : y;
  }
}

void bins(const double* v, double low, double scale, std::int32_t top, std::int64_t n, std::int32_t* out) {
  const double end = top;
  for (std::int64_t i = 0; i < n; ++i) {
    double x = (v[i] - low) * scale;
    x = x > 0 ? x : 0;
    x = x < end ? x : end;
    const auto bin = static_cast<std::int32_t>(x);
    out[i] = v[i] == v[i] ? bin : top + 1;
  }
}

constexpr Loops table(const char* name) {
#define ROW(T) binary<T, Op::Eq>, binary<T, Op::Ne>, binary<T, Op::Lt>, binary<T, Op::Le>, binary<T, Op::Gt>, binary<T, Op::Ge>
#define WHERE(T) {where<T, Op::Eq>, where<T, Op::Ne>, where<T, Op::Lt>, where<T, Op::Le>, where<T, Op::Gt>, where<T, Op::Ge>}
#define WIDTHS(F) {F<std::uint8_t>, F<std::uint16_t>, F<std::uint32_t>}
  return {name,
          {binary<double, Op::Add>, binary<double, Op::Sub>, binary<double, Op::Mul>, binary<double, Op::Div>, ROW(double)},
          {binary<std::int64_t, Op::Add>, binary<std::int64_t, Op::Sub>, binary<std::int64_t, Op::Mul>, nullptr, ROW(std::int64_t)},
          sum, dot, extreme<true>, extreme<false>, root, isnan32, keep_items, keep_by_bits, keep_by_bits32, places, both,
          WHERE(double), WHERE(std::int64_t), between, bytes_to_bits, WIDTHS(widen), WIDTHS(offsets), slots, WIDTHS(decimals), unbits, bins};
#undef WIDTHS
#undef WHERE
#undef ROW
}
