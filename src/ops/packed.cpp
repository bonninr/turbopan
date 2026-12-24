// Makes the small copies of columns that scans read instead.
#include "turbopan/packed.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include "algo_detail.h"
#include "turbopan/simd.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr i64 kBlock = kScanBlock;
constexpr double kInf = std::numeric_limits<double>::infinity();

i64 block_count(i64 n) { return (n + kBlock - 1) / kBlock; }

// Some values from everywhere: runs of neighbours, which share a cache line.
template <class T>
std::vector<T> sample(const T* v, i64 n) {
  constexpr i64 kRuns = 1024, kRun = 4;
  std::vector<T> found;
  if (n <= kRuns * kRun) return {v, v + n};
  found.reserve(static_cast<size_t>(kRuns * kRun));
  for (i64 r = 0; r < kRuns; ++r) {
    const i64 at = (n - kRun) / (kRuns - 1) * r;
    found.insert(found.end(), v + at, v + at + kRun);
  }
  return found;
}

// f(first block, last block, thread's part) on threads.
template <class F>
void each_part(i64 n, F&& f) {
  const i64 blocks = block_count(n);
  run_chunks(chunk_count(blocks, kGrain / kBlock), blocks, [&](int t, i64 lo, i64 hi) { f(t, lo, hi); });
}

int part_count(i64 n) { return chunk_count(block_count(n), kGrain / kBlock); }

Buffer padded(i64 bytes) {  // 64 bytes more can be read
  Buffer b(static_cast<size_t>(bytes) + 64);
  std::memset(static_cast<char*>(b.data()) + bytes, 0, 64);
  return b;
}

}  // namespace

// ---------------------------------------------------------------------------
// Codes: equal steps between the smallest and the largest values, put together
// so that every code gets about the same share of a sample.
// ---------------------------------------------------------------------------
std::shared_ptr<const Codes> Codes::make(const void* values, bool integer, i64 n) {
  constexpr std::int32_t kBins = 8192;
  if (n <= 0) return nullptr;
  std::vector<double> some;
  if (integer) {
    for (const i64 v : sample(static_cast<const i64*>(values), n)) some.push_back(static_cast<double>(v));
  } else {
    some = sample(static_cast<const double*>(values), n);
    std::erase_if(some, [](double v) { return !std::isfinite(v); });
  }
  if (some.empty()) return nullptr;
  // The ends go to the first and last bin, so that a few extreme values do
  // not take the space of all others.
  const auto cut = static_cast<std::ptrdiff_t>(some.size() / 512);
  std::nth_element(some.begin(), some.begin() + cut, some.end());
  double low = some[static_cast<size_t>(cut)];
  std::nth_element(some.begin(), some.end() - 1 - cut, some.end());
  double high = some[some.size() - 1 - static_cast<size_t>(cut)];
  if (!(high > low)) {  // one value nearly everywhere
    const double around = std::max(std::fabs(low) * 0x1p-20, 0x1p-20);
    low -= around;
    high += around;
  }
  const double scale = kBins / (high - low);
  if (!std::isfinite(scale) || !(scale > 0)) return nullptr;

  const auto& loops = simd::loops();
  std::vector<std::int32_t> bin(some.size());
  loops.bins(some.data(), low, scale, kBins - 1, static_cast<i64>(some.size()), bin.data());
  std::vector<std::int32_t> share(kBins, 0);
  for (const auto b : bin) ++share[static_cast<size_t>(b)];
  std::uint8_t code_of[kBins + 1];
  code_of[kBins] = kNan;
  const auto used = std::count_if(share.begin(), share.end(), [](auto c) { return c > 0; });
  int code = 0;
  if (used < kNan) {  // few values: a code for each and, if there are enough, for every gap
    const bool gaps = 2 * used < kNan;
    for (std::int32_t b = 0; b < kBins; ++b) {
      const auto at = static_cast<size_t>(b);
      if (b > 0 && (share[at] > 0 || (gaps && share[at - 1] > 0)) && (gaps || code + 1 < used)) ++code;
      code_of[b] = static_cast<std::uint8_t>(code);
    }
  } else {
    // At most kNan codes: a new one starts once the last one is full, or
    // before a bin that is large by itself.
    const auto full = static_cast<std::int32_t>(some.size() / 200 + 1);
    std::int32_t held = 0;
    for (std::int32_t b = 0; b < kBins; ++b) {
      const std::int32_t c = share[static_cast<size_t>(b)];
      if (held > 0 && (held >= full || c >= full) && code < kNan - 1) ++code, held = 0;
      held += c;
      code_of[b] = static_cast<std::uint8_t>(code);
    }
  }

  std::shared_ptr<Codes> made(new Codes);
  made->n_ = n;
  made->integer_ = integer;
  made->codes_ = padded(n);
  made->zones_.resize(static_cast<size_t>(2 * block_count(n)));
  struct Part {
    std::array<i64, 256> count{};
    std::array<double, 256> low_f, high_f;
    std::array<i64, 256> low_i, high_i;
    bool minus_zero = false;
  };
  std::vector<Part> parts(static_cast<size_t>(part_count(n)));
  auto* codes = static_cast<std::uint8_t*>(made->codes_.data());
  each_part(n, [&](int t, i64 first, i64 last) {
    Part& part = parts[static_cast<size_t>(t)];
    part.low_f.fill(kInf), part.high_f.fill(-kInf);
    part.low_i.fill(std::numeric_limits<i64>::max()), part.high_i.fill(std::numeric_limits<i64>::min());
    std::vector<double> stage(integer ? kBlock : 0);
    std::vector<std::int32_t> bins(kBlock);
    const auto note = [&part](const auto* v, const std::uint8_t* c, i64 m, auto& low_of, auto& high_of) {
      for (i64 i = 0; i < m; ++i) {
        const std::uint8_t k = c[i];
        ++part.count[k];
        if (v[i] < low_of[k]) low_of[k] = v[i];
        if (v[i] > high_of[k]) high_of[k] = v[i];
      }
    };
    for (i64 b = first; b < last; ++b) {
      const i64 at = b * kBlock, m = std::min(kBlock, n - at);
      std::uint8_t* c = codes + at;
      const double* v = static_cast<const double*>(values) + at;
      const i64* whole = static_cast<const i64*>(values) + at;
      if (integer) {
        for (i64 i = 0; i < m; ++i) stage[static_cast<size_t>(i)] = static_cast<double>(whole[i]);
        v = stage.data();
      }
      loops.bins(v, low, scale, kBins - 1, m, bins.data());
      for (i64 i = 0; i < m; ++i) c[i] = code_of[bins[static_cast<size_t>(i)]];
      if (integer) {
        note(whole, c, m, part.low_i, part.high_i);
      } else {
        note(v, c, m, part.low_f, part.high_f);
        u64 zeros = 0;
        for (i64 i = 0; i < m; ++i) zeros |= std::bit_cast<u64>(v[i]) == kSign;
        part.minus_zero |= zeros != 0;
      }
      std::uint8_t least = 255, most = 0;
      for (i64 i = 0; i < m; ++i) least = std::min(least, c[i]), most = std::max(most, c[i]);
      made->zones_[static_cast<size_t>(2 * b)] = least;
      made->zones_[static_cast<size_t>(2 * b + 1)] = most;
    }
  });
  Codes& all = *made;
  all.low_f_.fill(kInf), all.high_f_.fill(-kInf);
  all.low_i_.fill(std::numeric_limits<i64>::max()), all.high_i_.fill(std::numeric_limits<i64>::min());
  bool minus_zero = false;
  for (const Part& part : parts) {
    for (size_t k = 0; k < 256; ++k) {
      all.count_[k] += part.count[k];
      all.low_f_[k] = std::min(all.low_f_[k], part.low_f[k]);
      all.high_f_[k] = std::max(all.high_f_[k], part.high_f[k]);
      all.low_i_[k] = std::min(all.low_i_[k], part.low_i[k]);
      all.high_i_[k] = std::max(all.high_i_[k], part.high_i[k]);
    }
    minus_zero |= part.minus_zero;
  }
  if (integer) {
    for (size_t k = 0; k < 256; ++k) {
      if (!all.count_[k]) continue;
      all.low_f_[k] = static_cast<double>(all.low_i_[k]);
      all.high_f_[k] = static_cast<double>(all.high_i_[k]);
    }
  } else {
    all.exact_ = !minus_zero;
    for (size_t k = 0; k < kNan; ++k)
      if (all.count_[k] && all.low_f_[k] != all.high_f_[k]) all.exact_ = false;
    all.low_f_[kNan] = std::numeric_limits<double>::quiet_NaN();
  }
  return made;
}

template <class T>
Codes::Range Codes::range(int op, T bound, const std::array<T, 256>& low, const std::array<T, 256>& high) const {
  using simd::Op;
  Range r;
  const Op how = static_cast<Op>(op);
  r.inverted = how == Op::Ne;
  if (bound != bound) return r;  // no value compares to NaN, and all differ
  for (int k = 0; k < kNan; ++k) {
    const auto at = static_cast<size_t>(k);
    if (!count_[at]) continue;
    const T a = low[at], b = high[at];
    bool all = false, none = false;
    switch (how) {
      case Op::Lt: all = b < bound, none = a >= bound; break;
      case Op::Le: all = b <= bound, none = a > bound; break;
      case Op::Gt: all = a > bound, none = b <= bound; break;
      case Op::Ge: all = a >= bound, none = b < bound; break;
      default: all = a == bound && b == bound, none = b < bound || a > bound;
    }
    if (all) {
      if (r.first > r.last) r.first = k;
      r.last = k;
    } else if (!none) {
      r.unsure = k;
    }
  }
  return r;
}

Codes::Range Codes::where(int op, double bound) const { return range(op, bound, low_f_, high_f_); }

Codes::Range Codes::where(int op, i64 bound) const {
  return integer_ ? range(op, bound, low_i_, high_i_) : range(op, static_cast<double>(bound), low_f_, high_f_);
}

// ---------------------------------------------------------------------------
// Narrow
// ---------------------------------------------------------------------------
namespace {

// Up to this share of the blocks may be left out.
constexpr i64 kMostLeftOut = 16;

template <class U>
constexpr u64 kLargest = std::numeric_limits<U>::max();
// Of decimals: one below what stands for NaN.
template <class U>
constexpr std::int32_t kMissing = sizeof(U) == 4 ? 0x7FFFFFFF : static_cast<std::int32_t>(kLargest<U>);

// The least and the most of a sample, then those without 1/64 at either end.
template <class T>
std::array<T, 4> spans(std::vector<T>& some) {
  const auto cut = static_cast<std::ptrdiff_t>(some.size() / 64);
  const auto [low, high] = std::minmax_element(some.begin(), some.end());
  const T least = *low, most = *high;
  std::nth_element(some.begin(), some.begin() + cut, some.end());
  const T a = some[static_cast<size_t>(cut)];
  std::nth_element(some.begin(), some.end() - 1 - cut, some.end());
  return {least, most, a, some[some.size() - 1 - static_cast<size_t>(cut)]};
}

int width_index(int width) { return width == 1 ? 0 : width == 2 ? 1 : 2; }

}  // namespace

template <class U>
std::shared_ptr<Narrow> Narrow::pack(const i64* values, i64 n, i64 base) {
  std::shared_ptr<Narrow> made(new Narrow);
  made->n_ = n, made->base_ = base, made->integer_ = true, made->width_ = sizeof(U);
  made->data_ = padded(n * static_cast<i64>(sizeof(U)));
  made->fits_.assign(static_cast<size_t>(block_count(n)), 0);
  auto* out = static_cast<U*>(made->data_.data());
  struct Part {
    i64 least = std::numeric_limits<i64>::max(), most = std::numeric_limits<i64>::min(), left = 0;
  };
  std::vector<Part> parts(static_cast<size_t>(part_count(n)));
  std::atomic<i64> left{0};
  each_part(n, [&](int t, i64 first, i64 last) {
    Part& part = parts[static_cast<size_t>(t)];
    for (i64 b = first; b < last; ++b) {
      if (left.load(std::memory_order_relaxed) > block_count(n) / kMostLeftOut) return;
      const i64 at = b * kBlock, m = std::min(kBlock, n - at);
      const i64* v = values + at;
      u64 seen = 0;
      i64 least = part.least, most = part.most;
      for (i64 i = 0; i < m; ++i) {
        const u64 x = static_cast<u64>(v[i]) - static_cast<u64>(base);
        seen |= x;
        out[at + i] = static_cast<U>(x);
      }
      for (i64 i = 0; i < m; ++i) least = std::min(least, v[i]), most = std::max(most, v[i]);
      part.least = least, part.most = most;
      const bool fits = seen <= kLargest<U>;
      made->fits_[static_cast<size_t>(b)] = fits;
      if (!fits) left.fetch_add(1, std::memory_order_relaxed);
    }
  });
  if (left.load() > block_count(n) / kMostLeftOut) return nullptr;
  made->whole_ = left.load() == 0;
  made->least_ = parts[0].least, made->most_ = parts[0].most;
  for (const Part& p : parts) made->least_ = std::min(made->least_, p.least), made->most_ = std::max(made->most_, p.most);
  return made;
}

template <class U>
std::shared_ptr<Narrow> Narrow::pack(const double* values, i64 n, double base, double unit) {
  std::shared_ptr<Narrow> made(new Narrow);
  made->n_ = n, made->base_f_ = base, made->unit_ = unit, made->width_ = sizeof(U);
  made->data_ = padded(n * static_cast<i64>(sizeof(U)));
  made->fits_.assign(static_cast<size_t>(block_count(n)), 0);
  auto* out = static_cast<U*>(made->data_.data());
  std::atomic<i64> left{0};
  const double end = kMissing<U>;
  each_part(n, [&](int, i64 first, i64 last) {
    for (i64 b = first; b < last; ++b) {
      if (left.load(std::memory_order_relaxed) > block_count(n) / kMostLeftOut) return;
      const i64 at = b * kBlock, m = std::min(kBlock, n - at);
      const double* v = values + at;
      std::int32_t bad = 0;
      for (i64 i = 0; i < m; ++i) {
        // To the nearest integer, by a number so large that no digits after
        // the point are left. What comes out is checked, so any rounding does.
        constexpr double kRound = 0x1.8p52;
        const double k = (v[i] * unit + kRound) - kRound, x = k - base;
        const bool number = v[i] == v[i], in = x >= 0 && x < end;
        const double back = (base + x) / unit;
        // -0.0 comes back as 0.0; other bits for NaN come back as the usual ones.
        const bool same = std::bit_cast<u64>(back) == std::bit_cast<u64>(v[i]);
        const bool plain_nan = std::bit_cast<u64>(v[i]) == u64{0x7FF8000000000000};
        const bool ok = number ? in && same : plain_nan;
        bad |= !ok;
        out[at + i] = static_cast<U>(number && in ? static_cast<std::int32_t>(x) : kMissing<U>);
      }
      made->fits_[static_cast<size_t>(b)] = !bad;
      if (bad) left.fetch_add(1, std::memory_order_relaxed);
    }
  });
  if (left.load() > block_count(n) / kMostLeftOut) return nullptr;
  made->whole_ = left.load() == 0;
  return made;
}

namespace {

constexpr int kMostBits = 25, kAll = 32;
constexpr std::int64_t kMostOdd = 64;
constexpr std::uint32_t kNoNumber = 0x7FFFFFFF;  // NaN among 4-byte decimals

// TURBOPAN_BITS=0 keeps bytes, 1 takes bits wherever they are smaller.
char wish() {
  const char* w = std::getenv("TURBOPAN_BITS");
  return w ? *w : '\0';
}

}  // namespace

// From items of type U to bits, if that saves a fifth.
template <class U>
void Narrow::squeeze() {
  const i64 blocks = block_count(n_);
  const auto* from = static_cast<const U*>(data_.data());
  std::vector<Block> found(static_cast<size_t>(blocks));
  std::vector<i64> size(static_cast<size_t>(blocks), 0);
  const auto missing = [this](U x) { return !integer_ && static_cast<std::int32_t>(x) == kMissing<U>; };
  const auto length = [this](i64 b) { return std::min(kBlock, n_ - b * kBlock); };
  each_part(n_, [&](int, i64 first, i64 last) {
    for (i64 b = first; b < last; ++b) {
      if (!holds(b * kBlock)) continue;
      const U* v = from + b * kBlock;
      const i64 m = length(b);
      Block& block = found[static_cast<size_t>(b)];
      std::uint32_t low = std::numeric_limits<std::uint32_t>::max();
      for (i64 i = 0; i < m; ++i) {
        if (missing(v[i])) block.gaps = true;
        else low = std::min(low, static_cast<std::uint32_t>(v[i]));
      }
      block.low = block.gaps ? low - 1 : low;
      std::array<i64, kAll + 1> need{};
      for (i64 i = 0; i < m; ++i) ++need[static_cast<size_t>(missing(v[i]) ? 0 : std::bit_width(static_cast<std::uint32_t>(v[i]) - block.low))];
      i64 best = kBlock * 4, odd = 0;
      block.width = kAll;
      for (int w = kAll; w-- > 0;) {
        odd += need[static_cast<size_t>(w) + 1];
        if (odd > kMostOdd) break;
        const i64 bytes = kBlock / 8 * w + 6 * odd;
        if (w <= kMostBits && bytes < best) best = bytes, block.width = static_cast<std::uint8_t>(w), block.odd = static_cast<std::uint16_t>(odd);
      }
      size[static_cast<size_t>(b)] = (best + 31) / 32 * 32;
    }
  });
  i64 total = 0;
  for (size_t b = 0; b < found.size(); ++b) found[b].at = total, total += size[b];
  if (total + blocks * static_cast<i64>(sizeof(Block)) > n_ * width_ / 5 * 4) return;
  Buffer bits = padded(total);
  auto* out = static_cast<std::uint8_t*>(bits.data());
  each_part(n_, [&](int, i64 first, i64 last) {
    for (i64 b = first; b < last; ++b) {
      if (!size[static_cast<size_t>(b)]) continue;
      const Block& block = found[static_cast<size_t>(b)];
      const U* v = from + b * kBlock;
      const i64 m = length(b);
      std::uint8_t* p = out + block.at;
      std::memset(p, 0, static_cast<size_t>(size[static_cast<size_t>(b)]));
      std::uint8_t* odd = p + kBlock / 8 * block.width;
      std::uint8_t* place = odd + 4 * i64{block.odd};
      u64 held = 0;  // bits not written yet
      int count = 0;
      for (i64 i = 0; i < m; ++i) {
        std::uint32_t x = missing(v[i]) ? 0 : static_cast<std::uint32_t>(v[i]) - block.low;
        if (block.width < kAll && x >> block.width) {
          const auto at = static_cast<std::uint16_t>(i);
          std::memcpy(odd, &x, 4), odd += 4;
          std::memcpy(place, &at, 2), place += 2;
          x = 0;
        }
        held |= u64{x} << count;
        for (count += block.width; count >= 8; count -= 8, held >>= 8) *p++ = static_cast<std::uint8_t>(held);
      }
      if (count) *p = static_cast<std::uint8_t>(held);
    }
  });
  data_ = std::move(bits);
  blocks_ = std::move(found);
}

std::shared_ptr<Narrow> Narrow::finish(std::shared_ptr<Narrow> made) {
  const char how = wish();
  if (!made || made->width_ == 1 || how == '0') return made;
  if (how != '1' && made->n_ * made->width_ <= last_cache_bytes()) return made;
  if (made->width_ == 2) made->squeeze<std::uint16_t>();
  else made->squeeze<std::uint32_t>();
  return made;
}

const std::uint32_t* Narrow::unpack(i64 at, std::uint32_t* stage, std::uint32_t& low) const {
  const Block& block = blocks_[static_cast<size_t>(at / kBlock)];
  const auto* p = static_cast<const std::uint8_t*>(data_.data()) + block.at;
  low = block.low;
  const std::uint32_t* items = stage;
  if (block.width == kAll) items = reinterpret_cast<const std::uint32_t*>(p);
  else if (block.width) simd::loops().unbits(p, block.width, kBlock, stage);
  else std::memset(stage, 0, kBlock * 4);
  if (block.odd) {
    const auto* odd = reinterpret_cast<const std::uint32_t*>(p + kBlock / 8 * block.width);
    const auto* place = reinterpret_cast<const std::uint16_t*>(odd + block.odd);
    for (int k = 0; k < block.odd; ++k) stage[place[k]] = odd[k];
  }
  if (block.gaps) {
    for (i64 i = 0; i < kBlock; ++i) stage[i] = items[i] ? items[i] + low : kNoNumber;
    low = 0;
    return stage;
  }
  return items;
}

std::uint32_t Narrow::item(i64 row) const {
  const Block& block = blocks_[static_cast<size_t>(row / kBlock)];
  const auto* p = static_cast<const std::uint8_t*>(data_.data()) + block.at;
  const i64 i = row % kBlock;
  std::uint32_t x = 0;
  if (block.width == kAll) {
    std::memcpy(&x, p + 4 * i, 4);
  } else {
    const i64 bit = i * block.width;
    std::memcpy(&x, p + bit / 8, 4);
    x = x >> (bit % 8) & ((std::uint32_t{1} << block.width) - 1);
    if (block.odd && x == 0) {
      const auto* odd = reinterpret_cast<const std::uint32_t*>(p + kBlock / 8 * block.width);
      const auto* place = reinterpret_cast<const std::uint16_t*>(odd + block.odd);
      const auto* end = place + block.odd;
      const auto* found = std::lower_bound(place, end, static_cast<std::uint16_t>(i));
      if (found != end && *found == i) x = odd[found - place];
    }
  }
  return block.gaps && x == 0 ? kNoNumber : x + block.low;
}

std::shared_ptr<const Narrow> Narrow::make(const void* values, bool integer, i64 n) {
  if (n <= 0) return nullptr;
  if (integer) {
    const auto* v = static_cast<const i64*>(values);
    std::vector<i64> some = sample(v, n);
    const auto [low, high, common_low, common_high] = spans(some);
    int tried = 0;
    // First without the rare values that lie far out: their blocks may be left out.
    for (const auto& [from, to] : {std::pair{common_low, common_high}, std::pair{low, high}}) {
      const u64 span = static_cast<u64>(to) - static_cast<u64>(from);
      const int width = span <= 240 ? 1 : span <= 64000 ? 2 : span <= u64{4000000000} ? 4 : 8;
      if (width == 8 || width <= tried) continue;
      tried = width;
      // The sample in the middle of what fits.
      const auto base = [&, a = from](u64 most) { return static_cast<i64>(static_cast<u64>(a) - (most - span) / 2); };
      std::shared_ptr<Narrow> made;
      if (width == 1) made = pack<std::uint8_t>(v, n, base(255));
      if (width == 2) made = pack<std::uint16_t>(v, n, base(65535));
      if (width == 4) made = pack<std::uint32_t>(v, n, base(kLargest<std::uint32_t>));
      if (made) return finish(std::move(made));
    }
    return nullptr;
  }
  const auto* v = static_cast<const double*>(values);
  std::vector<double> some = sample(v, n);
  std::erase_if(some, [](double x) { return x != x; });
  if (some.empty()) return nullptr;
  const size_t allowed = some.size() / kMostLeftOut;
  std::vector<double> scaled;
  for (const double unit : {1.0, 10.0, 100.0, 1000.0, 10000.0}) {
    scaled.clear();
    size_t wrong = 0;
    for (const double x : some) {
      const double k = std::nearbyint(x * unit);
      if (std::fabs(k) < 0x1p51 && std::bit_cast<u64>(k / unit) == std::bit_cast<u64>(x)) scaled.push_back(k);
      else if (++wrong > allowed) break;
    }
    if (wrong > allowed || scaled.empty()) continue;
    const auto [low, high, common_low, common_high] = spans(scaled);
    int tried = 0;
    for (const auto& [from, to] : {std::pair{common_low, common_high}, std::pair{low, high}}) {
      const double span = to - from;
      const int width = span <= 240 ? 1 : span <= 64000 ? 2 : span <= 2e9 ? 4 : 8;
      if (width == 8 || width <= tried) continue;
      tried = width;
      const auto base = [&, a = from](double most) { return a - std::floor((most - span) / 2); };
      std::shared_ptr<Narrow> made;
      if (width == 1) made = pack<std::uint8_t>(v, n, base(254), unit);
      if (width == 2) made = pack<std::uint16_t>(v, n, base(65534), unit);
      if (width == 4) made = pack<std::uint32_t>(v, n, base(0x7FFFFFFE), unit);
      if (made) return finish(std::move(made));
    }
    return nullptr;  // finer steps only take more room
  }
  return nullptr;
}

std::shared_ptr<const Narrow> Narrow::make(std::shared_ptr<const Codes> codes) {
  if (!codes || !codes->floats()) return nullptr;
  std::shared_ptr<Narrow> made(new Narrow);
  made->n_ = codes->size(), made->width_ = 1, made->whole_ = true;
  made->codes_ = std::move(codes);
  return made;
}

void Narrow::ints(i64 at, i64 m, i64* out) const {
  if (in_bits()) {
    alignas(64) std::uint32_t stage[kBlock];
    std::uint32_t low;
    const std::uint32_t* items = unpack(at, stage, low);
    simd::loops().widen[2](items, static_cast<i64>(static_cast<u64>(base_) + low), m, out);
    return;
  }
  simd::loops().widen[width_index(width_)](static_cast<const std::uint8_t*>(data()) + at * width_, base_, m, out);
}

void Narrow::offsets(i64 at, i64 m, i64 from, std::uint32_t* out) const {
  const auto base = static_cast<std::uint32_t>(static_cast<u64>(base_) - static_cast<u64>(from));
  if (in_bits()) {
    alignas(64) std::uint32_t stage[kBlock];
    std::uint32_t low;
    const std::uint32_t* items = unpack(at, stage, low);
    simd::loops().offsets[2](items, base + low, m, out);
    return;
  }
  simd::loops().offsets[width_index(width_)](static_cast<const std::uint8_t*>(data()) + at * width_, base, m, out);
}

void Narrow::floats(i64 at, i64 m, double* out) const {
  if (in_bits()) {
    alignas(64) std::uint32_t stage[kBlock];
    std::uint32_t low;
    const std::uint32_t* items = unpack(at, stage, low);
    simd::loops().decimals[2](items, base_f_ + static_cast<std::int32_t>(low), unit_, m, out);
    return;
  }
  const auto* from = static_cast<const std::uint8_t*>(data()) + at * width_;
  if (codes_) {
    const double* value = codes_->floats();
    for (i64 i = 0; i < m; ++i) out[i] = value[from[i]];
  } else {
    simd::loops().decimals[width_index(width_)](from, base_f_, unit_, m, out);
  }
}

i64 Narrow::integer_at(i64 row) const {
  if (in_bits()) return static_cast<i64>(static_cast<u64>(base_) + item(row));
  const void* d = data();
  const u64 x = width_ == 1   ? static_cast<const std::uint8_t*>(d)[row]
                : width_ == 2 ? static_cast<const std::uint16_t*>(d)[row]
                              : static_cast<const std::uint32_t*>(d)[row];
  return static_cast<i64>(static_cast<u64>(base_) + x);
}

double Narrow::float_at(i64 row) const {
  const void* d = data();
  if (codes_) return codes_->floats()[static_cast<const std::uint8_t*>(d)[row]];
  if (in_bits()) {
    const std::uint32_t x = item(row);
    return x == kNoNumber ? std::numeric_limits<double>::quiet_NaN() : (base_f_ + static_cast<std::int32_t>(x)) / unit_;
  }
  const std::int32_t x = width_ == 1   ? static_cast<const std::uint8_t*>(d)[row]
                         : width_ == 2 ? static_cast<const std::uint16_t*>(d)[row]
                                       : static_cast<std::int32_t>(static_cast<const std::uint32_t*>(d)[row]);
  const std::int32_t missing = width_ == 1 ? 255 : width_ == 2 ? 65535 : 0x7FFFFFFF;
  return x == missing ? std::numeric_limits<double>::quiet_NaN() : (base_f_ + x) / unit_;
}

// ---------------------------------------------------------------------------
// Lookup
// ---------------------------------------------------------------------------
std::shared_ptr<const Lookup> Lookup::make(const i64* keys, i64 n) {
  if (n <= 0 || n >= std::numeric_limits<std::int32_t>::max()) return nullptr;
  const auto [least, most] = ends_of(keys, n);
  const u64 width = static_cast<u64>(most) - static_cast<u64>(least);
  if (width >= static_cast<u64>(4 * n + 4096) || width >= std::numeric_limits<std::int32_t>::max()) return nullptr;
  std::shared_ptr<Lookup> made(new Lookup);
  made->least_ = least, made->n_ = n, made->span_ = static_cast<std::uint32_t>(width + 1);
  const auto span = static_cast<i64>(made->span_);
  made->rows_ = Buffer(static_cast<size_t>(span + 1) * 4);
  auto* rows = static_cast<std::int32_t*>(made->rows_.data());
  rows[span] = -1;
  const auto slot = [&, from = least](i64 i) { return static_cast<std::uint32_t>(static_cast<u64>(keys[i]) - static_cast<u64>(from)); };
  const int chunks = chunk_count(n);
  if (chunks == 1) {
    std::fill(rows, rows + span, -1);
    bool repeats = false;
    for (i64 i = 0; i < n; ++i) {
      std::int32_t& row = rows[slot(i)];
      repeats |= row >= 0;
      row = static_cast<std::int32_t>(i);
    }
    return repeats ? nullptr : made;
  }
  // First the rows go to the part of the table they belong to, then a thread
  // fills each part: in its own cache, on lines that no other one writes.
  struct Item {
    std::uint32_t slot;
    std::int32_t row;
  };
  const int shift = std::max(10, std::min(16, static_cast<int>(std::bit_width(static_cast<u64>(span))) - 6));
  const i64 buckets = ((span - 1) >> shift) + 1;
  std::vector<i64> counts(static_cast<size_t>(chunks * buckets), 0);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    std::vector<i64> mine(static_cast<size_t>(buckets), 0);
    for (i64 i = lo; i < hi; ++i) ++mine[slot(i) >> shift];
    std::copy(mine.begin(), mine.end(), counts.begin() + t * buckets);
  });
  const std::vector<i64> start = scatter_positions(counts, chunks, buckets);
  Buffer items = detail::make<Item>(n);
  const bool past = n * static_cast<i64>(sizeof(Item)) > last_cache_bytes();
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    Scatter<Item> out(as<Item>(items), counts.data() + t * buckets, buckets, past);
    for (i64 i = lo; i < hi; ++i) {
      const std::uint32_t s = slot(i);
      out.put(s >> shift, {s, static_cast<std::int32_t>(i)});
    }
    out.finish();
  });
  std::atomic<bool> repeats{false};
  parallel_run(static_cast<int>(buckets), [&](int b) {
    std::fill(rows + (i64{b} << shift), rows + std::min(span, i64{b + 1} << shift), -1);
    bool again = false;
    for (i64 k = start[static_cast<size_t>(b)]; k < start[static_cast<size_t>(b) + 1]; ++k) {
      const Item x = as<Item>(items)[k];
      again |= rows[x.slot] >= 0;
      rows[x.slot] = x.row;
    }
    if (again) repeats.store(true, std::memory_order_relaxed);
  });
  if (repeats.load()) return nullptr;
  return made;
}

std::shared_ptr<const ByKey> ByKey::make(const void* values, bool integer, const Lookup& keys) {
  std::shared_ptr<ByKey> made(new ByKey);
  made->keys_ = &keys, made->integer_ = integer;
  const i64 slots = i64{keys.span()} + 1;
  const std::int32_t* rows = keys.rows();
  const auto fill = [&](auto none, auto item) {
    using T = decltype(none);
    made->width_ = sizeof(T);
    made->data_ = padded(slots * static_cast<i64>(sizeof(T)));
    T* out = static_cast<T*>(made->data_.data());
    parallel_for(slots, kGrain, [&](i64 lo, i64 hi) {
      for (i64 k = lo; k < hi; ++k) out[k] = rows[k] < 0 ? none : item(rows[k]);
    });
  };
  if (!integer) {
    const auto* v = static_cast<const double*>(values);
    fill(std::numeric_limits<double>::quiet_NaN(), [v](i64 row) { return v[row]; });
    return made;
  }
  const auto* v = static_cast<const i64*>(values);
  const auto [least, most] = ends_of(v, keys.size());
  made->least_ = least, made->most_ = most;
  const u64 width = static_cast<u64>(most) - static_cast<u64>(least);
  const auto narrow = [&, from = least](auto none) {
    using U = decltype(none);
    // The rows are read at random: small, more of them are in the near caches.
    Buffer small = detail::make<U>(keys.size());
    U* s = as<U>(small);
    run_chunks(chunk_count(keys.size()), keys.size(), [&](int, i64 lo, i64 hi) {
      for (i64 i = lo; i < hi; ++i) s[i] = static_cast<U>(static_cast<u64>(v[i]) - static_cast<u64>(from));
    });
    fill(static_cast<U>(kLargest<U>), [s](i64 row) { return s[row]; });
  };
  if (width < kLargest<std::uint8_t>) narrow(std::uint8_t{});
  else if (width < kLargest<std::uint16_t>) narrow(std::uint16_t{});
  else if (width < kLargest<std::uint32_t>) narrow(std::uint32_t{});
  else return nullptr;
  return made;
}

}  // namespace turbopan::algo
