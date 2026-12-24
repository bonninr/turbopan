// Gathers rows by index and keeps rows by mask.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <vector>

#include "clusters.h"
#include "turbopan/algo.h"
#include "turbopan/simd.h"

namespace turbopan::algo {

using namespace detail;

namespace {

template <class F>
void with_item(size_t size, F&& f) {
  switch (size) {
    case 1: return f(std::uint8_t{});
    case 2: return f(std::uint16_t{});
    case 4: return f(std::uint32_t{});
    case 8: return f(u64{});
    default: throw Error("take: unsupported item size");
  }
}

// f(map, fill) for a column of items T: what an item becomes, and what an
// index of -1 gives. Integers become the bits of their double when promoted.
template <class T, class F>
void with_map(const TakeColumn& col, bool missing, F&& f) {
  if constexpr (sizeof(T) == 8) {
    const T nan = std::bit_cast<T>(std::numeric_limits<double>::quiet_NaN());
    if (missing && col.promote == 'i')
      return f([](T x) { return std::bit_cast<T>(static_cast<double>(static_cast<i64>(x))); }, nan);
    if (missing && col.promote == 'u') return f([](T x) { return std::bit_cast<T>(static_cast<double>(x)); }, nan);
  }
  f([](T x) { return x; }, static_cast<T>(col.fill));
}

}  // namespace

TakeStatus take_columns(const TakeColumn* columns, i64 ncols, i64 n_src, const i64* idx, i64 n, bool allow_fill) {
  if (n <= 0 || ncols <= 0) return TakeStatus::Ok;
  i64 bytes = 0;
  size_t widest = 0;
  bool promote = false;
  for (i64 c = 0; c < ncols; ++c) {
    bytes += n * static_cast<i64>(columns[c].item_size);
    widest = std::max(widest, columns[c].item_size);
    promote |= columns[c].promote != 0;
  }
  const auto index = [idx](i64 i) { return static_cast<u64>(idx[i]); };
  std::atomic<bool> missing{false}, outside{false};
  std::vector<const TakeColumn*> near_columns;
  if (Gather::pays(n, n_src, widest, ncols) && jumps(index, n, widest)) {
    Gather gather;
    const TakeStatus status = gather.plan(n, n_src, index);
    if (status == TakeStatus::OutOfBounds || (status == TakeStatus::Missing && !allow_fill)) return TakeStatus::OutOfBounds;
    missing = status == TakeStatus::Missing;
    for (i64 c = 0; c < ncols; ++c) {
      const TakeColumn& col = columns[c];
      if (!Gather::pays(n, n_src, col.item_size, ncols)) {
        near_columns.push_back(&col);
        continue;
      }
      with_item(col.item_size, [&](auto tag) {
        using T = decltype(tag);
        const T* src = static_cast<const T*>(col.src);
        with_map<T>(col, missing.load(), [&](auto map, T fill) {
          gather.column([src](i64 first) { return src + first; }, fill, static_cast<T*>(col.out), map);
        });
      });
    }
  } else {
    for (i64 c = 0; c < ncols; ++c) near_columns.push_back(&columns[c]);
    // Whether integers become doubles has to be known before the first one.
    if (promote)
      run_chunks(chunk_count(n), n, [&](int, i64 lo, i64 hi) {
        i64 any = 0;
        for (i64 i = lo; i < hi; ++i) any |= idx[i];
        if (any < 0) missing.store(true, std::memory_order_relaxed);
      });
  }

  const bool promoted = missing.load();
  const int chunks = chunk_count(n);
  const auto edge = [&](int t) { return t >= chunks ? n : (n * t / chunks) & ~i64{63}; };
  parallel_run(static_cast<int>(near_columns.size()) * chunks, [&](int task) {
    const TakeColumn& col = *near_columns[static_cast<size_t>(task / chunks)];
    const int t = task % chunks;
    bool none = false, wrong = false;
    with_item(col.item_size, [&](auto tag) {
      using T = decltype(tag);
      const T* src = static_cast<const T*>(col.src);
      const bool past = bytes >= kStreamBytes && line_aligned(col.out);
      with_map<T>(col, promoted, [&](auto map, T fill) {
        write_lines(static_cast<T*>(col.out), edge(t), edge(t + 1), past, [&](i64 i) {
          const i64 k = idx[i];
          if (static_cast<u64>(k) < static_cast<u64>(n_src)) return map(src[k]);
          none |= k == -1;
          wrong |= k != -1;
          return fill;
        });
      });
      if (past) stream_fence();
    });
    if (none) missing.store(true, std::memory_order_relaxed);
    if (wrong) outside.store(true, std::memory_order_relaxed);
  });
  if (outside.load() || (missing.load() && !allow_fill)) return TakeStatus::OutOfBounds;
  return missing.load() ? TakeStatus::Missing : TakeStatus::Ok;
}

TakeStatus take(const void* src, size_t item_size, i64 rows, i64 n_src, const i64* idx, i64 n, bool allow_fill,
                const void* fill, void* out) {
  if (n <= 0 || rows <= 0) return TakeStatus::Ok;
  u64 bits = 0;
  with_item(item_size, [&](auto tag) {
    using T = decltype(tag);
    T f{};
    if (fill) std::memcpy(&f, fill, sizeof(T));
    bits = f;
  });
  std::vector<TakeColumn> columns(static_cast<size_t>(rows));
  for (i64 r = 0; r < rows; ++r)
    columns[static_cast<size_t>(r)] =
        TakeColumn{static_cast<const std::byte*>(src) + static_cast<size_t>(r * n_src) * item_size,
                   static_cast<std::byte*>(out) + static_cast<size_t>(r * n) * item_size, item_size, bits, 0};
  return take_columns(columns.data(), rows, n_src, idx, n, allow_fill);
}

bool take_either(const void* left, i64 nl, const i64* li, const void* right, i64 nr, const i64* ri, i64 n,
                 void* out) {
  const u64 *l = static_cast<const u64*>(left), *r = static_cast<const u64*>(right);
  u64* o = static_cast<u64*>(out);
  // Both sides as one source, the right one from the next region on.
  constexpr i64 kRegion = i64{1} << 16;
  const i64 shift = (nl + kRegion - 1) / kRegion * kRegion, both = shift + nr;
  const auto index = [&](i64 i) {
    if (li[i] >= 0) return li[i] < nl ? static_cast<u64>(li[i]) : kNoRow - 1;
    if (li[i] != -1 || ri[i] < -1 || ri[i] >= nr) return kNoRow - 1;
    return ri[i] < 0 ? kNoRow : static_cast<u64>(shift + ri[i]);
  };
  if (Gather::pays(n, both, 8) && jumps(index, n, 8)) {
    Gather gather;
    if (gather.plan(n, both, index) == TakeStatus::OutOfBounds) return false;
    gather.column([&](i64 first) { return first < shift ? l + first : r + (first - shift); }, u64{0}, o,
                  [](u64 x) { return x; });
    return true;
  }
  std::atomic<bool> bad{false};
  const int chunks = chunk_count(n, 1 << 13);
  const bool past = n * 8 >= kStreamBytes && line_aligned(out);
  const auto edge = [&](int t) { return t >= chunks ? n : (n * t / chunks) & ~i64{63}; };
  parallel_run(chunks, [&](int t) {
    bool wrong = false;
    const i64 hi = edge(t + 1);
    write_lines(o, edge(t), hi, past, [&](i64 k) {
      if (k + 16 < hi && li[k + 16] >= 0) TURBOPAN_PREFETCH(l + li[k + 16]);
      const u64 x = static_cast<u64>(li[k]), y = static_cast<u64>(ri[k]);
      if (x < static_cast<u64>(nl)) return l[x];
      wrong |= li[k] != -1;
      if (y < static_cast<u64>(nr)) return r[y];
      wrong |= ri[k] != -1;
      return u64{0};
    });
    if (past) stream_fence();
    if (wrong) bad.store(true, std::memory_order_relaxed);
  });
  return !bad.load();
}

TakeStatus take_records(const void* src, size_t record_bytes, i64 n_src, const i64* idx, i64 n, void* out) {
  if (n <= 0) return TakeStatus::Ok;
  std::atomic<bool> bad{false};
  run_chunks(chunk_count(n, 4096), n, [&](int, i64 lo, i64 hi) {
    const auto* s = static_cast<const std::byte*>(src);
    auto* o = static_cast<std::byte*>(out) + static_cast<size_t>(lo) * record_bytes;
    for (i64 i = lo; i < hi; ++i, o += record_bytes) {
      if (static_cast<u64>(idx[i]) >= static_cast<u64>(n_src)) {
        bad.store(true, std::memory_order_relaxed);
        return;
      }
      std::memcpy(o, s + static_cast<size_t>(idx[i]) * record_bytes, record_bytes);
    }
  });
  return bad.load() ? TakeStatus::OutOfBounds : TakeStatus::Ok;
}

// ---------------------------------------------------------------------------
// Masks
// ---------------------------------------------------------------------------
namespace {

constexpr i64 kBlock = 1024;

// Per-chunk output offsets of the non-zero mask bytes; the last is the total.
std::vector<i64> mask_offsets(const std::uint8_t* mask, i64 n, int chunks) {
  std::vector<i64> offsets(static_cast<size_t>(chunks) + 1, 0);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    i64 c = 0;
    for (i64 i = lo; i < hi; ++i) c += mask[i] != 0 ? 1 : 0;
    offsets[static_cast<size_t>(t) + 1] = c;
  });
  for (size_t t = 0; t + 1 < offsets.size(); ++t) offsets[t + 1] += offsets[t];
  return offsets;
}

// Appends blocks of 8-byte items to out[at, ...). They are made in a stage, so
// nothing is written past the items kept, and whole lines leave past the cache
// on request.
class Appender {
 public:
  static constexpr i64 kStage = kBlock + 80;  // items of the stage, which starts a cache line

  Appender(i64* stage, i64* out, i64 at, bool stream) : stage_(stage), out_(out), at_(at), stream_(stream) {}

  // make(p) writes up to kBlock items, and garbage up to 64 more, at p and
  // returns how many count.
  template <class Make>
  void append(Make&& make) {
    held_ += make(stage_ + held_);
    if (!stream_) {
      std::memcpy(out_ + at_, stage_, static_cast<size_t>(held_) * 8);
      at_ += held_;
      held_ = 0;
      return;
    }
    const auto address = reinterpret_cast<std::uintptr_t>(out_ + at_);
    const i64 head = std::min(held_, static_cast<i64>((64 - address % 64) % 64 / 8));  // up to the next line
    if (head > 0) {
      std::memcpy(out_ + at_, stage_, static_cast<size_t>(head) * 8);
      at_ += head;
      held_ -= head;
      std::memmove(stage_, stage_ + head, static_cast<size_t>(held_) * 8);
    }
    const i64 whole = held_ & ~i64{7};
    if (whole > 0) stream_lines(out_ + at_, stage_, static_cast<size_t>(whole) / 8);
    at_ += whole;
    held_ -= whole;
    std::memcpy(stage_, stage_ + whole, static_cast<size_t>(held_) * 8);
  }

  void finish() {
    std::memcpy(out_ + at_, stage_, static_cast<size_t>(held_) * 8);
    at_ += held_;
    held_ = 0;
    if (stream_) stream_fence();
  }

 private:
  i64* stage_;
  i64* out_;
  i64 at_;
  i64 held_ = 0;  // items in the stage
  bool stream_;
};

}  // namespace

i64 nonzero(const std::uint8_t* mask, i64 n, Buffer& out) {
  const int chunks = chunk_count(n);
  const std::vector<i64> offsets = mask_offsets(mask, n, chunks);
  out = make<i64>(offsets.back());
  const bool past = offsets.back() * 8 >= kStreamBytes;
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    alignas(64) i64 stage[Appender::kStage];
    Appender rows(stage, as<i64>(out), offsets[static_cast<size_t>(t)], past);
    for (i64 i = lo; i < hi; i += kBlock) {
      rows.append([&](i64* o) {
        i64 w = 0;
        for (i64 j = i, end = std::min(hi, i + kBlock); j < end; ++j) {
          o[w] = j;
          w += mask[j] != 0 ? 1 : 0;
        }
        return w;
      });
    }
    rows.finish();
  });
  return offsets.back();
}

i64 filter8(const void* src, const std::uint8_t* mask, i64 rows, i64 n, Buffer& out) {
  std::vector<Filter8> columns;
  for (i64 r = 0; r < rows; ++r) columns.push_back({static_cast<const i64*>(src) + r * n, false, nullptr});
  const auto allocate = [&](i64 kept) {
    out = make<i64>(rows * kept);
    for (i64 r = 0; r < rows; ++r) columns[static_cast<size_t>(r)].out = as<i64>(out) + r * kept;
    return true;
  };
  return filter8(columns, mask, n, allocate, nullptr);
}

i64 filter8(std::vector<Filter8>& columns, const std::uint8_t* mask, i64 n, const std::function<bool(i64)>& allocate,
            const std::function<Filter8Visitor()>& make_visitor) {
  const int chunks = chunk_count(n), count = static_cast<int>(columns.size());
  const std::vector<i64> offsets = mask_offsets(mask, n, chunks);
  const i64 total = offsets.back();
  if (!allocate(total)) return -1;
  const bool past = count * total * 8 >= kStreamBytes;
  const auto fn = simd::loops().keep;
  // The columns of a chunk one after the other: the thread that counted its
  // rows has some of them at hand.
  parallel_run(count * chunks, [&](int task) {
    const Filter8& column = columns[static_cast<size_t>(task % count)];
    const i64 t = task / count, lo = n * t / chunks, hi = n * (t + 1) / chunks;
    const i64* src = static_cast<const i64*>(column.src);
    alignas(64) i64 stage[Appender::kStage];
    Appender kept(stage, static_cast<i64*>(column.out), offsets[static_cast<size_t>(t)], past);
    const Filter8Visitor visit = column.visit ? make_visitor() : Filter8Visitor{};
    for (i64 i = lo; i < hi; i += kBlock)
      kept.append([&](i64* o) {
        const i64 items = fn(src + i, mask + i, std::min(kBlock, hi - i), o);
        if (visit) visit(o, items);
        return items;
      });
    kept.finish();
  });
  return total;
}

}  // namespace turbopan::algo
