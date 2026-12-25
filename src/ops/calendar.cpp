// Periods as dates, and differences of timestamps.
#include "calendar.h"

#include <algorithm>
#include <atomic>
#include <limits>

#include "algo_detail.h"

namespace turbopan::algo {

using namespace detail;

namespace {
constexpr i64 kNaT = std::numeric_limits<i64>::min();

inline i64 floor_of(i64 v, i64 unit) {
  const i64 q = v / unit;
  return q - (q * unit > v ? 1 : 0);
}

template <class F>
void fields(const i64* v, i64 n, i64* out, const F& f) {
  parallel_for(n, 1 << 14, [&](i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) out[i] = v[i] == kNaT ? -1 : f(v[i]);
  });
}
}  // namespace

bool period_field(DateField field, bool months, const i64* periods, i64 n, i64* out) {
  const i64 most = months ? 12 * i64{30000} : 366 * i64{30000};
  const int chunks = chunk_count(n);
  std::vector<std::uint8_t> far(static_cast<size_t>(chunks), 0);
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    bool any = false;
    for (i64 i = lo; i < hi; ++i) any |= periods[i] != kNaT && (periods[i] > most || periods[i] < -most);
    far[static_cast<size_t>(t)] = any;
  });
  if (std::find(far.begin(), far.end(), std::uint8_t{1}) != far.end()) return false;
  if (months) {
    // Counted from the year -30000 on, all are positive, and 32 bits do.
    constexpr std::uint32_t kFrom = 12 * 32000;
    const auto number = [](i64 p) { return static_cast<std::uint32_t>(p + kFrom); };
    if (field == DateField::Year) fields(periods, n, out, [&](i64 p) { return i64{number(p) / 12} - 32000 + 1970; });
    else if (field == DateField::Month) fields(periods, n, out, [&](i64 p) { return i64{number(p) % 12} + 1; });
    else if (field == DateField::Quarter) fields(periods, n, out, [&](i64 p) { return i64{number(p) % 12 / 3} + 1; });
    else return false;
    return true;
  }
  const auto date = [](i64 p) { return civil(p + kEpoch); };
  switch (field) {
    case DateField::Year: fields(periods, n, out, [&](i64 p) { return date(p).year; }); return true;
    case DateField::Month: fields(periods, n, out, [&](i64 p) { return i64{date(p).month}; }); return true;
    case DateField::Quarter: fields(periods, n, out, [&](i64 p) { return i64{(date(p).month - 1) / 3 + 1}; }); return true;
    case DateField::Day: fields(periods, n, out, [&](i64 p) { return i64{date(p).day}; }); return true;
    case DateField::DayOfWeek: fields(periods, n, out, [&](i64 p) { return p + 3 - 7 * floor_of(p + 3, 7); }); return true;
    default: return false;
  }
}

bool date_differences(const i64* a, const i64* b, i64 step, i64 n, i64* out) {
  std::atomic<bool> over{false};
  parallel_for(n, 1 << 15, [&](i64 lo, i64 hi) {
    i64 bad = 0;
    for (i64 i = lo; i < hi; ++i) {
      const i64 y = b[i * step];
      const auto d = static_cast<i64>(static_cast<u64>(a[i]) - static_cast<u64>(y));
      const bool gone = (a[i] == kNaT) | (y == kNaT);
      bad |= gone ? 0 : ((a[i] ^ y) & (a[i] ^ d)) | (d == kNaT ? -1 : 0);
      out[i] = gone ? kNaT : d;
    }
    if (bad < 0) over = true;
  });
  return !over;
}

void whole_units(const i64* values, i64 n, i64 unit, i64* out) {
  parallel_for(n, 1 << 14, [&](i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) out[i] = values[i] == kNaT ? 0 : floor_of(values[i], unit);
  });
}

bool total_seconds(const i64* values, i64 n, i64 ticks, double* out) {
  constexpr i64 kExact = i64{1} << 53;
  const auto unit = static_cast<double>(ticks);
  std::atomic<bool> small{true};
  parallel_for(n, 1 << 14, [&](i64 lo, i64 hi) {
    bool fits = true;
    for (i64 i = lo; i < hi; ++i) {
      const i64 v = values[i];
      if (v == kNaT) {
        out[i] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }
      fits &= v <= kExact && v >= -kExact;
      const auto x = static_cast<double>(v);
      auto whole = static_cast<double>(static_cast<i64>(x / unit));  // every step is exact below 2^53
      double rest = x - whole * unit;
      if (rest < 0) whole -= 1, rest += unit;
      if (rest >= unit) whole += 1, rest -= unit;
      out[i] = whole + rest / unit;
    }
    if (!fits) small = false;
  });
  return small;
}

}  // namespace turbopan::algo
