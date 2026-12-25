#include "turbopan/csv_write.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>

#include "../ops/calendar.h"
#include "turbopan/numbers.h"
#include "turbopan/parallel.h"

namespace turbopan::csv {

namespace {

using i64 = std::int64_t;
using algo::StrRef;
constexpr i64 kNaT = std::numeric_limits<i64>::min();
constexpr i64 kRows = 2048;  // per task, at least

// Text that grows. room(n) before every write of up to n bytes.
class Out {
 public:
  void room(std::size_t n) {
    if (at_ + n > buffer_.size()) buffer_.resize(std::max((at_ + n) * 3 / 2, std::size_t{1} << 16));
    data_ = static_cast<char*>(buffer_.data());
  }
  char* end() { return data_ + at_; }
  void add(std::size_t n) { at_ += n; }
  void put(char c) { data_[at_++] = c; }
  void put(std::string_view s) {
    if (!s.empty()) std::memcpy(data_ + at_, s.data(), s.size());
    at_ += s.size();
  }
  std::size_t size() const { return at_; }
  Buffer finish() {
    buffer_.resize(at_);
    return std::move(buffer_);
  }

 private:
  Buffer buffer_;
  char* data_ = nullptr;
  std::size_t at_ = 0;
};

// Which characters need quotes: 1, and 2 where only a caller can tell.
struct Marks {
  std::uint8_t of[256] = {};
  explicit Marks(const CsvFormat& format) {
    of[static_cast<unsigned char>(format.delimiter)] = of['"'] = of['\n'] = 1;
    of['\r'] = format.line.size() == 2 ? 1 : 2;
  }
};

// One string as a field. False when it has no form here.
bool put_text(Out& out, const StrRef& s, const Marks& marks) {
  const auto n = static_cast<std::size_t>(s.length);
  out.room(n * 4 + 2);
  std::uint8_t seen = 0;
  if (s.width == 1) {
    const auto* p = static_cast<const unsigned char*>(s.data);
    unsigned char high = 0;
    for (std::size_t i = 0; i < n; ++i) seen |= marks.of[p[i]], high |= p[i];
    if (!seen && high < 0x80) {
      out.put(std::string_view(static_cast<const char*>(s.data), n));
      return true;
    }
  }
  const auto at = [&](std::size_t i) -> std::uint32_t {
    if (s.width == 1) return static_cast<const std::uint8_t*>(s.data)[i];
    if (s.width == 2) return static_cast<const std::uint16_t*>(s.data)[i];
    return static_cast<const std::uint32_t*>(s.data)[i];
  };
  if (s.width != 1)
    for (std::size_t i = 0; i < n; ++i)
      if (at(i) < 256) seen |= marks.of[at(i)];
  if (seen & 2) return false;
  char* to = out.end();
  char* const start = to;
  if (seen) *to++ = '"';
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint32_t c = at(i);
    if (c < 0x80) {
      if (c == '"') *to++ = '"';
      *to++ = static_cast<char>(c);
    } else if (c < 0x800) {
      *to++ = static_cast<char>(0xC0 | c >> 6);
      *to++ = static_cast<char>(0x80 | (c & 63));
    } else if (c < 0x10000) {
      if (c >= 0xD800 && c < 0xE000) return false;
      *to++ = static_cast<char>(0xE0 | c >> 12);
      *to++ = static_cast<char>(0x80 | (c >> 6 & 63));
      *to++ = static_cast<char>(0x80 | (c & 63));
    } else {
      *to++ = static_cast<char>(0xF0 | c >> 18);
      *to++ = static_cast<char>(0x80 | (c >> 12 & 63));
      *to++ = static_cast<char>(0x80 | (c >> 6 & 63));
      *to++ = static_cast<char>(0x80 | (c & 63));
    }
  }
  if (seen) *to++ = '"';
  out.add(static_cast<std::size_t>(to - start));
  return true;
}

void digits(char*& to, i64 v, int count) {
  for (int k = count - 1; k >= 0; --k, v /= 10) to[k] = static_cast<char>('0' + v % 10);
  to += count;
}

// The digits after the second that a stretch of dates shows, or -1 where all
// are whole days.
int fields_of(const i64* v, i64 n, i64 ticks) {
  const i64 day = 86400 * ticks;
  bool days = true;
  int shown = 0;
  for (i64 i = 0; i < n; ++i) {
    if (v[i] == kNaT) continue;
    if (days && v[i] % day != 0) days = false;
    if (days) continue;
    const i64 rest = v[i] % ticks;
    if (rest == 0) continue;
    for (int d = 3; d <= 9; d += 3) {
      i64 unit = ticks;  // ticks of the last digit shown
      for (int k = 0; k < d && unit > 1; ++k) unit /= 10;
      if (rest % unit == 0) {
        shown = std::max(shown, d);
        break;
      }
    }
    if (ticks == 1000000000 && shown == 9) break;
  }
  return days ? -1 : shown;
}

bool put_date(Out& out, i64 v, i64 ticks, int shown) {
  i64 days = v / (86400 * ticks);
  i64 rest = v % (86400 * ticks);
  if (rest < 0) rest += 86400 * ticks, --days;
  const algo::detail::Civil date = algo::detail::civil(days + algo::detail::kEpoch);
  if (date.year < 1000 || date.year > 9999) return false;
  out.room(32);
  char* to = out.end();
  char* const start = to;
  digits(to, date.year, 4), *to++ = '-', digits(to, date.month, 2), *to++ = '-', digits(to, date.day, 2);
  if (shown >= 0) {
    const i64 second = rest / ticks;
    *to++ = ' ', digits(to, second / 3600, 2), *to++ = ':', digits(to, second / 60 % 60, 2), *to++ = ':', digits(to, second % 60, 2);
    if (shown > 0) {
      i64 part = rest % ticks, unit = ticks;
      int have = 0;
      while (unit > 1) unit /= 10, ++have;
      for (; have > shown; --have) part /= 10;
      for (; have < shown; ++have) part *= 10;
      *to++ = '.';
      digits(to, part, shown);
    }
  }
  out.add(static_cast<std::size_t>(to - start));
  return true;
}

}  // namespace

bool write_rows(const std::vector<CsvColumn>& columns, i64 n, const CsvFormat& format, algo::StrResolver resolve,
                std::vector<Buffer>& out) {
  const Marks marks(format);
  const std::size_t width = columns.size();
  char probe[32];
  for (const CsvColumn& c : columns)
    if (c.kind == CsvColumn::Double || c.kind == CsvColumn::Float)
      if (!algo::write_double(1.0, probe)) return false;

  // The categories as fields, and the fields of the dates by stretches of rows.
  std::vector<std::vector<std::string>> coded(width);
  std::vector<std::vector<int>> shown(width);
  const i64 stretch = std::max<i64>(format.date_rows, 1), stretches = (n + stretch - 1) / stretch;
  for (std::size_t c = 0; c < width; ++c) {
    const CsvColumn& column = columns[c];
    if (column.kind == CsvColumn::Coded) {
      for (i64 k = 0; k < column.count; ++k) {
        StrRef s;
        Out one;
        if (!resolve(column.texts[k], &s) || s.missing() || !put_text(one, s, marks)) return false;
        coded[c].emplace_back(one.end() - one.size(), one.size());
      }
    } else if (column.kind == CsvColumn::Date) {
      shown[c].resize(static_cast<std::size_t>(stretches));
      const auto* v = static_cast<const i64*>(column.data);
      parallel_for(stretches, 1, [&](i64 lo, i64 hi) {
        for (i64 k = lo; k < hi; ++k)
          shown[c][static_cast<std::size_t>(k)] = fields_of(v + k * stretch, std::min(stretch, n - k * stretch), column.ticks);
      });
    }
  }

  const int tasks = static_cast<int>(std::clamp<i64>(n / kRows, 1, 4 * i64{num_threads()}));
  out.clear();
  out.resize(static_cast<std::size_t>(tasks));
  std::atomic<bool> bad{false};
  parallel_run(tasks, [&](int t) {
    const i64 lo = n * t / tasks, hi = n * (t + 1) / tasks;
    Out text;
    for (i64 i = lo; i < hi; ++i) {
      if (bad.load(std::memory_order_relaxed)) return;
      const std::size_t start = text.size();
      for (std::size_t c = 0; c < width; ++c) {
        const CsvColumn& column = columns[c];
        text.room(64 + format.missing.size());
        if (c) text.put(format.delimiter);
        switch (column.kind) {
          case CsvColumn::Double: {
            const double v = static_cast<const double*>(column.data)[i];
            if (std::isnan(v)) text.put(format.missing);
            else text.add(static_cast<std::size_t>(algo::write_double(v, text.end())));
            break;
          }
          case CsvColumn::Float: {
            const float v = static_cast<const float*>(column.data)[i];
            if (std::isnan(v)) text.put(format.missing);
            else text.add(static_cast<std::size_t>(algo::write_float(v, text.end())));
            break;
          }
          case CsvColumn::Int:
            text.add(static_cast<std::size_t>(algo::write_int(static_cast<const i64*>(column.data)[i], text.end())));
            break;
          case CsvColumn::Uint:
            text.add(static_cast<std::size_t>(algo::write_uint(static_cast<const std::uint64_t*>(column.data)[i], text.end())));
            break;
          case CsvColumn::Bool: text.put(static_cast<const bool*>(column.data)[i] ? "True" : "False"); break;
          case CsvColumn::Text: {
            const auto* objects = static_cast<const void* const*>(column.data);
#if defined(__GNUC__)
            if (i + 8 < hi) __builtin_prefetch(objects[i + 8]);
#endif
            StrRef s;
            if (!resolve(objects[i], &s)) return bad.store(true, std::memory_order_relaxed);
            if (s.missing()) text.put(format.missing);
            else if (!put_text(text, s, marks)) return bad.store(true, std::memory_order_relaxed);
            break;
          }
          case CsvColumn::Coded: {
            const i64 k = static_cast<const i64*>(column.data)[i];
            if (k >= column.count) return bad.store(true, std::memory_order_relaxed);
            const std::string_view s = k < 0 ? std::string_view(format.missing) : std::string_view(coded[c][static_cast<std::size_t>(k)]);
            text.room(s.size() + 8);
            text.put(s);
            break;
          }
          case CsvColumn::Date: {
            const i64 v = static_cast<const i64*>(column.data)[i];
            if (v == kNaT) text.put(format.missing);
            else if (!put_date(text, v, column.ticks, shown[c][static_cast<std::size_t>(i / stretch)]))
              return bad.store(true, std::memory_order_relaxed);
            break;
          }
        }
      }
      text.room(4);
      if (width == 1 && text.size() == start) text.put("\"\"");  // a line of its own, not a blank one
      text.put(format.line);
    }
    out[static_cast<std::size_t>(t)] = text.finish();
  });
  return !bad.load();
}

}  // namespace turbopan::csv
