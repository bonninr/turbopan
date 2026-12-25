// Numbers written as text.
#include "turbopan/numbers.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <limits>
#include <system_error>

#include "../io/decimal.h"
#include "algo_detail.h"

namespace turbopan::algo {

using namespace detail;

namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_blank(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

// Whether s, which starts with i or n, may be a spelling of infinity or NaN.
bool maybe_special(const char* p, i64 n) {
  const auto is = [&](const char* name) {
    for (i64 k = 0; k < n; ++k)
      if (!name[k] || (p[k] | 32) != name[k]) return false;
    return name[n] == 0;
  };
  return is("nan") || is("inf") || is("infinity");
}

int read_number(const char* p, i64 n, double* number, i64* whole) {
  *number = std::numeric_limits<double>::quiet_NaN();
  if (n == 0) return TextKind::Empty;
  const char* e = p + n;
  while (p < e && is_blank(*p)) ++p;
  while (e > p && is_blank(e[-1])) --e;
  if (p == e) return TextKind::Word;
  const bool negative = *p == '-';
  if (negative || *p == '+') ++p;
  if (p == e) return TextKind::Odd;
  if (!is_digit(*p) && *p != '.') {
    const char low = static_cast<char>(*p | 32);
    if (low >= 'a' && low <= 'z' && !((low == 'i' || low == 'n') && maybe_special(p, e - p))) return TextKind::Word;
    return TextKind::Odd;
  }
  u64 w = 0;
  const char* q = p;
  i64 digits = 0;
  for (; q < e && is_digit(*q); ++q, ++digits)
    if (digits < 19) w = w * 10 + static_cast<u64>(*q - '0');
  if (q == e) {
    if (digits > 18) return TextKind::Odd;
    *whole = negative ? -static_cast<i64>(w) : static_cast<i64>(w);
    *number = negative ? -static_cast<double>(w) : static_cast<double>(w);
    return TextKind::Int | (w > (u64{1} << 53) || digits > 17 ? TextKind::Long : 0);
  }
  i64 fraction = 0;
  if (*q == '.') {
    for (++q; q < e && is_digit(*q); ++q, ++digits, ++fraction)
      if (digits < 19) w = w * 10 + static_cast<u64>(*q - '0');
  }
  if (digits == 0) return TextKind::Odd;
  i64 exponent = 0;
  if (q < e && (*q | 32) == 'e') {
    const char* x = q + 1;
    const bool down = x < e && *x == '-';
    if (x < e && (*x == '-' || *x == '+')) ++x;
    const char* const start = x;
    while (x < e && x - start < 5 && is_digit(*x)) exponent = exponent * 10 + (*x++ - '0');
    if (x == start) return TextKind::Odd;
    if (down) exponent = -exponent;
    q = x;
  }
  if (q != e) return TextKind::Odd;
  const i64 power = exponent - fraction;
  const bool quick = digits <= 17 && w <= (u64{1} << 53) && power >= -22 && power <= 22;
  if (digits <= 19 && csv::decimal_to_double(w, power, negative, number)) return TextKind::Float | (quick ? 0 : TextKind::Long);
#ifdef __APPLE__  // its library has no from_chars for double
  *number = std::numeric_limits<double>::quiet_NaN();
  return TextKind::Odd;
#else
  const auto r = std::from_chars(p, e, *number);
  if (r.ptr != e || r.ec != std::errc{}) {
    *number = std::numeric_limits<double>::quiet_NaN();
    return TextKind::Odd;
  }
  if (negative) *number = -*number;
  return TextKind::Float | TextKind::Long;
#endif
}

}  // namespace

int read_numbers(const void* const* objects, i64 n, StrResolver resolve, double* numbers, i64* whole) {
  std::atomic<int> seen{0};
  std::atomic<bool> bad{false};
  run_chunks(chunk_count(n, 2048), n, [&](int, i64 lo, i64 hi) {
    int mine = 0;
    for (i64 i = lo; i < hi; ++i) {
      if (i + 12 < hi) TURBOPAN_PREFETCH(objects[i + 12]);
      StrRef s;
      if (!resolve(objects[i], &s)) return bad.store(true, std::memory_order_relaxed);
      whole[i] = 0;
      if (s.missing() || s.width != 1) {
        numbers[i] = std::numeric_limits<double>::quiet_NaN();
        mine |= s.missing() ? TextKind::Missing : TextKind::Odd;
        continue;
      }
      mine |= read_number(static_cast<const char*>(s.data), s.length, numbers + i, whole + i);
    }
    seen.fetch_or(mine, std::memory_order_relaxed);
  });
  return bad.load() ? -1 : seen.load();
}

namespace {

#if defined(__APPLE__) || (defined(__GLIBCXX__) && _GLIBCXX_RELEASE < 11)
template <class T>
int write_real(T, char*) {
  return 0;
}
#else
// Digits as short as they can be, laid out by the rules of Python: powers of
// ten from 1e16 on and below 1e-4 with an exponent of two digits or more.
template <class T>
int write_real(T value, char* out) {
  char* to = out;
  if (std::isnan(value)) return std::memcpy(to, "nan", 3), 3;
  if (std::signbit(value)) *to++ = '-', value = -value;
  if (std::isinf(value)) return std::memcpy(to, "inf", 3), static_cast<int>(to + 3 - out);
  if (value == 0) return std::memcpy(to, "0.0", 3), static_cast<int>(to + 3 - out);
  char made[40];
  const auto r = std::to_chars(made, made + sizeof made, value, std::chars_format::scientific);
  // d[.ddd]e[+-]dd
  char digits[24];
  int count = 0, exponent = 0;
  const char* p = made;
  for (; p < r.ptr && *p != 'e'; ++p)
    if (*p != '.') digits[count++] = *p;
  const bool down = p[1] == '-';
  for (p += 2; p < r.ptr; ++p) exponent = exponent * 10 + (*p - '0');
  if (down) exponent = -exponent;
  if (exponent >= 16 || exponent < -4) {
    *to++ = digits[0];
    if (count > 1) {
      *to++ = '.';
      std::memcpy(to, digits + 1, static_cast<size_t>(count - 1));
      to += count - 1;
    }
    *to++ = 'e';
    *to++ = down ? '-' : '+';
    int e = down ? -exponent : exponent;
    if (e >= 100) *to++ = static_cast<char>('0' + e / 100), e %= 100;
    *to++ = static_cast<char>('0' + e / 10);
    *to++ = static_cast<char>('0' + e % 10);
    return static_cast<int>(to - out);
  }
  if (exponent < 0) {
    *to++ = '0', *to++ = '.';
    for (int k = -1; k > exponent; --k) *to++ = '0';
    std::memcpy(to, digits, static_cast<size_t>(count));
    return static_cast<int>(to + count - out);
  }
  for (int k = 0; k <= exponent; ++k) *to++ = k < count ? digits[k] : '0';
  *to++ = '.';
  if (count <= exponent + 1) {
    *to++ = '0';
  } else {
    std::memcpy(to, digits + exponent + 1, static_cast<size_t>(count - exponent - 1));
    to += count - exponent - 1;
  }
  return static_cast<int>(to - out);
}
#endif

}  // namespace

int write_double(double value, char* out) { return write_real(value, out); }
int write_float(float value, char* out) { return write_real(value, out); }
int write_int(i64 value, char* out) { return static_cast<int>(std::to_chars(out, out + 24, value).ptr - out); }
int write_uint(u64 value, char* out) { return static_cast<int>(std::to_chars(out, out + 24, value).ptr - out); }

}  // namespace turbopan::algo
