// The proleptic Gregorian calendar.
#pragma once

#include <cstdint>

namespace turbopan::algo::detail {

struct Civil {
  std::int64_t year;
  int month, day;
};

// Proleptic Gregorian date of a day count since 0000-03-01. Years are counted
// from March, which puts the leap day last.
constexpr std::int64_t kEpoch = 719468;  // 1970-01-01
inline Civil civil(unsigned doe, std::int64_t era) {
  const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const unsigned mp = (5 * doy + 2) / 153;
  const int month = static_cast<int>(mp < 10 ? mp + 3 : mp - 9);
  return {static_cast<std::int64_t>(yoe) + era * 400 + (month <= 2 ? 1 : 0), month, static_cast<int>(doy - (153 * mp + 2) / 5 + 1)};
}
inline Civil civil(std::int64_t days) {
  const std::int64_t era = (days >= 0 ? days : days - 146096) / 146097;
  return civil(static_cast<unsigned>(days - era * 146097), era);
}
inline Civil civil(std::uint32_t days) { return civil(days % 146097, days / 146097); }  // most dates: 32 bits are quicker

inline bool leap(std::int64_t y) { return y % 4 == 0 && (y % 100 != 0 || y % 400 == 0); }

inline std::int64_t days_since_1970(std::int64_t year, std::int64_t month, std::int64_t day) {
  const std::int64_t y = year - (month <= 2 ? 1 : 0), era = (y >= 0 ? y : y - 399) / 400, of_era = y - era * 400;
  const std::int64_t of_year = (153 * (month + (month > 2 ? -3 : 9)) + 2) / 5 + day - 1;
  return era * 146097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - kEpoch;
}

}  // namespace turbopan::algo::detail
