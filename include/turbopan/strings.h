// Hash, sort and match kernels over borrowed strings.
//
// Strings use the representation of the host runtime: 1, 2 or 4 bytes per
// code point, always the narrowest that fits, so equal strings have equal
// bytes. Ordering is by code point.
#pragma once

#include <cstdint>

#include "turbopan/buffer.h"

namespace turbopan::algo {

struct StrRef {
  const void* data = nullptr;
  std::int64_t length = -1;  // code points; -1 is a missing value
  std::int64_t width = 1;    // bytes per code point

  bool missing() const { return length < 0; }
};

// Resolves an opaque object to its string. False when it is neither a string
// nor a missing value. Called from worker threads.
using StrResolver = bool (*)(const void* object, StrRef* out);

// The functions below return false (or -1) when an object does not resolve.

// Group number per object (-1 for missing), numbered by sorted string or by
// first appearance, and the first row of each group. Returns the group count.
std::int64_t factorize_strings(const void* const* objects, std::int64_t n, StrResolver resolve, bool sort,
                               std::int64_t* codes, Buffer& first_rows);

// Keys for a join of two string columns: build_codes[i] is one build row with
// the string of row i, the same row for all of them (whichever a parallel
// pass came across first); probe_codes[i] is that row for an equal string, or
// -1 when the build side has none. Missing values are equal to each other.
// Also tells whether all build strings are distinct, and how many probe rows
// got -1.
bool match_string_keys(const void* const* build, std::int64_t nb, const void* const* probe, std::int64_t np,
                       StrResolver resolve, std::int64_t* build_codes, std::int64_t* probe_codes,
                       bool* distinct = nullptr, std::int64_t* unmatched = nullptr);

// Stable argsort; missing values keep their order and go last or first.
bool argsort_strings(const void* const* objects, std::int64_t n, StrResolver resolve, bool ascending, bool na_last,
                     std::int64_t* out);

// Code points per string, -1 for missing; counts the missing ones in *missing
// when given.
bool string_lengths(const void* const* objects, std::int64_t n, StrResolver resolve, std::int64_t* out,
                    std::int64_t* missing = nullptr);

enum class StrMatch { Equal, StartsWith, EndsWith, Contains };
// Tests every string against one needle; missing values get `missing`.
bool match_strings(StrMatch op, const void* const* objects, std::int64_t n, StrResolver resolve, const StrRef& needle,
                   std::uint8_t missing, std::uint8_t* out);

// Pairwise equality; `missing` where either side is missing.
bool equal_strings(const void* const* a, const void* const* b, std::int64_t n, StrResolver resolve,
                   std::uint8_t missing, std::uint8_t* out);

// out[i] = object i is a missing value.
bool missing_strings(const void* const* objects, std::int64_t n, StrResolver resolve, std::uint8_t* out);

// Estimated share of pointers that repeat an earlier one, from a sample.
double repeated_share(const void* const* objects, std::int64_t n);

}  // namespace turbopan::algo
