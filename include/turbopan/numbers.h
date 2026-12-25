// Numbers written as text, read and written row by row.
#pragma once

#include <cstdint>
#include <string>

#include "turbopan/strings.h"

namespace turbopan::algo {

// What the rows of a column of text hold, as bits.
struct TextKind {
  enum : std::uint8_t {
    Int = 1,      // digits with a sign, within int64
    Float = 2,    // a decimal number
    Missing = 4,  // no text at all
    Empty = 8,    // ""
    Word = 16,    // surely no number in any spelling
    Odd = 32,     // for the caller to look at
    Long = 64,    // together with Int or Float: more digits or a larger power than a quick reader gets right
  };
};

// Reads every row: numbers[i] (NaN where there is none) and, for the rows of
// Int, whole[i]. Returns the kinds seen, or -1 when an object is neither a
// string nor missing. Numbers are correctly rounded. Blanks around a number
// do not matter. The resolver says width 1 for ASCII only.
int read_numbers(const void* const* objects, std::int64_t n, StrResolver resolve, double* numbers, std::int64_t* whole);

// The shortest text that reads as the same number, as Python's repr gives it.
// Returns the length; room for 32 characters is needed. 0 where the C++
// library has no function for it.
int write_double(double value, char* out);
int write_float(float value, char* out);
int write_int(std::int64_t value, char* out);
int write_uint(std::uint64_t value, char* out);

}  // namespace turbopan::algo
