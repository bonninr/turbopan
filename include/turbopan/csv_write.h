// Tables as CSV text, as Python's csv.writer writes it with the least quotes.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "turbopan/buffer.h"
#include "turbopan/strings.h"

namespace turbopan::csv {

struct CsvColumn {
  enum Kind { Double, Float, Int, Uint, Bool, Text, Coded, Date };
  Kind kind = Double;
  // double, float, int64, uint64, bool; objects for Text; int64 codes into
  // `texts` for Coded, and int64 ticks since 1970 for Date (INT64_MIN: missing)
  const void* data = nullptr;
  const void* const* texts = nullptr;  // Coded: objects of strings, none missing
  std::int64_t count = 0;              // of them
  std::int64_t ticks = 1;              // Date: per second
};

struct CsvFormat {
  char delimiter = ',';
  std::string line = "\n";     // the end of a line: "\n" or "\r\n"
  std::string missing;         // ASCII without anything that needs quotes
  std::int64_t date_rows = 1;  // so many rows show their dates with the same fields
};

// Writes n rows, in blocks that follow each other. False when a cell cannot be
// written here: an object that is neither a string nor missing, text that
// UTF-8 has no form for, a carriage return in a text (which versions of Python
// treat differently), a year that has not 4 digits, or no way to write floats.
bool write_rows(const std::vector<CsvColumn>& columns, std::int64_t n, const CsvFormat& format,
                algo::StrResolver resolve, std::vector<Buffer>& out);

}  // namespace turbopan::csv
