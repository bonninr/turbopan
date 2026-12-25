// Parallel, strict CSV scanner for plain files.
//
// Reads the common shape of a CSV file - one header line, equal field counts,
// columns of int64, double, bool or text - and reports everything else as
// unsupported instead of guessing, so that a caller can use a full parser.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "turbopan/buffer.h"
#include "turbopan/text.h"

namespace turbopan::csv {

enum class Type { Int64, Float64, Bool, Text, Date, None };  // None: left out

// The rows of one part of a text column, as codes into ScannedColumn::strings.
struct TextPart {
  std::int64_t first_row = 0, rows = 0;
  std::int32_t* codes = nullptr;  // per row, in ScannedColumn::values; -1 is a missing value
  std::vector<std::string_view> strings;  // while scanning: the part's own numbering
  std::vector<std::uint64_t> hashes;      // while scanning: of those strings
};

struct ScannedColumn {
  Type type = Type::Text;
  Buffer values;                         // 8 bytes reserved per row; Bool uses 1
  std::vector<TextPart> parts;           // Text
  // Text: the column's strings, repeats mostly merged. One with null data is
  // an unused number.
  std::vector<std::string_view> strings;
  // Text, when scanned flat: per row a code (int32, -1 missing) into
  // flat_entries (int64, one per row, only the coded ones meaningful), each
  // an offset into Scanned::flat_text shifted left 24 bits, or'd with the
  // length. Repeats are merged within a chunk only.
  Buffer flat_codes, flat_entries;
};

struct Scanned {
  std::vector<std::string> names;
  std::vector<ScannedColumn> columns;
  std::int64_t rows = 0;
  bool ascii = false;  // no byte above 127 in the file
  Buffer flat_text;    // when scanned flat: the file's bytes, where text columns are
  std::shared_ptr<void> storage;  // owns the bytes the strings refer to
};

struct ScanOptions {
  // AsText: texts, whatever they look like. AsDate: int64 as algo::read_date
  // gives them for the format in `dates`; the file is refused if one has another.
  enum Way : std::uint8_t { Usual, Leave, AsText, AsDate };
  bool header = true;    // false: the first line is a row, and the names are empty
  std::int64_t skip = 0;  // lines before the first one that counts
  std::vector<std::string> missing;  // spellings of missing values besides the usual ones, none of a number
  std::vector<Way> columns;          // empty: Usual for all
  std::vector<std::vector<algo::DatePart>> dates;  // for each column, or empty
  bool flat = false;
};

// The fields of the first lines that count: of one, or of two and then the
// second may be missing.
bool scan_head(const std::string& path, char delimiter, std::int64_t skip, std::vector<std::string>& fields,
               std::vector<std::string>* second, std::string& why);

// False, with the reason in `why`, when the file is not of the supported
// shape. Missing values are the empty field and the usual spellings (NA, NaN,
// null, None, ...).
//
// With options.flat, text columns come as flat_* buffers, which own their bytes,
// instead of strings; a text above 16 MiB fails.
bool scan_file(const std::string& path, char delimiter, Scanned& out, std::string& why, const ScanOptions& options = {});

}  // namespace turbopan::csv
