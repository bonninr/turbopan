// Operations on columns of text, row by row. They work on ASCII; every other
// row is left to the caller.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "turbopan/strings.h"

namespace turbopan::algo {

// ---------------------------------------------------------------------------
// Regular expressions: backtracking with the rules of Python's `re`
// ---------------------------------------------------------------------------
struct RegexNode {
  enum Op {
    Accept,
    One,     // a character of `set`
    Many,    // a to b (-1: any number) characters of `set`; way
    Mark,    // the text position goes to mark a
    Loop,    // the nodes from `child` on, a to b (-1: any number) times; way; c: its number. They end in LoopEnd.
    LoopEnd, // child: the Loop
    Fork,    // the nodes from `child` on, else those from a on
    Place,   // a: where the position must be, see Place
    Look,    // the nodes from `child` on match (a = 1) or do not (0), from b characters back
  };
  enum Way { Lazy, Greedy, Possessive };
  enum Place { Start, StartOfLine, End, EndOrNewline, EndOfLine, Word, NoWord };
  int op = Accept;
  int next = -1;
  int child = -1;
  int way = Greedy;
  std::int64_t a = 0, b = 0, c = 0;
  std::uint64_t set[2] = {0, 0};  // of the 128 characters
};

struct Regex {
  std::vector<RegexNode> nodes;
  int first = 0;
  int groups = 0;  // group k = 1 ... lies between marks 2k - 2 and 2k - 1
  int loops = 0;

  // Whether the numbers in `nodes` are in range.
  bool valid() const;
};

// One thread's matcher.
class Matcher {
 public:
  explicit Matcher(const Regex& regex);

  enum class Found { No, Yes, Unsure };  // Unsure: too long or too many steps
  // From position `from` on; `anchored` only there, `whole` up to the end.
  // `beyond`: an empty match at `from` does not count.
  Found search(std::string_view text, std::int64_t from, bool anchored = false, bool whole = false, bool beyond = false);
  // The bounds of group k of the last match, 0 is the match; -1 if it took no part.
  std::int64_t start(int k) const { return k ? marks_[static_cast<std::size_t>(2 * k - 2)] : start_; }
  std::int64_t end(int k) const { return k ? marks_[static_cast<std::size_t>(2 * k - 1)] : end_; }

 private:
  bool run(std::int64_t node, std::int64_t at);
  bool round(const RegexNode& loop, std::int64_t at);

  const Regex& regex_;
  std::string_view text_;
  std::vector<std::int64_t> marks_, count_, last_;
  std::int64_t start_ = -1, end_ = -1, steps_ = 0, not_empty_at_ = -1;
  std::uint64_t opening_[2] = {0, 0};  // the characters a match can start with
  bool some_ = false;                  // a match has at least one character
  bool whole_ = false;
  int only_ = -1;                      // the one character it can start with
};

// ---------------------------------------------------------------------------
// Columns
// ---------------------------------------------------------------------------
struct TextPiece {
  enum : std::int32_t { Missing = -1, Left = -2 };
  const char* data;
  std::int32_t length;  // or Missing, or Left: a row for the caller
  std::uint32_t hash;
};

// Memory whose addresses last.
class Arena {
 public:
  char* open(std::size_t bytes);         // room for so many
  void close(std::size_t used) { at_ += used; }  // of which so many are kept

 private:
  std::vector<std::unique_ptr<char[]>> blocks_;
  std::size_t at_ = 0, room_ = 0;
};

// Where the pieces of a row go.
class TextSink {
 public:
  TextSink(Arena& arena, TextPiece* row, int columns) : arena_(arena), row_(row), columns_(columns) {}
  void put(int column, std::string_view text);
  char* open(std::size_t bytes) { return arena_.open(bytes); }
  void close(int column, const char* data, std::size_t length);
  void none(int column) { row_[column] = {nullptr, TextPiece::Missing, 0}; }
  void leave() {
    for (int c = 0; c < columns_; ++c) row_[c] = {nullptr, TextPiece::Left, 0};
  }

 private:
  Arena& arena_;
  TextPiece* row_;
  int columns_;
};

struct TextColumns {
  Buffer rows;  // TextPiece: rows x columns
  std::vector<Arena> arenas;
};

using TextStep = std::function<void(std::string_view, TextSink&)>;
using TextNumber = std::function<std::int64_t(std::string_view)>;
constexpr std::int64_t kTextMissing = INT64_MIN, kTextLeft = INT64_MIN + 1;

// `make` gives every thread a function of its own. The resolver says width 1
// for ASCII only. False when an object is neither a string nor missing.
bool map_text(const void* const* objects, std::int64_t n, StrResolver resolve, int columns,
              const std::function<TextStep()>& make, TextColumns& out);
bool count_text(const void* const* objects, std::int64_t n, StrResolver resolve,
                const std::function<TextNumber()>& make, std::int64_t* out);

// The steps. A Regex must outlive the function made of it.
// `first_must`: a match without group 1 is left to the caller.
TextStep extract_groups(const Regex& regex, bool first_must = false);
TextStep replace_matches(const Regex& regex, std::vector<std::string> between, std::vector<int> groups, std::int64_t most);
TextStep replace_text(std::string what, std::string by, std::int64_t most);
TextStep slice_text(std::int64_t start, std::int64_t stop);  // INT64_MAX: to the end
TextStep pick_character(std::int64_t place);                 // missing beyond the ends
TextStep strip_text(std::string characters, bool left, bool right);
TextStep split_text(std::string at, std::int64_t most, int columns);  // at "": runs of whitespace
enum class TextCase { Lower, Upper, Title, Capital, Swap };
TextStep change_case(TextCase to);

TextNumber count_matches(const Regex& regex);
TextNumber has_match(const Regex& regex, bool anchored, bool whole);
TextNumber count_pieces(std::string at, std::int64_t most);

// One part of a date's format: a character that must be there (0), or a field
// by its strftime letter: Y (4 digits), y, m, d, H, I, M, S (2 digits), f (1 to
// 6 digits), b and B (English month names), p (AM or PM) and z (Z, +HH:MM or
// +HHMM: the time is given in UTC then).
struct DatePart {
  static constexpr int kAnyOffset = 1 << 20, kZulu = 1 << 21;
  char field = 0;
  char character = 0;
  bool one_digit = false;  // one digit will do where another is not next
  int offset = kAnyOffset;  // z: the only one that is taken, in minutes, or kZulu for the letter
};
// Microseconds since 1970, kTextMissing for a text that means no date, and
// kTextLeft for one that does not have this format.
TextNumber read_date(std::vector<DatePart> format);
// The other way, one column of pieces; also the fields j, A and a. False for
// years that do not have 4 digits.
bool date_texts(const std::int64_t* values, std::int64_t n, std::int64_t ticks_per_second,
                const std::vector<DatePart>& format, TextColumns& out);

}  // namespace turbopan::algo
