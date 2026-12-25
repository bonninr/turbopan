// Operations on columns of text, row by row.
#include "turbopan/text.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <utility>

#include "algo_detail.h"
#include "calendar.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr i64 kLongest = 2000;        // the matcher recurses along the text
constexpr i64 kSteps = i64{1} << 20;  // for one search

bool has(const u64* set, char c) {
  const auto k = static_cast<unsigned char>(c);
  return k < 128 && (set[k >> 6] >> (k & 63) & 1) != 0;
}
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_lower(char c) { return c >= 'a' && c <= 'z'; }
bool is_upper(char c) { return c >= 'A' && c <= 'Z'; }
bool is_word(char c) { return is_digit(c) || is_lower(c) || is_upper(c) || c == '_'; }
bool is_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f'); }  // as str.isspace

const RegexNode& node_of(const Regex& r, i64 k) { return r.nodes[static_cast<size_t>(k)]; }

// The characters that a match can start with (or more), and whether it can be
// empty.
struct Opening {
  const Regex& regex;
  u64 set[2] = {0, 0};
  bool empty = false;
  std::vector<char> seen;

  explicit Opening(const Regex& r) : regex(r), seen(r.nodes.size(), 0) { follow(r.first); }
  void follow(i64 at) {
    while (!seen[static_cast<size_t>(at)]) {
      const RegexNode& node = node_of(regex, at);
      seen[static_cast<size_t>(at)] = 1;
      if (node.op == RegexNode::One || node.op == RegexNode::Many) set[0] |= node.set[0], set[1] |= node.set[1];
      if (node.op == RegexNode::Accept) empty = true;
      if (node.op == RegexNode::Accept || node.op == RegexNode::One) return;
      if (node.op == RegexNode::Loop || node.op == RegexNode::Fork) follow(node.child);
      if ((node.op == RegexNode::Many || node.op == RegexNode::Loop) && node.a > 0) return;
      at = node.op == RegexNode::Fork ? node.a : node.op == RegexNode::LoopEnd ? node_of(regex, node.child).next : node.next;
    }
  }
};

}  // namespace

bool Regex::valid() const {
  const auto inside = [&](i64 k) { return k >= 0 && k < static_cast<i64>(nodes.size()); };
  if (!inside(first) || groups < 0 || loops < 0) return false;
  return std::all_of(nodes.begin(), nodes.end(), [&](const RegexNode& node) {
    switch (node.op) {
      case RegexNode::Accept: return true;
      case RegexNode::One:
      case RegexNode::Place: return inside(node.next);
      case RegexNode::Many: return inside(node.next) && node.a >= 0;
      case RegexNode::Mark: return inside(node.next) && node.a >= 0 && node.a < 2 * groups;
      case RegexNode::Loop: return inside(node.next) && inside(node.child) && node.a >= 0 && node.c >= 0 && node.c < loops;
      case RegexNode::LoopEnd: return inside(node.child) && node_of(*this, node.child).op == RegexNode::Loop;
      case RegexNode::Fork: return inside(node.child) && inside(node.a);
      case RegexNode::Look: return inside(node.next) && inside(node.child) && node.b >= 0;
      default: return false;
    }
  });
}

Matcher::Matcher(const Regex& regex)
    : regex_(regex),
      marks_(static_cast<size_t>(2 * regex.groups), -1),
      count_(static_cast<size_t>(regex.loops), 0),
      last_(static_cast<size_t>(regex.loops), -1) {
  const Opening opening(regex);
  std::copy(opening.set, opening.set + 2, opening_);
  some_ = !opening.empty;
  if (std::popcount(opening_[0]) + std::popcount(opening_[1]) == 1)
    only_ = opening_[0] ? std::countr_zero(opening_[0]) : 64 + std::countr_zero(opening_[1]);
}

// At the start of a loop, or at the end of a round: goes round once more, or on.
bool Matcher::round(const RegexNode& loop, i64 p) {
  const auto k = static_cast<size_t>(loop.c);
  const i64 count = count_[k], last = last_[k];
  const auto again = [&] {
    count_[k] = count + 1;
    if (count >= loop.a) last_[k] = p;
    if (run(loop.child, p)) return true;
    count_[k] = count, last_[k] = last;
    return false;
  };
  if (count < loop.a) return again();
  const bool more = (loop.b < 0 || count < loop.b) && p != last;  // an empty round would go on for ever
  if (loop.way == RegexNode::Greedy) return (more && again()) || run(loop.next, p);
  return run(loop.next, p) || (more && again());
}

bool Matcher::run(i64 first, i64 p) {
  const char* text = text_.data();
  const i64 size = static_cast<i64>(text_.size());
  for (i64 at = first;;) {
    if (++steps_ > kSteps) return false;
    const RegexNode& node = node_of(regex_, at);
    switch (node.op) {
      case RegexNode::Accept:
        if ((whole_ && p != size) || p == not_empty_at_) return false;
        end_ = p;
        return true;
      case RegexNode::One:
        if (p >= size || !has(node.set, text[p])) return false;
        ++p;
        break;
      case RegexNode::Many: {
        const i64 most = node.b < 0 ? size - p : std::min(node.b, size - p);
        if (node.way == RegexNode::Lazy) {
          for (i64 k = 0;; ++k) {
            if (k >= node.a && run(node.next, p + k)) return true;
            if (k >= most || !has(node.set, text[p + k])) return false;
          }
        }
        i64 k = 0;
        while (k < most && has(node.set, text[p + k])) ++k;
        if (k < node.a) return false;
        if (node.way == RegexNode::Greedy) {
          const RegexNode& next = node_of(regex_, node.next);
          for (; k > node.a; --k) {
            if (next.op == RegexNode::One && (p + k >= size || !has(next.set, text[p + k]))) continue;
            if (run(node.next, p + k)) return true;
            if (steps_ > kSteps) return false;
          }
        }
        p += k;
        break;
      }
      case RegexNode::Mark: {
        i64& mark = marks_[static_cast<size_t>(node.a)];
        const i64 before = std::exchange(mark, p);
        if (run(node.next, p)) return true;
        mark = before;
        return false;
      }
      case RegexNode::Loop: {
        const auto k = static_cast<size_t>(node.c);
        const i64 count = std::exchange(count_[k], 0), last = std::exchange(last_[k], -1);
        if (round(node, p)) return true;
        count_[k] = count, last_[k] = last;
        return false;
      }
      case RegexNode::LoopEnd: return round(node_of(regex_, node.child), p);
      case RegexNode::Fork:
        if (run(node.child, p)) return true;
        at = node.a;
        continue;
      case RegexNode::Place: {
        const bool before = p > 0 && is_word(text[p - 1]), after = p < size && is_word(text[p]);
        bool ok = false;
        switch (node.a) {
          case RegexNode::Start: ok = p == 0; break;
          case RegexNode::StartOfLine: ok = p == 0 || text[p - 1] == '\n'; break;
          case RegexNode::End: ok = p == size; break;
          case RegexNode::EndOrNewline: ok = p == size || (p == size - 1 && text[p] == '\n'); break;
          case RegexNode::EndOfLine: ok = p == size || text[p] == '\n'; break;
          case RegexNode::Word: ok = before != after; break;
          case RegexNode::NoWord: ok = before == after; break;
          default: break;
        }
        if (!ok) return false;
        break;
      }
      case RegexNode::Look: {
        const bool whole = std::exchange(whole_, false);
        const i64 end = end_, empty = std::exchange(not_empty_at_, i64{-1});
        const bool found = p >= node.b && run(node.child, p - node.b);
        whole_ = whole, end_ = end, not_empty_at_ = empty;
        if (found != (node.a != 0)) return false;
        break;
      }
      default: return false;
    }
    at = node.next;
  }
}

Matcher::Found Matcher::search(std::string_view text, i64 from, bool anchored, bool whole, bool beyond) {
  const i64 size = static_cast<i64>(text.size());
  if (size > kLongest) return Found::Unsure;
  text_ = text, whole_ = whole, steps_ = 0;
  not_empty_at_ = beyond ? from : -1;
  for (i64 at = from; at <= size; ++at) {
    if (some_ && !anchored) {
      if (only_ >= 0) {
        const void* found = at < size ? std::memchr(text.data() + at, only_, static_cast<size_t>(size - at)) : nullptr;
        if (!found) break;
        at = static_cast<const char*>(found) - text.data();
      } else {
        while (at < size && !has(opening_, text[static_cast<size_t>(at)])) ++at;
        if (at == size) break;
      }
    }
    std::fill(marks_.begin(), marks_.end(), i64{-1});
    start_ = at;
    const bool found = run(regex_.first, at);
    if (steps_ > kSteps) return Found::Unsure;
    if (found) return Found::Yes;
    if (anchored) break;
  }
  return Found::No;
}

// ---------------------------------------------------------------------------
// Columns
// ---------------------------------------------------------------------------
char* Arena::open(size_t bytes) {
  if (blocks_.empty() || at_ + bytes > room_) {
    room_ = std::max<size_t>(bytes, blocks_.empty() ? size_t{1} << 12 : std::min<size_t>(room_ * 2, size_t{1} << 20));
    blocks_.emplace_back(new char[room_]);
    at_ = 0;
  }
  return blocks_.back().get() + at_;
}

void TextSink::close(int column, const char* data, size_t length) {
  std::uint32_t h = 2166136261u;
  for (size_t i = 0; i < length; ++i) h = (h ^ static_cast<unsigned char>(data[i])) * 16777619u;
  row_[column] = {data, static_cast<std::int32_t>(length), h};
  arena_.close(length);
}

void TextSink::put(int column, std::string_view text) {
  char* to = arena_.open(text.size());
  if (!text.empty()) std::memcpy(to, text.data(), text.size());
  close(column, to, text.size());
}

namespace {

// f(chunk) gives the function for the rows of a chunk: g(i, reference).
template <class F>
bool each_text(const void* const* objects, i64 n, StrResolver resolve, F&& f) {
  std::atomic<bool> bad{false};
  run_chunks(chunk_count(n, 1024), n, [&](int t, i64 lo, i64 hi) {
    auto&& g = f(t);
    for (i64 i = lo; i < hi; ++i) {
      if (i + 12 < hi) TURBOPAN_PREFETCH(objects[i + 12]);
      StrRef s;
      if (!resolve(objects[i], &s)) return bad.store(true, std::memory_order_relaxed);
      g(i, s);
    }
  });
  return !bad.load();
}

std::string_view view_of(const StrRef& s) { return {static_cast<const char*>(s.data), static_cast<size_t>(s.length)}; }

}  // namespace

bool map_text(const void* const* objects, i64 n, StrResolver resolve, int columns,
              const std::function<TextStep()>& make, TextColumns& out) {
  out.rows = detail::make<TextPiece>(n * columns);
  auto* rows = as<TextPiece>(out.rows);
  out.arenas.clear();
  out.arenas.resize(static_cast<size_t>(chunk_count(n, 1024)));
  return each_text(objects, n, resolve, [&](int t) {
    return [&, step = make(), arena = &out.arenas[static_cast<size_t>(t)]](i64 i, const StrRef& s) {
      TextSink sink(*arena, rows + i * columns, columns);
      if (s.missing()) {
        for (int c = 0; c < columns; ++c) sink.none(c);
      } else if (s.width != 1 || s.length > std::numeric_limits<std::int32_t>::max() / 8) {
        sink.leave();
      } else {
        step(view_of(s), sink);
      }
    };
  });
}

bool count_text(const void* const* objects, i64 n, StrResolver resolve, const std::function<TextNumber()>& make, i64* out) {
  return each_text(objects, n, resolve, [&](int) {
    return [&, number = make()](i64 i, const StrRef& s) {
      out[i] = s.missing() ? kTextMissing : s.width != 1 ? kTextLeft : number(view_of(s));
    };
  });
}

// ---------------------------------------------------------------------------
// Steps
// ---------------------------------------------------------------------------
TextStep extract_groups(const Regex& regex, bool first_must) {
  return [&regex, first_must, m = Matcher(regex)](std::string_view s, TextSink& sink) mutable {
    const auto found = m.search(s, 0);
    if (found == Matcher::Found::Unsure || (first_must && found == Matcher::Found::Yes && m.end(1) < 0)) return sink.leave();
    for (int g = 1; g <= regex.groups; ++g) {
      const i64 lo = m.start(g), hi = m.end(g);
      if (found == Matcher::Found::No || lo < 0 || hi < lo) sink.none(g - 1);
      else sink.put(g - 1, s.substr(static_cast<size_t>(lo), static_cast<size_t>(hi - lo)));
    }
  };
}

TextStep replace_matches(const Regex& regex, std::vector<std::string> between, std::vector<int> groups, i64 most) {
  return [m = Matcher(regex), between = std::move(between), groups = std::move(groups), most,
          made = std::string()](std::string_view s, TextSink& sink) mutable {
    made.clear();
    i64 copied = 0, from = 0;
    bool beyond = false;
    for (i64 k = 0; k < most; ++k) {
      const auto found = m.search(s, from, false, false, beyond);
      if (found == Matcher::Found::Unsure) return sink.leave();
      if (found == Matcher::Found::No) break;
      const i64 lo = m.start(0), hi = m.end(0);
      made.append(s.substr(static_cast<size_t>(copied), static_cast<size_t>(lo - copied)));
      made.append(between[0]);
      for (size_t g = 0; g < groups.size(); ++g) {
        const i64 a = m.start(groups[g]), b = m.end(groups[g]);
        if (a >= 0 && b > a) made.append(s.substr(static_cast<size_t>(a), static_cast<size_t>(b - a)));
        made.append(between[g + 1]);
      }
      copied = from = hi;
      beyond = lo == hi;
      if (made.size() > size_t{1} << 28) return sink.leave();
    }
    if (from == 0 && !beyond) return sink.put(0, s);
    made.append(s.substr(static_cast<size_t>(copied)));
    sink.put(0, made);
  };
}

TextStep replace_text(std::string what, std::string by, i64 most) {
  return [what = std::move(what), by = std::move(by), most, made = std::string()](std::string_view s, TextSink& sink) mutable {
    size_t at = s.find(what), copied = 0;
    if (at == std::string_view::npos || most <= 0) return sink.put(0, s);
    made.clear();
    for (i64 k = 0; k < most && at != std::string_view::npos; ++k) {
      made.append(s.substr(copied, at - copied)).append(by);
      copied = at + what.size();
      at = s.find(what, copied);
    }
    if (made.size() > size_t{1} << 28) return sink.leave();
    made.append(s.substr(copied));
    sink.put(0, made);
  };
}

TextStep slice_text(i64 start, i64 stop) {
  return [=](std::string_view s, TextSink& sink) {
    const i64 size = static_cast<i64>(s.size());
    const i64 lo = start < 0 ? std::max<i64>(size + start, 0) : std::min(start, size);
    const i64 hi = stop < 0 ? std::max<i64>(size + stop, 0) : std::min(stop, size);
    sink.put(0, hi > lo ? s.substr(static_cast<size_t>(lo), static_cast<size_t>(hi - lo)) : std::string_view{});
  };
}

TextStep pick_character(i64 place) {
  return [=](std::string_view s, TextSink& sink) {
    const i64 size = static_cast<i64>(s.size()), at = place < 0 ? size + place : place;
    if (at < 0 || at >= size) sink.none(0);
    else sink.put(0, s.substr(static_cast<size_t>(at), 1));
  };
}

TextStep strip_text(std::string characters, bool left, bool right) {
  u64 set[2] = {0, 0};
  for (const char c : characters) set[static_cast<unsigned char>(c) >> 6 & 1] |= u64{1} << (c & 63);
  return [low = set[0], high = set[1], left, right](std::string_view s, TextSink& sink) {
    const u64 drop[2] = {low, high};
    size_t lo = 0, hi = s.size();
    while (left && lo < hi && has(drop, s[lo])) ++lo;
    while (right && hi > lo && has(drop, s[hi - 1])) --hi;
    sink.put(0, s.substr(lo, hi - lo));
  };
}

namespace {

// f(piece) for the pieces of str.split; at "": runs of whitespace.
template <class F>
void each_piece(std::string_view s, const std::string& at, i64 most, F&& f) {
  size_t p = 0;
  if (!at.empty()) {
    for (i64 k = 0; most <= 0 || k < most; ++k) {
      const size_t found = at.size() == 1 ? s.find(at[0], p) : s.find(at, p);
      if (found == std::string_view::npos) break;
      f(s.substr(p, found - p));
      p = found + at.size();
    }
    return f(s.substr(p));
  }
  for (i64 k = 0;; ++k) {
    while (p < s.size() && is_space(s[p])) ++p;
    if (p == s.size()) return;
    if (most > 0 && k == most) return f(s.substr(p));
    size_t end = p;
    while (end < s.size() && !is_space(s[end])) ++end;
    f(s.substr(p, end - p));
    p = end;
  }
}

}  // namespace

TextStep split_text(std::string at, i64 most, int columns) {
  return [at = std::move(at), most, columns](std::string_view s, TextSink& sink) {
    int c = 0;
    each_piece(s, at, most, [&](std::string_view piece) {
      if (c < columns) sink.put(c++, piece);
    });
    for (; c < columns; ++c) sink.none(c);
  };
}

TextStep change_case(TextCase to) {
  return [to](std::string_view s, TextSink& sink) {
    char* out = sink.open(s.size());
    const auto lower = [](char c) { return static_cast<char>(is_upper(c) ? c + 32 : c); };
    const auto upper = [](char c) { return static_cast<char>(is_lower(c) ? c - 32 : c); };
    bool cased = false;  // the character before is a letter
    for (size_t i = 0; i < s.size(); ++i) {
      const char c = s[i];
      switch (to) {
        case TextCase::Lower: out[i] = lower(c); break;
        case TextCase::Upper: out[i] = upper(c); break;
        case TextCase::Swap: out[i] = is_upper(c) ? lower(c) : upper(c); break;
        case TextCase::Capital: out[i] = i ? lower(c) : upper(c); break;
        case TextCase::Title:
          out[i] = cased ? lower(c) : upper(c);
          cased = is_lower(c) || is_upper(c);
          break;
      }
    }
    sink.close(0, out, s.size());
  };
}

TextNumber count_matches(const Regex& regex) {
  return [m = Matcher(regex)](std::string_view s) mutable {
    i64 count = 0, from = 0;
    for (bool beyond = false;; ++count) {
      const auto found = m.search(s, from, false, false, beyond);
      if (found == Matcher::Found::Unsure) return kTextLeft;
      if (found == Matcher::Found::No) return count;
      from = m.end(0);
      beyond = m.start(0) == from;
    }
  };
}

TextNumber has_match(const Regex& regex, bool anchored, bool whole) {
  return [m = Matcher(regex), anchored, whole](std::string_view s) mutable {
    const auto found = m.search(s, 0, anchored, whole);
    return found == Matcher::Found::Unsure ? kTextLeft : i64{found == Matcher::Found::Yes};
  };
}

TextNumber count_pieces(std::string at, i64 most) {
  return [at = std::move(at), most](std::string_view s) {
    i64 count = 0;
    each_piece(s, at, most, [&](std::string_view) { ++count; });
    return count;
  };
}

namespace {

constexpr std::string_view kDays[] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"};
constexpr std::string_view kMonths[] = {"january", "february", "march",     "april",   "may",      "june",
                                        "july",    "august",   "september", "october", "november", "december"};

i64 days_in(i64 year, i64 month) {
  if (month == 2) return leap(year) ? 29 : 28;
  return month == 4 || month == 6 || month == 9 || month == 11 ? 30 : 31;
}

bool begins(std::string_view s, size_t at, std::string_view name) {  // in any case
  if (s.size() - at < name.size()) return false;
  for (size_t i = 0; i < name.size(); ++i)
    if ((s[at + i] | 32) != name[i]) return false;
  return true;
}

i64 read_date_from(std::string_view s, const std::vector<DatePart>& format) {
  if (s.empty()) return kTextMissing;
  i64 year = 1970, month = 1, day = 1, hour = 0, minute = 0, second = 0, micro = 0, half = -1, offset = 0;
  size_t p = 0;
  const auto digits = [&](size_t least, size_t most) -> i64 {
    i64 v = 0;
    size_t k = 0;
    for (; k < most && p + k < s.size() && is_digit(s[p + k]); ++k) v = v * 10 + (s[p + k] - '0');
    p += k;
    return k < least ? -1 : v;
  };
  for (const DatePart& part : format) {
    const size_t two = part.one_digit ? 1 : 2;
    i64 v = 0;
    switch (part.field) {
      case 0:
        if (p >= s.size() || s[p] != part.character) return kTextLeft;
        ++p;
        break;
      case 'Y': v = year = digits(4, 4); break;
      case 'y':
        v = digits(2, 2);
        year = v + (v <= 68 ? 2000 : 1900);
        break;
      case 'm': v = month = digits(two, 2); break;
      case 'd': v = day = digits(two, 2); break;
      case 'H': v = hour = digits(two, 2); break;
      case 'I':
        v = hour = digits(two, 2);
        if (v < 1 || v > 12) return kTextLeft;
        break;
      case 'M': v = minute = digits(two, 2); break;
      case 'S': v = second = digits(two, 2); break;
      case 'f': {
        const size_t from = p;
        v = micro = digits(1, 6);
        for (size_t k = p - from; k < 6; ++k) micro *= 10;
        break;
      }
      case 'b':
      case 'B': {
        v = -1;
        for (int k = 0; k < 12; ++k) {
          const std::string_view name = part.field == 'B' ? kMonths[k] : kMonths[k].substr(0, 3);
          if (begins(s, p, name)) v = month = k + 1, p += name.size(), k = 12;
        }
        break;
      }
      case 'p':
        half = begins(s, p, "am") ? 0 : begins(s, p, "pm") ? 1 : -1;
        v = half;
        p += 2;
        break;
      case 'z': {
        if (p >= s.size()) return kTextLeft;
        const char sign = s[p++];
        int is = DatePart::kZulu;
        if (sign == '+' || sign == '-') {
          const i64 hours = digits(2, 2);
          if (p < s.size() && s[p] == ':') ++p;
          const i64 minutes = digits(2, 2);
          if (hours < 0 || hours > 23 || minutes < 0 || minutes > 59) return kTextLeft;
          offset = hours * 60 + minutes;
          if (sign == '-') offset = -offset;
          is = static_cast<int>(offset);
        } else if (sign != 'Z') {
          return kTextLeft;
        }
        if (part.offset != DatePart::kAnyOffset && part.offset != is) return kTextLeft;
        break;
      }
      default: return kTextLeft;
    }
    if (v < 0) return kTextLeft;
  }
  if (p != s.size() || year < 1 || month < 1 || month > 12 || day < 1 || day > days_in(year, month) || hour > 23 || minute > 59 || second > 59)
    return kTextLeft;
  if (half >= 0) hour = hour % 12 + 12 * half;
  return (((days_since_1970(year, month, day) * 24 + hour) * 60 + minute - offset) * 60 + second) * 1000000 + micro;
}

}  // namespace

TextNumber read_date(std::vector<DatePart> format) {
  return [format = std::move(format)](std::string_view s) {
    const i64 found = read_date_from(s, format);
    if (found != kTextLeft) return found;
    for (const std::string_view none : {"NaT", "nat", "NAT", "nan", "NaN", "NAN"})
      if (s == none) return kTextMissing;
    return kTextLeft;
  };
}

bool date_texts(const i64* values, i64 n, i64 ticks_per_second, const std::vector<DatePart>& format, TextColumns& out) {
  constexpr i64 kNaT = std::numeric_limits<i64>::min();
  out.rows = make<TextPiece>(n);
  auto* rows = as<TextPiece>(out.rows);
  const int chunks = chunk_count(n, 1024);
  out.arenas.clear();
  out.arenas.resize(static_cast<size_t>(chunks));
  const i64 per_day = 86400 * ticks_per_second;
  std::atomic<bool> bad{false};
  run_chunks(chunks, n, [&](int t, i64 lo, i64 hi) {
    std::string made;
    const auto number = [&](i64 v, int digits) {
      made.resize(made.size() + static_cast<size_t>(digits));
      for (char* p = made.data() + made.size(); digits > 0; --digits, v /= 10) *--p = static_cast<char>('0' + v % 10);
    };
    for (i64 i = lo; i < hi; ++i) {
      TextSink sink(out.arenas[static_cast<size_t>(t)], rows + i, 1);
      if (values[i] == kNaT) {
        sink.none(0);
        continue;
      }
      if (i > lo && values[i] == values[i - 1]) {
        rows[i] = rows[i - 1];
        continue;
      }
      const i64 days = values[i] / per_day - (values[i] % per_day < 0 ? 1 : 0), ticks = values[i] - days * per_day;
      const i64 second = ticks / ticks_per_second, rest = ticks % ticks_per_second;
      const Civil date = civil(days + kEpoch);
      if (date.year < 1000 || date.year > 9999) return bad.store(true, std::memory_order_relaxed);
      made.clear();
      for (const DatePart& part : format) {
        const std::string_view month = kMonths[date.month - 1], day = kDays[(days % 7 + 11) % 7];
        const i64 hour = second / 3600;
        switch (part.field) {
          case 0: made.push_back(part.character); break;
          case 'Y': number(date.year, 4); break;
          case 'y': number(date.year % 100, 2); break;
          case 'm': number(date.month, 2); break;
          case 'd': number(date.day, 2); break;
          case 'H': number(hour, 2); break;
          case 'I': number((hour + 11) % 12 + 1, 2); break;
          case 'M': number(second / 60 % 60, 2); break;
          case 'S': number(second % 60, 2); break;
          case 'f': number(ticks_per_second > 1000000 ? rest / (ticks_per_second / 1000000) : rest * (1000000 / ticks_per_second), 6); break;
          case 'j': number(days - days_since_1970(date.year, 1, 1) + 1, 3); break;
          case 'p': made.append(hour < 12 ? "AM" : "PM"); break;
          case 'B':
          case 'b':
            made.push_back(static_cast<char>(month[0] - 32));
            made.append(part.field == 'B' ? month.substr(1) : month.substr(1, 2));
            break;
          case 'A': made.append(day); break;
          case 'a': made.append(day.substr(0, 3)); break;
          default: return bad.store(true, std::memory_order_relaxed);
        }
      }
      sink.put(0, made);
    }
  });
  return !bad.load();
}

}  // namespace turbopan::algo
