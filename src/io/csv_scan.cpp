#include "turbopan/csv_scan.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

#include "decimal.h"
#include "turbopan/parallel.h"

#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#define TURBOPAN_CSV_SSE2 1
#endif

#ifdef __APPLE__
#include <xlocale.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace turbopan::csv {

namespace {

using i64 = std::int64_t;
using u64 = std::uint64_t;
using u32 = std::uint32_t;

constexpr i64 kPad = 64;              // readable bytes after the last field
constexpr i64 kChunkBytes = 1 << 18;  // per task: the bytes and their tokens fit the cache of a core
constexpr i64 kMaxField = (i64{1} << 31) - 1;

// ---------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------
struct Token {
  const char* data;
  u32 length;
  bool escaped;  // holds doubled quotes
};

struct Scan {
  const char* p;
  const char* end;
  char delimiter;
};

enum class Stop { Field, Row, Bad };

// First delimiter, quote or line end at or after p. The padding holds '\n'.
const char* find_special(const char* p, char delimiter) {
#ifdef TURBOPAN_CSV_SSE2
  const __m128i d = _mm_set1_epi8(delimiter), q = _mm_set1_epi8('"'), n = _mm_set1_epi8('\n'), r = _mm_set1_epi8('\r');
  for (;; p += 16) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i hit = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(x, d), _mm_cmpeq_epi8(x, q)),
                                     _mm_or_si128(_mm_cmpeq_epi8(x, n), _mm_cmpeq_epi8(x, r)));
    const int mask = _mm_movemask_epi8(hit);
    if (mask != 0) return p + std::countr_zero(static_cast<unsigned>(mask));
  }
#else
  while (*p != delimiter && *p != '"' && *p != '\n' && *p != '\r') ++p;
  return p;
#endif
}

struct Counts {
  i64 quotes = 0, lines = 0;
  bool zero = false;  // holds a zero byte
  bool high = false;  // holds a byte above 127
};

void prefetch(const void* p) {
#ifdef TURBOPAN_CSV_SSE2
  _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__)
  __builtin_prefetch(p);
#else
  (void)p;
#endif
}

Counts count_bytes(const char* p, i64 n) {
  Counts c;
  i64 i = 0;
#ifdef TURBOPAN_CSV_SSE2
  const __m128i q = _mm_set1_epi8('"'), nl = _mm_set1_epi8('\n'), nul = _mm_setzero_si128();
  __m128i zeros = nul, quotes = nul, lines = nul, any = nul;
  while (i + 16 <= n) {
    __m128i a = nul, b = nul;  // per lane, at most 255
    for (i64 stop = std::min(n - 15, i + 255 * 16); i < stop; i += 16) {
      const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
      a = _mm_sub_epi8(a, _mm_cmpeq_epi8(x, q));
      b = _mm_sub_epi8(b, _mm_cmpeq_epi8(x, nl));
      zeros = _mm_or_si128(zeros, _mm_cmpeq_epi8(x, nul));
      any = _mm_or_si128(any, x);
    }
    quotes = _mm_add_epi64(quotes, _mm_sad_epu8(a, nul));
    lines = _mm_add_epi64(lines, _mm_sad_epu8(b, nul));
  }
  alignas(16) i64 halves[2];
  _mm_store_si128(reinterpret_cast<__m128i*>(halves), quotes);
  c.quotes = halves[0] + halves[1];
  _mm_store_si128(reinterpret_cast<__m128i*>(halves), lines);
  c.lines = halves[0] + halves[1];
  c.zero = _mm_movemask_epi8(zeros) != 0;
  c.high = _mm_movemask_epi8(any) != 0;
#endif
  for (; i < n; ++i) {
    c.quotes += p[i] == '"' ? 1 : 0;
    c.lines += p[i] == '\n' ? 1 : 0;
    c.zero |= p[i] == 0;
    c.high |= (p[i] & 0x80) != 0;
  }
  return c;
}

// Reads one field and the separator after it.
Stop next_field(Scan& s, Token& t) {
  const char* start = s.p;
  const char* stop;
  t.escaped = false;
  if (*start == '"' && start < s.end) {
    const char* q = ++start;
    for (;;) {
      q = static_cast<const char*>(std::memchr(q, '"', static_cast<std::size_t>(s.end - q)));
      if (!q) return Stop::Bad;
      if (q + 1 < s.end && q[1] == '"') {
        t.escaped = true;
        q += 2;
        continue;
      }
      break;
    }
    stop = q;
    s.p = q + 1;
  } else {
    stop = find_special(start, s.delimiter);
    s.p = stop;
  }
  if (stop - start > kMaxField) return Stop::Bad;
  t.data = start;
  t.length = static_cast<u32>(stop - start);
  if (s.p >= s.end) return Stop::Row;  // last line without a line end
  if (*s.p == s.delimiter) {
    ++s.p;
    return Stop::Field;
  }
  if (*s.p == '\r' && s.p + 1 < s.end && s.p[1] == '\n') ++s.p;
  if (*s.p != '\n') return Stop::Bad;
  ++s.p;
  return Stop::Row;
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

// Odd: a full parser might read a number here that this one does not.
enum Class : std::uint8_t { kNA = 1, kInt = 2, kFloat = 4, kBool = 8, kText = 16, kOdd = 32 };

bool is_digit(char c) { return static_cast<unsigned char>(c - '0') < 10; }

// More spellings of a missing value than the usual ones, or null.
using Spellings = const std::vector<std::string>*;

bool is_missing(const char* p, u32 n, Spellings more) {
  const auto is = [&](const char* s) { return std::strlen(s) == n && std::memcmp(p, s, n) == 0; };
  if (more)
    for (const std::string& s : *more)
      if (s.size() == n && std::memcmp(p, s.data(), n) == 0) return true;
  if (n > 8) return false;
  switch (n) {
    case 0: return true;
    case 2: return is("NA");
    case 3: return is("NaN") || is("nan") || is("N/A") || is("n/a") || is("#NA");
    case 4: return is("NULL") || is("null") || is("None") || is("<NA>") || is("#N/A") || is("-NaN") || is("-nan");
    case 6: return is("1.#IND");
    case 7: return is("-1.#IND") || is("1.#QNAN");
    case 8: return is("#N/A N/A") || is("-1.#QNAN");
    default: return false;
  }
}

Class classify_word(const char* p, u32 n, double* bool_out, Spellings more) {
  if (is_missing(p, n, more)) return kNA;
  // In upper or lower case, letter by letter.
  const auto is = [&](const char* s) { return std::equal(p, p + n, s, [](char a, char b) { return (a | 0x20) == b; }); };
  if ((n == 4 && is("true")) || (n == 5 && is("false"))) {
    *bool_out = n == 4 ? 1 : 0;
    return kBool;
  }
  // Any spelling of infinity or NaN, with signs and blanks around it.
  const char* e = p + n;
  while (p < e && (*p == ' ' || *p == '\t' || *p == '+' || *p == '-')) ++p;
  if (e - p >= 3) {
    const auto lower = [&](int i) { return static_cast<char>(p[i] | 0x20); };
    if ((lower(0) == 'i' && lower(1) == 'n' && lower(2) == 'f') || (lower(0) == 'n' && lower(1) == 'a' && lower(2) == 'n'))
      return kOdd;
  }
  return kText;
}

// Numbers with more digits or larger powers than decimal_to_double takes.
bool read_long(const char* p, const char* e, double* f) {
#ifdef __APPLE__  // its library has no from_chars for double
  static const locale_t plain = newlocale(LC_ALL_MASK, "C", nullptr);
  const std::string text(p, e);
  char* end = nullptr;
  errno = 0;
  *f = strtod_l(text.c_str(), &end, plain);
  return end == text.c_str() + text.size() && !(errno == ERANGE && (*f == 0 || std::isinf(*f)));
#else
  const auto r = std::from_chars(p, e, *f);
  return r.ptr == e && r.ec == std::errc{};
#endif
}

// Class of a field; kInt sets *i, kFloat sets *f, kBool sets *f to 0 or 1.
Class classify(const char* p, u32 n, i64* i, double* f, Spellings more) {
  const char* const e = p + n;
  if (n == 0) return kNA;
  const unsigned char c = static_cast<unsigned char>(*p);
  if (!is_digit(*p) && c != '-' && c != '.' && c != '+' && c != ' ' && c != '\t') return classify_word(p, n, f, more);

  const bool negative = *p == '-';
  const char* const digits = p + (negative ? 1 : 0);
  u64 w = 0;
  const char* q;
  if (digits < e && is_digit(*digits) && digits[1] == '.') {  // most fractions
    w = static_cast<u64>(*digits - '0');
    q = digits + 1;
  } else {
    q = read_digits(digits, e, w);
  }
  const i64 whole = q - digits;
  if (q == e && whole > 0) {
    constexpr u64 kMax = static_cast<u64>(std::numeric_limits<i64>::max());
    if (whole > 19 || w > kMax || (negative && w == 0)) return kOdd;
    *i = negative ? -static_cast<i64>(w) : static_cast<i64>(w);
    return kInt;
  }
  i64 fraction = 0;
  if (q < e && *q == '.') {
    const char* const start = ++q;
    q = read_digits(start, e, w);
    fraction = q - start;
  }
  if (whole + fraction > 0) {
    i64 exponent = 0;
    if (q < e && (*q | 0x20) == 'e') {
      const char* x = q + 1;
      const bool down = x < e && *x == '-';
      if (x < e && (*x == '-' || *x == '+')) ++x;
      const char* const start = x;
      while (x < e && x - start < 6 && is_digit(*x)) exponent = exponent * 10 + (*x++ - '0');
      if (x > start && x == e) q = x;
      if (down) exponent = -exponent;
    }
    if (q == e) {
      // Up to 19 digits are exact in w; leading zeros do not count.
      i64 significant = whole + fraction;
      for (const char* z = digits; significant > 19 && (*z == '0' || *z == '.'); ++z) significant -= *z == '0' ? 1 : 0;
      if (significant <= 19 && decimal_to_double(w, exponent - fraction, negative, f)) return kFloat;
      return read_long(p, e, f) ? kFloat : kOdd;
    }
  }

  // Not a plain number. Text, unless blanks, signs or a cut-off exponent are
  // all that keeps it from being one.
  const char* a = p;
  while (a < e && (*a == ' ' || *a == '\t' || *a == '+' || *a == '-')) ++a;
  if (a == e) return is_missing(p, n, more) ? kNA : kOdd;
  if (!is_digit(*a) && *a != '.') return classify_word(p, n, f, more);
  while (a < e && is_digit(*a)) ++a;
  if (a < e && *a == '.') ++a;
  while (a < e && is_digit(*a)) ++a;
  if (a < e && (*a | 0x20) == 'e') {
    ++a;
    if (a < e && (*a == '+' || *a == '-')) ++a;
    while (a < e && is_digit(*a)) ++a;
  }
  while (a < e && (*a == ' ' || *a == '\t')) ++a;
  if (a == e) return kOdd;
  return classify_word(p, n, f, more);
}

// ---------------------------------------------------------------------------
// Chunks
// ---------------------------------------------------------------------------
struct Part {  // one column of one chunk
  std::uint8_t seen = 0;
  TextPart text;
};

struct Chunk {
  bool last = false;  // ends the file
  i64 first_row = 0, rows = 0;
  std::vector<Part> parts;
  std::deque<std::string> unescaped;
  // Scanning flat: texts are copied, end to end, to flat_text at file_at
  // (their sum fits in the chunk's bytes); `copied` of them so far.
  char* flat_text = nullptr;
  i64 file_at = 0, copied = 0;
};

// The bytes of [p, p + n) as one word, n <= 8, with fixed-size loads only
// (none outside the range): equal ranges of one length give equal words.
inline u64 tail_word(const char* p, u32 n) {
  if (n >= 4) {
    std::uint32_t lo, hi;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + n - 4, 4);
    return u64{lo} << 32 | hi;
  }
  if (n == 0) return 0;
  return u64{static_cast<unsigned char>(p[0])} << 16 | u64{static_cast<unsigned char>(p[n / 2])} << 8 |
         static_cast<unsigned char>(p[n - 1]);
}

u64 hash_bytes(const char* p, u32 n) {
  u64 h = n * 0x9E3779B97F4A7C15ull, w;
  if (n > 8) {
    const char* const last = p + n - 8;
    for (; p < last; p += 8) {
      std::memcpy(&w, p, 8);
      h = (h ^ w) * 0xD6E8FEB86659FD93ull;
      h ^= h >> 32;
    }
    std::memcpy(&w, last, 8);  // overlaps the words before when n is not a multiple of 8
  } else if (n == 8) {
    std::memcpy(&w, p, 8);
  } else {
    w = tail_word(p, n);
  }
  h = (h ^ w) * 0xD6E8FEB86659FD93ull;
  h = (h ^ h >> 32) * 0x9E3779B97F4A7C15ull;
  return h ^ h >> 29;
}

// a == b, inline for short strings.
inline bool same_text(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  const auto n = static_cast<u32>(a.size());
  if (n > 16) return std::memcmp(a.data(), b.data(), n) == 0;
  if (n >= 8) {
    u64 x0, y0, x1, y1;
    std::memcpy(&x0, a.data(), 8);
    std::memcpy(&y0, b.data(), 8);
    std::memcpy(&x1, a.data() + n - 8, 8);
    std::memcpy(&y1, b.data() + n - 8, 8);
    return ((x0 ^ y0) | (x1 ^ y1)) == 0;
  }
  return tail_word(a.data(), n) == tail_word(b.data(), n);
}

// Numbers the strings of a whole text column (column.strings) and rewrites
// the codes of its parts to match. Repeats across parts are merged when a
// sample shows that strings repeat; otherwise the parts' strings are laid end
// to end.
//
// Merging goes through one table that all threads fill. A slot holds a tag of
// the hash and the address of the string's record, which a thread writes to a
// block of its own in `arena` before it claims the slot. A record is the
// size, the number and the bytes of a string: the strings a lookup compares
// with lie close together, and so do those of neighbouring numbers. Numbers
// are handed out in blocks; those a thread leaves over stay empty in
// column.strings (null data).
void merge_text(ScannedColumn& column, std::vector<Buffer>& arena) {
  constexpr int kBits = 8;  // one string in 256 is in the sample
  auto& parts = column.parts;
  const auto np = static_cast<int>(parts.size());
  std::vector<std::int32_t> part_base(parts.size() + 1, 0);
  for (std::size_t p = 0; p < parts.size(); ++p)
    part_base[p + 1] = part_base[p] + static_cast<std::int32_t>(parts[p].strings.size());
  const auto total = static_cast<std::size_t>(part_base.back());
  if (total == 0) return;

  // How many of the sampled strings repeat? A merged string saves a Python
  // object, which costs several lookups.
  bool merge = parts.size() > 1;  // a part by itself holds each string once, or hardly any twice
  std::size_t expected = total;
  if (parts.size() > 1) {
    std::vector<std::vector<u64>> found(parts.size());
    parallel_run(np, [&](int p) {
      for (const u64 h : parts[static_cast<std::size_t>(p)].hashes)
        if (h >> (64 - kBits) == 0) found[static_cast<std::size_t>(p)].push_back(h);
    });
    std::vector<u64> sample;
    for (const auto& f : found) sample.insert(sample.end(), f.begin(), f.end());
    std::sort(sample.begin(), sample.end());
    const auto distinct = static_cast<std::size_t>(std::unique(sample.begin(), sample.end()) - sample.begin());
    if (sample.size() >= 256) {
      merge = distinct * 2 <= sample.size();
      expected = std::min(total, (distinct + distinct / 4 + 16) << kBits);
    }
  }

  constexpr u32 kIds = 64;                   // numbers a thread takes at a time
  constexpr std::size_t kBlock = 64 * 1024;  // bytes of records, likewise
  constexpr u64 kAddress = (u64{1} << 48) - 1;
  struct Scratch {
    u64 run = 0;
    char* at = nullptr;
    char* end = nullptr;
    u32 id = 0, id_end = 0;
  };
  static std::atomic<u64> runs{0};
  thread_local Scratch scratch;
  std::vector<std::vector<std::int32_t>> maps(parts.size());  // a part's numbers -> the column's
  bool merged = false;
  for (std::size_t slots = expected * 2 + 1024; merge && !merged; slots *= 4) {
    if (slots >= (u64{1} << 32)) break;
    const u64 run = ++runs;
    const std::size_t capacity = slots / 2;  // numbers; the table stays half empty
    Buffer table_buffer(slots * sizeof(u64));
    u64* const table = static_cast<u64*>(table_buffer.data());
    parallel_for(static_cast<i64>(slots), 1 << 16, [&](i64 lo, i64 hi) {
      std::memset(table + lo, 0, static_cast<std::size_t>(hi - lo) * sizeof(u64));
    });
    column.strings.assign(capacity, std::string_view());
    std::vector<Buffer> blocks;
    std::mutex blocks_lock;
    std::atomic<u32> next{0};
    std::atomic<int> stop{0};  // 1: the table is too small; 2: an address does not fit a slot
    parallel_run(np, [&](int p) {
      const TextPart& part = parts[static_cast<std::size_t>(p)];
      auto& map = maps[static_cast<std::size_t>(p)];
      map.resize(part.strings.size());
      Scratch& mine = scratch;
      if (mine.run != run) mine = Scratch{run};
      constexpr std::size_t kBatch = 16;
      std::size_t at[kBatch];
      for (std::size_t first = 0; first < part.strings.size(); first += kBatch) {
        if (stop.load(std::memory_order_relaxed)) return;
        const std::size_t last = std::min(part.strings.size(), first + kBatch);
        for (std::size_t k = first; k < last; ++k) {
          at[k - first] = static_cast<std::size_t>((static_cast<u64>(static_cast<u32>(part.hashes[k])) * slots) >> 32);
          prefetch(table + at[k - first]);
        }
        for (std::size_t k = first; k < last; ++k) {
          const u64 v = std::atomic_ref<u64>(table[at[k - first]]).load(std::memory_order_relaxed);
          if (v) prefetch(reinterpret_cast<const char*>(v & kAddress));
        }
        for (std::size_t k = first; k < last; ++k) {
          const std::string_view s = part.strings[k];
          const u64 tag = part.hashes[k] >> 48;
          const auto size = static_cast<u32>(s.size());
          for (std::size_t j = at[k - first];; j = j + 1 == slots ? 0 : j + 1) {
            const std::atomic_ref<u64> slot(table[j]);
            u64 v = slot.load(std::memory_order_acquire);
            if (v == 0) {
              // The record first: a claimed slot is read by the others at once.
              const std::size_t need = (8 + s.size() + 7) & ~std::size_t{7};
              if (mine.id == mine.id_end) {
                const u32 id = next.fetch_add(kIds);
                if (id + kIds > capacity) {
                  stop.store(1);
                  return;
                }
                mine.id = id;
                mine.id_end = id + kIds;
              }
              if (static_cast<std::size_t>(mine.end - mine.at) < need) {
                Buffer block(std::max(need, kBlock));
                mine.at = static_cast<char*>(block.data());
                mine.end = mine.at + block.size();
                const std::lock_guard<std::mutex> hold(blocks_lock);
                blocks.push_back(std::move(block));
              }
              char* const record = mine.at;
              if (reinterpret_cast<u64>(record) & ~kAddress) {
                stop.store(2);
                return;
              }
              std::memcpy(record, &size, 4);
              std::memcpy(record + 4, &mine.id, 4);
              std::memcpy(record + 8, s.data(), s.size());
              if (slot.compare_exchange_strong(v, tag << 48 | reinterpret_cast<u64>(record))) {
                column.strings[mine.id] = std::string_view(record + 8, s.size());
                map[k] = static_cast<std::int32_t>(mine.id++);
                mine.at += need;
                break;
              }
              // Another thread took the slot; v is its record.
            }
            if (v >> 48 != tag) continue;
            const char* const record = reinterpret_cast<const char*>(v & kAddress);
            u32 other;
            std::memcpy(&other, record, 4);
            if (other != size || std::memcmp(record + 8, s.data(), s.size()) != 0) continue;
            std::memcpy(&map[k], record + 4, 4);
            break;
          }
        }
      }
    });
    if (stop.load() == 2) break;
    if (stop.load() == 1) continue;
    column.strings.resize(std::min<std::size_t>(capacity, next.load()));
    for (Buffer& block : blocks) arena.push_back(std::move(block));
    merged = true;
  }

  if (!merged) {
    column.strings.clear();
    column.strings.reserve(total);
    for (auto& part : parts) column.strings.insert(column.strings.end(), part.strings.begin(), part.strings.end());
  }
  parallel_run(np, [&](int p) {
    auto& part = parts[static_cast<std::size_t>(p)];
    if (merged) {
      const std::int32_t* map = maps[static_cast<std::size_t>(p)].data();
      for (i64 r = 0; r < part.rows; ++r)
        if (part.codes[r] >= 0) part.codes[r] = map[part.codes[r]];
    } else {
      const std::int32_t base = part_base[static_cast<std::size_t>(p)];
      for (i64 r = 0; r < part.rows; ++r)
        if (part.codes[r] >= 0) part.codes[r] += base;
    }
    part.strings = {};
    part.hashes = {};
  });
}

// Numbers the strings of a column part. Stops looking for repeats when there
// are hardly any.
class TextCollector {
 public:
  // With entries, also copies each new string to the chunk's flat text and
  // writes its place there (offset << 24 | length), and keeps no strings
  // once nearly all differ.
  // `unique` (flat only) is shared by the column's chunks: once one finds
  // nearly all strings differ, the others stop looking for repeats too.
  TextCollector(TextPart& out, i64* entries, Chunk& chunk, std::atomic<bool>* unique)
      : out_(out), slots_(1024, 0), entries_(entries), chunk_(chunk), shared_unique_(unique) {
    unique_ = unique && unique->load(std::memory_order_relaxed);
  }

  // The code of s, which comes from the given row.
  std::int32_t add(std::string_view s, i64 row) {
    const std::int32_t next = count_;
    if (entries_ && s.size() >= kFlatLength) {
      too_long_ = true;
      return -1;
    }
    if (!unique_ && next >= 2048 && i64{next} * 4 > row * 3) {
      unique_ = true;
      if (shared_unique_) shared_unique_->store(true, std::memory_order_relaxed);
      if (!entries_) {
        const auto rows = static_cast<std::size_t>(out_.rows);
        out_.strings.reserve(rows);
        out_.hashes.reserve(rows);
      }
    }
    if (unique_) {
      ++count_;
      if (entries_) {
        copy(next, s);
        return next;
      }
      out_.strings.push_back(s);
      out_.hashes.push_back(hash_bytes(s.data(), static_cast<u32>(s.size())));
      return next;
    }
    const u64 h = hash_bytes(s.data(), static_cast<u32>(s.size()));
    // A slot holds the low half of a hash and code + 1; 0 is empty.
    const auto low = static_cast<u32>(h);
    std::size_t at_slot = low & (slots_.size() - 1);
    for (; slots_[at_slot]; at_slot = (at_slot + 1) & (slots_.size() - 1)) {
      const u64 slot = slots_[at_slot];
      if (static_cast<u32>(slot >> 32) != low) continue;
      const auto k = static_cast<std::int32_t>(slot) - 1;
      if (same_text(out_.strings[static_cast<std::size_t>(k)], s)) return k;
    }
    slots_[at_slot] = u64{low} << 32 | static_cast<u32>(next + 1);
    ++count_;
    if (!entries_) out_.hashes.push_back(h);
    out_.strings.push_back(s);
    if (entries_) copy(next, s);
    if (static_cast<std::size_t>(count_) * 2 > slots_.size()) {
      std::vector<u64> bigger(slots_.size() * 4, 0);
      for (const u64 slot : slots_) {
        if (!slot) continue;
        std::size_t j = static_cast<u32>(slot >> 32) & (bigger.size() - 1);
        while (bigger[j]) j = (j + 1) & (bigger.size() - 1);
        bigger[j] = slot;
      }
      slots_.swap(bigger);
    }
    return next;
  }

  bool too_long() const { return too_long_; }
  std::int32_t size() const { return count_; }

 private:
  void copy(std::int32_t code, std::string_view s) {
    const i64 at = chunk_.file_at + chunk_.copied;
    if (!s.empty()) std::memcpy(chunk_.flat_text + at, s.data(), s.size());
    chunk_.copied += static_cast<i64>(s.size());
    entries_[code] = at << 24 | static_cast<i64>(s.size());
  }

  static constexpr std::size_t kFlatLength = std::size_t{1} << 24;
  TextPart& out_;
  std::vector<u64> slots_;
  i64* entries_;
  Chunk& chunk_;
  std::atomic<bool>* shared_unique_;
  std::int32_t count_ = 0;
  bool unique_ = false;
  bool too_long_ = false;
};

#ifdef TURBOPAN_CSV_SSE2
// tokenize() for plain lines: no quotes or carriage returns, and `width` fields
// in every row. False when there is anything else.
bool tokenize_plain(const char* p, const char* end, char delimiter, std::size_t width, i64 rows,
                    std::vector<Token>& tokens) {
  tokens.resize(static_cast<std::size_t>(rows) * width);
  const __m128i d = _mm_set1_epi8(delimiter), q = _mm_set1_epi8('"'), n = _mm_set1_epi8('\n'), r = _mm_set1_epi8('\r');
  const auto stride = static_cast<std::size_t>(rows);
  Token* const out = tokens.data();
  const char* start = p;
  std::size_t row = 0, column = 0;
  const auto blank = [&](const char* at) { return (*at == ' ' || *at == '\t') && *at != delimiter; };
  if (p >= end || blank(p) || end - p > kMaxField) return false;
  // A last line without an end finds one in the padding.
  for (const char* block = p; start < end; block += 64) {
    u64 fields = 0, lines = 0;
    int bad = 0;
    for (int k = 0; k < 4; ++k) {
      if (k > 0 && block + 16 * k >= end + 1) break;
      const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16 * k));
      const __m128i line = _mm_cmpeq_epi8(x, n);
      const __m128i odd = _mm_or_si128(_mm_cmpeq_epi8(x, q), _mm_cmpeq_epi8(x, r));
      fields |= static_cast<u64>(static_cast<u32>(_mm_movemask_epi8(_mm_or_si128(line, _mm_cmpeq_epi8(x, d))))) << (16 * k);
      lines |= static_cast<u64>(static_cast<u32>(_mm_movemask_epi8(line))) << (16 * k);
      bad |= _mm_movemask_epi8(odd);
    }
    if (bad) return false;
    for (; fields != 0; fields &= fields - 1) {
      const int at = std::countr_zero(fields);
      const char* const stop = block + at;
      if (column >= width || row >= stride) return false;
      out[column * stride + row] = {start, static_cast<u32>(stop - start), false};
      start = stop + 1;
      if (!((lines >> at) & 1)) {
        ++column;
        continue;
      }
      if (column + 1 != width || (width == 1 && stop == out[row].data)) return false;
      column = 0;
      ++row;
      if (start >= end) break;
      if (blank(start)) return false;
    }
  }
  return row == stride;
}
#endif

// Fields of every row in [p, end), row by row.
// Column by column: field c of row r is tokens[c * rows + r].
const char* tokenize(const char* p, const char* end, char delimiter, std::size_t width, i64 rows,
                     std::vector<Token>& tokens) {
#ifdef TURBOPAN_CSV_SSE2
  if (tokenize_plain(p, end, delimiter, width, rows, tokens)) return nullptr;
#endif
  Scan s{p, end, delimiter};
  tokens.resize(static_cast<std::size_t>(rows) * width);
  const auto stride = static_cast<std::size_t>(rows);
  std::size_t row = 0;
  for (; s.p < end; ++row) {
    if (row == stride) return "line ends";
    if (*s.p == '\n' || *s.p == '\r') return "blank line";
    if ((*s.p == ' ' || *s.p == '\t') && *s.p != delimiter) return "line starts with a blank";
    for (std::size_t c = 0;; ++c) {
      Token t;
      const Stop stop = next_field(s, t);
      if (stop == Stop::Bad) return "quote or carriage return inside a field";
      if (c >= width) return "too many fields";
      tokens[c * stride + row] = t;
      if (stop == Stop::Field) continue;
      if (c + 1 != width) return "too few fields";
      break;
    }
  }
  return row == stride ? nullptr : "line ends";
}

// Whether s is well-formed UTF-8 (no surrogates, nothing above U+10FFFF).
bool valid_utf8(const unsigned char* s, std::int64_t n) {
  std::int64_t i = 0;
  while (i < n) {
    const unsigned char c = s[i];
    if (c < 0x80) {
      ++i;
      continue;
    }
    int len;
    std::uint32_t cp;
    if ((c & 0xE0) == 0xC0) len = 2, cp = c & 0x1F;
    else if ((c & 0xF0) == 0xE0) len = 3, cp = c & 0x0F;
    else if ((c & 0xF8) == 0xF0) len = 4, cp = c & 0x07;
    else return false;
    if (i + len > n) return false;
    for (int k = 1; k < len; ++k) {
      if ((s[i + k] & 0xC0) != 0x80) return false;
      cp = cp << 6 | (s[i + k] & 0x3F);
    }
    if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) || cp > 0x10FFFF ||
        (cp >= 0xD800 && cp <= 0xDFFF))
      return false;
    i += len;
  }
  return true;
}

std::string unescape(const Token& t) {
  std::string s;
  s.reserve(t.length);
  for (u32 i = 0; i < t.length; ++i) {
    s.push_back(t.data[i]);
    if (t.data[i] == '"') ++i;
  }
  return s;
}

constexpr i64 kEvidence = 256;

// Turns n int64 into double in place.
void to_double(char* values, i64 n) {
  for (i64 i = 0; i < n; ++i) {
    i64 v;
    std::memcpy(&v, values + i * 8, 8);
    const double d = static_cast<double>(v);
    std::memcpy(values + i * 8, &d, 8);
  }
}

// Reads one column of a chunk. Numbers go to `values`, 8 bytes per row: int64
// if part.seen ends as kInt, else double. Bools and codes of texts go there
// too, 1 and 4 bytes per row.
//
// With flat (codes and entries of the column, at this chunk's first row), a
// text column also gets codes counted from that row: see ScannedColumn.
const char* convert(const std::vector<Token>& tokens, std::size_t /*width*/, std::size_t column, char* values,
                    Chunk& chunk, Spellings more, bool as_text, std::int32_t* flat_codes = nullptr, i64* flat_entries = nullptr,
                    std::atomic<bool>* unique = nullptr) {
  Part& part = chunk.parts[column];
  const i64 rows = chunk.rows;
  const Token* t = tokens.data() + column * static_cast<std::size_t>(chunk.rows);
  i64 r = 0;
  i64 iv = 0;
  double fv = 0;
  const auto token = [&](i64 row) -> const Token& { return t[static_cast<std::size_t>(row)]; };
  for (; r < rows && !as_text; ++r) {
    const Token& k = token(r);
    if (k.escaped || classify(k.data, k.length, &iv, &fv, more) != kInt) break;
    std::memcpy(values + r * 8, &iv, 8);
  }
  if (r > 0) part.seen |= kInt;
  if (r == rows) return nullptr;
  to_double(values, r);
  for (; r < rows && !as_text; ++r) {
    const Token& k = token(r);
    const Class c = k.escaped ? kText : classify(k.data, k.length, &iv, &fv, more);
    if (c > kFloat) break;
    part.seen |= c;
    if (c == kNA) fv = std::numeric_limits<double>::quiet_NaN();
    else if (c == kInt) fv = static_cast<double>(iv);
    std::memcpy(values + r * 8, &fv, 8);
  }
  if (r == rows) return nullptr;

  // Bool or text. A text column needs a text in every stretch of rows:
  // otherwise its type would depend on how a parser splits the file.
  part.seen = 0;
  // Flat: codes go straight to flat_codes, counted from the chunk's first row.
  auto* codes = flat_codes ? flat_codes : reinterpret_cast<std::int32_t*>(values);
  const auto first = flat_codes ? static_cast<std::int32_t>(chunk.first_row) : 0;
  part.text.codes = codes;
  part.text.rows = rows;
  part.text.first_row = chunk.first_row;
  TextCollector text(part.text, flat_entries, chunk, unique);
  std::vector<std::uint8_t> is_true;  // per code, meaningful while all are bools
  // Only the file's end may be a stretch of its own when it is short.
  for (i64 lo = 0, hi = 0; lo < rows; lo = hi) {
    hi = std::min(rows, lo + kEvidence);
    if (!chunk.last && rows - hi < kEvidence) hi = rows;
    std::uint8_t seen = 0;
    for (r = lo; r < hi; ++r) {
      const Token& k = token(r);
      std::string_view s(k.data, k.length);
      Class c = kText;
      if (k.escaped) {
        s = chunk.unescaped.emplace_back(unescape(k));
      } else if (as_text) {
        c = is_missing(k.data, k.length, more) ? kNA : kText;
      } else {
        c = classify(k.data, k.length, &iv, &fv, more);
      }
      seen |= c;
      codes[r] = c == kNA ? -1 : text.add(s, r) + first;
      if (c == kBool) is_true.resize(static_cast<std::size_t>(text.size()), fv != 0 ? 1 : 0);
    }
    if (!(seen & kText) && (seen & ~kNA) && seen != kBool) return "column of mixed types";
    if (text.too_long()) return "text above 16 MiB";
    part.seen |= seen;
  }
  if (as_text) part.seen |= kText;  // also where all are missing
  if (part.seen == kBool) {
    for (r = 0; r < rows; ++r) values[r] = static_cast<char>(is_true[static_cast<std::size_t>(codes[r] - first)]);
    part.text = {};
  }
  return nullptr;
}

// A column of dates, or the reason why it is not one.
const char* convert_dates(const std::vector<Token>& tokens, std::size_t column, i64* out, const Chunk& chunk, Spellings more,
                          const std::vector<algo::DatePart>& format) {
  const algo::TextNumber read = algo::read_date(format);
  const Token* t = tokens.data() + column * static_cast<std::size_t>(chunk.rows);
  for (i64 r = 0; r < chunk.rows; ++r) {
    const Token& k = t[r];
    if (k.escaped) return "date";
    out[r] = is_missing(k.data, k.length, more) ? algo::kTextMissing : read(std::string_view(k.data, k.length));
    if (out[r] == algo::kTextLeft) return "date";
  }
  return nullptr;
}

// A read-only view of a whole file.
class Mapping {
 public:
  Mapping() = default;
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
  ~Mapping() { close(); }
  void close() {
#ifdef _WIN32
    if (data_) UnmapViewOfFile(data_);
#else
    if (data_) munmap(data_, static_cast<std::size_t>(size_));
#endif
    data_ = nullptr;
  }
  const char* open(const std::filesystem::path& path, i64 size) {
    size_ = size;
#ifdef _WIN32
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return nullptr;
    const HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);
    if (!mapping) return nullptr;
    data_ = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, static_cast<SIZE_T>(size));
    CloseHandle(mapping);
#else
    const int file = ::open(path.c_str(), O_RDONLY);
    if (file < 0) return nullptr;
    void* p = mmap(nullptr, static_cast<std::size_t>(size), PROT_READ, MAP_PRIVATE, file, 0);
    ::close(file);
    data_ = p == MAP_FAILED ? nullptr : p;
#endif
    return static_cast<const char*>(data_);
  }

 private:
  void* data_ = nullptr;
  i64 size_ = 0;
};

struct Storage {
  Mapping mapping;
  Buffer tail;  // the last chunk (the whole file when it is small), padded
  std::vector<Buffer> text;  // strings of text columns, repeats merged
  std::vector<Chunk> chunks;
};

// The bytes of a small file, padded; an empty buffer when it cannot be read.
Buffer padded_file(const std::filesystem::path& path, i64 size) {
  std::ifstream file;
  file.rdbuf()->pubsetbuf(nullptr, 0);
  file.open(path, std::ios::binary);
  Buffer copy(static_cast<std::size_t>(size + kPad));
  if (!file.read(static_cast<char*>(copy.data()), size)) return Buffer();
  std::memset(static_cast<char*>(copy.data()) + size, '\n', static_cast<std::size_t>(kPad));
  return copy;
}

Buffer padded_copy(const char* data, i64 n) {
  Buffer copy(static_cast<std::size_t>(n + kPad));
  std::memcpy(copy.data(), data, static_cast<std::size_t>(n));
  std::memset(static_cast<char*>(copy.data()) + n, '\n', static_cast<std::size_t>(kPad));
  return copy;
}

}  // namespace

namespace {

// Past `lines` line ends from p on, or null: no quotes may lie there.
const char* skip_lines(const char* p, const char* end, i64 lines) {
  for (; lines > 0; --lines) {
    const void* found = p < end ? std::memchr(p, '\n', static_cast<std::size_t>(end - p)) : nullptr;
    if (!found) return nullptr;
    const char* const next = static_cast<const char*>(found) + 1;
    for (const char* q = p; q < next; ++q)
      if (*q == '"' || (*q == '\r' && q[1] != '\n')) return nullptr;
    p = next;
  }
  return p;
}

// The fields of the first record at head.p.
const char* read_head(Scan& head, bool small, std::vector<std::string>& names) {
  const char* const text = head.p;
  if (text >= head.end || *text == '\n' || *text == '\r' || *text == ' ' || *text == '\t') return "header";
  for (;;) {
    Token t;
    const Stop stop = next_field(head, t);
    if (stop == Stop::Bad || (!small && head.p >= head.end)) return "header";
    names.push_back(t.escaped ? unescape(t) : std::string(t.data, t.length));
    if (names.back().find_first_of("\r\n") != std::string::npos) return "header";
    if (stop == Stop::Row) return nullptr;
  }
}

}  // namespace

bool scan_head(const std::string& path, char delimiter, i64 skip, std::vector<std::string>& fields,
               std::vector<std::string>* second, std::string& why) {
  std::ifstream file(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
  const char* reason = "header";
  for (const i64 most : {i64{1} << 12, i64{1} << 16}) {  // both lines mostly stand in the first page
    std::string text(static_cast<std::size_t>(most + kPad), '\n');
    file.clear();
    file.seekg(0);
    file.read(text.data(), most);
    const i64 size = file.gcount();
    std::fill(text.begin() + size, text.end(), '\n');
    const char* const end = text.data() + size;
    const char* const start = skip_lines(text.data(), end, skip);
    Scan head{start, end, delimiter};
    fields.clear();
    if (second) second->clear();
    reason = start ? read_head(head, size < most, fields) : "header";
    const bool whole = !reason && (!second || !read_head(head, size < most, *second));
    if (whole || size < most) break;
    if (second) second->clear();
  }
  if (reason) why = reason;
  return !reason;
}

bool scan_file(const std::string& path, char delimiter, Scanned& out, std::string& why, const ScanOptions& options) {
  const bool flat = options.flat;
  const Spellings more = options.missing.empty() ? nullptr : &options.missing;
  const auto fail = [&](const char* reason) {
    why = reason;
    return false;
  };
  if (delimiter == '"' || delimiter == '\n' || delimiter == '\r' || delimiter == ' ' || delimiter == '.' ||
      delimiter == '-' || delimiter == '+' || delimiter == '\0' || is_digit(delimiter))
    return fail("delimiter");

  const std::filesystem::path file(std::u8string(path.begin(), path.end()));
  std::error_code ec;
  const auto file_size = std::filesystem::file_size(file, ec);
  if (ec || file_size == 0) return fail("cannot read the file");
  const i64 size = static_cast<i64>(file_size);
  auto storage = std::make_shared<Storage>();
  const int blocks = static_cast<int>((size + kChunkBytes - 1) / kChunkBytes);
  std::vector<Counts> counts(static_cast<std::size_t>(blocks));
  const bool padded = size < 4 * kChunkBytes;  // the last chunk is followed by kPad readable bytes
  if (padded) storage->tail = padded_file(file, size);
  const char* text = padded ? static_cast<const char*>(storage->tail.data()) : storage->mapping.open(file, size);
  if (!text) return fail("cannot read the file");
  parallel_run(blocks, [&](int b) {
    const i64 lo = b * kChunkBytes;
    counts[static_cast<std::size_t>(b)] = count_bytes(text + lo, std::min(kChunkBytes, size - lo));
  });
  const bool small = size < 4 * kChunkBytes;
  out.ascii = true;
  for (const Counts& c : counts) {
    if (c.zero) return fail("zero byte");
    out.ascii &= !c.high;
  }
  if (size >= 3 && std::memcmp(text, "\xEF\xBB\xBF", 3) == 0) return fail("byte order mark");

  // Header.
  // Scanning a field reads a little past it; a header this long is not one.
  const char* const head_end = small ? text + size : text + kChunkBytes;
  const char* const start = skip_lines(text, head_end, options.skip);
  if (!start) return fail("header");
  Scan head{start, head_end, delimiter};
  if (const char* reason = read_head(head, small, out.names)) return fail(reason);
  if (!options.header) {  // the first row, which gives the width
    head.p = start;
    for (std::string& name : out.names) name.clear();
  }
  const std::size_t width = out.names.size();
  const char* const end = text + size;
  if (head.p >= end) return fail("no rows");
  if (!options.columns.empty() && options.columns.size() != width) return fail("columns");
  if (!options.dates.empty() && options.dates.size() != width) return fail("columns");
  const auto way = [&](std::size_t k) { return options.columns.empty() ? ScanOptions::Usual : options.columns[k]; };

  // Cut at the first line end outside quotes in each block: an even number of
  // quotes precedes it.
  std::vector<const char*> cuts{head.p};
  std::vector<i64> lines_before;  // line ends before each cut, if none is quoted
  i64 quotes = 0, lines = 0;
  lines_before.push_back(count_bytes(text, head.p - text).lines);
  for (int b = 0; b < blocks; ++b) {
    const char* p = text + i64{b} * kChunkBytes;
    const char* stop = std::min(end, p + kChunkBytes);
    if (b > 0 && p > cuts.back()) {
      bool quoted = quotes % 2 != 0;
      for (; p < stop; ++p) {
        if (*p == '"') quoted = !quoted;
        else if (*p == '\n' && !quoted) break;
      }
      if (p < stop && end - (p + 1) > kPad) {
        cuts.push_back(p + 1);
        lines_before.push_back(lines + 1);
      }
    }
    quotes += counts[static_cast<std::size_t>(b)].quotes;
    lines += counts[static_cast<std::size_t>(b)].lines;
  }
  if (quotes % 2 != 0) return fail("unbalanced quotes");
  cuts.push_back(end);
  lines_before.push_back(lines + (end[-1] == '\n' ? 0 : 1));

  auto& chunks = storage->chunks;
  chunks.resize(cuts.size() - 1);
  const int tasks = static_cast<int>(chunks.size());
  if (!padded) {
    const char* last = cuts[chunks.size() - 1];
    storage->tail = padded_copy(last, end - last);
  }
  const auto span = [&](int c) {
    const char* lo = cuts[static_cast<std::size_t>(c)];
    const i64 n = cuts[static_cast<std::size_t>(c) + 1] - lo;
    if (!padded && c == tasks - 1) lo = static_cast<const char*>(storage->tail.data());
    return std::pair(lo, lo + n);
  };

  // Rows of each chunk.
  if (quotes == 0) {
    for (std::size_t c = 0; c < chunks.size(); ++c) chunks[c].rows = lines_before[c + 1] - lines_before[c];
  } else {
    parallel_run(tasks, [&](int c) {
      const auto [lo, hi] = span(c);
      i64 rows = 0;
      bool quoted = false;
      for (const char* p = lo; p < hi; ++p) {
        quoted ^= *p == '"';
        rows += (*p == '\n') & !quoted;
      }
      chunks[static_cast<std::size_t>(c)].rows = rows + (hi[-1] == '\n' ? 0 : 1);
    });
  }
  chunks.back().last = true;
  for (Chunk& c : chunks) {
    c.first_row = out.rows;
    out.rows += c.rows;
  }
  out.columns.resize(width);
  for (std::size_t k = 0; k < width; ++k)
    if (way(k) != ScanOptions::Leave) out.columns[k].values = Buffer(static_cast<std::size_t>(out.rows) * 8);
  if (flat) {
    if (out.rows >= std::numeric_limits<std::int32_t>::max()) return fail("too many rows");
    out.flat_text = Buffer(static_cast<std::size_t>(size));
    for (ScannedColumn& column : out.columns) {
      column.flat_codes = Buffer(static_cast<std::size_t>(std::max<i64>(out.rows, 1)) * 4);
      column.flat_entries = Buffer(static_cast<std::size_t>(std::max<i64>(out.rows, 1)) * 8);
    }
  }

  std::unique_ptr<std::atomic<bool>[]> unique(new std::atomic<bool>[width]());
  std::atomic<const char*> failure{nullptr};
  parallel_run(tasks, [&](int c) {
    if (failure.load(std::memory_order_relaxed)) return;
    Chunk& chunk = chunks[static_cast<std::size_t>(c)];
    chunk.parts.resize(width);
    thread_local std::vector<Token> tokens;
    const auto [lo, hi] = span(c);
    if (flat) {
      chunk.flat_text = static_cast<char*>(out.flat_text.data());
      chunk.file_at = cuts[static_cast<std::size_t>(c)] - text;
    }
    const char* reason = tokenize(lo, hi, delimiter, width, chunk.rows, tokens);
    for (std::size_t k = 0; k < width && !reason; ++k) {
      if (way(k) == ScanOptions::Leave) continue;
      const bool as_text = way(k) == ScanOptions::AsText;
      ScannedColumn& column = out.columns[k];
      char* values = static_cast<char*>(column.values.data()) + chunk.first_row * 8;
      if (way(k) == ScanOptions::AsDate) {
        if ((reason = convert_dates(tokens, k, reinterpret_cast<i64*>(values), chunk, more, options.dates[k]))) break;
        continue;
      }
      if (flat) {
        reason = convert(tokens, width, k, values, chunk, more, as_text,
                         static_cast<std::int32_t*>(column.flat_codes.data()) + chunk.first_row,
                         static_cast<i64*>(column.flat_entries.data()) + chunk.first_row, &unique[k]);
      } else {
        reason = convert(tokens, width, k, values, chunk, more, as_text);
      }
    }
    if (flat && !reason) {
      // A Bool column's texts are copied too, unused.
      if (!out.ascii && !valid_utf8(reinterpret_cast<const unsigned char*>(chunk.flat_text + chunk.file_at), chunk.copied))
        reason = "invalid text";
      chunk.unescaped = {};
    }
    if (reason) failure.store(reason);
  });
  if (const char* reason = failure.load()) return fail(reason);

  // One type per column.
  for (std::size_t k = 0; k < width; ++k) {
    ScannedColumn& column = out.columns[k];
    if (way(k) == ScanOptions::Leave) {
      column = ScannedColumn();
      column.type = Type::None;
      continue;
    }
    if (way(k) == ScanOptions::AsDate) {
      column.type = Type::Date;
      continue;
    }
    std::uint8_t seen = 0;
    bool every_text = true;  // every chunk shows text, or nothing at all
    for (const Chunk& c : chunks) {
      seen |= c.parts[k].seen;
      every_text &= (c.parts[k].seen & kText) || c.parts[k].seen == kNA;
    }
    if (seen & kText) {
      if (!every_text) return fail("column of mixed types");
      column.type = Type::Text;
      for (std::size_t c = 0; c < chunks.size(); ++c) {
        TextPart& part = chunks[c].parts[k].text;
        if (!(chunks[c].parts[k].seen & kText)) {
          if (flat)
            std::fill_n(static_cast<std::int32_t*>(column.flat_codes.data()) + chunks[c].first_row, chunks[c].rows, -1);
          auto* codes = reinterpret_cast<std::int32_t*>(static_cast<char*>(column.values.data()) + chunks[c].first_row * 8);
          std::fill_n(codes, chunks[c].rows, -1);
          part = TextPart{chunks[c].first_row, chunks[c].rows, codes, {}, {}};
        }
        column.parts.push_back(std::move(part));
      }
      continue;
    }
    if (seen & kOdd) return fail("unusual number");
    if (seen & kBool) {
      if (seen != kBool) return fail("bool column with other values");
      column.type = Type::Bool;
    } else {
      column.type = seen == kInt ? Type::Int64 : Type::Float64;
    }
  }
  parallel_run(tasks, [&](int c) {
    const Chunk& chunk = chunks[static_cast<std::size_t>(c)];
    for (std::size_t k = 0; k < width; ++k) {
      ScannedColumn& column = out.columns[k];
      char* values = static_cast<char*>(column.values.data());
      if (column.type == Type::Float64 && chunk.parts[k].seen == kInt) to_double(values + chunk.first_row * 8, chunk.rows);
    }
  });
  for (ScannedColumn& column : out.columns) {  // bools close up, front to back
    char* values = static_cast<char*>(column.values.data());
    for (const Chunk& c : chunks)
      if (column.type == Type::Bool) std::memmove(values + c.first_row, values + c.first_row * 8, static_cast<std::size_t>(c.rows));
  }
  for (ScannedColumn& column : out.columns) {
    if (column.type == Type::None) continue;
    if (column.type != Type::Text) {
      column.flat_codes = Buffer();
      column.flat_entries = Buffer();
    } else if (!flat) {
      merge_text(column, storage->text);
    } else {
      column.parts.clear();
      column.values = Buffer();
    }
  }
  out.storage = std::move(storage);
  return true;
}

}  // namespace turbopan::csv
