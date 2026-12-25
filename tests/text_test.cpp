// Operations on columns of text: the matcher by hand-written nodes, the steps
// against the standard library. tests/text_parity_test.py has the patterns.
#include <turbopan/text.h>
#include "check.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

using namespace turbopan;
using algo::RegexNode;
using algo::StrRef;

namespace {

using i64 = std::int64_t;

RegexNode node(int op, int next, int child = -1, int way = RegexNode::Greedy, i64 a = 0, i64 b = 0, i64 c = 0) {
  RegexNode made;
  made.op = op, made.next = next, made.child = child, made.way = way, made.a = a, made.b = b, made.c = c;
  return made;
}
RegexNode of(RegexNode made, const std::string& characters) {
  for (const char c : characters) made.set[c >> 6] |= std::uint64_t{1} << (c & 63);
  return made;
}

// A column whose objects are the addresses of strings; "?" is missing and "!"
// is no string. Non-ASCII ones have width 2.
bool resolve(const void* object, StrRef* out) {
  const auto& s = *static_cast<const std::string*>(object);
  if (s == "!") return false;
  if (s == "?") {
    *out = StrRef{};
    return true;
  }
  bool ascii = true;
  for (const char c : s) ascii &= static_cast<unsigned char>(c) < 128;
  *out = StrRef{s.data(), static_cast<i64>(s.size()), ascii ? 1 : 2};
  return true;
}

struct Column {
  std::vector<std::string> texts;
  std::vector<const void*> objects;
  explicit Column(std::vector<std::string> pool, i64 n) {
    for (i64 i = 0; i < n; ++i) texts.push_back(pool[static_cast<std::size_t>(i * 7919) % pool.size()]);
    for (const std::string& s : texts) objects.push_back(&s);
  }
  i64 size() const { return static_cast<i64>(texts.size()); }
};

const std::vector<std::string> kPool = {"", " ", "ab12", "Abba, Mr. X", "a,b,,c", "\t two  words\x1f", "?", "\xc3\xa9t\xc3\xa9", "AbC dEf", std::string(3000, 'a')};

// want(text) is the right text for a row.
template <class Want>
bool same(const Column& column, const std::function<algo::TextStep()>& make, Want&& want) {
  algo::TextColumns made;
  if (!algo::map_text(column.objects.data(), column.size(), resolve, 1, make, made)) return false;
  const auto* pieces = static_cast<const algo::TextPiece*>(made.rows.data());
  for (i64 i = 0; i < column.size(); ++i) {
    const std::string& s = column.texts[static_cast<std::size_t>(i)];
    if (s == "?") {
      if (pieces[i].length != algo::TextPiece::Missing) return false;
    } else if (s[0] == '\xc3') {
      if (pieces[i].length != algo::TextPiece::Left) return false;
    } else if (pieces[i].length < 0 || std::string(pieces[i].data, static_cast<std::size_t>(pieces[i].length)) != want(s)) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST(matcher) {
  // (a+)(b|c)?$ with the nodes from the last to the first
  algo::Regex regex;
  regex.groups = 2, regex.loops = 1;
  regex.nodes = {node(RegexNode::Accept, -1), node(RegexNode::Place, 0, -1, 0, RegexNode::End)};
  regex.nodes.push_back(node(RegexNode::Loop, 1, 6, RegexNode::Greedy, 0, 1, 0));  // 2
  regex.nodes.push_back(node(RegexNode::LoopEnd, -1, 2));
  regex.nodes.push_back(node(RegexNode::Mark, 3, -1, 0, 3));
  regex.nodes.push_back(of(node(RegexNode::One, 4), "bc"));
  regex.nodes.push_back(node(RegexNode::Mark, 5, -1, 0, 2));  // 6
  regex.nodes.push_back(node(RegexNode::Mark, 2, -1, 0, 1));
  regex.nodes.push_back(of(node(RegexNode::Many, 7, -1, RegexNode::Greedy, 1, -1), "a"));
  regex.nodes.push_back(node(RegexNode::Mark, 8, -1, 0, 0));
  regex.first = 9;
  CHECK(regex.valid());
  algo::Matcher m(regex);
  using Found = algo::Matcher::Found;
  CHECK(m.search("xaab", 0) == Found::Yes && m.start(0) == 1 && m.end(0) == 4 && m.start(1) == 1 && m.end(1) == 3 && m.start(2) == 3);
  CHECK(m.search("aadaa", 0) == Found::Yes && m.start(0) == 3 && m.start(2) == -1);
  CHECK(m.search("aad", 0) == Found::No);
  CHECK(m.search("", 0) == Found::No);
  CHECK(m.search("xaab", 0, true) == Found::No);
  CHECK(m.search("aab", 0, true, true) == Found::Yes);
  CHECK(m.search(std::string(5000, 'a'), 0) == Found::Unsure);
  regex.nodes[8].next = 99;
  CHECK(!regex.valid());
  regex.nodes[8].next = 7, regex.nodes[9].a = 4;
  CHECK(!regex.valid());
}

TEST(steps) {
  for (const i64 n : {i64{0}, i64{1}, i64{40}, i64{50000}}) {
    const Column column(kPool, n);
    CHECK(same(column, [] { return algo::slice_text(1, INT64_MAX); }, [](const std::string& s) { return s.empty() ? s : s.substr(1); }));
    CHECK(same(column, [] { return algo::slice_text(-2, -1); }, [](const std::string& s) { return s.size() < 2 ? std::string() : s.substr(s.size() - 2, 1); }));
    CHECK(same(column, [] { return algo::replace_text("b", "--", 1); }, [](std::string s) {
      const auto at = s.find('b');
      return at == std::string::npos ? s : s.replace(at, 1, "--");
    }));
    CHECK(same(column, [] { return algo::change_case(algo::TextCase::Upper); }, [](std::string s) {
      for (char& c : s) c = c >= 'a' && c <= 'z' ? static_cast<char>(c - 32) : c;
      return s;
    }));
    CHECK(same(column, [] { return algo::strip_text(" \t\x1f", true, true); }, [](const std::string& s) {
      const auto lo = s.find_first_not_of(" \t\x1f"), hi = s.find_last_not_of(" \t\x1f");
      return lo == std::string::npos ? std::string() : s.substr(lo, hi - lo + 1);
    }));
    std::vector<i64> count(static_cast<std::size_t>(n));
    CHECK(algo::count_text(column.objects.data(), n, resolve, [] { return algo::count_pieces(",", -1); }, count.data()));
    bool right = true;
    for (std::size_t i = 0; i < count.size(); ++i) {
      const std::string& s = column.texts[i];
      i64 want = 1;
      for (const char c : s) want += c == ',' ? 1 : 0;
      right &= count[i] == (s == "?" ? algo::kTextMissing : s[0] == '\xc3' ? algo::kTextLeft : want);
    }
    CHECK(right);
  }
}

TEST(dates) {
  const auto field = [](char f) { return algo::DatePart{f, 0, true}; };
  const auto sign = [](char c) { return algo::DatePart{0, c, false}; };
  const auto us = algo::read_date({field('m'), sign('/'), field('d'), sign('/'), field('Y'), sign(' '), field('H'), sign(':'), field('M')});
  CHECK(us("1/2/1970 0:01") == 86400000000 + 60000000);
  CHECK(us("12/31/1969 23:59") == -60000000);
  CHECK(us("02/29/2000 00:00") == 951782400000000);
  CHECK(us("") == algo::kTextMissing && us("NaT") == algo::kTextMissing);
  for (const char* bad : {"2/29/1900 0:00", "13/1/2000 0:00", "1/32/2000 0:00", "1/1/2000 24:00", "1/1/2000 0:60", "1/1/2000 0:00 ", "1/1/20000 0:00", "0/1/2000 0:00", "1/1/0000 0:00", "x", "1/1/2000"})
    CHECK(us(bad) == algo::kTextLeft);
  const auto strict = algo::read_date({algo::DatePart{'d'}, field('b'), algo::DatePart{'y'}, sign(' '), field('I'), field('p'), sign('.'), field('f')});
  CHECK(strict("05JAN70 12am.5") == 4 * 86400000000 + 500000);
  CHECK(strict("5jan70 1pm.123456") == algo::kTextLeft);
  CHECK(strict("05jan70 1PM.123456") == 4 * 86400000000 + 13 * 3600000000 + 123456);
  CHECK(strict("05jan70 13pm.1") == algo::kTextLeft);
}

TEST(written_dates) {
  const std::vector<algo::DatePart> format = {{'a'}, {0, ' '}, {'d'}, {'b'}, {'Y'}, {0, '/'}, {'j'}, {0, ' '}, {'I'}, {0, ':'}, {'M'}, {'p'}, {0, ' '}, {'f'}};
  const std::vector<i64> values = {0, -1, INT64_MIN, 951825600000000 + 1500};
  algo::TextColumns made;
  CHECK(algo::date_texts(values.data(), 4, 1000000, format, made));
  const auto* pieces = static_cast<const algo::TextPiece*>(made.rows.data());
  const auto text = [&](int i) { return std::string(pieces[i].data, static_cast<std::size_t>(pieces[i].length)); };
  CHECK(text(0) == "Thu 01Jan1970/001 12:00AM 000000");
  CHECK(text(1) == "Wed 31Dec1969/365 11:59PM 999999");
  CHECK(pieces[2].length == algo::TextPiece::Missing);
  CHECK(text(3) == "Tue 29Feb2000/060 12:00PM 001500");
  const i64 early = -62135596800000000;
  CHECK(!algo::date_texts(&early, 1, 1000000, format, made));
}

TEST(no_strings) {
  std::vector<std::string> pool = kPool;
  pool.push_back("!");
  const Column column(pool, 5000);
  algo::TextColumns made;
  CHECK(!algo::map_text(column.objects.data(), column.size(), resolve, 1, [] { return algo::slice_text(0, 1); }, made));
}

TEST(split) {
  const Column column({"a b", "", "  c", "x y z w"}, 4000);
  algo::TextColumns made;
  CHECK(algo::map_text(column.objects.data(), column.size(), resolve, 3, [] { return algo::split_text("", 2, 3); }, made));
  const auto* pieces = static_cast<const algo::TextPiece*>(made.rows.data());
  bool right = true;
  for (std::size_t i = 0; i < column.texts.size(); ++i) {
    std::vector<std::string> want;
    if (column.texts[i] == "a b") want = {"a", "b"};
    if (column.texts[i] == "  c") want = {"c"};
    if (column.texts[i] == "x y z w") want = {"x", "y", "z w"};
    for (std::size_t c = 0; c < 3; ++c) {
      const auto& piece = pieces[3 * i + c];
      right &= c < want.size() ? piece.length >= 0 && want[c] == std::string(piece.data, static_cast<std::size_t>(piece.length)) : piece.length < 0;
    }
  }
  CHECK(right);
}

int main() { return test::run_all(); }
