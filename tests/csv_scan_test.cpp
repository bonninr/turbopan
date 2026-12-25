// The strict CSV scanner: values, types, quoting and rejected shapes.
#include <turbopan/csv_scan.h>
#include "check.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "io/decimal.h"

using namespace turbopan;

namespace {

using i64 = std::int64_t;

bool scan(const std::string& text, csv::Scanned& out, std::string& why) {
  const auto file = std::filesystem::temp_directory_path() / "turbopan-csv-scan-test.csv";
  {
    std::ofstream f(file, std::ios::binary);
    f << text;
  }
  const auto name = file.u8string();
  const bool ok = csv::scan_file(std::string(name.begin(), name.end()), ',', out, why);
  return ok;
}

std::string text_at(const csv::ScannedColumn& c, i64 row) {
  for (const auto& part : c.parts) {
    if (row < part.first_row || row >= part.first_row + part.rows) continue;
    const auto code = part.codes[row - part.first_row];
    return code < 0 ? "<missing>" : std::string(c.strings[static_cast<std::size_t>(code)]);
  }
  return "<no part>";
}

template <class T>
T value_at(const csv::ScannedColumn& c, i64 row) {
  T v;
  std::memcpy(&v, static_cast<const char*>(c.values.data()) + row * static_cast<i64>(sizeof(T)), sizeof(T));
  return v;
}

}  // namespace

// Covers the single-block path and the mapped, many-chunk path.
TEST(typed_columns) {
  for (const i64 rows : {i64{1}, i64{300}, i64{200000}}) {
    for (const bool quoted : {false, true}) {
      for (const std::string eol : {"\n", "\r\n"}) {
        std::mt19937_64 rng(3);
        std::string text = "i,f,b,s,\"na\"\"me\"" + eol;
        std::vector<i64> ints;
        std::vector<double> floats;
        std::vector<std::string> strings;
        for (i64 r = 0; r < rows; ++r) {
          ints.push_back(static_cast<i64>(rng() >> (rng() % 64)) * (rng() % 2 ? 1 : -1));
          if (ints.back() == 0) ints.back() = 1;
          floats.push_back(rng() % 8 ? std::ldexp(static_cast<double>(rng() >> 11), static_cast<int>(rng() % 120) - 90) : NAN);
          strings.push_back(rng() % 9 ? "word " + std::to_string(rng() % 5000) : "");
          if (quoted && rng() % 5 == 0) strings.back() = "say \"a,b\"" + eol + "end";
          char number[40] = "";
          if (floats.back() == floats.back()) std::snprintf(number, sizeof(number), "%.17g", floats.back());
          std::string s;
          for (const char c : strings.back()) s += c == '"' ? std::string("\"\"") : std::string(1, c);
          if (quoted) s = '"' + s + '"';
          text += std::to_string(ints.back()) + "," + number + "," + (ints.back() % 2 ? "True" : "False") + "," + s + ",x";
          if (r + 1 < rows || rows != 300) text += eol;  // one case ends without a line end
        }
        csv::Scanned out;
        std::string why;
        CHECK(scan(text, out, why));
        CHECK_EQ(out.rows, rows);
        CHECK(out.names == std::vector<std::string>({"i", "f", "b", "s", "na\"me"}));
        CHECK(out.columns[0].type == csv::Type::Int64);
        CHECK(out.columns[1].type == csv::Type::Float64 || rows == 1);
        CHECK(out.columns[2].type == csv::Type::Bool);
        bool ok = true;
        for (i64 r = 0; r < rows; ++r) {
          const auto k = static_cast<std::size_t>(r);
          ok &= value_at<i64>(out.columns[0], r) == ints[k];
          if (rows > 1) {
            const double f = value_at<double>(out.columns[1], r);
            ok &= floats[k] != floats[k] ? f != f : f == floats[k];
            ok &= text_at(out.columns[3], r) == (strings[k].empty() ? "<missing>" : strings[k]);
          }
          ok &= value_at<std::uint8_t>(out.columns[2], r) == (ints[k] % 2 ? 1 : 0);
        }
        CHECK(ok);
      }
    }
  }
}

TEST(single_values) {
  const auto type_of = [](const std::string& field) -> std::string {
    csv::Scanned out;
    std::string why;
    if (!scan("a,z\n" + field + ",1\n", out, why)) return "rejected";
    switch (out.columns[0].type) {
      case csv::Type::Int64: return "int";
      case csv::Type::Float64: return "float";
      case csv::Type::Bool: return "bool";
      default: return "text";
    }
  };
  for (const char* s : {"0", "7", "-12", "007", "9223372036854775807", "\"5\""}) CHECK_EQ(type_of(s), std::string("int"));
  for (const char* s : {"1.5", ".5", "5.", "1e5", "-1E-3", "", "NA", "nan", "-0.0", "0.1234567890123456789012345", "1.#QNAN", "-1.#IND"})
    CHECK_EQ(type_of(s), std::string("float"));
  for (const char* s : {"True", "false", "tRue", "FALSE"}) CHECK_EQ(type_of(s), std::string("bool"));
  for (const char* s : {"abc", "2020-01-01", "1.2.3", "12:30", "Truer", "\"a,b\"", "1 2", "0x1A", "5%"})
    CHECK_EQ(type_of(s), std::string("text"));
  for (const char* s : {"9223372036854775808", "-0", "+5", "-", ".", "1e", "inf", "-Infinity", "1e999", " 5", "5 ", "a\"b", "\"a\"b", "\"open"})
    CHECK_EQ(type_of(s), std::string("rejected"));
}

TEST(rejected_shapes) {
  const std::string zero("a,b\n1,\0\n", 8);
  for (const std::string& s :
       {std::string(""), std::string("a,b\n"), std::string("a,b\n1\n"), std::string("a,b\n1,2,3\n"), std::string("a,b\n1,2\n\n3,4\n"),
        std::string("a,b\n1\r,2\n"), std::string("\xEF\xBB\xBF" "a,b\n1,2\n"), std::string("a,b\nTrue,1\n5,1\n"), zero}) {
    csv::Scanned out;
    std::string why;
    CHECK(!scan(s, out, why));
    CHECK(!why.empty());
  }
}

TEST(decimal_rounding) {
  std::mt19937_64 rng(1);
  char buf[64];
  i64 wrong = 0;
  for (int i = 0; i < 400000; ++i) {
    std::uint64_t w = rng() >> (rng() % 64);
    int q = static_cast<int>(rng() % 201) - 100;
    if (i % 4 == 0) {  // halfway between two doubles
      w = ((std::uint64_t{1} << 52 | rng() >> 12) << 1) + 1;
      q = 0;
    }
    double got = 0;
    if (!csv::decimal_to_double(w, q, false, &got)) continue;
    std::snprintf(buf, sizeof(buf), "%llue%d", static_cast<unsigned long long>(w), q);
    wrong += got != std::strtod(buf, nullptr) ? 1 : 0;
  }
  CHECK_EQ(wrong, i64{0});
}

int main() { return test::run_all(); }
