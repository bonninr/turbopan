// Small test runner: TEST(name) { CHECK(x); CHECK_EQ(a, b); }
#pragma once

#include <exception>
#include <iostream>
#include <vector>

namespace test {

struct Case {
  const char* name;
  void (*body)();
};
inline std::vector<Case> cases;
inline int failures = 0;

struct Add {
  Add(const char* name, void (*body)()) { cases.push_back({name, body}); }
};

inline void failed(const char* what, const char* file, int line) {
  if (++failures <= 50) std::cerr << file << ':' << line << ": " << what << '\n';
}

inline int run_all() {
  int bad = 0;
  for (const Case& c : cases) {
    const int before = failures;
    try {
      c.body();
    } catch (const std::exception& e) {
      failed(e.what(), c.name, 0);
    }
    const bool ok = failures == before;
    bad += !ok;
    std::cout << (ok ? "ok      " : "FAILED  ") << c.name << '\n';
  }
  std::cout << cases.size() - static_cast<std::size_t>(bad) << " of " << cases.size() << " passed\n";
  return bad != 0;
}

}  // namespace test

#define TEST(name)                                   \
  static void name();                                \
  static const ::test::Add add_##name{#name, &name}; \
  static void name()
#define CHECK(...) ((__VA_ARGS__) ? void() : ::test::failed(#__VA_ARGS__, __FILE__, __LINE__))
#define CHECK_EQ(a, b) CHECK((a) == (b))
