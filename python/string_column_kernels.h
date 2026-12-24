// Kernels over flat string columns: bytes (UTF-8), entries (int64, each an
// offset into the bytes shifted left 24 bits, or'd with a length) and an
// int32 code per row into the entries (-1 missing). Only coded entries are
// read. Python's fast mode keeps text columns in this form and makes
// str objects only when pandas code needs them.
#pragma once

#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

#include "turbopan/parallel.h"
#include "numpy_kernels.h"

namespace turbopan_py {

using Int32Array = py::array_t<std::int32_t, py::array::c_style>;
using UInt8Array = py::array_t<std::uint8_t, py::array::c_style>;

struct FlatStrings {
  const char* data;
  std::int64_t bytes;
  const std::int64_t* entry;
  std::int64_t entries;
  const std::int32_t* codes;
  std::int64_t rows;

  std::int64_t start(std::int64_t k) const { return entry[k] >> 24; }
  std::int64_t length(std::int64_t k) const { return entry[k] & ((std::int64_t{1} << 24) - 1); }
};

inline FlatStrings flat_strings(const UInt8Array& data, const Int64Array& entries, const Int32Array& codes) {
  if (data.ndim() != 1 || entries.ndim() != 1 || codes.ndim() != 1)
    throw py::value_error("flat strings: expected 1-D bytes, entries and codes");
  return {reinterpret_cast<const char*>(data.data()), data.size(), entries.data(), entries.size(), codes.data(),
          codes.size()};
}

// Object array of str for every row (missing: `missing`), one object per
// dictionary entry in use; None when an entry is not valid UTF-8.
inline py::object str_materialize(const UInt8Array& data, const Int64Array& entries, const Int32Array& codes,
                                  const py::object& missing) {
#ifdef Py_GIL_DISABLED
  return py::none();
#endif
  const FlatStrings f = flat_strings(data, entries, codes);
  py::array result(py::dtype("O"), std::vector<py::ssize_t>{f.rows});  // zeroed, so it may be dropped half-filled
  auto** out = static_cast<PyObject**>(result.mutable_data());
  // Entries in use, and which of them are ASCII: 1 used, 3 used and ASCII.
  std::vector<std::uint8_t> state(static_cast<std::size_t>(f.entries), 0);
  bool bad_code = false;
  {
    py::gil_scoped_release nogil;
    std::atomic<bool> bad{false};
    turbopan::parallel_for(f.rows, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) {
        const std::int32_t c = f.codes[i];
        if (c < 0) continue;
        if (c >= f.entries) {
          bad.store(true, std::memory_order_relaxed);
          return;
        }
        if (std::atomic_ref<std::uint8_t>(state[static_cast<std::size_t>(c)]).load(std::memory_order_relaxed)) continue;
        if (f.entry[c] < 0 || f.start(c) + f.length(c) > f.bytes) {
          bad.store(true, std::memory_order_relaxed);
          return;
        }
        std::atomic_ref<std::uint8_t>(state[static_cast<std::size_t>(c)]).store(1, std::memory_order_relaxed);
      }
    });
    bad_code = bad.load();
    if (!bad_code) {
      turbopan::parallel_for(f.entries, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
        for (std::int64_t k = lo; k < hi; ++k) {
          if (!state[static_cast<std::size_t>(k)]) continue;
          unsigned char high = 0;
          const char* s = f.data + f.start(k);
          for (std::int64_t b = 0, n = f.length(k); b < n; ++b) high |= static_cast<unsigned char>(s[b]);
          if (high < 0x80) state[static_cast<std::size_t>(k)] = 3;
        }
      });
    }
  }
  if (bad_code) throw py::value_error("str_materialize: code out of range");
  std::vector<PyObject*> objects(static_cast<std::size_t>(f.entries), nullptr);
  bool ok = true;
  for (std::int64_t k = 0; k < f.entries && ok; ++k) {
    const std::uint8_t s = state[static_cast<std::size_t>(k)];
    if (!s) continue;
    const auto size = static_cast<Py_ssize_t>(f.length(k));
    PyObject* o = s == 3 ? PyUnicode_New(size, 127) : PyUnicode_DecodeUTF8(f.data + f.start(k), size, nullptr);
    if (!o) {
      PyErr_Clear();
      ok = false;
    }
    objects[static_cast<std::size_t>(k)] = o;
  }
  if (ok) {
    py::gil_scoped_release nogil;
    turbopan::parallel_for(f.entries, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t k = lo; k < hi; ++k) {
        if (state[static_cast<std::size_t>(k)] != 3) continue;
        const std::int64_t size = f.length(k);
        if (size) std::memcpy(PyUnicode_1BYTE_DATA(objects[static_cast<std::size_t>(k)]), f.data + f.start(k), static_cast<std::size_t>(size));
      }
    });
  }
  if (ok) {
    // The GIL stays held: threads copy pointers and count uses per entry,
    // then the references are added here, object by object.
    std::vector<std::int64_t> uses(static_cast<std::size_t>(f.entries) + 1, 0);  // the last one counts missing
    PyObject* const none = missing.ptr();
    turbopan::parallel_for(f.rows, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
      constexpr std::size_t kCache = 2048;
      struct Entry {
        std::int64_t code = -2;
        std::int64_t count = 0;
      };
      std::vector<Entry> cache(kCache);
      const auto flush = [&](Entry& e) {
        if (e.count) std::atomic_ref<std::int64_t>(uses[static_cast<std::size_t>(e.code)]).fetch_add(e.count, std::memory_order_relaxed);
      };
      for (std::int64_t i = lo; i < hi; ++i) {
        const std::int64_t c = f.codes[i] < 0 ? f.entries : f.codes[i];
        out[i] = c == f.entries ? none : objects[static_cast<std::size_t>(c)];
        Entry& e = cache[static_cast<std::size_t>(c) & (kCache - 1)];
        if (e.code != c) {
          flush(e);
          e = Entry{c, 0};
        }
        ++e.count;
      }
      for (Entry& e : cache) flush(e);
    });
#ifndef Py_GIL_DISABLED  // refused above in that build
    for (std::size_t k = 0; k < uses.size(); ++k) {
      PyObject* o = k == objects.size() ? none : objects[k];
      if (uses[k] == 0 || !o) continue;
#if PY_VERSION_HEX >= 0x030C0000
      if (_Py_IsImmortal(o)) continue;
#endif
      o->ob_refcnt += static_cast<decltype(o->ob_refcnt)>(uses[k]);
    }
#endif
  }
  for (PyObject* o : objects) Py_XDECREF(o);
  if (!ok) return py::none();
  return result;
}

namespace flat_detail {

inline std::uint64_t tail_word(const char* p, std::uint32_t n) {
  if (n >= 4) {
    std::uint32_t lo, hi;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + n - 4, 4);
    return std::uint64_t{lo} << 32 | hi;
  }
  if (n == 0) return 0;
  return std::uint64_t{static_cast<unsigned char>(p[0])} << 16 |
         std::uint64_t{static_cast<unsigned char>(p[n / 2])} << 8 | static_cast<unsigned char>(p[n - 1]);
}

inline std::uint64_t hash_text(const char* p, std::uint32_t n) {
  std::uint64_t h = n * 0x9E3779B97F4A7C15ull, w;
  if (n > 8) {
    const char* const last = p + n - 8;
    for (; p < last; p += 8) {
      std::memcpy(&w, p, 8);
      h = (h ^ w) * 0xD6E8FEB86659FD93ull;
      h ^= h >> 32;
    }
    std::memcpy(&w, last, 8);
  } else if (n == 8) {
    std::memcpy(&w, p, 8);
  } else {
    w = tail_word(p, n);
  }
  h = (h ^ w) * 0xD6E8FEB86659FD93ull;
  h = (h ^ h >> 32) * 0x9E3779B97F4A7C15ull;
  return h ^ h >> 29;
}

inline bool same(const char* a, const char* b, std::int64_t n) {
  if (n > 16) return std::memcmp(a, b, static_cast<std::size_t>(n)) == 0;
  if (n >= 8) {
    std::uint64_t x0, y0, x1, y1;
    std::memcpy(&x0, a, 8);
    std::memcpy(&y0, b, 8);
    std::memcpy(&x1, a + n - 8, 8);
    std::memcpy(&y1, b + n - 8, 8);
    return ((x0 ^ y0) | (x1 ^ y1)) == 0;
  }
  return tail_word(a, static_cast<std::uint32_t>(n)) == tail_word(b, static_cast<std::uint32_t>(n));
}

// Python's order of str: code points, which is the order of UTF-8 bytes.
inline int order(const char* a, std::int64_t na, const char* b, std::int64_t nb) {
  const int c = std::memcmp(a, b, static_cast<std::size_t>(std::min(na, nb)));
  if (c) return c;
  return na < nb ? -1 : na > nb;
}

inline std::string_view needle_of(const py::bytes& b) {
  char* p;
  Py_ssize_t n;
  if (PyBytes_AsStringAndSize(b.ptr(), &p, &n) != 0) throw py::error_already_set();
  return {p, static_cast<std::size_t>(n)};
}

// Checks every code; f(i, start, length) for each row with a string,
// missing(i) for the others. Runs without the GIL.
template <class F, class M>
void each_row(const FlatStrings& s, F&& f, M&& missing) {
  std::atomic<bool> bad{false};
  {
    py::gil_scoped_release nogil;
    turbopan::parallel_for(s.rows, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) {
        const std::int32_t c = s.codes[i];
        if (c < 0) {
          missing(i);
          continue;
        }
        if (c >= s.entries || s.entry[c] < 0 || s.start(c) + s.length(c) > s.bytes) {
          bad.store(true, std::memory_order_relaxed);
          return;
        }
        f(i, s.data + s.start(c), s.length(c));
      }
    });
  }
  if (bad.load()) throw py::value_error("flat strings: code or entry out of range");
}

}  // namespace flat_detail

// Rows against one string: op 0 ==, 1 !=, 2 <, 3 <=, 4 >, 5 >=. A missing
// row is true for != only, as pandas' str dtype with NaN gives.
inline py::array str_compare(const UInt8Array& data, const Int64Array& entries, const Int32Array& codes,
                             const py::bytes& other, int op) {
  using namespace flat_detail;
  const FlatStrings s = flat_strings(data, entries, codes);
  const std::string_view x = needle_of(other);
  py::array_t<bool> out(s.rows);
  bool* r = out.mutable_data();
  const auto n = static_cast<std::int64_t>(x.size());
  each_row(
      s,
      [&](std::int64_t i, const char* p, std::int64_t len) {
        if (op <= 1) {
          r[i] = (len == n && same(p, x.data(), n)) == (op == 0);
          return;
        }
        const int c = order(p, len, x.data(), n);
        r[i] = op == 2 ? c < 0 : op == 3 ? c <= 0 : op == 4 ? c > 0 : c >= 0;
      },
      [&](std::int64_t i) { r[i] = op == 1; });
  return out;
}

// Length in code points per row: int64, or float64 with NaN when any row is
// missing (pandas' result for str with NaN). With ascii, the byte length is it.
inline py::array str_lengths(const UInt8Array& data, const Int64Array& entries, const Int32Array& codes, bool ascii) {
  using namespace flat_detail;
  const FlatStrings s = flat_strings(data, entries, codes);
  py::array_t<std::int64_t> out(s.rows);
  std::int64_t* r = out.mutable_data();
  std::atomic<bool> missing{false};
  each_row(
      s,
      [&](std::int64_t i, const char* p, std::int64_t len) {
        if (ascii) {
          r[i] = len;
          return;
        }
        std::int64_t follow = 0;  // continuation bytes
        for (std::int64_t b = 0; b < len; ++b) follow += (static_cast<unsigned char>(p[b]) & 0xC0) == 0x80;
        r[i] = len - follow;
      },
      [&](std::int64_t i) {
        r[i] = -1;
        if (!missing.load(std::memory_order_relaxed)) missing.store(true, std::memory_order_relaxed);
      });
  if (!missing.load()) return out;
  py::array_t<double> real(s.rows);
  double* d = real.mutable_data();
  {
    py::gil_scoped_release nogil;
    turbopan::parallel_for(s.rows, 1 << 15, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) d[i] = r[i] < 0 ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(r[i]);
    });
  }
  return real;
}

// Whether no byte has the high bit set.
inline bool str_ascii(const UInt8Array& data) {
  const auto* p = data.data();
  const std::int64_t n = data.size();
  std::atomic<bool> high{false};
  {
    py::gil_scoped_release nogil;
    turbopan::parallel_for(n, 1 << 20, [&](std::int64_t lo, std::int64_t hi) {
      std::uint64_t any = 0;
      std::int64_t i = lo;
      for (; i + 8 <= hi; i += 8) {
        std::uint64_t w;
        std::memcpy(&w, p + i, 8);
        any |= w;
      }
      for (; i < hi; ++i) any |= p[i];
      if (any & 0x8080808080808080ull) high.store(true, std::memory_order_relaxed);
    });
  }
  return !high.load();
}

// Whether each row contains (mode 0), starts with (1) or ends with (2) the
// bytes; false when missing.
inline py::array str_find(const UInt8Array& data, const Int64Array& entries, const Int32Array& codes,
                          const py::bytes& part, int mode) {
  using namespace flat_detail;
  const FlatStrings s = flat_strings(data, entries, codes);
  const std::string_view x = needle_of(part);
  py::array_t<bool> out(s.rows);
  bool* r = out.mutable_data();
  const auto n = static_cast<std::int64_t>(x.size());
  each_row(
      s,
      [&](std::int64_t i, const char* p, std::int64_t len) {
        if (len < n) {
          r[i] = false;
        } else if (mode == 1) {
          r[i] = std::memcmp(p, x.data(), static_cast<std::size_t>(n)) == 0;
        } else if (mode == 2) {
          r[i] = std::memcmp(p + len - n, x.data(), static_cast<std::size_t>(n)) == 0;
        } else {
          r[i] = std::string_view(p, static_cast<std::size_t>(len)).find(x) != std::string_view::npos;
        }
      },
      [&](std::int64_t i) { r[i] = false; });
  return out;
}

// (labels, first): labels number the distinct strings by first appearance
// (int64, -1 missing); first[g] is the row where label g first appears.
inline py::tuple str_factorize(const UInt8Array& data, const Int64Array& entries, const Int32Array& codes) {
  using namespace flat_detail;
  const FlatStrings s = flat_strings(data, entries, codes);
  const std::int64_t rows = s.rows, n = s.entries;
  py::array_t<std::int64_t> labels_out(rows);
  std::int64_t* labels = labels_out.mutable_data();
  std::vector<std::int64_t> first_rows;
  bool bad = false;
  const auto fill = [](auto* p, std::int64_t count, auto value) {
    turbopan::parallel_for(count, 1 << 16, [&](std::int64_t lo, std::int64_t hi) { std::fill(p + lo, p + hi, value); });
  };
  {
    py::gil_scoped_release nogil;
    // 1. Per entry in use: its hash (odd; 0 unused) and first row.
    std::unique_ptr<std::uint64_t[]> hash(new std::uint64_t[static_cast<std::size_t>(n)]);
    std::unique_ptr<std::int64_t[]> first(new std::int64_t[static_cast<std::size_t>(n)]);
    fill(hash.get(), n, std::uint64_t{0});
    fill(first.get(), n, rows);
    std::atomic<bool> broken{false};
    turbopan::parallel_for(rows, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) {
        const std::int32_t c = s.codes[i];
        if (c < 0) continue;
        if (c >= n || s.entry[c] < 0 || s.start(c) + s.length(c) > s.bytes) {
          broken.store(true, std::memory_order_relaxed);
          return;
        }
        std::atomic_ref<std::int64_t> f(first[c]);
        std::int64_t now = f.load(std::memory_order_relaxed);
        if (now == rows)  // the first visit hashes
          std::atomic_ref<std::uint64_t>(hash[c]).store(
              hash_text(s.data + s.start(c), static_cast<std::uint32_t>(s.length(c))) | 1, std::memory_order_relaxed);
        while (i < now && !f.compare_exchange_weak(now, i, std::memory_order_relaxed)) {
        }
      }
    });
    bad = broken.load();
    if (!bad) {
      // 2. Partitions by the top hash bits, each deduplicated on its own: a
      // group's representative entry, with the group's first row.
      constexpr int kBits = 8;
      constexpr int kParts = 1 << kBits;
      std::unique_ptr<std::int32_t[]> canon(new std::int32_t[static_cast<std::size_t>(n)]);
      const int blocks = static_cast<int>(std::min<std::int64_t>(64, std::max<std::int64_t>(1, n >> 16)));
      std::vector<std::int64_t> counts(static_cast<std::size_t>(blocks) * kParts, 0);
      const auto block_range = [&](int b) { return std::pair(n * b / blocks, n * (b + 1) / blocks); };
      turbopan::parallel_run(blocks, [&](int b) {
        auto [lo, hi] = block_range(b);
        std::int64_t* c = counts.data() + static_cast<std::size_t>(b) * kParts;
        for (std::int64_t k = lo; k < hi; ++k)
          if (hash[k]) ++c[hash[k] >> (64 - kBits)];
      });
      std::vector<std::int64_t> part_start(kParts + 1, 0);
      std::int64_t used = 0;
      for (int p = 0; p < kParts; ++p) {
        part_start[static_cast<std::size_t>(p)] = used;
        for (int b = 0; b < blocks; ++b) {
          std::int64_t& c = counts[static_cast<std::size_t>(b) * kParts + static_cast<std::size_t>(p)];
          const std::int64_t k = c;
          c = used;
          used += k;
        }
      }
      part_start[kParts] = used;
      std::unique_ptr<std::int32_t[]> sorted(new std::int32_t[static_cast<std::size_t>(std::max<std::int64_t>(used, 1))]);
      turbopan::parallel_run(blocks, [&](int b) {
        auto [lo, hi] = block_range(b);
        std::int64_t* c = counts.data() + static_cast<std::size_t>(b) * kParts;
        for (std::int64_t k = lo; k < hi; ++k)
          if (hash[k]) sorted[c[hash[k] >> (64 - kBits)]++] = static_cast<std::int32_t>(k);
      });
      // A row starts a group when it is the group's first row.
      std::unique_ptr<std::uint8_t[]> starts(new std::uint8_t[static_cast<std::size_t>(std::max<std::int64_t>(rows, 1))]);
      fill(starts.get(), rows, std::uint8_t{0});
      turbopan::parallel_run(kParts, [&](int p) {
        const std::int64_t lo = part_start[static_cast<std::size_t>(p)], hi = part_start[static_cast<std::size_t>(p) + 1];
        if (lo == hi) return;
        std::size_t size = 16;
        while (size < static_cast<std::size_t>(hi - lo) * 2) size <<= 1;
        std::vector<std::int32_t> table(size, -1);
        for (std::int64_t j = lo; j < hi; ++j) {
          const std::int32_t k = sorted[j];
          const std::uint64_t h = hash[k];
          const char* p0 = s.data + s.start(k);
          const std::int64_t len = s.length(k);
          for (std::size_t at = static_cast<std::size_t>(h) & (size - 1);; at = (at + 1) & (size - 1)) {
            const std::int32_t r = table[at];
            if (r < 0) {
              table[at] = k;
              canon[k] = k;
              break;
            }
            if (hash[r] == h && s.length(r) == len && same(s.data + s.start(r), p0, len)) {
              canon[k] = r;
              first[r] = std::min(first[r], first[k]);
              break;
            }
          }
        }
        for (const std::int32_t r : table)
          if (r >= 0) starts[first[r]] = 1;
      });
      // 3. Labels in order of first rows.
      const int pieces = static_cast<int>(std::min<std::int64_t>(256, std::max<std::int64_t>(1, rows >> 14)));
      std::vector<std::int64_t> before(static_cast<std::size_t>(pieces) + 1, 0);
      turbopan::parallel_run(pieces, [&](int q) {
        std::int64_t c = 0;
        for (std::int64_t i = rows * q / pieces, e = rows * (q + 1) / pieces; i < e; ++i) c += starts[i];
        before[static_cast<std::size_t>(q) + 1] = c;
      });
      for (int q = 0; q < pieces; ++q) before[static_cast<std::size_t>(q) + 1] += before[static_cast<std::size_t>(q)];
      first_rows.resize(static_cast<std::size_t>(before[static_cast<std::size_t>(pieces)]));
      std::int64_t* label_of = first.get();  // reused: representative entry -> label
      turbopan::parallel_run(pieces, [&](int q) {
        std::int64_t g = before[static_cast<std::size_t>(q)];
        for (std::int64_t i = rows * q / pieces, e = rows * (q + 1) / pieces; i < e; ++i) {
          if (!starts[i]) continue;
          first_rows[static_cast<std::size_t>(g)] = i;
          label_of[canon[s.codes[i]]] = g++;
        }
      });
      turbopan::parallel_for(rows, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
        for (std::int64_t i = lo; i < hi; ++i) {
          const std::int32_t c = s.codes[i];
          labels[i] = c < 0 ? -1 : label_of[canon[c]];
        }
      });
    }
  }
  if (bad) throw py::value_error("flat strings: code or entry out of range");
  py::array_t<std::int64_t> first_out(static_cast<py::ssize_t>(first_rows.size()));
  if (!first_rows.empty()) std::memcpy(first_out.mutable_data(), first_rows.data(), first_rows.size() * 8);
  return py::make_tuple(labels_out, first_out);
}

namespace flat_detail {

// Dense ranks, in byte order (Python's order of str), of the rows of several
// flat arrays together: out[k][i] for row i of source k, -1 missing; equal
// strings, equal ranks. The used entries are sorted, not the rows. False when
// a code or entry is out of range. Runs without the GIL.
inline bool rank_rows(const std::vector<FlatStrings>& srcs, const std::vector<std::int64_t*>& outs) {
  const auto nsrc = srcs.size();
  std::vector<std::int64_t> base(nsrc + 1, 0);
  for (std::size_t k = 0; k < nsrc; ++k) base[k + 1] = base[k] + srcs[k].entries;
  const std::int64_t count = base[nsrc];
  // Rank per global entry: -2 unused, -1 used, then the dense rank.
  std::unique_ptr<std::int64_t[]> erank(new std::int64_t[static_cast<std::size_t>(std::max<std::int64_t>(count, 1))]);
  turbopan::parallel_for(count, 1 << 16, [&](std::int64_t lo, std::int64_t hi) {
    for (std::int64_t e = lo; e < hi; ++e) erank[e] = -2;
  });
  std::atomic<bool> bad{false};
  for (std::size_t k = 0; k < nsrc; ++k) {
    const FlatStrings& s = srcs[k];
    std::int64_t* er = erank.get() + base[k];
    turbopan::parallel_for(s.rows, 1 << 15, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) {
        const std::int32_t c = s.codes[i];
        if (c < 0) continue;
        if (c >= s.entries || s.entry[c] < 0 || s.start(c) + s.length(c) > s.bytes) {
          bad.store(true, std::memory_order_relaxed);
          return;
        }
        std::atomic_ref<std::int64_t> used(er[c]);
        if (used.load(std::memory_order_relaxed) == -2) used.store(-1, std::memory_order_relaxed);
      }
    });
  }
  if (bad.load()) return false;
  const auto text = [&](std::size_t k, std::int64_t e) { return srcs[k].data + srcs[k].start(e); };
  // Every used string shares the first `prefix` bytes; keys start after them.
  const char* p0 = nullptr;
  std::int64_t n0 = 0;
  for (std::size_t k = 0; k < nsrc && !p0; ++k) {
    for (std::int64_t e = 0; e < srcs[k].entries; ++e) {
      if (erank[base[k] + e] == -1) {
        p0 = text(k, e);
        n0 = srcs[k].length(e);
        break;
      }
    }
  }
  std::atomic<std::int64_t> skip{n0};
  for (std::size_t k = 0; k < nsrc && p0; ++k) {
    turbopan::parallel_for(srcs[k].entries, 1 << 15, [&](std::int64_t lo, std::int64_t hi) {
      std::int64_t common = skip.load(std::memory_order_relaxed);
      for (std::int64_t e = lo; e < hi && common > 0; ++e) {
        if (erank[base[k] + e] != -1) continue;
        const char* p = text(k, e);
        const std::int64_t n = std::min(common, srcs[k].length(e));
        std::int64_t q = 0;
        while (q < n && p[q] == p0[q]) ++q;
        common = q;
      }
      std::int64_t seen = skip.load(std::memory_order_relaxed);
      while (common < seen && !skip.compare_exchange_weak(seen, common)) {
      }
    });
  }
  const std::int64_t prefix = p0 ? skip.load() : 0;
  struct Item {
    std::uint64_t key;  // 8 bytes after the shared prefix, big-endian, zero padded
    const char* text;   // the bytes after the prefix
    std::int64_t rest;  // their count
    std::int64_t entry;  // global entry
  };
  constexpr std::int64_t kBlock = 1 << 16;
  const std::int64_t blocks = (count + kBlock - 1) / kBlock;
  std::vector<std::int64_t> at(static_cast<std::size_t>(blocks) + 1, 0);
  turbopan::parallel_for(blocks, 1, [&](std::int64_t lo, std::int64_t hi) {
    for (std::int64_t b = lo; b < hi; ++b) {
      std::int64_t n = 0;
      for (std::int64_t e = b * kBlock; e < std::min(count, (b + 1) * kBlock); ++e) n += erank[e] == -1;
      at[static_cast<std::size_t>(b) + 1] = n;
    }
  });
  for (std::size_t b = 1; b < at.size(); ++b) at[b] += at[b - 1];
  std::vector<Item> items(static_cast<std::size_t>(at.back()));
  turbopan::parallel_for(blocks, 1, [&](std::int64_t lo, std::int64_t hi) {
    std::size_t k = 0;
    for (std::int64_t b = lo; b < hi; ++b) {
      std::int64_t w = at[static_cast<std::size_t>(b)];
      for (std::int64_t g = b * kBlock; g < std::min(count, (b + 1) * kBlock); ++g) {
        if (erank[g] != -1) continue;
        while (g >= base[k + 1]) ++k;
        const std::int64_t e = g - base[k];
        const char* p = text(k, e) + prefix;
        const std::int64_t rest = srcs[k].length(e) - prefix;
        const std::int64_t n = std::min<std::int64_t>(8, rest);
        std::uint64_t key = 0;
        for (std::int64_t q = 0; q < n; ++q) key |= std::uint64_t{static_cast<unsigned char>(p[q])} << (56 - 8 * q);
        items[static_cast<std::size_t>(w++)] = {key, p, rest, g};
      }
    }
  });
  // <0, 0, >0 like memcmp, by the bytes after the prefix, then length.
  const auto cmp = [](const Item& a, const Item& b) -> int {
    if (a.key != b.key) return a.key < b.key ? -1 : 1;
    if (a.rest <= 8 && b.rest <= 8) return a.rest < b.rest ? -1 : a.rest > b.rest ? 1 : 0;
    return order(a.text, a.rest, b.text, b.rest);
  };
  const auto less = [&](const Item& a, const Item& b) { return cmp(a, b) < 0; };
  // Sample sort: buckets split by sampled items, equal strings always in one
  // bucket, each bucket sorted on its own; dense ranks per bucket.
  const auto m = static_cast<std::int64_t>(items.size());
  const int buckets = m < (1 << 16) ? 1 : std::max(1, turbopan::num_threads()) * 8;
  std::vector<Item> splitters;
  if (buckets > 1) {
    constexpr int kOver = 16;
    const std::int64_t samples = static_cast<std::int64_t>(buckets) * kOver;
    splitters.reserve(static_cast<std::size_t>(samples));
    for (std::int64_t q = 0; q < samples; ++q)
      splitters.push_back(items[static_cast<std::size_t>(m * q / samples + (m / samples) / 2)]);
    std::sort(splitters.begin(), splitters.end(), less);
    std::vector<Item> chosen;
    for (int b = 1; b < buckets; ++b) chosen.push_back(splitters[static_cast<std::size_t>(b) * kOver]);
    splitters.swap(chosen);
  }
  const auto bucket_of = [&](const Item& it) {
    return static_cast<int>(std::upper_bound(splitters.begin(), splitters.end(), it, less) - splitters.begin());
  };
  const int parts = static_cast<int>(std::min<std::int64_t>(256, std::max<std::int64_t>(1, m >> 15)));
  std::vector<std::int64_t> where(static_cast<std::size_t>(parts) * buckets, 0);
  std::vector<std::uint16_t> which(static_cast<std::size_t>(m));
  turbopan::parallel_run(parts, [&](int q) {
    std::int64_t* c = where.data() + static_cast<std::size_t>(q) * buckets;
    for (std::int64_t k = m * q / parts, e = m * (q + 1) / parts; k < e; ++k) {
      const int b = buckets > 1 ? bucket_of(items[static_cast<std::size_t>(k)]) : 0;
      which[static_cast<std::size_t>(k)] = static_cast<std::uint16_t>(b);
      ++c[b];
    }
  });
  std::vector<std::int64_t> bucket_start(static_cast<std::size_t>(buckets) + 1, 0);
  {
    std::int64_t next = 0;
    for (int b = 0; b < buckets; ++b) {
      bucket_start[static_cast<std::size_t>(b)] = next;
      for (int q = 0; q < parts; ++q) {
        std::int64_t& c = where[static_cast<std::size_t>(q) * buckets + static_cast<std::size_t>(b)];
        const std::int64_t n = c;
        c = next;
        next += n;
      }
    }
    bucket_start[static_cast<std::size_t>(buckets)] = next;
  }
  std::vector<Item> placed(static_cast<std::size_t>(m));
  turbopan::parallel_run(parts, [&](int q) {
    std::int64_t* c = where.data() + static_cast<std::size_t>(q) * buckets;
    for (std::int64_t k = m * q / parts, e = m * (q + 1) / parts; k < e; ++k)
      placed[static_cast<std::size_t>(c[which[static_cast<std::size_t>(k)]]++)] = items[static_cast<std::size_t>(k)];
  });
  std::vector<Item>().swap(items);
  std::vector<std::int64_t> distinct(static_cast<std::size_t>(buckets) + 1, 0);
  turbopan::parallel_run(buckets, [&](int b) {
    const auto lo = bucket_start[static_cast<std::size_t>(b)], hi = bucket_start[static_cast<std::size_t>(b) + 1];
    std::sort(placed.begin() + lo, placed.begin() + hi, less);
    std::int64_t r = 0;
    for (std::int64_t k = lo; k < hi; ++k)
      if (k == lo || cmp(placed[static_cast<std::size_t>(k) - 1], placed[static_cast<std::size_t>(k)]) != 0) ++r;
    distinct[static_cast<std::size_t>(b) + 1] = r;
  });
  for (int b = 0; b < buckets; ++b) distinct[static_cast<std::size_t>(b) + 1] += distinct[static_cast<std::size_t>(b)];
  turbopan::parallel_run(buckets, [&](int b) {
    const auto lo = bucket_start[static_cast<std::size_t>(b)], hi = bucket_start[static_cast<std::size_t>(b) + 1];
    std::int64_t r = distinct[static_cast<std::size_t>(b)] - 1;
    for (std::int64_t k = lo; k < hi; ++k) {
      const Item& it = placed[static_cast<std::size_t>(k)];
      if (k == lo || cmp(placed[static_cast<std::size_t>(k) - 1], it) != 0) ++r;
      erank[it.entry] = r;
    }
  });
  for (std::size_t k = 0; k < nsrc; ++k) {
    const FlatStrings& s = srcs[k];
    const std::int64_t* er = erank.get() + base[k];
    std::int64_t* out = outs[k];
    turbopan::parallel_for(s.rows, 1 << 15, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) out[i] = s.codes[i] < 0 ? -1 : er[s.codes[i]];
    });
  }
  return true;
}

}  // namespace flat_detail

// Dense rank of each row's string in byte order, which is Python's order of
// str (int64, -1 missing; equal strings, equal ranks).
inline py::array str_rank(const UInt8Array& data, const Int64Array& entries, const Int32Array& codes) {
  const FlatStrings s = flat_strings(data, entries, codes);
  py::array_t<std::int64_t> out(s.rows);
  std::int64_t* rank = out.mutable_data();
  bool ok;
  {
    py::gil_scoped_release nogil;
    ok = flat_detail::rank_rows({s}, {rank});
  }
  if (!ok) throw py::value_error("flat strings: code or entry out of range");
  return out;
}

// The same over several arrays at once, (data, entries, codes) each: one
// numbering, so equal strings of different arrays get equal ranks.
inline py::list str_rank_many(const py::sequence& arrays) {
  std::vector<UInt8Array> datas;
  std::vector<Int64Array> entries;
  std::vector<Int32Array> codes;
  for (const py::handle item : arrays) {
    const auto parts = item.cast<py::tuple>();
    if (parts.size() != 3) throw py::value_error("str_rank_many: expected (data, entries, codes)");
    datas.push_back(parts[0].cast<UInt8Array>());
    entries.push_back(parts[1].cast<Int64Array>());
    codes.push_back(parts[2].cast<Int32Array>());
  }
  std::vector<FlatStrings> srcs;
  std::vector<std::int64_t*> outs;
  py::list result;
  for (std::size_t k = 0; k < datas.size(); ++k) {
    srcs.push_back(flat_strings(datas[k], entries[k], codes[k]));
    py::array_t<std::int64_t> out(srcs.back().rows);
    outs.push_back(out.mutable_data());
    result.append(out);
  }
  bool ok;
  {
    py::gil_scoped_release nogil;
    ok = flat_detail::rank_rows(srcs, outs);
  }
  if (!ok) throw py::value_error("flat strings: code or entry out of range");
  return result;
}

inline void bind_string_column_kernels(py::module_& m) {
  m.def("str_rank", &str_rank, py::arg("data"), py::arg("entries"), py::arg("codes"));
  m.def("str_rank_many", &str_rank_many, py::arg("arrays"));
  m.def("str_compare", &str_compare, py::arg("data"), py::arg("entries"), py::arg("codes"), py::arg("other"), py::arg("op"));
  m.def("str_lengths", &str_lengths, py::arg("data"), py::arg("entries"), py::arg("codes"), py::arg("ascii"));
  m.def("str_ascii", &str_ascii, py::arg("data"));
  m.def("str_find", &str_find, py::arg("data"), py::arg("entries"), py::arg("codes"), py::arg("part"), py::arg("mode"));
  m.def("str_factorize", &str_factorize, py::arg("data"), py::arg("entries"), py::arg("codes"));
  m.def("str_materialize", &str_materialize, py::arg("data"), py::arg("entries"), py::arg("codes"), py::arg("missing"));
}

}  // namespace turbopan_py
