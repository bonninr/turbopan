// Shape-preserving array kernels: shift, NaN fill and select. Inputs are
// C- or F-contiguous; outputs keep the input's layout. GIL released inside.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "buffer_capsule.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "turbopan/copy.h"
#include "turbopan/parallel.h"
#include "turbopan/simd.h"
#include "turbopan/two.h"
#include "numpy_kernels.h"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define TURBOPAN_PY_STREAM 1
#else
#define TURBOPAN_PY_STREAM 0
#endif

namespace turbopan_py {

namespace detail_array {

constexpr std::int64_t kGrainBytes = 1 << 18;

inline bool contiguous(const py::array& a) {
  return (a.flags() & py::array::c_style) || (a.flags() & py::array::f_style);
}

// An array over buf with a's shape and strides, and a's dtype or another of
// the same item size.
inline py::array like(const py::array& a, Buffer&& buf, const py::dtype* dtype = nullptr) {
  auto* holder = new Buffer(std::move(buf));
  py::capsule base = buffer_capsule(holder);
  std::vector<py::ssize_t> shape(a.shape(), a.shape() + a.ndim()), strides(a.strides(), a.strides() + a.ndim());
  return py::array(dtype ? *dtype : a.dtype(), std::move(shape), std::move(strides), holder->data(), base);
}

// Copies n bytes in parallel pieces.
inline void copy_bytes(char* dst, const char* src, std::int64_t n) {
  turbopan::parallel_for(n, kGrainBytes, [&](std::int64_t lo, std::int64_t hi) { turbopan::copy_bytes(dst + lo, src + lo, static_cast<std::size_t>(hi - lo)); });
}

inline void fill_bytes(char* dst, std::int64_t count, const char* item, std::int64_t size) {
  for (std::int64_t i = 0; i < count; ++i) std::memcpy(dst + i * size, item, size);
}

// Writes out[0, n) on all threads, as fill(first, count, dst) computes
// out[first, first + count) into dst, and returns the sum of what fill
// returns. A result of 1 MiB or more is computed in 4 KiB blocks on the stack
// and copied out with non-temporal stores: no line of out is read before it
// is written, and the inputs stay in cache.
template <class T, class Fill>
std::int64_t write_items(T* out, std::int64_t n, Fill&& fill) {
  constexpr std::int64_t kStage = 4096 / static_cast<std::int64_t>(sizeof(T));
  std::atomic<std::int64_t> total{0};
#if TURBOPAN_PY_STREAM
  if (n >= (std::int64_t{1} << 20) / static_cast<std::int64_t>(sizeof(T)) &&
      reinterpret_cast<std::uintptr_t>(out) % 64 == 0) {
    const int chunks = static_cast<int>(std::min<std::int64_t>(std::max(1, turbopan::num_threads()), n / kStage));
    turbopan::parallel_run(chunks, [&](int t) {
      const auto edge = [&](int c) { return c >= chunks ? n : (n * c / chunks) & ~(kStage - 1); };
      const std::int64_t lo = edge(t), hi = edge(t + 1);
      alignas(64) T stage[kStage];
      std::int64_t sum = 0, i = lo;
      for (; i + kStage <= hi; i += kStage) {
        sum += fill(i, kStage, stage);
        auto* d = reinterpret_cast<__m128i*>(out + i);
        const auto* s = reinterpret_cast<const __m128i*>(stage);
        for (int q = 0; q < 4096 / 16; ++q) _mm_stream_si128(d + q, _mm_load_si128(s + q));
      }
      if (i < hi) sum += fill(i, hi - i, out + i);
      _mm_sfence();
      total.fetch_add(sum, std::memory_order_relaxed);
    });
    return total.load();
  }
#endif
  turbopan::parallel_for(n, kGrainBytes / static_cast<std::int64_t>(sizeof(T)), [&](std::int64_t lo, std::int64_t hi) {
    total.fetch_add(fill(lo, hi - lo, out + lo), std::memory_order_relaxed);
  });
  return total.load();
}

}  // namespace detail_array

// values moved by `periods` along the last axis; vacated places get `fill`, a
// one-element array of values' dtype. Plain-data dtypes only.
inline py::array shift(const py::array& values, std::int64_t periods, const py::array& fill) {
  using namespace detail_array;
  const char kind = values.dtype().kind();
  if (kind == 'O' || kind == 'V' || !contiguous(values) || values.ndim() < 1 || values.ndim() > 2)
    throw py::type_error("shift: expected a contiguous 1-D or 2-D array of plain data");
  const std::int64_t item = values.itemsize();
  if (fill.size() != 1 || fill.itemsize() != item || !fill.dtype().is(values.dtype()))
    throw py::type_error("shift: fill must be one value of the array's dtype");
  const bool f_order = values.ndim() == 2 && !(values.flags() & py::array::c_style);
  std::int64_t rows = 1, length = values.shape(values.ndim() - 1), unit = item;
  if (values.ndim() == 2 && !f_order) rows = values.shape(0);
  if (f_order) unit = item * values.shape(0);  // whole columns move
  const std::int64_t p = std::clamp<std::int64_t>(periods, -length, length);
  Buffer out = output_buffer(values.size(), static_cast<std::size_t>(item));
  const char* src = static_cast<const char*>(values.data());
  char* dst = static_cast<char*>(out.data());
  const char* item_bytes = static_cast<const char*>(fill.data());
  {
    py::gil_scoped_release nogil;
    const std::int64_t row_bytes = length * unit, gone = (p < 0 ? -p : p) * unit, kept = row_bytes - gone;
    // What a task writes may be a part of a row or several rows.
    turbopan::parallel_for(rows * row_bytes / 64 + 1, std::int64_t{1} << 13, [&](std::int64_t lo, std::int64_t hi) {
      const std::int64_t last = std::min(hi * 64, rows * row_bytes);
      for (std::int64_t at = lo * 64; at < last;) {
        const std::int64_t r = at / row_bytes, from = at - r * row_bytes, to = std::min(row_bytes, last - r * row_bytes);
        const std::int64_t head = p >= 0 ? gone : 0;  // where the kept ones begin
        const std::int64_t a = std::max(from, head), b = std::min(to, head + kept);
        if (a < b) turbopan::copy_bytes(dst + r * row_bytes + a, src + r * row_bytes + a - head + (p < 0 ? gone : 0), static_cast<std::size_t>(b - a));
        at = r * row_bytes + to;
      }
    });
    for (std::int64_t r = 0; r < rows; ++r) fill_bytes(dst + r * row_bytes + (p >= 0 ? 0 : kept), gone / item, item_bytes, item);
  }
  return like(values, std::move(out));
}

// A float64 copy of values with every NaN replaced by value; also the number
// of NaN.
inline py::tuple fill_nan(const py::array& values, double value) {
  using namespace detail_array;
  if (!values.dtype().is(py::dtype::of<double>()) || !contiguous(values))
    throw py::type_error("fill_nan: expected a contiguous float64 array");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 8);
  const double* src = static_cast<const double*>(values.data());
  double* dst = static_cast<double*>(out.data());
  std::int64_t found = 0;
  {
    py::gil_scoped_release nogil;
    found = write_items(dst, n, [&](std::int64_t lo, std::int64_t m, double* d) {
      std::int64_t c = 0;
      const double* s = src + lo;
      for (std::int64_t i = 0; i < m; ++i) {
        const double x = s[i];
        const bool missing = x != x;
        d[i] = missing ? value : x;
        c += missing ? 1 : 0;
      }
      return c;
    });
  }
  return py::make_tuple(like(values, std::move(out)), found);
}

// Missing-value mask of a contiguous float64/float32 (NaN) or datetime64/
// timedelta64 (NaT) array, in the same layout.
inline py::array isna_plain(const py::array& values) {
  using namespace detail_array;
  const char kind = values.dtype().kind();
  const std::int64_t item = values.itemsize();
  const bool times = (kind == 'M' || kind == 'm') && item == 8;
  if (!(kind == 'f' && (item == 8 || item == 4)) && !times) throw py::type_error("isna_plain: unsupported dtype");
  if (!contiguous(values)) throw py::type_error("isna_plain: expected a contiguous array");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 1);
  const void* src = values.data();
  auto* dst = static_cast<std::uint8_t*>(out.data());
  bool done = false;  // a SIMD kernel wrote the mask
  {
    py::gil_scoped_release nogil;
    // SIMD comparisons: x != x for float64 NaN, x == INT64_MIN for NaT.
    constexpr int kEq = static_cast<int>(turbopan::simd::Op::Eq), kNe = static_cast<int>(turbopan::simd::Op::Ne);
    if (n > 0 && times) {
      const std::int64_t nat = std::numeric_limits<std::int64_t>::min();
      done = algo::elementwise(kEq, true, src, false, &nat, true, n, dst);
    } else if (n > 0 && item == 8) {
      done = algo::elementwise(kNe, false, src, false, src, false, n, dst);
    } else if (n > 0) {
      const auto fn = turbopan::simd::loops().isnan32;
      turbopan::parallel_for(n, kGrainBytes, [&](std::int64_t lo, std::int64_t hi) {
        fn(static_cast<const float*>(src) + lo, dst + lo, hi - lo);
      });
      done = true;
    }
    const auto run = [&](auto tag, auto missing) {
      using T = decltype(tag);
      const T* p = static_cast<const T*>(src);
      turbopan::parallel_for(n, kGrainBytes / 8, [&](std::int64_t lo, std::int64_t hi) {
        for (std::int64_t i = lo; i < hi; ++i) dst[i] = missing(p[i]) ? 1 : 0;
      });
    };
    if (!done) {
      if (times) run(std::int64_t{}, [](std::int64_t x) { return x == std::numeric_limits<std::int64_t>::min(); });
      else if (item == 8) run(double{}, [](double x) { return x != x; });
      else run(float{}, [](float x) { return x != x; });
    }
  }
  std::vector<py::ssize_t> shape(values.shape(), values.shape() + values.ndim()), strides;
  for (py::ssize_t d = 0; d < values.ndim(); ++d) strides.push_back(values.strides(d) / item);
  auto* holder = new Buffer(std::move(out));
  py::capsule base = buffer_capsule(holder);
  return py::array(py::dtype::of<bool>(), std::move(shape), std::move(strides), holder->data(), base);
}

// numpy.sqrt of a contiguous float64 array, or None when a value raises the
// invalid-operation flag (a negative number or a signalling NaN), for which
// numpy warns: the caller then leaves it to numpy. The SIMD square root gives
// the correctly rounded result, as numpy's does.
inline py::object sqrt_plain(const py::array& values) {
  using namespace detail_array;
  if (!values.dtype().is(py::dtype::of<double>()) || !contiguous(values))
    throw py::type_error("sqrt_plain: expected a contiguous float64 array");
  const auto fn = turbopan::simd::loops().sqrt;
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 8);
  const double* src = static_cast<const double*>(values.data());
  std::int64_t invalid = 0;
  {
    py::gil_scoped_release nogil;
    invalid = write_items(static_cast<double*>(out.data()), n, [&](std::int64_t lo, std::int64_t m, double* d) -> std::int64_t {
      std::feclearexcept(FE_INVALID);
      fn(src + lo, d, m);
      return std::fetestexcept(FE_INVALID) ? 1 : 0;
    });
  }
  if (invalid) return py::none();
  return like(values, std::move(out));
}

// out[i] = cond[i] ? a[i] : b[i] over 8-byte items; a and b may be one item.
// All arrays share one layout.
// cond ? a : b, item by item; a 0-d operand stands for every item. With
// count, returns (result, number of true conditions).
inline py::object select(const py::array& cond, const py::array& a, const py::array& b, bool count) {
  using namespace detail_array;
  const py::array& shape = a.ndim() ? a : b;
  if (!cond.dtype().is(py::dtype::of<bool>()) || !contiguous(cond) || !contiguous(a) || !contiguous(b))
    throw py::type_error("select: expected contiguous arrays and a bool condition");
  if (a.itemsize() != 8 || b.itemsize() != 8 || !a.dtype().is(b.dtype()))
    throw py::type_error("select: expected two operands of one 8-byte dtype");
  const std::int64_t n = cond.size();
  if ((a.ndim() && a.size() != n) || (b.ndim() && b.size() != n) || shape.size() != n)
    throw py::value_error("select: length mismatch");
  const auto* c = static_cast<const std::uint8_t*>(cond.data());
  const auto* pa = static_cast<const std::uint64_t*>(a.data());
  const auto* pb = static_cast<const std::uint64_t*>(b.data());
  const bool sa = a.ndim() == 0, sb = b.ndim() == 0;
  Buffer out = output_buffer(n, 8);
  auto* d = static_cast<std::uint64_t*>(out.data());
  std::int64_t trues = 0;
  {
    py::gil_scoped_release nogil;
    const std::uint64_t ka = sa ? pa[0] : 0, kb = sb ? pb[0] : 0;
    trues = write_items(d, n, [&](std::int64_t lo, std::int64_t m, std::uint64_t* o) {
      std::int64_t t = 0;
      const std::uint8_t* cc = c + lo;
      if (sb && !sa) {
        const std::uint64_t* x = pa + lo;
        for (std::int64_t i = 0; i < m; ++i) {
          o[i] = cc[i] ? x[i] : kb;
          t += cc[i] != 0;
        }
      } else if (sa && !sb) {
        const std::uint64_t* y = pb + lo;
        for (std::int64_t i = 0; i < m; ++i) {
          o[i] = cc[i] ? ka : y[i];
          t += cc[i] != 0;
        }
      } else if (sa && sb) {
        for (std::int64_t i = 0; i < m; ++i) {
          o[i] = cc[i] ? ka : kb;
          t += cc[i] != 0;
        }
      } else {
        const std::uint64_t *x = pa + lo, *y = pb + lo;
        for (std::int64_t i = 0; i < m; ++i) {
          o[i] = cc[i] ? x[i] : y[i];
          t += cc[i] != 0;
        }
      }
      return t;
    });
  }
  py::array result = like(shape, std::move(out));
  if (!count) return result;
  return py::make_tuple(result, trues);
}

namespace detail_array {

// One step of pandas' skipna accumulation (nanops.na_accum_func): a NaN keeps
// its place and feeds the operation's neutral value instead, as numpy sees it.
template <int Op>
inline double accumulate_step(double state, double x) {
  if constexpr (Op == 0) return state + x;
  if constexpr (Op == 1) return state * x;
  if constexpr (Op == 2) return state >= x || state != state ? state : x;  // np.maximum
  return state <= x || state != state ? state : x;                         // np.minimum
}

template <int Op>
constexpr double kNeutral = Op == 0 ? 0.0 : Op == 1 ? 1.0 : Op == 2 ? -std::numeric_limits<double>::infinity()
                                                                    : std::numeric_limits<double>::infinity();

// Accumulates a contiguous line.
template <int Op>
void accumulate_line(const double* x, double* out, std::int64_t length) {
  if (length == 0) return;
  double state = x[0] == x[0] ? x[0] : kNeutral<Op>;
  out[0] = x[0] == x[0] ? x[0] : std::numeric_limits<double>::quiet_NaN();
  for (std::int64_t i = 1; i < length; ++i) {
    const double v = x[i];
    const bool nan = v != v;
    state = accumulate_step<Op>(state, nan ? kNeutral<Op> : v);
    out[i] = nan ? std::numeric_limits<double>::quiet_NaN() : state;
  }
}

// Max or min of one long line in parallel: pieces accumulate on their own, then
// take the carry of the pieces before them. Exact, ties included: the carry is
// earlier and wins ties, as it would in order.
template <int Op>
void accumulate_line_parallel(const double* x, double* out, std::int64_t length) {
  static_assert(Op == 2 || Op == 3);
  const std::int64_t parts = std::min<std::int64_t>(turbopan::num_threads(), length >> 16);
  if (parts <= 1) {
    accumulate_line<Op>(x, out, length);
    return;
  }
  std::vector<double> last(static_cast<std::size_t>(parts));
  turbopan::parallel_for(parts, 1, [&](std::int64_t p0, std::int64_t p1) {
    for (std::int64_t p = p0; p < p1; ++p) {
      const std::int64_t lo = length * p / parts, hi = length * (p + 1) / parts;
      double state = kNeutral<Op>;
      for (std::int64_t i = lo; i < hi; ++i) {
        const double v = x[i];
        const bool nan = v != v;
        state = accumulate_step<Op>(state, nan ? kNeutral<Op> : v);
        out[i] = nan ? std::numeric_limits<double>::quiet_NaN() : state;
      }
      last[static_cast<std::size_t>(p)] = state;
    }
  });
  std::vector<double> carry(static_cast<std::size_t>(parts), kNeutral<Op>);
  for (std::int64_t p = 1; p < parts; ++p)
    carry[static_cast<std::size_t>(p)] =
        accumulate_step<Op>(carry[static_cast<std::size_t>(p - 1)], last[static_cast<std::size_t>(p - 1)]);
  turbopan::parallel_for(parts, 1, [&](std::int64_t p0, std::int64_t p1) {
    for (std::int64_t p = std::max<std::int64_t>(p0, 1); p < p1; ++p) {
      const std::int64_t lo = length * p / parts, hi = length * (p + 1) / parts;
      const double c = carry[static_cast<std::size_t>(p)];
      for (std::int64_t i = lo; i < hi; ++i) {
        const double v = out[i];
        if (v == v) out[i] = accumulate_step<Op>(c, v);
      }
    }
  });
}

// Accumulates columns [c0, c1) of a C-ordered rows x cols matrix, row by row.
template <int Op>
void accumulate_columns(const double* x, double* out, std::int64_t rows, std::int64_t cols, std::int64_t c0,
                        std::int64_t c1) {
  if (rows == 0) return;
  std::vector<double> state(static_cast<std::size_t>(c1 - c0));
  for (std::int64_t c = c0; c < c1; ++c) {
    const double v = x[c];
    state[static_cast<std::size_t>(c - c0)] = v == v ? v : kNeutral<Op>;
    out[c] = v == v ? v : std::numeric_limits<double>::quiet_NaN();
  }
  for (std::int64_t r = 1; r < rows; ++r) {
    const double* xr = x + r * cols;
    double* orow = out + r * cols;
    for (std::int64_t c = c0; c < c1; ++c) {
      const double v = xr[c];
      const bool nan = v != v;
      double& s = state[static_cast<std::size_t>(c - c0)];
      s = accumulate_step<Op>(s, nan ? kNeutral<Op> : v);
      orow[c] = nan ? std::numeric_limits<double>::quiet_NaN() : s;
    }
  }
}

}  // namespace detail_array

// pandas' skipna accumulation of float64 down axis 0 (op 0 sum, 1 product, 2
// max, 3 min), each line in order, as numpy does it. 1-D, or 2-D C- or
// F-contiguous; the result keeps the layout.
namespace detail_array {

template <int Op>
turbopan::Two accumulate_step(turbopan::Two state, turbopan::Two x) {
  if constexpr (Op == 0) return state + x;
  if constexpr (Op == 1) return state * x;
  if constexpr (Op == 2) return larger(x, state);  // the state where they are equal
  return smaller(x, state);
}

// accumulate_line for 2 * P columns at once: each step waits for the one
// before, so several take hardly longer than one.
template <int Op, std::size_t P>
void accumulate_lanes(const double* const* in, double* const* out, std::int64_t length) {
  using turbopan::Two;
  const Two nan(std::numeric_limits<double>::quiet_NaN()), neutral(kNeutral<Op>);
  Two state[P];
  for (std::int64_t i = 0; i < length; ++i)
    for (std::size_t p = 0; p < P; ++p) {
      const Two v = turbopan::load_two(in[2 * p], in[2 * p + 1], i), here = v == v, x = pick(here, v, neutral);
      state[p] = i == 0 ? x : accumulate_step<Op>(state[p], x);
      turbopan::store_two(pick(here, state[p], nan), out[2 * p], out[2 * p + 1], i);
    }
}

// Columns first..last, eight, four and two at a time.
template <int Op>
void accumulate_lines(const double* x, double* out, std::int64_t length, std::int64_t first, std::int64_t last) {
  while (first < last) {
    const double* in[8];
    double* to[8];
    const std::int64_t left = last - first, columns = left > 4 ? 8 : left > 2 ? 4 : left;
    for (std::int64_t k = 0; k < columns; ++k) {
      in[k] = x + (first + std::min(k, left - 1)) * length;
      to[k] = out + (first + std::min(k, left - 1)) * length;
    }
    if (columns == 1) accumulate_line<Op>(in[0], to[0], length);
    else if (columns == 2) accumulate_lanes<Op, 1>(in, to, length);
    else if (columns == 4) accumulate_lanes<Op, 2>(in, to, length);
    else accumulate_lanes<Op, 4>(in, to, length);
    first += columns;
  }
}

}  // namespace detail_array

// None where a sum or a product leaves the range of float64, or adds infinities
// of both signs: numpy gives a warning there.
inline py::object accumulate(const py::array_t<double>& values, int op) {
  using namespace detail_array;
  if (op < 0 || op > 3) throw py::value_error("accumulate: unknown op");
  if (!contiguous(values) || values.ndim() < 1 || values.ndim() > 2)
    throw py::type_error("accumulate: expected a contiguous 1-D or 2-D float64 array");
  const std::int64_t rows = values.shape(0), cols = values.ndim() == 2 ? values.shape(1) : 1;
  const bool by_column = values.ndim() == 1 || (values.flags() & py::array::f_style);
  const double* x = values.data();
  Buffer out = output_buffer(rows * cols, 8);
  auto* o = static_cast<double*>(out.data());
  std::atomic<bool> warned{false};
  {
    py::gil_scoped_release nogil;
    const auto run = [&]<int Op>(std::integral_constant<int, Op>) {
      if constexpr (Op >= 2) {
        if (cols == 1) return accumulate_line_parallel<Op>(x, o, rows);
      }
      // columns together: eight for each thread, or whole rows at a time in cache lines
      const std::int64_t grain = by_column ? std::max<std::int64_t>(8, (1 << 14) / std::max<std::int64_t>(rows, 1)) : 64;
      const std::int64_t threads = std::clamp<std::int64_t>(rows * cols >> 14, 1, turbopan::num_threads());
      turbopan::parallel_for(cols, by_column ? std::min(grain, (cols + threads - 1) / threads) : grain, [&](std::int64_t lo, std::int64_t hi) {
        std::feclearexcept(FE_INVALID | FE_OVERFLOW);
        if (by_column) accumulate_lines<Op>(x, o, rows, lo, hi);
        else accumulate_columns<Op>(x, o, rows, cols, lo, hi);
        if (Op < 2 && std::fetestexcept(FE_INVALID | FE_OVERFLOW)) warned = true;
      });
    };
    switch (op) {
      case 0: run(std::integral_constant<int, 0>{}); break;
      case 1: run(std::integral_constant<int, 1>{}); break;
      case 2: run(std::integral_constant<int, 2>{}); break;
      default: run(std::integral_constant<int, 3>{}); break;
    }
  }
  if (warned) return py::none();
  return like(values, std::move(out));
}

// Values per group that are not NaN, skipping labels < 0: one row of counts
// per row of a 2-D `values`, one row for 1-D. With values None, rows per
// group. Integer and bool values are never missing.
inline py::array group_count(const py::array_t<std::int64_t, py::array::c_style>& labels, std::int64_t ngroups,
                             const py::object& values) {
  const std::int64_t n = labels.size();
  if (labels.ndim() != 1 || ngroups < 0) throw py::value_error("group_count: bad labels");
  int kind = 0;  // 0 never missing, 1 float64, 2 float32
  std::int64_t rows = 1;
  bool two_d = false;
  const char* data = nullptr;
  py::array held;
  if (!values.is_none()) {
    held = py::cast<py::array>(values);
    if (!(held.flags() & py::array::c_style) || held.ndim() < 1 || held.ndim() > 2 ||
        held.shape(held.ndim() - 1) != n)
      throw py::value_error("group_count: values must be C-contiguous with one entry per label");
    two_d = held.ndim() == 2;
    rows = two_d ? held.shape(0) : 1;
    const char k = held.dtype().kind();
    const auto size = held.itemsize();
    if (k == 'f' && size == 8) kind = 1;
    else if (k == 'f' && size == 4) kind = 2;
    else if (k != 'i' && k != 'u' && k != 'b') throw py::type_error("group_count: expected float, int or bool values");
    data = static_cast<const char*>(held.data());
  }
  const std::int64_t need = kind == 0 ? 1 : rows;  // rows actually counted
  Buffer out = output_buffer(rows * ngroups, 8);
  auto* o = static_cast<std::int64_t*>(out.data());
  const std::int64_t* lab = labels.data();
  bool bad = false;
  {
    py::gil_scoped_release nogil;
    const std::int64_t parts =
        std::clamp<std::int64_t>(n / std::max<std::int64_t>(4 * ngroups, 1 << 16), 1, turbopan::num_threads());
    const std::int64_t width = need * ngroups;
    std::vector<std::int64_t> local(static_cast<std::size_t>((parts - 1) * width), 0);
    std::fill(o, o + width, 0);
    std::vector<std::uint8_t> part_bad(static_cast<std::size_t>(parts), 0);
    turbopan::parallel_for(parts, 1, [&](std::int64_t p0, std::int64_t p1) {
      for (std::int64_t p = p0; p < p1; ++p) {
        const std::int64_t lo = n * p / parts, hi = n * (p + 1) / parts;
        std::int64_t* dst = p == 0 ? o : local.data() + (p - 1) * width;
        bool wrong = false;
        for (std::int64_t r = 0; r < need; ++r) {
          std::int64_t* c = dst + r * ngroups;
          if (kind == 0) {
            for (std::int64_t i = lo; i < hi; ++i) {
              const std::int64_t l = lab[i];
              if (l < 0) continue;
              if (l >= ngroups) { wrong = true; continue; }
              ++c[l];
            }
          } else if (kind == 1) {
            const double* x = reinterpret_cast<const double*>(data) + r * n;
            for (std::int64_t i = lo; i < hi; ++i) {
              const std::int64_t l = lab[i];
              if (l < 0) continue;
              if (l >= ngroups) { wrong = true; continue; }
              c[l] += x[i] == x[i] ? 1 : 0;
            }
          } else {
            const float* x = reinterpret_cast<const float*>(data) + r * n;
            for (std::int64_t i = lo; i < hi; ++i) {
              const std::int64_t l = lab[i];
              if (l < 0) continue;
              if (l >= ngroups) { wrong = true; continue; }
              c[l] += x[i] == x[i] ? 1 : 0;
            }
          }
        }
        part_bad[static_cast<std::size_t>(p)] = wrong ? 1 : 0;
      }
    });
    for (auto b : part_bad) bad |= b != 0;
    if (parts > 1) {
      turbopan::parallel_for(width, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
        for (std::int64_t p = 1; p < parts; ++p) {
          const std::int64_t* src = local.data() + (p - 1) * width;
          for (std::int64_t j = lo; j < hi; ++j) o[j] += src[j];
        }
      });
    }
    for (std::int64_t r = need; r < rows; ++r) std::memcpy(o + r * ngroups, o, static_cast<std::size_t>(ngroups) * 8);
  }
  if (bad) throw py::index_error("group_count: label out of range");
  if (two_d) return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {rows, ngroups});
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {ngroups});
}

namespace detail_array {

// out[k] = a[k] - a[k - d] inside lines of `length` elements, NaN where
// k - d leaves the line. Integers subtract with wraparound in their own width.
template <class T, class O>
void diff_lines(const T* a, O* out, std::int64_t size, std::int64_t length, std::int64_t d) {
  const std::int64_t vlo = std::clamp<std::int64_t>(d, 0, length), vhi = std::clamp<std::int64_t>(length + d, 0, length);
  const O nan = std::numeric_limits<O>::quiet_NaN();
  write_items(out, size, [&](std::int64_t lo, std::int64_t m, O* dst) -> std::int64_t {
    const std::int64_t hi = lo + m;
    std::int64_t line = lo / length, j = lo - line * length;
    for (std::int64_t k = lo; k < hi; j = 0) {
      const std::int64_t base = k - j, end = std::min(hi - base, length);  // line positions [j, end)
      const std::int64_t to = base - lo;  // dst[to + j] is out[base + j]
      for (; j < std::min(end, vlo); ++j) dst[to + j] = nan;
      for (; j < std::min(end, vhi); ++j) {
        const std::int64_t at = base + j;
        if constexpr (std::is_floating_point_v<T>) {
          dst[to + j] = a[at] - a[at - d];
        } else {
          using U = std::make_unsigned_t<T>;
          dst[to + j] = static_cast<O>(static_cast<T>(static_cast<U>(a[at]) - static_cast<U>(a[at - d])));
        }
      }
      for (; j < end; ++j) dst[to + j] = nan;
      k = base + end;
    }
    return 0;
  });
}

}  // namespace detail_array

// pandas' algorithms.diff of a plain float64, float32, int64 or int32 array,
// 1-D or C/F-contiguous 2-D: values minus values `periods` earlier along
// `axis`, NaN where there are none. Integers give float64.
inline py::array diff(const py::array& values, std::int64_t periods, int axis) {
  using namespace detail_array;
  const auto nd = values.ndim();
  if (!contiguous(values) || nd < 1 || nd > 2 || axis < 0 || axis >= nd)
    throw py::type_error("diff: expected a contiguous 1-D or 2-D array and a valid axis");
  const char kind = values.dtype().kind();
  const auto item = values.itemsize();
  const std::int64_t size = values.size();
  const bool f_order = nd == 2 && !(values.flags() & py::array::c_style);
  const bool inner = nd == 1 || (axis == (f_order ? 0 : 1));  // the axis runs contiguously
  const std::int64_t along = values.shape(axis);
  const std::int64_t length = inner ? along : size;
  const std::int64_t step = inner ? 1 : (along ? size / along : 0);
  const std::int64_t d = std::clamp<std::int64_t>(periods, -along, along) * step;
  const bool float_out32 = kind == 'f' && item == 4;
  Buffer out = output_buffer(size, float_out32 ? 4 : 8);
  {
    py::gil_scoped_release nogil;
    if (size > 0 && length > 0) {
      if (kind == 'f' && item == 8) diff_lines(static_cast<const double*>(values.data()), static_cast<double*>(out.data()), size, length, d);
      else if (float_out32) diff_lines(static_cast<const float*>(values.data()), static_cast<float*>(out.data()), size, length, d);
      else if (kind == 'i' && item == 8) diff_lines(static_cast<const std::int64_t*>(values.data()), static_cast<double*>(out.data()), size, length, d);
      else if (kind == 'i' && item == 4) diff_lines(static_cast<const std::int32_t*>(values.data()), static_cast<double*>(out.data()), size, length, d);
      else throw py::type_error("diff: expected float64, float32, int64 or int32");
    }
  }
  const py::dtype dtype = float_out32 ? py::dtype::of<float>() : py::dtype::of<double>();
  std::vector<py::ssize_t> shape(values.shape(), values.shape() + nd);
  std::vector<py::ssize_t> strides(static_cast<std::size_t>(nd));
  const py::ssize_t isz = float_out32 ? 4 : 8;
  if (nd == 1) strides[0] = isz;
  else if (f_order) strides = {isz, isz * shape[0]};
  else strides = {isz * shape[1], isz};
  auto* holder = new Buffer(std::move(out));
  py::capsule base = buffer_capsule(holder);
  return py::array(dtype, std::move(shape), std::move(strides), holder->data(), base);
}

namespace detail_array {

template <class F, class I>
bool truncate_into(const F* x, I* out, std::int64_t n) {
  // [-2^(bits-1), 2^(bits-1)): NaN, infinities and values beyond are refused.
  constexpr F kTop = static_cast<F>(std::numeric_limits<I>::max() / 2 + 1) * 2;
  return write_items(out, n, [&](std::int64_t lo, std::int64_t m, I* d) -> std::int64_t {
    bool fits = true;
    const F* s = x + lo;
    for (std::int64_t i = 0; i < m; ++i) {
      const F v = s[i];
      const bool ok = v >= -kTop && v < kTop;
      fits &= ok;
      d[i] = static_cast<I>(ok ? v : F{0});
    }
    return fits ? 0 : 1;
  }) == 0;
}

}  // namespace detail_array

// float64 -> int64 or float32 -> int32 by truncation, as numpy casts; None
// when a value is NaN, infinite or beyond the integer range.
inline py::object float_to_int(const py::array& values) {
  using namespace detail_array;
  if (!contiguous(values) || values.dtype().kind() != 'f' || (values.itemsize() != 8 && values.itemsize() != 4))
    throw py::type_error("float_to_int: expected a contiguous float64 or float32 array");
  const std::int64_t n = values.size();
  const bool wide = values.itemsize() == 8;
  Buffer out = output_buffer(n, wide ? 8 : 4);
  bool ok;
  {
    py::gil_scoped_release nogil;
    ok = wide ? truncate_into(static_cast<const double*>(values.data()), static_cast<std::int64_t*>(out.data()), n)
              : truncate_into(static_cast<const float*>(values.data()), static_cast<std::int32_t*>(out.data()), n);
  }
  if (!ok) return py::none();
  const py::dtype dtype = wide ? py::dtype::of<std::int64_t>() : py::dtype::of<std::int32_t>();
  return like(values, std::move(out), &dtype);
}

// pandas' round_nsint64 by `unit` for floor (op 0), ceil (1) and nearest with
// ties to even (2), keeping NaT (INT64_MIN). None when a value lies within two
// units of the int64 range, where pandas' arithmetic would overflow.
inline py::object round_i64(const py::array& values, std::int64_t unit, int op) {
  using namespace detail_array;
  if (!contiguous(values) || values.dtype().kind() != 'i' || values.itemsize() != 8)
    throw py::type_error("round_i64: expected a contiguous int64 array");
  if (op < 0 || op > 2 || unit <= 0) throw py::value_error("round_i64: bad unit or op");
  if (unit > std::numeric_limits<std::int64_t>::max() / 8) return py::none();
  const std::int64_t n = values.size();
  const auto* x = static_cast<const std::int64_t*>(values.data());
  Buffer out = output_buffer(n, 8);
  auto* o = static_cast<std::int64_t*>(out.data());
  constexpr std::int64_t kNaT = std::numeric_limits<std::int64_t>::min();
  const std::int64_t low = kNaT + 2 * unit, high = std::numeric_limits<std::int64_t>::max() - 2 * unit;
  const std::int64_t half = unit / 2;
  const bool even_unit = unit % 2 == 0;
  std::atomic<bool> bad{false};
  {
    py::gil_scoped_release nogil;
    turbopan::parallel_for(n, kGrainBytes / 8, [&](std::int64_t lo, std::int64_t hi) {
      bool fits = true;
      for (std::int64_t i = lo; i < hi; ++i) {
        const std::int64_t v = x[i];
        if (v == kNaT) {
          o[i] = kNaT;
          continue;
        }
        fits &= v >= low && v <= high;
        std::int64_t q = v / unit, r = v % unit;
        if (r < 0) {
          r += unit;
          --q;
        }
        std::int64_t up;
        if (op == 0) up = 0;
        else if (op == 1) up = r != 0;
        else up = r > half || (r == half && even_unit && (q & 1));
        o[i] = (q + up) * unit;
      }
      if (!fits) bad.store(true, std::memory_order_relaxed);
    });
  }
  if (bad.load()) return py::none();
  return like(values, std::move(out));
}

// Whether a contiguous int64 array holds a negative value.
inline bool has_negative(const py::array_t<std::int64_t, py::array::c_style>& values) {
  const std::int64_t* v = values.data();
  const std::int64_t n = values.size();
  std::atomic<bool> found{false};
  py::gil_scoped_release nogil;
  turbopan::parallel_for(n, detail_array::kGrainBytes / 8, [&](std::int64_t lo, std::int64_t hi) {
    if (found.load(std::memory_order_relaxed)) return;
    std::int64_t low = 0;
    for (std::int64_t i = lo; i < hi; ++i) low = std::min(low, v[i]);
    if (low < 0) found.store(true, std::memory_order_relaxed);
  });
  return found.load();
}

// Whether values[i] is i for every item.
inline bool counts_up(const py::array_t<std::int64_t, py::array::c_style>& values) {
  const std::int64_t* v = values.data();
  const std::int64_t n = values.size();
  std::atomic<bool> found{false};
  py::gil_scoped_release nogil;
  turbopan::parallel_for(n, detail_array::kGrainBytes / 8, [&](std::int64_t lo, std::int64_t hi) {
    constexpr std::int64_t kStep = 4096;
    for (std::int64_t at = lo; at < hi && !found.load(std::memory_order_relaxed); at += kStep) {
      std::int64_t off = 0;
      for (std::int64_t i = at, end = std::min(hi, at + kStep); i < end; ++i) off |= v[i] ^ i;
      if (off) found.store(true, std::memory_order_relaxed);
    }
  });
  return !found.load();
}

inline void bind_array_kernels(py::module_& m) {
  m.def("counts_up", &counts_up, py::arg("values"));
  m.def("has_negative", &has_negative, py::arg("values"));
  m.def("round_i64", &round_i64, py::arg("values"), py::arg("unit"), py::arg("op"));
  m.def("float_to_int", &float_to_int, py::arg("values"));
  m.def("diff", &diff, py::arg("values"), py::arg("periods"), py::arg("axis"));
  m.def("group_count", &group_count, py::arg("labels"), py::arg("ngroups"), py::arg("values") = py::none());
  m.def("accumulate", &accumulate, py::arg("values"), py::arg("op"));
  m.def("shift", &shift, py::arg("values"), py::arg("periods"), py::arg("fill"));
  m.def("fill_nan", &fill_nan, py::arg("values"), py::arg("value"));
  m.def("isna_plain", &isna_plain, py::arg("values"));
  m.def("sqrt_plain", &sqrt_plain, py::arg("values"));
  m.def("select", &select, py::arg("cond"), py::arg("a"), py::arg("b"), py::arg("count") = false);
}

}  // namespace turbopan_py
