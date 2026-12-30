// Bindings for the order-statistic, rolling, rank and calendar kernels.
#pragma once

#include <algorithm>
#include <cmath>

#include "turbopan/parallel.h"
#include "turbopan/two.h"
#include "numpy_kernels.h"

namespace turbopan_py {

inline void require_labels(const Int64Array& labels, std::int64_t n, std::int64_t ngroups, const char* what) {
  if (labels.ndim() != 1 || labels.shape(0) != n || ngroups < 0)
    throw py::value_error(std::string(what) + ": shape mismatch");
  const std::int64_t* p = labels.data();
  bool ok = true;
  for (std::int64_t i = 0; i < n; ++i) ok &= p[i] < ngroups;
  if (!ok) throw py::index_error(std::string(what) + ": label out of range");
}

// values: (columns, rows). Returns (columns, groups).
inline py::array group_median(const Int64Array& labels, const Float64Array& values, std::int64_t ngroups,
                              std::int64_t min_count) {
  if (values.ndim() != 2) throw py::value_error("group_median: expected a 2-D array");
  const std::int64_t cols = values.shape(0), n = values.shape(1);
  require_labels(labels, n, ngroups, "group_median");
  Buffer out = output_buffer(cols * ngroups, 8);
  const std::int64_t* lab = labels.data();
  const double* v = values.data();
  {
    py::gil_scoped_release nogil;
    for (std::int64_t c = 0; c < cols; ++c)
      algo::group_median(lab, v + c * n, n, ngroups, min_count, static_cast<double*>(out.data()) + c * ngroups);
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {cols, ngroups});
}

inline py::array rank(const py::array& values, const std::string& method, bool ascending, bool pct,
                      const py::object& labels, std::int64_t ngroups) {
  const auto kind = key_kind(values, "rank");
  algo::RankTies ties;
  if (method == "average") ties = algo::RankTies::Average;
  else if (method == "min") ties = algo::RankTies::Min;
  else if (method == "max") ties = algo::RankTies::Max;
  else if (method == "first") ties = algo::RankTies::First;
  else if (method == "dense") ties = algo::RankTies::Dense;
  else throw py::value_error("rank: unknown method " + method);
  const std::int64_t n = values.size();
  Int64Array held;
  const std::int64_t* lab = nullptr;
  if (!labels.is_none()) {
    held = py::cast<Int64Array>(labels);
    require_labels(held, n, ngroups, "rank");
    lab = held.data();
  }
  const void* data = values.data();
  Buffer out = output_buffer(n, 8);
  {
    py::gil_scoped_release nogil;
    algo::rank(kind, data, lab, n, ngroups, ties, ascending, pct, static_cast<double*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {n});
}

inline py::tuple join_codes(const Int64Array& left, const Int64Array& right, std::int64_t ngroups, bool keep_left,
                            bool keep_right) {
  require_labels(left, left.size(), ngroups, "join_codes");
  require_labels(right, right.size(), ngroups, "join_codes");
  const std::int64_t *l = left.data(), *r = right.data();
  const std::int64_t nl = left.size(), nr = right.size();
  Buffer li, ri;
  std::int64_t total = 0;
  {
    py::gil_scoped_release nogil;
    total = algo::join_codes(l, nl, r, nr, ngroups, keep_left, keep_right, li, ri);
  }
  return py::make_tuple(buffer_to_numpy(std::move(li), py::dtype::of<std::int64_t>(), {total}),
                        buffer_to_numpy(std::move(ri), py::dtype::of<std::int64_t>(), {total}));
}

// None when the window bounds are not monotonic.
inline algo::Roll roll_op(const std::string& how) {
  if (how == "sum") return algo::Roll::Sum;
  if (how == "mean") return algo::Roll::Mean;
  if (how == "var") return algo::Roll::Var;
  if (how == "min") return algo::Roll::Min;
  if (how == "max") return algo::Roll::Max;
  throw py::value_error("roll: unknown aggregation " + how);
}

inline py::object roll(const std::string& how, const Float64Array& values, const Int64Array& start,
                       const Int64Array& end, std::int64_t min_periods, int ddof) {
  const algo::Roll op = roll_op(how);
  if (values.ndim() != 1 || start.ndim() != 1 || end.ndim() != 1 || start.size() != end.size())
    throw py::value_error("roll: shape mismatch");
  const double* v = values.data();
  const std::int64_t *s = start.data(), *e = end.data();
  const std::int64_t n = values.size(), windows = start.size();
  Buffer out = output_buffer(windows, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::roll(op, v, n, s, e, windows, min_periods, ddof, static_cast<double*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {windows});
}

// f(values, columns, n, out) for a row or a (columns, n) block.
template <class F>
py::array each_column(const Float64Array& values, F&& f) {
  if (values.ndim() != 1 && values.ndim() != 2) throw py::value_error("expected a row or a block of rows");
  const bool block = values.ndim() == 2;
  const std::int64_t columns = block ? values.shape(0) : 1, n = values.shape(block ? 1 : 0);
  Buffer out = output_buffer(columns * n, 8);
  {
    py::gil_scoped_release nogil;
    f(values.data(), columns, n, static_cast<double*>(out.data()));
  }
  if (block) return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {columns, n});
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {n});
}

// Over fixed windows; see algo::roll_fixed. "std" is the root of "var".
inline py::array roll_fixed(const std::string& how, const Float64Array& values, std::int64_t window,
                            std::int64_t start_shift, std::int64_t end_shift, std::int64_t min_periods, int ddof) {
  const bool deviation = how == "std";
  const algo::Roll op = deviation ? algo::Roll::Var : roll_op(how);
  return each_column(values, [=](const double* v, std::int64_t columns, std::int64_t n, double* out) {
    algo::roll_fixed_columns(op, v, columns, n, window, start_shift, end_shift, min_periods, ddof, out);
    if (!deviation) return;
    turbopan::parallel_for(columns * n, 1 << 15, [&](std::int64_t lo, std::int64_t hi) {
      std::int64_t i = lo;
      for (; i + 2 <= hi; i += 2) {
        using turbopan::Two;
        const Two v = turbopan::load_two(out + i, out + i + 1, 0);
        turbopan::store_two(without(v < Two(0.0), root(v)), out + i, out + i + 1, 0);
      }
      for (; i < hi; ++i) out[i] = out[i] < 0 ? 0 : std::sqrt(out[i]);
    });
  });
}

// See algo::bins_of.
inline py::array bins_of(const Float64Array& values, const Float64Array& edges, bool right, bool lowest) {
  if (values.ndim() != 1 || edges.ndim() != 1 || edges.size() < 2 || edges.size() > 129) throw py::value_error("expected up to 128 bins");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 1);
  {
    py::gil_scoped_release nogil;
    algo::bins_of(values.data(), n, edges.data(), edges.size(), right, lowest, static_cast<std::int8_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int8_t>(), {n});
}

// See algo::correlations; values are (rows, columns).
inline py::array correlations(const py::array_t<double>& values, bool cov, std::int64_t min_rows) {
  if (values.ndim() != 2) throw py::value_error("expected a table");
  const std::int64_t n = values.shape(0), k = values.shape(1);
  if (values.strides(0) % 8 || values.strides(1) % 8) throw py::value_error("expected whole steps");
  Buffer out = output_buffer(k * k, 8);
  {
    py::gil_scoped_release nogil;
    algo::correlations(values.data(), values.strides(0) / 8, values.strides(1) / 8, n, k, cov, min_rows, static_cast<double*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {k, k});
}

// See algo::ewm.
inline py::array ewm(const Float64Array& values, double com, std::int64_t min_periods, bool adjust, bool ignore_missing, bool mean) {
  return each_column(values, [=](const double* v, std::int64_t columns, std::int64_t n, double* out) {
    algo::ewm_columns(v, columns, n, com, min_periods, adjust, ignore_missing, mean, out);
  });
}

// Bounds of n fixed-size windows: [i + 1 - window, i + 1) moved by the given
// shifts and clipped to [0, n].
inline py::tuple window_bounds(std::int64_t n, std::int64_t window, std::int64_t start_shift, std::int64_t end_shift) {
  if (n < 0) throw py::value_error("window_bounds: negative length");
  Buffer start = output_buffer(n, 8), end = output_buffer(n, 8);
  auto* s = static_cast<std::int64_t*>(start.data());
  auto* e = static_cast<std::int64_t*>(end.data());
  {
    py::gil_scoped_release nogil;
    turbopan::parallel_for(n, 1 << 15, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) {
        s[i] = std::clamp<std::int64_t>(i + 1 - window + start_shift, 0, n);
        e[i] = std::clamp<std::int64_t>(i + 1 + end_shift, 0, n);
      }
    });
  }
  return py::make_tuple(buffer_to_numpy(std::move(start), py::dtype::of<std::int64_t>(), {n}),
                        buffer_to_numpy(std::move(end), py::dtype::of<std::int64_t>(), {n}));
}

inline py::array isin(const Int64Array& values, const Int64Array& set) {
  if (values.ndim() != 1 || set.ndim() != 1) throw py::value_error("isin: expected 1-D arrays");
  const std::int64_t *v = values.data(), *s = set.data();
  const std::int64_t n = values.size(), m = set.size();
  Buffer out = output_buffer(n, 1);
  {
    py::gil_scoped_release nogil;
    algo::isin(v, n, s, m, static_cast<std::uint8_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<bool>(), {n});
}

// columns: (k, rows). None when a value is not finite.
inline py::object comoments(const Float64Array& columns) {
  if (columns.ndim() != 2 || columns.shape(1) == 0) throw py::value_error("comoments: expected a 2-D array");
  const std::int64_t k = columns.shape(0), n = columns.shape(1);
  std::vector<const double*> cols;
  for (std::int64_t c = 0; c < k; ++c) cols.push_back(columns.data() + c * n);
  Buffer out = output_buffer(k * k, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::comoments(cols.data(), k, n, static_cast<double*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {k, k});
}

inline py::array date_field(const Int64Array& values, int field, std::int64_t ticks_per_second) {
  if (values.ndim() != 1) throw py::value_error("date_field: expected a 1-D array");
  if (field < 0 || field > static_cast<int>(algo::DateField::DaysInMonth) || ticks_per_second <= 0)
    throw py::value_error("date_field: unknown field");
  const std::int64_t* v = values.data();
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 4);
  {
    py::gil_scoped_release nogil;
    algo::date_field(static_cast<algo::DateField>(field), v, n, ticks_per_second,
                     static_cast<std::int32_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int32_t>(), {n});
}

// None when the timestamps are coarser than the periods.
inline py::object period_number(const Int64Array& values, int unit, std::int64_t ticks_per_second) {
  if (values.ndim() != 1) throw py::value_error("period_number: expected a 1-D array");
  if (unit < 0 || unit > static_cast<int>(algo::PeriodUnit::Nano) || ticks_per_second <= 0)
    throw py::value_error("period_number: unknown unit");
  const std::int64_t* v = values.data();
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::period_number(static_cast<algo::PeriodUnit>(unit), v, n, ticks_per_second,
                             static_cast<std::int64_t*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

namespace detail_stats {

// f(typed pointer) for float64 or int64 values.
template <class F>
void with_numbers(const py::array& a, const char* what, F&& f) {
  require_contiguous(a, what);
  if (py::isinstance<py::array_t<double>>(a)) return f(static_cast<const double*>(a.data()));
  if (py::isinstance<py::array_t<std::int64_t>>(a)) return f(static_cast<const std::int64_t*>(a.data()));
  throw py::type_error(std::string(what) + ": expected float64 or int64 values");
}

}  // namespace detail_stats

// The values at ascending places of the sorted column, which holds no NaN.
inline py::array order_statistics(const py::array& values, const std::vector<std::int64_t>& at) {
  const std::int64_t n = values.size();
  if (!std::is_sorted(at.begin(), at.end()) || (!at.empty() && (at.front() < 0 || at.back() >= n)))
    throw py::value_error("order_statistics: places out of order or range");
  Buffer out = output_buffer(static_cast<std::int64_t>(at.size()), 8);
  detail_stats::with_numbers(values, "order_statistics", [&](const auto* v) {
    using T = std::remove_const_t<std::remove_pointer_t<decltype(v)>>;
    py::gil_scoped_release nogil;
    algo::order_statistics(v, n, at, static_cast<T*>(out.data()));
  });
  return buffer_to_numpy(std::move(out), values.dtype(), {static_cast<py::ssize_t>(at.size())});
}

// numpy's searchsorted of values in ascending bounds of the same dtype.
inline py::array place_among(const py::array& values, const py::array& bounds, bool right) {
  if (!values.dtype().equal(bounds.dtype())) throw py::type_error("place_among: dtypes differ");
  require_contiguous(bounds, "place_among");
  const std::int64_t n = values.size(), count = bounds.size();
  Buffer out = output_buffer(n, 8);
  detail_stats::with_numbers(values, "place_among", [&](const auto* v) {
    const auto* b = static_cast<decltype(v)>(bounds.data());
    py::gil_scoped_release nogil;
    algo::place_among(v, n, b, count, right, static_cast<std::int64_t*>(out.data()));
  });
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

// (columns, 5 + shares) numbers for a block of columns, or None; see algo::describe.
inline py::object describe(const py::array& values, const Float64Array& shares) {
  const char kind = values.dtype().kind();
  if (values.ndim() != 2 || shares.ndim() != 1) throw py::value_error("describe: expected a block and a row of shares");
  if ((kind != 'f' && kind != 'i') || values.itemsize() != 8 || !values.dtype().attr("isnative").cast<bool>())
    throw py::type_error("describe: expected float64 or int64");
  const std::int64_t columns = values.shape(0), n = values.shape(1), asked = shares.size(), steps[] = {values.strides(0), values.strides(1)};
  Buffer out = output_buffer(columns * (5 + asked), 8);
  const void* data = values.data();
  const double* q = shares.data();
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::describe(data, kind == 'i', steps[0], steps[1], columns, n, q, asked, static_cast<double*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {columns, 5 + asked});
}

// See algo::column_total: a float, or an int for the sum or an end of whole
// numbers. None when numpy has to do it.
inline py::object column_total(const py::array& values, int how, std::int64_t ddof) {
  const std::int64_t n = values.ndim() == 1 ? values.shape(0) : 0;
  if (n == 0 || n > (1 << 15) || values.strides(0) != values.itemsize()) return py::none();
  const auto dtype = values.dtype();
  double out = 0;
  switch (dtype.num()) {
    case py::detail::npy_api::NPY_INT64_: {
      const auto* v = static_cast<const std::int64_t*>(values.data());
      if (!dtype.attr("isnative").cast<bool>()) return py::none();
      if (how == 0) {
        std::uint64_t sum = 0;
        for (std::int64_t i = 0; i < n; ++i) sum += static_cast<std::uint64_t>(v[i]);
        return py::int_(static_cast<std::int64_t>(sum));
      }
      if (how == 2) return py::int_(*std::min_element(v, v + n));
      if (how == 3) return py::int_(*std::max_element(v, v + n));
      std::vector<double> numbers(static_cast<std::size_t>(n));
      std::uint64_t far = 0;
      for (std::int64_t i = 0; i < n; ++i) {
        far |= static_cast<std::uint64_t>(v[i] < 0 ? ~v[i] : v[i]);
        numbers[static_cast<std::size_t>(i)] = static_cast<double>(v[i]);
      }
      if (far >= static_cast<std::uint64_t>((std::int64_t{1} << 53) / n)) return py::none();  // the sum may round
      if (algo::column_total(numbers.data(), n, how, ddof, &out)) return py::float_(out);
      return py::none();
    }
    case py::detail::npy_api::NPY_DOUBLE_:
      if (!dtype.attr("isnative").cast<bool>() || !algo::column_total(static_cast<const double*>(values.data()), n, how, ddof, &out)) return py::none();
      return py::float_(out);
    default: return py::none();
  }
}

// (groups, n) flags: whether a row is of a group.
inline py::array one_hot(const Int64Array& codes, std::int64_t groups) {
  if (codes.ndim() != 1) throw py::value_error("one_hot: expected a row of codes");
  const std::int64_t n = codes.size();
  require_labels(codes, n, groups, "one_hot");
  Buffer out = output_buffer(n * groups, 1);
  const std::int64_t* c = codes.data();
  {
    py::gil_scoped_release nogil;
    algo::one_hot(c, n, groups, static_cast<std::uint8_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<bool>(), {groups, n});
}

inline void bind_stats_kernels(py::module_& m) {
  m.def("describe", &describe, py::arg("values"), py::arg("shares"));
  m.def("column_total", &column_total, py::arg("values").noconvert(), py::arg("how"), py::arg("ddof") = 1);
  m.def("one_hot", &one_hot, py::arg("codes"), py::arg("groups"));
  m.def("nanmedian", &reduce<algo::nanmedian>, py::arg("values"));
  m.def("nansumsq", &reduce<algo::nansumsq>, py::arg("values"));
  m.def("group_median", &group_median, py::arg("labels"), py::arg("values"), py::arg("ngroups"),
        py::arg("min_count") = 0);
  m.def("rank", &rank, py::arg("values"), py::arg("method"), py::arg("ascending") = true, py::arg("pct") = false,
        py::arg("labels") = py::none(), py::arg("ngroups") = 0);
  m.def("join_codes", &join_codes, py::arg("left"), py::arg("right"), py::arg("ngroups"), py::arg("keep_left"),
        py::arg("keep_right"));
  m.def("roll", &roll, py::arg("how"), py::arg("values"), py::arg("start"), py::arg("end"), py::arg("min_periods"),
        py::arg("ddof") = 1);
  m.def("roll_fixed", &roll_fixed, py::arg("how"), py::arg("values"), py::arg("window"), py::arg("start_shift"),
        py::arg("end_shift"), py::arg("min_periods"), py::arg("ddof") = 1);
  m.def("window_bounds", &window_bounds, py::arg("n"), py::arg("window"), py::arg("start_shift") = 0,
        py::arg("end_shift") = 0);
  m.def("bins_of", &bins_of, py::arg("values"), py::arg("edges"), py::arg("right"), py::arg("lowest"));
  m.def("correlations", &correlations, py::arg("values"), py::arg("cov"), py::arg("min_rows"));
  m.def("ewm", &ewm, py::arg("values"), py::arg("com"), py::arg("min_periods"), py::arg("adjust"), py::arg("ignore_missing"),
        py::arg("mean"));
  m.def("isin", &isin, py::arg("values"), py::arg("set"));
  m.def("comoments", &comoments, py::arg("columns"));
  m.def("date_field", &date_field, py::arg("values"), py::arg("field"), py::arg("ticks_per_second"));
  m.def("order_statistics", &order_statistics, py::arg("values"), py::arg("at"));
  m.def("place_among", &place_among, py::arg("values"), py::arg("bounds"), py::arg("right"));
  m.def("period_number", &period_number, py::arg("values"), py::arg("unit"), py::arg("ticks_per_second"));
}

}  // namespace turbopan_py
