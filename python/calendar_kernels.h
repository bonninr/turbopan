// Bindings for the kernels of dates and periods, of moving medians, of keys
// that are any objects, and of products of matrices.
#pragma once

#include <Python.h>
#include <datetime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "../src/ops/calendar.h"
#include "numpy_kernels.h"
#include "object_kernels.h"

namespace turbopan_py {

inline void same_rows(const Int64Array& a, const Int64Array& b, const char* what) {
  if (a.ndim() != 1 || b.ndim() != 1 || a.size() != b.size()) throw py::value_error(std::string(what) + ": shape mismatch");
}

inline py::object period_field(const Int64Array& periods, int field, bool months) {
  if (periods.ndim() != 1) throw py::value_error("period_field: expected a 1-D array");
  if (field < 0 || field > static_cast<int>(algo::DateField::DaysInMonth)) throw py::value_error("period_field: unknown field");
  const std::int64_t* v = periods.data();
  const std::int64_t n = periods.size();
  Buffer out = output_buffer(n, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::period_field(static_cast<algo::DateField>(field), months, v, n, static_cast<std::int64_t*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

inline py::object date_differences(const Int64Array& a, const Int64Array& b) {
  if (b.size() != 1) same_rows(a, b, "date_differences");
  const std::int64_t *x = a.data(), *y = b.data(), n = a.size();
  Buffer out = output_buffer(n, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::date_differences(x, y, b.size() == 1 ? 0 : 1, n, static_cast<std::int64_t*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

inline py::array whole_units(const Int64Array& values, std::int64_t unit) {
  if (values.ndim() != 1 || unit < 1) throw py::value_error("whole_units: expected a 1-D array and a unit");
  const std::int64_t *v = values.data(), n = values.size();
  Buffer out = output_buffer(n, 8);
  {
    py::gil_scoped_release nogil;
    algo::whole_units(v, n, unit, static_cast<std::int64_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

inline py::object total_seconds(const Int64Array& values, std::int64_t ticks) {
  if (values.ndim() != 1 || ticks < 1) throw py::value_error("total_seconds: expected a 1-D array and a unit");
  const std::int64_t *v = values.data(), n = values.size();
  Buffer out = output_buffer(n, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::total_seconds(v, n, ticks, static_cast<double*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {n});
}

// datetime.date objects of timestamps, one object for the rows of a day that
// lie near each other. `nat` stands for NaT. None beyond the years 1 to 9999.
inline py::object date_objects(const Int64Array& values, std::int64_t ticks_per_day, const py::object& nat) {
  if (values.ndim() != 1 || ticks_per_day < 1) throw py::value_error("date_objects: expected a 1-D array");
  if (!PyDateTimeAPI) PyDateTime_IMPORT;
  if (!PyDateTimeAPI) throw py::error_already_set();
  const std::int64_t* v = values.data();
  const std::int64_t n = values.size();
  NewObjects result({n});
  PyObject** out = result.items();
  struct Known {
    std::int64_t day = std::numeric_limits<std::int64_t>::min();
    py::object date;
  };
  constexpr std::int64_t kKnown = 1 << 12;
  std::vector<Known> known(kKnown);
  std::int64_t first = 0, last = -1;  // the timestamps of the day before: first <= v <= last
  PyObject* date = nullptr;
  for (std::int64_t i = 0; i < n; ++i) {
    PyObject* made = date;
    if (v[i] < first || v[i] > last) {
      if (v[i] == std::numeric_limits<std::int64_t>::min()) {
        made = nat.ptr();
      } else {
        std::int64_t day = v[i] / ticks_per_day;
        if (day * ticks_per_day > v[i]) --day;
        Known& at = known[static_cast<std::size_t>(day & (kKnown - 1))];
        if (at.day != day) {
          PyObject* fresh = nullptr;
          if (day > -719163 && day < 2932897) {
            const auto c = algo::detail::civil(day + algo::detail::kEpoch);
            fresh = PyDate_FromDate(static_cast<int>(c.year), c.month, c.day);
          }
          if (!fresh) {
            if (PyErr_Occurred()) PyErr_Clear();
            for (; i < n; ++i) out[i] = Py_NewRef(Py_None);
            (void)result.finish();
            return py::none();
          }
          at.day = day;
          at.date = py::reinterpret_steal<py::object>(fresh);
        }
        made = date = at.date.ptr();
        first = day * ticks_per_day;
        last = first + (ticks_per_day - 1);
      }
    }
    out[i] = Py_NewRef(made);
  }
  return result.finish();
}

// (number of the distinct object at each row, the first row of each), or None
// with more than `most` of them. Objects are told apart by where they lie:
// equal ones may have several numbers.
inline py::object distinct_objects(const py::array& values, std::int64_t most) {
  const void* const* data = object_data(values, "distinct_objects");
  const std::int64_t n = values.size();
  std::size_t size = 64;
  while (size < static_cast<std::size_t>(2 * most)) size *= 2;
  std::vector<const void*> keys(size, nullptr);
  std::vector<std::int64_t> numbers(size), first;
  Buffer codes = output_buffer(n, 8);
  auto* out = static_cast<std::int64_t*>(codes.data());
  const void* last = nullptr;
  std::int64_t number = -1;
  for (std::int64_t i = 0; i < n; ++i) {
    if (data[i] != last || !last) {
      if (!data[i]) return py::none();
      last = data[i];
      const auto bits = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(last)) * 0x9E3779B97F4A7C15u;
      std::size_t at = static_cast<std::size_t>(bits >> 20) & (size - 1);
      while (keys[at] && keys[at] != last) at = (at + 1) & (size - 1);
      if (!keys[at]) {
        if (static_cast<std::int64_t>(first.size()) == most) return py::none();
        keys[at] = last;
        numbers[at] = static_cast<std::int64_t>(first.size());
        first.push_back(i);
      }
      number = numbers[at];
    }
    out[i] = number;
  }
  Buffer rows = output_buffer(static_cast<std::int64_t>(first.size()), 8);
  std::copy(first.begin(), first.end(), static_cast<std::int64_t*>(rows.data()));
  return py::make_tuple(buffer_to_numpy(std::move(codes), py::dtype::of<std::int64_t>(), {n}),
                        buffer_to_numpy(std::move(rows), py::dtype::of<std::int64_t>(), {static_cast<py::ssize_t>(first.size())}));
}

inline py::object roll_median(const Float64Array& values, const Int64Array& start, const Int64Array& end, std::int64_t least) {
  same_rows(start, end, "roll_median");
  if (values.ndim() != 1) throw py::value_error("roll_median: expected a 1-D array");
  const double* v = values.data();
  const std::int64_t *a = start.data(), *b = end.data(), n = values.size(), windows = start.size();
  Buffer out = output_buffer(windows, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::roll_median(v, n, a, b, windows, least, static_cast<double*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<double>(), {windows});
}

// The results of runs.cpp, or None where it leaves them to the general way.
inline py::object group_runs(const std::string& how, const Int64Array& ids, const py::array& values, std::int64_t groups) {
  static const std::vector<std::string> hows = {"sum", "mean", "min", "max"};
  const auto found = std::find(hows.begin(), hows.end(), how);
  const bool is_float = py::isinstance<py::array_t<double>>(values);
  if (found == hows.end() || (!is_float && !py::isinstance<py::array_t<std::int64_t>>(values)))
    throw py::type_error("group_runs: expected float64 or int64 and a function it knows");
  require_contiguous(values, "group_runs");
  const std::int64_t n = ids.size(), cols = values.ndim() == 2 ? values.shape(0) : -1;
  if (cols < 0 || values.shape(1) != n || groups < 0) throw py::value_error("group_runs: shape mismatch");
  Buffer out = output_buffer(cols * groups, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::group_runs(static_cast<algo::Runs>(found - hows.begin()), ids.data(), values.data(), is_float, cols, n, groups, out.data());
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), is_float || how == "mean" ? py::dtype::of<double>() : py::dtype::of<std::int64_t>(), {cols, groups});
}

// `values` of 8 bytes moved on by `by` rows inside each group; `missing` holds the bits for the others.
inline py::object shift_runs(const Int64Array& ids, const Int64Array& values, std::int64_t by, bool to_float, std::uint64_t missing) {
  same_rows(ids, values, "shift_runs");
  const std::int64_t n = ids.size();
  Buffer out = output_buffer(n, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::shift_runs(ids.data(), n, by, reinterpret_cast<const std::uint64_t*>(values.data()), to_float, missing,
                          static_cast<std::uint64_t*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

inline py::object cumsum_runs(const Int64Array& ids, const py::array& values, std::int64_t groups) {
  const bool is_float = py::isinstance<py::array_t<double>>(values);
  if (!is_float && !py::isinstance<py::array_t<std::int64_t>>(values)) throw py::type_error("cumsum_runs: expected float64 or int64");
  require_contiguous(values, "cumsum_runs");
  const std::int64_t n = ids.size();
  if (values.ndim() != 1 || values.size() != n) throw py::value_error("cumsum_runs: shape mismatch");
  Buffer out = output_buffer(n, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::cumsum_runs(ids.data(), n, groups, values.data(), is_float, out.data());
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), is_float ? py::dtype::of<double>() : py::dtype::of<std::int64_t>(), {n});
}

inline bool never_falls(const Int64Array& ids) {
  py::gil_scoped_release nogil;
  return algo::never_falls(ids.data(), ids.size());
}

inline algo::Matrix matrix_of(const py::array& a) {
  if (a.ndim() != 2 || !a.dtype().equal(py::dtype::of<std::int64_t>()) || a.strides(0) % 8 || a.strides(1) % 8)
    throw py::type_error("product: expected matrices of int64");
  return {static_cast<const std::int64_t*>(a.data()), a.strides(0) / 8, a.strides(1) / 8};
}

inline py::object product(const py::array& a, const py::array& b) {
  const algo::Matrix x = matrix_of(a), y = matrix_of(b);
  if (a.shape(1) != b.shape(0)) throw py::value_error("product: shape mismatch");
  const std::int64_t m = a.shape(0), k = a.shape(1), n = b.shape(1);
  if (!m || !k || !n) return py::none();
  Buffer out = output_buffer(m * n, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::product(x, y, m, k, n, static_cast<std::int64_t*>(out.data()));
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {m, n});
}

inline void bind_calendar_kernels(py::module_& m) {
  m.def("period_field", &period_field, py::arg("periods"), py::arg("field"), py::arg("months"));
  m.def("date_differences", &date_differences, py::arg("a"), py::arg("b"));
  m.def("whole_units", &whole_units, py::arg("values"), py::arg("unit"));
  m.def("total_seconds", &total_seconds, py::arg("values"), py::arg("ticks"));
  m.def("date_objects", &date_objects, py::arg("values"), py::arg("ticks_per_day"), py::arg("nat"));
  m.def("distinct_objects", &distinct_objects, py::arg("values"), py::arg("most"));
  m.def("roll_median", &roll_median, py::arg("values"), py::arg("start"), py::arg("end"), py::arg("least"));
  m.def("group_runs", &group_runs, py::arg("how"), py::arg("ids"), py::arg("values"), py::arg("groups"));
  m.def("shift_runs", &shift_runs, py::arg("ids"), py::arg("values"), py::arg("by"), py::arg("to_float"), py::arg("missing"));
  m.def("cumsum_runs", &cumsum_runs, py::arg("ids"), py::arg("values"), py::arg("groups"));
  m.def("never_falls", &never_falls, py::arg("ids"));
  m.def("product", &product, py::arg("a"), py::arg("b"));
}

}  // namespace turbopan_py
