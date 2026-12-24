// Bindings for the algo.h kernels over numpy memory (turbopan._core.kernels).
// Inputs are read in place; outputs are numpy arrays that own a Buffer. The GIL
// is released while a kernel runs.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "buffer_capsule.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "turbopan/algo.h"
#include "turbopan/parallel.h"
#include "turbopan/simd.h"

namespace turbopan_py {

namespace py = pybind11;
namespace algo = turbopan::algo;
using turbopan::Buffer;
using Int64Array = py::array_t<std::int64_t, py::array::c_style>;
using Float64Array = py::array_t<double, py::array::c_style>;

inline py::array buffer_to_numpy(Buffer&& buf, const py::dtype& dt, std::vector<py::ssize_t> shape) {
  auto* holder = new Buffer(std::move(buf));
  py::capsule base = buffer_capsule(holder);
  return py::array(dt, std::move(shape), holder->data(), base);
}

inline Buffer output_buffer(std::int64_t count, std::size_t item) {
  return Buffer(static_cast<std::size_t>(count) * item);
}

inline void require_contiguous(const py::array& a, const char* what) {
  if (!(a.flags() & py::array::c_style)) throw py::value_error(std::string(what) + ": array must be C-contiguous");
}

inline algo::KeyKind key_kind(const py::array& a, const char* what) {
  require_contiguous(a, what);
  if (a.ndim() == 1 && a.itemsize() == 8) {
    switch (a.dtype().kind()) {
      case 'f': return algo::KeyKind::F64;
      case 'i': return algo::KeyKind::I64;
      case 'M':
      case 'm': return algo::KeyKind::DateTime;
      default: break;
    }
  }
  throw py::type_error(std::string(what) + ": expected 1-D float64, int64, datetime64 or timedelta64");
}

inline py::array argsort(const py::array& values, bool ascending, bool na_last) {
  const auto kind = key_kind(values, "argsort");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 8);
  {
    py::gil_scoped_release nogil;
    algo::argsort(kind, values.data(), n, ascending, na_last, static_cast<std::int64_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

// (distinct values, counts, number of missing values), by first appearance
// (order 0) or by count, descending (1) or ascending (2) with stable ties.
inline py::tuple value_counts(const py::array& values, int order) {
  const auto kind = key_kind(values, "value_counts");
  if (order < 0 || order > 2) throw py::value_error("value_counts: unknown order");
  const std::int64_t n = values.size();
  Buffer uniques, counts;
  std::int64_t groups = 0, missing = 0;
  {
    py::gil_scoped_release nogil;
    groups = algo::value_counts(kind, values.data(), n, static_cast<algo::CountOrder>(order), uniques, counts, missing);
  }
  return py::make_tuple(buffer_to_numpy(std::move(uniques), values.dtype(), {groups}),
                        buffer_to_numpy(std::move(counts), py::dtype::of<std::int64_t>(), {groups}), missing);
}

// Stable order by several keys of what argsort takes, the first one the most
// significant.
inline py::array argsort_keys(const std::vector<py::array>& keys, const std::vector<bool>& ascending, bool na_last) {
  if (keys.empty() || keys.size() != ascending.size()) throw py::value_error("argsort_keys: one order per key");
  std::vector<algo::SortKey> specs;
  const std::int64_t n = keys[0].size();
  for (std::size_t k = 0; k < keys.size(); ++k) {
    if (keys[k].size() != n) throw py::value_error("argsort_keys: lengths differ");
    specs.push_back(algo::SortKey{key_kind(keys[k], "argsort_keys"), keys[k].data(), ascending[k]});
  }
  Buffer out = output_buffer(n, 8);
  {
    py::gil_scoped_release nogil;
    algo::argsort_keys(specs.data(), static_cast<int>(specs.size()), n, na_last, static_cast<std::int64_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

// (argsort, values in that order) for what argsort takes.
inline py::tuple argsort_values(const py::array& values, bool ascending, bool na_last) {
  const auto kind = key_kind(values, "argsort_values");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 8), sorted = output_buffer(n, 8);
  {
    py::gil_scoped_release nogil;
    algo::argsort(kind, values.data(), n, ascending, na_last, static_cast<std::int64_t*>(out.data()), sorted.data());
  }
  return py::make_tuple(buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n}),
                        buffer_to_numpy(std::move(sorted), values.dtype(), {n}));
}

inline py::tuple factorize(const py::array& values, bool sort) {
  const auto kind = key_kind(values, "factorize");
  const std::int64_t n = values.size();
  Buffer codes = output_buffer(n, 8), uniques;
  std::int64_t groups = 0;
  {
    py::gil_scoped_release nogil;
    groups = algo::factorize(kind, values.data(), n, sort, static_cast<std::int64_t*>(codes.data()), uniques);
  }
  return py::make_tuple(buffer_to_numpy(std::move(codes), py::dtype::of<std::int64_t>(), {n}),
                        buffer_to_numpy(std::move(uniques), values.dtype(), {groups}));
}

inline std::int64_t dense_labels(const Int64Array& values, const py::object& other) {
  if (values.ndim() != 1) throw py::value_error("dense_labels: expected a 1-D array");
  const std::int64_t* second = nullptr;
  std::int64_t n_second = 0;
  Int64Array held;
  if (!other.is_none()) {
    held = py::cast<Int64Array>(other);
    if (held.ndim() != 1) throw py::value_error("dense_labels: expected a 1-D array");
    second = held.data();
    n_second = held.size();
  }
  const std::int64_t* first = values.data();
  const std::int64_t n = values.size();
  py::gil_scoped_release nogil;
  return algo::dense_labels(first, n, second, n_second);
}

// One 8-byte column out of two sources: row k is left[li[k]] where li[k] >= 0,
// else right[ri[k]], else zero. None when an index is out of range.
inline py::object take_either(const py::array& left, const Int64Array& li, const py::array& right,
                              const Int64Array& ri) {
  require_contiguous(left, "take_either");
  require_contiguous(right, "take_either");
  if (left.ndim() != 1 || right.ndim() != 1 || li.ndim() != 1 || ri.ndim() != 1 || li.size() != ri.size())
    throw py::value_error("take_either: shape mismatch");
  if (left.itemsize() != 8 || !left.dtype().equal(right.dtype()) || left.dtype().kind() == 'O')
    throw py::type_error("take_either: expected two arrays of one 8-byte dtype");
  const void *l = left.data(), *r = right.data();
  const std::int64_t *a = li.data(), *b = ri.data();
  const std::int64_t nl = left.size(), nr = right.size(), n = li.size();
  Buffer out = output_buffer(n, 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::take_either(l, nl, a, r, nr, b, n, out.data());
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), left.dtype(), {n});
}

inline algo::Agg agg_from_name(const std::string& how) {
  if (how == "sum") return algo::Agg::Sum;
  if (how == "mean") return algo::Agg::Mean;
  if (how == "min") return algo::Agg::Min;
  if (how == "max") return algo::Agg::Max;
  if (how == "var") return algo::Agg::Var;
  if (how == "std") return algo::Agg::Std;
  if (how == "first") return algo::Agg::First;
  if (how == "last") return algo::Agg::Last;
  throw py::value_error("group_agg: unknown aggregation " + how);
}

// values: (columns, rows). Returns (result, counts), both (columns, groups).
inline py::tuple group_agg(const std::string& how, const Int64Array& labels, const py::array& values,
                           std::int64_t ngroups, std::int64_t min_count, int ddof) {
  require_contiguous(values, "group_agg");
  const bool is_float = py::isinstance<py::array_t<double>>(values);
  if (!is_float && !py::isinstance<py::array_t<std::int64_t>>(values))
    throw py::type_error("group_agg: expected float64 or int64 values");
  if (values.ndim() != 2 || labels.ndim() != 1 || values.shape(1) != labels.shape(0) || ngroups < 0)
    throw py::value_error("group_agg: shape mismatch");
  const auto op = agg_from_name(how);
  const std::int64_t cols = values.shape(0), n = values.shape(1);
  const bool int_out = !is_float && op != algo::Agg::Mean && op != algo::Agg::Var && op != algo::Agg::Std;
  Buffer out = output_buffer(cols * ngroups, 8), counts = output_buffer(cols * ngroups, 8);
  const std::int64_t* lab = labels.data();
  const void* src = values.data();
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::group_agg(op, lab, n, ngroups, src, is_float, cols, min_count, ddof, out.data(),
                         static_cast<std::int64_t*>(counts.data()));
  }
  if (!ok) throw py::index_error("group_agg: label out of range");
  const py::dtype out_dtype = int_out ? py::dtype::of<std::int64_t>() : py::dtype::of<double>();
  return py::make_tuple(buffer_to_numpy(std::move(out), out_dtype, {cols, ngroups}),
                        buffer_to_numpy(std::move(counts), py::dtype::of<std::int64_t>(), {cols, ngroups}));
}

inline py::tuple join(const py::array& left, const py::array& right, bool left_outer) {
  const auto kind = key_kind(left, "join");
  if (kind != key_kind(right, "join")) throw py::type_error("join: key dtypes differ");
  if (left.size() == 0 || right.size() == 0) throw py::value_error("join: empty side");
  Buffer li, ri;
  std::int64_t total = 0;
  {
    py::gil_scoped_release nogil;
    total = algo::join(kind, left.data(), left.size(), right.data(), right.size(), left_outer, li, ri);
  }
  return py::make_tuple(buffer_to_numpy(std::move(li), py::dtype::of<std::int64_t>(), {total}),
                        buffer_to_numpy(std::move(ri), py::dtype::of<std::int64_t>(), {total}));
}

// Takes along the last axis of a 1-D or 2-D array. `fill` is a 0-d array of
// the same dtype, or None when -1 is not allowed. Returns (status, result):
// 0 ok, 1 some -1 were filled, 2 an index was out of bounds.
inline py::tuple take(const py::array& src, const Int64Array& idx, const py::object& fill) {
  require_contiguous(src, "take");
  if (src.ndim() < 1 || src.ndim() > 2 || idx.ndim() != 1) throw py::value_error("take: unsupported shape");
  const auto item = static_cast<std::size_t>(src.itemsize());
  if (src.dtype().kind() == 'O' || (item != 1 && item != 2 && item != 4 && item != 8))
    throw py::type_error("take: unsupported dtype");
  const bool allow_fill = !fill.is_none();
  std::uint64_t fill_bits = 0;
  if (allow_fill) {
    const auto f = py::cast<py::array>(fill);
    if (!f.dtype().equal(src.dtype()) || f.size() != 1) throw py::type_error("take: fill dtype differs");
    std::memcpy(&fill_bits, f.data(), item);
  }
  const std::int64_t rows = src.ndim() == 2 ? src.shape(0) : 1;
  const std::int64_t n_src = src.shape(src.ndim() - 1), n = idx.size();
  const void* data = src.data();
  const std::int64_t* index = idx.data();
  Buffer out = output_buffer(rows * n, item);
  auto status = algo::TakeStatus::Ok;
  {
    py::gil_scoped_release nogil;
    status = algo::take(data, item, rows, n_src, index, n, allow_fill, &fill_bits, out.data());
  }
  std::vector<py::ssize_t> shape;
  if (src.ndim() == 2) shape.push_back(rows);
  shape.push_back(n);
  return py::make_tuple(static_cast<int>(status), buffer_to_numpy(std::move(out), src.dtype(), shape));
}

// Takes along the last axis of several arrays that share it, 1-D or 2-D and
// C-contiguous. An index of -1 gives the array's item in `fills`, a 0-d array
// of its dtype. Without one, 8-byte integers become float64 with NaN there,
// and other arrays None. Returns (status, results): 0 ok, 1 some index was -1,
// 2 an index was out of range.
inline py::tuple take_frame(const std::vector<py::array>& arrays, const py::list& fills, const Int64Array& idx) {
  if (idx.ndim() != 1 || arrays.size() != fills.size()) throw py::value_error("take_frame: shape mismatch");
  const std::int64_t n = idx.size();
  std::int64_t n_src = -1;
  std::vector<algo::TakeColumn> columns;
  std::vector<Buffer> outs;
  std::vector<bool> fillable;
  for (std::size_t a = 0; a < arrays.size(); ++a) {
    const py::array& src = arrays[a];
    require_contiguous(src, "take_frame");
    const auto item = static_cast<std::size_t>(src.itemsize());
    const char kind = src.dtype().kind();
    if (src.ndim() < 1 || src.ndim() > 2 || kind == 'O' || (item != 1 && item != 2 && item != 4 && item != 8))
      throw py::type_error("take_frame: unsupported array");
    if (n_src >= 0 && src.shape(src.ndim() - 1) != n_src) throw py::value_error("take_frame: lengths differ");
    n_src = src.shape(src.ndim() - 1);
    const py::object fill = fills[a];
    const char promote = fill.is_none() && item == 8 && (kind == 'i' || kind == 'u') ? kind : '\0';
    std::uint64_t bits = 0;
    if (!fill.is_none()) {
      const auto f = py::cast<py::array>(fill);
      if (!f.dtype().equal(src.dtype()) || f.size() != 1) throw py::type_error("take_frame: fill dtype differs");
      std::memcpy(&bits, f.data(), item);
    }
    fillable.push_back(!fill.is_none() || promote != '\0');
    const std::int64_t rows = src.ndim() == 2 ? src.shape(0) : 1;
    outs.push_back(output_buffer(rows * n, item));
    for (std::int64_t r = 0; r < rows; ++r) {
      columns.push_back(algo::TakeColumn{
          static_cast<const std::byte*>(src.data()) + static_cast<std::size_t>(r * n_src) * item,
          static_cast<std::byte*>(outs.back().data()) + static_cast<std::size_t>(r * n) * item, item, bits, promote});
    }
  }
  const std::int64_t* index = idx.data();
  auto status = algo::TakeStatus::Ok;
  {
    py::gil_scoped_release nogil;
    status = algo::take_columns(columns.data(), static_cast<std::int64_t>(columns.size()), std::max<std::int64_t>(n_src, 0),
                                index, n, true);
  }
  py::list results;
  for (std::size_t a = 0; status != algo::TakeStatus::OutOfBounds && a < arrays.size(); ++a) {
    const py::array& src = arrays[a];
    const bool missing = status == algo::TakeStatus::Missing;
    if (missing && !fillable[a]) {
      results.append(py::none());
      continue;
    }
    std::vector<py::ssize_t> shape;
    if (src.ndim() == 2) shape.push_back(src.shape(0));
    shape.push_back(n);
    const bool promoted = missing && py::object(fills[a]).is_none();
    results.append(buffer_to_numpy(std::move(outs[a]), promoted ? py::dtype::of<double>() : src.dtype(), shape));
  }
  return py::make_tuple(static_cast<int>(status), results);
}

// Takes whole rows of a 2-D array; every index must be in range.
inline py::tuple take_rows(const py::array& src, const Int64Array& idx) {
  require_contiguous(src, "take_rows");
  if (src.ndim() != 2 || idx.ndim() != 1 || src.dtype().kind() == 'O')
    throw py::type_error("take_rows: unsupported array");
  const auto record = static_cast<std::size_t>(src.itemsize() * src.shape(1));
  const std::int64_t n_src = src.shape(0), n = idx.size();
  const void* data = src.data();
  const std::int64_t* index = idx.data();
  Buffer out = output_buffer(n, record);
  auto status = algo::TakeStatus::Ok;
  {
    py::gil_scoped_release nogil;
    status = algo::take_records(data, record, n_src, index, n, out.data());
  }
  return py::make_tuple(static_cast<int>(status),
                        buffer_to_numpy(std::move(out), src.dtype(), {n, src.shape(1)}));
}

inline const std::uint8_t* mask_data(const py::array& mask) {
  require_contiguous(mask, "mask");
  if (mask.ndim() != 1 || mask.dtype().kind() != 'b') throw py::type_error("mask: expected a 1-D bool array");
  return static_cast<const std::uint8_t*>(mask.data());
}

inline py::array nonzero(const py::array& mask) {
  const std::uint8_t* m = mask_data(mask);
  const std::int64_t n = mask.size();
  Buffer out;
  std::int64_t total = 0;
  {
    py::gil_scoped_release nogil;
    total = algo::nonzero(m, n, out);
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {total});
}

inline py::array within(const py::array& values, const py::array& bound, bool above) {
  require_contiguous(values, "within");
  const char kind = values.dtype().kind();
  if (values.ndim() != 1 || values.itemsize() != 8 || (kind != 'f' && kind != 'i') || bound.size() != 1 ||
      !bound.dtype().equal(values.dtype()))
    throw py::type_error("within: expected 1-D float64 or int64 values and a bound of that dtype");
  std::vector<std::int64_t> found;
  {
    py::gil_scoped_release nogil;
    found = algo::within(values.data(), kind == 'i', values.size(), bound.data(), above);
  }
  return py::array_t<std::int64_t>(static_cast<py::ssize_t>(found.size()), found.data());
}

// Keeps the masked positions along the last axis of a 1-D or 2-D array.
inline py::array filter(const py::array& values, const py::array& mask) {
  const std::uint8_t* m = mask_data(mask);
  require_contiguous(values, "filter");
  if (values.ndim() < 1 || values.ndim() > 2 || values.itemsize() != 8 || values.dtype().kind() == 'O')
    throw py::type_error("filter: expected a 1-D or 2-D array of 8-byte values");
  const std::int64_t rows = values.ndim() == 2 ? values.shape(0) : 1, n = values.shape(values.ndim() - 1);
  if (n != mask.size()) throw py::value_error("filter: length mismatch");
  const void* data = values.data();
  Buffer out;
  std::int64_t total = 0;
  {
    py::gil_scoped_release nogil;
    total = algo::filter8(data, m, rows, n, out);
  }
  std::vector<py::ssize_t> shape;
  if (values.ndim() == 2) shape.push_back(rows);
  shape.push_back(total);
  return buffer_to_numpy(std::move(out), values.dtype(), shape);
}

// Returns (value, count of non-NaN elements).
template <algo::Reduced (*Fn)(const double*, std::int64_t)>
py::tuple reduce(const Float64Array& values) {
  const double* data = values.data();
  const std::int64_t n = values.size();
  algo::Reduced r;
  {
    py::gil_scoped_release nogil;
    r = Fn(data, n);
  }
  return py::make_tuple(r.value, r.count);
}

// Wrapping sum (0), min (1) or max (2) of a non-empty int64 array.
inline std::int64_t int_reduce(const Int64Array& values, int op) {
  if (values.size() == 0) throw py::value_error("int_reduce: empty input");
  if (op < 0 || op > 2) throw py::value_error("int_reduce: unknown op");
  const std::int64_t* data = values.data();
  const std::int64_t n = values.size();
  py::gil_scoped_release nogil;
  return algo::int_reduce(static_cast<algo::IntReduce>(op), data, n);
}

// a <op> b on flat float64 or int64 memory; a 0-d operand is broadcast.
// Returns None when there is no kernel.
inline py::object elementwise(int op, const py::array& a, const py::array& b) {
  require_contiguous(a, "elementwise");
  require_contiguous(b, "elementwise");
  if (op < 0 || op >= turbopan::simd::kOps) throw py::value_error("elementwise: unknown op");
  const bool sa = a.ndim() == 0, sb = b.ndim() == 0;
  if (!sa && !sb && a.size() != b.size()) throw py::value_error("elementwise: length mismatch");
  bool integer;
  if (py::isinstance<py::array_t<double>>(a) && py::isinstance<py::array_t<double>>(b)) integer = false;
  else if (py::isinstance<py::array_t<std::int64_t>>(a) && py::isinstance<py::array_t<std::int64_t>>(b)) integer = true;
  else return py::none();
  const bool cmp = turbopan::simd::compares(op);
  const std::int64_t n = sa ? b.size() : a.size();
  const void *pa = a.data(), *pb = b.data();
  Buffer out = output_buffer(n, cmp ? 1 : 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::elementwise(op, integer, pa, sa, pb, sb, n, out.data());
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), cmp ? py::dtype::of<bool>() : a.dtype(), {n});
}

// (columns, rows per column or None, scalars, steps): see algo::Expression.
using ExpressionArgs = std::tuple<std::vector<py::array>, std::vector<std::optional<Int64Array>>, std::vector<double>,
                                  std::vector<std::tuple<int, int, int>>>;

// The arrays stay referenced by `args`, which the caller keeps.
inline std::optional<algo::Expression> expression(const ExpressionArgs& args, const std::optional<py::array>& mask) {
  const auto& [columns, rows, scalars, steps] = args;
  algo::Expression e;
  if (columns.empty() || rows.size() != columns.size()) throw py::value_error("expression: no columns");
  e.n = rows[0] ? rows[0]->size() : columns[0].size();
  for (std::size_t i = 0; i < columns.size(); ++i) {
    const py::array& c = columns[i];
    require_contiguous(c, "expression");
    if ((rows[i] ? rows[i]->size() : c.size()) != e.n) throw py::value_error("expression: length mismatch");
    const bool integer = py::isinstance<py::array_t<std::int64_t>>(c);
    if (!integer && !py::isinstance<py::array_t<double>>(c)) return std::nullopt;
    e.columns.push_back({c.data(), integer, rows[i] ? rows[i]->data() : nullptr});
  }
  if (mask) {
    require_contiguous(*mask, "expression");
    if (mask->itemsize() != 1 || mask->size() != e.n) throw py::value_error("expression: bad mask");
    e.mask = static_cast<const std::uint8_t*>(mask->data());
  }
  e.scalars = scalars;
  for (const auto& [op, a, b] : steps) e.steps.push_back({op, a, b});
  return e;
}

// The column an expression gives, or None when there is no kernel.
inline py::object evaluate(const ExpressionArgs& args) {
  const auto e = expression(args, std::nullopt);
  if (!e || e->steps.empty()) return py::none();
  const bool cmp = turbopan::simd::compares(e->steps.back().op);
  Buffer out = output_buffer(e->n, cmp ? 1 : 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::evaluate(*e, out.data());
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), cmp ? py::dtype::of<bool>() : py::dtype::of<double>(), {e->n});
}

// (value, valid count) of "sum", "min" or "max" over the rows of the mask, or
// None. The value is an int for a lone int64 column.
inline py::object scan(const std::string& how, const ExpressionArgs& args, const std::optional<py::array>& mask) {
  const auto e = expression(args, mask);
  if (!e) return py::none();
  const algo::Agg op = agg_from_name(how);
  bool ok = false;
  if (e->steps.empty() && e->columns[0].integer) {
    std::int64_t value = 0, count = 0;
    {
      py::gil_scoped_release nogil;
      ok = algo::scan_int(*e, op, value, count);
    }
    return ok ? py::object(py::make_tuple(value, count)) : py::none();
  }
  algo::Reduced r;
  {
    py::gil_scoped_release nogil;
    ok = algo::scan(*e, op, r);
  }
  return ok ? py::object(py::make_tuple(r.value, r.count)) : py::none();
}

// (keys, a column per expression) of a grouped scan, or None.
inline py::object group_scan(const std::string& how, const Int64Array& keys, const std::optional<Int64Array>& key_rows,
                             const std::optional<py::array>& mask, const std::vector<ExpressionArgs>& values) {
  const std::int64_t n = key_rows ? key_rows->size() : keys.size();
  std::vector<algo::Expression> expressions;
  for (const auto& v : values) {
    auto e = expression(v, mask);
    if (!e) return py::none();
    if (e->n != n) throw py::value_error("group_scan: length mismatch");
    expressions.push_back(std::move(*e));
  }
  const algo::Agg op = agg_from_name(how);
  Buffer groups;
  std::vector<Buffer> out;
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::group_scan(op, keys.data(), key_rows ? key_rows->data() : nullptr,
                          mask ? static_cast<const std::uint8_t*>(mask->data()) : nullptr, n, expressions, groups, out);
  }
  if (!ok) return py::none();
  const auto count = static_cast<std::int64_t>(groups.size() / 8);
  py::list columns;
  for (std::size_t c = 0; c < out.size(); ++c) {
    const auto& e = expressions[c];
    const bool ints = e.steps.empty() && e.columns[0].integer && op != algo::Agg::Mean;
    columns.append(buffer_to_numpy(std::move(out[c]), ints ? py::dtype::of<std::int64_t>() : py::dtype::of<double>(), {count}));
  }
  return py::make_tuple(buffer_to_numpy(std::move(groups), py::dtype::of<std::int64_t>(), {count}), columns);
}

inline void bind_numpy_kernels(py::module_& m) {
  m.def("evaluate", &evaluate, py::arg("expression"));
  m.def("scan", &scan, py::arg("how"), py::arg("expression"), py::arg("mask") = py::none());
  m.def("group_scan", &group_scan, py::arg("how"), py::arg("keys"), py::arg("key_rows"), py::arg("mask"),
        py::arg("values"));
  m.def("argsort", &argsort, py::arg("values"), py::arg("ascending") = true, py::arg("na_last") = true);
  m.def("argsort_keys", &argsort_keys, py::arg("keys"), py::arg("ascending"), py::arg("na_last"));
  m.def("value_counts", &value_counts, py::arg("values"), py::arg("order"));
  m.def("argsort_values", &argsort_values, py::arg("values"), py::arg("ascending") = true, py::arg("na_last") = true);
  m.def("factorize", &factorize, py::arg("values"), py::arg("sort") = false);
  m.def("dense_labels", &dense_labels, py::arg("values"), py::arg("other") = py::none());
  m.def("take_either", &take_either, py::arg("left"), py::arg("left_rows"), py::arg("right"), py::arg("right_rows"));
  m.def("group_agg", &group_agg, py::arg("how"), py::arg("labels"), py::arg("values"), py::arg("ngroups"),
        py::arg("min_count") = 0, py::arg("ddof") = 1);
  m.def("join", &join, py::arg("left"), py::arg("right"), py::arg("left_outer"));
  m.def("take", &take, py::arg("src"), py::arg("indices"), py::arg("fill") = py::none());
  m.def("take_frame", &take_frame, py::arg("arrays"), py::arg("fills"), py::arg("indices"));
  m.def("take_rows", &take_rows, py::arg("src"), py::arg("indices"));
  m.def("nonzero", &nonzero, py::arg("mask"));
  m.def("within", &within, py::arg("values"), py::arg("bound"), py::arg("above"));
  m.def("filter", &filter, py::arg("values"), py::arg("mask"));
  m.def("nansum", &reduce<algo::nansum>, py::arg("values"));
  m.def("nanmin", &reduce<algo::nanmin>, py::arg("values"));
  m.def("nanmax", &reduce<algo::nanmax>, py::arg("values"));
  m.def("int_reduce", &int_reduce, py::arg("values"), py::arg("op"));
  m.def("elementwise", &elementwise, py::arg("op"), py::arg("a"), py::arg("b"));
}

}  // namespace turbopan_py
