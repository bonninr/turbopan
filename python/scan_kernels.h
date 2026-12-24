// Bindings of scans (scan.h) and compact columns (packed.h).
//
// Python describes a scan with tuples, which keep every array alive during the
// call:
//   column      (values, rows or None, Narrow, ByKey or None, number of a join or -1)
//   expression  (columns, scalars, steps)
//   condition   ("compare", column, Codes or None, op, bound), ("test", expression) or ("mask", array)
//   clause      (conditions, program)
//   join        (column, Lookup, required)
//   scan        (n, joins, clauses)
#pragma once

#include "numpy_kernels.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "turbopan/packed.h"
#include "turbopan/scan.h"

namespace turbopan_py {

using CodesPtr = std::shared_ptr<algo::Codes>;
using NarrowPtr = std::shared_ptr<algo::Narrow>;
using LookupPtr = std::shared_ptr<algo::Lookup>;
using ByKeyPtr = std::shared_ptr<algo::ByKey>;

// Whether an array holds int64 (true) or float64; an error for others.
inline bool is_int64(const py::array& a, const char* what) {
  require_contiguous(a, what);
  if (a.ndim() == 1) {
    if (py::isinstance<py::array_t<std::int64_t>>(a)) return true;
    if (py::isinstance<py::array_t<double>>(a)) return false;
  }
  throw py::type_error(std::string(what) + ": expected 1-D float64 or int64");
}

// Turns the tuples into a Scan and checks that all lengths fit.
class ScanReader {
 public:
  explicit ScanReader(const py::tuple& args) {
    if (args.size() != 3) throw py::value_error("scan: expected (n, joins, clauses)");
    scan.n = args[0].cast<std::int64_t>();
    if (scan.n < 0) throw py::value_error("scan: negative length");
    for (const py::handle item : args[1]) {
      const auto join = py::reinterpret_borrow<py::tuple>(item);
      const auto table = join[1].cast<LookupPtr>();
      scan.joins.push_back({column(join[0]), table.get(), join[2].cast<bool>()});
      if (!scan.joins.back().key.integer) throw py::type_error("scan: expected an int64 key");
      tables_.push_back(table.get());
    }
    for (const py::handle item : args[2]) {
      const auto parts = py::reinterpret_borrow<py::tuple>(item);
      algo::Clause clause;
      for (const py::handle c : parts[0]) clause.conditions.push_back(condition(py::reinterpret_borrow<py::tuple>(c)));
      clause.program = parts[1].cast<std::vector<int>>();
      scan.where.push_back(std::move(clause));
    }
  }

  algo::Column column(const py::handle& item) const {
    const auto args = py::reinterpret_borrow<py::tuple>(item);
    const auto values = py::reinterpret_borrow<py::array>(args[0]);
    algo::Column c;
    c.integer = is_int64(values, "scan");
    c.data = values.data();
    c.join = args[3].cast<int>();
    if (c.join >= static_cast<int>(tables_.size())) throw py::value_error("scan: unknown join");
    const algo::Lookup* table = c.join >= 0 ? tables_[static_cast<std::size_t>(c.join)] : nullptr;
    std::int64_t want = table ? table->size() : scan.n;
    if (!args[1].is_none()) {
      const auto rows = py::reinterpret_borrow<py::array>(args[1]);
      if (!is_int64(rows, "scan") || rows.size() != scan.n || c.join >= 0) throw py::value_error("scan: bad rows");
      c.rows = static_cast<const std::int64_t*>(rows.data());
      want = values.size();
    }
    if (values.size() != want) throw py::value_error("scan: length mismatch");
    if (table && py::isinstance<algo::ByKey>(args[2])) {
      c.by_key = args[2].cast<ByKeyPtr>().get();
      if (!c.by_key->belongs(*table) || c.by_key->integer() != c.integer) throw py::value_error("scan: bad copy");
    } else if (!args[2].is_none()) {
      c.narrow = args[2].cast<NarrowPtr>().get();
      if (c.narrow->size() != values.size() || c.narrow->integer() != c.integer) throw py::value_error("scan: bad copy");
    }
    return c;
  }

  algo::Expression expression(const py::handle& item) const {
    const auto args = py::reinterpret_borrow<py::tuple>(item);
    algo::Expression e;
    for (const py::handle c : args[0]) e.columns.push_back(column(c));
    e.scalars = args[1].cast<std::vector<double>>();
    for (const auto& [op, a, b] : args[2].cast<std::vector<std::tuple<int, int, int>>>()) e.steps.push_back({op, a, b});
    if (e.columns.empty()) throw py::value_error("scan: expression without columns");
    return e;
  }

  std::vector<algo::Output> outputs(const py::handle& list) const {
    std::vector<algo::Output> found;
    for (const py::handle item : list) {
      const auto args = py::reinterpret_borrow<py::tuple>(item);
      found.push_back({expression(args[0]), agg_from_name(args[1].cast<std::string>())});
    }
    return found;
  }

  algo::Scan scan;

 private:
  algo::Condition condition(const py::tuple& args) const {
    const auto kind = args[0].cast<std::string>();
    algo::Condition c;
    if (kind == "mask") {
      const auto mask = py::reinterpret_borrow<py::array>(args[1]);
      c.mask = mask_data(mask);
      if (mask.size() != scan.n) throw py::value_error("scan: length mismatch");
    } else if (kind == "test") {
      c.expression = expression(args[1]);
    } else {
      c.column = column(args[1]);
      if (!args[2].is_none()) {
        c.codes = args[2].cast<CodesPtr>().get();
        if (c.codes->size() != scan.n || c.codes->integer() != c.column.integer || c.column.join >= 0 || c.column.rows)
          throw py::value_error("scan: bad codes");
      }
      c.op = args[3].cast<int>();
      c.is_whole = PyLong_CheckExact(args[4].ptr());
      if (c.is_whole) c.whole = args[4].cast<std::int64_t>();
      else c.bound = args[4].cast<double>();
      if (c.is_whole && !c.column.integer) throw py::type_error("scan: an int needs an int64 column");
    }
    return c;
  }

  std::vector<const algo::Lookup*> tables_;  // of each join
};

inline void require_done(bool done) {
  if (!done) throw py::value_error("scan: not possible");
}

inline std::int64_t kept_count(const py::tuple& args) {
  const ScanReader r(args);
  std::int64_t count = 0;
  {
    py::gil_scoped_release nogil;
    count = algo::keep_rows(r.scan);
  }
  require_done(count >= 0);
  return count;
}

// (bool per row, their number)
inline py::tuple kept_mask(const py::tuple& args) {
  const ScanReader r(args);
  Buffer out = output_buffer(r.scan.n, 1);
  std::int64_t count = 0;
  {
    py::gil_scoped_release nogil;
    count = algo::keep_rows(r.scan, static_cast<std::uint8_t*>(out.data()));
  }
  require_done(count >= 0);
  return py::make_tuple(buffer_to_numpy(std::move(out), py::dtype::of<bool>(), {r.scan.n}), count);
}

// The numbers of the rows kept, or of those that a join finds for them.
inline py::array kept_rows(const py::tuple& args, int join) {
  const ScanReader r(args);
  Buffer out;
  bool done = false;
  {
    py::gil_scoped_release nogil;
    done = algo::list_rows(r.scan, join, out);
  }
  require_done(done);
  const auto count = static_cast<std::int64_t>(out.size() / 8);
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {count});
}

inline double kept_share(const py::tuple& args) {
  const ScanReader r(args);
  py::gil_scoped_release nogil;
  return algo::kept_share(r.scan);
}

// The column an expression gives, or None when there is no kernel.
inline py::object evaluate(const py::object& expression, std::int64_t n) {
  const ScanReader r(py::make_tuple(n, py::tuple(), py::tuple()));
  const algo::Expression e = r.expression(expression);
  if (e.steps.empty()) return py::none();
  const bool cmp = turbopan::simd::compares(e.steps.back().op);
  Buffer out = output_buffer(n, cmp ? 1 : 8);
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::evaluate(e, n, out.data());
  }
  if (!ok) return py::none();
  return buffer_to_numpy(std::move(out), cmp ? py::dtype::of<bool>() : py::dtype::of<double>(), {n});
}

inline bool gives_ints(const algo::Output& o) {
  return o.value.steps.empty() && o.value.columns[0].integer && o.op != algo::Agg::Mean;
}

// [(value, valid count)] of "sum", "min" or "max" for a list of (expression,
// name), or None. The value is an int for a lone int64 column.
inline py::object scan_totals(const py::tuple& args, const py::object& outputs) {
  const ScanReader r(args);
  const std::vector<algo::Output> wanted = r.outputs(outputs);
  std::vector<algo::Total> totals;
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::reduce(r.scan, wanted, totals);
  }
  if (!ok) return py::none();
  py::list found;
  for (std::size_t c = 0; c < totals.size(); ++c) {
    const algo::Total& t = totals[c];
    if (gives_ints(wanted[c])) found.append(py::make_tuple(t.whole, t.count));
    else found.append(py::make_tuple(t.value, t.count));
  }
  return found;
}

inline py::tuple groups_to_python(Buffer&& groups, std::vector<Buffer>&& out, const std::vector<bool>& ints) {
  const auto count = static_cast<std::int64_t>(groups.size() / 8);
  py::list columns;
  for (std::size_t c = 0; c < out.size(); ++c)
    columns.append(buffer_to_numpy(std::move(out[c]), ints[c] ? py::dtype::of<std::int64_t>() : py::dtype::of<double>(), {count}));
  return py::make_tuple(buffer_to_numpy(std::move(groups), py::dtype::of<std::int64_t>(), {count}), columns);
}

// (keys, a column for each (expression, name)) of a grouped scan, or None.
inline py::object scan_groups(const py::tuple& args, const py::object& key, const py::object& outputs) {
  const ScanReader r(args);
  const algo::Column by = r.column(key);
  const std::vector<algo::Output> wanted = r.outputs(outputs);
  Buffer groups;
  std::vector<Buffer> out;
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::group(r.scan, by, wanted, groups, out);
  }
  if (!ok) return py::none();
  std::vector<bool> ints;
  for (const auto& o : wanted) ints.push_back(gives_ints(o));
  return groups_to_python(std::move(groups), std::move(out), ints);
}

// (keys, a column for each of `values`): the first item of every group, or the
// last one, in the order (column, Codes or None, ascending); or None.
inline py::object scan_ends(const py::tuple& args, const py::object& key, const py::tuple& order, bool last,
                            const py::object& values) {
  const ScanReader r(args);
  const algo::Column by = r.column(key);
  algo::Order in{r.column(order[0]), nullptr, order[2].cast<bool>()};
  if (!order[1].is_none()) {
    in.codes = order[1].cast<CodesPtr>().get();
    if (in.codes->size() != r.scan.n || in.codes->integer() != in.column.integer) throw py::value_error("scan: bad codes");
  }
  std::vector<algo::Column> wanted;
  std::vector<bool> ints;
  for (const py::handle v : values) {
    wanted.push_back(r.column(v));
    ints.push_back(wanted.back().integer);
  }
  Buffer groups;
  std::vector<Buffer> out;
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::group_in_order(r.scan, by, in, last, wanted, groups, out);
  }
  if (!ok) return py::none();
  return groups_to_python(std::move(groups), std::move(out), ints);
}

// The first k rows in the order of a column, or None.
inline py::object first_rows(const py::array& values, const algo::Codes* codes, bool ascending, std::int64_t k) {
  const bool integer = is_int64(values, "first_rows");
  if (k < 0 || (codes && (codes->size() != values.size() || codes->integer() != integer))) throw py::value_error("first_rows: bad codes");
  py::array_t<std::int64_t> rows(k);
  std::int64_t* out = rows.mutable_data();
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = algo::first_in_order(values.data(), integer, values.size(), codes, ascending, k, out);
  }
  return ok ? py::object(rows) : py::none();
}

// A copy, or None when the column has no such form.
inline CodesPtr make_codes(const py::array& values) {
  const bool integer = is_int64(values, "make_codes");
  py::gil_scoped_release nogil;
  return std::const_pointer_cast<algo::Codes>(algo::Codes::make(values.data(), integer, values.size()));
}

inline NarrowPtr make_narrow(const py::array& values) {
  const bool integer = is_int64(values, "make_narrow");
  py::gil_scoped_release nogil;
  return std::const_pointer_cast<algo::Narrow>(algo::Narrow::make(values.data(), integer, values.size()));
}

inline LookupPtr make_lookup(const Int64Array& keys) {
  const std::int64_t* data = keys.data();
  const std::int64_t n = keys.size();
  py::gil_scoped_release nogil;
  return std::const_pointer_cast<algo::Lookup>(algo::Lookup::make(data, n));
}

inline ByKeyPtr make_by_key(const py::array& values, const LookupPtr& keys) {
  const bool integer = is_int64(values, "make_by_key");
  if (values.size() != keys->size()) throw py::value_error("make_by_key: length mismatch");
  py::gil_scoped_release nogil;
  return std::const_pointer_cast<algo::ByKey>(algo::ByKey::make(values.data(), integer, *keys));
}

inline void bind_scan_kernels(py::module_& m) {
  py::class_<algo::Codes, CodesPtr>(m, "Codes", "One byte per value of a column, in the order of the values.")
      .def_property_readonly("nbytes", &algo::Codes::bytes);
  py::class_<algo::Narrow, NarrowPtr>(m, "Narrow", "The values of a column in 1, 2 or 4 bytes or fewer bits each.")
      .def_property_readonly("nbytes", &algo::Narrow::bytes)
      .def_property_readonly("in_bits", &algo::Narrow::in_bits)
      .def_property_readonly("width", &algo::Narrow::width);
  py::class_<algo::Lookup, LookupPtr>(m, "Lookup", "Row numbers by key.")
      .def_property_readonly("nbytes", &algo::Lookup::bytes)
      .def_property_readonly("span", &algo::Lookup::span);
  py::class_<algo::ByKey, ByKeyPtr>(m, "ByKey", "The values of a column by the keys of a Lookup.")
      .def_property_readonly("nbytes", &algo::ByKey::bytes)
      .def_property_readonly("width", &algo::ByKey::width);
  m.def("make_codes", &make_codes, py::arg("values"));
  m.def("make_narrow", &make_narrow, py::arg("values"));
  m.def("narrow_of_codes", [](const CodesPtr& codes) { return std::const_pointer_cast<algo::Narrow>(algo::Narrow::make(codes)); },
        py::arg("codes"));
  m.def("make_lookup", &make_lookup, py::arg("keys"));
  m.def("make_by_key", &make_by_key, py::arg("values"), py::arg("keys"));
  m.def("kept_count", &kept_count, py::arg("scan"));
  m.def("kept_mask", &kept_mask, py::arg("scan"));
  m.def("kept_rows", &kept_rows, py::arg("scan"), py::arg("join") = -1);
  m.def("kept_share", &kept_share, py::arg("scan"));
  m.def("evaluate", &evaluate, py::arg("expression"), py::arg("n"));
  m.def("scan_totals", &scan_totals, py::arg("scan"), py::arg("outputs"));
  m.def("scan_groups", &scan_groups, py::arg("scan"), py::arg("key"), py::arg("outputs"));
  m.def("scan_ends", &scan_ends, py::arg("scan"), py::arg("key"), py::arg("order"), py::arg("last"), py::arg("values"));
  m.def("first_rows", &first_rows, py::arg("values"), py::arg("codes"), py::arg("ascending"), py::arg("k"));
}

}  // namespace turbopan_py
