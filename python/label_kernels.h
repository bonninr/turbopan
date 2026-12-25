// Bindings for the kernels of labels.h.
#pragma once

#include <string>
#include <vector>

#include "numpy_kernels.h"
#include "turbopan/labels.h"

namespace turbopan_py {

namespace detail_labels {

inline void require_row(const py::array& a, std::int64_t n, const char* what) {
  if (a.ndim() != 1 || a.size() != n) throw py::value_error(std::string(what) + ": shape mismatch");
}

// The kind of 8-byte keys; int64 ones below 0 count as missing if `codes`.
inline algo::KeyKind kind_of(const py::array& a, bool codes, const char* what) {
  const auto kind = key_kind(a, what);
  return codes && kind == algo::KeyKind::I64 ? algo::KeyKind::Code : kind;
}

}  // namespace detail_labels

inline py::array combine_labels(const std::vector<Int64Array>& labels, const std::vector<std::int64_t>& strides,
                                const std::vector<std::int64_t>& lifts, bool pass_missing) {
  if (labels.empty() || labels.size() != strides.size() || labels.size() != lifts.size())
    throw py::value_error("combine_labels: one stride and lift per column");
  const std::int64_t n = labels[0].size();
  std::vector<algo::LabelColumn> columns;
  for (std::size_t k = 0; k < labels.size(); ++k) {
    detail_labels::require_row(labels[k], n, "combine_labels");
    columns.push_back({labels[k].data(), strides[k], lifts[k]});
  }
  Buffer out = output_buffer(n, 8);
  {
    py::gil_scoped_release nogil;
    algo::combine_labels(columns, n, pass_missing, static_cast<std::int64_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

// The arrays that combine_labels made `ids` of, or None if the ids may be too large.
inline py::object split_labels(const Int64Array& ids, const std::vector<std::int64_t>& sizes) {
  const std::int64_t n = ids.size();
  double room = 1;
  for (const std::int64_t size : sizes) {
    if (size < 1) return py::none();
    room *= static_cast<double>(size);
  }
  if (sizes.empty() || room >= 4503599627370496.0) return py::none();
  detail_labels::require_row(ids, n, "split_labels");
  std::vector<Buffer> made;
  std::vector<std::int64_t*> out;
  for (std::size_t k = 0; k < sizes.size(); ++k) {
    made.push_back(output_buffer(n, 8));
    out.push_back(static_cast<std::int64_t*>(made.back().data()));
  }
  {
    py::gil_scoped_release nogil;
    algo::split_labels(ids.data(), n, sizes, out);
  }
  py::list result;
  for (Buffer& x : made) result.append(buffer_to_numpy(std::move(x), py::dtype::of<std::int64_t>(), {n}));
  return result;
}

// (codes, first row of each run), or None unless the column never falls.
inline py::object number_runs(const py::array& values) {
  const auto kind = key_kind(values, "number_runs");
  const std::int64_t n = values.size();
  Buffer codes = output_buffer(n, 8), first;
  std::int64_t groups = 0;
  {
    py::gil_scoped_release nogil;
    groups = algo::number_runs(kind, values.data(), n, static_cast<std::int64_t*>(codes.data()), first);
  }
  if (groups < 0) return py::none();
  return py::make_tuple(buffer_to_numpy(std::move(codes), py::dtype::of<std::int64_t>(), {n}),
                        buffer_to_numpy(std::move(first), py::dtype::of<std::int64_t>(), {groups}));
}

inline py::array number_in_group(const Int64Array& labels, std::int64_t ngroups, bool down) {
  const std::int64_t n = labels.size();
  detail_labels::require_row(labels, n, "number_in_group");
  if (ngroups < 0) throw py::value_error("number_in_group: negative number of groups");
  Buffer out = output_buffer(n, 8);
  {
    py::gil_scoped_release nogil;
    algo::number_in_group(labels.data(), n, ngroups, down, static_cast<std::int64_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

inline py::array ends_of_groups(const Int64Array& labels, std::int64_t ngroups, std::int64_t most, bool last) {
  const std::int64_t n = labels.size();
  detail_labels::require_row(labels, n, "ends_of_groups");
  if (ngroups < 0) throw py::value_error("ends_of_groups: negative number of groups");
  Buffer out = output_buffer(n, 1);
  {
    py::gil_scoped_release nogil;
    algo::ends_of_groups(labels.data(), n, ngroups, most, last, static_cast<std::uint8_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<bool>(), {n});
}

inline py::array group_nunique(const Int64Array& labels, const py::array& values, std::int64_t ngroups, bool codes) {
  const std::int64_t n = labels.size();
  detail_labels::require_row(labels, n, "group_nunique");
  detail_labels::require_row(values, n, "group_nunique");
  const auto kind = detail_labels::kind_of(values, codes, "group_nunique");
  if (ngroups < 0) throw py::value_error("group_nunique: negative number of groups");
  Buffer out = output_buffer(ngroups, 8);
  {
    py::gil_scoped_release nogil;
    algo::group_nunique(labels.data(), n, ngroups, kind, values.data(), static_cast<std::int64_t*>(out.data()));
  }
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {ngroups});
}

// keep: 0 marks all but the first of equal rows, 1 all but the last, 2 all.
// codes[k]: whether numbers below 0 are missing in column k. None when there
// are too many rows.
inline py::object repeated_rows(const std::vector<py::array>& columns, const std::vector<bool>& codes, int keep) {
  if (columns.empty() || columns.size() != codes.size() || keep < 0 || keep > 2)
    throw py::value_error("repeated_rows: bad arguments");
  const std::int64_t n = columns[0].size();
  std::vector<algo::RowColumn> keys;
  for (std::size_t k = 0; k < columns.size(); ++k) {
    detail_labels::require_row(columns[k], n, "repeated_rows");
    keys.push_back({detail_labels::kind_of(columns[k], codes[k], "repeated_rows"), columns[k].data()});
  }
  Buffer out = output_buffer(n, 1);
  bool done = false;
  {
    py::gil_scoped_release nogil;
    done = algo::repeated_rows(keys, n, static_cast<algo::Repeats>(keep), static_cast<std::uint8_t*>(out.data()));
  }
  if (!done) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<bool>(), {n});
}

inline void bind_label_kernels(py::module_& m) {
  m.def("combine_labels", &combine_labels, py::arg("labels"), py::arg("strides"), py::arg("lifts"), py::arg("pass_missing"));
  m.def("split_labels", &split_labels, py::arg("ids"), py::arg("sizes"));
  m.def("number_runs", &number_runs, py::arg("values"));
  m.def("number_in_group", &number_in_group, py::arg("labels"), py::arg("ngroups"), py::arg("down") = false);
  m.def("ends_of_groups", &ends_of_groups, py::arg("labels"), py::arg("ngroups"), py::arg("most"), py::arg("last") = false);
  m.def("group_nunique", &group_nunique, py::arg("labels"), py::arg("values"), py::arg("ngroups"), py::arg("codes") = false);
  m.def("repeated_rows", &repeated_rows, py::arg("columns"), py::arg("codes"), py::arg("keep") = 0);
}

}  // namespace turbopan_py
