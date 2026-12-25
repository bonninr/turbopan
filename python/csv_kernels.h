// Binding for the strict CSV scanner.
#pragma once

#include <atomic>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "turbopan/csv_scan.h"
#include "object_kernels.h"
#include "text_kernels.h"

namespace turbopan_py {

// Object array of str (missing: NaN), or null with no error set when a string
// is not valid UTF-8.
inline PyObject* make_str(std::string_view s) {
  unsigned char high = 0;
  for (const char c : s) high |= static_cast<unsigned char>(c);
  if (high < 0x80) {  // ASCII: no decoding
    PyObject* o = PyUnicode_New(static_cast<Py_ssize_t>(s.size()), 127);
    if (o) std::memcpy(PyUnicode_1BYTE_DATA(o), s.data(), s.size());
    return o;
  }
  return PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), nullptr);
}

// Object array of str (missing: NaN), or null with no error set when a string
// is not valid UTF-8.
//
// In a file of ASCII the objects are made one by one and all threads fill
// them: an object nobody else has seen is plain memory.
inline py::object text_column(const turbopan::csv::ScannedColumn& column, std::int64_t rows, const py::object& nan, bool ascii) {
  py::array result(py::dtype("O"), std::vector<py::ssize_t>{rows});  // zeroed, so it may be dropped half-filled
  auto** out = static_cast<PyObject**>(result.mutable_data());
  std::vector<PyObject*> objects(column.strings.size(), nullptr);
  bool ok = true;
  for (std::size_t k = 0; k < objects.size(); ++k) {
    const std::string_view s = column.strings[k];
    if (!s.data()) continue;  // an unused number
    objects[k] = ascii ? PyUnicode_New(static_cast<Py_ssize_t>(s.size()), 127) : make_str(s);
    if (!objects[k]) {
      PyErr_Clear();
      ok = false;
      break;
    }
  }
  if (ok && ascii) {
    turbopan::parallel_for(static_cast<std::int64_t>(objects.size()), 4096, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t k = lo; k < hi; ++k) {
        const std::string_view s = column.strings[static_cast<std::size_t>(k)];
        if (s.data() && !s.empty()) std::memcpy(PyUnicode_1BYTE_DATA(objects[static_cast<std::size_t>(k)]), s.data(), s.size());
      }
    });
  }
  if (ok) {
    // The GIL stays held: the threads copy pointers and count uses per code,
    // then the references are added here, object by object.
    std::vector<std::int64_t> uses(objects.size() + 1, 0);  // the last one counts NaN
    const auto missing = static_cast<std::int32_t>(objects.size());
    turbopan::parallel_run(static_cast<int>(column.parts.size()), [&](int p) {
      const auto& part = column.parts[static_cast<std::size_t>(p)];
      PyObject** to = out + part.first_row;
      constexpr std::size_t kCache = 2048;
      struct Entry {
        std::int32_t code = -1;
        std::int64_t count = 0;
      };
      std::vector<Entry> cache(kCache);
      const auto flush = [&](Entry& e) {
        if (e.count) std::atomic_ref<std::int64_t>(uses[static_cast<std::size_t>(e.code)]).fetch_add(e.count, std::memory_order_relaxed);
      };
      for (std::int64_t i = 0; i < part.rows; ++i) {
        const std::int32_t c = part.codes[i] < 0 ? missing : part.codes[i];
        to[i] = c == missing ? nan.ptr() : objects[static_cast<std::size_t>(c)];
        Entry& e = cache[static_cast<std::size_t>(c) & (kCache - 1)];
        if (e.code != c) {
          flush(e);
          e = Entry{c, 0};
        }
        ++e.count;
      }
      for (Entry& e : cache) flush(e);
    });
    for (std::size_t k = 0; k < uses.size(); ++k) {
      PyObject* o = k == objects.size() ? nan.ptr() : objects[k];
      if (uses[k] == 0 || !o) continue;
#ifndef Py_GIL_DISABLED  // scan_csv refuses that build before getting here
#if PY_VERSION_HEX >= 0x030C0000
      if (_Py_IsImmortal(o)) continue;
#endif
      o->ob_refcnt += static_cast<decltype(o->ob_refcnt)>(uses[k]);
#endif
    }
  }
  for (PyObject* o : objects) Py_XDECREF(o);
  if (!ok) return py::object();
  return result;
}

// Text of a file as str objects, or None when it is not valid UTF-8.
inline py::object text_list(const std::vector<std::string>& texts) {
  py::list out;
  for (const std::string& text : texts) {
    PyObject* o = PyUnicode_DecodeUTF8(text.data(), static_cast<Py_ssize_t>(text.size()), nullptr);
    if (!o) {
      PyErr_Clear();
      return py::none();
    }
    out.append(py::reinterpret_steal<py::object>(o));
  }
  return out;
}

// The fields of the first two lines after `skip` lines, none for the second
// where it is missing; or None.
inline py::object csv_head(const std::string& path, const std::string& delimiter, std::int64_t skip) {
  std::vector<std::string> fields, second;
  std::string why;
  if (delimiter.size() != 1 || !turbopan::csv::scan_head(path, delimiter[0], skip, fields, &second, why)) return py::none();
  const py::object names = text_list(fields), others = text_list(second);
  if (names.is_none() || others.is_none()) return py::none();
  return py::make_tuple(names, others);
}

// (names, columns, whether all is ASCII) or the reason why the file needs a
// full parser. With `flat`, a text column is (bytes, offsets, codes) as
// string_column_kernels.h reads them, without str objects. `ways`: for each
// column 0, 1 to leave it out (None), 2 for texts only or 3 for dates, whose
// format stands in `dates`: int64 as text_dates gives them.
inline py::object scan_csv(const std::string& path, const std::string& delimiter, bool flat, bool header, std::int64_t skip,
                           const std::vector<std::string>& missing, const std::vector<int>& ways,
                           const std::vector<DateFormat>& dates) {
  if (delimiter.size() != 1) return py::str("delimiter");
  turbopan::csv::ScanOptions options;
  options.flat = flat, options.header = header, options.skip = skip, options.missing = missing;
  for (const int way : ways) {
    if (way < 0 || way > 3 || (way == 3 && dates.size() != ways.size())) throw py::value_error("scan_csv: unknown way");
    options.columns.push_back(static_cast<turbopan::csv::ScanOptions::Way>(way));
  }
  for (const DateFormat& format : dates) options.dates.push_back(date_parts(format));
#ifdef Py_GIL_DISABLED
  return py::str("not available without the GIL");
#endif
  turbopan::csv::Scanned scanned;
  std::string why;
  bool ok = false;
  {
    py::gil_scoped_release nogil;
    ok = turbopan::csv::scan_file(path, delimiter[0], scanned, why, options);
  }
  if (!ok) return py::str(why);
  py::list columns;
  py::object text_array = py::none();  // flat: the bytes every text column points into
  const py::object names = text_list(scanned.names);
  if (names.is_none()) return py::str("invalid text");
  const py::object nan = py::module_::import("numpy").attr("nan");
  for (auto& column : scanned.columns) {
    if (column.type == turbopan::csv::Type::None) {
      columns.append(py::none());
      continue;
    }
    if (column.type == turbopan::csv::Type::Text && flat) {
      if (text_array.is_none()) {
        const auto bytes = static_cast<py::ssize_t>(scanned.flat_text.size());
        text_array = buffer_to_numpy(std::move(scanned.flat_text), py::dtype::of<std::uint8_t>(), {bytes});
      }
      columns.append(py::make_tuple(
          text_array, buffer_to_numpy(std::move(column.flat_entries), py::dtype::of<std::int64_t>(), {scanned.rows}),
          buffer_to_numpy(std::move(column.flat_codes), py::dtype::of<std::int32_t>(), {scanned.rows})));
      continue;
    }
    if (column.type == turbopan::csv::Type::Text) {
      py::object text = text_column(column, scanned.rows, nan, scanned.ascii);
      if (!text) return py::str("invalid text");
      columns.append(std::move(text));
      continue;
    }
    const bool whole = column.type == turbopan::csv::Type::Int64 || column.type == turbopan::csv::Type::Date;
    const py::dtype type = whole                                         ? py::dtype::of<std::int64_t>()
                           : column.type == turbopan::csv::Type::Float64 ? py::dtype::of<double>()
                                                                    : py::dtype::of<bool>();
    columns.append(buffer_to_numpy(std::move(column.values), type, {scanned.rows}));
  }
  const bool ascii = scanned.ascii;
  {
    py::gil_scoped_release nogil;
    scanned = {};
  }
  return py::make_tuple(names, columns, ascii);
}

inline void bind_csv_kernels(py::module_& m) {
  m.def("csv_head", &csv_head, py::arg("path"), py::arg("delimiter") = ",", py::arg("skip") = 0);
  m.def("scan_csv", &scan_csv, py::arg("path"), py::arg("delimiter") = ",", py::arg("flat") = false, py::arg("header") = true,
        py::arg("skip") = 0, py::arg("missing") = std::vector<std::string>(), py::arg("ways") = std::vector<int>(),
        py::arg("dates") = std::vector<DateFormat>());
}

}  // namespace turbopan_py
