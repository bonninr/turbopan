// Bindings for operations on columns of text (text.h).
#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "object_kernels.h"
#include "turbopan/text.h"

namespace turbopan_py {

using RegexRef = std::shared_ptr<algo::Regex>;

// Width 1 only for ASCII, unlike resolve_object.
inline bool resolve_ascii(const void* object, StrRef* out) {
  if (!resolve_object(object, out)) return false;
  auto* o = static_cast<PyObject*>(const_cast<void*>(object));
  if (!out->missing() && !PyUnicode_IS_ASCII(o)) out->width = 2;
  return true;
}

// nodes: rows of op, next, child, way, a, b, c and the two halves of the set.
inline RegexRef make_regex(const Int64Array& nodes, int first, int groups, int loops) {
  if (nodes.ndim() != 2 || nodes.shape(1) != 9 || nodes.shape(0) < 1) throw py::value_error("Regex: expected rows of 9 numbers");
  auto regex = std::make_shared<algo::Regex>();
  regex->groups = groups;
  regex->loops = loops;
  for (py::ssize_t i = 0; i < nodes.shape(0); ++i) {
    const std::int64_t* row = nodes.data(i, 0);
    algo::RegexNode node;
    node.op = static_cast<int>(row[0]), node.next = static_cast<int>(row[1]), node.child = static_cast<int>(row[2]);
    node.way = static_cast<int>(row[3]);
    node.a = row[4], node.b = row[5], node.c = row[6];
    node.set[0] = static_cast<std::uint64_t>(row[7]), node.set[1] = static_cast<std::uint64_t>(row[8]);
    regex->nodes.push_back(node);
  }
  regex->first = first;
  if (!regex->valid()) throw py::value_error("Regex: a number is out of range");
  return regex;
}

// The objects of one column of pieces. Rows with the text of a recent one
// share its object.
inline py::array text_objects(const algo::TextPiece* pieces, std::int64_t n, std::int64_t step, PyObject* missing) {
  NewObjects result({n});
  if (!result.ok()) throw std::bad_alloc();
  PyObject** out = result.items();
  struct Recent {
    const algo::TextPiece* piece = nullptr;
    PyObject* object = nullptr;
  };
  std::array<Recent, 1024> recent;
  for (std::int64_t i = 0; i < n; ++i) {
    const algo::TextPiece& piece = pieces[i * step];
    PyObject* o = piece.length == algo::TextPiece::Left ? Py_None : missing;
    if (piece.length >= 0) {
      Recent& r = recent[(piece.hash ^ piece.hash >> 10) & 1023];
      if (r.piece && r.piece->hash == piece.hash && r.piece->length == piece.length &&
          std::equal(piece.data, piece.data + piece.length, r.piece->data)) {
        o = r.object;
      } else {
        o = piece.length < 2 ? PyUnicode_FromStringAndSize(piece.data, piece.length) : PyUnicode_New(piece.length, 127);
        if (!o) {  // the rest is dropped with the array, which must not hold garbage
          std::fill(out + i, out + n, nullptr);
          result.finish();
          throw py::error_already_set();
        }
        if (piece.length >= 2) std::memcpy(PyUnicode_1BYTE_DATA(o), piece.data, static_cast<std::size_t>(piece.length));
        r = {&piece, o};
        out[i] = o;
        continue;
      }
    }
    out[i] = Py_NewRef(o);
  }
  return result.finish();
}

// (one object array per column, the rows left over or None), or None when a
// value is neither a string nor missing.
inline py::object text_columns(const py::array& values, int columns, const std::function<algo::TextStep()>& make, const py::object& missing) {
  const void* const* data = object_data(values, "text");
  const std::int64_t n = values.size();
  algo::TextColumns made;
  if (columns < 1 || !algo::map_text(data, n, resolve_ascii, columns, make, made)) return py::none();
  const auto* pieces = static_cast<const algo::TextPiece*>(made.rows.data());
  std::vector<std::int64_t> left;
  for (std::int64_t i = 0; i < n; ++i)
    if (pieces[i * columns].length == algo::TextPiece::Left) left.push_back(i);
  py::list arrays;
  for (int c = 0; c < columns; ++c) arrays.append(text_objects(pieces + c, n, columns, missing.ptr()));
  if (left.empty()) return py::make_tuple(arrays, py::none());
  return py::make_tuple(arrays, py::array_t<std::int64_t>(static_cast<py::ssize_t>(left.size()), left.data()));
}

inline py::object text_numbers(const py::array& values, const std::function<algo::TextNumber()>& make) {
  const void* const* data = object_data(values, "text");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 8);
  if (!algo::count_text(data, n, resolve_ascii, make, static_cast<std::int64_t*>(out.data()))) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

// Pairs of a field ("" for a character) and the character, or whether one
// digit will do; for z the offset in minutes, "Z" or "" for any.
using DateFormat = std::vector<std::pair<std::string, std::string>>;
inline std::vector<algo::DatePart> date_parts(const DateFormat& format) {
  std::vector<algo::DatePart> parts;
  for (const auto& [field, other] : format) {
    if (field.size() > 1 || (field.empty() && other.size() != 1)) throw py::value_error("unknown part of a date format");
    algo::DatePart part;
    if (field.empty()) part.character = other[0];
    else part.field = field[0], part.one_digit = !other.empty();
    if (field == "z" && !other.empty()) part.offset = other == "Z" ? algo::DatePart::kZulu : std::stoi(other);
    parts.push_back(part);
  }
  return parts;
}

inline void bind_text_kernels(py::module_& m) {
  using namespace algo;
  py::class_<Regex, RegexRef>(m, "Regex")
      .def(py::init(&make_regex), py::arg("nodes"), py::arg("first"), py::arg("groups"), py::arg("loops"))
      .def_readonly("groups", &Regex::groups);
  m.def("text_extract", [](const py::array& v, const RegexRef& r, const py::object& missing, bool first_must) {
    return text_columns(v, r->groups, [&] { return extract_groups(*r, first_must); }, missing);
  });
  m.def("text_sub", [](const py::array& v, const RegexRef& r, const std::vector<std::string>& between,
                       const std::vector<int>& groups, std::int64_t most, const py::object& missing) {
    if (between.size() != groups.size() + 1) throw py::value_error("text_sub: one more text than groups");
    for (const int g : groups)
      if (g < 0 || g > r->groups) throw py::value_error("text_sub: no such group");
    return text_columns(v, 1, [&] { return replace_matches(*r, between, groups, most); }, missing);
  });
  m.def("text_replace", [](const py::array& v, const std::string& what, const std::string& by, std::int64_t most, const py::object& missing) {
    if (what.empty()) throw py::value_error("text_replace: nothing to look for");
    return text_columns(v, 1, [&] { return replace_text(what, by, most); }, missing);
  });
  m.def("text_slice", [](const py::array& v, std::int64_t start, std::int64_t stop, const py::object& missing) {
    return text_columns(v, 1, [&] { return slice_text(start, stop); }, missing);
  });
  m.def("text_pick", [](const py::array& v, std::int64_t place, const py::object& missing) {
    return text_columns(v, 1, [&] { return pick_character(place); }, missing);
  });
  m.def("text_strip", [](const py::array& v, const std::string& characters, bool left, bool right, const py::object& missing) {
    return text_columns(v, 1, [&] { return strip_text(characters, left, right); }, missing);
  });
  m.def("text_case", [](const py::array& v, int to, const py::object& missing) {
    if (to < 0 || to > static_cast<int>(TextCase::Swap)) throw py::value_error("text_case: unknown case");
    return text_columns(v, 1, [&] { return change_case(static_cast<TextCase>(to)); }, missing);
  });
  m.def("text_split", [](const py::array& v, const std::string& at, std::int64_t most, int columns, const py::object& missing) {
    return text_columns(v, columns, [&] { return split_text(at, most, columns); }, missing);
  });
  m.def("text_pieces", [](const py::array& v, const std::string& at, std::int64_t most) {
    return text_numbers(v, [&] { return count_pieces(at, most); });
  });
  m.def("text_dates", [](const py::array& v, const DateFormat& format) {
    const auto parts = date_parts(format);
    return text_numbers(v, [&] { return read_date(parts); });
  });
  m.def("date_texts", [](const Int64Array& values, std::int64_t ticks_per_second, const DateFormat& format, const py::object& missing) -> py::object {
    if (ticks_per_second < 1 || ticks_per_second > 1000000000) throw py::value_error("date_texts: unknown unit");
    TextColumns made;
    if (!date_texts(values.data(), values.size(), ticks_per_second, date_parts(format), made)) return py::none();
    return text_objects(static_cast<const TextPiece*>(made.rows.data()), values.size(), 1, missing.ptr());
  });
  m.def("text_count", [](const py::array& v, const RegexRef& r) { return text_numbers(v, [&] { return count_matches(*r); }); });
  m.def("text_match", [](const py::array& v, const RegexRef& r, bool anchored, bool whole) {
    return text_numbers(v, [&] { return has_match(*r, anchored, whole); });
  });
}

}  // namespace turbopan_py
