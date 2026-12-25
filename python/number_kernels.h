// Bindings for numbers as text (numbers.h) and for writing CSV (csv_write.h).
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "text_kernels.h"
#include "turbopan/csv_write.h"
#include "turbopan/numbers.h"

namespace turbopan_py {

// (kinds seen, numbers, integers), or None when a value is neither a string
// nor missing.
inline py::object read_numbers(const py::array& values) {
  const void* const* data = object_data(values, "read_numbers");
  const std::int64_t n = values.size();
  Buffer numbers = output_buffer(n, 8), whole = output_buffer(n, 8);
  const int seen = algo::read_numbers(data, n, resolve_ascii, static_cast<double*>(numbers.data()), static_cast<std::int64_t*>(whole.data()));
  if (seen < 0) return py::none();
  return py::make_tuple(seen, buffer_to_numpy(std::move(numbers), py::dtype::of<double>(), {n}),
                        buffer_to_numpy(std::move(whole), py::dtype::of<std::int64_t>(), {n}));
}

// The texts that str() gives for float64, int64 or uint64 values; `missing`
// for NaN. None where the library cannot write them.
inline py::object write_numbers(const py::array& values, const py::object& missing) {
  require_contiguous(values, "write_numbers");
  const std::int64_t n = values.size();
  const char kind = values.dtype().kind();
  if (values.ndim() != 1 || values.itemsize() != 8 || (kind != 'f' && kind != 'i' && kind != 'u')) throw py::type_error("write_numbers: expected numbers of 8 bytes");
  char probe[32];
  if (kind == 'f' && !algo::write_double(1.0, probe)) return py::none();
  constexpr std::int64_t kRoom = 32;
  Buffer pieces_buffer(static_cast<std::size_t>(n) * sizeof(algo::TextPiece)), text(static_cast<std::size_t>(n * kRoom));
  auto* pieces = static_cast<algo::TextPiece*>(pieces_buffer.data());
  auto* room = static_cast<char*>(text.data());
  const void* data = values.data();
  {
    py::gil_scoped_release nogil;
    turbopan::parallel_for(n, 1024, [&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) {
        char* to = room + i * kRoom;
        int size = 0;
        if (kind == 'f') {
          const double v = static_cast<const double*>(data)[i];
          if (v != v) {
            pieces[i] = {nullptr, algo::TextPiece::Missing, 0};
            continue;
          }
          size = algo::write_double(v, to);
        } else if (kind == 'i') {
          size = algo::write_int(static_cast<const std::int64_t*>(data)[i], to);
        } else {
          size = algo::write_uint(static_cast<const std::uint64_t*>(data)[i], to);
        }
        std::uint32_t h = 2166136261u;
        for (int k = 0; k < size; ++k) h = (h ^ static_cast<unsigned char>(to[k])) * 16777619u;
        pieces[i] = {to, size, h};
      }
    });
  }
  return text_objects(pieces, n, 1, missing.ptr());
}

// columns: (kind, values[, objects of texts | ticks per second]) with the kinds
// f float64, e float32, i int64, u uint64, b bool, O objects, c codes, M dates.
// A list of arrays of bytes, or None (write_rows).
inline py::object write_csv(const std::vector<py::tuple>& columns, std::int64_t n, const std::string& delimiter, const std::string& line,
                            const std::string& missing, std::int64_t date_rows) {
  using turbopan::csv::CsvColumn;
  if (delimiter.size() != 1) throw py::value_error("write_csv: one delimiter");
  std::vector<CsvColumn> made;
  bool objects = false;
  for (const py::tuple& column : columns) {
    const auto kind = column[0].cast<std::string>();
    const auto values = column[1].cast<py::array>();
    require_contiguous(values, "write_csv");
    if (values.ndim() != 1 || values.size() != n) throw py::value_error("write_csv: columns of different lengths");
    CsvColumn c;
    c.data = values.data();
    const std::string kinds = "feiubOcM";
    static constexpr CsvColumn::Kind kKinds[] = {CsvColumn::Double, CsvColumn::Float, CsvColumn::Int,   CsvColumn::Uint,
                                                 CsvColumn::Bool,   CsvColumn::Text,  CsvColumn::Coded, CsvColumn::Date};
    static constexpr int kSizes[] = {8, 4, 8, 8, 1, 8, 8, 8};
    const std::size_t k = kinds.find(kind);
    if (kind.size() != 1 || k == std::string::npos || values.itemsize() != kSizes[k]) throw py::type_error("write_csv: unknown column");
    c.kind = kKinds[k];
    if (c.kind == CsvColumn::Text) object_data(values, "write_csv"), objects = true;
    if (c.kind == CsvColumn::Coded) {
      const auto texts = column[2].cast<py::array>();
      c.texts = object_data(texts, "write_csv");
      c.count = texts.size();
    }
    if (c.kind == CsvColumn::Date) c.ticks = column[2].cast<std::int64_t>();
    made.push_back(c);
  }
  turbopan::csv::CsvFormat format;
  format.delimiter = delimiter[0], format.line = line, format.missing = missing, format.date_rows = date_rows;
  std::vector<Buffer> blocks;
  bool ok = false;
  if (objects) {  // the GIL stays: nobody may drop a string meanwhile
    ok = turbopan::csv::write_rows(made, n, format, resolve_object, blocks);
  } else {
    py::gil_scoped_release nogil;
    ok = turbopan::csv::write_rows(made, n, format, resolve_object, blocks);
  }
  if (!ok) return py::none();
  py::list out;
  for (Buffer& block : blocks) {
    const auto bytes = static_cast<std::int64_t>(block.size());
    out.append(buffer_to_numpy(std::move(block), py::dtype::of<std::uint8_t>(), {bytes}));
  }
  return out;
}

inline void bind_number_kernels(py::module_& m) {
  m.def("read_numbers", &read_numbers, py::arg("values"));
  m.def("write_numbers", &write_numbers, py::arg("values"), py::arg("missing"));
  m.def("write_csv", &write_csv, py::arg("columns"), py::arg("rows"), py::arg("delimiter"), py::arg("line"), py::arg("missing"),
        py::arg("date_rows"));
}

}  // namespace turbopan_py
