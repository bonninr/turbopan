// Texts split into lists: the pieces are found by all threads and kept as
// bytes, the objects are made when somebody asks for them. Also the way back
// from lists to rows, and the tables of 0 and 1 of the pieces.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "object_kernels.h"
#include "text_kernels.h"
#include "turbopan/text.h"

namespace turbopan_py {

// Makes str objects of pieces of ASCII; pieces with the text of a recent one
// get its object. The objects made must outlive the maker.
class TextMaker {
 public:
  TextMaker() : recent_(kSize) {}
  // A new reference, or null with an error set.
  PyObject* make(const algo::TextPiece& piece) {
    Recent& r = recent_[(piece.hash ^ piece.hash >> 12) & (kSize - 1)];
    if (r.object && r.piece.hash == piece.hash && r.piece.length == piece.length &&
        std::equal(piece.data, piece.data + piece.length, r.piece.data))
      return Py_NewRef(r.object);
    PyObject* o = piece.length < 2 ? PyUnicode_FromStringAndSize(piece.data, piece.length) : PyUnicode_New(piece.length, 127);
    if (!o) return nullptr;
    if (piece.length >= 2) std::memcpy(PyUnicode_1BYTE_DATA(o), piece.data, static_cast<std::size_t>(piece.length));
    r = {piece, o};
    return o;
  }

 private:
  static constexpr std::size_t kSize = 2048;
  struct Recent {
    algo::TextPiece piece{nullptr, -1, 0};
    PyObject* object = nullptr;
  };
  std::vector<Recent> recent_;
};

class Pieces {
 public:
  // Splits every text at `at` ("": at whitespace), `most` times (0 or less:
  // any number of times). valid() is false when an object is neither a string
  // nor missing.
  Pieces(const py::array& values, const std::string& at, std::int64_t most) : at_(at), most_(most) {
    const void* const* data = object_data(values, "split");
    rows_ = values.size();
    const int chunks = static_cast<int>(std::clamp<std::int64_t>(rows_ / 1024, 1, turbopan::num_threads()));
    chunks_.resize(static_cast<std::size_t>(chunks));
    std::atomic<bool> bad{false};
    // The GIL stays: other threads only read the strings.
    turbopan::parallel_run(chunks, [&](int t) {
      Chunk& chunk = chunks_[static_cast<std::size_t>(t)];
      chunk.lo = rows_ * t / chunks, chunk.hi = rows_ * (t + 1) / chunks;
      chunk.count.resize(static_cast<std::size_t>(chunk.hi - chunk.lo));
      chunk.pieces.reserve(chunk.count.size() * 2);
      const char* before = nullptr;  // the text of the row before, often the same object
      std::int32_t count_before = 0;
      const void* object_before = nullptr;
      for (std::int64_t i = chunk.lo; i < chunk.hi; ++i) {
        std::int32_t& count = chunk.count[static_cast<std::size_t>(i - chunk.lo)];
        if (i + 12 < chunk.hi) prefetch_object(data[i + 12]);
        if (data[i] == object_before && before) {
          count = count_before;
          const std::size_t from = chunk.pieces.size() - static_cast<std::size_t>(count);
          for (std::int32_t k = 0; k < count; ++k) chunk.pieces.push_back(chunk.pieces[from + static_cast<std::size_t>(k)]);
          continue;
        }
        before = nullptr;
        StrRef s;
        if (!resolve_ascii(data[i], &s)) return bad.store(true, std::memory_order_relaxed);
        if (s.missing()) {
          count = kMissing;
          continue;
        }
        if (s.width != 1 || s.length > (std::int64_t{1} << 28)) {
          count = kOther;
          chunk.others.emplace_back(i, static_cast<PyObject*>(const_cast<void*>(data[i])));
          continue;
        }
        char* to = chunk.arena.open(static_cast<std::size_t>(s.length));
        if (s.length) std::memcpy(to, s.data, static_cast<std::size_t>(s.length));
        chunk.arena.close(static_cast<std::size_t>(s.length));
        const std::size_t from = chunk.pieces.size();
        split(std::string_view(to, static_cast<std::size_t>(s.length)), chunk.pieces);
        count = static_cast<std::int32_t>(chunk.pieces.size() - from);
        before = to, count_before = count, object_before = data[i];
      }
    });
    for (Chunk& chunk : chunks_)
      for (auto& [row, text] : chunk.others) Py_INCREF(text);
    valid_ = !bad.load();
  }
  Pieces(const Pieces&) = delete;
  Pieces& operator=(const Pieces&) = delete;
  ~Pieces() {
    for (Chunk& chunk : chunks_)
      for (auto& [row, text] : chunk.others) Py_DECREF(text);
  }

  bool valid() const { return valid_; }
  std::int64_t rows() const { return rows_; }
  // Whether some row has a text.
  bool any() const {
    for (const Chunk& chunk : chunks_)
      for (const std::int32_t c : chunk.count)
        if (c != kMissing) return true;
    return false;
  }
  bool only_ascii() const {
    return std::all_of(chunks_.begin(), chunks_.end(), [](const Chunk& c) { return c.others.empty(); });
  }

  // A list for each row.
  py::array lists(const py::object& missing) const {
    NewObjects result({rows_});
    if (!result.ok()) throw std::bad_alloc();
    Filler out(result, rows_);
    TextMaker maker;
    for (const Chunk& chunk : chunks_) {
      const algo::TextPiece* piece = chunk.pieces.data();
      std::size_t other = 0;
      for (const std::int32_t count : chunk.count) {
        if (count == kMissing) {
          out.put(Py_NewRef(missing.ptr()));
        } else if (count == kOther) {
          out.put(split_other(chunk.others[other++].second));
        } else {
          PyObject* list = PyList_New(count);
          if (!list) out.fail();
          for (std::int32_t k = 0; k < count; ++k) {
            PyObject* o = maker.make(*piece++);
            if (!o) {
              Py_DECREF(list);
              out.fail();
            }
            PyList_SET_ITEM(list, k, o);
          }
          out.put(list);
        }
      }
    }
    return result.finish();
  }

  // Piece k of each row, counted from the end when it is negative, or
  // `missing`. None when no row has one.
  py::object pick(std::int64_t k, const py::object& missing) const {
    std::vector<algo::TextPiece> found(static_cast<std::size_t>(rows_));
    std::atomic<bool> some{false};
    turbopan::parallel_run(static_cast<int>(chunks_.size()), [&](int t) {
      const Chunk& chunk = chunks_[static_cast<std::size_t>(t)];
      const algo::TextPiece* piece = chunk.pieces.data();
      std::int64_t i = chunk.lo;
      bool any = false;
      for (const std::int32_t count : chunk.count) {
        algo::TextPiece& to = found[static_cast<std::size_t>(i++)];
        if (count < 0) {
          to = {nullptr, algo::TextPiece::Missing, 0};
          continue;
        }
        const std::int64_t at = k < 0 ? k + count : k;
        if (at >= 0 && at < count) to = piece[at], any = true;
        else to = {nullptr, algo::TextPiece::Missing, 0};
        piece += count;
      }
      if (any) some.store(true, std::memory_order_relaxed);
    });
    bool any = some.load();
    py::array made = text_objects(found.data(), rows_, 1, missing.ptr());
    auto** out = static_cast<PyObject**>(made.mutable_data());
    for (const Chunk& chunk : chunks_) {
      for (const auto& [row, text] : chunk.others) {
        const py::object list = py::reinterpret_steal<py::object>(split_other(text));
        if (!list) throw py::error_already_set();
        const std::int64_t count = PyList_GET_SIZE(list.ptr()), at = k < 0 ? k + count : k;
        if (at < 0 || at >= count) continue;
        any = true;
        Py_SETREF(out[row], Py_NewRef(PyList_GET_ITEM(list.ptr(), at)));
      }
    }
    if (!any) return py::none();
    return made;
  }

  // (every piece in order, how many rows each row becomes)
  py::tuple flat(const py::object& missing) const {
    Buffer counts = output_buffer(rows_, 8);
    auto* n = static_cast<std::int64_t*>(counts.data());
    std::vector<py::object> lists;
    std::int64_t total = 0;
    for (const Chunk& chunk : chunks_) {
      std::int64_t i = chunk.lo;
      std::size_t other = 0;
      for (const std::int32_t count : chunk.count) {
        std::int64_t c = count;
        if (count == kOther) {
          lists.push_back(py::reinterpret_steal<py::object>(split_other(chunk.others[other++].second)));
          if (!lists.back()) throw py::error_already_set();
          c = PyList_GET_SIZE(lists.back().ptr());
        }
        n[i] = std::max<std::int64_t>(c, 1);
        total += n[i++];
      }
    }
    NewObjects result({total});
    if (!result.ok()) throw std::bad_alloc();
    Filler out(result, total);
    TextMaker maker;
    std::size_t list = 0;
    for (const Chunk& chunk : chunks_) {
      const algo::TextPiece* piece = chunk.pieces.data();
      for (const std::int32_t count : chunk.count) {
        if (count == kOther) {
          PyObject* items = lists[list++].ptr();
          for (Py_ssize_t k = 0; k < PyList_GET_SIZE(items); ++k) out.put(Py_NewRef(PyList_GET_ITEM(items, k)));
          if (!PyList_GET_SIZE(items)) out.put(Py_NewRef(missing.ptr()));
        } else if (count <= 0) {
          out.put(Py_NewRef(missing.ptr()));
        } else {
          for (std::int32_t k = 0; k < count; ++k) out.put(maker.make(*piece++));
        }
      }
    }
    return py::make_tuple(result.finish(), buffer_to_numpy(std::move(counts), py::dtype::of<std::int64_t>(), {rows_}));
  }

  // (a column of 0 and 1 for each distinct piece but "", the pieces sorted):
  // whether a row has the piece. Only for ASCII. T: the type of the numbers.
  template <class T>
  py::tuple table() const {
    struct Found {
      std::unordered_map<std::string_view, std::int32_t> number;
      std::vector<std::string_view> names;
      std::vector<std::pair<std::int64_t, std::int32_t>> cells;
    };
    std::vector<Found> found(chunks_.size());
    turbopan::parallel_run(static_cast<int>(chunks_.size()), [&](int t) {
      const Chunk& chunk = chunks_[static_cast<std::size_t>(t)];
      Found& mine = found[static_cast<std::size_t>(t)];
      mine.cells.reserve(chunk.pieces.size());
      struct Recent {
        algo::TextPiece piece{nullptr, -1, 0};
        std::int32_t number = 0;
      };
      std::array<Recent, 256> recent;
      const algo::TextPiece* piece = chunk.pieces.data();
      std::int64_t i = chunk.lo;
      for (const std::int32_t count : chunk.count) {
        for (std::int32_t k = 0; k < count; ++k, ++piece) {
          if (piece->length == 0) continue;
          Recent& r = recent[(piece->hash ^ piece->hash >> 8) & 255];
          if (r.piece.hash != piece->hash || r.piece.length != piece->length ||
              !std::equal(piece->data, piece->data + piece->length, r.piece.data)) {
            const std::string_view name(piece->data, static_cast<std::size_t>(piece->length));
            const auto [at, fresh] = mine.number.try_emplace(name, static_cast<std::int32_t>(mine.names.size()));
            if (fresh) mine.names.push_back(name);
            r = {*piece, at->second};
          }
          mine.cells.emplace_back(i, r.number);
        }
        ++i;
      }
    });
    std::vector<std::string_view> names;
    for (const Found& f : found) names.insert(names.end(), f.names.begin(), f.names.end());
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    const auto width = static_cast<std::int64_t>(names.size());
    Buffer out = output_buffer(rows_ * width, sizeof(T));
    T* to = static_cast<T*>(out.data());
    turbopan::parallel_run(static_cast<int>(chunks_.size()), [&](int t) {
      const Chunk& chunk = chunks_[static_cast<std::size_t>(t)];
      const Found& mine = found[static_cast<std::size_t>(t)];
      for (std::int64_t c = 0; c < width; ++c) std::fill(to + c * rows_ + chunk.lo, to + c * rows_ + chunk.hi, T{0});
      std::vector<std::int64_t> place(mine.names.size());
      for (std::size_t k = 0; k < place.size(); ++k)
        place[k] = std::lower_bound(names.begin(), names.end(), mine.names[k]) - names.begin();
      for (const auto& [row, number] : mine.cells) to[place[static_cast<std::size_t>(number)] * rows_ + row] = T{1};
    });
    py::list labels;
    for (const std::string_view name : names) labels.append(py::str(name.data(), name.size()));
    return py::make_tuple(buffer_to_numpy(std::move(out), py::dtype::of<T>(), {width, rows_}), labels);
  }

 private:
  static constexpr std::int32_t kMissing = -1, kOther = -2;
  struct Chunk {
    std::int64_t lo = 0, hi = 0;
    std::vector<std::int32_t> count;  // of the pieces of a row, or kMissing, or kOther
    std::vector<algo::TextPiece> pieces;
    std::vector<std::pair<std::int64_t, PyObject*>> others;  // rows that are not ASCII
    algo::Arena arena;
  };
  // Writes the objects of a new array one after the other.
  class Filler {
   public:
    Filler(NewObjects& to, std::int64_t n) : to_(to), at_(to.items()), end_(at_ + n) {}
    void put(PyObject* o) {
      if (!o) fail();
      *at_++ = o;
    }
    [[noreturn]] void fail() {  // the array is dropped, and must not hold garbage
      std::fill(at_, end_, nullptr);
      to_.finish();
      throw py::error_already_set();
    }

   private:
    NewObjects& to_;
    PyObject **at_, **end_;
  };

  static void prefetch_object(const void* p) {
#if defined(__GNUC__)
    __builtin_prefetch(p);
#else
    (void)p;
#endif
  }
  static void add(std::vector<algo::TextPiece>& out, const char* data, std::size_t length) {
    std::uint32_t h = 2166136261u;
    for (std::size_t i = 0; i < length; ++i) h = (h ^ static_cast<unsigned char>(data[i])) * 16777619u;
    out.push_back({data, static_cast<std::int32_t>(length), h});
  }
  void split(std::string_view s, std::vector<algo::TextPiece>& out) const {
    std::size_t p = 0;
    if (!at_.empty()) {
      for (std::int64_t k = 0; most_ <= 0 || k < most_; ++k) {
        const std::size_t found = at_.size() == 1 ? s.find(at_[0], p) : s.find(at_, p);
        if (found == std::string_view::npos) break;
        add(out, s.data() + p, found - p);
        p = found + at_.size();
      }
      return add(out, s.data() + p, s.size() - p);
    }
    const auto blank = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f'); };
    for (std::int64_t k = 0;; ++k) {
      while (p < s.size() && blank(s[p])) ++p;
      if (p == s.size()) return;
      std::size_t end = p;
      if (most_ > 0 && k == most_) end = s.size();
      else
        while (end < s.size() && !blank(s[end])) ++end;
      add(out, s.data() + p, end - p);
      if (end == s.size()) return;
      p = end;
    }
  }
  PyObject* split_other(PyObject* text) const {
    const py::object at = at_.empty() ? py::object() : py::object(py::str(at_));
    return PyUnicode_Split(text, at.ptr(), most_ > 0 ? static_cast<Py_ssize_t>(most_) : -1);
  }

  std::string at_;
  std::int64_t most_, rows_ = 0;
  std::vector<Chunk> chunks_;
  bool valid_ = false;
};

// Item k of the list or tuple in each row; `missing` for NaN and where a list
// is too short. None when a row is anything else, or no item is a string: of
// other items pandas may make a column of numbers.
inline py::object pick_items(const py::array& values, std::int64_t k, const py::object& missing) {
  auto* const* data = reinterpret_cast<PyObject* const*>(const_cast<void* const*>(object_data(values, "pick_items")));
  const std::int64_t n = values.size();
  const auto item = [&](PyObject* o) {
    const Py_ssize_t size = PySequence_Fast_GET_SIZE(o), at = k < 0 ? k + size : k;
    return at >= 0 && at < size ? PySequence_Fast_GET_ITEM(o, at) : missing.ptr();
  };
  bool any = false;
  for (std::int64_t i = 0; i < n; ++i) {
    PyObject* o = data[i];
    if (!o) return py::none();
    if (PyList_CheckExact(o) || PyTuple_CheckExact(o)) any = any || PyUnicode_CheckExact(item(o));
    else if (!PyFloat_CheckExact(o) || PyFloat_AS_DOUBLE(o) == PyFloat_AS_DOUBLE(o)) return py::none();
  }
  if (!any) return py::none();
  NewObjects result({n});
  if (!result.ok()) return py::none();
  PyObject** out = result.items();
  for (std::int64_t i = 0; i < n; ++i) out[i] = Py_NewRef(PyFloat_CheckExact(data[i]) ? missing.ptr() : item(data[i]));
  return result.finish();
}

// (the items of all lists in order, how many rows each row becomes): what
// reshape.explode of pandas gives where every row is a list or a scalar that
// is a string, a number or None. None otherwise.
inline py::object explode_lists(const py::array& values, const py::object& missing) {
  auto* const* data = reinterpret_cast<PyObject* const*>(const_cast<void* const*>(object_data(values, "explode_lists")));
  const std::int64_t n = values.size();
  Buffer counts = output_buffer(n, 8);
  auto* c = static_cast<std::int64_t*>(counts.data());
  std::int64_t total = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    PyObject* o = data[i];
    if (!o) return py::none();
    if (PyList_CheckExact(o)) c[i] = std::max<std::int64_t>(PyList_GET_SIZE(o), 1);
    else if (o == Py_None || PyFloat_CheckExact(o) || PyUnicode_CheckExact(o) || PyLong_CheckExact(o)) c[i] = 1;
    else return py::none();
    total += c[i];
  }
  NewObjects result({total});
  if (!result.ok()) return py::none();
  PyObject** out = result.items();
  for (std::int64_t i = 0; i < n; ++i) {
    PyObject* o = data[i];
    if (!PyList_CheckExact(o)) {
      *out++ = Py_NewRef(o);
    } else if (!PyList_GET_SIZE(o)) {
      *out++ = Py_NewRef(missing.ptr());
    } else {
      for (Py_ssize_t k = 0; k < PyList_GET_SIZE(o); ++k) *out++ = Py_NewRef(PyList_GET_ITEM(o, k));
    }
  }
  return py::make_tuple(result.finish(), buffer_to_numpy(std::move(counts), py::dtype::of<std::int64_t>(), {n}));
}

inline void bind_list_kernels(py::module_& m) {
  py::class_<Pieces>(m, "Pieces")
      .def(py::init<const py::array&, const std::string&, std::int64_t>(), py::arg("values"), py::arg("at"), py::arg("most"))
      .def_property_readonly("valid", &Pieces::valid)
      .def_property_readonly("only_ascii", &Pieces::only_ascii)
      .def("__len__", &Pieces::rows)
      .def("any", &Pieces::any)
      .def("lists", &Pieces::lists, py::arg("missing"))
      .def("pick", &Pieces::pick, py::arg("k"), py::arg("missing"))
      .def("flat", &Pieces::flat, py::arg("missing"))
      .def("table", [](const Pieces& p, bool narrow) { return narrow ? p.table<bool>() : p.table<std::int64_t>(); }, py::arg("narrow"));
  m.def("pick_items", &pick_items, py::arg("values"), py::arg("k"), py::arg("missing"));
  m.def("explode_lists", &explode_lists, py::arg("values"), py::arg("missing"));
}

}  // namespace turbopan_py
