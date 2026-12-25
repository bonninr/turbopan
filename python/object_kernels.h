// Bindings for the strings.h kernels over numpy object arrays.
//
// Worker threads read str objects, and take() adjusts reference counts, while
// the calling thread keeps the GIL: no other Python code can run meanwhile.
#pragma once

#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "turbopan/algo.h"
#include "turbopan/parallel.h"
#include "turbopan/strings.h"
#include "memory_kernels.h"
#include "numpy_kernels.h"

namespace turbopan_py {

using turbopan::algo::StrMatch;
using turbopan::algo::StrRef;

inline PyObject*& na_object() {  // pandas.NA, set once at import
  static PyObject* na = nullptr;
  return na;
}

inline bool resolve_object(const void* object, StrRef* out) {
  auto* o = static_cast<PyObject*>(const_cast<void*>(object));
  if (o && PyUnicode_Check(o)) {
#if PY_VERSION_HEX < 0x030C0000
    if (!PyUnicode_IS_READY(o)) return false;
#endif
    *out = StrRef{PyUnicode_DATA(o), static_cast<std::int64_t>(PyUnicode_GET_LENGTH(o)),
                  static_cast<std::int64_t>(PyUnicode_KIND(o))};
    return true;
  }
  *out = StrRef{};
  return !o || o == Py_None || o == na_object() || (PyFloat_Check(o) && PyFloat_AS_DOUBLE(o) != PyFloat_AS_DOUBLE(o));
}

inline const void* const* object_data(const py::array& a, const char* what) {
#ifdef Py_GIL_DISABLED
  throw py::type_error(std::string(what) + ": not available without the GIL");
#endif
  require_contiguous(a, what);
  if (a.ndim() != 1 || a.dtype().kind() != 'O') throw py::type_error(std::string(what) + ": expected a 1-D object array");
  return static_cast<const void* const*>(a.data());
}

// (codes, first row of each group), or None when a value is neither a string
// nor missing. With `other`, its rows follow those of `values`.
inline py::object factorize_objects(const py::array& values, bool sort, const py::object& other) {
  const void* const* data = object_data(values, "factorize_objects");
  std::int64_t n = values.size();
  std::vector<const void*> both;
  if (!other.is_none()) {
    const auto second = py::cast<py::array>(other);
    const void* const* tail = object_data(second, "factorize_objects");
    both.reserve(static_cast<std::size_t>(n + second.size()));
    both.assign(data, data + n);
    both.insert(both.end(), tail, tail + second.size());
    data = both.data();
    n = static_cast<std::int64_t>(both.size());
  }
  Buffer codes = output_buffer(n, 8), first;
  const std::int64_t groups =
      algo::factorize_strings(data, n, resolve_object, sort, static_cast<std::int64_t*>(codes.data()), first);
  if (groups < 0) return py::none();
  return py::make_tuple(buffer_to_numpy(std::move(codes), py::dtype::of<std::int64_t>(), {n}),
                        buffer_to_numpy(std::move(first), py::dtype::of<std::int64_t>(), {groups}));
}

// (build codes, probe codes, build strings are distinct, probe rows without a
// match) for a join on strings, or None when a value is neither a string nor
// missing. A probe row without a match has code -1.
inline py::object match_string_keys(const py::array& build, const py::array& probe) {
  const void* const* b = object_data(build, "match_string_keys");
  const void* const* p = object_data(probe, "match_string_keys");
  const std::int64_t nb = build.size(), np = probe.size();
  Buffer bc = output_buffer(nb, 8), pc = output_buffer(np, 8);
  bool distinct = false;
  std::int64_t unmatched = 0;
  if (nb == 0 || !algo::match_string_keys(b, nb, p, np, resolve_object, static_cast<std::int64_t*>(bc.data()),
                                          static_cast<std::int64_t*>(pc.data()), &distinct, &unmatched))
    return py::none();
  return py::make_tuple(buffer_to_numpy(std::move(bc), py::dtype::of<std::int64_t>(), {nb}),
                        buffer_to_numpy(std::move(pc), py::dtype::of<std::int64_t>(), {np}), distinct, unmatched);
}

inline py::object argsort_objects(const py::array& values, bool ascending, bool na_last) {
  const void* const* data = object_data(values, "argsort_objects");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 8);
  if (!algo::argsort_strings(data, n, resolve_object, ascending, na_last, static_cast<std::int64_t*>(out.data())))
    return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n});
}

// Whether two neighbours in a sorted order are the same text.
inline bool has_ties(const py::array& values, const py::array_t<std::int64_t, py::array::c_style>& order) {
  const void* const* data = object_data(values, "has_ties");
  const std::int64_t n = values.size();
  if (order.ndim() != 1 || order.size() != n) throw py::value_error("has_ties: bad order");
  const std::int64_t* at = order.data();
  StrRef before;
  for (std::int64_t i = 0; i < n; ++i) {
    StrRef s;
    if (at[i] < 0 || at[i] >= n) throw py::value_error("has_ties: bad order");
    if (!resolve_object(data[at[i]], &s)) return true;
    if (i && !s.missing() && !before.missing() && s.length == before.length && s.width == before.width &&
        std::memcmp(s.data, before.data, static_cast<std::size_t>(s.length) * static_cast<std::size_t>(s.width)) == 0)
      return true;
    before = s;
  }
  return false;
}

inline double repeated_share(const py::array& values) {
  return algo::repeated_share(object_data(values, "repeated_share"), values.size());
}

// (lengths, number missing), or None.
inline py::object str_len(const py::array& values) {
  const void* const* data = object_data(values, "str_len");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 8);
  std::int64_t missing = 0;
  if (!algo::string_lengths(data, n, resolve_object, static_cast<std::int64_t*>(out.data()), &missing))
    return py::none();
  return py::make_tuple(buffer_to_numpy(std::move(out), py::dtype::of<std::int64_t>(), {n}), missing);
}

inline py::object str_isna(const py::array& values) {
  const void* const* data = object_data(values, "str_isna");
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 1);
  if (!algo::missing_strings(data, n, resolve_object, static_cast<std::uint8_t*>(out.data()))) return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<bool>(), {n});
}

inline py::object str_match(const py::array& values, int op, const py::str& needle, bool missing) {
  const void* const* data = object_data(values, "str_match");
  if (op < 0 || op > 3) throw py::value_error("str_match: unknown op");
  StrRef ref;
  if (!resolve_object(needle.ptr(), &ref)) return py::none();
  const std::int64_t n = values.size();
  Buffer out = output_buffer(n, 1);
  if (!algo::match_strings(static_cast<StrMatch>(op), data, n, resolve_object, ref, missing ? 1 : 0,
                           static_cast<std::uint8_t*>(out.data())))
    return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<bool>(), {n});
}

inline py::object str_equal(const py::array& a, const py::array& b, bool missing) {
  const void* const* pa = object_data(a, "str_equal");
  const void* const* pb = object_data(b, "str_equal");
  const std::int64_t n = a.size();
  if (b.size() != n) throw py::value_error("str_equal: length mismatch");
  Buffer out = output_buffer(n, 1);
  if (!algo::equal_strings(pa, pb, n, resolve_object, missing ? 1 : 0, static_cast<std::uint8_t*>(out.data())))
    return py::none();
  return buffer_to_numpy(std::move(out), py::dtype::of<bool>(), {n});
}

// Adds references from several threads. Counts gather per object first, so
// that a popular object does not bounce between cores.
class RefAdder {
 public:
  ~RefAdder() {
    for (Entry& e : cache_) flush(e);
  }
  void add(PyObject* o) {
    if (!o) return;
    Entry& e = cache_[slot(reinterpret_cast<std::uintptr_t>(o))];
    if (e.object != o) {
      flush(e);
      e.object = o;
    }
    ++e.count;
  }

 private:
  static constexpr std::size_t kSize = 4096;  // 64 KB: a column of a few thousand distinct strings
  static std::size_t slot(std::uintptr_t o) { return ((o >> 4) ^ (o >> 16)) & (kSize - 1); }
  struct Entry {
    PyObject* object = nullptr;
    std::int64_t count = 0;
  };
  static void flush(Entry& e) {
    if (e.count == 0) return;
#ifndef Py_GIL_DISABLED
#if PY_VERSION_HEX >= 0x030C0000
    if (!_Py_IsImmortal(e.object))
#endif
    {
      using Count = decltype(e.object->ob_refcnt);
      std::atomic_ref<Count>(e.object->ob_refcnt).fetch_add(static_cast<Count>(e.count), std::memory_order_relaxed);
    }
#endif
    e.count = 0;
  }
  Entry cache_[kSize];
};

// The references of an object array, given back from several threads. An
// object that nobody else holds is left to the thread that has the GIL.
class RefDropper {
 public:
  explicit RefDropper(std::vector<PyObject*>& last) : last_(last) {}
  ~RefDropper() {
    for (Entry& e : cache_) flush(e);
  }
  void drop(PyObject* o) {
    if (!o) return;
    Entry& e = cache_[((reinterpret_cast<std::uintptr_t>(o) >> 4) ^ (reinterpret_cast<std::uintptr_t>(o) >> 16)) & (kSize - 1)];
    if (e.object != o) {
      flush(e);
      e.object = o;
    }
    ++e.count;
  }

 private:
  static constexpr std::size_t kSize = 4096;
  struct Entry {
    PyObject* object = nullptr;
    std::int64_t count = 0;
  };
  void flush(Entry& e) {
    if (e.count == 0) return;
#ifndef Py_GIL_DISABLED
#if PY_VERSION_HEX >= 0x030C0000
    if (!_Py_IsImmortal(e.object))
#endif
    {
      using Count = decltype(e.object->ob_refcnt);
      const auto count = static_cast<Count>(e.count);
      if (std::atomic_ref<Count>(e.object->ob_refcnt).fetch_sub(count, std::memory_order_acq_rel) == count) last_.push_back(e.object);
    }
#endif
    e.count = 0;
  }
  std::vector<PyObject*>& last_;
  Entry cache_[kSize];
};

inline void drop_objects(PyObject** items, std::int64_t n) {
#ifndef Py_GIL_DISABLED
  if (n >= 1 << 15) {
    const int tasks = static_cast<int>(std::min<std::int64_t>(turbopan::num_threads(), n >> 14));
    std::vector<std::vector<PyObject*>> last(static_cast<std::size_t>(tasks));
    turbopan::parallel_run(tasks, [&](int t) {
      RefDropper refs(last[static_cast<std::size_t>(t)]);
      for (std::int64_t i = n * t / tasks, end = n * (t + 1) / tasks; i < end; ++i) refs.drop(items[i]);
    });
    for (const auto& objects : last)
      for (PyObject* o : objects) {
        Py_SET_REFCNT(o, 1);
        Py_DECREF(o);
      }
    return;
  }
#endif
  for (std::int64_t i = 0; i < n; ++i) Py_XDECREF(items[i]);
}

// A new object array whose items are about to be written, all of them. From
// finish() on they are references that the array holds; without that they are not.
class NewObjects {
 public:
  explicit NewObjects(std::vector<py::ssize_t> shape) : shape_(std::move(shape)), count_(1) {
    for (const py::ssize_t s : shape_) count_ *= s;
    held_ = std::make_unique<Held>(Held{turbopan::Buffer(static_cast<std::size_t>(count_) * sizeof(PyObject*)), count_});
  }
  NewObjects(const NewObjects&) = delete;
  NewObjects& operator=(const NewObjects&) = delete;

  PyObject** items() { return static_cast<PyObject**>(held_->memory.data()); }
  py::array finish() {
    if (!count_) return py::array(py::dtype("O"), shape_);
    PyObject** at = items();
    const py::capsule owner(held_.release(), "turbopan.objects", [](void* p) {
      const std::unique_ptr<Held> held(static_cast<Held*>(p));
      drop_objects(static_cast<PyObject**>(held->memory.data()), held->count);
    });
    return py::array(py::dtype("O"), shape_, at, owner);
  }

 private:
  struct Held {
    turbopan::Buffer memory;
    std::int64_t count;
  };
  std::vector<py::ssize_t> shape_;
  std::int64_t count_;
  std::unique_ptr<Held> held_;
};

// Takes along the last axis of a 1-D or 2-D object array; -1 gives `fill`
// when allow_fill is set. Returns (status, result) like take().
inline py::tuple take_objects(const py::array& src, const Int64Array& idx, const py::object& fill, bool allow_fill) {
#ifdef Py_GIL_DISABLED
  throw py::type_error("take_objects: not available without the GIL");
#endif
  require_contiguous(src, "take_objects");
  if (src.dtype().kind() != 'O') throw py::type_error("take_objects: expected an object array");
  if (src.ndim() < 1 || src.ndim() > 2 || idx.ndim() != 1) throw py::value_error("take_objects: unsupported shape");
  const std::int64_t rows = src.ndim() == 2 ? src.shape(0) : 1;
  const std::int64_t n_src = src.shape(src.ndim() - 1), n = idx.size();
  std::vector<py::ssize_t> shape;
  if (src.ndim() == 2) shape.push_back(rows);
  shape.push_back(n);
  NewObjects result(shape);
  PyObject* fill_ptr = fill.ptr();
  const auto status = algo::take(src.data(), sizeof(PyObject*), rows, n_src, idx.data(), n, allow_fill, &fill_ptr, result.items());
  if (status == algo::TakeStatus::OutOfBounds) return py::make_tuple(2, py::none());
  auto** out = result.items();
  turbopan::parallel_for(rows * n, 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
    RefAdder refs;
    for (std::int64_t i = lo; i < hi; ++i) refs.add(out[i]);
  });
  return py::make_tuple(static_cast<int>(status), result.finish());
}

// Keeps the masked positions along the last axis of several 1-D or 2-D arrays
// of 8-byte items, objects too, in one pass over the rows. None for those that
// it cannot take.
inline py::list filter_arrays(const py::list& arrays, const py::array& mask) {
  struct Taken {
    std::size_t place;
    py::array src;
    std::int64_t rows;
    std::size_t first;  // of its columns
    std::unique_ptr<NewObjects> objects;
    turbopan::Buffer numbers;
  };
  const std::uint8_t* m = mask_data(mask);
  const std::int64_t n = mask.size();
  py::list out;
  std::vector<Taken> taken;
  std::vector<algo::Filter8> columns;
  bool objects = false;
  for (std::size_t k = 0; k < arrays.size(); ++k) {
    out.append(py::none());
    if (!py::isinstance<py::array>(arrays[k])) continue;
    auto a = arrays[k].cast<py::array>();
    const char kind = a.dtype().kind();
    if (!(a.flags() & py::array::c_style) || a.ndim() < 1 || a.ndim() > 2 || a.itemsize() != 8 || kind == 'V' || !n) continue;
#ifdef Py_GIL_DISABLED
    if (kind == 'O') continue;
#endif
    if (a.shape(a.ndim() - 1) != n) throw py::value_error("filter_arrays: length mismatch");
    const std::int64_t rows = a.ndim() == 2 ? a.shape(0) : 1;
    if (!rows) continue;
    objects |= kind == 'O';
    taken.push_back({k, a, rows, columns.size(), nullptr, {}});
    for (std::int64_t r = 0; r < rows; ++r) columns.push_back({static_cast<const std::int64_t*>(a.data()) + r * n, kind == 'O', nullptr});
  }
  if (taken.empty()) return out;
  const auto shape_of = [](const Taken& x, std::int64_t kept) {
    std::vector<py::ssize_t> shape;
    if (x.src.ndim() == 2) shape.push_back(x.rows);
    shape.push_back(kept);
    return shape;
  };
  const auto allocate = [&](std::int64_t kept) {
    for (Taken& x : taken) {
      std::int64_t* to = nullptr;
      if (columns[x.first].visit) {
        x.objects = std::make_unique<NewObjects>(shape_of(x, kept));
        to = reinterpret_cast<std::int64_t*>(x.objects->items());
      } else {
        x.numbers = output_buffer(x.rows * kept, 8);
        to = static_cast<std::int64_t*>(x.numbers.data());
      }
      for (std::int64_t r = 0; r < x.rows; ++r) columns[x.first + static_cast<std::size_t>(r)].out = to + r * kept;
    }
    return true;
  };
  const auto make_visitor = []() -> algo::Filter8Visitor {
    return [refs = std::make_shared<RefAdder>()](const std::int64_t* kept, std::int64_t count) {
      for (std::int64_t i = 0; i < count; ++i) refs->add(reinterpret_cast<PyObject*>(kept[i]));
    };
  };
  std::int64_t kept = 0;
  if (objects) {  // the GIL stays: other threads count references without atomics
    kept = algo::filter8(columns, m, n, allocate, make_visitor);
  } else {
    py::gil_scoped_release nogil;
    kept = algo::filter8(columns, m, n, allocate, make_visitor);
  }
  if (kept < 0) return out;
  for (Taken& x : taken)
    out[x.place] = x.objects ? x.objects->finish() : buffer_to_numpy(std::move(x.numbers), x.src.dtype(), shape_of(x, kept));
  return out;
}

inline void bind_object_kernels(py::module_& m) {
  m.def("filter_arrays", &filter_arrays, py::arg("arrays"), py::arg("mask"));
  m.def("set_na", [](const py::object& na) { na_object() = py::object(na).release().ptr(); });
  m.def("factorize_objects", &factorize_objects, py::arg("values"), py::arg("sort") = false,
        py::arg("other") = py::none());
  m.def("match_string_keys", &match_string_keys, py::arg("build"), py::arg("probe"));
  m.def("has_ties", &has_ties, py::arg("values"), py::arg("order"));
  m.def("argsort_objects", &argsort_objects, py::arg("values"), py::arg("ascending") = true, py::arg("na_last") = true);
  m.def("repeated_share", &repeated_share, py::arg("values"));
  m.def("str_len", &str_len, py::arg("values"));
  m.def("str_isna", &str_isna, py::arg("values"));
  m.def("str_match", &str_match, py::arg("values"), py::arg("op"), py::arg("needle"), py::arg("missing") = false);
  m.def("str_equal", &str_equal, py::arg("a"), py::arg("b"), py::arg("missing") = false);
  m.def("take_objects", &take_objects, py::arg("src"), py::arg("indices"), py::arg("fill") = py::none(),
        py::arg("allow_fill") = false);
}

}  // namespace turbopan_py
