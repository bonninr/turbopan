// Python objects row by row: dicts of rows, and series[label] without the
// Python frames in between.
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#include "object_kernels.h"
#include "small_steps.h"

namespace turbopan_py {

// [dict(zip(names, row)) for row in zip(*columns)], where the names differ and
// the columns are lists of one length.
inline py::list make_records(const py::list& names, const py::list& columns) {
  const std::size_t width = names.size();
  if (columns.size() != width || !width) throw py::value_error("make_records: a column for each name");
  const auto n = static_cast<Py_ssize_t>(py::len(columns[0]));
  for (const auto& column : columns)
    if (!PyList_CheckExact(column.ptr()) || PyList_GET_SIZE(column.ptr()) != n) throw py::value_error("make_records: expected lists of one length");
  std::vector<PyObject*> keys, lists;
  for (std::size_t k = 0; k < width; ++k) keys.push_back(names[k].ptr()), lists.push_back(columns[k].ptr());
  py::list out(static_cast<std::size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    Held row(PyDict_New());
    if (!row) throw py::error_already_set();
    for (std::size_t k = 0; k < width; ++k)
      if (PyDict_SetItem(row.get(), keys[k], PyList_GET_ITEM(lists[k], i)) < 0) throw py::error_already_set();
    PyList_SET_ITEM(out.ptr(), i, row.release());
  }
  return out;
}

struct RowTypes {
  PyTypeObject* manager = nullptr;  // SingleBlockManager
  PyObject* config = nullptr;  // the dict of the options future.*
  PyObject* option = PyUnicode_InternFromString("python_scalars");
  PyObject* axes = PyUnicode_InternFromString("axes");
  PyObject* blocks = PyUnicode_InternFromString("blocks");
  PyObject* values = PyUnicode_InternFromString("values");
  PyObject* data = PyUnicode_InternFromString("_data");
  PyObject* inner = PyUnicode_InternFromString("_ndarray");
};
inline RowTypes& row_types() {
  static auto* const types = new RowTypes;
  return *types;
}

// Where the labels of the indexes that were asked last lie. An index never
// changes its labels, and a weak reference tells whether it is still there.
struct LabelPlaces {
  static constexpr Py_ssize_t kMost = 256;
  struct Known {
    PyObject* index = nullptr;    // borrowed: only compared
    PyObject* alive = nullptr;    // a weak reference to it
    PyObject* places = nullptr;   // label -> place; null where the index is not taken
    int asked = 0;
  };
  std::array<Known, 4> known;
  std::size_t next = 0;

  static bool is_alive(const Known& k) {
#if PY_VERSION_HEX >= 0x030D0000
    PyObject* o = nullptr;
    if (PyWeakref_GetRef(k.alive, &o) < 0) PyErr_Clear();
    Py_XDECREF(o);
    return o == k.index;
#else
    return PyWeakref_GET_OBJECT(k.alive) == k.index;
#endif
  }
  Known* find(PyObject* index) {
    for (Known& k : known)
      if (k.index == index) {
        if (is_alive(k)) return &k;
        k.index = nullptr;
      }
    return nullptr;
  }
};
inline LabelPlaces& label_places() {
  static auto* const places = new LabelPlaces;
  return *places;
}

// label -> place of an Index of different strings, or null without an error
// where it has other labels or many.
inline PyObject* places_of(PyObject* index) {
  const auto& types = row_types();
  if (Py_TYPE(index) != small_types().index) return nullptr;
  Held data(PyObject_GetAttr(index, types.data));
  Held inner(data && !is_ndarray(data.get()) ? PyObject_GetAttr(data.get(), types.inner) : nullptr);
  PyObject* values = inner ? inner.get() : data.get();
  if (!values || !is_ndarray(values)) return PyErr_Clear(), nullptr;
  const auto* a = py::detail::array_proxy(values);
  if (a->nd != 1 || a->dimensions[0] > LabelPlaces::kMost || py::reinterpret_borrow<py::array>(values).dtype().kind() != 'O') return nullptr;
  const Py_ssize_t n = a->dimensions[0];
  Held places(PyDict_New());
  if (!places) return PyErr_Clear(), nullptr;
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* label = *reinterpret_cast<PyObject* const*>(a->data + i * a->strides[0]);
    if (!label || !PyUnicode_CheckExact(label)) return nullptr;
    const Held place(PyLong_FromSsize_t(i));
    if (!place || PyDict_SetItem(places.get(), label, place.get()) < 0) return PyErr_Clear(), nullptr;
  }
  return PyDict_GET_SIZE(places.get()) == n ? places.release() : nullptr;
}

// Series.__getitem__ of a label that is a string, for numpy values. An index
// is learned when it is asked for the second time.
extern "C" inline PyObject* step_item(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  const auto& types = row_types();
  if (count != 2 || words || Py_TYPE(args[0]) != small_types().series || !PyUnicode_CheckExact(args[1])) Py_RETURN_NOTIMPLEMENTED;
#ifdef Py_GIL_DISABLED
  Py_RETURN_NOTIMPLEMENTED;
#endif
  const Held manager(PyObject_GenericGetAttr(args[0], small_names().mgr));
  if (!manager || Py_TYPE(manager.get()) != types.manager) return PyErr_Clear(), Py_NewRef(Py_NotImplemented);
  const Held axes(PyObject_GetAttr(manager.get(), types.axes));
  if (!axes || !PyList_CheckExact(axes.get()) || PyList_GET_SIZE(axes.get()) != 1) return PyErr_Clear(), Py_NewRef(Py_NotImplemented);
  PyObject* index = PyList_GET_ITEM(axes.get(), 0);
  LabelPlaces& places = label_places();
  LabelPlaces::Known* known = places.find(index);
  if (!known) {
    known = &places.known[places.next];
    places.next = (places.next + 1) % places.known.size();
    PyObject* alive = PyWeakref_NewRef(index, nullptr);
    if (!alive) return PyErr_Clear(), Py_NewRef(Py_NotImplemented);
    known->index = index, known->asked = 1;
    Py_XDECREF(std::exchange(known->alive, alive));
    Py_XDECREF(std::exchange(known->places, nullptr));
    Py_RETURN_NOTIMPLEMENTED;
  }
  if (known->asked == 1) {
    known->asked = 2;
    known->places = places_of(index);
  }
  if (!known->places) Py_RETURN_NOTIMPLEMENTED;
  PyObject* place = PyDict_GetItemWithError(known->places, args[1]);
  if (!place) return PyErr_Clear(), Py_NewRef(Py_NotImplemented);
  const Held blocks(PyObject_GetAttr(manager.get(), types.blocks));
  if (!blocks || !PyTuple_CheckExact(blocks.get()) || PyTuple_GET_SIZE(blocks.get()) != 1) return PyErr_Clear(), Py_NewRef(Py_NotImplemented);
  const Held values(PyObject_GetAttr(PyTuple_GET_ITEM(blocks.get(), 0), types.values));
  if (!values || !is_ndarray(values.get()) || py::detail::array_proxy(values.get())->nd != 1) return PyErr_Clear(), Py_NewRef(Py_NotImplemented);
  if (py::reinterpret_borrow<py::array>(values.get()).dtype().kind() != 'O' && PyDict_GetItemWithError(types.config, types.option) != Py_False)
    return PyErr_Clear(), Py_NewRef(Py_NotImplemented);
  return PySequence_GetItem(values.get(), PyLong_AsSsize_t(place));
}

// (the values of dicts with string keys as an object array of a row for each
// key, the keys in the order in which they first come); NaN where a dict has no
// such key. None when a record is not a dict or a key not a string.
inline py::object record_grid(const py::list& records, const py::object& missing) {
  const Py_ssize_t n = PyList_GET_SIZE(records.ptr());
  py::list keys;
  py::dict places;
  std::vector<PyObject*> order;  // borrowed from keys
  bool even = true;              // every record has the keys of the first, in its order
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* record = PyList_GET_ITEM(records.ptr(), i);
    if (!PyDict_CheckExact(record)) return py::none();
    PyObject *key = nullptr, *value = nullptr;
    Py_ssize_t at = 0;
    std::size_t k = 0;
    for (; PyDict_Next(record, &at, &key, &value); ++k) {
      if (k < order.size() && order[k] == key) continue;
      if (!PyUnicode_CheckExact(key)) return py::none();
      PyObject* place = PyDict_GetItemWithError(places.ptr(), key);
      if (!place) {
        if (PyErr_Occurred()) throw py::error_already_set();
        if (i) even = false;
        const Held made(PyLong_FromSize_t(order.size()));
        if (!made || PyDict_SetItem(places.ptr(), key, made.get()) < 0) throw py::error_already_set();
        keys.append(py::reinterpret_borrow<py::object>(key));
        order.push_back(key);
      } else if (PyLong_AsSize_t(place) != k) {
        even = false;
      }
    }
    even = even && k == order.size();
  }
  const auto width = static_cast<Py_ssize_t>(order.size());
  NewObjects result({width, n});
  if (!result.ok()) return py::none();
  PyObject** out = result.items();
  if (!even) std::fill(out, out + width * n, missing.ptr());
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject *key = nullptr, *value = nullptr;
    Py_ssize_t at = 0, k = 0;
    for (PyObject* record = PyList_GET_ITEM(records.ptr(), i); PyDict_Next(record, &at, &key, &value); ++k) {
      const Py_ssize_t row = even || (k < width && order[static_cast<std::size_t>(k)] == key) ? k : PyLong_AsSsize_t(PyDict_GetItemWithError(places.ptr(), key));
      out[row * n + i] = value;
    }
  }
  for (Py_ssize_t i = 0; i < width * n; ++i) Py_INCREF(out[i]);
  return py::make_tuple(result.finish(), keys);
}

// A copy of a contiguous array of numbers or objects, on several threads.
inline py::object copy_array(const py::array& values) {
  const auto bytes = static_cast<std::int64_t>(values.nbytes());
  const auto* from = static_cast<const char*>(values.data());
  const std::vector<py::ssize_t> shape(values.shape(), values.shape() + values.ndim());
  if (!(values.flags() & py::array::c_style)) return py::none();
  constexpr std::int64_t kPiece = 1 << 18;
  if (values.dtype().kind() == 'O') {
#ifdef Py_GIL_DISABLED
    return py::none();
#endif
    NewObjects result(shape);
    if (!result.ok()) return py::none();
    PyObject** out = result.items();
    turbopan::parallel_for(values.size(), 1 << 14, [&](std::int64_t lo, std::int64_t hi) {
      std::memcpy(static_cast<void*>(out + lo), from + lo * 8, static_cast<std::size_t>(hi - lo) * 8);
      RefAdder refs;
      for (std::int64_t i = lo; i < hi; ++i) refs.add(out[i]);
    });
    return result.finish();
  }
  py::array out(values.dtype(), shape);
  auto* to = static_cast<char*>(out.mutable_data());
  {
    py::gil_scoped_release nogil;
    turbopan::parallel_for((bytes + kPiece - 1) / kPiece, 1, [&](std::int64_t lo, std::int64_t hi) {
      std::memcpy(to + lo * kPiece, from + lo * kPiece, static_cast<std::size_t>(std::min(hi * kPiece, bytes) - lo * kPiece));
    });
  }
  return out;
}

// The items of a 1-D array one after the other, each made when it is asked
// for, as map(values.item, range(values.size)) gives them.
struct Items {
  PyObject_HEAD
  PyObject* values;
  const char* data;
  Py_ssize_t at, size, step;
  char kind;  // f, i, h (int32), b, O, or 0 for those that numpy makes
};

inline PyObject* items_next(PyObject* self) {
  auto* it = reinterpret_cast<Items*>(self);
  if (!it->values) return nullptr;
  if (it->at >= it->size) {
    Py_CLEAR(it->values);
    return nullptr;
  }
  const char* const p = it->data + it->at * it->step;
  const Py_ssize_t at = it->at++;
  switch (it->kind) {
    case 'f': return PyFloat_FromDouble(*reinterpret_cast<const double*>(p));
    case 'i': return PyLong_FromLongLong(*reinterpret_cast<const std::int64_t*>(p));
    case 'h': return PyLong_FromLong(*reinterpret_cast<const std::int32_t*>(p));
    case 'b': return PyBool_FromLong(*reinterpret_cast<const bool*>(p));
    case 'O': {
      PyObject* o = *reinterpret_cast<PyObject* const*>(p);
      return Py_NewRef(o ? o : Py_None);
    }
    default: {
      static PyObject* const item = PyUnicode_InternFromString("item");
      const Held place(PyLong_FromSsize_t(at));
      return place ? PyObject_CallMethodOneArg(it->values, item, place.get()) : nullptr;
    }
  }
}

inline PyTypeObject* items_type() {
  static PyTypeObject* const type = [] {
    static PyType_Slot slots[] = {
        {Py_tp_iter, reinterpret_cast<void*>(PyObject_SelfIter)},
        {Py_tp_iternext, reinterpret_cast<void*>(items_next)},
        {Py_tp_dealloc, reinterpret_cast<void*>(+[](PyObject* self) {
           PyTypeObject* const type = Py_TYPE(self);
           Py_XDECREF(reinterpret_cast<Items*>(self)->values);
           type->tp_free(self);
           Py_DECREF(type);
         })},
        {0, nullptr}};
    static PyType_Spec spec = {"turbopan._core.Items", sizeof(Items), 0, Py_TPFLAGS_DEFAULT, slots};
    PyObject* made = PyType_FromSpec(&spec);
    if (!made) throw py::error_already_set();
    return reinterpret_cast<PyTypeObject*>(made);
  }();
  return type;
}

inline py::object items(const py::array& values) {
  if (values.ndim() != 1) throw py::value_error("items: expected one dimension");
  auto* it = PyObject_New(Items, items_type());
  if (!it) throw py::error_already_set();
  it->values = values.inc_ref().ptr();
  it->data = static_cast<const char*>(values.data());
  it->at = 0, it->size = values.shape(0), it->step = values.strides(0);
  const char kind = values.dtype().kind();
  const auto width = values.itemsize();
  const bool aligned = values.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_, native = values.dtype().byteorder() == '=' || values.dtype().byteorder() == '|';
  it->kind = 0;
  if (aligned && native) {
    if (kind == 'f' && width == 8) it->kind = 'f';
    if (kind == 'i' && width == 8) it->kind = 'i';
    if (kind == 'i' && width == 4) it->kind = 'h';
    if (kind == 'b') it->kind = 'b';
    if (kind == 'O') it->kind = 'O';
  }
  return py::reinterpret_steal<py::object>(reinterpret_cast<PyObject*>(it));
}

// Whether every item of a list is a str, float, int, bool or None itself.
inline bool only_plain(const py::list& values) {
  for (Py_ssize_t i = 0; i < PyList_GET_SIZE(values.ptr()); ++i) {
    PyObject* o = PyList_GET_ITEM(values.ptr(), i);
    if (!PyUnicode_CheckExact(o) && !PyFloat_CheckExact(o) && !PyLong_CheckExact(o) && !PyBool_Check(o) && o != Py_None) return false;
  }
  return true;
}

inline void bind_record_kernels(py::module_& m) {
  m.def("make_records", &make_records, py::arg("names"), py::arg("columns"));
  m.def("record_grid", &record_grid, py::arg("records"), py::arg("missing"));
  m.def("copy_array", &copy_array, py::arg("values"));
  m.def("items", &items, py::arg("values"));
  m.def("only_plain", &only_plain, py::arg("values"));
  static PyMethodDef item = {"step_item", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(step_item)), METH_FASTCALL | METH_KEYWORDS, nullptr};
  PyObject* made = PyCFunction_New(&item, nullptr);
  if (!made) throw py::error_already_set();
  m.attr("step_item") = py::reinterpret_steal<py::object>(made);
  // SingleBlockManager and the dict of the options future.*
  m.def("row_types", [](const py::type& manager, const py::dict& config) {
    row_types().manager = reinterpret_cast<PyTypeObject*>(Py_NewRef(manager.ptr()));
    row_types().config = Py_NewRef(config.ptr());
  });
}

}  // namespace turbopan_py
