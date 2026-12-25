// Python objects row by row: dicts of rows, and series[label] without the
// Python frames in between.
#pragma once

#include <array>
#include <vector>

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

inline void bind_record_kernels(py::module_& m) {
  m.def("make_records", &make_records, py::arg("names"), py::arg("columns"));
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
