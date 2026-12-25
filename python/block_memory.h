// Who can reach the memory of a pandas block.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "buffer_capsule.h"

namespace turbopan_py {

namespace py = pybind11;

inline bool is_ndarray(PyObject* x) { return x && Py_TYPE(x) == py::detail::npy_api::get().PyArray_Type_; }
inline PyObject* array_base(PyObject* a) { return py::detail::array_proxy(a)->base; }

// The array that has the memory of an array: itself, or the one it views.
inline PyObject* array_owner(PyObject* a) {
  for (PyObject* base = array_base(a); is_ndarray(base); base = array_base(a)) a = base;
  return a;
}

// (id of the owner, address, length) of the values of a 1-D block, or of row
// `place` of a 2-D one's.
inline py::tuple column_key(const py::array& values, std::int64_t place) {
  const char* data = static_cast<const char*>(values.data());
  if (values.ndim() == 2) data += place * values.strides(0);
  return py::make_tuple(reinterpret_cast<std::uintptr_t>(array_owner(values.ptr())),
                        reinterpret_cast<std::uintptr_t>(data), values.shape(values.ndim() - 1));
}

inline py::object memory_owner(const py::array& values) {
  return py::reinterpret_borrow<py::object>(array_owner(values.ptr()));
}

// Adds up the references to arrays that pandas blocks account for.
class KnownReferences {
 public:
  // An object that `holders` blocks hold, or an Index (not `exact`: what else
  // an Index does with its array is its own affair, as it never writes there).
  // False when some other reference to it exists or its arrays are unknown.
  bool follow(PyObject* values, Py_ssize_t holders, bool exact) {
    if (is_ndarray(values)) return array(values, holders, exact);
    if (exact && Py_REFCNT(values) != holders) return false;
    // turbopan's flat text: buffers of its own, and the objects once made.
    if (PyObject* made = inner(values, "_mat")) return made == Py_None || follow(made, 1, exact);
    if (PyObject* items = inner(values, "_ndarray")) return array(items, 1, exact);
    if (PyObject* mask = inner(values, "_mask")) {
      PyObject* data = inner(values, "_data");
      return data && array(mask, 1, exact) && array(data, 1, exact);
    }
    return inner(values, "_pa_array") != nullptr;  // Arrow data never changes
  }

  bool complete() const {
    return std::all_of(owners_.begin(), owners_.end(), [](const Known& o) {
             return Py_REFCNT(o.array) == o.known && has_memory(o.array);
           }) &&
           std::all_of(views_.begin(), views_.end(),
                       [](const Known& v) { return !v.exact || Py_REFCNT(v.array) == v.known; });
  }

 private:
  struct Known {
    PyObject* array;
    Py_ssize_t known;
    bool exact;
  };

  static Known& find(std::vector<Known>& all, PyObject* array) {
    auto at = std::find_if(all.begin(), all.end(), [&](const Known& k) { return k.array == array; });
    if (at == all.end()) at = all.insert(at, {array, 0, true});
    return *at;
  }

  bool array(PyObject* a, Py_ssize_t holders, bool exact) {
    if (!is_ndarray(a)) return false;
    if (PyArray_size(a) == 0) return true;
    PyObject* owner = array_owner(a);
    Known& memory = find(owners_, owner);
    if (a == owner) {
      memory.known += holders;
      return exact;
    }
    if (array_base(a) != owner) return false;
    // Several date columns can hold one view.
    Known& view = find(views_, a);
    if (!view.known) ++memory.known;
    view.known += holders;
    view.exact = view.exact && exact;
    return true;
  }

  static Py_ssize_t PyArray_size(PyObject* a) {
    const auto* p = py::detail::array_proxy(a);
    Py_ssize_t size = 1;
    for (int d = 0; d < p->nd; ++d) size *= p->dimensions[d];
    return size;
  }

  // The attribute, which the object goes on holding; null if it has none.
  static PyObject* inner(PyObject* x, const char* name) {
    PyObject* found = PyObject_GetAttrString(x, name);
    if (!found) PyErr_Clear();
    else Py_DECREF(found);
    return found;
  }

  // Whether the array came with the memory, and nobody else has it.
  static bool has_memory(PyObject* array) {
    PyObject* base = array_base(array);
    if (!base) return (py::detail::array_proxy(array)->flags & py::detail::npy_api::NPY_ARRAY_OWNDATA_) != 0;
    if (PyCapsule_CheckExact(base)) return PyCapsule_IsValid(base, kBufferCapsule) || PyCapsule_IsValid(base, kObjectsCapsule);
    if (PyMemoryView_Check(base)) {  // unpickled
      if (Py_REFCNT(base) != 1) return false;
      base = PyMemoryView_GET_BUFFER(base)->obj;
    }
    return base && (PyBytes_CheckExact(base) || (PyByteArray_CheckExact(base) && Py_REFCNT(base) == 1));
  }

  std::vector<Known> owners_, views_;
};

// What a weak reference points to; null if that is gone.
inline py::object referent(py::handle ref) {
  PyObject* target = nullptr;
#if PY_VERSION_HEX >= 0x030D0000
  if (PyWeakref_GetRef(ref.ptr(), &target) < 0) throw py::error_already_set();
#else
  target = PyWeakref_GetObject(ref.ptr());
  if (target == Py_None) target = nullptr;
  Py_XINCREF(target);
#endif
  return py::reinterpret_steal<py::object>(target);
}

// Takes the references to objects that are gone out of a list, as pandas does
// itself after some hundred of them: every look at the list goes past them.
inline void drop_dead(const py::list& references) {
  py::list alive;
  for (const py::handle ref : references)
    if (referent(ref)) alive.append(ref);
  if (PyList_SetSlice(references.ptr(), 0, PyList_GET_SIZE(references.ptr()), alive.ptr()) < 0) throw py::error_already_set();
}

// Whether nothing but the pandas blocks (and Indexes) that share the `refs` of
// `block` can reach its memory. It then changes only after pandas looked at
// `refs`.
inline bool only_in_blocks(const py::object& block) {
#ifdef Py_GIL_DISABLED
  return false;  // reference counts are not exact there
#else
  static PyObject* const block_type = py::object(py::module_::import("pandas._libs.internals").attr("Block")).release().ptr();
  struct Held {
    PyObject* values;
    Py_ssize_t holders;
    bool exact;
  };
  std::vector<Held> held;
  const py::object refs = block.attr("refs");
  if (refs.is_none()) return false;
  const auto blocks = refs.attr("referenced_blocks").cast<py::list>();
  std::size_t dead = 0;
  for (const py::handle ref : blocks) {
    const py::object holder = referent(ref);
    if (!holder) {
      ++dead;
      continue;
    }
    const bool exact = PyObject_TypeCheck(holder.ptr(), reinterpret_cast<PyTypeObject*>(block_type)) != 0;
    const py::object values = holder.attr(exact ? "values" : "_data");
    const auto at = std::find_if(held.begin(), held.end(), [&](const Held& h) { return h.values == values.ptr(); });
    if (at == held.end()) held.push_back({values.ptr(), 1, exact});
    else at->holders += 1, at->exact = at->exact && exact;
  }
  if (dead > 16) drop_dead(blocks);
  KnownReferences known;
  for (const Held& h : held)
    if (!known.follow(h.values, h.holders, h.exact)) return false;
  return !held.empty() && known.complete();
#endif
}

inline void bind_block_memory(py::module_& m) {
  m.def("column_key", &column_key, py::arg("values"), py::arg("place") = 0);
  m.def("memory_owner", &memory_owner, py::arg("values"));
  m.def("only_in_blocks", &only_in_blocks, py::arg("block"));
}

}  // namespace turbopan_py
