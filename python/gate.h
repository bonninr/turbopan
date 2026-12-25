// A function that stands before one of pandas: a call goes to `native`, and to
// `original` if that returns NotImplemented. Calls whose arguments are known to
// be small go to `original` at once. pandas is called without a Python frame in
// between, so a small call loses next to nothing and warnings name the line of
// the program that made it.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <structmember.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "block_memory.h"

namespace turbopan_py {

struct Gate {
  PyObject_HEAD
  PyObject* native;
  PyObject* original;
  PyObject* dict;
  PyObject* weak;
  PyObject* word;       // or null: the keyword that tells the size
  Py_ssize_t least;     // smaller calls are not offered to `native`; 0: all are
  long long taken;      // calls that `native` answered
  long long left;       // calls that went to pandas
  signed char places[2];  // of the arguments that tell the size, or -1
  vectorcallfunc call;
};

// Where an object of a type keeps its values: (type, attribute).
inline std::vector<std::pair<PyTypeObject*, PyObject*>>& gate_routes() {
  static std::vector<std::pair<PyTypeObject*, PyObject*>> routes;
  return routes;
}

inline PyTypeObject* numpy_scalar() {
  static PyObject* const type = py::object(py::module_::import("numpy").attr("generic")).release().ptr();
  return reinterpret_cast<PyTypeObject*>(type);
}

// How many values an argument has: the elements of an array, the rows of a
// pandas object; 0 for a scalar and -1 where only Python code could tell.
inline Py_ssize_t gate_size(PyObject* x) {
  Py_ssize_t size = -1;
  bool rows = false;
  Py_INCREF(x);
  for (int depth = 0; depth < 8; ++depth) {
    PyObject* next = nullptr;
    if (is_ndarray(x)) {
      const auto* a = py::detail::array_proxy(x);
      size = 1;
      for (int d = rows && a->nd ? a->nd - 1 : 0; d < a->nd; ++d) size *= a->dimensions[d];
    } else if (PyTuple_CheckExact(x) || PyList_CheckExact(x)) {  // blocks or keys: of one length
      rows = rows || PyTuple_CheckExact(x);
      if (PySequence_Fast_GET_SIZE(x)) next = Py_NewRef(PySequence_Fast_GET_ITEM(x, 0));
      else size = 0;
    } else if (x == Py_None || PyFloat_Check(x) || PyLong_Check(x) || PyUnicode_Check(x) ||
               PyObject_TypeCheck(x, numpy_scalar())) {
      size = 0;
    } else {
      for (const auto& [type, name] : gate_routes()) {
        if (Py_TYPE(x) != type) continue;
        next = PyObject_GetAttr(x, name);
        if (!next) PyErr_Clear();
        break;
      }
    }
    Py_DECREF(x);
    if (!next) return size;
    x = next;
  }
  Py_DECREF(x);
  return -1;
}

inline bool gate_is_small(const Gate* gate, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  if (gate->word && words) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(words); ++i) {
      PyObject* word = PyTuple_GET_ITEM(words, i);
      if (word != gate->word && PyUnicode_Compare(word, gate->word) != 0) continue;
      PyObject* value = args[count + i];
      if (!PyLong_CheckExact(value)) return false;
      const Py_ssize_t size = PyLong_AsSsize_t(value);
      if (size == -1 && PyErr_Occurred()) PyErr_Clear();
      return size >= 0 && size < gate->least;
    }
  }
  if (gate->places[0] < 0) return false;
  for (const signed char place : gate->places) {
    if (place < 0) continue;
    if (place >= count) return false;
    const Py_ssize_t size = gate_size(args[place]);
    if (size < 0 || size >= gate->least) return false;
  }
  return true;
}

// The first argument of the latest call that went to a native, if nothing but
// that call holds it: what it owns may move on to the result.
inline PyObject*& gate_temporary() {
  static PyObject* object = nullptr;
  return object;
}

inline bool held_by_call_only(PyObject* x) {
#if PY_VERSION_HEX >= 0x030E0000
  return PyUnstable_Object_IsUniqueReferencedTemporary(x) != 0;
#else
  return Py_REFCNT(x) == 1;
#endif
}

extern "C" inline PyObject* gate_call(PyObject* self, PyObject* const* args, std::size_t count, PyObject* words) {
  Gate* gate = reinterpret_cast<Gate*>(self);
  if (gate->least <= 0 || !gate_is_small(gate, args, PyVectorcall_NARGS(count), words)) {
    gate_temporary() = PyVectorcall_NARGS(count) && held_by_call_only(args[0]) ? args[0] : nullptr;
    PyObject* result = PyObject_Vectorcall(gate->native, args, count, words);
    if (result != Py_NotImplemented) {
      if (result) ++gate->taken;
      return result;
    }
    Py_DECREF(result);
  }
  ++gate->left;
  return PyObject_Vectorcall(gate->original, args, count, words);
}

extern "C" inline PyObject* gate_bind(PyObject* self, PyObject* object, PyObject*) {
  if (!object || object == Py_None) return Py_NewRef(self);
  return PyMethod_New(self, object);
}

extern "C" inline int gate_traverse(PyObject* self, visitproc visit, void* arg) {
  Gate* gate = reinterpret_cast<Gate*>(self);
  Py_VISIT(Py_TYPE(self));
  Py_VISIT(gate->native);
  Py_VISIT(gate->original);
  Py_VISIT(gate->dict);
  return 0;
}

extern "C" inline int gate_clear(PyObject* self) {
  Gate* gate = reinterpret_cast<Gate*>(self);
  Py_CLEAR(gate->native);
  Py_CLEAR(gate->original);
  Py_CLEAR(gate->dict);
  Py_CLEAR(gate->word);
  return 0;
}

extern "C" inline void gate_free(PyObject* self) {
  PyTypeObject* type = Py_TYPE(self);
  PyObject_GC_UnTrack(self);
  if (reinterpret_cast<Gate*>(self)->weak) PyObject_ClearWeakRefs(self);
  gate_clear(self);
  type->tp_free(self);
  Py_DECREF(type);
}

// Pickled and copied by name, as functions are.
extern "C" inline PyObject* gate_reduce(PyObject* self, PyObject*) { return PyObject_GetAttrString(self, "__qualname__"); }

inline PyTypeObject* gate_type() {
  static PyTypeObject* const type = [] {
    static PyMemberDef members[] = {
        {"__vectorcalloffset__", T_PYSSIZET, offsetof(Gate, call), READONLY, nullptr},
        {"__dictoffset__", T_PYSSIZET, offsetof(Gate, dict), READONLY, nullptr},
        {"__weaklistoffset__", T_PYSSIZET, offsetof(Gate, weak), READONLY, nullptr},
        {"native", T_OBJECT, offsetof(Gate, native), READONLY, nullptr},
        {"original", T_OBJECT, offsetof(Gate, original), READONLY, nullptr},
        {"least", T_PYSSIZET, offsetof(Gate, least), 0, nullptr},
        {"taken", T_LONGLONG, offsetof(Gate, taken), 0, nullptr},
        {"left", T_LONGLONG, offsetof(Gate, left), 0, nullptr},
        {nullptr, 0, 0, 0, nullptr}};
    static PyMethodDef methods[] = {{"__reduce__", gate_reduce, METH_NOARGS, nullptr}, {nullptr, nullptr, 0, nullptr}};
    static PyGetSetDef fields[] = {{"__dict__", PyObject_GenericGetDict, PyObject_GenericSetDict, nullptr, nullptr},
                                   {nullptr, nullptr, nullptr, nullptr, nullptr}};
    static PyType_Slot slots[] = {{Py_tp_members, members},
                                  {Py_tp_getset, fields},
                                  {Py_tp_methods, methods},
                                  {Py_tp_call, reinterpret_cast<void*>(PyVectorcall_Call)},
                                  {Py_tp_descr_get, reinterpret_cast<void*>(gate_bind)},
                                  {Py_tp_traverse, reinterpret_cast<void*>(gate_traverse)},
                                  {Py_tp_clear, reinterpret_cast<void*>(gate_clear)},
                                  {Py_tp_dealloc, reinterpret_cast<void*>(gate_free)},
                                  {Py_tp_getattro, reinterpret_cast<void*>(PyObject_GenericGetAttr)},
                                  {Py_tp_setattro, reinterpret_cast<void*>(PyObject_GenericSetAttr)},
                                  {0, nullptr}};
    static PyType_Spec spec = {"turbopan._core.Gate", sizeof(Gate), 0,
                               Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_METHOD_DESCRIPTOR,
                               slots};
    PyObject* made = PyType_FromSpec(&spec);
    if (!made) throw py::error_already_set();
    return reinterpret_cast<PyTypeObject*>(made);
  }();
  return type;
}

// `places`: up to two arguments whose sizes decide (the larger one counts);
// `word`: a keyword argument that is the size itself.
inline py::object make_gate(const py::object& native, const py::object& original, const std::vector<int>& places,
                            const py::object& word, Py_ssize_t least) {
  if (places.size() > 2) throw py::value_error("gate: at most two places");
  Gate* gate = PyObject_GC_New(Gate, gate_type());
  if (!gate) throw py::error_already_set();
  gate->native = Py_NewRef(native.ptr());
  gate->original = Py_NewRef(original.ptr());
  gate->dict = gate->weak = nullptr;
  gate->word = word.is_none() ? nullptr : Py_NewRef(word.ptr());
  gate->least = least;
  gate->taken = gate->left = 0;
  for (std::size_t i = 0; i < 2; ++i) gate->places[i] = i < places.size() ? static_cast<signed char>(places[i]) : -1;
  gate->call = gate_call;
  PyObject_GC_Track(reinterpret_cast<PyObject*>(gate));
  return py::reinterpret_steal<py::object>(reinterpret_cast<PyObject*>(gate));
}

inline void set_gate_routes(const std::vector<std::pair<py::type, py::str>>& routes) {
  auto& all = gate_routes();
  std::vector<std::pair<PyTypeObject*, PyObject*>> made;
  for (const auto& [type, name] : routes) {
    PyObject* text = Py_NewRef(name.ptr());
    PyUnicode_InternInPlace(&text);
    made.emplace_back(reinterpret_cast<PyTypeObject*>(Py_NewRef(type.ptr())), text);
  }
  std::swap(all, made);
  for (const auto& [type, name] : made) {
    Py_DECREF(type);
    Py_DECREF(name);
  }
}

inline void bind_gate(py::module_& m) {
  m.def("gate", &make_gate, py::arg("native"), py::arg("original"), py::arg("places"), py::arg("word"), py::arg("least"));
  m.def("gate_routes", &set_gate_routes, py::arg("routes"));
  m.def("was_temporary", [](const py::handle& x) { return std::exchange(gate_temporary(), nullptr) == x.ptr(); }, py::arg("x"));
  m.def("gate_size", [](const py::object& x) { return gate_size(x.ptr()); }, py::arg("x"));
}

}  // namespace turbopan_py
