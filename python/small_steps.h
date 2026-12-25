// The small steps that every call of pandas is made of, without their Python
// frames: making a Series, a frame or an index around its data, passing the
// metadata on, asking for the kind of an object. Each is a native for a Gate:
// it returns NotImplemented for types other than pandas' own.
#pragma once

#include <pybind11/pybind11.h>

#include <array>
#include <vector>

#include "gate.h"

namespace turbopan_py {

// ---------------------------------------------------------------------------
// Which kind of pandas object is this?
// ---------------------------------------------------------------------------
// Stands for the __instancecheck__ of a class like ABCSeries: whether the
// attribute `_typ` of an object is one of `kinds`. The answer for a type is
// kept where its objects cannot have another.
struct KindCheck {
  PyObject_HEAD
  PyObject* kinds;  // a frozenset
  vectorcallfunc call;
  struct Known {
    PyTypeObject* type;
    unsigned version;
    bool yes;
  } known[64];
};

struct SmallStepNames {
  PyObject* kind = PyUnicode_InternFromString("_typ");
  PyObject* mgr = PyUnicode_InternFromString("_mgr");
  PyObject* attrs = PyUnicode_InternFromString("_attrs");
  PyObject* flags = PyUnicode_InternFromString("_flags");
  PyObject* unique = PyUnicode_InternFromString("_allows_duplicate_labels");
  PyObject* object = PyUnicode_InternFromString("_obj");
  PyObject* name = PyUnicode_InternFromString("_name");
  PyObject* data = PyUnicode_InternFromString("_data");
  PyObject* data_type = PyUnicode_InternFromString("_data_cls");
  PyObject* range = PyUnicode_InternFromString("_range");
  PyObject* values = PyUnicode_InternFromString("_values");
  PyObject* cache = PyUnicode_InternFromString("_cache");
  PyObject* id = PyUnicode_InternFromString("_id");
  PyObject* references = PyUnicode_InternFromString("_references");
  PyObject* refer = PyUnicode_InternFromString("add_index_reference");
  PyObject* word_name = PyUnicode_InternFromString("name");
  PyObject* word_refs = PyUnicode_InternFromString("refs");
};
inline const SmallStepNames& small_names() {
  static const SmallStepNames* const names = new SmallStepNames;
  return *names;
}

struct SmallStepTypes {
  PyTypeObject *series = nullptr, *frame = nullptr, *flags = nullptr, *references = nullptr, *index = nullptr, *range_index = nullptr;
};
inline SmallStepTypes& small_types() {
  static SmallStepTypes types;
  return types;
}

extern "C" inline PyObject* kind_call(PyObject* self, PyObject* const* args, std::size_t count, PyObject*) {
  auto* check = reinterpret_cast<KindCheck*>(self);
  if (PyVectorcall_NARGS(count) != 1) {
    PyErr_SetString(PyExc_TypeError, "expected one object");
    return nullptr;
  }
  PyObject* x = args[0];
  PyTypeObject* type = Py_TYPE(x);
  auto& known = check->known[(reinterpret_cast<std::uintptr_t>(type) >> 6 ^ reinterpret_cast<std::uintptr_t>(type) >> 12) & 63];
  if (known.type == type && known.version == type->tp_version_tag && known.version) return PyBool_FromLong(known.yes);
  PyObject* kind = PyObject_GetAttr(x, small_names().kind);
  if (!kind) {
    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return nullptr;
    PyErr_Clear();
  }
  const int yes = kind && PyUnicode_Check(kind) ? PySet_Contains(check->kinds, kind) : 0;
  if (yes < 0) {
    Py_DECREF(kind);
    return nullptr;
  }
  PyObject* of_type = _PyType_Lookup(type, small_names().kind);
  const bool plain = type->tp_getattro == PyObject_GenericGetAttr;
#if PY_VERSION_HEX >= 0x030C0000
  const bool own = type->tp_dictoffset != 0 || (type->tp_flags & Py_TPFLAGS_MANAGED_DICT);
#else
  const bool own = type->tp_dictoffset != 0;
#endif
  const bool sure = of_type ? of_type == kind && PyUnicode_CheckExact(kind) : plain && !own;
  Py_XDECREF(kind);
  const bool answer = yes && !PyType_Check(x);
  if (sure && !PyType_Check(x) && type->tp_version_tag) known = {type, type->tp_version_tag, answer};
  return PyBool_FromLong(answer);
}

inline PyTypeObject* kind_type() {
  static PyTypeObject* const type = [] {
    static PyMemberDef members[] = {{"__vectorcalloffset__", T_PYSSIZET, offsetof(KindCheck, call), READONLY, nullptr},
                                    {nullptr, 0, 0, 0, nullptr}};
    static PyType_Slot slots[] = {{Py_tp_members, members},
                                  {Py_tp_call, reinterpret_cast<void*>(PyVectorcall_Call)},
                                  {Py_tp_dealloc, reinterpret_cast<void*>(+[](PyObject* self) {
                                     PyTypeObject* type = Py_TYPE(self);
                                     Py_XDECREF(reinterpret_cast<KindCheck*>(self)->kinds);
                                     type->tp_free(self);
                                     Py_DECREF(type);
                                   })},
                                  {0, nullptr}};
    static PyType_Spec spec = {"turbopan._core.KindCheck", sizeof(KindCheck), 0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL, slots};
    PyObject* made = PyType_FromSpec(&spec);
    if (!made) throw py::error_already_set();
    return reinterpret_cast<PyTypeObject*>(made);
  }();
  return type;
}

inline py::object make_kind_check(const py::frozenset& kinds) {
  auto* check = PyObject_New(KindCheck, kind_type());
  if (!check) throw py::error_already_set();
  check->kinds = Py_NewRef(kinds.ptr());
  check->call = kind_call;
  std::fill(std::begin(check->known), std::end(check->known), KindCheck::Known{nullptr, 0, false});
  return py::reinterpret_steal<py::object>(reinterpret_cast<PyObject*>(check));
}

// ---------------------------------------------------------------------------
// Making objects
// ---------------------------------------------------------------------------
// Owns a reference, or null after an error.
class Held {
 public:
  explicit Held(PyObject* o = nullptr) : o_(o) {}
  Held(const Held&) = delete;
  Held& operator=(const Held&) = delete;
  ~Held() { Py_XDECREF(o_); }
  explicit operator bool() const { return o_; }
  PyObject* get() const { return o_; }
  PyObject* release() { return std::exchange(o_, nullptr); }

 private:
  PyObject* o_;
};

inline bool put(PyObject* object, PyObject* name, PyObject* value) { return value && PyObject_GenericSetAttr(object, name, value) == 0; }
inline bool put_new(PyObject* object, PyObject* name, PyObject* value) {
  const Held held(value);
  return put(object, name, value);
}
inline PyObject* bare(PyTypeObject* type) {
  static PyObject* const none = PyTuple_New(0);
  return PyBaseObject_Type.tp_new(type, none, nullptr);
}

// What NDFrame.__init__ sets.
inline bool start_ndframe(PyObject* self, PyObject* mgr) {
  const auto& names = small_names();
  if (!put(self, names.mgr, mgr) || !put_new(self, names.attrs, PyDict_New())) return false;
  const Held flags(bare(small_types().flags));
  return flags && put(flags.get(), names.unique, Py_True) && put_new(flags.get(), names.object, PyWeakref_NewRef(self, nullptr)) &&
         put(self, names.flags, flags.get());
}

extern "C" inline PyObject* step_init(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  if (count != 2 || words) Py_RETURN_NOTIMPLEMENTED;
  return start_ndframe(args[0], args[1]) ? Py_NewRef(Py_None) : nullptr;
}

inline PyObject* ndframe_of(PyTypeObject* type, PyObject* mgr, bool named) {
  Held made(bare(type));
  if (!made || !start_ndframe(made.get(), mgr) || (named && !put(made.get(), small_names().name, Py_None))) return nullptr;
  return made.release();
}

inline PyObject* manager_of(PyObject* const* args, Py_ssize_t count, PyObject* words) {  // (self, mgr, axes)
  const Py_ssize_t extra = words ? PyTuple_GET_SIZE(words) : 0;
  return count >= 2 && count + extra == 3 ? args[1] : nullptr;
}

extern "C" inline PyObject* step_from_mgr(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  PyObject* mgr = manager_of(args, count, words);
  auto* type = reinterpret_cast<PyTypeObject*>(args[0]);
  if (!mgr || (type != small_types().series && type != small_types().frame)) Py_RETURN_NOTIMPLEMENTED;
  return ndframe_of(type, mgr, false);
}
extern "C" inline PyObject* step_series(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  PyObject* mgr = manager_of(args, count, words);
  if (!mgr || (Py_TYPE(args[0]) != small_types().series && Py_TYPE(args[0]) != small_types().frame)) Py_RETURN_NOTIMPLEMENTED;
  return ndframe_of(small_types().series, mgr, true);
}
extern "C" inline PyObject* step_frame(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  PyObject* mgr = manager_of(args, count, words);
  if (!mgr || (Py_TYPE(args[0]) != small_types().series && Py_TYPE(args[0]) != small_types().frame)) Py_RETURN_NOTIMPLEMENTED;
  return ndframe_of(small_types().frame, mgr, false);
}

// NDFrame.__finalize__ where there is nothing to pass on but a name.
extern "C" inline PyObject* step_finalize(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject*) {
  const auto& names = small_names();
  const auto& types = small_types();
  if (count < 2) Py_RETURN_NOTIMPLEMENTED;
  PyObject *self = args[0], *other = args[1];
  const bool series = Py_TYPE(self) == types.series, from_series = Py_TYPE(other) == types.series;
  if ((!series && Py_TYPE(self) != types.frame) || (!from_series && Py_TYPE(other) != types.frame)) Py_RETURN_NOTIMPLEMENTED;
  const Held attrs(PyObject_GenericGetAttr(other, names.attrs)), flags(PyObject_GenericGetAttr(other, names.flags));
  const Held unique(flags ? PyObject_GetAttr(flags.get(), names.unique) : nullptr);
  const Held name(series && from_series ? PyObject_GenericGetAttr(other, names.name) : Py_NewRef(Py_None));
  if (!attrs || !unique || !name || !PyDict_CheckExact(attrs.get()) || PyDict_GET_SIZE(attrs.get()) || unique.get() != Py_True) {
    PyErr_Clear();
    Py_RETURN_NOTIMPLEMENTED;
  }
  if (series && from_series && !put(self, names.name, name.get())) return nullptr;
  return Py_NewRef(self);
}

inline bool refer(PyObject* references, PyObject* index) {
  PyObject* const args[] = {references, index};
  return Held(PyObject_VectorcallMethod(small_names().refer, args, 2, nullptr)).get() != nullptr;
}

// What Index._simple_new and RangeIndex._simple_new make; `refs` may be null.
inline PyObject* index_of(PyTypeObject* type, PyObject* data, PyObject* name, PyObject* refs, PyObject* cache, bool range) {
  const auto& names = small_names();
  Held made(bare(type));
  if (!made || !put(made.get(), range ? names.range : names.data, data) || !put(made.get(), names.name, name)) return nullptr;
  if (!(cache ? put(made.get(), names.cache, cache) : put_new(made.get(), names.cache, PyDict_New()))) return nullptr;
  if (!put_new(made.get(), names.id, bare(&PyBaseObject_Type))) return nullptr;
  if (range) return refs && !refer(refs, made.get()) ? nullptr : made.release();
  const Held own(refs ? Py_NewRef(refs) : PyObject_CallNoArgs(reinterpret_cast<PyObject*>(small_types().references)));
  if (!own || !put(made.get(), names.references, own.get()) || !refer(own.get(), made.get())) return nullptr;
  return made.release();
}

// (cls, values, name=None, refs=None)
inline PyObject* new_index(PyObject* const* args, Py_ssize_t count, PyObject* words, bool range) {
  const auto& names = small_names();
  PyObject *name = count > 2 ? args[2] : Py_None, *refs = count > 3 ? args[3] : nullptr;
  if (count < 2 || count > (range ? 3 : 4)) Py_RETURN_NOTIMPLEMENTED;
  for (Py_ssize_t i = 0; words && i < PyTuple_GET_SIZE(words); ++i) {
    PyObject* word = PyTuple_GET_ITEM(words, i);
    if (word == names.word_name && count < 3) name = args[count + i];
    else if (word == names.word_refs && count < 4 && !range) refs = args[count + i];
    else Py_RETURN_NOTIMPLEMENTED;
  }
  if (range) {
    if (!PyRange_Check(args[1])) Py_RETURN_NOTIMPLEMENTED;
  } else {
    const Held right(PyObject_GetAttr(args[0], names.data_type));
    const int is = right ? PyObject_IsInstance(args[1], right.get()) : -1;
    if (is < 0) return nullptr;
    if (!is) Py_RETURN_NOTIMPLEMENTED;
  }
  return index_of(reinterpret_cast<PyTypeObject*>(args[0]), args[1], name, refs == Py_None ? nullptr : refs, nullptr, range);
}
extern "C" inline PyObject* step_index(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  return new_index(args, count, words, false);
}
extern "C" inline PyObject* step_range(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  return new_index(args, count, words, true);
}

// Index._view and Index.view() of an Index or a RangeIndex.
inline PyObject* view_of_index(PyObject* const* args, Py_ssize_t count, PyObject* words, bool same_id) {
  const auto& names = small_names();
  const bool range = count == 1 && Py_TYPE(args[0]) == small_types().range_index;
  if (count != 1 || words || (!range && Py_TYPE(args[0]) != small_types().index)) Py_RETURN_NOTIMPLEMENTED;
  PyObject* self = args[0];
  const Held data(PyObject_GetAttr(self, range ? names.range : names.data)), name(PyObject_GetAttr(self, names.name));
  const Held cache(PyObject_GetAttr(self, names.cache)), refs(PyObject_GetAttr(self, names.references));
  if (!data || !name || !cache || !refs) return nullptr;
  Held made(index_of(Py_TYPE(self), data.get(), name.get(), refs.get(), cache.get(), range));
  if (!made || (same_id && !put_new(made.get(), names.id, PyObject_GetAttr(self, names.id)))) return nullptr;
  return made.release();
}
extern "C" inline PyObject* step_view(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  return view_of_index(args, count, words, true);
}
extern "C" inline PyObject* step_own_view(PyObject*, PyObject* const* args, Py_ssize_t count, PyObject* words) {
  return view_of_index(args, count, words, false);
}

inline void bind_small_steps(py::module_& m) {
  using Step = PyObject* (*)(PyObject*, PyObject* const*, Py_ssize_t, PyObject*);
  static PyMethodDef steps[] = {
#define TURBOPAN_STEP(name) {#name, reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(static_cast<Step>(name))), METH_FASTCALL | METH_KEYWORDS, nullptr}
      TURBOPAN_STEP(step_init),  TURBOPAN_STEP(step_from_mgr), TURBOPAN_STEP(step_series), TURBOPAN_STEP(step_frame), TURBOPAN_STEP(step_finalize),
      TURBOPAN_STEP(step_index), TURBOPAN_STEP(step_range),    TURBOPAN_STEP(step_view),   TURBOPAN_STEP(step_own_view),
#undef TURBOPAN_STEP
  };
  for (PyMethodDef& step : steps) {
    PyObject* made = PyCFunction_New(&step, nullptr);
    if (!made) throw py::error_already_set();
    m.attr(step.ml_name) = py::reinterpret_steal<py::object>(made);
  }
  m.def("kind_check", &make_kind_check, py::arg("kinds"));
  // Series, DataFrame, Flags, BlockValuesRefs, Index, RangeIndex
  m.def("small_step_types", [](const std::vector<py::type>& types) {
    if (types.size() != 6) throw py::value_error("small_step_types: expected 6 types");
    const auto keep = [&](std::size_t i) { return reinterpret_cast<PyTypeObject*>(Py_NewRef(types[i].ptr())); };
    small_types() = {keep(0), keep(1), keep(2), keep(3), keep(4), keep(5)};
  });
}

}  // namespace turbopan_py
