"""Fast mode string columns.

FastStringArray holds a text column as flat buffers: bytes (UTF-8), entries
(int64: offset into the bytes << 24 | length) and an int32 code per row into
the entries (-1 missing). Several columns may share the bytes. Its dtype is pandas' own default string dtype, so frames
look the same. Kernels read the buffers directly; str objects are made, all
at once, the first time any other code needs them (``_inner``). After that
the array behaves as the pandas StringArray it holds, and a write drops the
buffers.
"""
from __future__ import annotations

import operator

import numpy as np
from pandas._libs import lib
from pandas.core.dtypes.common import is_string_dtype
from pandas.core.dtypes.missing import isna
from pandas.core.arraylike import OpsMixin
from pandas.core.arrays.base import ExtensionArray
from pandas.core.arrays.string_ import BaseStringArray, StringArray

from ._core import kernels

_MISSING_CODE = np.array(-1, dtype=np.int32)
_ASCII: dict[int, tuple[object, bool]] = {}  # id of a text buffer -> (buffer, whether all ASCII)


def _ascii(data) -> bool:
    found = _ASCII.get(id(data))
    if found is None or found[0] is not data:
        if len(_ASCII) > 64:
            _ASCII.clear()
        found = _ASCII[id(data)] = (data, bool(kernels.str_ascii(data)))
    return found[1]

__all__ = ["FastStringArray"]


class FastStringArray(BaseStringArray):
    """A string column in flat buffers, made into str objects on demand."""

    def __init__(self, data, entries, codes, dtype):
        self._data = data  # uint8
        self._entries = entries  # int64, offset << 24 | length
        self._codes = codes  # int32 per row, -1 missing; None once written to
        self._dtype_ = dtype
        self._mat = None  # the StringArray, once made
        self._groups_cache = None  # (codes, str_factorize result)

    # -- buffers -------------------------------------------------------------
    @property
    def flat(self):
        """(bytes, entries, codes), or None once the array was written to."""
        return None if self._codes is None else (self._data, self._entries, self._codes)

    def _with_codes(self, codes):
        return FastStringArray(self._data, self._entries, codes, self._dtype_)

    def _inner(self) -> StringArray:
        if self._mat is None:
            entries, codes = self._entries, self._codes
            if len(codes) * 8 < len(entries):  # few rows of a big dictionary: only the entries in use
                used, codes = np.unique(codes, return_inverse=True)
                if used.size and used[0] < 0:
                    entries, codes = entries[used[1:]], (codes - 1).astype(np.int32)
                else:
                    entries, codes = entries[used], codes.astype(np.int32)
            values = kernels.str_materialize(self._data, entries, codes, self._dtype_.na_value)
            if values is None:
                raise UnicodeDecodeError("utf-8", b"", 0, 0, "invalid text in a string column")
            self._mat = StringArray._simple_new(values, self._dtype_)
        return self._mat

    def _entry(self, code):
        if code < 0:
            return self._dtype_.na_value
        entry = int(self._entries[code])
        lo = entry >> 24
        return self._data[lo : lo + (entry & 0xFFFFFF)].tobytes().decode("utf-8")

    # -- what pandas asks of every array ------------------------------------
    @property
    def _ndarray(self):
        return self._inner()._ndarray

    @property
    def dtype(self):
        return self._dtype_

    def __len__(self) -> int:
        return len(self._codes) if self._codes is not None else len(self._mat)

    @property
    def shape(self):
        return (len(self),)

    @property
    def ndim(self) -> int:
        return 1

    @property
    def size(self) -> int:
        return len(self)

    @property
    def nbytes(self) -> int:
        if self._codes is None:
            return self._mat.nbytes
        return self._codes.nbytes + self._entries.nbytes + self._data.nbytes

    def isna(self):
        return self._codes < 0 if self._codes is not None else self._mat.isna()

    @property
    def _hasna(self) -> bool:
        return bool(self.isna().any())

    def __getitem__(self, key):
        if self._codes is None:
            return self._mat[key]
        if isinstance(key, (int, np.integer)):
            return self._entry(int(self._codes[key]))
        if isinstance(key, slice):
            return self._with_codes(self._codes[key])
        if isinstance(key, tuple) or key is Ellipsis or key is None:
            return self._inner()[key]
        from pandas.core.indexers import check_array_indexer

        key = check_array_indexer(self, key)
        return self._with_codes(self._codes[key])

    def __setitem__(self, key, value) -> None:
        inner = self._inner()
        self._codes = None  # the buffers no longer match
        inner[key] = value

    def __iter__(self):
        return iter(self._inner())

    def take(self, indices, *, allow_fill: bool = False, fill_value=None):
        if self._codes is None:
            return self._mat.take(indices, allow_fill=allow_fill, fill_value=fill_value)
        if allow_fill and fill_value is not None and not (isinstance(fill_value, float) and np.isnan(fill_value)):
            if fill_value is not self._dtype_.na_value:
                return self._inner().take(indices, allow_fill=allow_fill, fill_value=fill_value)
        indices = np.ascontiguousarray(indices, dtype=np.int64)
        if indices.ndim == 1 and self._codes.flags.c_contiguous:
            # Parallel gather; with fill, -1 becomes the missing code.
            status, codes = kernels.take(self._codes, indices, _MISSING_CODE if allow_fill else None)
            if status != 2:
                return self._with_codes(codes)
            if allow_fill:
                raise IndexError("index out of bounds")
        n = len(self._codes)
        if allow_fill:
            if indices.size and (indices.min() < -1 or indices.max() >= n):
                raise IndexError("index out of bounds")
            codes = self._codes.take(np.where(indices < 0, 0, indices)) if n else np.full(len(indices), -1, np.int32)
            codes[indices < 0] = -1
        else:
            codes = self._codes.take(indices)  # negative indices count from the end
        return self._with_codes(codes)

    def copy(self):
        if self._codes is None:
            return self._mat.copy()
        return self._with_codes(self._codes)  # the buffers are never written

    def view(self, dtype=None):
        if dtype is not None:
            return self._inner().view(dtype)
        view = object.__new__(FastStringArray)
        view.__dict__ = self.__dict__  # one state: a write through either shows in both
        return view

    def __array__(self, dtype=None, copy=None):
        return self._inner().__array__(dtype, copy)

    def __reduce__(self):
        return (StringArray._simple_new, (self._inner()._ndarray, self._dtype_))

    def __repr__(self) -> str:
        return repr(self._inner())

    # -- kernels on the buffers ----------------------------------------------
    def _encoded(self, text):
        """text as UTF-8 bytes, or None when the kernels cannot take it."""
        if self._codes is None or not isinstance(text, str):
            return None
        try:
            return text.encode("utf-8")
        except UnicodeEncodeError:  # lone surrogates
            return None

    def _cmp_method(self, other, op):
        k = _COMPARE.get(op)
        needle = self._encoded(other) if k is not None else None
        if needle is None:
            return self._inner()._cmp_method(other, op)
        return kernels.str_compare(self._data, self._entries, self._codes, needle, k)

    def _str_len(self):
        if self._codes is None:
            return self._inner()._str_len()
        return kernels.str_lengths(self._data, self._entries, self._codes, _ascii(self._data))

    def _str_contains(self, pat, case: bool = True, flags: int = 0, na=lib.no_default, regex: bool = True):
        literal = not regex or (isinstance(pat, str) and not any(c in _REGEX_SPECIAL for c in pat))
        needle = self._encoded(pat) if case and not flags and literal and na is lib.no_default else None
        if needle is None:
            return self._inner()._str_contains(pat, case=case, flags=flags, na=na, regex=regex)
        return kernels.str_find(self._data, self._entries, self._codes, needle, 0)

    def _str_startswith(self, pat, na=lib.no_default):
        needle = self._encoded(pat) if na is lib.no_default else None
        if needle is None:
            return self._inner()._str_startswith(pat, na=na)
        return kernels.str_find(self._data, self._entries, self._codes, needle, 1)

    def _str_endswith(self, pat, na=lib.no_default):
        needle = self._encoded(pat) if na is lib.no_default else None
        if needle is None:
            return self._inner()._str_endswith(pat, na=na)
        return kernels.str_find(self._data, self._entries, self._codes, needle, 2)

    def _groups(self):
        """(labels, codes of the distinct strings, where NA goes among them or -1)."""
        if self._groups_cache is None or self._groups_cache[0] is not self._codes:
            found = kernels.str_factorize(self._data, self._entries, self._codes)
            self._groups_cache = (self._codes, found)  # the buffers never change while _codes is set
        labels, first = self._groups_cache[1]
        codes = self._codes[first]
        at = -1
        if labels.size and (labels < 0).any():
            at = int(np.searchsorted(first, int(np.argmax(labels < 0))))
        return labels, codes, at

    def duplicated(self, keep="first"):
        if self._codes is None or keep not in ("first", False):
            return self._inner().duplicated(keep=keep)
        labels, codes, at = self._groups()
        if keep is False:
            counts = np.bincount(labels + 1, minlength=len(codes) + 1)
            return counts[labels + 1] > 1
        result = np.ones(len(labels), dtype=bool)
        result[self._groups_cache[1][1]] = False  # the first row of each string
        missing = labels < 0
        if at >= 0:
            result[int(np.argmax(missing))] = False
        return result

    def isin(self, values):
        if self._codes is None:
            return self._inner().isin(values)
        wanted = self._isin_values(values)
        if wanted is not None and len(wanted) <= 64:
            needles = [self._encoded(v) if isinstance(v, str) else None for v in wanted]
            if all(n is not None or not isinstance(v, str) for n, v in zip(needles, wanted)):
                result = (self._codes < 0) if any(not isinstance(v, str) for v in wanted) else np.zeros(len(self), dtype=bool)
                for needle in dict.fromkeys(n for n in needles if n is not None):
                    result |= kernels.str_compare(self._data, self._entries, self._codes, needle, 0)
                return result
        labels, codes, _ = self._groups()
        hit = self._with_codes(codes)._inner().isin(values)  # per distinct string
        hit_missing = bool(self._with_codes(np.array([-1], dtype=np.int32))._inner().isin(values)[0])
        return np.where(labels >= 0, hit[labels] if hit.size else False, hit_missing)

    def _isin_values(self, values):
        """The values StringArray.isin looks for (str or the missing value), or None."""
        if isinstance(values, BaseStringArray) or (isinstance(values, ExtensionArray) and is_string_dtype(values.dtype)):
            return np.asarray(values.astype(self.dtype, copy=False), dtype=object)
        if isinstance(values, ExtensionArray):
            return None
        arr = np.asarray(values)
        if not lib.is_string_array(arr, skipna=True):
            arr = np.array([v for v in values if isinstance(v, str) or isna(v)], dtype=object)
            if not len(arr):
                return arr
        return np.asarray(StringArray._from_sequence(arr, dtype=self.dtype), dtype=object)

    def memory_usage(self, deep: bool = False) -> int:
        if deep or self._codes is None:
            return self._inner().memory_usage(deep=deep)
        return len(self) * np.dtype(object).itemsize  # what the object array would take

    @classmethod
    def _concat_same_type(cls, to_concat):
        arrays = list(to_concat)
        if not arrays or not all(type(a) is FastStringArray and a._codes is not None for a in arrays):
            return StringArray._concat_same_type([a._inner() if type(a) is FastStringArray else a for a in arrays])
        first = arrays[0]
        if all(a._data is first._data and a._entries is first._entries for a in arrays):
            return first._with_codes(np.concatenate([a._codes for a in arrays]))
        datas, entries, codes = [], [], []
        byte_at = entry_at = 0
        for a in arrays:
            datas.append(a._data)
            entries.append(a._entries + (byte_at << 24))
            codes.append(np.where(a._codes < 0, -1, a._codes + entry_at))
            byte_at += len(a._data)
            entry_at += len(a._entries)
        if entry_at >= 2**31 or byte_at >= 2**40:
            return StringArray._concat_same_type([a._inner() for a in arrays])
        return FastStringArray(
            np.concatenate(datas), np.concatenate(entries), np.concatenate(codes).astype(np.int32), first._dtype_
        )

    def _values_for_argsort(self):
        if self._codes is None:
            return self._inner()._values_for_argsort()
        ranks = kernels.str_rank(self._data, self._entries, self._codes)
        ranks[ranks < 0] = 0  # missing rows are masked by callers
        return ranks

    @classmethod
    def _from_objects(cls, objects, dtype):
        """Flat buffers of an object array of str and missing values, or None."""
        parts, entries, codes = [], [], np.full(len(objects), -1, dtype=np.int32)
        at = 0
        for i, v in enumerate(objects):
            if not isinstance(v, str):
                continue
            try:
                b = v.encode("utf-8")
            except UnicodeEncodeError:
                return None  # lone surrogates have no UTF-8 form
            if len(b) >= 1 << 24:
                return None
            codes[i] = len(entries)
            entries.append(at << 24 | len(b))
            parts.append(b)
            at += len(b)
        if at >= 1 << 39:
            return None
        data = np.frombuffer(b"".join(parts), dtype=np.uint8) if at else np.zeros(1, dtype=np.uint8)
        return cls(data, np.array(entries, dtype=np.int64), codes, dtype)

    def _sorted_factorize(self):
        """factorize(sort=True) with the missing value as -1: (codes, uniques)."""
        ranks = kernels.str_rank(self._data, self._entries, self._codes)
        groups = int(ranks.max()) + 1 if ranks.size else 0
        have = ranks >= 0
        pick = np.zeros(groups, dtype=np.int32)
        pick[ranks[have]] = self._codes[have]  # any entry of each string
        return ranks, self._with_codes(pick)

    def _sort_key(self):
        """Rank of each row's string as float64, NaN where missing."""
        ranks = kernels.str_rank(self._data, self._entries, self._codes)
        key = ranks.astype(np.float64)
        key[ranks < 0] = np.nan
        return key

    def argsort(self, *, ascending: bool = True, kind="quicksort", na_position: str = "last", **kwargs):
        if self._codes is None:
            return self._inner().argsort(ascending=ascending, kind=kind, na_position=na_position, **kwargs)
        if kwargs or type(ascending) is not bool or na_position not in ("last", "first"):
            return ExtensionArray.argsort(self, ascending=ascending, kind=kind, na_position=na_position, **kwargs)
        # Stable for every kind, as standard mode does: numpy leaves the order of ties open.
        return kernels.argsort(self._sort_key(), ascending, na_position == "last")

    def factorize(self, use_na_sentinel: bool = True):
        if self._codes is None or not use_na_sentinel:
            return self._inner().factorize(use_na_sentinel=use_na_sentinel)
        labels, codes, _ = self._groups()
        return labels.astype(np.intp, copy=True), self._with_codes(codes)  # callers may write the labels

    def unique(self):
        if self._codes is None:
            return self._inner().unique()
        _, codes, at = self._groups()
        if at >= 0:
            codes = np.insert(codes, at, -1)
        return self._with_codes(codes)

    def value_counts(self, dropna: bool = True):
        if self._codes is None:
            return self._inner().value_counts(dropna=dropna)
        from pandas import Index, Series

        labels, codes, at = self._groups()
        counts = np.bincount(labels + 1, minlength=len(codes) + 1)
        missing, counts = counts[0], counts[1:]
        if not dropna and at >= 0:
            codes = np.insert(codes, at, -1)
            counts = np.insert(counts, at, missing)
        index = Index(self._with_codes(codes), copy=False)
        return Series(counts.astype(np.int64, copy=False), index=index, name="count", copy=False)


# Everything else is the pandas StringArray's own method, run on the str
# objects (made on first use).
_KEEP = {
    "__init__", "__new__", "__getattribute__", "__getattr__", "__setattr__", "__delattr__", "__class__",
    "__dict__", "__init_subclass__", "__subclasshook__", "__doc__", "__module__", "__weakref__", "__reduce__",
    "__reduce_ex__", "__getstate__", "__setstate__", "__sizeof__", "__dir__", "__format__", "__annotations__",
    "__slots__", "__hash__", "__repr__", "__str__", "__abstractmethods__", "_abc_impl", "__orig_bases__",
    "__parameters__", "__firstlineno__", "__static_attributes__", "__qualname__",
}
_CLASS_METHODS = (
    "_simple_new", "_from_sequence", "_from_sequence_of_strings", "_from_factorized",
    "_empty", "_from_scalars",
)


_COMPARE = {operator.eq: 0, operator.ne: 1, operator.lt: 2, operator.le: 3, operator.gt: 4, operator.ge: 5}
_REGEX_SPECIAL = frozenset(".^$*+?{}[]\\|()")


def _delegate(name, attr):
    if isinstance(attr, property):
        return property(lambda self: getattr(self._inner(), name))
    if isinstance(attr, (classmethod, staticmethod)):
        return None
    if name == "__array_ufunc__":

        def ufunc(self, function, method, *inputs, **kwargs):
            # numpy asks again for as long as one of the inputs is a FastStringArray
            inputs = [x._inner() if type(x) is FastStringArray else x for x in inputs]
            if "out" in kwargs:
                kwargs["out"] = tuple(x._inner() if type(x) is FastStringArray else x for x in kwargs["out"])
            return getattr(function, method)(*inputs, **kwargs)

        return ufunc
    if callable(attr):

        def method(self, *args, **kwargs):
            return getattr(self._inner(), name)(*args, **kwargs)

        method.__name__ = method.__qualname__ = name
        return method
    return None


def _build():
    own = set(vars(FastStringArray))
    for name, attr in vars(OpsMixin).items():  # operators run here, so __eq__ reaches our _cmp_method
        if name.startswith("__") and name not in _KEEP and name not in own and callable(attr):
            setattr(FastStringArray, name, attr)
            own.add(name)
    for klass in StringArray.__mro__:
        if klass is object:
            continue
        for name, attr in vars(klass).items():
            if name in _KEEP or name in own or name in _CLASS_METHODS:
                continue
            delegate = _delegate(name, attr)
            if delegate is not None:
                setattr(FastStringArray, name, delegate)
                own.add(name)
    for name in _CLASS_METHODS:
        setattr(FastStringArray, name, classmethod(lambda cls, *a, _name=name, **k: getattr(StringArray, _name)(*a, **k)))


_build()
