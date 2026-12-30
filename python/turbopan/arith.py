"""Arithmetic and comparisons of whole columns of numbers without the general
steps: no alignment where the labels are the same, no wrapping of what is an
array already. numpy computes as it does for pandas.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import operator

import numpy as np
import pandas as pd
from pandas._libs.lib import no_default
from pandas.core import roperator
from pandas.core.computation import expressions
from pandas.core.internals.managers import BlockManager

from ._core import kernels
from .arrays import INT64, MIN_ELEMENTS, NAT
from .build import frame_like, series_of
from .groups import is_numbers, plain

_ARITHMETIC = frozenset({
    operator.add, operator.sub, operator.mul, operator.truediv, roperator.radd, roperator.rsub, roperator.rmul, roperator.rtruediv,
})  # fmt: skip
_COMPARISONS = frozenset({operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge})
_LOGIC = frozenset({operator.and_, operator.or_, operator.xor})
_NAMES = frozenset({str, int, type(None)})
_WRAPPED = (pd.arrays.StringArray, pd.arrays.DatetimeArray)


def _number(x):
    """A number as pandas hands it to numpy, or None."""
    kind = type(x)
    if kind is int or kind is float:
        return x
    if kind is np.float64:
        return float(x)
    return int(x) if kind is np.int64 else None


def _other_column(self, other):
    """Whether a Series has the rows of another and names that are easy to
    compare; the name of a result of both."""
    if not plain(other) or not (other.index is self.index or self.index.equals(other.index)):
        return False, None
    a, b = self._name, other._name
    if type(a) not in _NAMES or type(b) not in _NAMES:
        return a is b, a
    return True, a if a == b else None


def series_arithmetic(self, other, op):
    left, name = self._values, self._name
    if op not in _ARITHMETIC or type(self) is not pd.Series or not is_numbers(left) or not plain(self):
        return NotImplemented
    if type(other) is pd.Series:
        right = other._values
        if not is_numbers(right):
            return NotImplemented
        fits, name = _other_column(self, other)
        if not fits:
            return NotImplemented
    else:
        right = _number(other)
        if right is None:
            return NotImplemented
    with np.errstate(all="ignore"):
        result = expressions.evaluate(op, left, right)
    return series_of(result, self.index, name)


def _compare_times(left, other, op):
    """Times without a zone compared with others or with one, or None."""
    a = left._ndarray
    if a.ndim != 1 or not a.size or not isinstance(left.dtype, np.dtype) or not a.dtype.isnative or op not in _COMPARISONS:
        return None
    if type(other) is pd.Series:
        right = other._values
        if type(right) is not pd.arrays.DatetimeArray or right.dtype != left.dtype:
            return None
        right = right._ndarray.view(np.int64)
    else:
        if type(other) is str:
            try:
                other = left._scalar_from_string(other)
            except ValueError:
                return None
        if type(other) is not pd.Timestamp or other.tz is not None:
            return None
        if other.unit != left.unit:
            try:
                other = other.as_unit(left.unit, round_ok=False)
            except (ValueError, OverflowError):
                return None
        right = other._value
    times = a.view(np.int64)
    result = expressions.evaluate(op, times, right)
    for x in (times, right) if type(right) is np.ndarray else (times,):
        least = kernels.int_reduce(np.ascontiguousarray(x), 1) if x.size >= MIN_ELEMENTS else x.min()
        if least == NAT:
            result[x == NAT] = op is operator.ne
    return result


def series_compare(self, other, op):
    left, name = self._values, self._name
    if type(self) is not pd.Series or not plain(self):
        return NotImplemented
    if type(left) is pd.arrays.DatetimeArray:
        fits = True
        if type(other) is pd.Series:
            fits, name = _other_column(self, other)
        result = _compare_times(left, other, op) if fits else None
        if result is not None:
            return series_of(result, self.index, name)
        name = self._name
    if type(left) in _WRAPPED:
        if type(other) is not str and type(other) is not pd.Timestamp:
            return NotImplemented
        result = op(left, other)
        if type(result) is not np.ndarray or result.dtype != bool:
            return NotImplemented
        return series_of(result, self.index, name)
    if not is_numbers(left):
        return NotImplemented
    if type(other) is pd.Series:
        right = other._values
        if not is_numbers(right):
            return NotImplemented
        fits, name = _other_column(self, other)
        if not fits:
            return NotImplemented
    else:
        right = _number(other)
        if right is None:
            return NotImplemented
    return series_of(expressions.evaluate(op, left, right), self.index, name)


def series_logic(self, other, op):
    if op not in _LOGIC or type(self) is not pd.Series or type(other) is not pd.Series or not plain(self):
        return NotImplemented
    left, right = self._values, other._values
    if type(left) is not np.ndarray or type(right) is not np.ndarray or left.dtype != bool or right.dtype != bool:
        return NotImplemented
    fits, name = _other_column(self, other)
    return series_of(op(left, right), self.index, name) if fits else NotImplemented


def _same_places(a, b) -> bool:
    x, y = a.mgr_locs.indexer, b.mgr_locs.indexer
    if type(x) is slice and type(y) is slice:
        return x == y
    return np.array_equal(a.mgr_locs.as_array, b.mgr_locs.as_array)


def _frame(self, other, op):
    """The blocks of the result for a number, a Series with a value for each
    column or a frame of the same shape and labels, or None."""
    manager = self._mgr
    if type(self) is not pd.DataFrame or type(manager) is not BlockManager or not plain(self):
        return None
    blocks = manager.blocks
    if not blocks or not all(is_numbers(b.values) for b in blocks):
        return None
    evaluate, kind = expressions.evaluate, type(other)
    if kind is pd.Series:
        right = other._values
        if not is_numbers(right) or not plain(other) or not (self.columns is other.index or self.columns.equals(other.index)):
            return None
        # Row by row: that numpy's loops see one number each, as for a frame of equal rows.
        return [evaluate(op, b.values, right[b.mgr_locs.as_array][:, None]) for b in blocks]
    if kind is pd.DataFrame:
        if type(other._mgr) is not BlockManager or not plain(other):
            return None
        others = other._mgr.blocks
        if len(others) != len(blocks) or not all(is_numbers(b.values) for b in others):
            return None
        for mine, theirs in zip(manager.axes, other._mgr.axes):
            if mine is not theirs and not mine.equals(theirs):
                return None
        if not all(map(_same_places, blocks, others)):
            return None
        return [evaluate(op, a.values, b.values) for a, b in zip(blocks, others)]
    right = _number(other)
    return None if right is None else [evaluate(op, b.values, right) for b in blocks]


def frame_arithmetic(self, other, op):
    if op not in _ARITHMETIC:
        return NotImplemented
    with np.errstate(all="ignore"):
        blocks = _frame(self, other, op)
    return NotImplemented if blocks is None else frame_like(self._mgr, blocks, list(self._mgr.axes))


def frame_compare(self, other, op):
    blocks = _frame(self, other, op)
    return NotImplemented if blocks is None else frame_like(self._mgr, blocks, list(self._mgr.axes))


# ---------------------------------------------------------------------------
# shift, cumsum and the like
# ---------------------------------------------------------------------------
def _small_blocks(self):
    """The blocks of a plain Series or DataFrame of numbers, or None."""
    kind, manager = type(self), self._mgr
    if (kind is not pd.Series and kind is not pd.DataFrame) or not plain(self):
        return None
    blocks = [b.values for b in manager.blocks]
    if not blocks or not all(map(is_numbers, blocks)):
        return None
    n = len(manager.axes[-1])
    return blocks if 0 < n < MIN_ELEMENTS and sum(b.size for b in blocks) < MIN_ELEMENTS else None


def _made(self, blocks):
    """A result of the shape of self."""
    axes = [axis.view() for axis in self._mgr.axes]
    return series_of(blocks[0], axes[0], self._name) if type(self) is pd.Series else frame_like(self._mgr, blocks, axes)


def shift(self, periods=1, freq=None, axis=0, fill_value=no_default, suffix=None):
    if type(periods) is not int or periods == 0 or freq is not None or type(axis) is not int or axis != 0:
        return NotImplemented
    if fill_value is not no_default or suffix is not None:
        return NotImplemented
    blocks = _small_blocks(self)
    if blocks is None:
        return NotImplemented
    results = []
    for values in blocks:
        moved = np.empty(values.shape)
        if periods > 0:
            moved[..., :periods] = np.nan
            moved[..., periods:] = values[..., :-periods]
        else:
            moved[..., periods:] = np.nan
            moved[..., :periods] = values[..., -periods:]
        results.append(moved)
    return _made(self, results)


_INT, _FLOAT, _BOOL = np.dtype(np.int64), np.dtype(np.float64), np.dtype(bool)
_TARGETS = {int: _INT, "int": _INT, "int64": _INT, np.int64: _INT, float: _FLOAT, "float": _FLOAT, "float64": _FLOAT, np.float64: _FLOAT, bool: _BOOL, "bool": _BOOL}


def astype(self, dtype, copy=no_default, errors="raise"):
    """Numbers and flags as other ones of 64 bits or as flags."""
    to = _TARGETS.get(dtype) if type(dtype) in (type, str) else None
    if to is None or copy is not no_default or type(errors) is not str or errors != "raise":
        return NotImplemented
    kind, manager = type(self), self._mgr
    if (kind is not pd.Series and kind is not pd.DataFrame) or not plain(self) or not manager.blocks:
        return NotImplemented
    results = []
    for block in manager.blocks:
        values = block.values
        if type(values) is not np.ndarray or values.dtype.char not in "?d" + INT64 or not values.dtype.isnative or values.dtype == to:
            return NotImplemented  # pandas shares the memory of what stays
        if to is _INT and values.dtype.char == "d":
            made = kernels.float_to_int(values) if values.size and values.flags.forc else None
            if made is None:
                return NotImplemented
        else:
            made = values.astype(to)
        results.append(made)
    return _made(self, results)


_ACCUMULATE = {np.cumsum: (np.add, 0), np.cumprod: (np.multiply, 1), np.maximum.accumulate: (np.maximum, 2), np.minimum.accumulate: (np.minimum, 3)}


def accumulate(self, name, func, axis=None, skipna=True, *args, **kwargs):
    if (axis is not None and (type(axis) is not int or axis != 0)) or skipna is not True or args or kwargs or func not in _ACCUMULATE:
        return NotImplemented
    blocks = _small_blocks(self)
    if blocks is None:
        return NotImplemented
    ufunc, code = _ACCUMULATE[func]
    results = []
    for values in blocks:
        result = kernels.accumulate(np.ascontiguousarray(values).T, code) if values.dtype.char == "d" else ufunc.accumulate(values, axis=-1)
        if result is None:
            return NotImplemented  # numpy warns
        results.append(result.T if values.dtype.char == "d" else result)
    return _made(self, results)
