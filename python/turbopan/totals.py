"""Totals of the columns of a DataFrame and the places without a value, found
and filled: the results put together at once in place of the general steps.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.core.dtypes.missing import isna as isna_of
from pandas.core.internals.blocks import new_block
from pandas.core.internals.managers import BlockManager, SingleBlockManager

from ._core import kernels
from .arrays import INT64, MIN_ELEMENTS
from .build import frame_of, series_of
from .groups import is_numbers, plain

_NAMES = frozenset({"sum", "mean", "min", "max", "median", "std", "var", "prod"})


def _count(values):
    """How many are true, in a row or in each row."""
    if values.ndim == 1:
        return np.count_nonzero(values)
    return np.array([np.count_nonzero(row) for row in values], dtype=np.int64)


def reduce_frame(self, op, name, *, axis=0, skipna=True, numeric_only=False, filter_type=None, **kwds):
    manager = self._mgr
    if name not in _NAMES or type(axis) is not int or axis != 0 or filter_type is not None or type(numeric_only) is not bool:
        return NotImplemented
    if type(self) is not pd.DataFrame or type(manager) is not BlockManager or not plain(self):
        return NotImplemented
    blocks, rows = manager.blocks, len(manager.axes[1])
    if not blocks or not rows:
        return NotImplemented
    if numeric_only and not all(is_numbers(block.values) for block in blocks):
        if not all(is_numbers(block.values) for block in blocks if block.is_numeric):
            return NotImplemented
        manager = self._get_numeric_data()._mgr
        blocks = manager.blocks
        if not blocks:
            return NotImplemented
    counts = name == "sum" and skipna is True and set(kwds.values()) <= {0}  # min_count
    parts = []
    for block in blocks:
        values = block.values
        if is_numbers(values):
            parts.append(op(values, axis=1, skipna=skipna, **kwds))
        elif counts and type(values) is np.ndarray and values.dtype == bool:
            parts.append(_count(values))
        else:
            return NotImplemented
    if not all(type(x) is np.ndarray and x.ndim == 1 and is_numbers(x) for x in parts):
        return NotImplemented
    if len(parts) == 1 and blocks[0].mgr_locs.is_slice_like and blocks[0].mgr_locs.as_slice.step == 1:
        result = parts[0]
    else:
        result = np.empty(len(manager.axes[0]), dtype=np.result_type(*parts))
        for block, x in zip(blocks, parts):
            result[block.mgr_locs.indexer] = x
    return series_of(result, manager.axes[0].view())


def _of_column(values, how, axis, skipna, mask, ddof=1):
    """The sum (0) or mean (1) of a column of flags, or the sum, mean, least (2),
    most (3) or variance (4) of a short column of numbers as numpy rounds it;
    see algo::column_total."""
    if skipna is not True or mask is not None or axis not in (None, 0) or type(values) is not np.ndarray:
        return NotImplemented
    if values.dtype.char == "?" and values.ndim == 1 and values.size and how <= 1:
        true = np.count_nonzero(values)
        return np.float64(true / values.size) if how else np.int64(true)
    found = kernels.column_total(values, how, ddof)
    if type(found) is float:
        return np.float64(found)
    return NotImplemented if found is None else np.int64(found)


def _across(values, skipna, mask):
    """The sums over the columns of a block without a missing number."""
    if skipna is not True or mask is not None or type(values) is not np.ndarray or values.dtype.char != "d" or not values.size:
        return NotImplemented
    with np.errstate(invalid="ignore"):
        sums = np.add.reduce(values, axis=0)
    return NotImplemented if (sums != sums).any() else sums


def total(values, *, axis=None, skipna=True, min_count=0, mask=None):
    if axis == 0 and values.ndim == 2:
        return _across(values, skipna, mask) if type(min_count) is int and min_count <= 0 else NotImplemented
    return _of_column(values, 0, axis, skipna, mask) if type(min_count) is int and min_count <= 0 else NotImplemented


def mean(values, *, axis=None, skipna=True, mask=None):
    if axis == 0 and values.ndim == 2:
        sums = _across(values, skipna, mask)
        return sums if sums is NotImplemented else sums / float(len(values))
    return _of_column(values, 1, axis, skipna, mask)


def least(values, *, axis=None, skipna=True, mask=None):
    return _of_column(values, 2, axis, skipna, mask)


def most(values, *, axis=None, skipna=True, mask=None):
    return _of_column(values, 3, axis, skipna, mask)


def variance(values, *, axis=None, skipna=True, ddof=1, mask=None):
    return _of_column(values, 4, axis, skipna, mask, ddof) if type(ddof) is int else NotImplemented


def deviation(values, *, axis=None, skipna=True, ddof=1, mask=None):
    found = variance(values, axis=axis, skipna=skipna, ddof=ddof, mask=mask)
    return found if found is NotImplemented else np.sqrt(found)


def isna_frame(self):
    manager = self._mgr
    if type(self) is not pd.DataFrame or type(manager) is not BlockManager or not plain(self) or not manager.blocks:
        return NotImplemented
    columns, index = manager.axes
    gone = np.zeros((len(columns), len(index)), dtype=bool)
    for block in manager.blocks:
        values, at = block.values, block.mgr_locs.indexer
        if type(values) is not np.ndarray:
            here = values._codes == -1 if type(values) is pd.Categorical else values.isna()
            if type(here) is not np.ndarray or here.dtype != bool:
                return NotImplemented
            gone[at] = here
        elif values.dtype.kind == "f" and values.size < MIN_ELEMENTS:
            gone[at] = values != values
        elif values.dtype.kind not in "biu":
            gone[at] = isna_of(values)
    return frame_of(gone, index.view(), columns.view())


def median(values, *, axis=None, skipna=True, mask=None):
    """nanmedian of a column, or of each row of a block."""
    if skipna is not True or mask is not None or not is_numbers(values) or not 0 < values.size < MIN_ELEMENTS:
        return NotImplemented
    if values.dtype.char == INT64:
        values = values.astype(np.float64)
    if values.ndim == 1 and axis in (None, 0):
        result, count = kernels.nanmedian(np.ascontiguousarray(values))
        # near the end of float64 numpy gives a warning
        return np.float64(result) if count and -1e300 < result < 1e300 else NotImplemented
    if values.ndim != 2 or axis != 1 or values.shape[1] < 2:
        return NotImplemented
    found = [kernels.nanmedian(np.ascontiguousarray(row)) for row in values]
    result = np.array([x if count else np.nan for x, count in found])
    return NotImplemented if (np.abs(result) >= 1e300).any() else result


def _fill_text(values, value):
    if type(value) is not str or values.dtype.na_value is not np.nan or not len(values):
        return NotImplemented
    gone = kernels.str_isna(np.ascontiguousarray(values._ndarray))
    if gone is None or not gone.any():
        return NotImplemented  # pandas shares the memory then
    result = values._ndarray.copy()
    result[gone] = value
    return values._from_backing_data(result)


def fillna(self, value, limit, inplace):
    """BaseBlockManager.fillna of a column of float64 with one number."""
    if type(self) is not SingleBlockManager or inplace is not False or limit is not None:
        return NotImplemented
    block = self.blocks[0]
    values = block.values
    if type(values) is pd.arrays.StringArray:
        found = _fill_text(values, value)
        return found if found is NotImplemented else type(self)(new_block(found, placement=block.mgr_locs, ndim=1), self.axes[0])
    if not is_numbers(values) or values.dtype.char != "d" or len(values) >= MIN_ELEMENTS or type(value) not in (float, np.float64, int):
        return NotImplemented
    if type(value) is int and not -(1 << 53) <= value <= 1 << 53:
        return NotImplemented
    gone = values != values
    if not gone.any():
        return NotImplemented  # pandas shares the memory then
    result = values.copy()
    result[gone] = value
    return type(self)(new_block(result, placement=block.mgr_locs, ndim=1), self.axes[0])
