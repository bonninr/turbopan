"""Rows told apart by group numbers or by several columns: group by over many
keys, duplicates, the place of a row in its group.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.core.groupby.generic import DataFrameGroupBy, SeriesGroupBy
from pandas.core.indexes.api import default_index

from ._core import kernels
from .arrays import ANY, MIN_ELEMENTS, factorize_objects, is_plain, key_array, objects

_INT = np.dtype(np.int64)
_MOST = np.iinfo(np.int64).max
_OWN_MISSING = (pd.arrays.StringArray, pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray, pd.arrays.PeriodArray, pd.Categorical)
_KEEP = {"first": 0, "last": 1, False: 2}


def _labels(x, least=MIN_ELEMENTS):
    """Group numbers as contiguous int64, or None."""
    if not is_plain(x) or x.ndim != 1 or x.size < least or x.dtype.kind != "i":
        return None
    return np.ascontiguousarray(x, dtype=np.int64)


def group_index(labels, shape, sort, xnull):
    columns = [_labels(x) for x in labels]
    if not columns or len(columns) != len(shape) or any(c is None or len(c) != len(columns[0]) for c in columns):
        return NotImplemented
    lifts = [0 if xnull else int(kernels.has_negative(c)) for c in columns]
    strides, room = [], 1
    for size, lift in zip(reversed(shape), reversed(lifts)):
        strides.append(room)
        room *= int(size) + lift
        if not 0 < room < _MOST:
            return NotImplemented  # does not fit, or there are no groups
    return kernels.combine_labels(columns, strides[::-1], lifts, bool(xnull))


def compress_group_index(group_index, sort=True):
    ids = _labels(group_index)
    if ids is None:
        return NotImplemented
    if ids[0] >= 0:
        found = kernels.number_runs(ids)
        if found is not None:
            return found[0], ids[found[1]]
    return kernels.factorize(ids, bool(sort), True)


def split_index(comp_labels, shape):
    """sorting._decons_group_index: the labels that group_index put together."""
    ids = _labels(comp_labels)
    found = None if ids is None else kernels.split_labels(ids, [int(size) for size in shape])
    return NotImplemented if found is None else found


def group_sorter(group_index, ngroups):
    ids = _labels(group_index)
    return NotImplemented if ids is None else kernels.argsort(ids, True, True)


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------
def _row_key(values):
    """(8-byte keys, whether numbers below 0 are missing) of a column whose
    missing values all count as equal, or None."""
    if isinstance(values, pd.Categorical):
        return np.ascontiguousarray(values._codes, dtype=np.int64), True
    if is_plain(values) and values.dtype == bool and values.ndim == 1:
        return values.astype(np.int64), False
    if type(values) is pd.arrays.PeriodArray:
        return np.ascontiguousarray(values._ndarray), False
    texts = objects(values, ANY)
    if texts is None:
        keys = key_array(values)
        return None if keys is None else (keys, False)
    found = kernels.factorize_objects(texts, False)
    return None if found is None else (found[0], True)


def _one_missing(values):
    """Whether the missing items of an object array are one and the same, so
    that a hash table of objects takes them for equal."""
    texts = objects(values, ANY)
    return texts is None or len({id(x) for x in texts[pd.isna(texts)].tolist()}) < 2


def duplicated(values, keep="first", mask=None):
    if type(keep) not in (str, bool) or keep not in _KEEP:
        return NotImplemented
    if type(values) not in _OWN_MISSING:  # these come with a mask that _row_key knows
        if type(values) is not np.ndarray or mask is not None or (values.dtype == object and not _one_missing(values)):
            return NotImplemented
    key = _row_key(values)
    if key is None:
        return NotImplemented
    found = kernels.repeated_rows([key[0]], [key[1]], _KEEP[keep])
    return NotImplemented if found is None else found


def frame_duplicated(self, subset=None, keep="first"):
    if type(self) is not pd.DataFrame or type(keep) not in (str, bool) or keep not in _KEEP:
        return NotImplemented
    columns = self.columns
    if not columns.is_unique or isinstance(columns, pd.MultiIndex):
        return NotImplemented
    if subset is None:
        places = range(len(columns))
    elif type(subset) in (list, str):
        names = [subset] if type(subset) is str else subset
        if not all(type(name) in (str, int) and name in columns for name in names):
            return NotImplemented
        places = sorted({columns.get_loc(name) for name in names})
    else:
        return NotImplemented
    if len(places) < 2:
        return NotImplemented
    manager, keys = self._mgr, []
    for place in places:
        key = _row_key(manager.iget_values(place))
        if key is None:
            return NotImplemented
        keys.append(key)
    found = kernels.repeated_rows([k for k, _ in keys], [codes for _, codes in keys], _KEEP[keep])
    if found is None:
        return NotImplemented
    return pd.Series(found, index=self.index, copy=False).__finalize__(self, method="duplicated")


# ---------------------------------------------------------------------------
# Group by
# ---------------------------------------------------------------------------
def _plain_groups(self):
    """The group numbers of a group by, or None."""
    return _labels(self._grouper.ids, ANY) if type(self) in (SeriesGroupBy, DataFrameGroupBy) else None


def cumcount(self, ascending=True):
    ids = _plain_groups(self)
    if ids is None or type(ascending) is not bool:
        return NotImplemented
    found = kernels.number_in_group(ids, self._grouper.ngroups, not ascending)
    if not self._grouper.has_dropped_na:
        return found
    result = found.astype(np.float64)
    result[found < 0] = np.nan
    return result


def group_ends(self, arg):
    """The mask behind head(n) and tail(n)."""
    if type(arg) is not slice or arg.step is not None:
        return NotImplemented
    if type(arg.stop) is int and arg.stop >= 0 and arg.start is None:
        most, last = arg.stop, False
    elif type(arg.start) is int and arg.start < 0 and arg.stop is None:
        most, last = -arg.start, True
    else:
        return NotImplemented
    ids = _plain_groups(self)
    if ids is None:
        return NotImplemented
    return kernels.ends_of_groups(ids, self._grouper.ngroups, most, last)


def group_nunique(self, dropna=True):
    ids = _plain_groups(self)
    if ids is None or dropna is not True:
        return NotImplemented
    key = _row_key(self.obj._values)
    if key is None:
        return NotImplemented
    counts = kernels.group_nunique(ids, key[0], self._grouper.ngroups, key[1])
    result = self.obj._constructor(counts, index=self._grouper.result_index, name=self.obj.name)
    if not self.as_index:
        result = self._insert_inaxis_grouper(result)
        result.index = default_index(len(result))
    return result
