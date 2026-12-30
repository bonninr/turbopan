"""Group by over small tables: the way from the names of the keys to the
result, without the many general steps between them. The groups and their
values come from the functions that pandas calls too.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import functools
import inspect

import numpy as np
import pandas as pd
from pandas._libs.lib import no_default
from pandas.core import resample
from pandas.core.dtypes.cast import coerce_indexer_dtype
from pandas.core.dtypes.common import ensure_platform_int
from pandas.core.dtypes.dtypes import CategoricalDtype
from pandas.core.groupby.generic import DataFrameGroupBy, NamedAgg, SeriesGroupBy
from pandas.core.groupby.grouper import Grouping
from pandas.core.groupby.ops import BaseGrouper, BinGrouper
from pandas.core.indexes.api import default_index
from pandas.core.internals.managers import BlockManager
from pandas.core.reshape.concat import _make_concat_multiindex

from . import dates
from ._core import kernels
from .arrays import INT64, MIN_ELEMENTS, NAT, factorize_objects
from .build import frame_like, frame_of_columns, index_of, index_of_names, series_of

_HOWS = frozenset(["sum", "mean", "min", "max", "median", "std", "var", "first", "last", "prod"])
_PICKS, _SUMS = frozenset(["first", "last", "min", "max"]), frozenset(["sum", "mean", "std", "var"])
_RUNS = frozenset(["sum", "mean", "min", "max"])
_NAN_BITS, _NAT_BITS = 0x7FF8 << 48, 1 << 63
_NAMED = _HOWS | {"size", "count", "nunique"}


def plain(x) -> bool:
    """No attrs and default flags, which a result would have to take over."""
    return not x._attrs and x._flags._allows_duplicate_labels


def is_numbers(values) -> bool:
    """float64 or int64 in the order of bytes of this machine."""
    return type(values) is np.ndarray and values.dtype.char in "d" + INT64 and values.dtype.isnative


def groups_of(values, sort=True):
    """(number of each row's group or -1, the keys of the groups), or None."""
    if type(values) is pd.arrays.StringArray:
        if values.dtype.na_value is not np.nan or not len(values):
            return None
        found = factorize_objects(np.ascontiguousarray(values._ndarray), sort)
        return None if found is None else (found[0], values._from_backing_data(found[1]))
    if type(values) is not np.ndarray or not values.size or not values.dtype.isnative:
        return None
    wide = values.dtype
    if wide.char not in "d" + INT64:
        if wide.kind not in "iuf" or wide.itemsize > 4 or values.ndim != 1:
            return None
        values = values.astype(np.float64 if wide.kind == "f" else np.int64)
    codes, keys = kernels.factorize(np.ascontiguousarray(values), sort)
    return codes, keys if keys.dtype == wide else keys.astype(wide)


def level_of(values):
    """factorize_from_iterable: the codes and the sorted distinct values of a
    column that becomes a level of an index."""
    if type(values) in (pd.Series, pd.Index):
        values = values._values
    if type(values) not in (np.ndarray, pd.arrays.StringArray) or values.ndim != 1:
        return NotImplemented
    found = groups_of(values)
    if found is None:
        return NotImplemented
    codes, keys = found
    codes = coerce_indexer_dtype(codes, keys)
    codes.flags.writeable = False
    return codes, index_of(keys)


# ---------------------------------------------------------------------------
# The keys
# ---------------------------------------------------------------------------
def _is_column(key, frame) -> bool:
    """Whether a Series is a column of the frame, on the same memory."""
    return key._name in frame.columns and key._mgr.references_same_values(frame[key._name]._mgr, 0)


def get_grouper(obj, key=None, level=None, sort=True, observed=True, validate=True, dropna=True):
    """For names of columns of a frame, and for Series, Index and arrays with
    a value for each row of a frame or Series."""
    kind = type(obj)
    if (kind is not pd.DataFrame and kind is not pd.Series) or level is not None or not validate:
        return NotImplemented
    listed = type(key) is list
    keys = key if listed else [key]
    index = obj.index
    if not keys or (listed and len(keys) == len(index)):
        return NotImplemented
    framed = kind is pd.DataFrame
    if framed:
        columns = obj.columns
        if type(columns) is not pd.Index or not columns.is_unique or columns.hasnans:
            return NotImplemented
    given, excluded = [], set()
    for key in keys:
        kind, column = type(key), False
        if kind is str:
            if not framed or key in index.names or key not in columns:
                return NotImplemented
            excluded.add(key)
            given.append((obj[key], True))
            continue
        if kind is resample.TimeGrouper and listed and framed:
            groups = dates.known_groups(key, obj)
            if groups is None:
                return NotImplemented
            if key.key is not None:
                excluded.add(key.key)
            given.append((groups, False))
            continue
        if kind is pd.Series or kind is pd.Index:
            name = key.name
            if (name is not None and type(name) is not str) or len(key) != len(index):
                return NotImplemented
            if kind is pd.Series:
                if framed:
                    column = name is not None and _is_column(key, obj)
                elif key._mgr.blocks[0].refs is obj._mgr.blocks[0].refs:
                    return NotImplemented
        elif kind is not np.ndarray or key.ndim != 1 or len(key) != len(index) or key.dtype.kind not in "iufb":
            return NotImplemented
        if column:
            excluded.add(name)
        given.append((key, column))
    groupings = [
        Grouping(index, x, obj=obj, level=None, sort=sort, observed=observed, in_axis=column, dropna=dropna) for x, column in given
    ]
    return BaseGrouper(index, groupings, sort=sort, dropna=dropna), frozenset(excluded), obj


def codes_and_uniques(self):
    """Of one key (Grouping): the row's group and the values of the groups."""
    values = self.grouping_vector
    if type(values) is pd.Categorical and self._observed and self._dropna and self._uniques is None:
        # recoded for this group by: the codes run from 0 and all categories are there
        found = np.arange(len(values.categories), dtype=values._codes.dtype)
        return values.codes, pd.Categorical._simple_new(found, dtype=values.dtype)
    boxed = type(values) in (pd.Series, pd.Index)
    if boxed:
        values = values._values
    if type(values) not in (np.ndarray, pd.arrays.StringArray) or self._uniques is not None or type(self._sort) is not bool or len(values) >= MIN_ELEMENTS:
        return NotImplemented
    found = groups_of(values, self._sort)
    if found is None:
        return NotImplemented
    codes, keys = found
    if not self._dropna and codes.min() < 0:
        return NotImplemented
    return codes, index_of(keys) if boxed else keys


def index_and_ids(self):
    """Of one key that is no category."""
    if len(self._groupings) != 1:
        return NotImplemented
    grouping = self._groupings[0]
    values = grouping.grouping_vector
    if type(values) is pd.Categorical:
        codes, uniques = grouping._codes_and_uniques
        every = grouping._orig_cats
        if not grouping._observed or not grouping._dropna or type(uniques) is not pd.Categorical or not len(uniques) or len(every) > 1000:
            return NotImplemented
        places = coerce_indexer_dtype(every.get_indexer(uniques.categories), every)
        keys = pd.Categorical._simple_new(places, dtype=CategoricalDtype._from_fastpath(every, uniques.ordered))
        index = pd.CategoricalIndex._simple_new(keys)
        index.name = grouping.name
        return index, ensure_platform_int(codes)
    if type(values) in (pd.Series, pd.Index):
        values = values._values
    if type(values) is not pd.arrays.StringArray and (type(values) is not np.ndarray or values.dtype.kind not in "iuf"):
        return NotImplemented
    codes, uniques = grouping._codes_and_uniques
    if codes.dtype != np.intp or type(uniques) not in (pd.Index, np.ndarray, pd.arrays.StringArray):
        return NotImplemented
    index = uniques._view() if type(uniques) is pd.Index else index_of(uniques)
    index.name = grouping.name
    return index, codes


def bin_index_and_ids(self):
    """Of the steps of a resampling."""
    index, bins = self.binlabels, self.bins
    if type(index) is not pd.DatetimeIndex or not len(bins) or index.asi8[0] == NAT:
        return NotImplemented
    counts = bins.copy()
    counts[1:] -= bins[:-1]
    return index, np.repeat(np.arange(len(bins)), counts)


# ---------------------------------------------------------------------------
# The values
# ---------------------------------------------------------------------------
def _ends_of_bins(bins, ids, groups, values, last):
    """The first or last value of bins that all have rows, or None where one is missing."""
    if len(bins) != groups or ids[0] != 0 or bins[0] <= 0 or bins[-1] != len(ids) or not (bins[1:] > bins[:-1]).all():
        return None
    found = values[:, bins - 1 if last else np.concatenate([[0], bins[:-1]])]
    return None if found.dtype.kind == "f" and (found != found).any() else found


def is_monotonic(self):
    """BaseGrouper.is_monotonic"""
    ids = self.ids
    return kernels.never_falls(np.ascontiguousarray(ids)) if type(ids) is np.ndarray and ids.dtype == np.int64 and ids.size else NotImplemented


def _of_runs(grouper, values, how, min_count, kwargs):
    """The value of each group where the rows of a group lie together, or None.
    The sums are those of numpy, which pandas has add up such rows."""
    if how not in _RUNS or min_count > (how != "sum") or kwargs.get("skipna", True) is not True or set(kwargs) - {"skipna"}:
        return None
    ids, groups = grouper.ids, grouper.ngroups
    if ids.dtype != np.int64 or not groups or not values.size or not grouper.is_monotonic:
        return None
    ids, values = np.ascontiguousarray(ids), np.ascontiguousarray(values)
    if len(ids) >= max(MIN_ELEMENTS, groups << 14):  # few groups: every task takes a part of each
        result, counts = kernels.group_agg(how, ids, values, groups, int(min_count), 1)
        return None if result.dtype.kind == "i" and counts.min() < (how != "sum") else result
    return kernels.group_runs(how, ids, values, groups)


def shift(self, periods=1, freq=None, fill_value=no_default, suffix=None):
    """SeriesGroupBy.shift where the rows of a group lie together."""
    if type(self) is not SeriesGroupBy or type(periods) is not int or not periods or freq is not None or fill_value is not no_default or suffix:
        return NotImplemented
    obj, ids = self.obj, self._grouper.ids
    values = obj._values
    times = type(values) in (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray)
    if type(obj) is not pd.Series or not plain(obj) or not (times or is_numbers(values)) or ids.dtype != np.int64 or not len(ids):
        return NotImplemented
    source = np.ascontiguousarray(values._ndarray if times else values)
    if not source.dtype.isnative:
        return NotImplemented
    found = kernels.shift_runs(np.ascontiguousarray(ids), source.view(np.int64), periods, source.dtype.char == INT64, _NAT_BITS if times else _NAN_BITS)
    if found is None:
        return NotImplemented
    found = values._from_backing_data(found.view(source.dtype)) if times else found.view(np.float64)
    return series_of(found, obj.index, obj._name)


def cython_transform(self, how, numeric_only=False, **kwargs):
    """SeriesGroupBy.cumsum where the rows of a group lie together."""
    if how != "cumsum" or type(self) is not SeriesGroupBy or kwargs.get("skipna", True) is not True or set(kwargs) - {"skipna"}:
        return NotImplemented
    obj, ids = self.obj, self._grouper.ids
    if type(obj) is not pd.Series or not plain(obj) or not is_numbers(obj._values) or ids.dtype != np.int64 or not len(ids):
        return NotImplemented
    found = kernels.cumsum_runs(np.ascontiguousarray(ids), np.ascontiguousarray(obj._values), self._grouper.ngroups)
    return NotImplemented if found is None else series_of(found, obj.index, obj._name)


def _picked(grouper, values, how, min_count, kwargs):
    """The value of each group from the kernel, or None. One of the values is
    the same whichever way it is found, and so are the sums of up to 2^15 rows,
    which one thread adds up in their order."""
    found = _of_runs(grouper, values, how, min_count, kwargs)
    if found is not None:
        return found
    if values.size >= MIN_ELEMENTS or (how not in _PICKS and (how not in _SUMS or values.shape[1] > 1 << 15)):
        return None
    if how in ("sum", "mean") and grouper.is_monotonic:
        return None  # pandas adds rows that lie by group in another way
    ddof = kwargs.get("ddof", 1)
    if kwargs.get("skipna", True) is not True or set(kwargs) - {"skipna", "ddof"} or type(ddof) is not int:
        return None
    ids, groups = grouper.ids, grouper.ngroups
    if ids.dtype != np.int64 or not groups or not values.size:
        return None
    if how in ("first", "last") and type(grouper) is BinGrouper and min_count <= 1:
        found = _ends_of_bins(grouper.bins, ids, groups, values, how == "last")
        if found is not None:
            return found
    result, counts = kernels.group_agg(how, np.ascontiguousarray(ids), np.ascontiguousarray(values), groups, int(min_count), ddof)
    if result.dtype.kind == "i" and counts.min() < max(0 if how == "sum" else 1, min_count):
        return None  # empty groups turn the result into float64
    return result


def aggregate(self, how, alt=None, numeric_only=False, min_count=-1, **kwargs):
    """GroupBy._cython_agg_general for columns of numbers."""
    kind, grouper = type(self), self._grouper
    if how not in _HOWS or type(numeric_only) is not bool or type(grouper) not in (BaseGrouper, BinGrouper):
        return NotImplemented
    if not self.as_index:
        if kind is not SeriesGroupBy or type(self.obj._name) is not str or not grouper.ngroups:
            return NotImplemented
        self.as_index = True  # for the results alone
        try:
            found = aggregate(self, how, alt, numeric_only, min_count, **kwargs)
        finally:
            self.as_index = False
        if found is not NotImplemented:
            found = _with_keys(grouper, [found._values], index_of_names([found._name]))
        return NotImplemented if found is None else found
    if kind is SeriesGroupBy:
        obj = self.obj
        values = obj._values
        if type(obj) is not pd.Series or not plain(obj) or not is_numbers(values):
            return NotImplemented
        result = _picked(grouper, values[None, :], how, min_count, kwargs)
        result = result[0] if result is not None else grouper._cython_operation(values, how, axis=0, min_count=min_count, **kwargs)
        return series_of(result, grouper.result_index, obj._name)
    if kind is not DataFrameGroupBy or type(self.obj) is not pd.DataFrame or not plain(self.obj):
        return NotImplemented
    manager = self._obj_with_exclusions._mgr
    if type(manager) is not BlockManager or not manager.blocks or not all(is_numbers(block.values) for block in manager.blocks):
        return NotImplemented
    blocks = [_picked(grouper, block.values, how, min_count, kwargs) for block in manager.blocks]
    blocks = [
        grouper._cython_operation(block.values, how, axis=1, min_count=min_count, **kwargs) if x is None else x
        for x, block in zip(blocks, manager.blocks)
    ]
    return frame_like(manager, blocks, [manager.axes[0].view(), grouper.result_index])


def aggregate_several(self, arg, *args, **kwargs):
    """SeriesGroupBy.agg(["mean", "size"])."""
    if type(self) is not SeriesGroupBy or type(arg) is not list or not arg or args or set(kwargs.values()) - {None}:
        return NotImplemented
    if type(self.obj) is not pd.Series or not plain(self.obj) or not is_numbers(self.obj._values):
        return NotImplemented
    for name in arg:
        if type(name) is not str or name not in _NAMED:
            return NotImplemented
    # as pandas does it, whatever as_index says
    as_index, self.as_index = self.as_index, True
    try:
        parts = [getattr(self, name)()._values for name in arg]
    finally:
        self.as_index = as_index
    if not all(is_numbers(x) for x in parts):
        return NotImplemented
    return frame_of_columns(parts, self._grouper.result_index, index_of_names(arg))


@functools.lru_cache(64, typed=True)
def _two_levels(keys, lists, name):
    """The columns of results named by column and function."""
    return _make_concat_multiindex([index_of_names(hows) for hows in lists], pd.Index(list(keys), name=name), None, [name])


def _wanted(func, given, columns):
    """[(column, function)] and the function that names the results of an
    aggregation by column, or None. `columns` are those that may be named."""
    if func is None:
        pairs = []
        for x in given.values():
            if type(x) is NamedAgg and not x.args and not x.kwargs:
                x = (x.column, x.aggfunc)
            elif type(x) is not tuple or len(x) != 2:
                return None
            pairs.append(x)
        return pairs, lambda: index_of_names(given)
    if given:
        return None
    if type(func) is list:
        func = dict.fromkeys(columns, func)
        keys = columns
    elif type(func) is dict:
        keys = index_of_names(func) if all(type(key) is str for key in func) else pd.Index(list(func))
        keys.name = columns.name
    else:
        return None
    if all(type(how) is str for how in func.values()):
        return list(func.items()), lambda: keys
    lists = [[how] if type(how) is str else how for how in func.values()]
    if not all(type(hows) is list and hows and all(type(how) is str for how in hows) and len(set(hows)) == len(hows) for hows in lists):
        return None
    if isinstance(keys.dtype, pd.StringDtype) and keys.dtype == index_of_names(["a"]).dtype:
        names = lambda: _two_levels(tuple(keys), tuple(map(tuple, lists)), keys.name)._view()
    else:
        names = lambda: _make_concat_multiindex([index_of_names(hows) for hows in lists], keys, None, keys.names)
    return [(key, how) for key, hows in zip(func, lists) for how in hows], names


def aggregate_columns(self, func=None, *args, engine=None, engine_kwargs=None, **kwargs):
    """DataFrameGroupBy.agg(name=(column, "mean")), agg({column: "mean"}) and
    agg(["mean", "max"]): every result is that of the method of one column."""
    if type(func) is str or args or engine is not None or engine_kwargs is not None or type(self) is not DataFrameGroupBy:
        return NotImplemented
    obj, grouper, chosen = self.obj, self._grouper, self._selection
    if type(obj) is not pd.DataFrame or not plain(obj) or type(grouper) not in (BaseGrouper, BinGrouper):
        return NotImplemented
    columns = obj.columns
    if type(columns) is not pd.Index or not columns.is_unique or (chosen is not None and type(chosen) is not list):
        return NotImplemented
    if chosen is not None:
        places = columns.get_indexer(chosen)
        if len(set(chosen)) < len(chosen) or (places < 0).any():
            return NotImplemented
        columns = columns.take(places)
    elif type(func) is list:
        columns = self._obj_with_exclusions.columns
    if not len(columns) or not grouper.ngroups:
        return NotImplemented
    wanted = _wanted(func, kwargs, columns)
    if wanted is None or not wanted[0]:
        return NotImplemented
    pairs, names = wanted
    if not all(type(how) is str and how in _NAMED for _, how in pairs):
        return NotImplemented
    index, grouped, parts = grouper.result_index, {}, []
    try:
        for key, how in pairs:
            one = grouped.get(key)
            if one is None:
                if key not in columns:
                    return NotImplemented
                one = grouped[key] = self._gotitem(key, 1, obj[key])
                one.as_index = True
            part = getattr(one, how)()
            if type(part) is not pd.Series or part.index is not index:
                return NotImplemented
            parts.append(part._values)
    except Exception:
        return NotImplemented  # pandas says what is wrong
    result = frame_of_columns(parts, index, names())
    if self.as_index:
        return result
    if type(func) is list:
        return result.reset_index()
    whole = _with_keys(grouper, parts, names())
    if whole is not None:
        return whole
    result = self._insert_inaxis_grouper(result)
    result.index = pd.RangeIndex(len(result))
    return result


def _with_keys(grouper, parts, names):
    """The columns `parts` after those of the group keys, or None."""
    keys, columns = grouper.names, list(grouper.get_group_levels())[::-1]
    if type(names) is not pd.Index or not all(type(key) is str for key in keys) or not all(type(name) is str for name in names):
        return None
    if len({*keys, *names}) < len(keys) + len(names):
        return None
    if not all(type(x) is pd.Index and (is_numbers(x._values) or type(x._values) is pd.arrays.StringArray) for x in columns):
        return None
    whole = index_of_names([*keys, *names])
    if whole.dtype != names.dtype:
        return None
    whole.name = names.name
    return frame_of_columns([*(x._values for x in columns), *parts], default_index(len(columns[0])), whole)


# Which methods of pandas take `axis`, as their signatures say.
_TAKES_AXIS = {}


def apply_str(self):
    """Apply.apply_str: agg("mean") without taking the signature apart each time."""
    obj, name = self.obj, self.func
    if type(name) is not str or self.axis != 0 or name in obj.__dict__:
        return NotImplemented
    method = getattr(type(obj), name, None)
    if not str(getattr(method, "__module__", None)).startswith("pandas."):
        return NotImplemented
    takes = _TAKES_AXIS.get(method)
    if takes is None:
        found = inspect.getfullargspec(getattr(obj, name))
        takes = _TAKES_AXIS[method] = "axis" in found.args or "axis" in found.kwonlyargs
    if takes and not isinstance(obj, (SeriesGroupBy, DataFrameGroupBy)):
        self.kwargs["axis"] = self.axis
    return self._apply_str(obj, name, *self.args, **self.kwargs)


def size(self):
    """GroupBy.size"""
    kind, obj, grouper = type(self), self.obj, self._grouper
    if type(grouper) not in (BaseGrouper, BinGrouper) or not self.as_index or not plain(obj):
        return NotImplemented
    if kind is SeriesGroupBy and type(obj) is pd.Series and type(obj._values) in (np.ndarray, pd.arrays.StringArray):
        if isinstance(obj.dtype, pd.StringDtype) and obj.dtype.na_value is pd.NA:
            return NotImplemented
        name = obj._name
    elif kind is DataFrameGroupBy and type(obj) is pd.DataFrame:
        name = None
    else:
        return NotImplemented
    ids, groups = grouper.ids, grouper.ngroups
    if ids.dtype != np.int64 or not groups:
        return NotImplemented
    return series_of(kernels.group_count(np.ascontiguousarray(ids), groups), grouper.result_index, name)


def count(self):
    """GroupBy.count of one column of numbers."""
    obj, grouper = self.obj, self._grouper
    if type(self) is not SeriesGroupBy or type(obj) is not pd.Series or not plain(obj) or not self.as_index:
        return NotImplemented
    if type(grouper) not in (BaseGrouper, BinGrouper) or not is_numbers(obj._values):
        return NotImplemented
    ids, groups = grouper.ids, grouper.ngroups
    if ids.dtype != np.int64 or not groups:
        return NotImplemented
    counts = kernels.group_count(np.ascontiguousarray(ids), groups, np.ascontiguousarray(obj._values))
    return series_of(counts, grouper.result_index, obj._name)


# The names in the error for a call with too many arguments.
size.__qualname__, count.__qualname__ = "GroupBy.size", "GroupBy.count"
