"""Short ways through calls that pandas puts together from many smaller ones:
describe, pivot_table, crosstab, get_dummies, value_counts, cut.

They answer the plain cases and leave the others to pandas: exact Series and
DataFrame with default flags and no attrs, columns of 8-byte numbers and of
text. Group values come from pandas' own group functions or from the kernels
that stand in for them, so that the values are the same ones.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
from pandas.core.dtypes.dtypes import CategoricalDtype
from pandas.core.groupby.generic import SeriesGroupBy
from pandas.core.groupby.ops import BaseGrouper, WrappedCythonOp
from pandas.core.indexes.api import default_index
from pandas.core.internals.managers import BlockManager
from pandas.core.reshape import pivot, tile
from pandas.io.formats.format import format_percentiles

from . import margins as tables
from ._core import kernels
from .arrays import INT64, MIN_ELEMENTS
from .build import frame_of, index_of, index_of_names, series_of
from .groups import _PICKS, _SUMS, groups_of, is_numbers, plain

_QUARTERS = np.array([0.25, 0.5, 0.75])


def _plain_frame(x) -> bool:
    return type(x) is pd.DataFrame and plain(x) and type(x._mgr) is BlockManager


# ---------------------------------------------------------------------------
# describe
# ---------------------------------------------------------------------------
@functools.lru_cache(64)
def _stat_names(shares):
    """The labels of a description. Their hash table is kept with them."""
    return pd.Index(["count", "mean", "std", "min", *format_percentiles(np.array(shares)), "max"])


def describe(self, percentiles=None, include=None, exclude=None):
    kind = type(self)
    if include is not None or exclude is not None or (kind is not pd.Series and kind is not pd.DataFrame) or not plain(self):
        return NotImplemented
    if not len(self):
        return NotImplemented
    if percentiles is None:
        shares = _QUARTERS
    elif type(percentiles) in (list, tuple, np.ndarray):
        try:
            shares = np.asarray(percentiles, dtype=np.float64)
        except (TypeError, ValueError):
            return NotImplemented
        if shares.ndim != 1 or not ((shares >= 0) & (shares <= 1)).all():
            return NotImplemented
        shares = np.unique(shares)
        if len(shares) < len(percentiles):
            return NotImplemented
    else:
        return NotImplemented
    if kind is pd.Series:
        values = self._values
        if not is_numbers(values):
            return NotImplemented
        found = kernels.describe(values[None, :], shares)
        if found is None:
            return NotImplemented
        return series_of(found[0], _stat_names(tuple(shares.tolist()))._view(), self._name)
    if type(self._mgr) is not BlockManager:
        return NotImplemented
    blocks = []
    for block in self._mgr.blocks:
        values = block.values
        if is_numbers(values):
            blocks.append((block.mgr_locs.as_array, values))
        elif type(values) is np.ndarray:
            if values.dtype.char not in "O?":
                return NotImplemented
        elif type(values.dtype) not in (pd.StringDtype, CategoricalDtype):
            return NotImplemented
    if not blocks:
        return NotImplemented
    found = [kernels.describe(values, shares) for _, values in blocks]
    if any(x is None for x in found):
        return NotImplemented
    places, table = blocks[0][0], found[0]
    if len(blocks) > 1:
        places, table = np.concatenate([at for at, _ in blocks]), np.concatenate(found)
        order = np.argsort(places)
        places, table = places[order], table[order]
    return frame_of(table, _stat_names(tuple(shares.tolist()))._view(), self.columns.take(places))


def describe_groups(self, percentiles=None, include=None, exclude=None):
    """SeriesGroupBy.describe of numbers: a row for each group from its rows."""
    grouper = self._grouper
    if type(self) is not SeriesGroupBy or percentiles is not None or include is not None or exclude is not None:
        return NotImplemented
    if not self.as_index or not self.sort or type(grouper) is not BaseGrouper or not 0 < grouper.ngroups <= 1 << 14:
        return NotImplemented
    obj, ids, index = self.obj, grouper.ids, grouper.result_index
    values = obj._values
    if type(obj) is not pd.Series or not plain(obj) or not is_numbers(values) or type(index) is not pd.Index or ids.dtype != np.int64:
        return NotImplemented
    counts = np.bincount(ids[ids >= 0], minlength=grouper.ngroups)
    if len(counts) != len(index) or not counts.all():
        return NotImplemented
    values = values[np.argsort(ids, kind="stable")[len(ids) - counts.sum() :]][None, :]
    ends = np.cumsum(counts).tolist()
    rows = [kernels.describe(values[:, a:b], _QUARTERS) for a, b in zip([0, *ends], ends)]
    if any(row is None for row in rows):
        return NotImplemented
    return frame_of(np.ascontiguousarray(np.concatenate(rows).T), index, _stat_names(tuple(_QUARTERS.tolist()))._view())


# ---------------------------------------------------------------------------
# Groups of one or two columns
# ---------------------------------------------------------------------------
def _column(frame, name):
    """The values of a column, or None. `name` stands for one column."""
    columns = frame.columns
    if type(name) not in (str, int) or isinstance(columns, pd.MultiIndex):
        return None
    try:
        place = columns.get_loc(name)
    except (KeyError, TypeError):
        return None
    return frame._mgr.iget_values(place) if type(place) is int else None


def _cells(rows, columns, n):
    """Codes of the cells of a table and its shape, or None where the table
    has many more cells than there are rows."""
    (down, row_keys), (across, column_keys) = rows, columns
    height, width = len(row_keys), len(column_keys)
    if not height or not width or height * width > 16 * n + 1024:
        return None
    return kernels.combine_labels([down, across], [width, 1], [0, 0], True), height, width


def _table(cells, present, rows, columns):
    """The cells as a frame, without the rows and columns that nothing is in."""
    (row_keys, row_name), (column_keys, column_name) = rows, columns
    for axis in (0, 1):
        used = present.any(axis=1 - axis)
        if not used.all():
            cells = cells[used] if axis == 0 else cells[:, used]
            present = present[used] if axis == 0 else present[:, used]
            if axis == 0:
                row_keys = row_keys[used]
            else:
                column_keys = column_keys[used]
    return frame_of(np.ascontiguousarray(cells.T), index_of(row_keys, row_name), index_of(column_keys, column_name))


_LEAST_COUNT = {"mean": -1, "sum": 0, "min": -1, "max": -1}


def pivot_table(
    data, values=None, index=None, columns=None, aggfunc="mean", fill_value=None, margins=False, dropna=True, margins_name="All", observed=True, sort=True, **kwargs
):
    if not _plain_frame(data) or kwargs or fill_value is not None or type(margins) is not bool or dropna is not True or observed is not True or sort is not True:
        return NotImplemented
    if margins or type(values) is list or (type(index) is list and len(index) > 1):
        return _pivot_of_several(data, values, index, columns, aggfunc, margins_name if margins else None)
    index = index[0] if type(index) is list and len(index) == 1 else index
    columns = columns[0] if type(columns) is list and len(columns) == 1 else columns
    if type(aggfunc) is not str or aggfunc not in _LEAST_COUNT or values is None or index is None or columns is None:
        return NotImplemented
    numbers, down, across = _column(data, values), _column(data, index), _column(data, columns)
    if numbers is None or down is None or across is None or index == columns or values in (index, columns):
        return NotImplemented
    if not is_numbers(numbers):
        return NotImplemented
    rows, across = groups_of(down), groups_of(across)
    if rows is None or across is None:
        return NotImplemented
    n = len(numbers)
    cells = _cells(rows, across, n)
    if cells is None:
        return NotImplemented
    ids, height, width = cells
    if n < MIN_ELEMENTS and bool((ids[1:] >= ids[:-1]).all()):
        return NotImplemented  # rows that lie by group are added in another way
    if n <= 1 << 15 and aggfunc in _SUMS | _PICKS:
        found = kernels.group_agg(aggfunc, ids, np.ascontiguousarray(numbers)[None, :], height * width, _LEAST_COUNT[aggfunc], 1)[0][0]
    else:
        op = WrappedCythonOp(how=aggfunc, has_dropped_na=True)
        found = op.cython_operation(values=numbers, axis=0, min_count=_LEAST_COUNT[aggfunc], comp_ids=ids, ngroups=height * width)
    present = kernels.group_count(ids, height * width) > 0
    if found.dtype.kind == "f":
        present &= found == found
        if not present.all():
            found[~present] = np.nan
    elif not present.all():
        found = found.astype(np.float64)
        found[~present] = np.nan
    if not present.any():
        return NotImplemented
    shape = (height, width)
    return _table(found.reshape(shape), present.reshape(shape), (rows[1], index), (across[1], columns))


def _pivot_of_several(data, values, index, columns, aggfunc, total):
    single = type(values) is not list
    values, index, columns = (x if type(x) is list else [x] for x in (values, index, columns))
    if type(aggfunc) is not str or aggfunc not in _LEAST_COUNT or not values or not index or len(columns) != 1 or not len(data):
        return NotImplemented
    if any(type(x) is not str or x not in data.columns for x in (*values, *index, *columns)) or not data.columns.is_unique:
        return NotImplemented
    found = tables.pivoted(data, values, single, index, columns, aggfunc, total)
    return NotImplemented if found is None else found


def _count_of_several(index, columns, total):
    """crosstab of lists of Series, or with totals."""
    index, columns = (x if type(x) is list else [x] for x in (index, columns))
    keys = [*index, *columns]
    if not index or len(columns) != 1 or any(type(x) is not pd.Series or not plain(x) for x in keys) or not len(keys[0]):
        return NotImplemented
    first = keys[0].index
    if any(x.index is not first and not (first.is_unique and x.index.equals(first)) for x in keys):
        return NotImplemented
    names = [f"row_{k}" if x.name is None else x.name for k, x in enumerate(index)] + ["col_0" if columns[0].name is None else columns[0].name]
    if any(type(x) is not str for x in names) or len(set(names)) < len(names):
        return NotImplemented
    found = tables.counted([x._values for x in index], [columns[0]._values], names, total)
    return NotImplemented if found is None else found


def crosstab(
    index, columns, values=None, rownames=None, colnames=None, aggfunc=None, margins=False, margins_name="All", dropna=True, normalize=False
):
    if values is not None or aggfunc is not None or type(margins) is not bool or dropna is not True:
        return NotImplemented
    if rownames is not None or colnames is not None:
        return NotImplemented
    if margins or type(index) is list:
        table = _count_of_several(index, columns, margins_name if margins else None)
        if table is NotImplemented or normalize is False:
            return table
        return pivot._normalize(table, normalize=normalize, margins=margins, margins_name=margins_name)
    if type(index) is not pd.Series or type(columns) is not pd.Series or not plain(index) or not plain(columns):
        return NotImplemented
    if index.index is not columns.index and not (index.index.is_unique and index.index.equals(columns.index)):
        return NotImplemented
    rows, across = groups_of(index._values), groups_of(columns._values)
    if rows is None or across is None:
        return NotImplemented
    cells = _cells(rows, across, len(index))
    if cells is None:
        return NotImplemented
    ids, height, width = cells
    counts = kernels.group_count(ids, height * width).reshape(height, width)
    present = counts > 0
    if not present.any():
        return NotImplemented
    row_name = "row_0" if index.name is None else index.name
    column_name = "col_0" if columns.name is None else columns.name
    table = _table(counts, present, (rows[1], row_name), (across[1], column_name))
    return table if normalize is False else pivot._normalize(table, normalize=normalize, margins=False, margins_name=margins_name)


# ---------------------------------------------------------------------------
# get_dummies, value_counts
# ---------------------------------------------------------------------------
def _of_categories(values):
    """Codes and categories, which count whether they come up or not."""
    keys = values.categories
    return (values.codes.astype(np.int64), keys) if len(values) and keys.dtype != object else None


def mode(self, dropna=True):
    """Series.mode of numbers and text."""
    if type(self) is not pd.Series or dropna is not True or not plain(self):
        return NotImplemented
    values = self._values
    if type(values) is np.ndarray and values.dtype.char not in "d" + INT64:
        return NotImplemented
    found = groups_of(values)
    if found is None or not len(found[1]):
        return NotImplemented
    codes, keys = found
    counts = kernels.group_count(codes, len(keys))
    keys = keys[counts == counts.max()]
    if type(keys) is np.ndarray and (keys == 0).any():
        return NotImplemented  # the sign of the zero that came first
    return series_of(keys, default_index(len(keys)), self._name)


def get_dummies(data, prefix=None, prefix_sep="_", dummy_na=False, columns=None, sparse=False, drop_first=False, dtype=None):
    if type(prefix_sep) is not str or dummy_na is not False or sparse is not False or type(drop_first) is not bool:
        return NotImplemented
    kind = np.dtype(bool)
    if dtype is not None:
        if dtype not in (bool, int, float) and not isinstance(dtype, np.dtype):
            return NotImplemented
        kind = np.dtype(dtype)
        if kind.char not in "?dlqfibhBHILQ":
            return NotImplemented
    if type(data) is pd.Series and plain(data):
        if prefix is not None and type(prefix) is not str:
            return NotImplemented
        found = groups_of(data._values)
        if found is None or len(found[1]) <= drop_first:
            return NotImplemented
        codes, keys = found
        flags = kernels.one_hot(codes, len(keys))[int(drop_first) :]
        names = index_of(keys) if prefix is None else index_of_names([f"{prefix}{prefix_sep}{key}" for key in keys.tolist()])
        return frame_of(flags.astype(kind, copy=False), data.index, names[1:] if drop_first else names)
    if not _plain_frame(data) or not len(data) or prefix is not None or not data.columns.is_unique:
        return NotImplemented
    if columns is None:
        columns = []
        for name, kept in zip(data.columns, data.dtypes):
            if isinstance(kept, (pd.StringDtype, CategoricalDtype)):
                columns.append(name)
            elif not isinstance(kept, np.dtype) or kept.kind == "O":
                return NotImplemented
        rest = None if len(columns) == len(data.columns) else [i for i, name in enumerate(data.columns) if name not in columns]
    elif type(columns) is list:
        rest = None if len(columns) == len(data.columns) else [i for i, name in enumerate(data.columns) if name not in columns]
    else:
        return NotImplemented
    if not columns or len(set(columns)) < len(columns):
        return NotImplemented
    parts, names = [], []
    for name in columns:
        values = _column(data, name)
        found = None if values is None else _of_categories(values) if type(values) is pd.Categorical else groups_of(values)
        if found is None or len(found[1]) <= drop_first:
            return NotImplemented
        parts.append(found)
        names += [f"{name}{prefix_sep}{key}" for key in found[1].tolist()[int(drop_first) :]]
    if len(parts) == 1:
        flags = kernels.one_hot(parts[0][0], len(parts[0][1]))[int(drop_first) :]
    else:
        flags = np.concatenate([kernels.one_hot(codes, len(keys))[int(drop_first) :] for codes, keys in parts])
    result = frame_of(flags.astype(kind, copy=False), data.index, index_of_names(names))
    return result if rest is None else pd.concat([data.iloc[:, rest], result], axis=1)


def value_counts(values, sort=True, ascending=False, normalize=False, bins=None, dropna=True):
    if type(values) is not pd.Series or bins is not None or dropna is not True or type(ascending) is not bool or type(sort) is not bool:
        return NotImplemented
    array = values._values
    if type(array) is np.ndarray and array.size >= 2 * MIN_ELEMENTS:
        return NotImplemented  # the kernel counts without codes
    found = groups_of(array, False)
    if found is None:
        return NotImplemented
    codes, keys = found
    counts = kernels.group_count(codes, len(keys))
    if sort:
        order = np.argsort(counts if ascending else -counts, kind="stable")
        keys, counts = keys[order], counts[order]
    result = series_of(counts, index_of(keys, values.name), "proportion" if normalize else "count")
    return result / result.sum() if normalize else result


# ---------------------------------------------------------------------------
# cut
# ---------------------------------------------------------------------------
_EXACT = 1 << 53  # integers up to here are float64 numbers as well


def _as_floats(index):
    """The numbers of an index as float64, or None where that loses any."""
    if type(index) is not pd.Index or not is_numbers(index._data):
        return None
    values = index._data
    if values.dtype.char == INT64:
        if values.size and (values.min() < -_EXACT or values.max() > _EXACT):
            return None
        return values.astype(np.float64)
    return np.ascontiguousarray(values)


def bins_to_cuts(x_idx, bins, right=True, labels=None, precision=3, include_lowest=False, duplicates="raise", ordered=True):
    """What cut and qcut share, for numbers and up to 128 bins."""
    if not all(type(x) is bool for x in (right, include_lowest, ordered)) or duplicates not in ("raise", "drop") or not 2 <= len(bins) <= 129:
        return NotImplemented
    if labels is None:
        if not ordered:
            return NotImplemented
    elif labels is not False:
        if type(labels) is not list or len(labels) != len(bins) - 1 or len(set(map(type, labels))) != 1 or type(labels[0]) is not str or len(set(labels)) != len(labels):
            return NotImplemented
    edges, values = _as_floats(bins), _as_floats(x_idx)
    if edges is None or values is None or not (edges[1:] > edges[:-1]).all():
        return NotImplemented
    if labels is None:
        if any(1e280 < abs(x) < np.inf for x in (edges[0], edges[1], edges[-2], edges[-1])):
            return NotImplemented  # rounding the labels overflows, with a warning each time
        labels = tile._format_labels(bins, precision, right=right, include_lowest=include_lowest)
        if not labels.is_unique:
            return NotImplemented
        dtype = pd.Categorical(labels, categories=labels, ordered=True).dtype
    elif labels is not False:
        dtype = CategoricalDtype._from_fastpath(index_of_names(labels), ordered)
    codes = kernels.bins_of(values, edges, right, include_lowest)
    if labels is not False:
        return pd.Categorical._simple_new(codes, dtype), bins
    gone = codes < 0
    if not gone.any():
        return codes.astype(np.intp), bins
    result = codes.astype(np.float64)
    result[gone] = np.nan
    return result, bins
