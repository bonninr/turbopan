"""Tables of several keys down and one across, with or without the row and the
column of totals: what pivot_table and crosstab give for them.

Every function returns None to leave the call to pandas.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ._core import kernels
from .build import frame_of, index_of
from .groups import groups_of, is_numbers


class Keys:
    """The groups of one or more columns: the group of each row, and for each
    group the number of its key in every column."""

    __slots__ = ("ids", "count", "keys", "codes")

    def __init__(self, ids, count, keys, codes):
        self.ids, self.count, self.keys, self.codes = ids, count, keys, codes


def keys_of(columns):
    """For columns of text and of integers without missing values, or None."""
    found = [groups_of(values) for values in columns]
    if any(x is None for x in found):
        return None
    n = len(found[0][0])
    for codes, keys in found:
        if len(codes) != n or codes.min() < 0 or not (type(keys) is pd.arrays.StringArray or keys.dtype == np.int64):
            return None
    if len(found) == 1:
        codes, keys = found[0]
        return Keys(codes, len(keys), [keys], [np.arange(len(keys))])
    sizes = [len(keys) for _, keys in found]
    if math.prod(sizes) > 16 * n + 1024:
        return None
    strides = [math.prod(sizes[k + 1 :]) for k in range(len(sizes))]
    ids = kernels.combine_labels([codes for codes, _ in found], strides, [0] * len(sizes), True)
    there = np.flatnonzero(kernels.group_count(ids, math.prod(sizes)))
    number = np.empty(math.prod(sizes), dtype=np.int64)
    number[there] = np.arange(len(there))
    return Keys(number[ids], len(there), [keys for _, keys in found], list(np.unravel_index(there, sizes)))


def _labels(keys, codes, last):
    """The keys of the groups of one column, and `last` after them."""
    values = keys[codes].tolist()
    return pd.Index(values if last is None else [*values, last])


def _down(rows, names, total):
    """The index of a table, with the row of totals."""
    if len(rows.keys) == 1:
        labels = _labels(rows.keys[0], rows.codes[0], total)
        labels.name = names[0]
        return labels
    if total is None:
        levels = [index_of(keys) for keys in rows.keys]
        return pd.MultiIndex(levels=levels, codes=rows.codes, names=names, verify_integrity=False)
    lasts = [total] + [""] * (len(rows.keys) - 1)
    return pd.MultiIndex.from_arrays([_labels(*x) for x in zip(rows.keys, rows.codes, lasts)], names=names)


def _names_ok(rows, across, total) -> bool:
    return type(total) is str and not any(type(k) is pd.arrays.StringArray and total in k.tolist() for k in [*rows.keys, *across.keys])


def counted(index, columns, names, total=None):
    """How often each pair of keys comes up. `total`: the name of the totals."""
    rows, across = keys_of(index), keys_of(columns)
    if rows is None or across is None or (total is not None and not _names_ok(rows, across, total)):
        return None
    height, width = rows.count, across.count
    if height * width > 16 * len(rows.ids) + 1024:
        return None
    more = int(total is not None)
    table = np.empty((width + more, height + more), dtype=np.int64)
    ids = kernels.combine_labels([across.ids, rows.ids], [height, 1], [0, 0], True)
    table[:width, :height] = kernels.group_count(ids, height * width).reshape(width, height)
    if more:
        table[width, :height] = table[:width, :height].sum(axis=0)
        table[:, height] = table[:, :height].sum(axis=1)
    return frame_of(table, _down(rows, names[:-1], total), _down(across, names[-1:], total))


_LEAST_COUNT = {"mean": -1, "sum": 0, "min": -1, "max": -1}


def pivoted(data, values, single, index, columns, how, total=None):
    """The mean, sum, least or most of each cell, for one or more columns of
    numbers without missing values."""
    names = [*index, *columns]
    if len(set(names)) < len(names) or set(names) & set(values) or len(set(values)) < len(values):
        return None
    numbers = [data._mgr.iget_values(data.columns.get_loc(v)) for v in values]
    if not all(map(is_numbers, numbers)):
        return None
    if how == "mean":
        numbers = [x.astype(np.float64) for x in numbers]
    numbers = [x for _, x in sorted(zip(values, numbers), key=lambda pair: pair[0])]
    if len({x.dtype for x in numbers}) > 1:
        return None
    block = np.stack(numbers)
    if block.dtype.char == "d" and not np.isfinite(block).all():
        return None
    rows, across = keys_of([data._mgr.iget_values(data.columns.get_loc(k)) for k in index]), keys_of([data._mgr.iget_values(data.columns.get_loc(k)) for k in columns])
    if rows is None or across is None or (total is not None and not _names_ok(rows, across, total)):
        return None
    height, width, deep = rows.count, across.count, len(values)
    if height * width > 16 * len(rows.ids) + 1024:
        return None

    def of(ids, count):
        return kernels.group_agg(how, ids, block, count, _LEAST_COUNT[how], 1)[0]

    ids = kernels.combine_labels([across.ids, rows.ids], [height, 1], [0, 0], True)
    gone = kernels.group_count(ids, height * width) == 0
    cells = of(ids, height * width)
    if gone.any():
        if cells.dtype.kind != "f":
            return None
        cells[:, gone] = np.nan
    more = int(total is not None)
    table = np.empty((deep, width + more, height + more), dtype=cells.dtype)
    table[:, :width, :height] = cells.reshape(deep, width, height)
    if more:
        table[:, width, :height] = of(rows.ids, height)
        table[:, :width, height] = of(across.ids, width)
        table[:, width, height] = [getattr(data[v], how)() for v in sorted(values)]
    names_across = _down(across, columns, total)
    if not single:
        labels = names_across.tolist()
        names_across = pd.MultiIndex.from_arrays(
            [pd.Index([v for v in sorted(values) for _ in labels]), pd.Index(labels * deep)], names=[None, columns[0]]
        )
    return frame_of(table.reshape(deep * (width + more), height + more), _down(rows, index, total), names_across)
