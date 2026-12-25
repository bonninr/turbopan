"""Tables turned round and multiplied: melt, and dot for whole numbers.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.core.indexes.api import default_index
from pandas.core.internals.managers import BlockManager

from ._core import kernels
from .build import frame_of_arrays
from .groups import plain


def _plain_frame(x) -> bool:
    return type(x) is pd.DataFrame and plain(x) and type(x._mgr) is BlockManager


# ---------------------------------------------------------------------------
# melt
# ---------------------------------------------------------------------------
def _names(asked):
    """A name or a list of names as a list, or None."""
    if type(asked) in (str, int):
        return [asked]
    if type(asked) in (list, tuple) and all(type(x) in (str, int) for x in asked):
        return list(asked)
    return None


def _repeated(values, times):
    """A column `times` times over, as the constructor of a frame has it, or None."""
    if type(values) is np.ndarray:
        return np.tile(values, times) if values.dtype.kind in "iufb" else None
    if type(values) is pd.arrays.StringArray:
        return values._from_backing_data(np.tile(values._ndarray, times))
    if type(values) in (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray) and isinstance(values.dtype, np.dtype):
        return type(values)._simple_new(np.tile(values._ndarray, times), dtype=values.dtype)
    return None


def _column_after_column(manager, places, n):
    """The columns at `places` one after the other, or None unless they are numbers."""
    where = {int(place): k for k, place in enumerate(places)}
    parts = []
    for block in manager.blocks:
        own = block.mgr_locs.as_array.tolist()
        rows = [(where[place], k) for k, place in enumerate(own) if place in where]
        if not rows:
            continue
        if type(block.values) is not np.ndarray or block.values.dtype.kind not in "iuf":
            return None
        parts.append((block.values, *map(list, zip(*rows))))
    kinds = {values.dtype for values, *_ in parts}
    if len(kinds) > 1 and kinds != {np.dtype(np.int64), np.dtype(np.float64)}:
        return None
    out = np.empty((len(places), n), dtype=np.float64 if len(kinds) > 1 else next(iter(kinds)))
    for values, to, own in parts:
        steps = to == list(range(to[0], to[0] + len(to))) and own == list(range(own[0], own[0] + len(own)))
        if steps:
            out[to[0] : to[0] + len(to)] = values[own[0] : own[0] + len(own)]
        else:
            out[to] = values[own]
    return out.reshape(-1)


def melt(frame, id_vars=None, value_vars=None, var_name=None, value_name="value", col_level=None, ignore_index=True):
    if not _plain_frame(frame) or col_level is not None or ignore_index is not True or type(value_name) is not str:
        return NotImplemented
    columns, n = frame.columns, len(frame)
    if type(columns) is not pd.Index or not columns.is_unique or not n or value_name in columns:
        return NotImplemented
    ids = [] if id_vars is None else _names(id_vars)
    if ids is None or (var_name is not None and type(var_name) is not str):
        return NotImplemented
    name = var_name if var_name is not None else columns.name if columns.name is not None else "variable"
    if type(name) is not str or len({*ids, name, value_name}) < len(ids) + 2:
        return NotImplemented
    at = columns.get_indexer_for(ids) if ids else np.empty(0, dtype=np.intp)
    if value_vars is None:
        kept = np.ones(len(columns), dtype=bool)
        kept[at] = False
        places = np.flatnonzero(kept)
    else:
        asked = _names(value_vars)
        if asked is None or not asked or len(set(asked)) < len(asked) or set(asked) & set(ids):
            return NotImplemented
        places = columns.get_indexer_for(asked)
    if not len(places) or at.min(initial=0) < 0 or places.min() < 0:
        return NotImplemented
    manager = frame._mgr
    arrays = [_repeated(manager.iget_values(int(place)), len(places)) for place in at]
    if any(x is None for x in arrays):
        return NotImplemented
    numbers = _column_after_column(manager, places, n)
    if numbers is None:
        return NotImplemented
    labels = (columns if len(places) == len(columns) else columns.take(places)).repeat(n)._values
    return frame_of_arrays([*arrays, labels, numbers], default_index(len(numbers)), pd.Index([*ids, name, value_name]))


# ---------------------------------------------------------------------------
# dot
# ---------------------------------------------------------------------------
_LEAST_WORK = 1 << 15


def dot(self, other):
    """Of two frames of int64, for which numpy has no quick way."""
    if not _plain_frame(self) or not _plain_frame(other) or not len(self) or not len(other):
        return NotImplemented
    if len(self) * len(self.columns) * len(other.columns) < _LEAST_WORK:
        return NotImplemented
    if any(type(block.values) is not np.ndarray or block.values.dtype != np.int64 for x in (self, other) for block in x._mgr.blocks):
        return NotImplemented
    if not self.columns.equals(other.index) or not self.columns.is_unique:
        return NotImplemented
    found = kernels.product(self.values, other.values)
    return NotImplemented if found is None else pd.DataFrame(found, index=self.index, columns=other.columns, copy=False)
