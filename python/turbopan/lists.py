"""Texts split into lists, and lists taken apart again.

Series.str.split finds the pieces of all rows at once and keeps them as bytes
(kernels.Pieces). The lists are made when something looks at the column; what
mostly follows, `.str[k]` and `.explode()`, takes the pieces as they are.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.core.internals.blocks import new_block

from . import text
from ._core import kernels
from .arrays import objects
from .build import BlockPlacement
from .fast_numbers import _LOCK, LazySingleManager, _lazy_single
from .groups import plain

_OBJECT = np.dtype(object)


class _Lists:
    """The column of a LazySingleManager: lists that nobody has seen."""

    __slots__ = ("pieces", "block")
    dtype = _OBJECT

    def __init__(self, pieces):
        self.pieces, self.block = pieces, None

    def make_1d(self):
        with _LOCK:
            if self.block is None:
                values = self.pieces.lists(np.nan)
                self.block = new_block(values, placement=BlockPlacement(slice(0, len(values))), ndim=1)
                self.pieces = None  # a list may change from now on
            block = self.block
        return type(block)(block.values, placement=block.mgr_locs, ndim=1, refs=block.refs)


def _pending(series):
    """The pieces of a Series of lists that nobody has seen, or None."""
    if type(series) is not pd.Series or type(series._mgr) is not LazySingleManager:
        return None
    column = series._mgr._column
    return column.pieces if type(column) is _Lists else None


def split(self, pat=None, *, n=-1, expand=False, regex=None):
    """Series.str.split without a frame of the pieces."""
    orig = self._orig
    if expand is not False or type(orig) is not pd.Series or not plain(orig) or not (n is None or type(n) is int):
        return NotImplemented
    if regex not in (None, False, True) or not (pat is None or text.literal(pat, regex)) or (n is not None and n < -1):
        return NotImplemented
    if pat is None and regex is True:
        return NotImplemented
    values = text._texts(orig.array)
    if values is None:
        return NotImplemented
    pieces = kernels.Pieces(values, pat or "", n or -1)
    if not pieces.valid or not pieces.any():
        return NotImplemented
    result = pd.Series._from_mgr(_lazy_single(_Lists(pieces), orig.index), [orig.index])
    result._name = orig._name
    return result


def validate(data):
    """StringMethods._validate for lists that nobody has seen."""
    pieces = _pending(data)
    if pieces is None:
        return NotImplemented
    return "mixed" if pieces.any() else "empty"


def item(self, key):
    """Series.str[key] and Series.str.get(key) of lists."""
    orig = self._orig
    if type(key) is not int or type(orig) is not pd.Series or not plain(orig) or abs(key) > 2**31:
        return NotImplemented
    pieces = _pending(orig)
    if pieces is not None:
        found = pieces.pick(key, np.nan)
    else:
        manager = orig._mgr
        if type(manager) is LazySingleManager or orig.dtype != _OBJECT:
            return NotImplemented
        values = objects(orig, text.LEAST)
        found = None if values is None else kernels.pick_items(values, key, np.nan)
    if found is None:
        return NotImplemented
    return pd.Series(found, index=orig.index, name=orig._name, dtype=_OBJECT, copy=False)


def explode_array(values):
    """reshape.explode of an array of lists and scalars."""
    if type(values) is not np.ndarray or values.dtype != _OBJECT or values.ndim != 1 or not values.flags.c_contiguous:
        return NotImplemented
    found = kernels.explode_lists(values, np.nan)
    return NotImplemented if found is None else (found[0], found[1].view(np.uint64))


def explode_series(self, ignore_index=False):
    """Series.explode of lists that nobody has seen."""
    pieces = _pending(self)
    if pieces is None or not plain(self) or type(ignore_index) is not bool:
        return NotImplemented
    values, counts = pieces.flat(np.nan)
    index = pd.RangeIndex(len(values)) if ignore_index else self.index.repeat(counts)
    return pd.Series(values, index=index, name=self._name, copy=False)


def explode_frame(self, column, ignore_index=False):
    """DataFrame.explode of one column of lists."""
    if type(self) is not pd.DataFrame or type(column) not in (str, int) or not plain(self) or type(ignore_index) is not bool:
        return NotImplemented
    names = self.columns
    if isinstance(names, pd.MultiIndex) or not names.is_unique or isinstance(self.index, pd.MultiIndex) or len(names) < 2 or column not in names:
        return NotImplemented
    place = names.get_loc(column)
    if type(place) is not int:
        return NotImplemented
    values = objects(self._mgr.iget_values(place), 1)
    found = None if values is None else kernels.explode_lists(values, np.nan)
    if found is None:
        return NotImplemented
    flat, counts = found
    rows = np.repeat(np.arange(len(values)), counts)
    others = np.delete(np.arange(len(names)), place)
    made = self.iloc[:, others].take(rows)
    if ignore_index:
        made.index = pd.RangeIndex(len(rows))
    made.insert(place, column, pd.Series(flat, index=made.index, copy=False))
    made.columns = names  # the same object, with its name
    return made


def get_dummies(self, sep="|", dtype=None):
    """StringArray._str_get_dummies: a column for each piece."""
    if type(sep) is not str or len(sep) != 1 or not sep.isascii():
        return NotImplemented
    if dtype is not None and not isinstance(dtype, (type, np.dtype, str)):
        return NotImplemented
    values = text._texts(self)
    if values is None:
        return NotImplemented
    try:
        kind = np.dtype(np.int64 if dtype is None else dtype)
    except TypeError:
        return NotImplemented
    if kind.kind not in "iufb":
        return NotImplemented
    pieces = kernels.Pieces(values, sep, -1)
    if not pieces.valid or not pieces.only_ascii:
        return NotImplemented
    table, names = pieces.table(kind != np.int64)
    return table.T.astype(kind, order="F", copy=False), names


def patch(to):
    from pandas._libs import reshape
    from pandas.core.strings.accessor import StringMethods
    from pandas.core.strings.object_array import ObjectStringArrayMixin

    first = (0,)
    to.method("str_lists", StringMethods, "split", split, first, text.LEAST)
    to.static("str_lists", StringMethods, "_validate", validate, first, text.LEAST)
    to.method("str_item", StringMethods, "__getitem__", item, first, text.LEAST)
    to.method("str_item", StringMethods, "get", item, first, text.LEAST)
    to.function("explode", reshape, "explode", explode_array, first, text.LEAST)
    to.method("explode", pd.Series, "explode", explode_series, first, text.LEAST)
    to.method("explode", pd.DataFrame, "explode", explode_frame, first, text.LEAST)
    to.method("str_dummies", ObjectStringArrayMixin, "_str_get_dummies", get_dummies, first, text.LEAST)
