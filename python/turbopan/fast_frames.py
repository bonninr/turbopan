"""Fast mode at the level of DataFrame and Series: the pandas methods that can
answer from, or hand on, columns that are not made yet (see fast_numbers).

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from pandas.core.dtypes.cast import maybe_unbox_numpy_scalar
from pandas.core.groupby.generic import DataFrameGroupBy, SeriesGroupBy
from pandas.core.reshape.merge import _items_overlap_with_suffix

from . import fast_numbers
from .fast_numbers import LazyBlockManager, LazySingleManager

_FLOAT, _INT = np.dtype(np.float64), np.dtype(np.int64)


def _is_lazy(frame) -> bool:
    return type(frame) is pd.DataFrame and type(frame._mgr) is LazyBlockManager


# ---------------------------------------------------------------------------
# Access that leaves the index alone
# ---------------------------------------------------------------------------
class Axis:
    """DataFrame.columns: pandas' own property, without making the index."""

    def __init__(self, original):
        self.original = original
        self.__doc__ = original.__doc__

    def __get__(self, frame, owner=None):
        if frame is None:
            return self.original.__get__(frame, owner)
        manager = frame._mgr
        if type(manager) is LazyBlockManager:
            return manager.items
        return self.original.__get__(frame, owner)

    def __set__(self, frame, value):
        self.original.__set__(frame, value)


def frame_len(self):
    return self._mgr.shape[1] if type(self._mgr) is LazyBlockManager else NotImplemented


def frame_column(self, i, axis=0):
    if axis != 1 or not _is_lazy(self):
        return NotImplemented
    manager = self._mgr.iget(i)
    result = pd.Series._from_mgr(manager, None)
    object.__setattr__(result, "_name", self._mgr.items[i])
    return result.__finalize__(self)


def frame_take(self, indices, axis=0, **kwargs):
    """frame.take of columns; pandas would read the index to hand it on."""
    if axis != 1 or type(axis) is not int or kwargs or not _is_lazy(self) or not isinstance(indices, np.ndarray):
        return NotImplemented
    if indices.dtype.kind != "i" or indices.ndim != 1 or not len(indices):
        return NotImplemented
    manager = self._mgr.take(indices, axis=0)
    return self._constructor_from_mgr(manager, axes=None).__finalize__(self, method="take")


def copy(self, deep=True):
    manager = self._mgr
    plain = _is_lazy(self) or (type(self) is pd.Series and type(manager) is LazySingleManager)
    if not plain or type(deep) is not bool:
        return NotImplemented
    return self._constructor_from_mgr(manager.copy(deep=deep), axes=None).__finalize__(self, method="copy")


def frame_head(self, n=5):
    if not _is_lazy(self) or type(n) is not int or n <= 0:
        return NotImplemented
    return self._slice(slice(0, n)).copy()


def set_item(self, key, value):
    """frame[key] = pending column of the same rows."""
    if not _is_lazy(self) or type(value) is not pd.Series or type(key) is not str:
        return NotImplemented
    manager, other = self._mgr, value._mgr
    if type(other) is not LazySingleManager or other._made is not None or not fast_numbers.same_rows(manager, other):
        return NotImplemented
    column, items = other._column, manager.items
    if column.dtype is None or items.nlevels != 1 or not items.is_unique or type(column) is fast_numbers._Flags:
        return NotImplemented
    if key in items:
        manager.hold(items.get_loc(key), column)
    else:
        manager.hold(len(items), column, key)
    return None


# ---------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------
def sort_values(
    self,
    by,
    *,
    axis=0,
    ascending=True,
    inplace=pd.api.extensions.no_default,
    kind="quicksort",
    na_position="last",
    ignore_index=False,
    key=None,
):
    if type(self) is not pd.DataFrame or key is not None or axis not in (0, "index"):
        return NotImplemented
    if inplace is not False and inplace is not pd.api.extensions.no_default:
        return NotImplemented
    if type(by) is list and len(by) == 1:
        by = by[0]
    if type(ascending) is list and len(ascending) == 1:
        ascending = ascending[0]
    if type(by) is not str or type(ascending) is not bool or na_position not in ("first", "last"):
        return NotImplemented
    if type(ignore_index) is not bool or not fast_numbers.is_long(self._mgr):
        return NotImplemented
    if not _is_column(self, by):
        return NotImplemented
    at = self.columns.get_loc(by)
    manager = fast_numbers.sort_rows(self._mgr, at, ascending, na_position == "last", ignore_index)
    if manager is None:
        return NotImplemented
    return self._constructor_from_mgr(manager, axes=None).__finalize__(self, method="sort_values")


def merge(
    left,
    right,
    how="inner",
    on=None,
    left_on=None,
    right_on=None,
    left_index=False,
    right_index=False,
    sort=False,
    suffixes=("_x", "_y"),
    copy=pd.api.extensions.no_default,
    indicator=False,
    validate=None,
):
    if type(left) is not pd.DataFrame or type(right) is not pd.DataFrame or how not in ("inner", "left"):
        return NotImplemented
    if type(on) is list and len(on) == 1:
        on = on[0]
    plain = left_on is None and right_on is None and left_index is False and right_index is False
    plain = plain and sort is False and indicator is False and validate is None
    if type(on) is not str or not plain or copy is not pd.api.extensions.no_default or type(suffixes) is not tuple:
        return NotImplemented
    if not fast_numbers.is_long(left._mgr) or not _is_column(left, on) or not _is_column(right, on):
        return NotImplemented
    items, others = left._mgr.items, right._mgr.items
    at = others.get_loc(on)
    found = fast_numbers.join_columns(left._mgr, items.get_loc(on), right._mgr, at, how == "inner")
    if found is None:
        return NotImplemented
    parts, beside, index = found
    items, others = _items_overlap_with_suffix(items, others.delete(at), suffixes)
    manager = fast_numbers.from_parts(parts + beside, items.append(others), index)
    result = left._constructor_from_mgr(manager, axes=None)
    return result.__finalize__(SimpleNamespace(input_objs=[left, right], left=left, right=right), method="merge")


def _is_column(frame, name):
    """Whether name means one column, and nothing else, to pandas."""
    columns = frame.columns
    if columns.nlevels != 1 or not columns.is_unique or name not in columns:
        return False
    index = fast_numbers._raw_axes(frame._mgr)[1]
    while type(index) is fast_numbers.PendingIndex:
        index = index.made if index.made is not None else index.source
    return index is None or name not in index.names


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------
def _reduced(name, columns, rows, skipna, min_count):
    """The reductions of pending columns as pandas gives them, or None.
    `rows()` tells how many rows there are."""
    if name == "mean" and any(column.dtype != _FLOAT for column in columns):
        return None
    found = fast_numbers.totals("sum" if name == "mean" else name, columns)
    if found is None:
        return None
    values = [_total(name, value, count, rows, skipna, min_count) for value, count in found]
    return None if any(v is None for v in values) else values


def _total(name, value, count, rows, skipna, min_count):
    if type(value) is int:
        return np.int64(value) if count >= max(min_count, 1) else None
    if not skipna and count < rows():
        return np.float64(np.nan)
    if name == "sum":
        return np.float64(value if count >= min_count else np.nan)
    if not count:
        return np.nan if name == "mean" else np.float64(np.nan)
    return np.float64(value / count if name == "mean" else value)


def _plain_options(name, skipna, kwds):
    """min_count for sum, 0 for the rest; None if there are other options."""
    if name not in ("sum", "mean", "min", "max") or type(skipna) is not bool:
        return None
    if not kwds:
        return 0
    return kwds["min_count"] if name == "sum" and set(kwds) == {"min_count"} else None


def series_reduce(self, op, name, *, axis=0, skipna=True, numeric_only=False, filter_type=None, **kwds):
    if type(self._mgr) is not LazySingleManager or axis not in (0, None):
        return NotImplemented
    min_count = _plain_options(name, skipna, kwds)
    if min_count is None or self._mgr._made is not None:
        return NotImplemented
    flags = fast_numbers._pending_flags(self._mgr)
    if flags is not None:
        if min_count > 0 or name not in ("sum", "mean"):
            return NotImplemented
        true, rows = flags.count()
        if not rows:
            return NotImplemented
        values = [np.int64(true) if name == "sum" else np.float64(true / rows)]
    else:
        values = _reduced(name, [self._mgr._column], lambda: len(self), skipna, min_count)
    return NotImplemented if values is None else maybe_unbox_numpy_scalar(values[0], object_with_dtype=self)


def invert(self):
    manager = fast_numbers.invert_flags(self._mgr) if type(self) is pd.Series else None
    if manager is None:
        return NotImplemented
    result = self._constructor_from_mgr(manager, axes=None)
    object.__setattr__(result, "_name", self._name)
    return result.__finalize__(self, method="__invert__")


def frame_reduce(self, op, name, *, axis=0, skipna=True, numeric_only=False, filter_type=None, **kwds):
    if not _is_lazy(self) or axis != 0 or type(axis) is not int or filter_type is not None:
        return NotImplemented
    min_count = _plain_options(name, skipna, kwds)
    state = self._mgr._state
    if min_count is None or state.blocks is not None or not state.width:
        return NotImplemented
    kinds = {state.dtype(i) for i in range(state.width)}
    if not kinds <= ({_FLOAT} if name == "mean" else {_FLOAT, _INT}):
        return NotImplemented
    columns = [state.column(i) for i in range(state.width)]
    values = _reduced(name, columns, lambda: len(self), skipna, min_count)
    if values is None:
        return NotImplemented
    dtype = np.int64 if kinds == {_INT} else np.float64
    return pd.Series(np.array(values, dtype=dtype), index=self.columns)


# ---------------------------------------------------------------------------
# Group by
# ---------------------------------------------------------------------------
def frame_groupby(self, by=None, level=None, *args, **kwargs):
    if type(by) is not str or level is not None or args:
        return NotImplemented
    lazy = _is_lazy(self)
    if not lazy and not fast_numbers.is_scanned(self._mgr):
        return NotImplemented
    if any(value is not True for value in kwargs.values()) or not _is_column(self, by):
        return NotImplemented
    at = self.columns.get_loc(by)
    if lazy:
        state = self._mgr._state
        if state.blocks is not None or state.dtype(at) != _INT:
            return NotImplemented
    elif self._mgr.blocks[self._mgr.blknos[at]].dtype != _INT:
        return NotImplemented
    result = object.__new__(PendingFrameGroupBy)
    if lazy:
        held = self._constructor_from_mgr(self._mgr.copy(deep=False), axes=None).__finalize__(self)
    else:
        held = _Snapshot(self._mgr, {by: at})
    result.__dict__.update(_frame=self, _held=held, _by=by, _kwargs=kwargs)
    return result


class _Snapshot:
    """Some columns of an ordinary frame as they are now. pandas sees their
    blocks shared, so it copies them before it writes."""

    __slots__ = ("columns", "index", "blocks")

    def __init__(self, manager, places, blocks=()):
        self.columns, self.index = manager.items, manager.axes[1]
        self.blocks = dict(blocks)
        for name, at in places.items():
            self.blocks[name] = fast_numbers._view(manager.blocks[manager.blknos[at]]), manager.blklocs[at]

    def holds(self, manager):
        """Whether the columns are still these ones, at the same places."""
        if type(manager) is not fast_numbers.BlockManager or not _same_labels(manager.items, self.columns):
            return False
        for name, (block, row) in self.blocks.items():
            at = manager.items.get_loc(name)
            if manager.blklocs[at] != row or manager.blocks[manager.blknos[at]].values is not block.values:
                return False
        return True

    def frame(self):
        columns = {}
        for name, (block, row) in self.blocks.items():
            columns[name] = (block.values if block.values.ndim == 1 else block.values[row]).copy()
        return pd.DataFrame(columns, index=self.index)


def _same_labels(a, b):
    return a.is_(b) or a.equals(b)


def _unchanged(state):
    """Whether the frame of a pending group-by still has the columns it had,
    as far as the group-by holds them."""
    manager, held = state["_frame"]._mgr, state["_held"]
    if type(held) is _Snapshot:
        return held.holds(manager)
    if not _same_labels(manager.items, held._mgr.items):
        return False
    if type(manager) is type(held._mgr) and getattr(manager, "_state", None) is getattr(held._mgr, "_state", 0):
        return True
    return not isinstance(manager, LazyBlockManager) and _same_blocks(state["_frame"], held)


def _same_index(state):
    held, now = state["_held"], fast_numbers._raw_axes(state["_frame"]._mgr)[1]
    before = held.index if type(held) is _Snapshot else fast_numbers._raw_axes(held._mgr)[1]
    return before is now or isinstance(before, pd.Index) and before.is_(now)


def _aggregation(how):
    def aggregate(self, *args, **kwargs):
        if not args and not kwargs:
            result = _aggregate(self, how)
            if result is not None:
                return result
        return getattr(_as_usual(self), how)(*args, **kwargs)

    aggregate.__name__ = how
    aggregate.__doc__ = getattr(DataFrameGroupBy, how).__doc__
    return aggregate


def _aggregate(grouped, how):
    state = grouped.__dict__
    if not _unchanged(state):
        return None
    frame, by, selection = state["_frame"], state["_by"], state.get("_selection")
    manager = frame._mgr
    if type(manager) is not LazyBlockManager:
        manager = fast_numbers.as_lazy(manager)
        if manager is None:
            return None
    items = manager.items
    if selection is None:
        columns = [i for i in range(len(items)) if items[i] != by]
    else:
        columns = [items.get_loc(name) for name in (selection if type(selection) is list else [selection])]
    if not columns:
        return None
    found = fast_numbers.group_by(how, manager, items.get_loc(by), columns)
    if found is None:
        return None
    keys, values = found
    index = pd.Index(keys, name=by, copy=False)
    if type(selection) is str:
        result = pd.Series(values[0], index=index, name=selection, copy=False)
    else:
        result = pd.DataFrame(dict(enumerate(values)), index=index, copy=False)
        result.columns = items.take(columns)
    return result.__finalize__(frame, method="groupby")


def _as_usual(grouped):
    """Turns a pending group-by into the pandas object it stands for."""
    state = grouped.__dict__
    if "_frame" not in state:
        return grouped
    frame, held, by, selection = state["_frame"], state["_held"], state["_by"], state.get("_selection")
    column = type(selection) is str  # taken by pandas at once, with its index
    if _unchanged(state) and (not column or _same_index(state)):
        usual = DataFrameGroupBy(obj=frame, keys=by, **state["_kwargs"])
    else:  # the frame was changed since: its columns, by the keys it had
        usual = DataFrameGroupBy(obj=held.frame() if type(held) is _Snapshot else held, keys=by, **state["_kwargs"])
        usual._grouper  # made from the old keys
        if not column:
            usual.obj = frame
    if column:
        usual = usual[selection]
    elif selection is not None:  # a column that is gone since is missed later
        usual = usual._gotitem(list(selection), ndim=2)
    grouped.__class__ = type(usual)
    state.clear()
    state.update(usual.__dict__)
    return grouped


def _same_blocks(frame, held):
    """Whether a frame only had its columns made since `held` was taken."""
    if not frame.columns.is_(held.columns) and not frame.columns.equals(held.columns):
        return False
    mine, theirs = frame._mgr, held._mgr
    if len(mine.blocks) != len(theirs.blocks):
        return False
    return all(a.values is b.values or np.may_share_memory(a.values, b.values)
               if type(a.values) is np.ndarray and type(b.values) is np.ndarray else a.values is b.values
               for a, b in zip(mine.blocks, theirs.blocks))  # fmt: skip


def _missing_attribute(self, name):
    # Only names that the instance lacks come here: pandas' own state.
    if name.startswith("__") or "_frame" not in self.__dict__:
        raise AttributeError(name)
    return getattr(_as_usual(self), name)


_SCANNED = frozenset(["sum", "mean", "min", "max", "first", "last"])


def _attribute(self, name):
    """Of a pending group-by: anything but the results of a scan is that of the
    pandas object, which the kernels for its methods know by its class."""
    if name in _SCANNED or name.startswith("__"):
        return object.__getattribute__(self, name)
    return getattr(_as_usual(self), name)


class PendingFrameGroupBy(DataFrameGroupBy):
    """frame.groupby(name) of a lazy frame. sum, mean, min, max, first and
    last scan the source columns; anything else makes it a DataFrameGroupBy first."""

    __getattribute__, __getattr__ = _attribute, _missing_attribute

    def __getitem__(self, key):
        state = self.__dict__
        if "_frame" in state and state.get("_selection") is None and _unchanged(state):
            names = key if type(key) is list and key else [key]
            held = state["_held"]
            if all(type(k) is str and k in held.columns for k in names) and len(set(names)) == len(names):
                result = object.__new__(PendingFrameGroupBy if type(key) is list else PendingSeriesGroupBy)
                if type(key) is str:
                    if type(held) is _Snapshot:
                        held = _Snapshot(state["_frame"]._mgr, {key: held.columns.get_loc(key)}, held.blocks)
                    elif not _same_index(state):
                        return _as_usual(self)[key]
                result.__dict__.update(state, _held=held, _selection=key)
                return result
        return _as_usual(self)[key]


class PendingSeriesGroupBy(SeriesGroupBy):
    """frame.groupby(name)[column], see PendingFrameGroupBy."""

    __getattribute__, __getattr__ = _attribute, _missing_attribute


for _how in sorted(_SCANNED):
    setattr(PendingFrameGroupBy, _how, _aggregation(_how))
    setattr(PendingSeriesGroupBy, _how, _aggregation(_how))
for _cls, _name in ((PendingFrameGroupBy, "DataFrameGroupBy"), (PendingSeriesGroupBy, "SeriesGroupBy")):
    _cls.__name__ = _cls.__qualname__ = _name
