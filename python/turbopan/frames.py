"""Everyday calls on frames (columns by name, a sort, a merge, two frames one
below the other) from their blocks to those of the result, without the many
general steps between them. The orders and the matches of rows come from the
functions that pandas calls too.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import ast
import operator

import numpy as np
import pandas as pd
from pandas._libs import lib
from pandas._libs.internals import BlockPlacement
from pandas.core import sorting
from pandas.core.arrays._mixins import NDArrayBackedExtensionArray
from pandas.core.indexes.api import default_index, ensure_index_from_sequences
from pandas.core.internals.blocks import ensure_block_shape, new_block_2d
from pandas.core.internals.managers import BlockManager, SingleBlockManager
from pandas.core.reshape import merge as joins

from ._core import kernels
from .arrays import MIN_ELEMENTS
from .build import frame_of, index_of_names, series_of
from .groups import is_numbers, plain

_NO = lib.no_default
_PLACES = "_turbopan_places"
_SMALL = 1 << 17  # values of a frame that one thread copies soon enough


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------
def places(columns):
    """{name: (place, name)} of an index of distinct strings, or None."""
    if type(columns) is not pd.Index:
        return None
    cache = columns._cache
    if _PLACES in cache:
        return cache[_PLACES]
    data, found = columns._data, None
    if type(data) is pd.arrays.StringArray:
        data = data._ndarray
    if type(data) is np.ndarray and data.dtype == object:
        names = data.tolist()
        if all(type(name) is str for name in names):
            found = {name: (k, name) for k, name in enumerate(names)}
            if len(found) < len(names):
                found = None
    cache[_PLACES] = found
    return found


def _usual(frame) -> bool:
    """A frame of pandas' own kinds with nothing for a result to take over."""
    return type(frame) is pd.DataFrame and type(frame._mgr) is BlockManager and plain(frame)


def _made(blocks, columns, index):
    axes = [columns, index]
    return pd.DataFrame._from_mgr(BlockManager(tuple(blocks), axes, verify_integrity=False), axes)


_MANY = 90  # blocks; pandas warns about frames of more than 100


def set_item(self, key, value):
    """DataFrame._set_item: a Series with the rows of the frame, or an array of
    numbers, as the column `key`."""
    if type(self) is not pd.DataFrame or type(key) is not str or type(self._mgr) is not BlockManager:
        return NotImplemented
    manager = self._mgr
    columns, index = manager.axes
    names, rows = places(columns), len(index)
    if names is None or not rows or len(manager.blocks) > _MANY or not manager.blocks:
        return NotImplemented
    if type(value) is pd.Series:
        other = value._mgr.axes[0]
        if other is not index and not other.equals(index):
            return NotImplemented
        value, refs = value._values, value._mgr.blocks[0].refs
    elif type(value) is np.ndarray and value.shape == (rows,) and value.dtype.kind in "biuf" and value.dtype.isnative:
        value, refs = value.copy(), None
    else:
        return NotImplemented
    found = names.get(key)
    numbers = manager.blknos  # makes both arrays
    if found is not None:
        manager.iset(found[0], value, refs=refs)
        return None
    at = len(names)
    axis = _names(columns, [*names, key])
    if axis is None:
        return NotImplemented
    axis._cache[_PLACES] = {**names, key: (at, key)}
    block = new_block_2d(ensure_block_shape(value, 2), BlockPlacement(slice(at, at + 1)), refs)
    for name, old, last in (("_blknos", numbers, len(manager.blocks)), ("_blklocs", manager.blklocs, 0)):
        longer = np.empty(at + 1, dtype=np.intp)
        longer[:at] = old
        longer[at] = last
        setattr(manager, name, longer)
    manager.axes[0] = axis
    manager._interleaved_dtype = manager._dtypes_cache = None
    manager._known_consolidated = False
    manager.blocks += (block,)
    return None


def _names(columns, names):
    """An index of `names` like `columns`, or None if it would be of another kind."""
    found = index_of_names(names)
    if found.dtype != columns.dtype:
        return None
    if columns._name is not None:
        found._name = columns._name
    return found


def _picked(manager, at, share, start=0):
    """The blocks of the columns `at`, from place `start` on. `share`: use the
    memory of the frame (copied when somebody writes) wherever that is possible."""
    wanted = {}
    numbers, rows = manager.blknos[at].tolist(), manager.blklocs[at].tolist()
    for new, (number, row) in enumerate(zip(numbers, rows), start):
        wanted.setdefault(number, []).append((row, new))
    made = []
    for number, pairs in wanted.items():
        block = manager.blocks[number]
        kind, values, refs = type(block), block.values, block.refs
        if values.ndim == 1:
            made += [kind(values, BlockPlacement(slice(new, new + 1)), 2, refs) for _, new in pairs]
            continue
        runs = []
        for row, new in pairs:
            if runs and runs[-1][1] == row and runs[-1][3] == new:
                runs[-1][1] += 1
                runs[-1][3] += 1
            else:
                runs.append([row, row + 1, new, new + 1])
        if share or len(runs) == 1:
            made += [kind(values[a:b], BlockPlacement(slice(c, d)), 2, refs) for a, b, c, d in runs]
            continue
        from_rows, to = [row for row, _ in pairs], np.array([new for _, new in pairs], dtype=np.intp)
        if type(values) is np.ndarray:
            values = values.take(from_rows, axis=0)
        else:
            values = values._from_backing_data(values._ndarray.take(from_rows, axis=0))
        made.append(kind(values, BlockPlacement(to), 2))
    return made


def _simple(manager) -> bool:
    """Whether every block is an array of numpy or stands on one."""
    return all(type(x := block.values) is np.ndarray or isinstance(x, NDArrayBackedExtensionArray) for block in manager.blocks)


def _rows(manager, at, start=0):
    """The blocks with the rows `at`, placed `start` columns further on."""
    made = []
    for block in manager.blocks:
        values, where = block.values, block.mgr_locs
        if type(values) is np.ndarray:
            values = values.take(at, axis=-1)
        else:
            values = values._from_backing_data(values._ndarray.take(at, axis=-1))
        made.append(type(block)(values, where if not start else where.add(start), 2))
    return made


def _index_at(index, at):
    if type(index) is pd.RangeIndex and index.start == 0 and index.step == 1 and len(at):
        if len(at) > 2 and at[2] - at[1] != at[1] - at[0]:
            return pd.Index._simple_new(at, index._name)
        return index._shallow_copy(at, name=index._name)  # a RangeIndex again if it can be one
    if type(index) is pd.Index:
        data = index._data
        if type(data) is np.ndarray:
            return pd.Index._simple_new(data.take(at), index._name)
        if type(data) is pd.arrays.StringArray:
            return pd.Index._simple_new(data._from_backing_data(data._ndarray.take(at)), index._name)
    return index.take(at)


def _small(frame) -> bool:
    return frame._mgr.axes[1].size * frame._mgr.axes[0].size < _SMALL and _simple(frame._mgr)


# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
def item(self, key):
    """frame[key] for anything but one string, which small_steps.h looks up."""
    if type(key) is list:
        return _columns(self, key)
    if type(key) is pd.Series and type(key._mgr) is SingleBlockManager and key._mgr.blocks[0].values.dtype == bool:
        return self._getitem_bool_array(key)
    return NotImplemented


def _columns(self, names):
    if not names or not _usual(self):
        return NotImplemented
    manager = self._mgr
    columns, index = manager.axes
    there = places(columns)
    if there is None:
        return NotImplemented
    at = []
    for name in names:
        found = there.get(name) if type(name) is str else None
        if found is None:
            return NotImplemented
        at.append(found[0])
    new = _names(columns, names)
    if new is None:
        return NotImplemented
    return _made(_picked(manager, at, len(index) * len(at) >= _SMALL), new, index.view())


def _names_in(labels, there):
    """The places of one label or of a list of them, or None."""
    labels = [labels] if type(labels) is str else labels.tolist() if type(labels) is pd.Index else labels
    if type(labels) is not list:
        return None
    found = [there.get(name) if type(name) is str else None for name in labels]
    return None if None in found else [k for k, _ in found]


def drop(self, labels=None, *, axis=0, index=None, columns=None, level=None, inplace=False, errors="raise"):
    """Columns by name."""
    if labels is not None and index is None and columns is None and axis in (1, "columns") and type(axis) in (int, str):
        labels, columns = None, labels
    elif type(axis) is not int or axis != 0:
        return NotImplemented
    if labels is not None or index is not None or level is not None or inplace is not False or errors != "raise" or not _usual(self):
        return NotImplemented
    manager = self._mgr
    names, rows = manager.axes
    there = places(names)
    gone = None if there is None or columns is None else _names_in(columns, there)
    if not gone:
        return NotImplemented
    gone = set(gone)
    at = [k for k in range(len(there)) if k not in gone]
    if not at:
        return NotImplemented
    every = list(there)
    new = _names(names, [every[k] for k in at])
    return NotImplemented if new is None else _made(_picked(manager, at, True), new, rows.view())


def rename(
    self, mapper=None, *, index=None, columns=None, axis=None, copy=_NO, inplace=_NO, level=None, errors="ignore"
):
    if mapper is not None or index is not None or type(columns) is not dict or axis is not None or copy is not _NO:
        return NotImplemented
    if inplace is not _NO or level is not None or errors != "ignore" or not _usual(self):
        return NotImplemented
    names, rows = self._mgr.axes
    there = places(names)
    if there is None or not all(type(name) is str for name in columns.values()):
        return NotImplemented
    new = _names(names, [columns.get(name, name) for name in there])
    if new is None or not len(new):
        return NotImplemented
    blocks = [type(b)(b.values, b.mgr_locs, 2, b.refs) for b in self._mgr.blocks]
    return _made(blocks, new, rows.view())


def set_index(self, keys, *, drop=True, append=False, inplace=_NO, verify_integrity=_NO):
    if type(drop) is not bool or append is not False or inplace is not _NO or verify_integrity is not _NO or not _usual(self):
        return NotImplemented
    names = self._mgr.axes[0]
    there = places(names)
    at = None if there is None else _names_in(keys, there)
    if not at or len(set(at)) < len(at):
        return NotImplemented
    every = list(there)
    left = [k for k in range(len(every)) if not drop or k not in at]
    if not left:
        return NotImplemented
    new = _names(names, [every[k] for k in left])
    if new is None:
        return NotImplemented
    index = ensure_index_from_sequences([self[every[k]] for k in at], [every[k] for k in at])
    index._cleanup()
    return _made(_picked(self._mgr, left, True), new, index)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------
def rows_kept(self, key):
    """The rows of a small frame for which a mask holds, or None."""
    if not _usual(self) or not _small(self):
        return None
    at = np.flatnonzero(key)
    names, index = self._mgr.axes
    return _made(_rows(self._mgr, at), names.view(), _index_at(index, at))


def _key_columns(self, by):
    """The names to sort by, or None."""
    names = [by] if type(by) is str else by
    there = places(self._mgr.axes[0])
    if type(names) is not list or not names or there is None:
        return None
    levels = self.index.names
    if any(type(name) is not str or name not in there or name in levels for name in names):
        return None
    return names


def sort_values(
    self, by, *, axis=0, ascending=True, inplace=_NO, kind="quicksort", na_position="last", ignore_index=False, key=None
):
    if type(axis) is not int or axis or inplace is not _NO or type(ignore_index) is not bool or key is not None:
        return NotImplemented
    if type(kind) is not str or na_position not in ("first", "last") or not _usual(self) or not _small(self):
        return NotImplemented
    names = _key_columns(self, by)
    if names is None:
        return NotImplemented
    if type(ascending) is list:
        if len(ascending) != len(names) or not all(type(x) is bool for x in ascending):
            return NotImplemented
    elif type(ascending) is not bool:
        return NotImplemented
    columns, index = self._mgr.axes
    if len(names) > 1:
        at = sorting.lexsort_indexer([self[name]._values for name in names], orders=ascending, na_position=na_position)
    else:
        up = ascending[0] if type(ascending) is list else ascending
        at = sorting.nargsort(self[names[0]]._values, kind=kind, ascending=up, na_position=na_position)
    if at.dtype != np.intp:
        return NotImplemented
    if lib.is_range_indexer(at, len(at)):
        result = self.copy(deep=False)
        if ignore_index:
            result.index = default_index(len(result))
        return result
    blocks = _rows(self._mgr, at)
    return _made(blocks, columns.view(), default_index(len(at)) if ignore_index else _index_at(index, at))


def _best(values, n, largest):
    """The places of the n largest or smallest numbers in the order of
    SelectN of pandas, equal ones as they come; None if that is not plain."""
    if not is_numbers(values) or values.ndim != 1 or not 0 < n <= len(values):
        return None
    if values.dtype.char == "d":
        order = -values if largest else values
        if (order != order).any():
            return None
    else:
        order = ~values if largest else values
    limit = np.partition(order, n - 1)[n - 1]
    near = np.flatnonzero(order <= limit)
    return near[order[near].argsort(kind="stable")][:n]


def _extremes(largest):
    def frame(self, n, columns, keep="first"):
        name = columns[0] if type(columns) is list and len(columns) == 1 else columns
        if type(n) is not int or keep != "first" or type(name) is not str or not _usual(self) or not _simple(self._mgr):
            return NotImplemented
        names, index = self._mgr.axes
        there = places(names)
        if there is None or name not in there or not index.is_unique:
            return NotImplemented
        at = _best(self[name]._values, n, largest)
        if at is None:
            return NotImplemented
        return _made(_rows(self._mgr, at), names.view(), _index_at(index, at))

    def series(self, n=5, keep="first"):
        if type(self) is not pd.Series or type(n) is not int or keep != "first" or not plain(self):
            return NotImplemented
        values = self._values
        at = _best(values, n, largest) if type(values) is np.ndarray else None
        return NotImplemented if at is None else series_of(values[at], _index_at(self.index, at), self._name)

    return frame, series


nlargest, series_nlargest = _extremes(True)
nsmallest, series_nsmallest = _extremes(False)


def head(self, n=5):
    if type(n) is not int or n < 0 or not _usual(self) or not _simple(self._mgr) or n * len(self._mgr.axes[0]) >= _SMALL:
        return NotImplemented
    names, index = self._mgr.axes
    if type(index) not in (pd.Index, pd.RangeIndex):
        return NotImplemented
    blocks = []
    for block in self._mgr.blocks:
        values = block.values
        if type(values) is np.ndarray:
            values = values[..., :n].copy()
        else:
            values = values._from_backing_data(values._ndarray[..., :n].copy())
        blocks.append(type(block)(values, block.mgr_locs, 2))
    return _made(blocks, names.view(), index[:n])


def loc_column(self, key):
    """frame.loc[mask, "name"]"""
    if type(key) is not tuple or len(key) != 2 or type(key[1]) is not str or type(key[0]) is not pd.Series or self.name != "loc":
        return NotImplemented
    frame, mask, name = self.obj, key[0], key[1]
    if self.axis is not None or not _usual(frame) or type(mask._values) is not np.ndarray or mask.dtype != bool:
        return NotImplemented
    names, index = frame._mgr.axes
    there = places(names)
    if there is None or name not in there or type(index) not in (pd.Index, pd.RangeIndex):
        return NotImplemented
    if mask.index is not index and not mask.index.equals(index):
        return NotImplemented
    values = frame._mgr.iget_values(there[name][0])
    if len(values) >= MIN_ELEMENTS or (type(values) is not np.ndarray and not isinstance(values, NDArrayBackedExtensionArray)):
        return NotImplemented
    at = np.flatnonzero(mask._values)
    if type(values) is np.ndarray:
        values = values.take(at)
    else:
        values = values._from_backing_data(values._ndarray.take(at))
    return series_of(values, _index_at(index, at), name)


# ---------------------------------------------------------------------------
# Two frames
# ---------------------------------------------------------------------------
def _key_kind(values):
    """What decides whether the keys of two columns compare as they are."""
    if type(values) is np.ndarray:
        return values.dtype if values.dtype == np.int64 else None
    return values.dtype if type(values) is pd.arrays.StringArray else None


def merge(
    left, right, how="inner", on=None, left_on=None, right_on=None, left_index=False, right_index=False, sort=False,
    suffixes=("_x", "_y"), copy=_NO, indicator=False, validate=None,
):  # fmt: skip
    """Inner and left joins on columns of one name in both frames."""
    if type(how) is not str or how not in ("inner", "left") or left_on is not None or right_on is not None or sort is not False:
        return NotImplemented
    if left_index is not False or right_index is not False or copy is not _NO or indicator is not False or validate is not None:
        return NotImplemented
    if not _usual(left) or not _usual(right) or not 0 < len(left) < MIN_ELEMENTS or not 0 < len(right) < MIN_ELEMENTS:
        return NotImplemented
    if type(suffixes) not in (tuple, list) or len(suffixes) != 2 or not all(type(x) is str for x in suffixes):
        return NotImplemented
    names, others = places(left._mgr.axes[0]), places(right._mgr.axes[0])
    if names is None or others is None or left.columns.dtype != right.columns.dtype or left.columns._name != right.columns._name:
        return NotImplemented
    if on is None:
        keys = [name for name in names if name in others]
    else:
        keys = [on] if type(on) is str else on
    if type(keys) is not list or not keys or any(type(k) is not str or k not in names or k not in others for k in keys):
        return NotImplemented
    if len(set(keys)) < len(keys) or {*left.index.names, *right.index.names} & {*names, *others}:
        return NotImplemented
    lefts = [left._mgr.iget_values(names[k][0]) for k in keys]
    rights = [right._mgr.iget_values(others[k][0]) for k in keys]
    for a, b in zip(lefts, rights):
        kind = _key_kind(a)
        if kind is None or _key_kind(b) != kind:
            return NotImplemented
    rest = [name for name in others if name not in keys]
    both = {name for name in rest if name in names}
    new = [name + suffixes[0] if name in both else name for name in names]
    new += [name + suffixes[1] if name in both else name for name in rest]
    if (both and not suffixes[0] and not suffixes[1]) or len(set(new)) < len(new):
        return NotImplemented
    columns = _names(left.columns, new)
    if columns is None or not _simple(left._mgr) or not _simple(right._mgr):
        return NotImplemented
    at, other = joins.get_join_indexers(lefts, rights, sort=False, how=how)
    count = len(at) if at is not None else len(other) if other is not None else len(left)
    index = default_index(count)
    if at is None or lib.is_range_indexer(at, len(left)):
        blocks = _picked(left._mgr, np.arange(len(names)), True)
    else:
        blocks = _blocks_at(left._mgr, at, index, 0)
    if rest:
        some = right._mgr
        if len(rest) < len(others):
            at_right = [others[name][0] for name in rest]
            some = BlockManager(tuple(_picked(some, at_right, True)), [index_of_names(rest), right.index], verify_integrity=False)
        if other is None or lib.is_range_indexer(other, len(right)):
            blocks += _picked(some, np.arange(len(rest)), True, len(names))
        else:
            blocks += _blocks_at(some, other, index, len(names))
    return _made(blocks, columns, index)


def _blocks_at(manager, at, index, start):
    """The blocks at the rows `at`, of which some may be -1."""
    if len(at) * len(manager.axes[0]) < _SMALL and (not len(at) or at.min() >= 0):
        return _rows(manager, at, start)
    found = manager.reindex_indexer(index, at, axis=1, only_slice=True, allow_dups=True, use_na_proxy=True)
    if start:
        for block in found.blocks:
            block.mgr_locs = block.mgr_locs.add(start)
    return list(found.blocks)


def concat(
    objs, *, axis=0, join="outer", ignore_index=False, keys=None, levels=None, names=None, verify_integrity=False,
    sort=_NO, copy=_NO,
):  # fmt: skip
    """Small frames with the same columns, one below the other."""
    if type(objs) not in (list, tuple) or len(objs) < 2 or type(axis) not in (int, str) or axis not in (0, "index") or join != "outer":
        return NotImplemented
    if type(ignore_index) is not bool or keys is not None or levels is not None or names is not None or verify_integrity is not False:
        return NotImplemented
    if (sort is not _NO and sort is not False) or copy is not _NO or not all(_usual(x) for x in objs):
        return NotImplemented
    first = objs[0]._mgr
    there = places(first.axes[0])
    rows = [len(x._mgr.axes[1]) for x in objs]
    if there is None or not all(rows) or sum(rows) * len(there) >= _SMALL or not _simple(first):
        return NotImplemented
    wanted, kinds = first.axes[0], [block.dtype for block in first.blocks]
    if any(isinstance(kind, pd.CategoricalDtype) for kind in kinds):
        return NotImplemented
    for x in objs[1:]:
        manager = x._mgr
        if manager.axes[0] is not wanted:
            other = places(manager.axes[0])
            if other is None or list(other) != list(there) or not manager.axes[0].dtype == wanted.dtype or manager.axes[0]._name != wanted._name:
                return NotImplemented
        if len(manager.blocks) != len(kinds) or [block.dtype for block in manager.blocks] != kinds:
            return NotImplemented
        if not all(np.array_equal(a.mgr_locs.as_array, b.mgr_locs.as_array) for a, b in zip(manager.blocks, first.blocks)):
            return NotImplemented
    blocks = []
    for k, block in enumerate(first.blocks):
        parts = [x._mgr.blocks[k].values for x in objs]
        if type(parts[0]) is np.ndarray:
            values = np.concatenate(parts, axis=-1)
        else:
            values = parts[0]._from_backing_data(np.concatenate([x._ndarray for x in parts], axis=-1))
        blocks.append(type(block)(values, block.mgr_locs, 2))
    if ignore_index:
        index = default_index(sum(rows))
    else:
        index = objs[0].index.append([x.index for x in objs[1:]])
    return _made(blocks, wanted.view(), index)


# ---------------------------------------------------------------------------
# Conditions in text
# ---------------------------------------------------------------------------
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}


def _side(node, frame, there):
    """A column or a number or a string of a condition, or None."""
    if type(node) is ast.Name and node.id in there:
        return frame[node.id]
    if type(node) is ast.UnaryOp and type(node.op) is ast.USub and type(node.operand) is ast.Constant:
        value = node.operand.value
        return -value if type(value) in (int, float) else None
    if type(node) is ast.Constant and type(node.value) in (int, float, str):
        return node.value
    return None


def _condition(node, frame, there):
    if type(node) is ast.BoolOp:
        parts = [_condition(x, frame, there) for x in node.values]
        if any(x is None for x in parts):
            return None
        found = parts[0]
        for x in parts[1:]:
            found = found & x if type(node.op) is ast.And else found | x
        return found
    if type(node) is not ast.Compare or len(node.ops) != 1 or type(node.ops[0]) not in _COMPARE:
        return None
    a, b = _side(node.left, frame, there), _side(node.comparators[0], frame, there)
    if type(a) is not pd.Series or b is None:
        return None
    # numbers with numbers and text with text; dates and the rest are for pandas
    kinds = [is_numbers(x._values) if type(x) is pd.Series else type(x) is not str for x in (a, b)]
    if kinds[0] != kinds[1] or any(type(x) is pd.Series and not is_numbers(x._values) and type(x._values) is not pd.arrays.StringArray for x in (a, b)):
        return None
    if type(b) is int and not -(1 << 53) <= b <= 1 << 53:
        return None
    return _COMPARE[type(node.ops[0])](a, b)


def query(self, expr, **kwargs):
    """Comparisons of columns with each other and with constants, joined by "and" and "or"."""
    if kwargs or type(expr) is not str or not _usual(self) or any(x in expr for x in "&|~@`#\n\\") or not len(self):
        return NotImplemented
    there = places(self._mgr.axes[0])
    if there is None:
        return NotImplemented
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return NotImplemented
    mask = _condition(node, self, there)
    if mask is None or type(mask) is not pd.Series or type(mask._values) is not np.ndarray or mask.dtype != bool:
        return NotImplemented
    return self.loc[mask]


# ---------------------------------------------------------------------------
# Numbers of a column, and a level turned into columns
# ---------------------------------------------------------------------------
def quantile(self, q=0.5, interpolation="linear"):
    if type(self) is not pd.Series or interpolation != "linear" or not plain(self) or not is_numbers(self._values) or not len(self):
        return NotImplemented
    one = type(q) is float
    if not one and (type(q) is not list or not q or not all(type(x) is float for x in q)):
        return NotImplemented
    wanted = np.array([q] if one else q)
    if not ((wanted >= 0) & (wanted <= 1)).all():
        return NotImplemented
    values = self._values
    gone = np.zeros(len(values), dtype=bool) if values.dtype.kind == "i" else values != values
    from pandas.core.array_algos.quantile import quantile_with_mask

    found = quantile_with_mask(values[np.newaxis], gone[np.newaxis], np.nan, wanted, "linear")[0]
    if one:
        return found[0]
    return series_of(np.ascontiguousarray(found), pd.Index(wanted, dtype=np.float64), self._name)


def unstack(self, level=-1, fill_value=None, sort=True):
    """A Series of numbers with an index of two levels."""
    if type(self) is not pd.Series or fill_value is not None or sort is not True or not plain(self) or not is_numbers(self._values):
        return NotImplemented
    index = self.index
    if type(index) is not pd.MultiIndex or index.nlevels != 2 or not 0 < len(index) < MIN_ELEMENTS:
        return NotImplemented
    if type(level) is str:
        if list(index.names).count(level) != 1:
            return NotImplemented
        level = list(index.names).index(level)
    if type(level) is not int or not -2 <= level < 2:
        return NotImplemented
    level %= 2
    across, down = index.levels[level], index.levels[1 - level]
    to, of = np.asarray(index.codes[level], dtype=np.int64), np.asarray(index.codes[1 - level], dtype=np.int64)
    width, height = len(across), len(down)
    if to.min() < 0 or of.min() < 0 or width * height > 16 * len(index) + 1024:
        return NotImplemented
    cells = to * height + of
    seen = np.zeros(width * height, dtype=bool)
    seen[cells] = True
    if np.count_nonzero(seen) < len(cells):
        return NotImplemented  # an error about duplicate entries
    seen = seen.reshape(width, height)
    if not seen.any(axis=1).all():
        return NotImplemented  # a label of no row
    rows, values = np.flatnonzero(seen.any(axis=0)), self._values
    whole = len(cells) == width * len(rows)
    table = np.empty(width * height, dtype=values.dtype) if whole else np.full(width * height, np.nan)
    table[cells] = values
    table = table.reshape(width, height)
    if len(rows) < height:
        rows = pd.unique(of)  # with labels of no row, pandas numbers the others as they come
        table = table[:, rows]
    names = across._view()
    names.name = index.names[level]
    left = down.take(rows)
    left.name = index.names[1 - level]
    return frame_of(table, left, names)
