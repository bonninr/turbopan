"""Fast mode frames: rows picked now, columns made when read.

A filter, take, sort or merge result is a LazyBlockManager: the source blocks
and the row numbers, side by side for a merge. Selecting columns or rows of
it, copying it and adding columns stay lazy; a column is gathered when it is
read, and everything else (any use of ``blocks``) gathers the rest and turns
the object into the ordinary pandas manager it stands for.

Row numbers are put off too (rows.py): a comparison is kept as its condition, a
filter as its conditions, and a sort as the sort still to do. The index of such
a frame is made when it is asked for.

Arithmetic on float columns is put off in the same way: a chain of operations
becomes one _Expression, computed block by block in cache when its values are
read. A reduction or a grouped one evaluates the conditions and the arithmetic
over the source columns in one pass (kernels.scan_totals, kernels.scan_groups),
and does without the order of the rows where it makes no difference.

The sources are held as views that count as references, so pandas'
copy-on-write keeps later writes out of them; memory.py deals with arrays that
a program holds.
"""
from __future__ import annotations

import sys

import numpy as np
from pandas._libs import internals as libinternals
from pandas._libs.internals import BlockPlacement
from pandas.core.arrays.string_ import StringArray
from pandas.core.dtypes.cast import maybe_promote
from pandas.core.dtypes.dtypes import CategoricalDtype, DatetimeTZDtype
from pandas.core.indexers import maybe_convert_indices
from pandas.core.internals.blocks import ensure_block_shape, new_block_2d
from pandas.core.internals.managers import BaseBlockManager, BlockManager, SingleBlockManager

from . import memory, packs
from ._core import kernels
from .rows import LOCK as _LOCK
from .rows import (
    Cell, Kept, Mask, Misses, PendingIndex, Reader, Rows, Sort, index_at, is_default, made_index, take_index,
)  # fmt: skip

__all__ = [
    "LazyBlockManager", "LazySingleManager", "as_lazy", "beside", "combine", "compare", "filter_rows", "gather", "from_parts",
    "group_by", "is_scanned", "join_columns", "pick_rows", "same_rows", "sort_rows", "take_index", "totals", "whole_pieces",
]  # fmt: skip

MIN_ROWS = 50_000  # smaller results are made at once
MIN_SCAN = 200_000  # rows from which a scan finds the few rows of a small result sooner than a bool array
KEEP_SHARE = 16  # and so are results this many times smaller than their source, which they would keep alive

_NO_ROW = np.array(-1, dtype=np.int64)

_blocks_slot = libinternals.BlockManager.blocks
_axes_slot = libinternals.BlockManager.axes


def _is_numeric(values) -> bool:
    return (
        type(values) is np.ndarray
        and values.dtype.kind in "iufb"
        and values.dtype.itemsize <= 8
        and values.dtype.isnative
        and values.flags.c_contiguous
    )


def _raw_axes(manager):
    """The axes; the index may be a PendingIndex."""
    if type(manager) is LazyBlockManager:
        return _axes_slot.__get__(manager)
    return manager._raw if type(manager) is LazySingleManager else manager.axes


def is_long(manager) -> bool:
    """Whether to put work off, without counting the rows of a filter."""
    return type(manager) in (LazyBlockManager, LazySingleManager) or manager.shape[-1] >= MIN_ROWS


def same_rows(a, b):
    """Whether two managers are known to have one index."""
    x, y = _raw_axes(a)[-1], _raw_axes(b)[-1]
    if x is y:
        return True
    x, y = (i.made if type(i) is PendingIndex else i for i in (x, y))
    return x is not None and y is not None and (x is y or x.is_(y))


# ---------------------------------------------------------------------------
# Gathering blocks
# ---------------------------------------------------------------------------
def whole_pieces(manager):
    """Every block of a manager as (block, placement)."""
    return [(block, block.mgr_locs) for block in manager.blocks]


def filter_blocks(blocks, mask):
    """What a mask keeps of the values of blocks, in one pass over the rows;
    None for those that take row numbers."""
    arrays = []
    for block in blocks:
        values = block.values
        if type(values) is StringArray:
            values = values._ndarray
        plain = type(values) is np.ndarray and values.dtype.kind in "fiuO" and values.dtype.isnative
        arrays.append(values if plain else None)
    found = kernels.filter_arrays(arrays, mask)
    for k, block in enumerate(blocks):
        if found[k] is not None and type(block.values) is StringArray:
            found[k] = block.values._from_backing_data(found[k])
    return found


def gather(pieces, rows, missing):
    """The blocks (block, placement) at `rows` (an array or Rows), all numeric
    ones in one pass, or None. A row of -1 is a missing one if `missing`.
    8-byte columns stream through a filter without its row numbers."""
    rows = rows if type(rows) is Rows else Rows(link=rows)
    mask = rows.mask()
    if any(block.dtype == np.void for block, _ in pieces):
        return None
    streamed = [None] * len(pieces) if mask is None else filter_blocks([block for block, _ in pieces], mask)
    plain, fills = [], []
    for k, (block, _) in enumerate(pieces):
        if streamed[k] is None and _is_numeric(block.values):
            plain.append(block.values)
            fills.append(np.array(np.nan, dtype=block.dtype) if block.dtype.kind == "f" else None)
    taken = iter(())
    if plain:
        status, out = kernels.take_frame(plain, fills, rows.array())
        if status == 2 or (status and not missing):
            return None
        taken = iter(out)
    blocks = []
    for k, (block, placement) in enumerate(pieces):
        values = streamed[k]
        if values is None and _is_numeric(block.values):
            values = next(taken)
        if values is None:  # another kind of array, or one that -1 turns into objects
            blocks.append(block.take_nd(rows.array(), axis=1, new_mgr_locs=placement, fill_value=block.fill_value))
        elif values.dtype == block.dtype:
            blocks.append(block.make_block_same_class(values, placement))
        else:
            blocks.append(block.make_block(values, placement))
    return blocks


# ---------------------------------------------------------------------------
# A frame, or a column of one, that is not made yet
# ---------------------------------------------------------------------------
class _Part:
    """Neighbouring columns with one source: columns `cols` of `manager` at
    `rows` (Rows, or None: as they are, a copy of them if `own`)."""

    __slots__ = ("manager", "cols", "rows", "missing", "own")

    def __init__(self, manager, cols, rows=None, missing=False, own=False):
        self.manager = manager  # a private view
        self.cols = cols  # int64 positions
        self.rows = rows
        self.missing = missing  # whether rows holds, or held before a later pick, a -1: a bool or Misses
        self.own = own

    def with_cols(self, cols):
        return _Part(self.manager, cols, self.rows, self.missing, self.own)

    def at(self, rows, missing, done):
        """The part at `rows` (Rows) of itself; None if one is out of bounds.
        `done` remembers the row numbers that other parts combined."""
        if self.rows is not None:
            if self.missing and any(self.dtype(i) is None for i in range(len(self.cols))):
                return None  # the dtype depends on which rows were missing
            found = done.get(id(self.rows))
            if found is None:
                status, array = kernels.take(self.rows.array(), rows.array(), _NO_ROW if missing else None)
                if status == 2:
                    return None
                found = done[id(self.rows)] = Rows(link=array)
            rows, missing = found, missing or self.missing
        return _Part(self.manager, self.cols, rows, missing)

    def sorted(self, sort, done):
        """The part in the order of a sort still to do."""
        found = done.get(id(self.rows))
        if found is None:
            found = done[id(self.rows)] = Rows(before=self.rows, sort=sort)
        return _Part(self.manager, self.cols, found, self.missing)

    def copy(self):
        return _Part(self.manager, self.cols, self.rows, self.missing, True)

    def block(self, i):
        return self.manager.blocks[self.manager.blknos[self.cols[i]]]

    def input(self, i):
        """Column i as (a Cell of all source rows, Rows or None), or None if a
        scan cannot read it."""
        block = self.block(i)
        if block.dtype != _FLOAT and block.dtype != _INT:
            return None
        cell = Cell(block, self.manager.blklocs[self.cols[i]], None, block.dtype == _INT and bool(self.missing))
        return (cell, self.rows) if cell.values.flags.c_contiguous else None

    def dtype(self, i):
        """The dtype of column i as made, or None when only making it tells."""
        block = self.manager.blocks[self.manager.blknos[self.cols[i]]]
        dtype = block.dtype
        if dtype == _FLOAT or not self.missing:  # what is missing may still have to be looked up
            return dtype
        if isinstance(dtype, np.dtype):
            return maybe_promote(dtype, block.fill_value)[0]
        return dtype if isinstance(dtype, (CategoricalDtype, DatetimeTZDtype)) or dtype.kind == "O" else None

    def pieces(self, start, skip):
        """(block, placement) runs of the columns, the first one at `start` of
        the frame, but those in `skip`."""
        manager, cols = self.manager, self.cols
        if not skip and len(cols) == len(manager.items) and (cols[1:] > cols[:-1]).all():
            return [(b, b.mgr_locs.add(start) if start else b.mgr_locs) for b in manager.blocks]
        numbers, places = manager.blknos[cols], manager.blklocs[cols]
        found, i = [], 0
        while i < len(cols):
            if start + i in skip:
                i += 1
                continue
            block, end = manager.blocks[numbers[i]], i + 1
            placement = slice(start + i, start + end)
            if block.values.ndim == 2:
                while (
                    end < len(cols)
                    and start + end not in skip
                    and numbers[end] == numbers[i]
                    and places[end] == places[end - 1] + 1
                ):
                    end += 1
                placement = slice(start + i, start + end)
                values = block.values[places[i] : places[i] + end - i]
                block = type(block)(values, placement=BlockPlacement(placement), ndim=2, refs=block.refs)
            found.append((block, BlockPlacement(placement)))
            i = end
        return found

    def make(self, start, skip=()):
        pieces = self.pieces(start, skip)
        if self.rows is None or (pieces and not self.missing and self.rows.whole()):
            if self.own:
                return [b.make_block_same_class(b.values.copy(), placement) for b, placement in pieces]
            return [b.make_block_same_class(b.values, placement, refs=b.refs) for b, placement in pieces]
        blocks = gather(pieces, self.rows, self.missing)
        if blocks is None:
            raise IndexError("indices are out-of-bounds")
        if self.missing:  # as when a -1 was there, though a later pick may have dropped it
            for k, (block, placement) in enumerate(pieces):
                dtype = block.dtype
                if isinstance(dtype, np.dtype):
                    dtype = maybe_promote(dtype, block.fill_value)[0]
                    if blocks[k].dtype != dtype:
                        blocks[k] = block.make_block(blocks[k].values.astype(dtype), placement)
        return blocks


class _Held:
    """A part of one column that others may hold as well: a _Column or an
    _Expression, made once for all of them."""

    __slots__ = ("column", "cols")
    rows, missing = None, False

    def __init__(self, column):
        self.column, self.cols = column, np.arange(1)

    def with_cols(self, cols):
        return self

    def _part(self):
        block = self.column.make_1d()
        return _single_part(block.values, block.refs)

    def at(self, rows, missing, done):
        return self._part().at(rows, missing, done)

    def sorted(self, sort, done):
        return self._part().sorted(sort, done)

    def copy(self):
        return self._part().copy()

    def dtype(self, i):
        return self.column.dtype

    def pieces(self, start, skip):
        return [] if start in skip else [(None, start)]

    def make(self, start, skip=()):
        return [] if start in skip else self._part().make(start)


class _Column:
    """One column of a _Frame, made once for all who read it."""

    __slots__ = ("frame", "at", "block", "dtype", "readers")

    def __init__(self, frame, at, dtype):
        self.frame, self.at, self.dtype, self.block = frame, at, dtype, None
        self.readers = 0  # scans that read it without making it

    def source(self):
        """The part and place that would make it, or None once made."""
        if self.block is not None or self.frame.blocks is not None:
            return None
        return self.frame.where(self.at)

    def make(self):
        """The column as a 2-D block of one column (extension arrays: 1-D)."""
        with _LOCK:
            if self.block is None:
                self.block = self.frame.make_column(self.at)
                self.frame = None
            return self.block

    def make_1d(self):
        block = self.make()
        values = block.iget(0) if block.values.ndim == 2 else block.values
        return type(block)(values, placement=BlockPlacement(slice(0, len(values))), ndim=1, refs=block.refs)


class _Frame:
    """What the lazy managers of one frame share."""

    __slots__ = ("parts", "starts", "width", "columns", "blocks", "_numbers", "__weakref__")

    def __init__(self, parts):
        self.parts = [p for p in parts if len(p.cols)]
        self.starts = []
        self.width = 0
        for part in self.parts:
            self.starts.append(self.width)
            self.width += len(part.cols)
        self.columns = {}
        self.blocks = None  # once made
        self._numbers = None
        if any(type(p) is _Part and (p.rows is not None or p.own) for p in self.parts):
            memory.wait(self)

    def where(self, i):
        for part, start in zip(reversed(self.parts), reversed(self.starts)):
            if i >= start:
                return part, i - start
        raise IndexError(i)

    def dtype(self, i):
        part, at = self.where(i)
        return part.dtype(at)

    def column(self, i):
        found = self.columns.get(i)
        if found is None:
            found = self.columns[i] = _Column(self, i, self.dtype(i))
        return found

    def make_column(self, i):
        if self.blocks is None and self.width > 3:
            if sum(c.block is not None for c in self.columns.values()) * 2 >= self.width:
                self.make()  # most of the frame is wanted: the rest in one pass
        if self.blocks is not None:
            numbers, places = self.numbers()
            block, place = self.blocks[numbers[i]], places[i]
            values = block.values[place : place + 1] if block.values.ndim == 2 else block.values
            return type(block)(values, placement=BlockPlacement(slice(0, 1)), ndim=2, refs=block.refs)
        part, at = self.where(i)
        return part.with_cols(part.cols[at : at + 1]).make(0)[0]

    def make(self):
        with _LOCK:
            if self.blocks is None:
                # A column already made stays the one its readers hold.
                made = {i: c.block for i, c in self.columns.items() if c.block is not None}
                blocks = []
                for part, start in zip(self.parts, self.starts):
                    blocks += part.make(start, made)
                for i, b in made.items():
                    blocks.append(type(b)(b.values, placement=BlockPlacement(slice(i, i + 1)), ndim=2, refs=b.refs))
                self.blocks = tuple(blocks)
                self.parts = self.columns = None
            return self.blocks

    def reads(self, refs):
        return self.blocks is None and any(
            type(p) is _Part and (p.rows is not None or p.own) and any(b.refs is refs for b in p.manager.blocks)
            for p in self.parts
        )

    finish = make

    def numbers(self):
        """blknos and blklocs of the made blocks."""
        if self._numbers is None:
            numbers, places = np.empty(self.width, dtype=np.intp), np.empty(self.width, dtype=np.intp)
            for k, block in enumerate(self.blocks):
                at = block.mgr_locs.as_array
                numbers[at] = k
                places[at] = np.arange(len(at))
            self._numbers = numbers, places
        return self._numbers

    def sources(self, manager):
        """The parts, also of a frame already made. `manager` has its rows."""
        if self.blocks is None:
            return self.parts  # how many rows there are may still have to be counted
        axes = [_any_index(self.width), _any_index(manager.shape[1])]
        manager = BlockManager(tuple(_view(b) for b in self.blocks), axes, verify_integrity=False)
        return [_Part(manager, np.arange(self.width))]


def _any_index(n):
    from pandas import RangeIndex

    return RangeIndex(n)


def _view(block):
    return type(block)(block.values, placement=block.mgr_locs, ndim=2, refs=block.refs)


def _cut(parts, lo, hi):
    """The parts of columns lo to hi."""
    found, start = [], 0
    for part in parts:
        cols = part.cols[max(lo - start, 0) : max(hi - start, 0)]
        if len(cols):
            found.append(part.with_cols(cols))
        start += len(part.cols)
    return found


def _single_part(values, refs):
    block = new_block_2d(ensure_block_shape(values, ndim=2), placement=BlockPlacement(slice(0, 1)), refs=refs)
    axes = [_any_index(1), _any_index(block.shape[1])]
    return _Part(BlockManager((block,), axes, verify_integrity=False), np.arange(1))


# ---------------------------------------------------------------------------
# Managers
# ---------------------------------------------------------------------------
def _settle(manager):
    """Makes the blocks; the manager is then an ordinary one."""
    with _LOCK:
        if type(manager) is LazyBlockManager:
            state = manager._state
            blocks = _made_blocks(manager)
            manager.axes  # made as well
            numbers, places = state.numbers()
            _blocks_slot.__set__(manager, blocks)
            manager._blknos, manager._blklocs = numbers.copy(), places.copy()
            manager.__class__ = BlockManager
            del manager._state, manager._made
        elif type(manager) is LazySingleManager:
            blocks, axes = manager._made or (manager._column.make_1d(),), manager.axes
            manager.__class__ = SingleBlockManager
            manager.blocks, manager.axes = blocks, axes
            del manager._column, manager._made, manager._raw


def _made_blocks(manager):
    if manager._made is None:
        manager._made = tuple(_view(b) for b in manager._state.make())
    return manager._made


def _lazy(state, axes):
    manager = libinternals.BlockManager.__new__(LazyBlockManager)
    manager._state = state
    manager._made = None  # the blocks, while the index is still pending
    _axes_slot.__set__(manager, axes)
    return manager


class LazyBlockManager(BlockManager):
    """A BlockManager whose blocks are made on first use."""

    __slots__ = ()

    def __new__(cls, *args, **kwargs):  # type(self)(...) in pandas: an ordinary manager
        return BlockManager(*args, **kwargs)

    @classmethod
    def from_blocks(cls, blocks, axes):
        return BlockManager.from_blocks(blocks, axes)

    @property
    def blocks(self):
        with _LOCK:
            if type(self) is LazyBlockManager and type(_raw_axes(self)[1]) is PendingIndex:
                return _made_blocks(self)
        _settle(self)
        return self.blocks

    @blocks.setter
    def blocks(self, blocks):
        _settle(self)
        self.blocks = blocks

    @property
    def axes(self):
        axes = _axes_slot.__get__(self)
        if type(axes[1]) is PendingIndex:
            axes[1] = made_index(axes[1])
        return axes

    @axes.setter
    def axes(self, axes):
        _axes_slot.__set__(self, axes)

    @property
    def items(self):
        return _raw_axes(self)[0]

    @property
    def shape(self):
        return tuple(len(axis) for axis in _raw_axes(self))

    def set_axis(self, axis, new_labels):
        if len(new_labels) != self.shape[axis]:
            self._validate_set_axis(axis, new_labels)  # raises
        _raw_axes(self)[axis] = new_labels

    @property
    def blknos(self):
        _settle(self)
        return self.blknos

    @property
    def blklocs(self):
        _settle(self)
        return self.blklocs

    def __reduce__(self):
        _settle(self)
        return self.__reduce__()

    def _rebuild_blknos_and_blklocs(self):
        _settle(self)

    # -- answered without the values -----------------------------------------
    def get_dtypes(self):
        state = self._state
        found = np.empty(state.width, dtype=object)
        for i in range(state.width):
            dtype = state.dtype(i) if state.blocks is None else None
            if dtype is None:
                _settle(self)
                return self.get_dtypes()
            found[i] = dtype
        return found

    @property
    def is_single_block(self):
        state = self._state
        if state.blocks is not None:
            return len(state.blocks) == 1
        made = {i for i, c in state.columns.items() if c.block is not None}
        return len(made) + sum(len(p.pieces(at, made)) for p, at in zip(state.parts, state.starts)) == 1

    @property
    def any_extension_types(self):
        return any(not isinstance(dtype, np.dtype) for dtype in self.get_dtypes())

    def _settled(self):
        _settle(self)
        return self

    def is_consolidated(self):
        state = self._state
        if state.blocks is None and len(state.parts) == 1 and not state.columns:
            part = state.parts[0]
            if len(part.cols) == len(part.manager.items) and not part.missing:
                return part.manager.is_consolidated()
        return self._settled().is_consolidated()

    def consolidate(self):
        return self  # how the columns are laid out is settled when they are made

    # -- lazy again ------------------------------------------------------------
    def _parts(self):
        return self._state.sources(self)

    def copy(self, *, deep):
        axes = [axis.view() for axis in _raw_axes(self)]
        if not deep:
            return _lazy(self._state, axes)
        return _lazy(_Frame([part.copy() for part in self._parts()]), axes)

    def iget(self, i, track_ref=True):
        with _LOCK:
            if self._state.blocks is not None or not track_ref:
                return self._settled().iget(i, track_ref)
            column = self._state.column(i % self._state.width)
        return _lazy_single(column, _raw_axes(self)[1].view())

    def iget_values(self, i):
        return self.iget(i).array

    def _select(self, cols, items):
        parts = self._parts()
        starts = np.cumsum([0] + [len(p.cols) for p in parts])
        owner = np.searchsorted(starts, cols, side="right") - 1
        edges = np.flatnonzero(np.diff(owner)) + 1
        found = []
        for run in np.split(np.arange(len(cols)), edges):
            if len(run):
                k = owner[run[0]]
                found.append(parts[k].with_cols(parts[k].cols[cols[run] - starts[k]]))
        return _lazy(_Frame(found), [items, _raw_axes(self)[1].view()])

    def take(self, indexer, axis=1, verify=True):
        if axis == 0 and len(indexer):
            indexer = maybe_convert_indices(np.asarray(indexer, dtype=np.int64), len(self.items), verify=verify)
            return self._select(indexer, self.items.take(indexer))
        return BlockManager.take(self, indexer, axis, verify)

    def reindex_indexer(
        self, new_axis, indexer, axis, fill_value=None, allow_dups=False, only_slice=False, *, use_na_proxy=False
    ):
        if indexer is not None and axis == 0 and len(indexer) and (indexer >= 0).all():
            if not allow_dups:
                self.axes[0]._validate_can_reindex(indexer)
            return self._select(np.asarray(indexer, dtype=np.int64), new_axis)
        if indexer is not None and axis == 1 and fill_value is None and allow_dups:
            found = pick_rows(self, indexer, new_axis, True)
            if found is not None:
                return found
        elif indexer is not None:
            _settle(self)
        return BaseBlockManager.reindex_indexer(
            self, new_axis, indexer, axis, fill_value, allow_dups, only_slice, use_na_proxy=use_na_proxy
        )

    def get_slice(self, slobj, axis=0, new_index=None):
        n = self.shape[axis] if axis < 2 else 0
        if axis > 1 or not n:
            return self._settled().get_slice(slobj, axis, new_index)
        if axis == 0:
            new_index = self.items._getitem_slice(slobj) if new_index is None else new_index
            cols = np.arange(n)[slobj]
            if len(cols):
                return self._select(cols, new_index)
            return self._settled().get_slice(slobj, axis, new_index)
        lo, hi, step = slobj.indices(n)
        if (lo, hi, step) == (0, n, 1):
            index = _raw_axes(self)[1].view() if new_index is None else new_index
            return _lazy(self._state, [self.items.view(), index])
        if new_index is None and lo == 0 and step == 1 and 0 < hi:
            found = self._first(hi)
            if found is not None:
                return found
        if new_index is None:
            new_index = self.axes[1]._getitem_slice(slobj)
        if len(new_index):
            found = pick_rows(self, np.arange(lo, hi, step, dtype=np.int64), new_index, False)
            if found is not None:
                return found
        return self._settled().get_slice(slobj, axis, new_index)

    def _first(self, k):
        """The first k rows of a frame whose sort is still to be done."""
        state, index = self._state, _raw_axes(self)[1]
        if state.blocks is not None or state.columns or not state.parts:
            return None
        rows = state.parts[0].rows
        if rows is None or rows.sort is None or rows._array is not None:
            return None
        if any(p.rows is None or p.rows.sort is not rows.sort for p in state.parts):
            return None
        before = rows.sort.frame
        if len(before.items) != state.width or type(index) is not PendingIndex and not is_default(index):
            return None
        picked = rows.sort.first(k)
        if is_default(index):
            labels = _any_index(k)
        else:
            labels = take_index(made_index(_raw_axes(before)[1]), picked)
        parts, done = [], {}
        for part in state.parts:
            part = _Part(part.manager, part.cols, part.rows.before, part.missing)
            parts.append(part.at(Rows(link=picked), False, done))
        if None in parts:
            return None
        found = _lazy(_Frame(parts), [self.items.view(), labels])
        if k < MIN_ROWS:
            _settle(found)
        return found

    def get_numeric_data(self):
        dtypes = self.get_dtypes()
        if type(self) is not LazyBlockManager:
            return self.get_numeric_data()
        wanted = [_counts_as_number(dtype) for dtype in dtypes]
        if None in wanted or not any(wanted):
            return self._settled().get_numeric_data()
        if all(wanted):
            return self
        cols = np.flatnonzero(wanted)
        return self._select(cols, self.items.take(cols))

    def insert(self, loc, item, value, refs=None):
        if not _fits_as_column(value, self.shape[1]):
            return self._settled().insert(loc, item, value, refs)
        items = self.items.insert(loc, item)
        parts, width = self._tied_parts(), self._state.width
        parts = [*_cut(parts, 0, loc), _single_part(value, refs), *_cut(parts, loc, width)]
        self._replace(parts, items)

    def iset(self, loc, value, inplace=False, refs=None):
        if inplace or not isinstance(loc, (int, np.integer)) or not _fits_as_column(value, self.shape[1]):
            return self._settled().iset(loc, value, inplace, refs)
        parts, width = self._tied_parts(), self._state.width
        loc = int(loc) % width
        parts = [*_cut(parts, 0, loc), _single_part(value, refs), *_cut(parts, loc + 1, width)]
        self._replace(parts, self.items)

    def hold(self, loc, column, item=None):
        """Puts a pending column at loc: a new one called `item`, or in place."""
        parts, width = self._tied_parts(), self._state.width
        parts = [*_cut(parts, 0, loc), _Held(column), *_cut(parts, loc + (item is None), width)]
        self._replace(parts, self.items if item is None else self.items.insert(loc, item))

    def _tied_parts(self):
        """The parts, with the columns somebody holds as those same columns."""
        parts, state = self._parts(), self._state
        for i, column in list((state.columns or {}).items()):
            if column.block is not None or sys.getrefcount(column) > _UNSHARED:
                parts = [*_cut(parts, 0, i), _Held(column), *_cut(parts, i + 1, state.width)]
        return parts

    def _replace(self, parts, items):
        """Other columns, for this manager only."""
        self._state, self._made = _Frame(parts), None
        _axes_slot.__set__(self, [items, _raw_axes(self)[1]])


def _counts_as_number(dtype):
    """Block.is_numeric for the dtype; None if not known here."""
    if isinstance(dtype, np.dtype):
        return dtype.kind in "fciub"
    return False if isinstance(dtype, (CategoricalDtype, DatetimeTZDtype)) or dtype.kind == "O" else None


def _fits_as_column(value, rows):
    return getattr(value, "ndim", 0) == 1 and len(value) == rows and (
        type(value) is not np.ndarray or value.dtype.kind in "iufbOMm"
    )


def _unshared():
    held = {0: _Column(None, 0, None)}
    for _, column in list(held.items()):
        return sys.getrefcount(column)


_UNSHARED = _unshared()  # the count of a column that only its frame holds


def _lazy_single(column, index):
    manager = object.__new__(LazySingleManager)
    manager._column = column
    manager._made = None  # the blocks, while the index is still pending
    manager._raw = [index]
    return manager


class LazySingleManager(SingleBlockManager):
    """A SingleBlockManager whose block is made on first use."""

    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        return SingleBlockManager(*args, **kwargs)

    @property
    def blocks(self):
        with _LOCK:
            if type(self) is LazySingleManager and type(self._raw[0]) is PendingIndex:
                if self._made is None:
                    self._made = (self._column.make_1d(),)
                return self._made
        _settle(self)
        return self.blocks

    @blocks.setter
    def blocks(self, blocks):
        _settle(self)
        self.blocks = blocks

    @property
    def axes(self):
        if type(self._raw[0]) is PendingIndex:
            self._raw[0] = made_index(self._raw[0])
        return self._raw

    @axes.setter
    def axes(self, axes):
        self._raw = axes

    def __len__(self):
        return len(self._raw[0])

    @property
    def shape(self):
        return (len(self._raw[0]),)

    def set_axis(self, axis, new_labels):
        if len(new_labels) != len(self):
            self._validate_set_axis(axis, new_labels)  # raises
        self._raw[axis] = new_labels

    @property
    def dtype(self):
        found = self._column.dtype
        return self._block.dtype if found is None else found

    def get_dtypes(self):
        return np.array([self.dtype], dtype=object)

    def copy(self, *, deep):
        if deep:
            return SingleBlockManager.copy(self, deep=True)
        return _lazy_single(self._column, self._raw[0].view())

    def __getstate__(self):
        _settle(self)
        return self.__getstate__()

    def __reduce_ex__(self, protocol):
        _settle(self)
        return self.__reduce_ex__(protocol)


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------
MAX_STEPS = 12
MAX_COLUMNS = 8
_NUMPY_OPS = (  # by simd::Op
    np.add, np.subtract, np.multiply, np.true_divide,
    np.equal, np.not_equal, np.less, np.less_equal, np.greater, np.greater_equal,
)  # fmt: skip
_FLOAT, _INT, _BOOL = np.dtype(np.float64), np.dtype(np.int64), np.dtype(bool)


class _Expression:
    """A float64 column computed from others: `steps` are (op, a, b) over the
    inputs, then the scalars, then the earlier steps. An input is a 1-D block
    or a _Column."""

    __slots__ = ("inputs", "scalars", "steps", "dtype", "block", "readers", "__weakref__")

    def __init__(self, inputs, scalars, steps, dtype=_FLOAT):
        self.inputs, self.scalars, self.steps, self.dtype = inputs, scalars, steps, dtype
        self.block = None
        self.readers = 0  # who computed it, or a larger expression with it, without keeping it
        memory.wait(self)

    def reads(self, refs):
        return self.block is None and any(_is_on(x, refs) for x in self.inputs)

    def finish(self):
        self.make_1d()

    def numbered(self):
        first = len(self.inputs), len(self.inputs) + len(self.scalars)
        return [(op, _number(a, *first), _number(b, *first)) for op, a, b in self.steps]

    def run(self):
        columns, steps = [_input_values(x) for x in self.inputs], self.numbered()
        found = kernels.evaluate((tuple([(v, None, None, -1) for v in columns]), self.scalars, steps), len(columns[0]))
        if found is None:  # no kernel for this processor
            values = [*columns, *self.scalars]
            with np.errstate(all="ignore"):
                for op, a, b in steps:
                    values.append(_NUMPY_OPS[op](values[a], values[b]))
            found = values[-1]
        return found

    def make_1d(self):
        with _LOCK:
            if self.block is None:
                values = self.run()
                self.block = _block_1d(values)
                self.inputs = self.scalars = self.steps = None
            block = self.block
        return type(block)(block.values, placement=block.mgr_locs, ndim=1, refs=block.refs)


def _is_on(x, refs):
    """Whether an input reads the memory that `refs` counts for."""
    if type(x) is not _Column:
        return x.refs is refs
    if x.block is not None:
        return x.block.refs is refs
    place = x.source()
    return place is not None and type(place[0]) is _Part and place[0].block(place[1]).refs is refs


def _number(operand, columns, scalars):
    kind, i = operand
    return i + (0, columns, scalars)[kind]


def _block_1d(values):
    from pandas.core.internals.blocks import new_block

    return new_block(values, placement=BlockPlacement(slice(0, len(values))), ndim=1)


def _input_values(x):
    if type(x) is _Column:
        x = x.make_1d()
    values = x.values
    return values if values.flags.c_contiguous else np.ascontiguousarray(values)


def _operand(manager):
    """What an expression reads a Series from: an _Expression, a _Column or a
    1-D block; None if it is not a float64 or int64 column."""
    if type(manager) is LazySingleManager:
        column = manager._column
        if type(column) is _Expression:
            if column.block is None and not column.readers:
                return column
            return column.make_1d()  # the second reader: better kept
        return column if column.dtype == _FLOAT or column.dtype == _INT else None
    block = manager._block
    if (block.dtype != _FLOAT and block.dtype != _INT) or not memory.safe(block):  # before `values` counts as well
        return None
    values = block.values
    if type(values) is not np.ndarray or not values.flags.c_contiguous:
        return None
    return type(block)(values, placement=block.mgr_locs, ndim=1, refs=block.refs)


def _join(op, sides, dtype):
    """The expression `a op b`; each side a manager or a float."""
    inputs, scalars, steps, ends = [], [], [], []
    found = [side if type(side) is float else _operand(side) for side in sides]
    if any(x is None for x in found):
        return None
    expressions = {id(x): x for x in found if type(x) is _Expression}
    size = [sum(len(x.steps) for x in expressions.values()), sum(len(x.inputs) for x in expressions.values())]
    if size[0] >= MAX_STEPS or size[1] >= MAX_COLUMNS:
        found = [x.make_1d() if type(x) is _Expression else x for x in found]

    def add_input(x):
        for i, y in enumerate(inputs):
            if x is y or (type(x) is not _Column and type(y) is not _Column and x.values is y.values):
                return 0, i
        inputs.append(x)
        return 0, len(inputs) - 1

    placed = {}
    for x in found:
        if type(x) is float:
            scalars.append(x)
            ends.append((1, len(scalars) - 1))
        elif type(x) is not _Expression:
            ends.append(add_input(x))
        elif id(x) in placed:
            ends.append(placed[id(x)])
        else:
            at = [add_input(y) for y in x.inputs], len(scalars), len(steps)
            scalars += x.scalars

            def moved(operand):
                kind, i = operand
                return at[0][i] if kind == 0 else (kind, i + at[kind])

            steps += [(o, moved(a), moved(b)) for o, a, b in x.steps]
            ends.append((2, len(steps) - 1))
            placed[id(x)] = ends[-1]
    for x in found:
        if type(x) is _Expression:
            x.readers += 1
    steps.append((op, *ends))
    return _Expression(inputs, scalars, steps, dtype)


def combine(op, left, right, index):
    """A manager for `left op right`, computed when read. A side is the
    manager of a float64 or int64 Series of the same rows, or a float."""
    expression = _join(op, (left, right), _FLOAT)
    return None if expression is None else _lazy_single(expression, index)


def compare(op, left, right):
    """A manager for `left op right`, found when read; None to compare as
    usual. Sides as for combine; an int is compared exactly with integers."""
    if type(right) in (int, float):
        if type(left) is LazySingleManager:
            scan = _scan_of([left._column])
        else:
            block = _operand(left)
            scan = None if block is None else _Scan(None, len(block.values), [([Cell(block, 0)], [], [])])
        if scan is None:
            return None
        cells, _, steps = scan.expressions[0]
        if not steps and not cells[0].as_float:
            bound = right if cells[0].block.dtype == _INT else float(right)
            return _flags_manager(scan, ("compare", cells[0], op, bound), left)
        right = float(right)
    expression = _join(op, (left, right), _BOOL)
    scan = None if expression is None else _scan_of([expression])
    return None if scan is None else _flags_manager(scan, ("test", *scan.expressions[0]), left)


def _flags_manager(scan, condition, like):
    flags = _Flags(scan.kept, scan.n, ((condition,), [0]))
    return _lazy_single(flags, _raw_axes(like)[-1])  # the same Index, as in pandas


class _Flags:
    """A bool column that is a clause (see Kept) over n source rows, for those
    that `kept` keeps (None: all)."""

    __slots__ = ("kept", "n", "test", "block")
    dtype = _BOOL

    def __init__(self, kept, n, clause):
        self.kept, self.n, self.block = kept, n, None
        joins = () if kept is None else [(key, table, False) for key, table, _ in kept.joins]
        self.test = Kept(n, (clause,), joins)

    @property
    def clause(self):
        return self.test.clauses[0]

    def count(self):
        """(how many are true, how many there are)"""
        if self.kept is None:
            return self.test.size, self.n
        return _narrowed(self.kept, self.n, self.clause).size, self.kept.size

    def make_1d(self):
        with _LOCK:
            if self.block is None:
                values = self.test.mask()
                if self.kept is not None:
                    values = values[self.kept.mask()]
                self.block = _block_1d(values)
                self.test = self.kept = None  # the values may change from here on
            block = self.block
        return type(block)(block.values, placement=block.mgr_locs, ndim=1, refs=block.refs)


def _narrowed(kept, n, clause):
    """The rows of `kept` (None: all n) that pass one more clause."""
    if kept is None:
        return Kept(n, (clause,))
    if kept._mask is None:
        return Kept(n, (*kept.clauses, clause), kept.joins)
    joins = [(key, table, False) for key, table, _ in kept.joins]
    return Kept(n, ((((("mask", Mask(kept._mask)),), [0]), clause)), joins)


def _pending_flags(manager):
    if type(manager) is not LazySingleManager or type(manager._column) is not _Flags:
        return None
    return manager._column if manager._made is None and manager._column.block is None else None


MAX_CONDITIONS = 8


def join_flags(op, left, right):
    """A manager for `left & right` (op 0) or `left | right` (op 1) of two
    comparisons on the same rows, or None."""
    a, b = _pending_flags(left), _pending_flags(right)
    if a is None or b is None or a.kept is not b.kept or a.n != b.n:
        return None
    (some, one), (more, other) = a.clause, b.clause
    if len(some) + len(more) > MAX_CONDITIONS:
        return None
    program = [*one, *(x + len(some) if x >= 0 else x for x in other), -2 if op else -1]
    return _lazy_single(_Flags(a.kept, a.n, (some + more, program)), _raw_axes(left)[0])


def invert_flags(manager):
    """A manager for `~column` of a comparison, or None."""
    flags = _pending_flags(manager)
    if flags is None:
        return None
    conditions, program = flags.clause
    return _lazy_single(_Flags(flags.kept, flags.n, (conditions, [*program, -3])), _raw_axes(manager)[0])


# ---------------------------------------------------------------------------
# Scans
# ---------------------------------------------------------------------------
class _Scan:
    """Expressions (cells, scalars, steps) over the rows of `kept`, or all n.
    `sort`: the order that the rows are really in, by the last expression."""

    __slots__ = ("kept", "n", "expressions", "sort")

    def __init__(self, kept, n, expressions, sort=None):
        self.kept, self.n, self.expressions, self.sort = kept, n, expressions, sort

    def rows(self, reader):
        return (self.n, (), ()) if self.kept is None else self.kept.scan(reader)


def _input(x):
    """(Cell, Rows or None) of an _Expression's input, or None."""
    if type(x) is _Column:
        place = x.source()
        if place is not None:
            part, i = place
            if type(part) is not _Held:
                return part.input(i)
            if type(part.column) is _Column:
                return _input(part.column)
        x = x.make_1d()
    if not x.values.flags.c_contiguous:
        x = _block_1d(np.ascontiguousarray(x.values))
    return Cell(x, 0), None


def _parsed(column):
    """A _Column or _Expression as (inputs, scalars, steps), or None."""
    while type(column) is _Column:
        place = column.source()
        if place is None or type(place[0]) is not _Held:
            break
        column = place[0].column
    if type(column) is _Expression and column.block is None and not column.readers:
        found = [_input(x) for x in column.inputs], column.scalars, column.numbered()
    elif type(column) is _Column and column.dtype in (_FLOAT, _INT) and not column.readers:
        found = [_input(column)], [], []
    elif type(column) is _Expression or (type(column) is _Column and column.dtype in (_FLOAT, _INT)):
        found = [_input(column.make_1d())], [], []  # read before: worth keeping
    else:
        return None
    return None if any(x is None for x in found[0]) else found


def _common_sort(rows):
    """The sort that all of the rows still wait for, or None."""
    sorts = {None if r is None else r.sort for r in rows.values()}
    return sorts.pop() if len(sorts) == 1 else None


def _scan_of(columns, any_order=False, ends=False):
    """The columns (_Column or _Expression) as one _Scan of their sources.
    With `any_order` the order of the rows makes no difference; with `ends` a
    sort still to do goes into the scan."""
    found = [_parsed(column) for column in columns]
    if None in found:
        return None
    rows = {id(r): r for inputs, _, _ in found for _, r in inputs}  # as they are now -> as they are read
    sort = _common_sort(rows)
    if ends and sort is not None and sort.last and sort._order is None:
        order = _parsed(sort.column)
        if order is None:
            return None
        rows = {key: r.before for key, r in rows.items()}
        rows.update({id(r): r for _, r in order[0]})
        found.append(order)
    else:
        while any_order and sort is not None:
            rows = {key: r.before for key, r in rows.items()}
            sort = _common_sort(rows)
        sort = None
    kept, links = _aligned(rows)
    expressions = [
        ([Cell(c.block, c.place, links[id(r)], c.as_float) for c, r in inputs], scalars, steps)
        for inputs, scalars, steps in found
    ]
    if kept is not None:
        return _Scan(kept, kept.n, expressions, sort)
    cell = expressions[0][0][0]
    n = cell.block.values.shape[-1] if cell.rows is None else len(cell.rows)
    return _Scan(None, n, expressions, sort)


def _aligned(rows):
    """(kept, {key: link}) for {key: Rows or None} of columns side by side: the
    one filter they share, or None and the row numbers of each."""
    kept = {None if r is None else r.kept for r in rows.values()}
    if len(kept) == 1 and all(r is None or r.sort is None for r in rows.values()):
        (only,) = kept
        links = {key: None if r is None else r.link for key, r in rows.items()}
        if not any(type(link) is int for link in links.values()) or only.joins:
            return only, links
    return None, {key: None if r is None else r.array() for key, r in rows.items()}


def _scannable(column):
    """Whether a column has something to gain from a scan."""
    if type(column) is _Expression:
        return column.block is None and not column.readers
    return type(column) is _Column and not column.readers and column.source() is not None


def totals(how, columns):
    """[(value, valid count)] of "sum", "min" or "max" of pending columns, or
    None. The value is an int for int64."""
    if not all(_scannable(column) for column in columns):
        return None
    scan = _scan_of(columns, any_order=True)
    if scan is None:
        return None
    reader = Reader()
    rows = scan.rows(reader)
    found = kernels.scan_totals(rows, [(reader.expression(*e), how) for e in scan.expressions])
    if found is not None:
        for column in columns:
            column.readers += 1
    return found


def _lone(expression):
    """The cell of an expression that is a column as it is, or None."""
    cells, _, steps = expression
    return None if steps or cells[0].as_float else cells[0]


def group_by(how, manager, key, columns):
    """(keys, values per column) of a lazy frame grouped by its column number
    `key`: "sum", "mean", "min", "max", "first" or "last" of `columns`; None if
    a scan does not do it."""
    state = manager._state
    if state.blocks is not None:
        return None
    wanted = [state.column(i) for i in (key, *columns)]
    if wanted[0].dtype != _INT or any(c.dtype not in (_FLOAT, _INT) for c in wanted):
        return None
    ends = how in ("first", "last")
    scan = _scan_of(wanted, any_order=not ends, ends=ends)
    if scan is None:
        return None
    by = _lone(scan.expressions[0])
    if by is None or by.block.dtype != _INT:
        return None
    reader = Reader()
    if scan.sort is None:
        rows, by = scan.rows(reader), reader.column(by)
        return kernels.scan_groups(rows, by, [(reader.expression(*e), how) for e in scan.expressions[1:]])
    cells = [_lone(e) for e in scan.expressions[1:]]
    if None in cells:
        return None
    *cells, order = cells
    rows, codes = scan.rows(reader), reader.codes(order)
    order = reader.column(order), codes, scan.sort.ascending
    return kernels.scan_ends(rows, reader.column(by), order, how == "last", [reader.column(c) for c in cells])


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def _source(manager):
    """A private view of an ordinary manager, as a part; None if it cannot be one."""
    if type(manager) is not BlockManager or not len(manager.items):
        return None
    if any(block.dtype == np.void or not memory.safe(block) for block in manager.blocks):
        return None
    view = BlockManager(tuple(_view(b) for b in manager.blocks), list(manager.axes), verify_integrity=False)
    view._blknos, view._blklocs = manager.blknos.copy(), manager.blklocs.copy()
    return _Part(view, np.arange(len(manager.items)))


def pick_rows(manager, rows, index, missing):
    """The manager at `rows` (int64 and in bounds; -1 is a missing row if
    `missing`), or None when making it at once is as good."""
    if rows.dtype != np.int64 or rows.ndim != 1:
        return None
    lazy = type(manager) is LazyBlockManager
    small = _is_small(len(rows), manager)
    if small and not lazy:
        return None
    rows = np.ascontiguousarray(rows)
    missing = missing and bool(len(rows)) and kernels.has_negative(rows)
    parts, done = _parts_of(manager), {}
    parts = [part and part.at(Rows(link=rows), missing, done) for part in parts]
    if None in parts:
        return None
    found = _lazy(_Frame(parts), [_raw_axes(manager)[0].view(), index])
    if small:
        _settle(found)
    return found


def _is_small(size, manager):
    return size < MIN_ROWS or size * KEEP_SHARE < manager.shape[1]


def is_scanned(manager) -> bool:
    """Whether an ordinary manager is long enough to be worth a scan."""
    return type(manager) is BlockManager and manager.shape[1] >= MIN_SCAN


def as_lazy(manager):
    """A pending manager of all rows of an ordinary one, or None."""
    source = _source(manager)
    return None if source is None else _lazy(_Frame([source]), [axis.view() for axis in manager.axes])


def _parts_of(manager):
    return manager._parts() if type(manager) is LazyBlockManager else [_source(manager)]


def _shared_mask(manager):
    """A block that shares the values of a bool Series, so that pandas copies
    them before it writes there; None if they are not plain, or a program can
    write to them."""
    if type(manager) is not SingleBlockManager:
        return None
    block = manager.blocks[0]
    if block.dtype != _BOOL or not memory.safe(block):  # before `values` counts as well
        return None
    values = block.values
    if type(values) is not np.ndarray or not values.flags.c_contiguous:
        return None
    return type(block)(values, placement=block.mgr_locs, ndim=1, refs=block.refs)


def _alignment(parts):
    """(whether the columns of all parts can be read by the row numbers of one
    filter, that filter or None for all rows)"""
    rows = {id(p.rows): p.rows for p in parts}
    kept = {None if r is None else r.kept for r in rows.values()}
    if len(kept) > 1 or any(r is not None and r.sort is not None for r in rows.values()):
        return False, None
    (only,) = kept
    if any(r is not None and type(r.link) is int for r in rows.values()) and not only.joins:
        return False, None  # finished meanwhile
    return True, only


def _kept_parts(parts, kept):
    """Aligned parts at the rows of a further filter or join."""
    rows = {id(p.rows): Rows(kept, None if p.rows is None else p.rows.link) for p in parts}
    found = []
    for part in parts:
        source = part._part() if type(part) is _Held else part
        found.append(_Part(source.manager, source.cols, rows[id(part.rows)], source.missing))
    return found


def join_columns(left, key, right, right_key, inner):
    """What a merge on int64 columns has when every key is once in `right`:
    (parts of all columns of `left`, parts of the others of `right`, the index),
    looked up when read. Or None."""
    if type(right) is not BlockManager or not is_long(left):
        return None
    if type(left) is not LazyBlockManager and right.shape[1] > 2 * left.shape[1]:
        return None
    parts = _parts_of(left)
    source = _source(right) if None not in parts else None
    if source is None:
        return None
    aligned, kept = _alignment(parts)
    part, i = left._state.where(key) if type(left) is LazyBlockManager and left._state.blocks is None else (parts[0], key)
    if not aligned or type(part) is not _Part or right.shape[1] == 0:
        return None
    found, table = part.input(i), source.input(right_key)
    if found is None or table is None or found[0].as_float or found[0].block.dtype != _INT:
        return None
    if table[0].block.dtype != _INT:
        return None
    table = packs.find("lookup", table[0].block, table[0].place, None)
    if table is None:
        return None
    cell, rows = found
    cell = Cell(cell.block, cell.place, None if rows is None else rows.link)
    joins = () if kept is None else kept.joins
    n = left.shape[1] if kept is None else kept.n
    if kept is None:
        joined = Kept(n, (), [(cell, table, inner)])
    else:
        joined = Kept(n, kept.clauses, [*joins, (cell, table, inner)])
    if joined.estimate() * n < MIN_ROWS or joined.share * KEEP_SHARE < 1:
        return None
    number = len(joins)
    others = np.delete(source.cols, right_key)
    missing = False if inner else Misses(joined, number)
    beside = [_Part(source.manager, others, Rows(joined, number), missing)] if len(others) else []
    return _kept_parts(parts, joined), beside, PendingIndex(Rows(joined))


def from_parts(parts, items, index):
    return _lazy(_Frame(parts), [items, index])


def filter_rows(manager, key):
    """The manager at the rows that `key`, a bool array or the manager of a
    bool Series, keeps; None to filter as usual."""
    lazy = type(manager) is LazyBlockManager
    parts = _parts_of(manager)
    if None in parts:
        return None
    flags = None if isinstance(key, np.ndarray) else _pending_flags(key)
    aligned, kept = _alignment(parts)
    if flags is not None and aligned and flags.kept is kept:
        n, clause = flags.n, flags.clause
    elif aligned and kept is None:
        mask = None if isinstance(key, np.ndarray) else _shared_mask(key)
        if mask is None:  # the caller may change it before the columns are made
            mask = Mask((key if isinstance(key, np.ndarray) else key.array).copy())
        n, clause = len(mask.values), ((("mask", mask),), [0])
    else:
        picked = kernels.nonzero(np.ascontiguousarray(key if isinstance(key, np.ndarray) else key.array))
        if len(picked) == manager.shape[1]:
            return None
        return pick_rows(manager, picked, PendingIndex(Rows(link=picked), _raw_axes(manager)[1]), False)
    found = _narrowed(kept, n, clause)
    small = found.estimate() * n < MIN_ROWS or found.share * KEEP_SHARE < 1
    if small and not lazy and n < MIN_SCAN:
        return None
    index = index_at(_raw_axes(manager)[1], kept, found)
    result = _lazy(_Frame(_kept_parts(parts, found)), [_raw_axes(manager)[0].view(), index])
    if small:
        _settle(result)
    return result


def sort_rows(manager, key, ascending, last, ignore_index):
    """The manager sorted by its column number `key`, when read; or None."""
    if not is_long(manager):
        return None
    if type(manager) is not LazyBlockManager:
        source = _source(manager)
        if source is None:
            return None
        manager = _lazy(_Frame([source]), [axis.view() for axis in manager.axes])
    column = manager._state.column(key) if manager._state.blocks is None else None
    if column is None or column.dtype not in (_FLOAT, _INT):
        return None
    place = column.source()
    source = place[0].input(place[1]) if place is not None and type(place[0]) is _Part else None
    cell = source[0] if source is not None and source[1] is None and not source[0].as_float else None
    sort, done = Sort(column, cell, ascending, last, manager), {}
    parts = [part.sorted(sort, done) for part in manager._parts()]
    index = PendingIndex(Rows(sort=sort), None if ignore_index else _raw_axes(manager)[1])
    return _lazy(_Frame(parts), [manager.items.view(), index])


def beside(managers, axes):
    """The managers side by side; None if none of them is lazy."""
    if not any(type(m) is LazyBlockManager for m in managers):
        return None
    parts = []
    for manager in managers:
        if type(manager) is LazyBlockManager:
            parts += manager._parts()
        elif len(manager.items):
            source = _source(manager)
            if source is None:
                return None
            parts.append(source)
    return _lazy(_Frame(parts), list(axes))
