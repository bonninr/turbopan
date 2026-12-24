"""Rows of a frame that are picked but not listed yet.

A filter is kept as its conditions, a merge as a lookup of its key, a sort as
the sort still to do. The kernels read the source columns through them
(kernels.scan_*); a list of row numbers is made only for who needs one.
"""
from __future__ import annotations

import threading

import numpy as np

from . import memory, packs
from ._core import kernels

LOCK = threading.RLock()
_NO_ROW = np.array(-1, dtype=np.int64)
_TIMES = 2  # simd::Op


class Cell:
    """A float64 or int64 column in memory: row `place` of a block, which counts
    as a reference to it. Its item for row i of a scan is number `rows` -
    None: i; an array: rows[i]; an int: the row that this join finds."""

    __slots__ = ("block", "place", "rows", "as_float")

    def __init__(self, block, place, rows=None, as_float=False):
        self.block, self.place, self.rows = block, place, rows
        self.as_float = as_float  # integers with missing rows

    @property
    def values(self):
        values = self.block.values
        return values if values.ndim == 1 else values[self.place]


SAMPLE = -1  # the number of scans that only look at some rows


class Reader:
    """Cells the way the kernels take them. One reader serves one scan."""

    __slots__ = ("turn", "kept", "_safe")

    def __init__(self, turn=None, kept=None):
        self.turn = packs.turn() if turn is None else turn
        self.kept = kept  # whose joins the cells mean
        self._safe = {}  # asked once per memory, before this scan has arrays on it

    def _is_safe(self, block):
        refs = block.refs
        safe = self._safe.get(id(refs))
        if safe is None:
            safe = self._safe[id(refs)] = memory.safe(block)
        return safe

    def _find(self, kind, cell, turn=None):
        if self.turn == SAMPLE:  # no reason to make copies
            return packs.peek(kind, cell.block, cell.place)
        return packs.find(kind, cell.block, cell.place, self.turn if turn is None else turn, self._is_safe(cell.block))

    def codes(self, cell, turn=None):
        return self._find("codes", cell, turn) if cell.rows is None else None

    def column(self, cell, plain=False):
        rows = cell.rows
        if type(rows) is int and self.kept is not None and self.turn != SAMPLE:
            kept, table = self.kept, self.kept.joins[rows][1]
            found = packs.by_key(cell.block, cell.place, table, kept.share * kept.n, self._is_safe(cell.block))
            if found is not None:
                return cell.values, None, found, rows
        narrow = None if plain else self._find("narrow", cell)
        return (cell.values, None, narrow, rows) if type(rows) is int else (cell.values, rows, narrow, -1)

    def expression(self, cells, scalars=(), steps=()):
        columns = tuple([self.column(c) for c in cells])
        if not steps and cells[0].as_float:
            return columns, [1.0], [(_TIMES, 0, 1)]
        return columns, list(scalars), list(steps)

    def condition(self, condition, turn):
        kind = condition[0]
        if kind == "mask":
            return "mask", condition[1].values
        if kind == "test":
            return "test", self.expression(*condition[1:])
        _, cell, op, bound = condition
        if cell.rows is not None:
            return "compare", self.column(cell), None, op, bound
        codes = self.codes(cell, turn)
        return "compare", self.column(cell, plain=True), codes, op, bound

    def clause(self, clause, turn=None):
        conditions, program = clause
        return tuple([self.condition(c, turn) for c in conditions]), program


def _cells(condition):
    if condition[0] == "mask":
        return ()
    return condition[1] if condition[0] == "test" else (condition[1],)


def _width(condition) -> int:
    """Bytes a scan reads per row for a condition."""
    if condition[0] == "mask":
        return 1
    if condition[0] == "compare" and packs.peek("codes", condition[1].block, condition[1].place) is not None:
        return 1
    return 8 * len(_cells(condition))


class Mask:
    """Bools that belong to whoever holds this."""

    __slots__ = ("values",)
    refs = None

    def __init__(self, values):
        self.values = values


class Kept:
    """The rows, of `n`, that pass all clauses and find what the joins require.
    A clause is (conditions, program): see kernels.scan_totals."""

    __slots__ = ("n", "clauses", "joins", "share", "scans", "turn", "_size", "_mask", "_array", "_found", "__weakref__")

    def __init__(self, n, clauses=(), joins=()):
        self.n, self.clauses = n, tuple(clauses)
        self.joins = tuple(joins)  # (key cell, kernels.Lookup, required)
        self.scans = 0
        self.turn = packs.turn()  # all scans of these rows count as one use of their conditions
        self._size = self._mask = self._array = None
        self._found = {}  # join -> rows
        self.share = 1.0
        memory.wait(self)

    def estimate(self):
        """Sets `share`, about which part of the rows this is, by a sample."""
        self.share = kernels.kept_share(self._as_asked(Reader(SAMPLE)))
        return self.share

    def _as_asked(self, reader):
        reader.kept = self
        joins = tuple([(reader.column(key), table, required) for key, table, required in self.joins])
        return self.n, joins, tuple([reader.clause(c, self.turn) for c in self.clauses])

    def scan(self, reader):
        """The rows as the kernels take them."""
        with LOCK:
            reader.kept = self
            if self._mask is None:
                self.scans += 1
                if self.scans > 1 and self._is_wide():
                    self.mask()  # read again and again: one byte is cheaper
            if self._mask is None:
                return self._as_asked(reader)
            joins = tuple([(reader.column(key), table, False) for key, table, _ in self.joins])
            if self._size == self.n:
                return self.n, joins, ()
            return self.n, joins, (((("mask", self._mask),), [0]),)

    def _is_wide(self):
        return sum(_width(c) for conditions, _ in self.clauses for c in conditions) > 2

    @property
    def size(self):
        with LOCK:
            if self._size is None:
                if self._mask is None and self.share * 8 >= 1 and self._is_wide():
                    self.mask()  # who counts the rows reads them next
                elif not self.clauses and not any(required for _, _, required in self.joins):
                    self._size = self.n
                else:
                    self._size = kernels.kept_count(self.scan(Reader()))
            return self._size

    def mask(self):
        with LOCK:
            if self._mask is None:
                self._mask, self._size = kernels.kept_mask(self._as_asked(Reader()))
            return self._mask

    def array(self):
        with LOCK:
            if self._array is None:
                self._array = kernels.nonzero(self._mask) if self._mask is not None else kernels.kept_rows(
                    self.scan(Reader())
                )
                self._size = len(self._array)
            return self._array

    def found(self, join):
        """The rows that a join finds for the rows kept, -1 for none."""
        with LOCK:
            if join not in self._found:
                self._found[join] = kernels.kept_rows(self.scan(Reader()), join)
            return self._found[join]

    def misses(self, join) -> bool:
        with LOCK:
            if join in self._found:
                return kernels.has_negative(self._found[join])
            n, joins, clauses = self._as_asked(Reader())
            joins = tuple([(key, table, required or j == join) for j, (key, table, required) in enumerate(joins)])
            return kernels.kept_count((n, joins, clauses)) != self.size

    # -- memory.wait -----------------------------------------------------------
    def reads(self, refs) -> bool:
        cells = [c for conditions, _ in self.clauses for x in conditions for c in _cells(x)]
        cells += [key for key, _, _ in self.joins]
        masks = [x[1] for conditions, _ in self.clauses for x in conditions if x[0] == "mask"]
        return any(c.block.refs is refs for c in cells) or any(m.refs is refs for m in masks)

    def finish(self) -> None:
        with LOCK:
            mask = self.mask()
            for j in range(len(self.joins)):
                self.found(j)
            self.clauses, self.joins = (((("mask", Mask(mask)),), [0]),), ()


class Misses:
    """Whether some row of a left join found nothing; looked up when asked."""

    __slots__ = ("kept", "join", "_known")

    def __init__(self, kept, join):
        self.kept, self.join, self._known = kept, join, None

    def __bool__(self):
        if self._known is None:
            self._known = self.kept.misses(self.join)
            self.kept = None
        return self._known


class Rows:
    """The rows that part of a frame has of its source: for the rows of `kept`
    (None: all), the source rows that `link` tells, as in a Cell. Or the rows
    `before` (None: all) in the order of a sort still to do."""

    __slots__ = ("kept", "link", "before", "sort", "_array")

    def __init__(self, kept=None, link=None, before=None, sort=None):
        self.kept, self.link, self.before, self.sort = kept, link, before, sort
        self._array = None

    @property
    def size(self):
        if self._array is not None:
            return len(self._array)
        if self.sort is not None:
            return self.sort.size
        return len(self.link) if self.kept is None else self.kept.size

    def plain(self):
        """Whether these are the rows of a filter alone."""
        return self.sort is None and self.link is None and self.kept is not None

    def whole(self):
        """Whether these are all rows of the source, in their order. Only for
        who reads the rows next: it finds them all."""
        if not self.plain():
            return False
        kept = self.kept
        if kept._size is None:
            kept.array() if kept.share * 8 < 1 else kept.mask()
        return kept.size == kept.n

    def mask(self):
        """The rows as bools, where that is a good way to read them; or None."""
        if not self.plain() or self.kept.share * 8 < 1:
            return None
        return self.kept.mask()

    def array(self):
        with LOCK:
            if self._array is None:
                if self.sort is not None:
                    order = self.sort.order()
                    self._array = order if self.before is None else kernels.take(self.before.array(), order, None)[1]
                elif self.kept is None:
                    self._array = self.link
                elif self.link is None:
                    self._array = self.kept.array()
                elif type(self.link) is int:
                    self._array = self.kept.found(self.link)
                else:
                    self._array = kernels.take(self.link, self.kept.array(), None)[1]
            return self._array


class Places:
    """Where the rows of `new` are among those of `old` (None: all)."""

    __slots__ = ("old", "new")

    def __init__(self, old, new):
        self.old, self.new = old, new

    @property
    def size(self):
        return self.new.size

    def whole(self):
        return self.new.size == (self.new.n if self.old is None else self.old.size)

    def array(self):
        if self.old is None or self.old.size == self.old.n:
            return self.new.array()
        return np.flatnonzero(self.new.mask()[self.old.array()])


class Sort:
    """The stable sort of a frame by one column (a _Column)."""

    __slots__ = ("column", "cell", "ascending", "last", "frame", "_order", "__weakref__")

    def __init__(self, column, cell, ascending, last, frame):
        self.column, self.ascending, self.last = column, ascending, last  # last: where missing keys go
        self.cell = cell  # of the keys if they are a whole source column, else None
        self.frame = frame  # a lazy manager of the frame before the sort
        self._order = None
        memory.wait(self)

    @property
    def size(self):
        return self.frame.shape[1]

    def keys(self):
        values = self.column.make_1d().values
        return values if values.flags.c_contiguous else np.ascontiguousarray(values)

    def order(self):
        from pandas.core.sorting import nargsort

        with LOCK:
            if self._order is None:
                position = "last" if self.last else "first"
                order = nargsort(self.keys(), kind="stable", ascending=self.ascending, na_position=position)
                self._order = np.ascontiguousarray(order, dtype=np.int64)
            return self._order

    def first(self, k):
        """The first k of order(), found without sorting everything when codes
        or a sample tell which keys they can be."""
        from pandas.core.sorting import nargsort

        n = self.size
        if self._order is None and self.last and k * 32 <= n:
            codes = None
            if self.cell is not None:
                codes = packs.find("codes", self.cell.block, self.cell.place, packs.turn())
            keys = self.keys() if self.cell is None else self.cell.values
            found = kernels.first_rows(keys, codes, self.ascending, k)
            if found is not None:
                return found
            sample = keys[:: max(1, n // 8192)]
            if keys.dtype.kind == "f":
                sample = sample[sample == sample]
            share = (k / n * 1.5) + 8 / 8192  # generous: too few candidates cost a full sort
            at = int(share * len(sample)) + 4
            if at < len(sample):
                at = at if self.ascending else len(sample) - 1 - at
                bound = np.partition(sample, at)[at]
                found = kernels.within(keys, np.array(bound, dtype=keys.dtype), not self.ascending)
                if len(found) >= k:
                    order = nargsort(keys[found], kind="stable", ascending=self.ascending, na_position="last")
                    return found[order[:k]]
        return self.order()[:k]

    def reads(self, refs) -> bool:
        return self._order is None and (self.cell is None or self.cell.block.refs is refs)

    def finish(self) -> None:
        self.order()


def take_index(index, rows):
    """index.take(rows) for in-range int64 rows that the caller owns.

    A RangeIndex from 0 by 1 holds its positions: RangeIndex.take would check
    the bounds and copy rows before the same _shallow_copy.
    """
    from pandas import RangeIndex

    if type(index) is RangeIndex and index.start == 0 and index.step == 1 and len(rows):
        return index._shallow_copy(rows, name=index.name)
    return index.take(rows)


class PendingIndex:
    """The index at some rows of a frame (`index` None: a RangeIndex of as many),
    made when somebody asks for it."""

    __slots__ = ("rows", "source", "made")

    def __init__(self, rows, source=None):
        self.rows, self.source, self.made = rows, source, None

    def __len__(self):
        return self.rows.size if self.made is None else len(self.made)

    def get(self):
        with LOCK:
            if self.made is None:
                if self.source is None:
                    from pandas import RangeIndex

                    self.made = RangeIndex(self.rows.size)
                elif self.rows.whole():
                    self.made = made_index(self.source).view()
                else:
                    self.made = take_index(made_index(self.source), self.rows.array())
                self.rows = self.source = None
            return self.made

    def view(self):  # as an Index: its own object once made
        return self


def made_index(index):
    return index.get().view() if type(index) is PendingIndex else index


def index_at(index, old, new):
    """The index of a frame with the rows of `old`, filtered to those of `new`."""
    if type(index) is PendingIndex and index.made is None and index.source is not None:
        rows = index.rows
        if type(rows) is Rows and old is not None and rows.kept is old and rows.link is None and rows.sort is None:
            return PendingIndex(Rows(new), index.source)
    return PendingIndex(Places(old, new), index)


def is_default(index) -> bool:
    from pandas import RangeIndex

    if type(index) is PendingIndex:
        return index.source is None if index.made is None else is_default(index.made)
    return type(index) is RangeIndex and index.start == 0 and index.step == 1 and index.name is None
