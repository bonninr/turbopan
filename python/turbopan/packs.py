"""Packed copies of columns, kept beside the memory they were made from.

A scan waits for memory, so it takes as long as its columns are wide. A column
that a second scan asks for gets a copy of 1 to 4 bytes per value: "codes" for
filters, "narrow" for the values (in fewer bits still where the copy would
not fit in the last cache). The key column of a merge gets a "lookup"
from keys to rows at once, and the columns read through it a copy in the order
of its keys.

A copy must not outlive a write to its column. It is made only where pandas
blocks are all that can reach the memory (memory.safe), and a guard among the
references of the blocks makes pandas write to a copy of the column.
`forget` spares pandas that: the packed copies go, and it writes in place.
"""
from __future__ import annotations

import itertools
import os
import weakref

import numpy as np
from pandas._libs.internals import BlockPlacement

from . import memory
from ._core import kernels

ENABLED = os.environ.get("TURBOPAN_PACKS", "1") != "0"

_turns = itertools.count()
_memories: dict = {}  # id of the array that owns the memory -> _Memory


def turn() -> int:
    """A number for one scan: what it asks for twice counts once."""
    return next(_turns)


class _Memory:
    __slots__ = ("owner", "columns", "guard")

    def __init__(self, owner):
        key = id(owner)
        self.owner = weakref.ref(owner, lambda _: _memories.pop(key, None))
        self.columns = {}  # (address, length) -> _Copies
        self.guard = None


class _Copies:
    __slots__ = ("made", "asked")

    def __init__(self):
        self.made = {}  # kind -> the copy, or None if the column has no such form
        self.asked = {}  # kind -> the scan that asked first


def _narrow(values, copies):
    codes = copies.made.get("codes")
    found = kernels.narrow_of_codes(codes) if codes is not None else None
    return kernels.make_narrow(values) if found is None else found


_MAKERS = {
    "codes": lambda values, copies: kernels.make_codes(values),
    "narrow": _narrow,
    "lookup": lambda values, copies: kernels.make_lookup(values),
}


def _guard(block):
    """A block without values that counts as a reference to the same memory."""
    return type(block)(np.empty((1, 0)), placement=BlockPlacement(slice(0, 1)), ndim=2, refs=block.refs)


def _copies_of(block, place):
    owner, address, n = kernels.column_key(block.values, place)
    held = _memories.get(owner)
    if held is None:
        held = _memories[owner] = _Memory(kernels.memory_owner(block.values))
    copies = held.columns.get((address, n))
    if copies is None:
        copies = held.columns[address, n] = _Copies()
    return held, copies


def find(kind, block, place, scan, safe=None):
    """The copy of a column (row `place` of a block), or None. Made when a
    second scan asks for it, or at once if `scan` is None. `safe`: what
    memory.safe said, if asked before."""
    if not ENABLED:
        return None
    held, copies = _copies_of(block, place)
    if kind in copies.made:
        return copies.made[kind]
    if scan is not None and copies.asked.setdefault(kind, scan) == scan:
        return None
    if not (memory.safe(block) if safe is None else safe):
        return None
    values = block.values if block.values.ndim == 1 else block.values[place]
    made = copies.made[kind] = _MAKERS[kind](values, copies)
    if made is not None and held.guard is None:
        held.guard = _guard(block)
    return made


def by_key(block, place, lookup, reads, safe):
    """The column in the order of the keys of a lookup, for a scan that reads
    it about `reads` times; or None. It is made at once: the scan gains more
    than that costs, if it reads as many rows as there are keys."""
    if not ENABLED:
        return None
    held, copies = _copies_of(block, place)
    keys, made = copies.made.get("by_key", (None, None))  # of one lookup at a time
    if keys is lookup:
        return made
    if reads < lookup.span or not safe:
        return None
    values = block.values if block.values.ndim == 1 else block.values[place]
    made = kernels.make_by_key(values, lookup)
    copies.made["by_key"] = lookup, made
    if made is not None and held.guard is None:
        held.guard = _guard(block)
    return made


def peek(kind, block, place):
    """The copy if there is one already."""
    if not _memories:
        return None
    owner, address, n = kernels.column_key(block.values, place)
    held = _memories.get(owner)
    copies = held.columns.get((address, n)) if held is not None else None
    return copies.made.get(kind) if copies is not None else None


def forget(block) -> None:
    """Drops the copies of a block's memory, which is about to change."""
    if _memories and type(block.values) is np.ndarray:
        _memories.pop(id(kernels.memory_owner(block.values)), None)


def any_made() -> bool:
    return bool(_memories)


def clear() -> None:
    _memories.clear()
