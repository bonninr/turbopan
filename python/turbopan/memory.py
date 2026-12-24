"""Which memory a result may wait on.

A pending result reads its columns later than pandas would have. The values are
the same only if nobody changes the columns in between:

- pandas looks at the references in a block's `refs` before it writes. A
  pending result holds blocks there, so pandas writes to a copy.
- A program that holds an array on the same memory can write to it at any time.
  `safe` tells that there is none; where there may be one, work is done at once.
- pandas can hand such an array out later (Series.to_numpy). `given` first
  finishes what still waits on that memory, and forgets the packed copies of
  its columns (packs.py).
"""
from __future__ import annotations

import threading
import weakref

from . import packs
from ._core import kernels

_local = threading.local()
_waiting = weakref.WeakSet()  # pending results that read source memory themselves


def safe(block) -> bool:
    trusted = getattr(_local, "trusted", None)
    return (trusted is not None and id(block.refs) in trusted) or kernels.only_in_blocks(block)


class trusting:
    """Within it, blocks count as safe that were so when it began: pandas itself
    holds arrays on them while it sorts or merges."""

    def __init__(self, blocks):
        found = {id(b.refs): b for b in blocks}
        self.refs = {key: b.refs for key, b in found.items() if kernels.only_in_blocks(b)}

    def __enter__(self):
        self.before = getattr(_local, "trusted", None)
        _local.trusted = {**(self.before or {}), **self.refs}

    def __exit__(self, *_):
        _local.trusted = self.before


def wait(result) -> None:
    """Notes a pending result, which has reads(refs) and finish()."""
    _waiting.add(result)


def given(obj) -> None:
    """The caller got an array that may be on the memory of a Series or
    DataFrame, and may write to it."""
    if not _waiting and not packs.any_made():
        return
    manager = obj._mgr
    if obj.ndim == 2 and not manager.is_single_block:
        return  # put together from several blocks: a copy
    for block in manager.blocks:
        packs.forget(block)
        for result in list(_waiting):
            if result.reads(block.refs):
                result.finish()


def finish_all() -> None:
    for result in list(_waiting):
        result.finish()
    packs.clear()
