"""Puts the small steps of pandas written in C (small_steps.h) in place."""
from __future__ import annotations

import pandas as pd
from pandas._libs.internals import BlockPlacement, BlockValuesRefs
from pandas.core.dtypes import generic
from pandas.core.flags import Flags
from pandas.core.generic import NDFrame
from pandas.core.internals.blocks import ExtensionBlock, NumpyBlock
from pandas.core.internals.managers import BlockManager, SingleBlockManager

from . import frames
from ._core import kernels


def _kinds(meta):
    """The kinds that the class of an ABC of pandas looks for, or None."""
    check = meta.__dict__["__instancecheck__"].__func__.__closure__[0].cell_contents
    cells = dict(zip(check.__code__.co_freevars, (x.cell_contents for x in check.__closure__)))
    return frozenset(cells["comp"]) if cells.get("attr") == "_typ" else None


def patch(to) -> None:
    kernels.small_step_types([pd.Series, pd.DataFrame, Flags, BlockValuesRefs, pd.Index, pd.RangeIndex])
    for name, abc in vars(generic).items():
        if name.startswith("ABC") and isinstance(abc, type):
            kinds = _kinds(type(abc))
            if kinds:
                to.set(type(abc), "__instancecheck__", kernels.kind_check(kinds))
    kinds = [BlockManager, SingleBlockManager, NumpyBlock, ExtensionBlock, BlockPlacement]
    kernels.column_types(kinds, frames.places, frames.item)
    to.method("columns", pd.DataFrame, "__getitem__", kernels.step_column)
    to.method("steps", NDFrame, "__init__", kernels.step_init)
    to.method("steps", NDFrame, "__finalize__", kernels.step_finalize)
    to.classmethod("steps", NDFrame, "_from_mgr", kernels.step_from_mgr)
    to.method("steps", pd.Series, "_constructor_from_mgr", kernels.step_series)
    to.method("steps", pd.DataFrame, "_constructor_from_mgr", kernels.step_frame)
    to.method("steps", pd.DataFrame, "_constructor_sliced_from_mgr", kernels.step_series)
    to.classmethod("steps", pd.Index, "_simple_new", kernels.step_index)
    to.classmethod("steps", pd.RangeIndex, "_simple_new", kernels.step_range)
    to.method("steps", pd.Index, "_view", kernels.step_own_view)
    to.method("steps", pd.RangeIndex, "_view", kernels.step_own_view)
    to.method("steps", pd.Index, "view", kernels.step_view)
