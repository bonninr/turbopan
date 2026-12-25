"""Makes Series, DataFrame and Index objects of arrays that are ready for them,
without the checks of the public constructors. The arrays belong to the result."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
from pandas._libs.internals import BlockPlacement
from pandas.core.internals.blocks import ensure_block_shape, new_block, new_block_2d
from pandas.core.internals.managers import BlockManager, SingleBlockManager


def index_of(values, name=None):
    """An Index of int64, float64 or text values."""
    return pd.Index._simple_new(values, name)


@functools.lru_cache(256)
def _names(names):
    return pd.Index(list(names))


def index_of_names(names):
    """An Index of strings; equal ones share their hash table."""
    return _names(tuple(names))._view()


def series_of(values, index, name=None):
    """A Series of a row of numpy values."""
    block = new_block(values, placement=BlockPlacement(slice(0, len(values))), ndim=1)
    result = pd.Series._from_mgr(SingleBlockManager(block, index), [index])
    result._name = name
    return result


def frame_of(block, index, columns):
    """A DataFrame of one (columns, rows) block of numpy values."""
    made = new_block_2d(block, placement=BlockPlacement(slice(0, len(block))))
    axes = [columns, index]
    return pd.DataFrame._from_mgr(BlockManager((made,), axes, verify_integrity=False), axes)


def frame_of_columns(arrays, index, columns):
    """A DataFrame of an array for each column."""
    places, blocks = {}, []
    for k, array in enumerate(arrays):
        if type(array) is np.ndarray:
            places.setdefault(array.dtype, []).append(k)
        else:
            blocks.append(new_block_2d(ensure_block_shape(array, ndim=2), placement=BlockPlacement(slice(k, k + 1))))
    blocks += [
        new_block_2d(np.stack([arrays[k] for k in at]), placement=BlockPlacement(np.array(at, dtype=np.intp)))
        for at in places.values()
    ]
    axes = [columns, index]
    return pd.DataFrame._from_mgr(BlockManager(tuple(blocks), axes, verify_integrity=False), axes)


def frame_of_arrays(arrays, index, columns):
    """A DataFrame with every column in a block of its own, as pandas makes it
    of a dict of columns that it does not copy."""
    blocks = [
        new_block_2d(x[np.newaxis] if type(x) is np.ndarray else x, placement=BlockPlacement(slice(k, k + 1)))
        for k, x in enumerate(arrays)
    ]
    axes = [columns, index]
    return pd.DataFrame._from_mgr(BlockManager(tuple(blocks), axes, verify_integrity=False), axes)


def frame_like(manager, blocks, axes):
    """A DataFrame whose columns lie in blocks as those of `manager` do."""
    made = [new_block_2d(values, placement=block.mgr_locs) for block, values in zip(manager.blocks, blocks)]
    return pd.DataFrame._from_mgr(BlockManager(tuple(made), axes, verify_integrity=False), axes)
