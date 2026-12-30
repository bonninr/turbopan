"""Rows as Python objects: loops over a column, over rows, and a function for
each row.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas._libs.internals import BlockPlacement, BlockValuesRefs
from pandas.core import algorithms
from pandas.core.apply import FrameApply, FrameColumnApply
from pandas.core.dtypes.generic import ABCSeries
from pandas.core.internals.blocks import new_block
from pandas.core.internals.managers import SingleBlockManager

from . import text
from ._core import kernels
from .arrays import INT64
from .fast_strings import FastStringArray
from .groups import plain


def iterate(self):
    """iter() of a Series or an Index."""
    values = self._values
    if type(values) is np.ndarray and values.ndim == 1:
        return kernels.items(values)
    return kernels.items(values._ndarray) if type(values) is pd.arrays.StringArray else NotImplemented


def iterate_array(self):
    """iter() of an array of texts."""
    return kernels.items(self._ndarray) if type(self) is pd.arrays.StringArray and self.ndim == 1 else NotImplemented


def _items(series):
    """The items that itertuples gives for a column, as to_dict returns them."""
    from pandas.core.dtypes.cast import maybe_box_native

    values = series._values
    if type(values) is np.ndarray:
        if values.dtype.kind in "biuf":
            return values.tolist()
        made = values.tolist() if values.dtype == object else list(series)
    elif type(values) in (pd.arrays.StringArray, FastStringArray):
        return np.asarray(values, dtype=object).tolist()
    else:
        made = list(series)
    if values.dtype != object and not isinstance(values.dtype, pd.api.extensions.ExtensionDtype):
        return made
    return made if kernels.only_plain(made) else list(map(maybe_box_native, made))


def to_dict(df, orient="dict", *, into=dict, index=True):
    """DataFrame.to_dict("records")."""
    if type(orient) is not str or orient != "records" or into is not dict or index is not True:
        return NotImplemented
    if type(df) is not pd.DataFrame or not len(df.columns) or not df.columns.is_unique:
        return NotImplemented
    return kernels.make_records(df.columns.tolist(), [_items(df.iloc[:, k]) for k in range(len(df.columns))])


def grid(data, columns):
    """The values of a list of records, for the constructor of a frame."""
    if columns is not None or type(data) is not list:
        return NotImplemented
    found = kernels.record_grid(data, np.nan)
    return NotImplemented if found is None else (found[0].T, pd.Index(found[1]))


#: The functions of pandas that the ones below call.
original: dict = {}


def _keeps_objects(manager) -> bool:
    """Whether a row of a frame of several types stays a row of objects: one
    with a whole number or a bool in it does."""
    return any(block.dtype.kind in "iub" and type(block.values) is np.ndarray for block in manager.blocks)


def _rows(self):
    manager, columns = self._mgr, self.columns
    single = manager.is_single_block
    values = None
    if plain(self) and len(columns) and (single or _keeps_objects(manager)):
        values = self.values
    if type(values) is not np.ndarray or values.dtype.kind not in ("biuf" if single else "biufO"):
        yield from original["iterrows"](self)
        return
    make = place = None
    for name, row in zip(self.index, values, strict=True):
        if make is None:
            first = new_block(row, placement=BlockPlacement(slice(0, len(row))), ndim=1)
            make, place = type(first), first.mgr_locs
        block = make(row if single else row.copy(), placement=place, ndim=1)
        series = pd.Series._from_mgr(SingleBlockManager(block, columns), [columns])
        series._name = name
        if single:
            series._mgr.add_references(manager)
        yield name, series


def iterrows(self):
    """DataFrame.iterrows."""
    return _rows(self) if type(self) is pd.DataFrame else NotImplemented


def apply_rows(self):
    """FrameColumnApply.apply_series_generator: the function gets one Series,
    whose values change from row to row."""
    if type(self) is not FrameColumnApply or type(self.obj) is not pd.DataFrame or not len(self.obj):
        return NotImplemented
    series = self.obj._ixs(0, axis=0)
    if type(series) is not pd.Series or not isinstance(series.dtype, np.dtype):
        return NotImplemented
    values = self.values
    if type(values) is not np.ndarray or values.dtype.kind in "mM":
        return NotImplemented
    manager, function, args, kwargs = series._mgr, self.func, self.args, self.kwargs
    is_view = manager.blocks[0].refs.has_reference()
    state, results, seen = series.__dict__, {}, None
    for k, (row, name) in enumerate(zip(values, self.index, strict=True)):
        # the function may have put other values, blocks or labels in place
        state["_mgr"] = manager
        block = manager.blocks[0]
        if block is not seen:
            manager.set_values(row)
            seen = block
        else:
            block.values = row
        state["_name"] = name
        if not is_view:
            block.refs = BlockValuesRefs(block)
        found = function(series, *args, **kwargs)
        # a view of the row would change with it
        results[k] = found.copy(deep=False) if isinstance(found, ABCSeries) else found
    return results, self.result_index


def cast_result(self, values):
    """What a function or a dict made of a column of texts: numbers need no look
    at each of them."""
    if type(self) is pd.arrays.StringArray and type(values) is np.ndarray and values.dtype.char in "d?" + INT64 and len(values) and values.ndim == 1:
        return values
    return NotImplemented


def map_texts(self, mapper, na_action=None):
    """StringArray.map of a dict of texts."""
    if type(mapper) is not dict or not 0 < len(mapper) <= len(self) or na_action not in (None, "ignore"):
        return NotImplemented
    texts = text._texts(self)
    if texts is None or not all(type(key) is str for key in mapper):
        return NotImplemented
    values = pd.Series(mapper.values())._values
    if type(values) is not np.ndarray and not (type(values) is pd.arrays.StringArray and values.dtype == self.dtype):
        return NotImplemented
    keys = np.empty(len(mapper), dtype=object)
    keys[:] = list(mapper)
    found = kernels.match_string_keys(keys, texts)
    if found is None or not found[2] or found[0].tolist() != list(range(len(keys))):
        return NotImplemented
    places = found[1]
    if type(values) is np.ndarray and values.dtype.char not in ("d" if found[3] else "d?") + INT64:
        return NotImplemented
    return algorithms.take_nd(values, places)


def copy_block(self, *, deep):
    """Block.copy of large arrays."""
    values = self.values
    if deep is not True:
        return NotImplemented
    if type(values) is np.ndarray:
        made = kernels.copy_array(values) if values.nbytes >= LARGE and values.dtype.kind in "biufmMO" else None
    elif type(values) in (pd.arrays.StringArray, pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray) and values._ndarray.nbytes >= LARGE:
        made = kernels.copy_array(values._ndarray)
        made = None if made is None else values._from_backing_data(made)
    else:
        return NotImplemented
    return NotImplemented if made is None else type(self)(made, placement=self._mgr_locs, ndim=self.ndim, refs=None)


#: Bytes of an array from which on several threads copy it.
LARGE = 1 << 20


def patch(to):
    from pandas._config import config
    from pandas.core.base import IndexOpsMixin
    from pandas.core.internals import blocks, construction

    import pandas.core.methods.to_dict as records

    kernels.row_types(SingleBlockManager, config._global_config["future"])
    original["iterrows"] = pd.DataFrame.iterrows
    to.method("series_item", pd.Series, "__getitem__", kernels.step_item)
    to.method("iterate", IndexOpsMixin, "__iter__", iterate)
    to.method("iterate", pd.api.extensions.ExtensionArray, "__iter__", iterate_array)
    to.function("records", records, "to_dict", to_dict)
    to.function("records", construction, "_list_of_dict_to_arrays", grid)
    to.method("rows", pd.DataFrame, "iterrows", iterrows)
    to.method("rows", FrameApply, "apply_series_generator", apply_rows)
    owner = next(cls for cls in pd.arrays.StringArray.__mro__ if "_cast_pointwise_result" in cls.__dict__)
    to.method("map_result", owner, "_cast_pointwise_result", cast_result)
    to.method("map_texts", pd.api.extensions.ExtensionArray, "map", map_texts, (0,), text.LEAST)
    to.method("copy_large", blocks.Block, "copy", copy_block, (0,), LARGE >> 3)
