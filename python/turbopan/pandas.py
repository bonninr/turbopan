"""Accelerates pandas in place.

    import turbopan.pandas as tp
    tp.install()            # every pandas object keeps working as before

``install`` replaces a handful of pandas internals with native kernels.
Objects stay real pandas objects, and any call a kernel does not cover
(dtype, layout, options, small input) runs the original pandas code.

Two results may differ from stock pandas in ways pandas leaves open: the
order of ties under the default unstable sort (here it is always stable) and
the last bits of floating-point sums (a different summation order).

``install`` also makes numpy keep freed blocks of 256 KiB and more (up to
256 MiB in all) for reuse, which spares the page faults of fresh memory;
``TURBOPAN_ALLOCATOR=0`` turns that off.

``stats()`` reports, per operation, how many calls ran natively and how many
went to pandas; ``uninstall()`` restores pandas.
"""
from __future__ import annotations

import functools
import inspect
import operator
import os
import sys
import threading
import types
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pandas._config import using_string_dtype
from pandas._libs.lib import no_default
from pandas._libs.window import aggregations
from pandas.api.types import is_integer
from pandas.core.indexers.objects import BaseIndexer
from pandas.core.internals.managers import BlockManager
from pandas.core.window.ewm import ExponentialMovingWindow
from pandas.core.window.expanding import Expanding
from pandas.core.window.rolling import Rolling

from ._core import kernels
from . import applied, arith, build, dates, direct, fast_frames, fast_numbers, frames, groups, labels, memory, packs, steps, tables, text, totals
from .arrays import ANY, MIN_ELEMENTS, NAT
from .arrays import box_like as _box_like
from .arrays import factorize_objects as _factorize_objects
from .arrays import hashable as _hashable
from .arrays import is_nan as _is_nan
from .arrays import is_plain as _is_plain
from .arrays import key_array as _key_array
from .arrays import objects as _objects
from .fast_numbers import beside, filter_rows, gather, pick_rows, take_index, whole_pieces
from .fast_strings import FastStringArray

kernels.set_na(pd.NA)

__all__ = ["install", "uninstall", "installed", "stats", "reset_stats", "MIN_ELEMENTS"]

#: Pandas releases whose internals this module was written against.
SUPPORTED = ("3.1.",)

_undo: list = []
_undo_fast: list = []  # what install(fast=True) patches on top
_FAST = False  # columns of long tables are made when they are read
_FLAT = False  # install(fast=True): text columns from read_csv stay flat
_gates: list = []  # (name, gate) of every patched function
_original: dict = {}  # patched name -> the pandas function
_plain_gates = 0  # how many of them are there without fast=True


def installed() -> bool:
    return bool(_undo)


def stats() -> dict[str, dict[str, int]]:
    found: dict[str, dict[str, int]] = {}
    for name, gate in _gates:
        counts = found.setdefault(name, {"native": 0, "pandas": 0})
        counts["native"] += gate.taken
        counts["pandas"] += gate.left
    return found


def reset_stats() -> None:
    for _, gate in _gates:
        gate.taken = gate.left = 0


# ---------------------------------------------------------------------------
# Patching
# ---------------------------------------------------------------------------
def _accelerate(name, native, original, sized=(), least=None):
    """Runs native, then original if native returned NotImplemented.

    `sized`: which arguments tell how large a call is, as places or as the name
    of a keyword. Calls below `least` elements go straight to the original."""
    places, word = ([], sized) if type(sized) is str else (list(sized), None)
    gate = kernels.gate(native, original, places, word, MIN_ELEMENTS if least is None else least)
    for attr in ("__name__", "__qualname__", "__doc__", "__module__"):
        setattr(gate, attr, getattr(original, attr, None))
    # pandas asks for the signature of methods it finds by name. The original may be a gate itself.
    said = _signature(original) if isinstance(original, types.FunctionType) else getattr(original, "__signature__", None)
    if said is not None:
        gate.__signature__ = said
    gate.__wrapped__ = original
    _original[name] = original
    _gates.append((name, gate))
    return gate


_signature = functools.lru_cache(None)(inspect.signature)


def _rebind(changes) -> None:
    """Replaces functions in every pandas module that imported them by name.
    `changes`: pairs of the old one and the new one."""
    found = {id(old): new for old, new in changes}
    for modname, module in list(sys.modules.items()):
        if module is None or not (modname == "pandas" or modname.startswith("pandas.")):
            continue
        for attr, value in list(vars(module).items()):
            if id(value) in found:
                setattr(module, attr, found[id(value)])


class _Patches:
    """Puts functions in the place of pandas' own and notes how to undo it."""

    def __init__(self, undo):
        self.undo = undo
        self.functions = {}  # function -> its gate, not yet in place

    def function(self, name, module, attr, native, sized=(), least=None):
        original = getattr(module, attr)
        # a second native for a function stands before the first one
        self.functions[original] = _accelerate(name, native, self.functions.get(original, original), sized, least)

    def set(self, cls, attr, value):
        original = cls.__dict__[attr]
        setattr(cls, attr, value)
        self.undo.append(lambda: setattr(cls, attr, original))

    def method(self, name, cls, attr, native, sized=(), least=None):
        self.set(cls, attr, _accelerate(name, native, cls.__dict__[attr], sized, least))

    def classmethod(self, name, cls, attr, native, sized=(), least=None):
        self.set(cls, attr, classmethod(_accelerate(name, native, cls.__dict__[attr].__func__, sized, least)))

    def property(self, name, cls, attr, native, sized=(), least=None):
        self.set(cls, attr, property(_accelerate(name, native, cls.__dict__[attr].fget, sized, least)))

    def cached(self, name, cls, attr, native, sized=(), least=None):
        """Like method, for a pandas cache_readonly property."""
        from pandas.util._decorators import cache_readonly

        self.set(cls, attr, cache_readonly(_accelerate(name, native, cls.__dict__[attr].fget, sized, least)))

    def finish(self):
        """Puts the gates of all functions in place, in one pass over the modules of pandas."""
        changes, self.functions = list(self.functions.items()), {}
        self.undo.append(lambda: _rebind([(gate, original) for original, gate in changes]))
        _rebind(changes)


def install(strict: bool = False, fast: bool = False, defer: bool = True) -> bool:
    """Accelerates pandas; returns whether acceleration is active.

    On a pandas release this module does not know, nothing is patched
    (``strict=True`` raises instead). A filter, take, sort or merge of a long
    table makes the columns of its result one by one, as they are used, and
    chains of float arithmetic run in one pass (fast_numbers), with the same
    values and dtypes; ``defer=False`` or TURBOPAN_DEFER=0 in the environment
    makes everything at once. ``fast=True``
    also keeps text columns that read_csv makes in flat buffers until their
    texts are read (fast_strings.FastStringArray).
    """
    if not _undo:
        if not pd.__version__.startswith(SUPPORTED):
            if strict:
                raise RuntimeError(f"unsupported pandas version {pd.__version__}")
            return False
        _gates.clear()
        try:
            patches = _Patches(_undo)
            _patch(patches)
            patches.finish()
            _install_allocator()
        except BaseException:
            uninstall()
            raise
    try:
        _set_fast(bool(fast or defer and os.environ.get("TURBOPAN_DEFER") != "0"), bool(fast))
    except BaseException:
        uninstall()
        raise
    return True


def _set_fast(fast, flat=False) -> None:
    global _FAST, _FLAT, _plain_gates
    if fast and not _undo_fast:
        _plain_gates = len(_gates)
        patches = _Patches(_undo_fast)
        _patch_fast(patches)
        patches.finish()
    elif not fast and _undo_fast:
        memory.finish_all()
        while _undo_fast:
            _undo_fast.pop()()
        del _gates[_plain_gates:]
    _FAST, _FLAT = fast, flat
    for _, gate in _gates:  # pending frames answer calls of every size
        gate.least = -abs(gate.least) if _FLAT else abs(gate.least)


def _patch(to) -> None:
    from pandas._libs import algos, lib
    from pandas._libs.internals import Block as BlockBase
    from pandas._libs.tslibs import fields, vectorized
    from pandas._libs.window import aggregations
    from pandas.core import algorithms, indexing, nanops, sorting
    from pandas.core.apply import Apply
    from pandas.core.array_algos import quantile, take, transforms
    from pandas.core.arrays.datetimelike import DatetimeLikeArrayMixin, TimelikeOps
    from pandas.core.arrays import period, timedeltas
    from pandas.core.arrays.string_ import BaseStringArray
    from pandas.core.computation import expressions
    from pandas.core.dtypes import astype, missing
    from pandas.core.generic import NDFrame
    from pandas.core.groupby import generic, grouper, ops
    from pandas.core.groupby.groupby import GroupBy
    from pandas.core.groupby.indexing import GroupByIndexingMixin
    from pandas.core.indexers.objects import FixedWindowIndexer
    from pandas.core.indexes import accessors
    from pandas.core.internals import blocks, managers
    from pandas.core import resample
    from pandas.core.reshape import concat, encoding, melt, merge, pivot, tile
    from pandas.core.strings.accessor import StringMethods
    from pandas.core.strings.object_array import ObjectStringArrayMixin
    from pandas.core.tools import datetimes
    from pandas.core.window import rolling
    from pandas.io.parsers import readers

    kernels.gate_routes(
        [(pd.Series, "_mgr"), (pd.DataFrame, "_mgr"), (managers.SingleBlockManager, "blocks"), (managers.BlockManager, "blocks")]
        + [(cls, "values") for cls in vars(blocks).values() if isinstance(cls, type) and issubclass(cls, BlockBase)]
        + [(getattr(pd.arrays, name), "_ndarray") for name in ("StringArray", "DatetimeArray", "TimedeltaArray", "PeriodArray")]
        + [(cls, "_data") for cls in (pd.Index, pd.DatetimeIndex, pd.TimedeltaIndex)]
        + [(cls, "_parent") for cls in vars(accessors).values() if isinstance(cls, type) and issubclass(cls, accessors.Properties)]
        + [(StringMethods, "_orig"), (rolling.Rolling, "obj"), (ops.BaseGrouper, "ids"), (ops.BinGrouper, "ids")]
        + [(generic.SeriesGroupBy, "obj"), (generic.DataFrameGroupBy, "obj")]
    )
    steps.patch(to)
    first = (0,)
    to.function("sort", sorting, "nargsort", _nargsort, first)
    to.function("sort_multi", sorting, "lexsort_indexer", _lexsort_indexer)
    to.function("factorize", algorithms, "factorize", _factorize, first)
    to.function("group_keys", grouper, "_factorize_monotonic", _factorize_group_keys, first)
    to.function("factorize_array", algorithms, "factorize_array", _factorize_array, first)
    to.function("unique", algorithms, "unique_with_mask", _unique_with_mask, first, 1 << 17)
    to.function("value_counts", algorithms, "value_counts_arraylike", _value_counts, first)
    to.function("value_counts", algorithms, "value_counts_internal", _value_counts_sorted, first)
    to.function("join", merge, "get_join_indexers_non_unique", _join_indexers, (0, 1))
    to.function("take", take, "_take_nd_ndarray", _take_nd, (0, 1))
    to.method("take", managers.BaseBlockManager, "take", _manager_take, (1,))
    to.method("take", managers.BaseBlockManager, "reindex_indexer", _manager_reindex, (2,))
    to.function("elementwise", expressions, "_evaluate", _evaluate, (2, 3))
    to.function("where", expressions, "_where", _where, first)
    to.function("shift", transforms, "shift", _shift, first)
    to.method("shift_view", blocks.Block, "shift", _block_shift, first, 1 << 15)
    to.method("isna", DatetimeLikeArrayMixin, "isna", _datetimelike_isna, first)
    to.property("isna", DatetimeLikeArrayMixin, "_hasna", _datetimelike_hasna, first)
    to.method("fillna", blocks.Block, "fillna", _block_fillna, first)
    to.method("block_where", blocks.Block, "where", _block_where, first, ANY)
    to.method("series_where", NDFrame, "_where", _series_where)
    to.function("sum", nanops, "nansum", _nansum, first)
    to.function("mean", nanops, "nanmean", _nanmean, first)
    to.function("min", nanops, "nanmin", _nanmin, first)
    to.function("max", nanops, "nanmax", _nanmax, first)
    to.function("join_keys", merge, "_factorize_keys", _factorize_keys, (0, 1))
    to.method("merge_reindex", merge._MergeOperation, "_reindex_and_concat", _merge_reindex, (2, 3))
    to.method("merge_keys", merge._MergeOperation, "_maybe_add_join_keys", _merge_add_keys, (2, 3))
    to.function("read_csv", readers, "_read_csv_parallel", _read_csv)
    to.function("read_csv_small", readers, "_can_parallelize_csv", _csv_small)
    to.function("isin", algorithms, "isin", _isin, first, ANY)
    to.function("isna", missing, "_isna_array", _isna_array, first)
    to.function("duplicated", algorithms, "duplicated", labels.duplicated, first)
    to.method("duplicated", pd.DataFrame, "duplicated", labels.frame_duplicated, first, ANY)
    to.function("rank", algorithms, "rank", _rank, first, ANY)
    to.method("rank", NDFrame, "rank", _series_rank, first, ANY)
    to.function("median", nanops, "nanmedian", _nanmedian, first)
    to.function("quantile", quantile, "_nanquantile", _nanquantile, first)
    to.function("text_dates", datetimes, "_maybe_cache", dates.maybe_cache, first, dates.LEAST)
    to.function("text_dates", datetimes, "array_strptime", dates.array_strptime, first, dates.LEAST)
    to.method("date_texts", pd.arrays.DatetimeArray, "_format_native_types", dates.format_dates, first, dates.LEAST)
    to.function("searchsorted", algorithms, "searchsorted", _searchsorted, (1,))
    to.function("accumulate", nanops, "na_accum_func", _na_accum_func, first)
    to.function("diff", algorithms, "diff", _diff, first)
    to.method("round_times", TimelikeOps, "_round", _round_times, first, ANY)
    to.function("float_to_int", astype, "astype_float_to_int_nansafe", _float_to_int, first, ANY)
    to.function("var", nanops, "nanvar", _nanvar, first)
    to.function("std", nanops, "nanstd", _nanstd, first)
    to.function("corr", algos, "nancorr", _nancorr)
    to.function("date_field", fields, "get_date_field", _date_field, first, dates.LEAST)
    to.method("date_column", accessors.Properties, "_delegate_property_get", _date_column, first)
    to.function("to_period", vectorized, "dt64arr_to_periodarr", _to_period, first)
    to.function("range_indexer", lib, "is_range_indexer", _is_range_indexer, first)
    for how in ("sum", "mean", "var", "min", "max"):
        to.function(f"rolling_{how}", aggregations, f"roll_{how}", _roll(how), first)
    to.method("rolling", rolling.BaseWindow, "_apply", _rolling_apply)
    for how in ("corr", "cov"):
        to.function(f"rolling_{how}", aggregations, f"roll_{how}", _window_parts(f"rolling_{how}"), first)
    to.function("date_steps", pd.core.arrays.datetimes, "_generate_range", dates.generate_range)
    to.method("time_bins", resample.TimeGrouper, "_get_time_bins", dates.time_bins)
    to.method("window_bounds", FixedWindowIndexer, "get_window_bounds", _window_bounds, "num_values")
    to.method("str_isna", pd.arrays.StringArray, "isna", _str_isna, first, text.LEAST)
    to.method("value_counts", pd.arrays.StringArray, "value_counts", _str_value_counts, first)
    to.method("str_compare", pd.arrays.StringArray, "_cmp_method", _str_compare, first, text.LEAST)
    to.method("str_map", BaseStringArray, "_str_map", _str_map, first)
    to.method("str_len", ObjectStringArrayMixin, "_str_len", _str_len, first, text.LEAST)
    to.method("str_len", StringMethods, "len", _accessor_len, first, text.LEAST)
    to.method("str_result", StringMethods, "_wrap_result", _accessor_result)
    text.original["_str_contains"] = ObjectStringArrayMixin._str_contains
    to.method("str_contains", ObjectStringArrayMixin, "_str_contains", _str_contains, first, text.LEAST)
    for attr, native in text.natives.items():
        text.original[attr] = getattr(ObjectStringArrayMixin, attr)
        to.method(attr[1:], ObjectStringArrayMixin, attr, native, first, text.LEAST)
    for attr, native in (("extract", text.extract), ("split", text.split)):
        text.original[attr] = getattr(StringMethods, attr)
        to.method(f"str_{attr}", StringMethods, attr, native, first, text.LEAST)
    to.method("str_startswith", ObjectStringArrayMixin, "_str_startswith", _str_affix(1), first, text.LEAST)
    to.method("str_endswith", ObjectStringArrayMixin, "_str_endswith", _str_affix(2), first, text.LEAST)
    to.method("ufunc", NDFrame, "__array_ufunc__", _array_ufunc)
    to.method("groupby", ops.WrappedCythonOp, "_call_cython_op", _group_op, (1,))
    to.cached("dropped_na", ops.BaseGrouper, "has_dropped_na", _has_dropped_na, first)
    to.function("group_index", sorting, "get_group_index", labels.group_index, first)
    to.function("group_index", sorting, "compress_group_index", labels.compress_group_index, first)
    to.function("split_index", sorting, "_decons_group_index", labels.split_index, first)
    to.function("group_sorter", sorting, "get_group_index_sorter", labels.group_sorter, first)
    to.method("cumcount", GroupBy, "_cumcount_array", labels.cumcount, first, ANY)
    to.method("group_ends", GroupByIndexingMixin, "_make_mask_from_positional_indexer", labels.group_ends, first, ANY)
    to.method("group_nunique", generic.SeriesGroupBy, "nunique", labels.group_nunique, first, ANY)
    to.method("group_size", ops.BaseGrouper, "size", _group_size, first)
    to.method("group_count", GroupBy, "count", _group_count, first)
    to.method("filter", managers.SingleBlockManager, "get_rows_with_mask", _rows_with_mask, (1,), ANY)
    to.method("sort_series", pd.Series, "sort_values", _series_sort_values, first)
    to.method("filter_frame", pd.DataFrame, "_getitem_bool_array", _frame_rows_with_mask, first, ANY)
    to.method("loc_mask", indexing._LocationIndexer, "_getbool_axis", _loc_mask, (1,), ANY)
    to.method("copy", NDFrame, "copy", _copy, first)
    to.method("dropna", pd.DataFrame, "dropna", _dropna, first, ANY)
    to.function("get_grouper", grouper, "get_grouper", groups.get_grouper)
    to.cached("group_codes", grouper.Grouping, "_codes_and_uniques", groups.codes_and_uniques)
    to.cached("group_ids", ops.BaseGrouper, "result_index_and_ids", groups.index_and_ids)
    to.cached("group_ids", ops.BinGrouper, "result_index_and_ids", groups.bin_index_and_ids)
    to.method("group_values", GroupBy, "_cython_agg_general", groups.aggregate)
    to.cached("group_runs", ops.BaseGrouper, "is_monotonic", groups.is_monotonic)
    to.method("group_shift", GroupBy, "shift", groups.shift)
    to.method("group_cumsum", generic.SeriesGroupBy, "_cython_transform", groups.cython_transform)
    to.method("named_method", Apply, "apply_str", groups.apply_str)
    to.method("group_counts", GroupBy, "size", groups.size)
    to.method("group_counts", GroupBy, "count", groups.count)
    to.method("group_several", generic.SeriesGroupBy, "_aggregate_multiple_funcs", groups.aggregate_several)
    to.method("group_columns", generic.DataFrameGroupBy, "aggregate", groups.aggregate_columns)
    to.set(generic.DataFrameGroupBy, "agg", generic.DataFrameGroupBy.__dict__["aggregate"])  # two names of one method
    to.method("reduce_frame", pd.DataFrame, "_reduce", totals.reduce_frame)
    to.method("isna_frame", pd.DataFrame, "isna", totals.isna_frame)
    to.function("sum_small", nanops, "nansum", totals.total)
    to.function("mean_small", nanops, "nanmean", totals.mean)
    to.function("min_small", nanops, "nanmin", totals.least)
    to.function("max_small", nanops, "nanmax", totals.most)
    to.function("var_small", nanops, "nanvar", totals.variance)
    to.function("std_small", nanops, "nanstd", totals.deviation)
    to.function("median_small", nanops, "nanmedian", totals.median)
    to.method("fillna_small", managers.BaseBlockManager, "fillna", totals.fillna)
    to.method("arithmetic", pd.Series, "_arith_method", arith.series_arithmetic)
    to.method("arithmetic", pd.DataFrame, "_arith_method", arith.frame_arithmetic)
    to.method("shift_small", NDFrame, "shift", arith.shift)
    to.method("shift_small", pd.DataFrame, "shift", arith.shift)
    to.method("astype_small", NDFrame, "astype", arith.astype)
    to.method("accumulate_small", NDFrame, "_accum_func", arith.accumulate)
    to.method("compare", pd.Series, "_cmp_method", arith.series_compare)
    to.method("compare", pd.DataFrame, "_cmp_method", arith.frame_compare)
    to.method("logic", pd.Series, "_logical_method", arith.series_logic)
    to.method("describe", NDFrame, "describe", direct.describe)
    to.function("pivot_table", pivot, "pivot_table", direct.pivot_table)
    to.function("crosstab", pivot, "crosstab", direct.crosstab)
    to.function("cut", tile, "_bins_to_cuts", direct.bins_to_cuts)
    to.function("get_dummies", encoding, "get_dummies", direct.get_dummies)
    to.method("transform_each", generic.SeriesGroupBy, "_transform_general", applied.transform_general)
    to.method("mode", pd.Series, "mode", direct.mode)
    to.function("melt", melt, "melt", tables.melt)
    to.method("dot", pd.DataFrame, "dot", tables.dot)
    to.function("period_field", period, "get_period_field_arr", dates.period_field, (1,), dates.LEAST)
    to.function("timedelta_days", timedeltas, "get_timedelta_days", dates.timedelta_days, first, dates.LEAST)
    to.method("date_difference", DatetimeLikeArrayMixin, "_sub_datetimelike", dates.difference, first, dates.LEAST)
    to.property("date_objects", pd.arrays.DatetimeArray, "date", dates.date_objects, first, dates.LEAST)
    to.function("date_names", fields, "get_date_name_field", dates.names_of_dates, first, dates.LEAST)
    to.function("rolling_median", aggregations, "roll_median_c", _roll_median, first, dates.LEAST)
    for attr in ("sort_values", "set_index", "rename", "nlargest", "nsmallest", "query"):
        to.method(f"frame_{attr}", pd.DataFrame, attr, getattr(frames, attr))
    to.method("copy_text", blocks.Block, "copy", _copy_block)
    to.method("frame_drop", pd.DataFrame, "drop", frames.drop)
    to.method("frame_insert", pd.DataFrame, "_set_item", frames.set_item)
    to.method("frame_head", NDFrame, "head", frames.head)
    to.method("loc_column", indexing._LocationIndexer, "__getitem__", frames.loc_column)
    to.function("frame_concat", concat, "concat", frames.concat)
    to.function("frame_merge", merge, "merge", frames.merge)
    to.method("series_nlargest", pd.Series, "nlargest", frames.series_nlargest)
    to.method("series_nlargest", pd.Series, "nsmallest", frames.series_nsmallest)
    to.method("series_quantile", pd.Series, "quantile", frames.quantile)
    to.method("series_unstack", pd.Series, "unstack", frames.unstack)
    to.function("value_counts_direct", algorithms, "value_counts_internal", direct.value_counts)


def _patch_fast(to) -> None:
    """What only pending columns need: it costs every call a little."""
    from pandas.core.generic import NDFrame
    from pandas.core.internals import managers
    from pandas.core.internals.blocks import Block
    from pandas.core.reshape import merge

    to.function("join_fast", merge, "get_join_indexers", _fast_join_indexers)
    for name, cls, attr, native in (
        ("lazy_arithmetic", pd.Series, "_arith_method", _series_arith),
        ("lazy_compare", pd.Series, "_cmp_method", _series_compare),
        ("lazy_logic", pd.Series, "_logical_method", _series_logic),
        ("lazy_reduce", pd.Series, "_reduce", fast_frames.series_reduce),
        ("lazy_reduce", pd.DataFrame, "_reduce", fast_frames.frame_reduce),
        ("lazy_access", pd.DataFrame, "__len__", fast_frames.frame_len),
        ("lazy_access", pd.DataFrame, "_ixs", fast_frames.frame_column),
        ("lazy_access", NDFrame, "head", fast_frames.frame_head),
        ("lazy_access", NDFrame, "take", fast_frames.frame_take),
        ("lazy_access", NDFrame, "copy", fast_frames.copy),
        ("lazy_insert", pd.DataFrame, "_set_item", fast_frames.set_item),
        ("lazy_sort", pd.DataFrame, "sort_values", fast_frames.sort_values),
        ("lazy_groupby", pd.DataFrame, "groupby", fast_frames.frame_groupby),
        ("lazy_logic", NDFrame, "__invert__", fast_frames.invert),
    ):
        to.method(name, cls, attr, native)
    to.set(pd.DataFrame, "columns", fast_frames.Axis(pd.DataFrame.__dict__["columns"]))
    to.method("trust", pd.DataFrame, "sort_values", _trusted("trust", lambda frame, *_, **__: (frame,)))
    to.function("trust_merge", merge, "merge", _trusted("trust_merge", _merge_sides))
    to.function("lazy_merge", merge, "merge", fast_frames.merge)
    _watch_arrays(to, NDFrame)
    _watch_writes(to, managers, Block)
    joined = managers.BlockManager.__dict__["concat_horizontal"]
    to.set(managers.BlockManager, "concat_horizontal", _concat_horizontal(joined.__func__))


def _install_allocator():
    if os.environ.get("TURBOPAN_ALLOCATOR", "1") == "0":
        return
    if tuple(int(p) for p in np.__version__.split(".")[:2]) < (1, 22):
        return
    if kernels.install_allocator():
        _undo.append(kernels.uninstall_allocator)


def uninstall() -> None:
    """Restores the original pandas functions."""
    memory.finish_all()
    _set_fast(False)
    while _undo:
        _undo.pop()()


# ---------------------------------------------------------------------------
# Memory that pending results or packed copies depend on (memory.py, packs.py)
# ---------------------------------------------------------------------------
def _trusted(name, frames):
    """Calls pandas, which holds arrays of the frames meanwhile."""

    def native(*args, **kwargs):
        managers = [x._mgr for x in frames(*args, **kwargs) if isinstance(x, (pd.DataFrame, pd.Series))]
        lazy = (fast_numbers.LazyBlockManager, fast_numbers.LazySingleManager)
        with memory.trusting([b for m in managers if type(m) not in lazy for b in m.blocks]):
            return _original[name](*args, **kwargs)

    return native


def _merge_sides(left=None, right=None, *_, **__):
    return left, right


def _watch_arrays(to, NDFrame):
    """Tells memory.given about every array that pandas hands out."""
    from pandas.core.base import IndexOpsMixin
    from pandas.core.window.rolling import RollingAndExpandingMixin

    def watch(cls, attr, result_of, wrap=lambda f: f):
        original = cls.__dict__[attr]
        function = result_of(original)

        def wrapper(self, *args, **kwargs):
            result = function(self, *args, **kwargs)
            if isinstance(self, (pd.Series, pd.DataFrame)):
                memory.given(self)
            return result

        for name in ("__name__", "__qualname__", "__doc__", "__module__"):
            setattr(wrapper, name, getattr(function, name, None))
        to.set(cls, attr, wrap(wrapper))

    for cls, attr in ((pd.Series, "values"), (pd.Series, "array"), (pd.DataFrame, "values")):
        watch(cls, attr, lambda p: p.fget, property)
    for cls, attr in (
        (pd.Series, "__array__"), (NDFrame, "__array__"), (IndexOpsMixin, "to_numpy"), (pd.DataFrame, "to_numpy"),
    ):  # fmt: skip
        if attr in cls.__dict__:
            watch(cls, attr, lambda f: f)

    def apply(self, *args, **kwargs):  # raw=True gives the function views
        if isinstance(self.obj, pd.Series):
            memory.given(self.obj)
        return NotImplemented

    to.method("window_function", RollingAndExpandingMixin, "apply", apply)


def _watch_writes(to, managers, Block):
    """Drops the packed copies of columns that pandas is about to change, so
    that it need not copy the columns for their sake."""

    def of_block(self, blkno):
        if packs.any_made():
            packs.forget(self.blocks[blkno])
        return NotImplemented

    def of_single(self, *_):
        if packs.any_made():
            packs.forget(self._block)
        return NotImplemented

    def of_inplace(self, inplace):
        if inplace and packs.any_made():
            packs.forget(self)
        return NotImplemented

    to.method("write", managers.BaseBlockManager, "_has_no_reference_block", of_block)
    if "_has_no_reference" in managers.SingleBlockManager.__dict__:
        to.method("write", managers.SingleBlockManager, "_has_no_reference", of_single)
    for attr in ("_maybe_copy", "_get_refs_and_copy"):
        to.method("write", Block, attr, of_inplace)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sort_key(x):
    """x as an 8-byte key array with the order of x; strings become their rank."""
    objects = _objects(x, ANY)
    if objects is None:
        return _key_array(x)
    found = kernels.factorize_objects(objects, True)
    if found is None:
        return None
    codes = found[0]
    codes[codes < 0] = NAT
    return codes.view("m8[ns]")


# ---------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------
def _nargsort(items, kind="quicksort", ascending=True, na_position="last", key=None, mask=None):
    if key is not None or na_position not in ("last", "first") or len(items) < MIN_ELEMENTS:
        return NotImplemented
    if isinstance(items, (pd.RangeIndex, pd.MultiIndex)):
        return NotImplemented
    flat = items._values if isinstance(items, (pd.Series, pd.Index)) else items
    if type(flat) is FastStringArray and flat._codes is not None:
        return kernels.argsort(flat._sort_key(), bool(ascending), na_position == "last")
    objects = _objects(items)
    if objects is not None:
        order = kernels.argsort_objects(objects, bool(ascending), na_position == "last")
        return NotImplemented if order is None else order
    values = _key_array(items)
    # Masked arrays pass their own mask; for datetimes it only repeats NaT.
    if values is None or (mask is not None and values.dtype.kind not in "Mm"):
        return NotImplemented
    # Every kind sorts stably: numpy leaves the order of ties open for the
    # others, and stable is one of the orders it allows.
    return kernels.argsort(values, bool(ascending), na_position == "last")


def _series_sort_values(
    self,
    *,
    axis=0,
    ascending=True,
    inplace=False,
    kind="quicksort",
    na_position="last",
    ignore_index=False,
    key=None,
):
    values = self._values
    if key is not None or inplace is not False or ignore_index or type(ascending) is not bool:
        return NotImplemented
    if type(self) is not pd.Series or axis not in (0, "index") or na_position not in ("last", "first"):
        return NotImplemented
    if isinstance(self.index, pd.MultiIndex):
        return NotImplemented
    objects = _objects(values)
    if objects is not None:
        order = kernels.argsort_objects(objects, ascending, na_position == "last")
        if order is None:
            return NotImplemented
    elif _hashable(values):
        values = np.ascontiguousarray(values)
        order, ordered = kernels.argsort_values(values, ascending, na_position == "last")
    else:
        return NotImplemented
    if order[0] == 0 and order[-1] == len(order) - 1 and (np.diff(order) == 1).all():
        return NotImplemented  # already sorted: pandas returns a lazy copy
    if objects is not None:
        ordered = _box_like(values, kernels.take_objects(objects, order)[1])
    result = pd.Series(ordered, index=take_index(self.index, order), dtype=self.dtype, copy=False)
    return result.__finalize__(self, method="sort_values")


def _lexsort_indexer(keys, orders=None, na_position="last", key=None, codes_given=False):
    if key is not None or codes_given or na_position not in ("last", "first"):
        return NotImplemented
    if not len(keys) or not len(keys[0]):
        return NotImplemented
    if orders is None or isinstance(orders, (bool, np.bool_)):
        orders = [orders is None or bool(orders)] * len(keys)
    if len(orders) != len(keys):
        return NotImplemented
    arrays = [_sort_key(k) for k in keys]
    if any(k is None for k in arrays):
        return NotImplemented
    if na_position == "first" and any(k.dtype.kind == "f" and np.isinf(k).any() and np.isnan(k).any() for k in arrays):
        return NotImplemented  # pandas takes a missing number for an infinite one
    return kernels.argsort_keys(arrays, [bool(o) for o in orders], na_position == "last")


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def _insert_missing(values, codes, uniques):
    """uniques plus the missing value, at its place by first appearance."""
    at = int(np.argmax(codes < 0))
    position = int(codes[:at].max()) + 1 if at else 0
    result = np.empty(len(uniques) + 1, dtype=uniques.dtype)
    result[:position] = uniques[:position]
    result[position] = values[at]
    result[position + 1 :] = uniques[position:]
    return result


def _factorize(values, sort=False, use_na_sentinel=True, size_hint=None):
    if type(values) is FastStringArray and values._codes is not None and sort and use_na_sentinel:
        return values._sorted_factorize()  # the ranks are the sorted codes: no hash pass
    if type(values) in (pd.arrays.StringArray, np.ndarray):
        objects = _objects(values)
        if objects is not None:
            found = _factorize_objects(objects, sort, use_na_sentinel)
            return NotImplemented if found is None else (found[0], _box_like(values, found[1]))
    if not sort or not use_na_sentinel or not _hashable(values):
        return NotImplemented  # unsorted calls reach _factorize_array
    return _note_codes(values, kernels.factorize(np.ascontiguousarray(values), True))


# Codes of integer keys, which have no missing values: a group by over them
# drops no rows, without a pass over the codes. Keyed by id, checked by identity.
_complete_codes = weakref.WeakValueDictionary()


def _note_codes(values, found):
    if values.dtype.kind in "iub":
        _complete_codes[id(found[0])] = found[0]
    return found


def _factorize_group_keys(grouping_vector, sort):
    """Keys that never fall are numbered run by run. Keys that already are the
    group numbers 0..g-1 serve as the codes: a read-only view, kept alive with
    the grouping like the keys themselves."""
    values = grouping_vector
    if not _is_plain(values) or values.ndim != 1 or values.size < MIN_ELEMENTS or values.dtype.kind not in "iufmM":
        return NotImplemented
    aliased = sort and values.dtype == np.int64 and values.flags.c_contiguous
    groups = kernels.dense_labels(values) if aliased and values[0] == 0 else -1
    if groups < 0 and values[0] <= values[len(values) // 2] <= values[-1]:
        keys = _key_array(values)
        found = None if keys is None else kernels.number_runs(keys)
        if found is not None:
            _complete_codes[id(found[0])] = found[0]
            return found[0], values[found[1]]
    if groups < 0 and aliased and values[0] > 0:
        groups = kernels.dense_labels(values)
    if groups < 0:
        return NotImplemented
    codes = values.view()
    codes.flags.writeable = False
    _complete_codes[id(codes)] = codes
    return codes, np.arange(groups, dtype=np.int64)


def _factorize_array(values, use_na_sentinel=True, size_hint=None, na_value=None, mask=None):
    objects = _objects(values)
    if objects is not None:
        if mask is not None or not (na_value is None or na_value is pd.NA or _is_nan(na_value)):
            return NotImplemented
        found = _factorize_objects(objects, False, use_na_sentinel)
        return _factorize_distinct(objects, use_na_sentinel, na_value) if found is None else found
    if mask is not None or not _hashable(values, "fiMm"):
        return NotImplemented
    kind = values.dtype.kind
    if kind == "i" and na_value is not None and use_na_sentinel and na_value == NAT:  # periods
        codes, uniques = kernels.factorize(np.ascontiguousarray(values).view("m8[ns]"), False)
        return codes, uniques.view(np.int64)
    if kind != "i" and not use_na_sentinel:
        return NotImplemented
    if kind in "fi" and na_value is not None:
        return NotImplemented
    return _note_codes(values, kernels.factorize(np.ascontiguousarray(values), False))


def _factorize_distinct(objects, use_na_sentinel, na_value):
    """For objects of any kind that come up many times: pandas looks at each
    object once."""
    found = kernels.distinct_objects(objects, len(objects) // 16)
    if found is None:
        return NotImplemented
    numbers, rows = found
    codes, uniques = _original["factorize_array"](objects[rows], use_na_sentinel=use_na_sentinel, na_value=na_value)
    return codes[numbers], uniques


def _unique_with_mask(values, mask=None):
    if mask is not None or type(values) is not np.ndarray:
        return NotImplemented
    objects = _objects(values)
    if objects is not None:
        found = _factorize_objects(objects, False)
        if found is None:
            return NotImplemented
        codes, uniques = found
        if codes.min() < 0 and len(set(map(id, objects[codes < 0].tolist()))) > 1:
            return NotImplemented  # None, NaN and NA are distinct values here
    elif _hashable(values):
        codes, uniques = kernels.factorize(np.ascontiguousarray(values), False)
    else:
        return NotImplemented
    return _insert_missing(values, codes, uniques) if codes.min() < 0 else uniques


def _value_counts(values, dropna, mask=None):
    if isinstance(values, pd.Series):
        values = values._values
    objects = _objects(values)
    if mask is not None:
        return NotImplemented
    if objects is not None:
        found = _factorize_objects(objects, False)
        if found is None:
            return NotImplemented
        codes, uniques = found[0], _box_like(values, found[1])
    elif _hashable(values):
        uniques, counts, missing = kernels.value_counts(np.ascontiguousarray(values), 0)
        return NotImplemented if missing and not dropna else (uniques, counts, missing)
    else:
        return NotImplemented
    counts = kernels.group_count(codes, len(uniques))
    missing = len(codes) - int(counts.sum())
    return NotImplemented if missing and not dropna else (uniques, counts, missing)


def _value_counts_sorted(values, sort=True, ascending=False, normalize=False, bins=None, dropna=True):
    """value_counts of plain numbers, ordered by count as they are counted."""
    array = values._values if isinstance(values, (pd.Series, pd.Index)) else values
    if bins is not None or not sort or type(ascending) is not bool or isinstance(values, pd.MultiIndex):
        return NotImplemented
    if not _hashable(array):
        return NotImplemented
    keys, counts, missing = kernels.value_counts(np.ascontiguousarray(array), 2 if ascending else 1)
    if missing and not dropna:
        return NotImplemented
    index = pd.Index(keys, dtype=keys.dtype, name=getattr(values, "name", None), copy=False)
    result = pd.Series(counts, index=index, name="proportion" if normalize else "count", copy=False)
    return result / result.sum() if normalize else result


def _joint_codes(left, right, sort, alias=False):
    """Codes of both sides in one numbering, missing keys last, and the number
    of codes; None when the keys are not supported. With alias, integer keys
    that already are their sorted codes are returned as they are: read only."""
    lk, rk = _objects(left, 1), _objects(right, 1)
    if lk is not None and rk is not None:
        found = kernels.factorize_objects(lk, sort, rk)
        if found is None:
            return None
        codes, groups = found[0], len(found[1])
    else:
        if left.dtype != right.dtype:
            return None
        lk, rk = _key_array(left), _key_array(right)
        if lk is None or rk is None:
            return None
        if lk.dtype.kind in "mM":  # NaT is a key like any other, the lowest one
            lk, rk = lk.view(np.int64), rk.view(np.int64)
        elif alias and sort and lk.dtype == np.int64:
            groups = kernels.dense_labels(lk, rk)
            if groups >= 0:
                return lk, rk, groups
        codes, uniques = kernels.factorize(np.concatenate([lk, rk]), sort)
        groups = len(uniques)
    missing = codes < 0
    if missing.any():
        codes[missing] = groups
        groups += 1
    return codes[: len(lk)], codes[len(lk) :], groups


def _as_fast(x, dtype):
    """x as a FastStringArray of `dtype` with its buffers, or None."""
    if isinstance(x, (pd.Series, pd.Index)):
        x = x._values
    if type(x) is FastStringArray:
        return x if x._codes is not None and x.dtype == dtype else None
    if type(x) is pd.arrays.StringArray and x.dtype == dtype:
        return FastStringArray._from_objects(x._ndarray, dtype)
    return None


def _is_range_indexer(left, n):
    if not _is_plain(left) or left.dtype != np.int64 or left.ndim != 1 or n < MIN_ELEMENTS or not left.flags.c_contiguous:
        return NotImplemented
    return left.size == n and kernels.counts_up(left)


def _fast_join_indexers(left_keys, right_keys, sort=False, how="inner"):
    """One str key with flat buffers: joined through its ranks, which order and
    match like the strings (missing last, matching missing), so pandas joins
    int64 keys with the same result."""
    if len(left_keys) != 1 or len(right_keys) != 1:
        return NotImplemented
    left, right = left_keys[0], right_keys[0]
    lv = left._values if isinstance(left, (pd.Series, pd.Index)) else left
    rv = right._values if isinstance(right, (pd.Series, pd.Index)) else right
    if type(lv) is not FastStringArray and type(rv) is not FastStringArray:
        return NotImplemented
    dtype = lv.dtype
    lf, rf = _as_fast(lv, dtype), _as_fast(rv, dtype)
    if lf is None or rf is None or not len(lf) or not len(rf):
        return NotImplemented
    lr, rr = kernels.str_rank_many([(lf._data, lf._entries, lf._codes), (rf._data, rf._entries, rf._codes)])
    top = max(int(lr.max()), int(rr.max())) + 1
    lr[lr < 0] = top  # missing keys: the last key, matching each other
    rr[rr < 0] = top
    return _original["join_fast"]([lr], [rr], sort=sort, how=how)


def _factorize_keys(lk, rk, sort=True, how=None):
    if how is not None or max(len(lk), len(rk)) < MIN_ELEMENTS or not len(lk) or not len(rk):
        return NotImplemented
    found = _joint_codes(lk, rk, bool(sort))
    return NotImplemented if found is None else found


def _copy_block(self, *, deep):
    """Block.copy of a column of text, whose references several threads count."""
    values = self.values
    if not deep or type(values) is not pd.arrays.StringArray:
        return NotImplemented
    objects = values._ndarray
    if objects.size < MIN_ELEMENTS or not objects.flags.c_contiguous:
        return NotImplemented
    return type(self)(values._from_backing_data(kernels.copy_objects(objects)), placement=self._mgr_locs, ndim=self.ndim)


def _isin(comps, values):
    if isinstance(comps, (pd.Series, pd.Index)):
        comps = comps._values
    if isinstance(values, (pd.Series, pd.Index)):
        values = values._values
    if type(values) in (set, frozenset, tuple):
        values = list(values)
    if type(comps) is not np.ndarray or comps.ndim != 1:
        return NotImplemented
    if type(values) not in (list, np.ndarray) or not len(values):
        return NotImplemented
    if comps.dtype == np.int64:
        if type(values) is list:
            if not all(type(v) is int and -(2**63) <= v < 2**63 for v in values):
                return NotImplemented
            values = np.array(values, dtype=np.int64)
        if values.dtype != np.int64 or values.ndim != 1:
            return NotImplemented
        return kernels.isin(np.ascontiguousarray(comps), np.ascontiguousarray(values))
    if comps.dtype == object:
        if type(values) is list:
            if not all(type(v) is str for v in values):
                return NotImplemented
            if len(values) <= 4:  # compared with each
                member = [kernels.str_match(np.ascontiguousarray(comps), 0, v, False) for v in values]
                if any(x is None for x in member):
                    return NotImplemented
                for x in member[1:]:
                    member[0] |= x
                return member[0]
            values = np.array(values, dtype=object)
        if values.dtype != object or values.ndim != 1:
            return NotImplemented
        found = kernels.factorize_objects(np.ascontiguousarray(comps), False, np.ascontiguousarray(values))
        if found is None:
            return NotImplemented
        codes, targets = found[0][: len(comps)], found[0][len(comps) :]
        if targets.min() < 0:
            return NotImplemented  # whether None matches NaN depends on the types
        member = np.zeros(len(found[1]) + 1, dtype=bool)  # the last one is for missing
        member[targets] = True
        return member[codes]
    return NotImplemented


def _rank(values, axis=0, method="average", na_option="keep", ascending=True, pct=False, mask=None):
    if mask is not None or na_option != "keep" or not isinstance(ascending, (bool, np.bool_)):
        return NotImplemented
    if not hasattr(values, "ndim"):
        return NotImplemented

    def one(column):
        key = _sort_key(column)
        return None if key is None else kernels.rank(key, method, bool(ascending), bool(pct))

    if values.ndim == 1:
        result = one(values)
        return NotImplemented if result is None else result
    if not _is_plain(values) or axis != 0 or values.dtype.kind not in "iuf" or not values.size:
        return NotImplemented
    if _key_array(values[:, 0]) is None:
        return NotImplemented
    return np.column_stack([one(values[:, i]) for i in range(values.shape[1])])


def _series_rank(
    self, axis=0, method="average", numeric_only=False, na_option="keep", ascending=True, pct=False
):
    if type(self) is not pd.Series or axis not in (0, "index") or numeric_only is not False:
        return NotImplemented
    values = self._values
    if type(values) is not np.ndarray or values.dtype.kind not in "iuf":
        return NotImplemented
    ranks = _rank(values, 0, method, na_option, ascending, pct)
    if ranks is NotImplemented:
        return ranks
    return pd.Series(ranks, index=self.index, copy=False).__finalize__(self, method="rank")


def _string_join(left, right, how):
    """Indexers of an inner, left or right join on string keys, in the order
    of the rows. One side is hashed and the rows of the other one are looked
    up, which gives integer keys: an equal one for equal strings, -1 for a
    string that the hashed side does not have. Where no string repeats on the
    right, those keys already are the right rows. None when the keys are not
    strings."""
    if how == "right":
        found = _string_join(right, left, "left")
        return None if found is None else (found[1], found[0])
    lk, rk = _objects(left, 1), _objects(right, 1)
    if lk is None or rk is None:
        return None
    if len(rk) > 2 * len(lk):
        found = kernels.match_string_keys(lk, rk)
        return None if found is None else kernels.join(found[0], found[1], how == "left")
    found = kernels.match_string_keys(rk, lk)
    if found is None:
        return None
    right_keys, left_keys, distinct, unmatched = found
    if distinct and (how == "left" or not unmatched):
        return np.arange(len(lk), dtype=np.intp), left_keys
    return kernels.join(left_keys, right_keys, how == "left")


def _join_indexers(left, right, sort=False, how="inner"):
    if how not in ("inner", "left", "right", "outer") or max(len(left), len(right)) < MIN_ELEMENTS:
        return NotImplemented
    if not len(left) or not len(right):
        return NotImplemented
    strings = _objects(left, 1) is not None
    if strings and not sort and how != "outer":
        found = _string_join(left, right, how)
        if found is not None:
            return found
    if sort or how == "outer" or strings:
        ordered = sort or how == "outer"
        found = _joint_codes(left, right, bool(sort), alias=True)
        if found is None:
            return NotImplemented
        lk, rk, groups = found
        if ordered:
            if how == "right":
                ridx, lidx = kernels.join_codes(rk, lk, groups, True, False)
                return lidx, ridx
            return kernels.join_codes(lk, rk, groups, how != "inner", how == "outer")
    else:
        if left.dtype != right.dtype:
            return NotImplemented
        lk, rk = _key_array(left), _key_array(right)
        if lk is None or rk is None:
            return NotImplemented
    if how == "right":
        ridx, lidx = kernels.join(rk, lk, True)
        return lidx, ridx
    return kernels.join(lk, rk, how == "left")


def _merge_key(self, left_indexer, right_indexer):
    """(label, left values, right values) of the one int64 key column of a
    merge whose result takes keys from both frames; None for any other merge."""
    from pandas.core.reshape.merge import _MergeOperation

    if type(self) is not _MergeOperation or left_indexer is None:
        return None
    if len(self.join_names) != 1 or self.left_index or self.right_index:
        return None
    name, lname, rname = self.join_names[0], self.left_on[0], self.right_on[0]
    if type(name) is not str or type(lname) is not str or type(rname) is not str or not name == lname == rname:
        return None
    left, right = self.left, self.right
    if type(left) is not pd.DataFrame or type(right) is not pd.DataFrame:
        return None
    columns = left.columns
    if columns.nlevels != 1 or not columns.is_unique or name not in columns or name in right.columns:
        return None
    if name in left.index.names or name in right.index.names:
        return None
    lvals, rvals = left[name]._values, self.right_join_keys[0]
    for values in (lvals, rvals, left_indexer, right_indexer):
        if values is None:
            continue  # no right indexer: the right rows as they are
        if not _is_plain(values) or values.dtype != np.int64 or values.ndim != 1 or not values.flags.c_contiguous:
            return None
    rows = len(rvals) if right_indexer is None else len(right_indexer)
    if len(left_indexer) != rows or rows < MIN_ELEMENTS or len(lvals) != len(left) or len(rvals) != len(right):
        return None
    if not kernels.has_negative(left_indexer):
        return None  # every key comes from the left frame: pandas only takes
    return name, lvals, rvals


def _merge_reindex(self, join_index, left_indexer, right_indexer):
    """Rows of both frames for a merge, with the key column built in one pass
    from both sides instead of taken, promoted to float and rebuilt."""
    found = _merge_key(self, left_indexer, right_indexer)
    if found is None:
        return NotImplemented
    name, lvals, rvals = found
    if right_indexer is None:
        key = rvals.copy()  # a matched row has the same key on both sides
    else:
        key = kernels.take_either(lvals, left_indexer, rvals, right_indexer)
        if key is None:
            return NotImplemented
    whole = self.left
    position = whole.columns.get_loc(name)
    self.left = whole.drop(columns=name)
    try:
        result = _original["merge_reindex"](self, join_index, left_indexer, right_indexer)
    finally:
        self.left = whole
    result.insert(position, name, result._constructor_sliced(key, index=result.index, copy=False))
    self._turbopan_key = name
    return result


def _merge_add_keys(self, result, left_indexer, right_indexer):
    if self.__dict__.pop("_turbopan_key", None) is None:
        return NotImplemented
    return None  # _merge_reindex wrote the key column


# ---------------------------------------------------------------------------
# Take and filter
# ---------------------------------------------------------------------------
def _fill_for(dtype, fill_value):
    """fill_value as a 0-d array of dtype if it is representable, else None."""
    if dtype.kind == "f":
        if _is_nan(fill_value) or (dtype.itemsize == 8 and type(fill_value) in (int, float)):
            return np.array(fill_value, dtype=dtype)
    elif dtype.kind in "Mm" and isinstance(fill_value, np.generic) and fill_value.dtype == dtype:
        return np.array(fill_value, dtype=dtype)
    elif dtype.kind in "iu" and type(fill_value) is int:
        info = np.iinfo(dtype)
        if info.min <= fill_value <= info.max:
            return np.array(fill_value, dtype=dtype)
    return None


def _take_last_axis(arr, indexer, fill_value, allow_fill):
    if arr.dtype == object:
        if allow_fill and fill_value is not np.nan and fill_value is not pd.NA:
            return NotImplemented
        status, out = kernels.take_objects(arr, indexer, fill_value if allow_fill else None, allow_fill)
        return NotImplemented if status == 2 else out
    if allow_fill and arr.dtype.kind in "iu" and _is_nan(fill_value):
        # A -1 in an integer column: NaN promotes the result to float64.
        if arr.dtype.itemsize == 8:
            status, out = kernels.take_frame([arr], [None], indexer)
            return NotImplemented if status == 2 else out[0]
        else:
            status, out = kernels.take(arr, indexer, None)
            if status == 2:
                status, out = kernels.take(arr.astype(np.float64), indexer, np.array(np.nan))
        return NotImplemented if status == 2 else out
    fill = _fill_for(arr.dtype, fill_value) if allow_fill else None
    status, out = kernels.take(arr, indexer, fill)
    return NotImplemented if status == 2 else out


def _take_nd(arr, indexer, axis, fill_value, allow_fill):
    if indexer is None or not _is_plain(arr) or not _is_plain(indexer) or indexer.dtype != np.int64:
        return NotImplemented
    if arr.dtype.kind not in "iufbMmO" or arr.dtype.itemsize > 8 or arr.ndim not in (1, 2) or not arr.size:
        return NotImplemented
    others = arr.size // arr.shape[axis]
    if others * indexer.size < 2 * MIN_ELEMENTS:
        return NotImplemented
    if arr.ndim == 2 and others == 1:
        # A single column, whichever way round it is stored.
        if not arr.flags.forc:
            return NotImplemented
        out = _take_last_axis(arr.ravel("K"), indexer, fill_value, allow_fill)
        return out if out is NotImplemented else np.expand_dims(out, 1 - axis)

    flip = arr.ndim == 2 and arr.flags.f_contiguous
    if flip:
        arr, axis = arr.T, 1 - axis
    if not arr.flags.c_contiguous:
        return NotImplemented
    if axis == arr.ndim - 1:
        out = _take_last_axis(arr, indexer, fill_value, allow_fill)
        if out is NotImplemented:
            return out
    elif arr.dtype == object:
        return NotImplemented
    else:
        status, out = kernels.take_rows(arr, indexer)
        if status == 2:
            return NotImplemented
    return out.T if flip else out


def _take_blocks(manager, indexer, missing):
    """The blocks of `manager` with the rows of `indexer`, all numeric ones
    gathered in one go, or None. An index of -1 is a missing row if `missing`."""
    from pandas.core.internals.managers import BlockManager

    if type(manager) is not BlockManager or not _is_plain(indexer) or indexer.dtype != np.int64:
        return None
    if indexer.ndim != 1 or len(indexer) < MIN_ELEMENTS or not manager.shape[1]:
        return None
    if not missing and indexer[:1024].min() < 0:
        return None  # counts from the end
    return gather(whole_pieces(manager), np.ascontiguousarray(indexer), missing)


def _manager_of(manager, blocks, index):
    """A manager like `manager` with other rows."""
    result = type(manager)(tuple(blocks), [manager.axes[0].view(), index], verify_integrity=False)
    result._blknos = manager.blknos.copy()
    result._blklocs = manager.blklocs.copy()
    return result


def _in_bounds(rows, n):
    """Whether every row number is one of 0 to n - 1."""
    if rows.dtype != np.int64 or rows.ndim != 1:
        return False
    rows = np.ascontiguousarray(rows)
    return kernels.int_reduce(rows, 1) >= 0 and kernels.int_reduce(rows, 2) < n


def _manager_take(self, indexer, axis=1, verify=True):
    if axis != 1:
        return NotImplemented
    if _FAST and _is_plain(indexer) and len(indexer) and (not verify or _in_bounds(indexer, len(self.axes[1]))):
        rows = indexer.copy() if verify else indexer
        found = pick_rows(self, rows, take_index(self.axes[1], rows), False)
        if found is not None:
            return found
    blocks = _take_blocks(self, indexer, False)
    if blocks is None:
        return NotImplemented
    # Without `verify` the indexer was made by pandas for this call.
    return _manager_of(self, blocks, take_index(self.axes[1], indexer.copy() if verify else indexer))


def _manager_reindex(
    self, new_axis, indexer, axis, fill_value=None, allow_dups=False, only_slice=False, *, use_na_proxy=False
):
    if axis != 1 or fill_value is not None or not allow_dups or indexer is None:
        return NotImplemented
    if _FAST and _is_plain(indexer):
        found = pick_rows(self, indexer, new_axis, True)
        if found is not None:
            return found
    blocks = _take_blocks(self, indexer, True)
    return NotImplemented if blocks is None else _manager_of(self, blocks, new_axis)


def _rows_with_mask(self, indexer):
    block = self._block
    values = block.values
    if not _is_plain(indexer) or indexer.dtype != bool or not _hashable(values, "fiu", ANY):
        return NotImplemented
    if indexer.shape != values.shape or indexer.all():
        return NotImplemented
    from pandas._libs.internals import BlockPlacement

    mask = np.ascontiguousarray(indexer)
    array = kernels.filter(np.ascontiguousarray(values), mask)
    index = self.index
    new_index = index.take(kernels.nonzero(mask)) if type(index) is pd.RangeIndex else index[indexer]
    placement = BlockPlacement(slice(0, len(array)))
    return type(self)(type(block)(array, placement=placement, ndim=1, refs=None), new_index)


def _concat_horizontal(original):
    """BlockManager.concat_horizontal, lazy when one of the managers is."""

    def concat_horizontal(cls, mgrs, axes):
        found = beside(mgrs, axes)
        return original(cls, mgrs, axes) if found is None else found

    return classmethod(concat_horizontal)


def _filter_later(frame, key):
    """frame[key] with its rows and columns still to be made, or None."""
    if isinstance(key, pd.Series):
        if key.dtype != bool:
            return None
        if not fast_numbers.same_rows(key._mgr, frame._mgr):
            if key._mgr.shape != (len(frame),) or not key.index.equals(frame.index):
                return None
        key = key._mgr
    elif not _is_plain(key) or key.dtype != bool or key.shape != (len(frame),):
        return None
    manager = filter_rows(frame._mgr, key)
    if manager is None:
        return None
    return frame._constructor_from_mgr(manager, axes=None).__finalize__(frame, method="take")


def _frame_rows_with_mask(self, key):
    if _FAST and type(self) is pd.DataFrame:
        found = _filter_later(self, key)
        if found is not None:
            return found
    if isinstance(key, pd.Series):
        if not (key.index is self.index or key.index.equals(self.index)):
            return NotImplemented
        key = key._values
    if not _is_plain(key) or key.dtype != bool or key.shape != (len(self),):
        return NotImplemented
    if key.all():
        return NotImplemented
    found = frames.rows_kept(self, key)
    return _rows_kept(self, key) if found is None else found


def _rows_kept(self, key):
    """The rows of a frame for which a mask holds, but not for all of them."""
    key = np.ascontiguousarray(key)
    rows = kernels.nonzero(key)
    if type(self) is not pd.DataFrame:
        return self.take(rows, axis=0)
    blocks = []
    for block, values in zip(self._mgr.blocks, fast_numbers.filter_blocks(self._mgr.blocks, key)):
        if values is not None:
            blocks.append(block.make_block_same_class(values, block.mgr_locs))
        else:
            blocks.append(block.take_nd(rows, axis=1, fill_value=block.fill_value))
    axes = [self._mgr.axes[0], take_index(self._mgr.axes[1], rows)]
    result = self._constructor_from_mgr(type(self._mgr)(tuple(blocks), axes, verify_integrity=False), axes=axes)
    return result.__finalize__(self, method="take")


def _loc_mask(self, key, axis):
    """frame.loc[mask]: the filter above in the place of row numbers."""
    frame = self.obj
    if axis != 0 or type(frame) is not pd.DataFrame or _FAST:
        return NotImplemented
    if isinstance(key, pd.Series):
        if key.index is not frame.index and not key.index.equals(frame.index):
            return NotImplemented
        key = key._values
    if not _is_plain(key) or key.dtype != bool or key.shape != (len(frame),) or key.all():
        return NotImplemented
    return _rows_kept(frame, key)


def _missing(values):
    """Which items of a column or of the values of a block are missing, or None."""
    if _is_plain(values):
        if values.dtype.kind in "iub":
            return np.zeros(values.shape, dtype=bool)
        if values.dtype.kind == "f" and values.size < _LEAST_ISNA:
            return values != values
        found = _isna_array(values)
        if found is not NotImplemented:
            return found
    texts = _objects(values, ANY)
    found = None if texts is None else kernels.str_isna(texts)
    return pd.isna(values) if found is None else found


def _dropna(
    self, *, axis=0, how=no_default, thresh=no_default, subset=None, inplace=no_default, ignore_index=False
):
    """DataFrame.dropna of rows, looking only at the columns that can hold a
    missing value and without a frame of masks."""
    if type(self) is not pd.DataFrame or (axis != 0 and axis != "index") or how not in (no_default, "any", "all"):
        return NotImplemented
    if thresh is not no_default or inplace is not no_default or ignore_index is not False or _FAST:
        return NotImplemented
    manager, columns = self._mgr, self.columns
    if subset is None:
        found = [_missing(block.values) for block in manager.blocks if how == "all" or block._can_hold_na]
        if not manager.blocks:
            return NotImplemented
    else:
        names = [subset] if type(subset) is str else subset
        if type(names) is not list or not names or not columns.is_unique or isinstance(columns, pd.MultiIndex):
            return NotImplemented
        if not all(type(name) in (str, int) and name in columns for name in names):
            return NotImplemented
        found = [_missing(manager.iget_values(columns.get_loc(name))) for name in names]
    combine = np.logical_and if how == "all" else np.logical_or
    missing = np.zeros(len(self), dtype=bool) if not found else None
    for mask in found:
        mask = combine.reduce(mask, axis=0) if mask.ndim == 2 else mask
        missing = mask if missing is None else combine(missing, mask, out=missing)
    if not missing.any():
        return self.copy(deep=False)
    return _rows_kept(self, ~missing)


def _copy(self, deep=True):
    """A copy of what nothing but this call holds takes over its memory, as a
    shallow copy: its last other user is gone when the call returns."""
    if not kernels.was_temporary(self) or deep is not True or _FAST or type(self) not in (pd.DataFrame, pd.Series):
        return NotImplemented
    manager = self._mgr
    for block in manager.blocks:
        if block.refs.has_reference() or not kernels.only_in_blocks(block):
            return NotImplemented
    made = manager.copy(deep=False)
    made._consolidate_inplace()
    return self._constructor_from_mgr(made, axes=made.axes).__finalize__(self, method="copy")


# ---------------------------------------------------------------------------
# Group by
# ---------------------------------------------------------------------------
_GROUP_OPS = frozenset({"sum", "mean", "min", "max", "var", "std", "first", "last", "median"})
_GROUP_KWARGS = frozenset({"skipna", "ddof"})


def _has_dropped_na(self):
    ids = self.ids
    if not _is_plain(ids) or ids.dtype != np.int64 or ids.ndim != 1 or ids.size < MIN_ELEMENTS:
        return NotImplemented
    if _complete_codes.get(id(ids)) is ids:
        return False
    return kernels.has_negative(np.ascontiguousarray(ids))


def _group_ids(grouper):
    ids = grouper.ids
    if not _is_plain(ids) or ids.dtype != np.int64 or ids.ndim != 1 or ids.size < MIN_ELEMENTS:
        return None
    return np.ascontiguousarray(ids)


def _group_size(self):
    ids = _group_ids(self)
    ngroups = self.ngroups
    if ids is None or not ngroups:
        return NotImplemented
    from pandas import Series

    return Series(kernels.group_count(ids, ngroups), index=self.result_index, dtype="int64", copy=False)


def _group_count(self):
    """GroupBy.count with one pass per block: no mask arrays."""
    ids = _group_ids(self._grouper)
    if ids is None:
        return NotImplemented
    data = self._get_data_to_aggregate()
    for blk in data.blocks:
        v = blk.values
        if not _is_plain(v) or v.dtype.kind not in "fiub" or (v.dtype.kind == "f" and v.dtype.itemsize not in (4, 8)):
            return NotImplemented
    ngroups = self._grouper.ngroups

    def hfunc(bvalues):
        return kernels.group_count(ids, ngroups, np.ascontiguousarray(bvalues))

    new_mgr = data.grouped_reduce(hfunc)
    return self._wrap_aggregated_output(self._wrap_agged_manager(new_mgr))


def _group_rank(values, comp_ids, ngroups, ties_method="average", ascending=True, pct=False, na_option="keep"):
    if na_option != "keep" or values.ndim != 2 or values.size < MIN_ELEMENTS or comp_ids.dtype != np.int64:
        return NotImplemented
    if values.dtype != np.float64 and values.dtype != np.int64:
        return NotImplemented
    labels = np.ascontiguousarray(comp_ids)
    ranks = [
        kernels.rank(np.ascontiguousarray(row), ties_method, bool(ascending), bool(pct), labels, int(ngroups))
        for row in values
    ]
    return ranks[0][np.newaxis] if len(ranks) == 1 else np.stack(ranks)


def _group_op(self, values, *, min_count, ngroups, comp_ids, mask, result_mask, initial=0, **kwargs):
    how = self.how
    if how == "rank" and mask is None and _is_plain(values) and ngroups:
        return _group_rank(values, comp_ids, ngroups, **kwargs)
    if self.kind != "aggregate" or how not in _GROUP_OPS or mask is not None or result_mask is not None:
        return NotImplemented
    if not _is_plain(values) or values.ndim != 2 or values.size < MIN_ELEMENTS or not ngroups:
        return NotImplemented
    if values.dtype.kind in "mM" and how in ("min", "max", "first", "last") and min_count < 2:
        found = _group_op_times(values, how, ngroups, comp_ids, kwargs)
        if found is not None:
            return found
    if values.dtype != np.float64 and values.dtype != np.int64:
        return NotImplemented
    if type(initial) is not int or initial != 0 or not _GROUP_KWARGS.issuperset(kwargs):
        return NotImplemented
    if not kwargs.get("skipna", True) or comp_ids.dtype != np.int64:
        return NotImplemented
    if how == "median":
        as_float = np.ascontiguousarray(values, dtype=np.float64)
        return kernels.group_median(np.ascontiguousarray(comp_ids), as_float, int(ngroups), int(min_count))
    result, counts = kernels.group_agg(
        how,
        np.ascontiguousarray(comp_ids),
        np.ascontiguousarray(values),
        int(ngroups),
        int(min_count),
        int(kwargs.get("ddof", 1)),
    )
    if result.dtype.kind == "i" and counts.min() < max(0 if how == "sum" else 1, min_count):
        return NotImplemented  # empty groups turn the result into float64
    return result


def _group_op_times(values, how, ngroups, comp_ids, kwargs):
    """The first, last, lowest or highest time of each group, as pandas does it
    on int64; None where one is missing, whose place depends on the rest."""
    if set(kwargs) - {"skipna"} or not kwargs.get("skipna", True) or comp_ids.dtype != np.int64:
        return None
    times = np.ascontiguousarray(values).view(np.int64)
    result, counts = kernels.group_agg(how, np.ascontiguousarray(comp_ids), times, int(ngroups), -1, 1)
    if counts.min() < 1 or (how != "min" and kernels.int_reduce(times, 1) == NAT) or result.min() == NAT:
        return None
    return result.view(values.dtype)


# ---------------------------------------------------------------------------
# Arithmetic and comparisons
# ---------------------------------------------------------------------------
_OPS = {  # operator name -> (simd::Op, operands swapped)
    "add": (0, False),
    "radd": (0, True),
    "sub": (1, False),
    "rsub": (1, True),
    "mul": (2, False),
    "rmul": (2, True),
    "truediv": (3, False),
    "rtruediv": (3, True),
    "eq": (4, False),
    "ne": (5, False),
    "lt": (6, False),
    "le": (7, False),
    "gt": (8, False),
    "ge": (9, False),
}
_EXACT_INT = 2**53


def _scalar_operand(x, dtype):
    """x as a 0-d array of dtype when numpy would compute in dtype, else None."""
    t = type(x)
    is_int = t is int or t is np.int64
    if dtype.kind == "f":
        if t is float or t is np.float64 or (is_int and -_EXACT_INT <= x <= _EXACT_INT):
            return np.array(x, dtype=dtype)
    elif is_int and -(2**63) <= x < 2**63:
        return np.array(x, dtype=dtype)
    return None


def _evaluate(op, op_str, left_op, right_op):
    found = _OPS.get(op.__name__)
    if found is None:
        return NotImplemented
    code, swapped = found
    a, b = (right_op, left_op) if swapped else (left_op, right_op)
    array = a if type(a) is np.ndarray and a.ndim else b
    if not _is_plain(array) or array.size < MIN_ELEMENTS or not array.flags.forc:
        return NotImplemented
    dtype = array.dtype
    if dtype != np.float64 and (dtype != np.int64 or code == 3):
        return NotImplemented
    order = "C" if array.flags.c_contiguous else "F"
    operands = []
    for x in (a, b):
        if type(x) is np.ndarray and x.ndim:
            if x.dtype != dtype or x.shape != array.shape or not x.flags[f"{order}_CONTIGUOUS"]:
                return NotImplemented
            operands.append(x.ravel(order))  # a view, as x is contiguous
        else:
            x = _scalar_operand(x, dtype)
            if x is None:
                return NotImplemented
            operands.append(x)
    result = kernels.elementwise(code, *operands)
    if result is None:
        return NotImplemented
    return result if array.ndim == 1 else result.reshape(array.shape, order=order)


def _lazy_side(series, x, division):
    """x as fast_numbers takes an operand beside `series`, or None."""
    if type(x) is pd.Series:
        same = fast_numbers.same_rows(x._mgr, series._mgr) or (len(x) == len(series) and x.index.equals(series.index))
        return x._mgr if same else None
    kind = type(x)
    if kind is float or kind is np.float64:
        return float(x)
    if (kind is int or kind is np.int64) and -_EXACT_INT <= x <= _EXACT_INT:
        return float(x) if division or series.dtype == np.float64 else None
    return None


def _series_arith(self, other, op):
    """Arithmetic with a float64 result, put off until it is read."""
    if type(self) is not pd.Series or not fast_numbers.is_long(self._mgr):
        return NotImplemented
    code, swapped = _OPS.get(op.__name__, (9, False))
    if code > 3 or self.dtype not in (np.float64, np.int64):
        return NotImplemented
    if code < 3 and self.dtype != np.float64 and getattr(other, "dtype", None) != np.float64 and type(other) is not float:
        return NotImplemented  # integer arithmetic
    left, right = self._mgr, _lazy_side(self, other, code == 3)
    if right is None:
        return NotImplemented
    if swapped:
        left, right = right, left
    manager = fast_numbers.combine(code, left, right, fast_numbers._raw_axes(self._mgr)[0].view())
    if manager is None:
        return NotImplemented
    return _wrap_result(self, other, manager)


def _series_compare(self, other, op):
    if type(self) is not pd.Series or not fast_numbers.is_long(self._mgr):
        return NotImplemented
    code, swapped = _OPS.get(op.__name__, (0, True))
    if swapped or (type(other) is pd.Series and not fast_numbers.same_rows(self._mgr, other._mgr)):
        return NotImplemented
    if self.dtype not in (np.float64, np.int64):
        return NotImplemented
    if type(other) is pd.Series and other.dtype != np.float64 and self.dtype != np.float64:
        return NotImplemented  # integers are compared exactly
    if type(other) is int and -(2**63) <= other < 2**63 and self.dtype == np.int64:
        right = other
    else:
        right = _lazy_side(self, other, False)
    if right is None:
        return NotImplemented
    found = fast_numbers.compare(code, self._mgr, right)
    if found is None:
        return NotImplemented
    return _wrap_result(self, other, found)


def _series_logic(self, other, op):
    if type(self) is not pd.Series or type(other) is not pd.Series:
        return NotImplemented
    code = {"and_": 0, "or_": 1}.get(op.__name__)
    manager = None if code is None else fast_numbers.join_flags(code, self._mgr, other._mgr)
    return NotImplemented if manager is None else _wrap_result(self, other, manager)


def _wrap_result(left, right, found):
    """Series._construct_result for an array or a manager."""
    from pandas.core import ops

    name = ops.get_op_result_name(left, right)
    if type(found) is np.ndarray:
        return left._construct_result(found, name=name, other=right)
    result = left._constructor_from_mgr(found, axes=None).__finalize__(left).__finalize__(right)
    result.name = name
    return result


def _where(cond, left_op, right_op):
    """np.where over 8-byte items."""
    if not _is_plain(cond) or cond.dtype != np.bool_ or cond.size < MIN_ELEMENTS or not cond.flags.forc:
        return NotImplemented
    order = "C" if cond.flags.c_contiguous else "F"
    arrays = [x for x in (left_op, right_op) if type(x) is np.ndarray and x.ndim]
    if not arrays:
        return NotImplemented
    dtype = arrays[0].dtype
    if dtype.kind not in "iufmM" or dtype.itemsize != 8 or not dtype.isnative:
        return NotImplemented
    try:
        if np.result_type(left_op, right_op) != dtype:
            return NotImplemented
    except TypeError:
        return NotImplemented
    operands = []
    for x in (left_op, right_op):
        if type(x) is np.ndarray and x.ndim:
            if x.dtype != dtype or x.shape != cond.shape or not x.flags[f"{order}_CONTIGUOUS"]:
                return NotImplemented
            operands.append(x.ravel(order))
        else:
            if isinstance(x, np.ndarray) or not (np.isscalar(x) or x is None) or isinstance(x, (str, bytes)):
                return NotImplemented
            try:
                one = np.asarray(x, dtype=dtype)
            except (TypeError, ValueError, OverflowError):
                return NotImplemented
            if dtype.kind in "iu" and one != x:
                return NotImplemented
            operands.append(one)
    result = kernels.select(cond.ravel(order), *operands)
    return result if cond.ndim == 1 else result.reshape(cond.shape, order=order)


def _series_where(self, cond, other=no_default, *, inplace=False, axis=None, level=None):
    """NDFrame._where of a Series by a bool Series on the same index and a scalar.

    pandas would align the condition (a no-op here) and check its dtype; the
    block's where (patched above) then does the work, as in pandas.
    """
    if type(self) is not pd.Series or type(cond) is not pd.Series or inplace is not False:
        return NotImplemented
    if axis is not None or level is not None:
        return NotImplemented
    index = self.index
    if cond.index is not index and not (
        type(index) is pd.RangeIndex and type(cond.index) is pd.RangeIndex and cond.index.equals(index)
    ):
        return NotImplemented
    values = cond._values
    if type(values) is not np.ndarray or values.dtype != np.bool_:
        return NotImplemented
    if other is not no_default and other is not None and (isinstance(other, (str, bytes)) or not np.isscalar(other)):
        return NotImplemented
    mgr = self._mgr
    blocks = mgr.blocks[0].where(other, values)
    new = type(mgr).from_blocks(blocks, [ax.view() for ax in mgr.axes])
    return self._constructor_from_mgr(new, axes=new.axes).__finalize__(self)


def _block_where(self, other, cond):
    """Block.where in one pass for 8-byte numbers and a bool ndarray condition."""
    from pandas._libs.lib import no_default
    from pandas.core.dtypes.cast import LossySetitemError, np_can_hold_element

    values = self.values
    if not _is_plain(values) or values.dtype.kind not in "fiu" or values.dtype.itemsize != 8:
        return NotImplemented
    if type(cond) is not np.ndarray or cond.dtype != np.bool_:
        return NotImplemented
    if isinstance(other, (pd.Index, pd.Series, pd.DataFrame)):
        return NotImplemented
    if self.ndim == 2:
        values = values.T
    if cond.shape != values.shape:
        return NotImplemented
    if values.flags.c_contiguous and cond.flags.c_contiguous:
        order = "C"
    elif values.flags.f_contiguous and cond.flags.f_contiguous:
        order = "F"
    else:
        return NotImplemented
    if other is no_default:
        other = self.fill_value
    other = self._standardize_fill_value(other)
    try:
        other = np_can_hold_element(values.dtype, other)
    except (ValueError, TypeError, LossySetitemError):
        return NotImplemented
    if type(other) is np.ndarray:
        if other.dtype != values.dtype or other.shape != values.shape or not other.flags[f"{order}_CONTIGUOUS"]:
            return NotImplemented
        other = other.ravel(order)
    elif np.isscalar(other) and not isinstance(other, (str, bytes)):
        other = np.asarray(other, dtype=values.dtype)
    else:
        return NotImplemented
    result, kept = kernels.select(cond.ravel(order), values.ravel(order), other, True)
    if kept == cond.size:
        return [self.copy(deep=False)]
    result = result.reshape(values.shape, order=order)
    return [self.make_block(result.T if self.ndim == 2 else result)]


def _shift(values, periods, fill_value):
    if not _is_plain(values) or values.dtype.kind not in "biufcmM" or values.size < MIN_ELEMENTS:
        return NotImplemented
    if values.ndim not in (1, 2) or not values.flags.forc or periods == 0 or not isinstance(periods, (int, np.integer)):
        return NotImplemented
    if values.ndim == 2 and values.flags.c_contiguous and values.shape[1] < 4096:
        return NotImplemented  # many short rows
    if fill_value is None and values.dtype.kind not in "fcmM":
        return NotImplemented
    try:
        fill = np.asarray(fill_value, dtype=values.dtype)
    except (TypeError, ValueError, OverflowError):
        return NotImplemented
    if fill.shape != ():
        return NotImplemented
    return kernels.shift(values, int(periods), fill.reshape(1))


_NAN_BITS = 0x7FF8000000000000


def _block_shift(self, periods, fill_value=None):
    """Shift of a float64 column by up to 8 places as a view: the allocator
    pads every large block with NaN, so the exposed places already hold the
    fill. The view shares the block's references, so copy-on-write applies."""
    values = self.values
    if type(values) is not np.ndarray or values.dtype != np.float64:
        return NotImplemented
    if not isinstance(periods, (int, np.integer)) or not -8 <= periods <= 8 or not np.isscalar(fill_value) and fill_value is not None:
        return NotImplemented
    fill = self._standardize_fill_value(fill_value)
    if type(fill) is not float or fill == fill or np.float64(fill).view(np.int64) != _NAN_BITS:
        return NotImplemented
    view = kernels.shift_view(values, int(periods))
    if view is None:
        return NotImplemented
    return [self.make_block_same_class(view, refs=self.refs)]


def _datetimelike_isna(self):
    values = self._ndarray
    if values.ndim != 1:
        return NotImplemented
    return _isna_array(values)


def _datetimelike_hasna(self):
    values = self._ndarray
    if not _is_plain(values) or values.size < MIN_ELEMENTS or not values.flags.c_contiguous:
        return NotImplemented
    return kernels.int_reduce(values.view(np.int64).ravel(), 1) == pd.NaT._value


def _block_fillna(self, value, limit=None, inplace=False):
    values = self.values
    if limit is not None or inplace is not False or not _is_plain(values) or values.dtype != np.float64:
        return NotImplemented
    if values.size < MIN_ELEMENTS or not values.flags.forc:
        return NotImplemented
    if type(value) is float or isinstance(value, np.floating):
        fill = float(value)
    elif type(value) is int or (isinstance(value, np.integer) and not isinstance(value, np.bool_)):
        fill = float(value)
        if int(fill) != value:
            return NotImplemented
    else:
        return NotImplemented
    result, found = kernels.fill_nan(values, fill)
    if not found:
        return [self.copy(deep=False)]
    return [self.make_block_same_class(result)]


# ---------------------------------------------------------------------------
# numpy functions of one Series
# ---------------------------------------------------------------------------
# Elementwise float64 functions; numpy's own loop runs on every part of the
# column at once, so each value is the one numpy computes.
_UFUNCS = {}  # ufunc -> dtype of its result for float64 input
for _name in (
    "sqrt cbrt square reciprocal exp exp2 expm1 log log2 log10 log1p sin cos tan arcsin arccos arctan sinh cosh "
    "tanh arcsinh arccosh arctanh floor ceil trunc rint sign fabs deg2rad rad2deg degrees radians spacing "
    "isnan isinf isfinite signbit"
).split():
    _ufunc = getattr(np, _name)
    _found = [t[3:] for t in _ufunc.types if t.startswith("d->")]
    if type(_ufunc) is np.ufunc and _ufunc.nin == 1 and _ufunc.nout == 1 and _found:
        _UFUNCS[_ufunc] = np.dtype(_found[0])
del _name, _ufunc, _found

_UFUNC_PART = 1 << 15  # elements per thread, at least
_ERRORS = (("divide", "divide by zero"), ("over", "overflow"), ("under", "underflow"), ("invalid", "invalid value"))
_pool = None


def _ufunc_pool():
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=max(1, kernels.thread_count() - 1), thread_name_prefix="turbopan")
    return _pool


def _ufunc_site():
    """File and line of the numpy call in pandas that a floating-point warning names."""
    from pandas.core import arraylike

    try:
        lines, first = inspect.getsourcelines(arraylike.array_ufunc)
    except (OSError, TypeError):
        return arraylike, 1
    at = [i for i, line in enumerate(lines) if "getattr(ufunc, method)(*inputs, **kwargs)" in line]
    return arraylike, first + (at[1] if len(at) > 1 else at[0] if at else 0)


def _parallel_ufunc(ufunc, values, dtype):
    """ufunc(values) for a contiguous 1-D float64 array, or None."""
    settings = np.geterr()
    if not all(v in ("ignore", "warn", "raise") for v in settings.values()):
        return None
    size = values.size
    parts = min(kernels.thread_count(), size // _UFUNC_PART)
    out = np.empty(size, dtype=dtype)
    raised = []  # floating-point errors of the parts, reported once below
    watch = {k: "ignore" if v == "ignore" else "call" for k, v in settings.items()}

    def run(lo, hi):
        with np.errstate(call=lambda kind, flag: raised.append(kind), **watch):
            ufunc(values[lo:hi], out=out[lo:hi])

    edges = [size * p // parts for p in range(parts + 1)]
    pending = [_ufunc_pool().submit(run, edges[p], edges[p + 1]) for p in range(1, parts)]
    run(edges[0], edges[1])
    for task in pending:
        task.result()
    for key, label in _ERRORS:  # numpy's order
        if label in raised:
            message = f"{label} encountered in {ufunc.__name__}"
            if settings[key] == "raise":
                raise FloatingPointError(message)
            module, line = _ufunc_site()
            warnings.warn_explicit(
                message,
                RuntimeWarning,
                module.__file__,
                line,
                module=module.__name__,
                registry=module.__dict__.setdefault("__warningregistry__", {}),
            )
    return out


def _array_ufunc(self, ufunc, method, *inputs, **kwargs):
    dtype = _UFUNCS.get(ufunc)
    if dtype is None or method != "__call__" or kwargs or len(inputs) != 1 or inputs[0] is not self:
        return NotImplemented
    if type(self) is not pd.Series:
        return NotImplemented
    values = self._values
    if not _is_plain(values) or values.dtype != np.float64 or values.ndim != 1 or not values.flags.c_contiguous:
        return NotImplemented
    if values.size < max(MIN_ELEMENTS, 2 * _UFUNC_PART):
        if not groups.plain(self):
            return NotImplemented
        return build.series_of(ufunc(values), self.index, self._name)
    result = kernels.sqrt_plain(values) if ufunc is np.sqrt else None  # None: a value numpy warns about
    if result is None:
        result = _parallel_ufunc(ufunc, values, dtype)
    if result is None:
        return NotImplemented
    return self._constructor(result, index=self.index, name=self.name, copy=False).__finalize__(self)


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------
def _reduce(kernel, finish, values, axis, skipna, mask, int_op=None, min_count=1):
    """finish(value, valid count) over a 1-D array or each row of a 2-D one.

    int64 arrays, which hold no missing values, go to kernels.int_reduce when
    int_op says which reduction it is: 0 sum (wrapping, as numpy), 1 min, 2 max.
    """
    if mask is not None or not _is_plain(values) or values.size < MIN_ELEMENTS or not values.flags.c_contiguous:
        return NotImplemented
    if values.ndim == 2 and values.shape[1] < 4096:
        return NotImplemented  # one kernel call per row only pays off for long rows
    if values.dtype == np.int64 and int_op is not None:
        return _reduce_int(int_op, values, axis, min_count)
    if values.dtype != np.float64:
        return NotImplemented

    def one(row):
        value, count = kernel(row)
        return np.nan if not skipna and count < row.size else finish(value, count)

    if values.ndim == 1 and axis in (None, 0):
        return np.float64(one(values))
    if values.ndim == 2 and axis == 1:
        return np.array([one(row) for row in values], dtype=np.float64)
    return NotImplemented


def _reduce_int(op, values, axis, min_count):
    if values.ndim == 1 and axis in (None, 0):
        return np.int64(kernels.int_reduce(values, op)) if values.size >= min_count else np.nan
    if values.ndim == 2 and axis == 1:
        if values.shape[1] < min_count:
            return np.full(values.shape[0], np.nan)
        return np.array([kernels.int_reduce(row, op) for row in values], dtype=np.int64)
    return NotImplemented


def _nansum(values, *, axis=None, skipna=True, min_count=0, mask=None):
    def finish(value, count):
        return value if count >= min_count else np.nan

    return _reduce(kernels.nansum, finish, values, axis, skipna, mask, int_op=0, min_count=min_count)


def _finish_mean(value, count):
    return value / count if count else np.nan


def _finish_extreme(value, count):
    return value if count else np.nan


def _nanmean(values, *, axis=None, skipna=True, mask=None):
    result = _reduce(kernels.nansum, _finish_mean, values, axis, skipna, mask)
    if skipna and isinstance(result, float) and result != result and np.isnan(values).all():
        return np.nan  # pandas returns a Python float when nothing is valid
    return result


def _nanmin(values, *, axis=None, skipna=True, mask=None):
    return _reduce(kernels.nanmin, _finish_extreme, values, axis, skipna, mask, int_op=1)


def _nanmax(values, *, axis=None, skipna=True, mask=None):
    return _reduce(kernels.nanmax, _finish_extreme, values, axis, skipna, mask, int_op=2)


def _nanquantile(values, qs, *, na_value, mask, interpolation):
    """Quantiles of the rows of a block by selection. numpy puts each one
    between its two neighbours, so that its rounding stays."""
    if interpolation != "linear" or not _is_plain(values) or values.ndim != 2 or values.shape[1] < MIN_ELEMENTS:
        return NotImplemented
    if values.dtype != np.float64 and values.dtype != np.int64 or qs.dtype != np.float64 or not len(qs):
        return NotImplemented
    missing = mask.any()
    if missing and values.dtype.kind != "f":
        return NotImplemented
    result = np.empty((len(qs), len(values)))
    for k, row in enumerate(values):
        if missing and mask[k].any():
            row = row[~mask[k]]
            if not len(row):
                result[:, k] = na_value
                continue
        places = (len(row) - 1) * qs
        lower = np.floor(places).astype(np.int64)
        if lower.min() < 0 or places.max() > len(row) - 1:
            return NotImplemented
        both = np.unique(np.concatenate([lower, np.minimum(lower + 1, len(row) - 1)]))
        found = kernels.order_statistics(np.ascontiguousarray(row), both.tolist())
        for j, (place, low) in enumerate(zip(places, lower)):
            at = np.searchsorted(both, low)
            result[j, k] = np.quantile(found[at : at + 2], place - low)
    return result


def _searchsorted(arr, value, side="left", sorter=None):
    """Places of many numbers among few or many bounds."""
    if isinstance(value, (pd.Series, pd.Index)):
        value = value._values
    if sorter is not None or side not in ("left", "right") or not _is_plain(value) or not _is_plain(arr):
        return NotImplemented
    if value.ndim != 1 or arr.ndim != 1 or value.size < MIN_ELEMENTS or not arr.size:
        return NotImplemented
    if value.dtype.kind not in "if" or arr.dtype.kind not in "if" or value.dtype.itemsize != 8 or arr.dtype.itemsize != 8:
        return NotImplemented
    dtype = np.result_type(arr, value)
    arr, value = np.ascontiguousarray(arr, dtype=dtype), np.ascontiguousarray(value, dtype=dtype)
    if not (arr[1:] >= arr[:-1]).all() or arr[0] != arr[0]:
        return NotImplemented
    return kernels.place_among(value, arr, side == "right")


_LEAST_ISNA = 6 * MIN_ELEMENTS  # numpy is as fast on fewer float64 values


def _isna_array(values):
    """NaN / NaT mask of a plain float or datetime array in one parallel pass."""
    if not _is_plain(values) or values.size < (_LEAST_ISNA if values.dtype.char == "d" else MIN_ELEMENTS):
        return NotImplemented
    if not (values.flags.c_contiguous or values.flags.f_contiguous):
        return NotImplemented
    kind, size = values.dtype.kind, values.dtype.itemsize
    if (kind == "f" and size in (4, 8)) or (kind in "mM" and size == 8):
        return kernels.isna_plain(values)
    return NotImplemented


def _float_to_int(values, dtype, copy):
    """float -> int of the same width in one pass that also checks finiteness."""
    if not _is_plain(values) or not values.flags.forc:
        return NotImplemented
    if not isinstance(dtype, np.dtype) or dtype.kind != "i" or not dtype.isnative:
        return NotImplemented
    if values.dtype.kind != "f" or values.dtype.itemsize != dtype.itemsize or dtype.itemsize not in (4, 8):
        return NotImplemented
    result = kernels.float_to_int(values)
    return NotImplemented if result is None else result  # pandas raises for NaN and inf, numpy wraps


def _round_times(self, freq, mode, ambiguous, nonexistent):
    """floor, ceil and round of naive datetimes and timedeltas in one pass that keeps NaT."""
    from pandas._libs.tslibs.fields import RoundTo
    from pandas._libs.tslibs.timedeltas import get_unit_for_round

    values = self._ndarray
    if not _is_plain(values) or values.dtype.kind not in "mM":
        return NotImplemented
    if getattr(self.dtype, "tz", None) is not None or not values.flags.forc:
        return NotImplemented  # pandas rounds the naive times, which comes back here
    if mode is RoundTo.MINUS_INFTY:
        op = 0
    elif mode is RoundTo.PLUS_INFTY:
        op = 1
    elif mode is RoundTo.NEAREST_HALF_EVEN:
        op = 2
    else:
        return NotImplemented
    nanos = get_unit_for_round(freq, self._creso)
    if nanos <= 0:
        return NotImplemented
    result = kernels.round_i64(values.view("i8"), int(nanos), op)
    if result is None:
        return NotImplemented
    return self._simple_new(result.view(values.dtype), dtype=self.dtype)


_DIFF_DTYPES = frozenset({"float64", "float32", "int64", "int32"})


def _diff(arr, n, axis=0):
    """algorithms.diff of plain numeric arrays in one parallel pass."""
    if not _is_plain(arr) or arr.dtype.name not in _DIFF_DTYPES or arr.ndim not in (1, 2) or arr.size < MIN_ELEMENTS:
        return NotImplemented
    if type(axis) is not int or not 0 <= axis < arr.ndim or not arr.flags.forc:
        return NotImplemented
    if isinstance(n, (int, np.integer)) and not isinstance(n, (bool, np.bool_)):
        n = int(n)
    elif isinstance(n, (float, np.floating)) and float(n).is_integer():
        n = int(n)
    else:
        return NotImplemented
    length = arr.shape[axis]
    return kernels.diff(arr, max(-length, min(length, n)), axis)


_ACCUMULATE = {np.cumsum: 0, np.cumprod: 1, np.maximum.accumulate: 2, np.minimum.accumulate: 3}


def _na_accum_func(values, accum_func, *, skipna):
    """cumsum, cumprod, cummax and cummin of float64 in one pass, in numpy's order."""
    if not skipna or not _is_plain(values) or values.dtype != np.float64 or values.size < MIN_ELEMENTS:
        return NotImplemented
    op = _ACCUMULATE.get(accum_func)
    if op is None or values.ndim not in (1, 2) or not values.flags.forc:
        return NotImplemented
    result = kernels.accumulate(values, op)
    return NotImplemented if result is None else result  # numpy warns


def _nanmedian(values, *, axis=None, skipna=True, mask=None):
    return _reduce(kernels.nanmedian, _finish_extreme, values, axis, skipna, mask)


def _nanvar(values, *, axis=None, skipna=True, ddof=1, mask=None):
    def finish(value, count):
        return value / (count - ddof) if count > ddof else np.nan

    return _reduce(kernels.nansumsq, finish, values, axis, skipna, mask)


def _nanstd(values, *, axis=None, skipna=True, ddof=1, mask=None):
    result = _nanvar(values, axis=axis, skipna=skipna, ddof=ddof, mask=mask)
    return result if result is NotImplemented else np.sqrt(result)


def _nancorr(mat, cov=False, minp=None):
    if not _is_plain(mat) or mat.dtype != np.float64 or mat.ndim != 2 or not mat.size or type(cov) is not bool:
        return NotImplemented
    rows, least = len(mat), 1 if minp is None else int(minp)
    moments = kernels.comoments(np.ascontiguousarray(mat.T)) if mat.size >= MIN_ELEMENTS and rows >= max(2, least) else None
    if moments is None:  # few values, or missing or infinite ones
        columns = mat.shape[1]
        # On one thread there is no gain where many rows have only some of the values.
        if rows >= 1000 and columns * (columns + 1) // 2 < 2 * max(8, 65536 // rows):
            there = np.isfinite(mat)
            count = np.count_nonzero(there)
            if count < mat.size and count != columns * np.count_nonzero(there.all(axis=1)):
                return NotImplemented
        return kernels.correlations(mat, cov, least)
    if cov:
        return moments / (rows - 1)
    scale = np.sqrt(np.diagonal(moments))
    with np.errstate(all="ignore"):
        result = np.clip(moments / np.outer(scale, scale), -1, 1)
    np.fill_diagonal(result, np.where(scale > 0, 1.0, np.nan))
    return result


# ---------------------------------------------------------------------------
# Rolling windows and dates
# ---------------------------------------------------------------------------
def _roll(how):
    def native(values, start, end, minp, ddof=1):
        if not _is_plain(values) or values.dtype != np.float64 or values.size < MIN_ELEMENTS or values.ndim != 1:
            return NotImplemented
        if start.dtype != np.int64 or end.dtype != np.int64 or len(start) != len(end):
            return NotImplemented
        result = kernels.roll(
            how, np.ascontiguousarray(values), np.ascontiguousarray(start), np.ascontiguousarray(end), int(minp), int(ddof)
        )
        return NotImplemented if result is None else result

    return native


def _window_parts(name):
    """roll_corr and the like, which go over their windows once and without the
    GIL: parts of the windows on several threads. Each starts anew, so its sums
    have gathered fewer errors than those of one long run."""

    def native(x, y, start, end, minp, *rest):
        windows = len(start)
        parts = min(kernels.thread_count(), windows >> 13)
        if parts < 2 or start.dtype != np.int64 or end.dtype != np.int64 or rest and type(rest[0]) is not int:
            return NotImplemented
        edges = [windows * k // parts for k in range(parts + 1)]

        def part(k):
            a, b = start[edges[k] : edges[k + 1]], end[edges[k] : edges[k + 1]]
            first, last = int(a.min()), int(b.max())
            if last - first > 4 * len(a) + 4096:
                return None  # windows so long that the parts would overlap a lot
            return _original[name](x[first:last], y[first:last], a - first, b - first, minp, *rest)

        found = list(_ufunc_pool().map(part, range(parts)))
        return NotImplemented if any(f is None for f in found) else np.concatenate(found)

    return native


def _roll_median(values, start, end, minp):
    if any(type(x) is not np.ndarray or x.ndim != 1 for x in (values, start, end)) or type(minp) is not int:
        return NotImplemented
    if values.dtype != np.float64 or start.dtype != np.int64 or end.dtype != np.int64 or len(start) != len(end):
        return NotImplemented
    found = kernels.roll_median(np.ascontiguousarray(values), np.ascontiguousarray(start), np.ascontiguousarray(end), minp)
    return NotImplemented if found is None else found


def _rolling_apply(self, func, name, numeric_only=False, numba_args=(), **kwargs):
    """rolling(int), expanding and ewm aggregations straight from the values:
    no bound arrays, no infinity scan, no result copy."""
    kind, obj = type(self), self._selected_obj
    if kind not in (Rolling, Expanding, ExponentialMovingWindow) or numba_args or kwargs:
        return NotImplemented
    if self.method != "single" or self.on is not None:
        return NotImplemented
    if type(numeric_only) is not bool or self.step not in (None, 1):
        return NotImplemented
    n = len(obj)
    if type(obj) is pd.Series and groups.is_numbers(obj._values):
        blocks = [obj._values]
    elif type(obj) is pd.DataFrame and type(obj._mgr) is BlockManager and obj._mgr.blocks:
        blocks = [block.values for block in obj._mgr.blocks]
        if not all(groups.is_numbers(values) for values in blocks):
            return NotImplemented
    else:
        return NotImplemented
    if kind is ExponentialMovingWindow:
        work = _ewm_of(self, func, name)
    else:
        work = _rolling_of(self, func, name, n if kind is Expanding else self.window)
    if not n or work is None:
        return NotImplemented
    results = [work(np.ascontiguousarray(values, dtype=np.float64)) for values in blocks]
    if type(obj) is pd.Series:
        return build.series_of(results[0], obj.index, obj._name)
    manager = obj._mgr
    columns = manager.axes[0]
    return build.frame_like(manager, results, [columns.take(np.arange(len(columns))), manager.axes[1]])


def _rolling_of(self, func, name, window):
    """A function of values for an aggregation of fixed windows, or None."""
    if isinstance(window, BaseIndexer) or not is_integer(window) or self._win_freq_i8 is not None:
        return None
    ddof = 1
    if name in ("sum", "mean", "min", "max"):
        if func is not getattr(aggregations, "roll_" + name):
            return None
    elif name == "var":
        if type(func) is not functools.partial or func.func is not aggregations.roll_var or func.args:
            return None
        if set(func.keywords) != {"ddof"}:
            return None
        ddof = func.keywords["ddof"]
    elif name == "std":
        code, cells = getattr(func, "__code__", None), getattr(func, "__closure__", None) or ()
        found = dict(zip(code.co_freevars, (c.cell_contents for c in cells))) if code is not None else {}
        if func.__name__ != "zsqrt_func" or set(found) != {"ddof", "window_func"}:
            return None
        if found["window_func"] is not aggregations.roll_var:
            return None
        ddof = found["ddof"]
    else:
        return None
    if not is_integer(ddof):
        return None
    window = int(window)
    minp = window if self.min_periods is None else int(self.min_periods)
    offset = (window - 1) // 2 if self.center else 0
    start = offset - (self.closed in ("left", "both"))
    end = offset - (self.closed in ("left", "neither"))
    return lambda values: kernels.roll_fixed(name, values, window, start, end, minp, int(ddof))


def _ewm_of(self, func, name):
    """A function of values for ewm(...).mean() or sum(), or None."""
    if type(func) is not functools.partial or func.func is not aggregations.ewm or func.args:
        return None
    options = func.keywords
    if set(options) != {"com", "adjust", "ignore_na", "deltas", "normalize"} or options["deltas"] is not None:
        return None
    com, minp = float(options["com"]), int(self.min_periods)
    return lambda values: kernels.ewm(values, com, minp, bool(options["adjust"]), bool(options["ignore_na"]), bool(options["normalize"]))


def _window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
    window = self.window_size
    if num_values < MIN_ELEMENTS or type(window) is not int or window < 1 or step not in (None, 1):
        return NotImplemented
    offset = (window - 1) // 2 if center else 0
    start = offset - (closed in ("left", "both"))
    end = offset - (closed in ("left", "neither"))
    return kernels.window_bounds(num_values, window, start, end)


_DATE_FIELDS = {name: i for i, name in enumerate(["Y", "M", "D", "h", "m", "s", "dow", "doy", "q", "dim"])}
_DATE_NAMES = frozenset(
    "year month day hour minute second weekday dayofweek day_of_week dayofyear day_of_year quarter daysinmonth days_in_month".split()
)
_TICKS = {7: 1, 8: 10**3, 9: 10**6, 10: 10**9}  # numpy unit code -> ticks per second


def _date_field(dtindex, field, reso=10):
    code, ticks = _DATE_FIELDS.get(field), _TICKS.get(int(reso))
    if code is None or ticks is None or dtindex.dtype != np.int64 or dtindex.ndim != 1:
        return NotImplemented
    return kernels.date_field(np.ascontiguousarray(dtindex), code, ticks)


_PERIODS = {1000: 0, 2000: 1, 3000: 2, 4000: 3, 6000: 4, 7000: 5, 8000: 6, 9000: 7, 10000: 8, 11000: 9, 12000: 10}


def _to_period(dtarr, freq, tz, reso=10):
    unit, ticks = _PERIODS.get(freq), _TICKS.get(int(reso))
    if tz is not None or unit is None or ticks is None or len(dtarr) < MIN_ELEMENTS or dtarr.dtype != np.int64:
        return NotImplemented
    found = kernels.period_number(np.ascontiguousarray(dtarr), unit, ticks)
    return NotImplemented if found is None else found


def _date_column(self, name):
    """Series.dt.year and the like, without the copy that Series() makes."""
    parent = self._parent
    if name not in _DATE_NAMES or type(parent) is not pd.Series or len(parent) < MIN_ELEMENTS:
        return NotImplemented
    if getattr(parent.dtype, "kind", "") != "M":
        return NotImplemented
    result = getattr(self._get_values(), name)  # of an index made for it
    made = result._values if isinstance(result, pd.Index) else np.asarray(result)
    index = (parent if self.orig is None else self.orig).index
    return pd.Series(made, index=index, name=self.name, copy=False).__finalize__(parent)


# ---------------------------------------------------------------------------
# String methods
# ---------------------------------------------------------------------------
_REGEX_CHARS = frozenset(".^$*+?{}[]\\|()")


def _strings(array):
    """The objects of a NaN-flavoured string array, or None."""
    if type(array) is not pd.arrays.StringArray or array.dtype.na_value is not np.nan:
        return None
    return _objects(array, text.LEAST)


def _accessor_result(self, result, name=None, expand=None, fill_value=np.nan, returns_string=True, dtype=None):
    """A column that a str method just made, without the copy of Series()."""
    orig = self._orig
    if type(orig) is not pd.Series or expand not in (None, False) or dtype is not None:
        return NotImplemented
    if type(result) is pd.arrays.StringArray and result.dtype == orig.dtype:
        made = result._ndarray
    elif type(result) is np.ndarray and result.dtype.kind in ("b" if returns_string else "iufb"):
        made = result
    else:
        return NotImplemented
    source = getattr(orig._values, "_ndarray", None)
    if made.ndim != 1 or len(made) != len(orig) or source is None or np.may_share_memory(made, source):
        return NotImplemented
    column = pd.Series(result, index=orig.index, copy=False).__finalize__(orig, method="str")
    if name is not None:
        column.name = name
    return column


def _accessor_len(self):
    """Series.str.len without the copy that Series() makes of a fresh array."""
    orig = self._orig
    if type(orig) is not pd.Series:
        return NotImplemented
    array = orig.array
    result = array._str_len() if type(array) is FastStringArray and array._codes is not None else _str_len(array)
    if result is NotImplemented:
        return NotImplemented
    return pd.Series(result, index=orig.index, copy=False).__finalize__(orig, method="str")


def _str_compare(self, other, op):
    if op is not operator.eq and op is not operator.ne:
        return NotImplemented
    values = _strings(self)
    if values is None:
        return NotImplemented
    if type(other) is str:
        result = kernels.str_match(values, 0, other)
    else:
        other = _strings(other)
        if other is None or len(other) != len(values):
            return NotImplemented
        result = kernels.str_equal(values, other)
    if result is None:
        return NotImplemented
    return np.logical_not(result, out=result) if op is operator.ne else result


def _missing_result(na):
    """What a predicate gives for a missing value, or None if unsupported."""
    if na is pd.api.extensions.no_default or na is False:
        return False
    return True if na is True else None


def _str_predicate(self, op, pat, na):
    values, missing = _strings(self), _missing_result(na)
    if values is None or missing is None or type(pat) is not str:
        return NotImplemented
    result = kernels.str_match(values, op, pat, missing)
    return NotImplemented if result is None else result


def _str_affix(op):
    def native(self, pat, na=pd.api.extensions.no_default):
        return _str_predicate(self, op, pat, na)

    return native


def _str_contains(self, pat, case=True, flags=0, na=pd.api.extensions.no_default, regex=True):
    if case is not True or flags or type(pat) is not str or (regex and not _REGEX_CHARS.isdisjoint(pat)):
        return text.contains(self, pat, case, flags, na, regex)
    return _str_predicate(self, 3, pat, na)


def _str_isna(self):
    values = _objects(self, text.LEAST)
    result = None if values is None else kernels.str_isna(values)
    return NotImplemented if result is None else result


def _str_value_counts(self, dropna=True):
    values = _strings(self)
    if values is None or not dropna:
        return NotImplemented
    found = _value_counts(self, True)
    if found is NotImplemented:
        return NotImplemented
    uniques, counts, _ = found
    return pd.Series(counts, index=pd.Index(uniques, copy=False), name="count", copy=False)


def _str_len(self):
    values = _strings(self)
    found = None if values is None else kernels.str_len(values)
    if found is None:
        return NotImplemented
    result, missing = found
    if missing:
        result = result.astype(np.float64)
        result[result < 0] = np.nan
    return result


def _runs_user_code(f) -> bool:
    """Whether a mapped function may call back into code outside pandas."""
    module = getattr(f, "__module__", None)
    if module is not None and module != "builtins" and not module.startswith("pandas."):
        return True
    return any(callable(cell.cell_contents) for cell in getattr(f, "__closure__", None) or ())


def _str_map(self, f, na_value=pd.api.extensions.no_default, dtype=None, convert=True):
    """Runs f once per distinct string when strings repeat."""
    values = _strings(self)
    if values is None or _runs_user_code(f):
        return NotImplemented
    if dtype is not None and pd.api.types.is_object_dtype(dtype):
        return NotImplemented  # rows must not share a mutable result
    if kernels.repeated_share(values) < 0.5:
        return NotImplemented
    found = _factorize_objects(values, False)
    if found is None:
        return NotImplemented
    codes, uniques = found
    missing = codes < 0
    if missing.any():
        codes[missing] = len(uniques)
        uniques = np.append(uniques, np.array([np.nan], dtype=object))
    mapped = _original["str_map"](self._from_backing_data(uniques), f, na_value, dtype, convert)
    if type(mapped) is type(self):
        return mapped._from_backing_data(kernels.take_objects(mapped._ndarray, codes)[1])
    if type(mapped) is np.ndarray and mapped.dtype.kind in "biuf":
        return kernels.take(np.ascontiguousarray(mapped), codes)[1]
    return NotImplemented


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

# The options the scanner implements; any other value takes the pandas path.
_CSV_DEFAULTS = {
    "header": ("infer", 0),
    "names": (None,),
    "index_col": (None, False),
    "usecols": (None,),
    "dtype": (None,),
    "converters": (None,),
    "true_values": (None,),
    "false_values": (None,),
    "skipinitialspace": (False,),
    "skiprows": (None, 0),
    "skipfooter": (0,),
    "nrows": (None,),
    "na_values": (None,),
    "keep_default_na": (True,),
    "na_filter": (True,),
    "skip_blank_lines": (True,),
    "parse_dates": (False, None),
    "date_format": (None,),
    "thousands": (None,),
    "decimal": (".",),
    "lineterminator": (None,),
    "quotechar": ('"',),
    "quoting": (0,),
    "doublequote": (True,),
    "escapechar": (None,),
    "comment": (None,),
    "encoding": (None, "utf-8"),
    "encoding_errors": ("strict",),
    "dialect": (None,),
    "float_precision": (None,),
    "storage_options": (None,),
    "dtype_backend": (pd.api.extensions.no_default,),
}
# Options without an effect on the result of a whole-file read.
_CSV_IGNORED = frozenset(
    "delimiter engine engine_specified dayfirst cache_dates iterator chunksize compression low_memory memory_map "
    "on_bad_lines".split()
)


def _is_default(value, allowed) -> bool:
    return any(value is a or (type(value) is type(a) and value == a) for a in allowed)


def _csv_options_ok(kwds) -> bool:
    for name, value in kwds.items():
        if name not in _CSV_IGNORED and not (name in _CSV_DEFAULTS and _is_default(value, _CSV_DEFAULTS[name])):
            return False
    delimiter = kwds.get("delimiter", ",")
    return type(delimiter) is str and len(delimiter) == 1 and delimiter.isascii()


def _csv_frame(filepath, kwds):
    """The file as pandas reads it, or None when the scanner does not take it."""
    if not _csv_options_ok(kwds):
        return None
    if not using_string_dtype():
        return None
    text_dtype = pd.StringDtype(na_value=np.nan)  # what pandas infers for text
    if text_dtype.storage != "python":
        return None
    found = kernels.scan_csv(filepath, kwds.get("delimiter", ","), _FLAT)
    if isinstance(found, str):
        return None  # the reason
    names, columns = found
    names = [name or f"Unnamed: {i}" for i, name in enumerate(names)]
    if len(set(names)) != len(names):
        return None
    array_type = text_dtype.construct_array_type()

    def text(c):
        if isinstance(c, tuple):
            return FastStringArray(*c, text_dtype)
        return array_type._simple_new(c, text_dtype) if c.dtype == object else c

    if not columns:
        return None
    columns = [text(c) for c in columns]
    return build.frame_of_arrays(columns, pd.RangeIndex(len(columns[0])), pd.Index(names))


# A small file read by _csv_small, for the _read_csv that follows: (kwds, frame).
_csv_ready = threading.local()


def _read_csv(filepath, kwds, n_workers):
    ready = getattr(_csv_ready, "frame", None)
    _csv_ready.frame = None
    if ready is not None and ready[0] is kwds:
        return ready[1]
    frame = _csv_frame(filepath, kwds)
    return NotImplemented if frame is None else frame


def _csv_small(filepath_or_buffer, kwds):
    """pandas reads a file below its parallel size one thread at a time. One
    that the scanner takes is read here, with the checks that pandas makes for
    a parallel read; pandas then asks _read_csv for the frame."""
    from pandas.io.parsers import readers

    _csv_ready.frame = None
    if readers.is_file_like(filepath_or_buffer):
        return NotImplemented
    filepath = readers.stringify_path(filepath_or_buffer)
    if type(filepath) is not str or "://" in filepath or not _csv_options_ok(kwds):
        return NotImplemented
    compression = kwds.get("compression", "infer")
    if type(compression) is not str and compression is not None:
        return NotImplemented
    try:
        if compression is not None and readers.infer_compression(filepath, compression) is not None:
            return NotImplemented
        size = os.path.getsize(filepath)
    except (OSError, ValueError):
        return NotImplemented
    if kwds.get("engine") not in ("c", None) or kwds.get("iterator") or kwds.get("chunksize") is not None:
        return NotImplemented
    if not kwds.get("low_memory", True) or not size < getattr(readers, "_PARALLEL_READ_MIN_BYTES", 0):
        return NotImplemented
    frame = _csv_frame(filepath, kwds)
    if frame is None:
        return NotImplemented
    _csv_ready.frame = (kwds, frame)
    return True
