"""Text columns of a few thousand rows: the hash table and the sort of the
kernels pay off for texts long before they do for numbers.

Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import kernels
from .arrays import box_like, factorize_objects, insert_missing, is_nan, objects

#: Columns with fewer rows than this go to pandas.
LEAST = 500


def argsort(items, kind="quicksort", ascending=True, na_position="last", key=None, mask=None):
    """sorting.nargsort. Rows with the same text stand in the order that numpy's
    unstable sort gives them unless the call asks for a stable one."""
    if key is not None or na_position not in ("last", "first") or type(ascending) is not bool or isinstance(items, (pd.RangeIndex, pd.MultiIndex)):
        return NotImplemented
    texts = objects(items, LEAST)
    order = None if texts is None else kernels.argsort_objects(texts, ascending, na_position == "last")
    if order is None or (kind not in ("stable", "mergesort") and kernels.has_ties(texts, order)):
        return NotImplemented
    return order


def factorize(values, sort=False, use_na_sentinel=True, size_hint=None):
    """algorithms.factorize."""
    if type(values) not in (pd.arrays.StringArray, np.ndarray):
        return NotImplemented
    texts = objects(values, LEAST)
    found = None if texts is None else factorize_objects(texts, sort, use_na_sentinel)
    return NotImplemented if found is None else (found[0], box_like(values, found[1]))


def factorize_array(values, use_na_sentinel=True, size_hint=None, na_value=None, mask=None):
    """algorithms.factorize_array."""
    texts = objects(values, LEAST)
    if texts is None or mask is not None or not (na_value is None or na_value is pd.NA or is_nan(na_value)):
        return NotImplemented
    found = factorize_objects(texts, False, use_na_sentinel)
    return NotImplemented if found is None else found


def unique(values, mask=None):
    """algorithms.unique_with_mask."""
    texts = objects(values, LEAST) if type(values) is np.ndarray and mask is None else None
    found = None if texts is None else factorize_objects(texts, False)
    if found is None:
        return NotImplemented
    codes, uniques = found
    if codes.min() >= 0:
        return uniques
    if len(set(map(id, texts[codes < 0].tolist()))) > 1:
        return NotImplemented  # None, NaN and NA are distinct values here
    return insert_missing(texts, codes, uniques)


def value_counts(values, dropna, mask=None):
    """algorithms.value_counts_arraylike."""
    texts = None if mask is not None else objects(values, LEAST)
    found = None if texts is None else factorize_objects(texts, False)
    if found is None:
        return NotImplemented
    codes, uniques = found
    counts = kernels.group_count(codes, len(uniques))
    missing = len(codes) - int(counts.sum())
    if missing and not dropna:
        return NotImplemented
    return box_like(values._values if isinstance(values, (pd.Series, pd.Index)) else values, uniques), counts, missing


def patch(to):
    from pandas.core import algorithms, sorting

    first = (0,)
    to.function("sort", sorting, "nargsort", argsort, first, LEAST)
    to.function("factorize", algorithms, "factorize", factorize, first, LEAST)
    to.function("factorize_array", algorithms, "factorize_array", factorize_array, first, LEAST)
    to.function("unique", algorithms, "unique_with_mask", unique, first, LEAST)
    to.function("value_counts", algorithms, "value_counts_arraylike", value_counts, first, LEAST)
