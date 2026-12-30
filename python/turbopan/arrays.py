"""Checks and conversions of arrays that all natives share."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import kernels

#: Calls touching fewer elements than this go to pandas.
MIN_ELEMENTS = 50_000
#: ... unless their steps are fewer than those of pandas from the first row on.
ANY = 1

NAT = np.iinfo(np.int64).min
INT64 = np.dtype(np.int64).char  # "l", but "q" on Windows, where "l" has 32 bits


def is_plain(x) -> bool:
    return type(x) is np.ndarray and x.dtype.isnative


def key_array(x):
    """x as a contiguous 1-D array of 8-byte keys, or None."""
    if isinstance(x, (pd.Series, pd.Index)):
        x = x._values
    if isinstance(x, (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray)):
        x = x._ndarray
    if not is_plain(x) or x.ndim != 1:
        return None
    kind, size = x.dtype.kind, x.dtype.itemsize
    if size == 8 and kind in "fiMm":
        return np.ascontiguousarray(x)
    if size < 8 and kind in "iu":
        return np.ascontiguousarray(x, dtype=np.int64)
    if size < 8 and kind == "f":
        return np.ascontiguousarray(x, dtype=np.float64)
    return None


def objects(x, minimum=None):
    """x as a contiguous 1-D object array (str or missing is up to the kernel), or None."""
    if isinstance(x, (pd.Series, pd.Index)):
        x = x._values
    if type(x) is pd.arrays.StringArray:
        x = x._ndarray
    if type(x) is not np.ndarray or x.dtype != object or x.ndim != 1:
        return None
    if x.size < (MIN_ELEMENTS if minimum is None else minimum):
        return None
    return np.ascontiguousarray(x)


def box_like(original, objects):
    """Object array of str as the array type of `original`."""
    return original._from_backing_data(objects) if type(original) is pd.arrays.StringArray else objects


def is_nan(x) -> bool:
    return isinstance(x, float) and x != x


def hashable(values, kinds="fi", least=MIN_ELEMENTS) -> bool:
    return (
        is_plain(values)
        and values.ndim == 1
        and values.size >= least
        and values.dtype.itemsize == 8
        and values.dtype.kind in kinds
    )


def insert_missing(values, codes, uniques):
    """uniques plus the missing value, at its place by first appearance."""
    at = int(np.argmax(codes < 0))
    position = int(codes[:at].max()) + 1 if at else 0
    result = np.empty(len(uniques) + 1, dtype=uniques.dtype)
    result[:position] = uniques[:position]
    result[position] = values[at]
    result[position + 1 :] = uniques[position:]
    return result


def factorize_objects(objects, sort, use_na_sentinel=True):
    """(codes, unique objects), or None."""
    found = kernels.factorize_objects(objects, sort)
    if found is None or (not use_na_sentinel and found[0].min() < 0):
        return None
    codes, first = found
    return codes, kernels.take_objects(objects, first)[1]
