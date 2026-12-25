"""Numbers from columns of text and the other way round.

The kernel reads the rows of ASCII digits. pandas answers for the whole column
where a row holds anything else that might be a number, and raises its errors.
Every function returns NotImplemented to leave the call to pandas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import kernels
from .arrays import objects

#: Columns with fewer rows than this go to pandas.
LEAST = 32

# What a column holds, as bits (numbers.h).
_INT, _FLOAT, _MISSING, _EMPTY, _WORD, _ODD, _LONG = (1 << k for k in range(7))


def astype(self, dtype, copy=True):
    """StringArray.astype to a type of numbers."""
    if type(self) is not pd.arrays.StringArray:
        return NotImplemented
    if not isinstance(dtype, np.dtype):
        if dtype is not int and dtype is not float:
            return NotImplemented
        dtype = np.dtype(dtype)
    if dtype.kind not in "iuf" or not dtype.isnative or dtype.itemsize > 8:
        return NotImplemented
    values = objects(self, LEAST)
    if values is None:
        return NotImplemented
    found = kernels.read_numbers(values)
    if found is None:
        return NotImplemented
    seen, numbers, whole = found
    if dtype.kind == "f":
        if seen & (_EMPTY | _WORD | _ODD):
            return NotImplemented
        if dtype == np.float64:
            return numbers
        with np.errstate(over="ignore"):
            made = numbers.astype(dtype)
        # pandas warns where a number is too large
        return NotImplemented if np.isinf(made).sum() > np.isinf(numbers).sum() else made
    if seen != _INT and seen != _INT | _LONG:
        return NotImplemented
    if dtype != np.int64:
        bounds = np.iinfo(dtype)
        if whole.min() < bounds.min or (dtype != np.uint64 and whole.max() > bounds.max):
            return NotImplemented
    return whole.astype(dtype, copy=False)


def to_numeric(values, na_values, convert_empty=True, coerce_numeric=False, convert_to_masked_nullable=False):
    """lib.maybe_convert_numeric of texts."""
    if na_values or convert_to_masked_nullable or type(values) is not np.ndarray or values.ndim != 1 or values.dtype != object:
        return NotImplemented
    if len(values) < LEAST or type(values[0]) not in (str, float) or not values.flags.c_contiguous:
        return NotImplemented
    found = kernels.read_numbers(values)
    if found is None:
        return NotImplemented
    seen, numbers, whole = found
    if seen & (_ODD | _LONG) or (seen & _WORD and not coerce_numeric) or (seen & _EMPTY and not (convert_empty or coerce_numeric)):
        return NotImplemented
    return (whole if seen == _INT else numbers), None


def ensure_string_array(arr, na_value=np.nan, convert_na_value=True, copy=True, skipna=True):
    """lib.ensure_string_array of a column of numbers."""
    if type(arr) is not np.ndarray or arr.ndim != 1 or len(arr) < LEAST or not arr.dtype.isnative:
        return NotImplemented
    kind = arr.dtype.kind
    if kind in "iu" or arr.dtype == np.float64:
        # Missing numbers become na_value, or a text of their own where that is not asked for.
        if kind == "f" and not (convert_na_value and skipna) and np.isnan(arr).any():
            return NotImplemented
        if kind != "f":
            arr = arr.astype(np.uint64 if arr.dtype == np.uint64 else np.int64, copy=False)
        found = kernels.write_numbers(np.ascontiguousarray(arr), na_value)
        return NotImplemented if found is None else found
    return NotImplemented


def patch(to):
    from pandas._libs import lib

    first = (0,)
    to.method("str_to_numbers", pd.arrays.StringArray, "astype", astype, first, LEAST)
    to.function("str_to_numbers", lib, "maybe_convert_numeric", to_numeric, first, LEAST)
    to.function("numbers_to_str", lib, "ensure_string_array", ensure_string_array, first, LEAST)
