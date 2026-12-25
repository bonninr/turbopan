"""Functions of the user, called once for each group. They see the objects that
pandas would give them, in the same order; what is quicker is what comes
before and after.

Every function returns NotImplemented to leave the call to pandas, and never
after it has called a function of the user.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.core.indexes.api import default_index
from pandas.core.util.numba_ import maybe_use_numba

from .build import series_of


def transform_general(self, func, engine, engine_kwargs, *args, **kwargs):
    """groupby(...)[column].transform(function): the results as they are, side
    by side. pandas looks at the names of all of them, which are the keys."""
    obj = self.obj
    if type(obj) is not pd.Series or maybe_use_numba(engine) or not callable(func):
        return NotImplemented
    made, parts, dtype = [], [], None
    whole = True  # every result is numbers of one type, with the index of its group
    for name, group in self._grouper.get_iterator(self._obj_with_exclusions):
        object.__setattr__(group, "name", name)
        index = group.index
        result = func(group, *args, **kwargs)
        if whole:
            whole = type(result) is pd.Series and result.index.is_(index)
            if whole:
                values = result._values
                if dtype is None:
                    dtype = getattr(values, "dtype", None)
                whole = type(values) is np.ndarray and values.dtype == dtype and dtype.kind in "iufb"
                if whole:
                    parts.append(values)
        made.append((result, index))
    if not made:
        result = obj._constructor(dtype=np.float64)
        result.name = obj.name
        return result
    if not whole:
        made = [pd.Series(result, index=index) for result, index in made]
        result = self._set_result_index_ordered(pd.concat(made, ignore_index=True))
        result.name = obj.name
        return result
    values = np.concatenate(parts)
    grouper = self._grouper
    if grouper.has_dropped_na:
        result = self._set_result_index_ordered(series_of(values, default_index(len(values))))
        result.name = obj.name
        return result
    if not grouper.is_monotonic:
        ordered = np.empty_like(values)
        ordered[grouper.result_ilocs] = values
        values = ordered
    return series_of(values, obj.index, obj.name)
