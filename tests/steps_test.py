"""The small steps in C against those of pandas: attributes, metadata, flags,
views and the kinds of objects. Subclasses must keep their own way."""
import copy
import gc
import pickle

import numpy as np
import pandas as pd
from pandas.core.dtypes import generic

import turbopan.pandas as tp


class Sub(pd.DataFrame):
    _metadata = ["extra"]

    @property
    def _constructor(self):
        return Sub


class SubSeries(pd.Series):
    _metadata = ["_name", "unit"]

    @property
    def _constructor(self):
        return SubSeries


class Fake:
    def __init__(self, kind):
        self._typ = kind


class Dynamic:
    def __getattr__(self, name):
        return "series" if name == "_typ" else 1


class Failing:
    @property
    def _typ(self):
        raise RuntimeError("no kind")


class Changing:
    pass


def error(f):
    try:
        return f()
    except Exception as err:
        return type(err), str(err)


def kinds():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", None], "t": pd.to_datetime(["2020", "2021"])})
    objects = [
        1, 1.5, None, "a", [1], (1,), {}, pd.Series, pd.DataFrame, np.arange(3), np.float64(1), df, df["a"], df.index, df.columns, df["t"].array, df["b"].array,
        pd.DatetimeIndex(df["t"]), pd.MultiIndex.from_arrays([[1], [2]]), pd.Categorical(["a"]), pd.CategoricalIndex(["a"]), pd.period_range("2020", periods=2),
        pd.period_range("2020", periods=2).array, pd.interval_range(0, 2), pd.to_timedelta([1]), pd.to_timedelta([1]).array, pd.array([1]), Sub(df), SubSeries([1]),
        Fake("series"), Fake("index"), Fake(3), Dynamic(), pd.NA, pd.NaT, df.groupby("a"),
    ]
    found = []
    for name, abc in sorted(vars(generic).items()):
        if name.startswith("ABC"):
            for _ in range(2):
                found.append((name, [isinstance(x, abc) for x in objects], [isinstance(x, abc) for x in reversed(objects)]))
            found.append((name, error(lambda: isinstance(Failing(), abc)), error(lambda: issubclass(1, abc)), issubclass(pd.Series, abc)))
    changing = Changing()
    for kind in ("series", "dataframe", None):
        if kind:
            Changing._typ = kind
        else:
            del Changing._typ
        found.append([isinstance(changing, x) for x in (generic.ABCSeries, generic.ABCDataFrame)])
    return found


def metadata():
    found = []
    df = pd.DataFrame({"a": [1, 2], "b": [1.5, None]}, index=pd.Index([3, 4], name="k"))
    marked = df.copy()
    marked.attrs["source"] = ["x"]
    strict = df.set_flags(allows_duplicate_labels=False)
    sub, series = Sub(df), SubSeries([1, 2], name="s")
    sub.extra, series.unit = 5, "m"
    for frame in (df, marked, strict, sub):
        for made in (frame["a"], frame[["a"]], frame + 1, frame["a"] * 2, frame.head(1), frame.copy(), frame.T, frame["b"].isna(), frame.a.rename("z"), frame.loc[3]):
            found.append((type(made).__name__, made.attrs, made.flags.allows_duplicate_labels, getattr(made, "name", None), getattr(made, "extra", None)))
            found.append((made.flags._obj() is made, sorted(vars(made)), made.flags["allows_duplicate_labels"], repr(made.flags)))
    found.append(error(lambda: strict.loc[[3, 3]]))
    for made in (series + 1, series.head(1), series.to_frame(), series.rename("t")):
        found.append((type(made).__name__, getattr(made, "unit", None), getattr(made, "name", None)))
    made = marked["a"]
    made.attrs["source"].append("y")
    found.append((marked.attrs, made.attrs))
    a, b = pd.Series([1], name="a"), pd.Series([2], name="b")
    found.append((a.__finalize__(b).name, a.__finalize__(df).name, a.__finalize__(None) is a, a.__finalize__(5, method="x") is a, error(lambda: a.__finalize__())))
    return found


def indexes():
    found = []
    made = [
        pd.RangeIndex(5, name="r"), pd.Index([1, 2, 3], name="i"), pd.Index(["a", None]), pd.date_range("2020", periods=3, freq="D", name="d"),
        pd.CategoricalIndex(["a", "b"]), pd.MultiIndex.from_product([[1, 2], ["x"]], names=["p", "q"]), pd.interval_range(0, 3), pd.timedelta_range("1h", periods=2),
    ]
    for index in made:
        view = index.view()
        found.append((type(view).__name__, view.is_(index), view.identical(index), view.names, view.dtype, getattr(view, "freq", None), sorted(vars(view))))
        found.append((index._view().is_(index), error(lambda: index.rename("n").name), index.copy().is_(index), index.view() is index, view._cache is index._cache))
        found.append((pickle.loads(pickle.dumps(index)).equals(index), copy.copy(index).equals(index), index._references is None or len(index._references.referenced_blocks) > 1))
        found.append(error(lambda: index.view("i8").dtype))
    found.append(error(lambda: pd.Index._simple_new([1, 2])))
    found.append(error(lambda: pd.RangeIndex._simple_new([1, 2])))
    found.append(error(lambda: pd.Index._simple_new(np.arange(2), "n", None, 5)))
    found.append(error(lambda: pd.Index._simple_new()))
    found.append((pd.Index._simple_new(np.arange(2), name="n").name, pd.DatetimeIndex._simple_new(made[3].array, name="n").name, pd.RangeIndex._simple_new(range(3), "n").name))
    # a write must not reach what shares the values
    values = pd.Series([1, 2, 3])
    index = pd.Index(values)
    values.iloc[0] = 9
    found.append((index.tolist(), values.tolist()))
    frame = pd.DataFrame({"a": [1, 2, 3]})
    other = frame.set_index("a").index
    frame.loc[0, "a"] = 7
    found.append((other.tolist(), frame["a"].tolist()))
    return found


def lifetimes():
    """Objects go when nothing holds them."""
    import weakref

    s = pd.Series([1, 2])
    refs = [weakref.ref(x) for x in (s, s._flags, s.index)]
    del s
    gc.collect()
    return [r() is None for r in refs]


CHECKS = (kinds, metadata, indexes, lifetimes)
if __name__ == "__main__":
    tp.uninstall()
    expected = [repr(f()) for f in CHECKS]
    for _ in range(2):
        assert tp.install(strict=True)
        tp.reset_stats()
        actual = [repr(f()) for f in CHECKS]
        assert tp.stats()["steps"]["native"] > 50, tp.stats()["steps"]
        for f, a, b in zip(CHECKS, expected, actual):
            assert a == b, (f.__name__, a, b)
        tp.uninstall()
    assert [repr(f()) for f in CHECKS] == expected
    assert type(vars(type(generic.ABCSeries))["__instancecheck__"]) is classmethod
    print("ok")
