"""Fast mode frames against the same pandas code without fast mode."""
import copy
import gc
import operator
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import turbopan.pandas as tp
from turbopan import fast_numbers
from turbopan.fast_numbers import LazyBlockManager, LazySingleManager

warnings.simplefilter("ignore")
rng = np.random.default_rng(3)
N = 20_000
fast_numbers.MIN_ROWS = 1000
WORDS = np.array(["x", "yy", "zzz", "", "ñu"], dtype=object)


def base():
    r = np.random.default_rng(5)
    a = r.random(N)
    a[r.random(N) < 0.05] = np.nan
    return pd.DataFrame(
        {
            "a": a,
            "b": r.random(N),
            "i": r.integers(-(2**60), 2**60, N),
            "few": r.integers(0, 50, N),
            "many": r.integers(0, N // 4, N),
            "s": pd.Series(WORDS[r.integers(0, 5, N)], dtype="str"),
            "o": WORDS[r.integers(0, 5, N)],
            "f": r.random(N) < 0.3,
            "t": pd.Timestamp("2020-01-01") + pd.to_timedelta(r.integers(0, 10**8, N), unit="s"),
            "z": (pd.Timestamp("2020-01-01") + pd.to_timedelta(r.integers(0, 10**8, N), unit="s")).tz_localize("UTC"),
            "c": pd.Categorical.from_codes(r.integers(-1, 3, N), ["p", "q", "r"]),
            "n": pd.array(r.integers(0, 9, N), dtype="Int64"),
            "f32": r.random(N).astype("f4"),
            "i8": r.integers(0, 100, N).astype("i1"),
        }
    )


D = base()
D2 = D.set_index(pd.Index(rng.permutation(N) * 3, name="key"))
DIM = pd.DataFrame({"many": rng.permutation(N // 2)[: N // 5], "v": rng.random(N // 5), "w": rng.integers(0, 9, N // 5), "b": 1})
DUP = pd.concat([DIM, DIM.assign(v=2.0)], ignore_index=True)
IDX = rng.integers(0, N, N)
IDX_NEG = rng.integers(-N, N, N)

makers = {
    "mask": lambda: D[D["a"] > 0.3],
    "mask_index": lambda: D2[D2["b"] > 0.3],
    "iloc": lambda: D.iloc[IDX],
    "iloc_negative": lambda: D.iloc[IDX_NEG],
    "sort": lambda: D.sort_values("i"),
    "sort_ignore": lambda: D2.sort_values(["few", "a"], ignore_index=True),
    "twice": lambda: D[D["a"] > 0.2].sort_values("b").iloc[: N // 2],
    "merge": lambda: D.merge(DIM, on="many"),
    "merge_left": lambda: D.merge(DIM, on="many", how="left"),
    "merge_dup": lambda: D.merge(DUP, on="many", how="left", suffixes=("_l", "")),
    "merge_outer": lambda: D.merge(DUP, on="many", how="outer"),
    "merge_filter": lambda: D[D["b"] < 0.8].merge(DIM, on="many", how="left").query("few > 5"),
    "columns": lambda: D[D["a"] > 0.3][["i", "s", "a", "few"]],
    "drop": lambda: D[D["a"] > 0.3].drop(columns=["b", "s"]),
    "deep": lambda: D[D["a"] > 0.3].copy(),
    "dropna": lambda: D.dropna(subset=["a"]),
}


def setcol(name, value):
    def f(d):
        d[name] = value(d)
        return d

    return f


def setloc(d):
    d.loc[d.index[5], "a"] = 7.0
    return d


def inserted(d):
    d.insert(1, "new", d["few"] * 2)
    return d


def series_write(d):
    s = d["few"]
    s.iloc[3] = 1000
    return pd.concat([s.reset_index(drop=True), d["few"].reset_index(drop=True)], axis=1)


def frame_write_keeps_series(d):
    s = d["few"]
    d.loc[d.index[3], "few"] = 1000
    return pd.concat([s.reset_index(drop=True), d["few"].reset_index(drop=True)], axis=1)


def copies_apart(d):
    e = d.copy()
    g = d.copy(deep=False)
    e.iloc[0, d.columns.get_loc("few")] = -1
    g.iloc[1, d.columns.get_loc("few")] = -2
    return pd.concat([x["few"].reset_index(drop=True) for x in (d, e, g)], axis=1)


def key_series(d):
    k = d["few"]
    k.sum()
    d.dtypes
    repr(d)
    return d.groupby(k).sum(numeric_only=True)


def key_series_insert(d):
    k = d["few"]
    d["q"] = 1.5
    return d.groupby(k).sum(numeric_only=True)


def popped(d):
    s = d.pop("few")
    return d.assign(back=s)


def deleted(d):
    del d["few"]
    return d


def renamed(d):
    d.columns = [f"_{c}" for c in d.columns]
    return d


def new_index(d):
    d.index = range(len(d))
    return d


ops = {
    "same": lambda d: d,
    "col": lambda d: d["a"],
    "col_twice": lambda d: d["a"] + d["a"] * d["few"],
    "all_cols": lambda d: pd.Series([d[c].isna().sum() for c in d]),
    "cols": lambda d: d[["few", "a"]],
    "slice_cols": lambda d: d.iloc[:, 1:3],
    "stride_cols": lambda d: d.iloc[:, ::-2],
    "dtypes": lambda d: d.dtypes,
    "shape": lambda d: pd.Series(d.shape),
    "info": lambda d: d.memory_usage(index=True),
    "repr": lambda d: repr(d),
    "head": lambda d: d.head(),
    "tail": lambda d: d.tail(3),
    "row": lambda d: d.iloc[17],
    "cell": lambda d: d.iloc[17, 2],
    "loc": lambda d: d.loc[d["few"] == 3, ["few", "a"]],
    "stride": lambda d: d.iloc[::2],
    "back": lambda d: d.iloc[::-1],
    "mask": lambda d: d[d["few"] > 5],
    "mask_none": lambda d: d[d["few"] > 500],
    "mask_all": lambda d: d[d["few"] > -500],
    "query": lambda d: d.query("few > 5 and a < 0.9"),
    "sort": lambda d: d.sort_values("few", kind="stable"),
    "sort_index": lambda d: d.sort_index(),
    "groupby": lambda d: d.groupby("few")["a"].sum(),
    "groupby_cols": lambda d: d.groupby("few")[["a", "i"]].max(),
    "groupby_all": lambda d: d.groupby("few").sum(numeric_only=True),
    "groupby_agg": lambda d: d.groupby("few").agg({"a": "mean", "i": "max"}),
    "groupby_apply": lambda d: d[["few", "a"]].groupby("few").apply(lambda g: g["a"].sum()),
    "groupby_own": lambda d: d.groupby(d["few"]).sum(numeric_only=True),
    "key_series": key_series,
    "key_series_insert": key_series_insert,
    "value_counts": lambda d: d["few"].value_counts(),
    "describe": lambda d: d.describe(),
    "mean": lambda d: d.mean(numeric_only=True),
    "nunique": lambda d: d[["few", "i"]].nunique(),
    "corr": lambda d: d[["a", "few"]].corr(),
    "reset": lambda d: d.reset_index(),
    "reset_drop": lambda d: d.reset_index(drop=True),
    "set_index": lambda d: d.set_index("few"),
    "rename": lambda d: d.rename(columns={"a": "A"}),
    "renamed": renamed,
    "new_index": new_index,
    "assign": lambda d: d.assign(q=d["a"] * 2, a=d["few"]),
    "setitem_new": setcol("q", lambda d: d["a"] * 2),
    "setitem_old": setcol("a", lambda d: d["a"] * 2),
    "setitem_other": setcol("few", lambda d: d["a"]),
    "setitem_scalar": setcol("q", lambda d: "const"),
    "setitem_array": setcol("q", lambda d: np.arange(len(d))),
    "inserted": inserted,
    "setloc": setloc,
    "series_write": series_write,
    "frame_write": frame_write_keeps_series,
    "copies": copies_apart,
    "pop": popped,
    "del": deleted,
    "numeric": lambda d: d.select_dtypes("number"),
    "bools": lambda d: d._get_numeric_data(),
    "astype": lambda d: d.astype({"few": "f4"}),
    "values": lambda d: d[["few", "a"]].to_numpy(),
    "T": lambda d: d[["few", "a"]].head(200).T,
    "pickle": lambda d: pickle.loads(pickle.dumps(d)),
    "pickle_col": lambda d: pickle.loads(pickle.dumps(d["a"])),
    "copy": lambda d: copy.copy(d),
    "deepcopy": lambda d: copy.deepcopy(d),
    "deepcopy_col": lambda d: copy.deepcopy(d["a"]),
    "col_copy": lambda d: d["a"].copy(),
    "col_view": lambda d: d["a"].copy(deep=False).rename("r"),
    "to_frame": lambda d: d["a"].to_frame(),
    "concat_rows": lambda d: pd.concat([d, d]),
    "concat_cols": lambda d: pd.concat([d, d.add_prefix("r_")], axis=1),
    "concat_plain": lambda d: pd.concat([d.reset_index(drop=True), D[["a"]].rename(columns={"a": "P"})], axis=1),
    "merge": lambda d: d.reset_index(drop=True).merge(DIM[["many", "w"]].rename(columns={"w": "W"}), on="many", how="left"),
    "merge_self": lambda d: d[["many", "few"]].drop_duplicates("many").merge(d[["many", "a"]], on="many"),
    "drop_duplicates": lambda d: d.drop_duplicates("few"),
    "duplicated": lambda d: d.duplicated(["few", "i8"]),
    "fillna": lambda d: d.fillna({"a": 0.0}),
    "isna": lambda d: d.isna(),
    "where": lambda d: d[["a", "few"]].where(d["a"] > 0.5),
    "nlargest": lambda d: d.nlargest(10, "i"),
    "reindex_cols": lambda d: d.reindex(columns=["a", "missing", "few"]),
    "reindex": lambda d: d.reset_index(drop=True).reindex(range(-2, 10_000)),
    "iterrows": lambda d: next(d.iterrows())[1],
    "itertuples": lambda d: str(next(d.itertuples())),
    "to_dict": lambda d: str(d.head(3).to_dict()),
    "csv": lambda d: d.head(1000).to_csv(),
    "equals": lambda d: d.equals(d.copy()),
    "eval": lambda d: d.eval("a + few"),
    "abs": lambda d: abs(d[["a", "i"]]),
    "add": lambda d: d[["a", "few"]] + d[["a", "few"]],
    "stack": lambda d: d[["a", "few"]].stack(),
    "melt": lambda d: d.melt(id_vars="few", value_vars=["a", "b"]) if "b" in d else 0,
    "pivot": lambda d: d.pivot_table(index="few", columns="i8", values="a"),
    "rolling": lambda d: d["a"].rolling(5).mean(),
    "shift": lambda d: d[["a", "few"]].shift(1),
    "sample": lambda d: d.sample(1000, random_state=1),
    "strs": lambda d: d["s"].str.upper() if "s" in d else 0,
    "year": lambda d: d["t"].dt.year,
    "ufunc": lambda d: np.sqrt(d["a"]),
    "xs": lambda d: d.xs("a", axis=1),
    "bad_col": lambda d: d["nope"],
    "bad_row": lambda d: d.iloc[[10**9] * 10_000],
    "squeeze": lambda d: d[["a"]].squeeze(),
    "empty_cols": lambda d: d[[]],
}


def run(f, make):
    try:
        return f(make())
    except Exception as e:  # noqa: BLE001 - the same error is the parity here
        return type(e).__name__, str(e)[:80]


# Sums of floats in another order: the last bits may differ.
CLOSE = {"check_exact": False, "rtol": 1e-11, "atol": 1e-9}


def _numbers(x):
    return isinstance(x, float) or (isinstance(x, tuple) and all(isinstance(v, (int, float)) for v in x))


def same(x, y, how=None):
    how = how or {"check_exact": True}
    if isinstance(x, pd.DataFrame):
        pd.testing.assert_frame_equal(x, y, check_freq=True, **how)
    elif isinstance(x, pd.Series):
        pd.testing.assert_series_equal(x, y, **how)
    elif how is CLOSE and _numbers(x) and _numbers(y):
        np.testing.assert_allclose(np.array(x, dtype=float), np.array(y, dtype=float), rtol=1e-11, atol=1e-9)
    elif isinstance(x, np.ndarray):
        np.testing.assert_array_equal(x, y)
    else:
        assert x == y or (x != x and y != y), (x, y)
    assert type(x) is type(y)


def sources():
    return [D.copy(), D2.copy(), DIM.copy(), DUP.copy()]


def writes_stay_out():
    """A write to the source after a lazy pick must not show in the result."""
    bad = 0
    writes = {
        "loc": lambda d: d.loc.__setitem__((slice(None), "few"), -5),
        "iloc": lambda d: d.iloc.__setitem__((slice(0, 14_000), 3), -5),
        "col": lambda d: d.__setitem__("few", 1),
        "iadd": lambda d: d.__setitem__("few", operator.iadd(d["few"], 1)),
        "fill": lambda d: d.fillna({"a": 0.0, "few": 1}, inplace=True),
        "col_loc": lambda d: d["few"].iloc.__setitem__(slice(0, 14_000), -9),
        "sort": lambda d: d.sort_values("b", inplace=True),
        "drop": lambda d: d.drop(columns="few", inplace=True),
        "clip": lambda d: d["few"].clip(0, 1, inplace=True),
    }
    for name, write in writes.items():
        out = []
        for fast in (False, True):
            tp.install(fast=fast)
            d = base()
            picked = d[d["b"] > 0.3]
            if fast:
                assert type(picked._mgr) is LazyBlockManager
            column = picked["few"]
            write(d)
            out.append((picked, column, d))
        try:
            for x, y in zip(*out):
                same(x, y)
        except AssertionError as e:
            bad += 1
            print("BAD write", name, str(e)[:200])
    return bad


def stays_lazy():
    tp.install(fast=True)
    d = D[D["a"] > 0.3]
    assert type(d._mgr) is LazyBlockManager
    assert type(d["few"]._mgr) is LazySingleManager
    d.groupby("few")["a"].sum()
    d.sort_values("b")[["a", "few"]].head()
    d[d["few"] > 3].merge(DIM, on="many").groupby("few")["v"].sum()
    d.dtypes, d.shape, d.columns, len(d)
    e = d.copy()
    e["q"] = e["a"] * 2
    e = e.reset_index(drop=True).rename(columns={"a": "A"})
    for x in (d, e):
        assert type(x._mgr) is LazyBlockManager
    for s in (E["a"] * 2 + 1, d["a"] * d["b"] + E["a"].iloc[0]):
        assert type(s._mgr) is LazySingleManager
        s.mean()
        assert type(s._mgr) is LazySingleManager
    m = D.merge(DIM, on="many", how="left")
    assert type(m._mgr) is LazyBlockManager
    m.groupby("few")["v"].sum()
    assert type(m._mgr) is LazyBlockManager
    m.isna()  # reads all columns, though not the index
    assert type(m._mgr) is not LazyBlockManager or m._mgr._state.blocks is not None
    m.index
    m._mgr.blocks
    assert type(m._mgr) is not LazyBlockManager


M = 150_000
_r = np.random.default_rng(9)
E = pd.DataFrame({"a": _r.random(M), "b": _r.normal(size=M), "k": _r.integers(-5, 5, M), "g": _r.integers(0, 9, M)})
E.loc[_r.random(M) < 0.1, "a"] = np.nan
E["empty"] = np.nan
E2 = E.set_index(pd.Index(_r.permutation(M)))


def reused(d):
    t = d["a"] * d["b"]
    u, v = t + 1, t * 2
    return pd.concat([u, v, t, t * t], axis=1)


def long_chain(d):
    s = d["b"]
    for i in range(40):
        s = s * 0.5 + d["a"] - i
    return s


def written_after(d):
    d = d.copy()
    s = d["a"] + d["b"]
    d.loc[5:900, "a"] = 77.0
    d["b"] = 0.0
    return s


def result_written(d):
    s = d["a"] + d["b"]
    t = s * 2
    s.iloc[3] = 5.0
    return pd.concat([s, t], axis=1)


arithmetic = {
    "add": lambda d: d["a"] + d["b"],
    "chain": lambda d: (d["a"] * 2.5 + d["b"]) / 3 - 1,
    "swapped": lambda d: 1 / (2 - d["a"]) + 3 * d["b"],
    "ints": lambda d: d["k"] * 1.5 + d["g"],
    "int_only": lambda d: d["k"] * 2 + d["g"],
    "int_div": lambda d: d["k"] / d["g"],
    "int_div_scalar": lambda d: 1 / d["k"],
    "big_int": lambda d: d["a"] + (2**53 + 1),
    "np_scalar": lambda d: d["a"] * np.float64(2) + np.int64(3),
    "bool_scalar": lambda d: d["a"] + True,
    "mean": lambda d: (d["a"] * 2.5 + d["b"]).mean(),
    "sum": lambda d: (d["a"] - d["b"]).sum(),
    "sum_skipna": lambda d: (d["a"] - d["b"]).sum(skipna=False),
    "mean_skipna": lambda d: (d["b"] - 0.5).mean(skipna=False),
    "sum_min_count": lambda d: (d["a"] - d["b"]).sum(min_count=M),
    "sum_empty": lambda d: (d["empty"] + 1).sum(),
    "mean_empty": lambda d: (d["empty"] + 1).mean(),
    "mean_inf": lambda d: (1 / d["k"]).mean(),
    "std": lambda d: (d["a"] - d["b"]).std(),
    "max": lambda d: (d["a"] - d["b"]).max(),
    "sum_twice": lambda d: (lambda s: (s.sum(), s.sum(), s.mean(), s.max()))(d["b"] * 3),
    "compare": lambda d: d["a"] * 2 > d["b"] + 0.5,
    "compare_scalar": lambda d: d["a"] * 2 >= 1,
    "compare_eq": lambda d: (d["a"] * 0 + 1) == 1,
    "compare_other": lambda d: d["a"] * 2 > d["b"].rename("b2").reset_index(drop=True),
    "mask": lambda d: d[(d["a"] * 2 > 1) & (d["b"] - d["a"] < 0)],
    "lazy_columns": lambda d: (lambda x: (x["a"] * x["b"] + x["k"] * 0.5))(d[d["b"] > 0]),
    "lazy_groupby": lambda d: (d["a"] * d["b"]).groupby(d["g"]).sum(),
    "assign": lambda d: d.assign(r=d["a"] * d["b"] + 1)[["r", "g"]].groupby("g").mean(),
    "reused": reused,
    "long_chain": long_chain,
    "written_after": written_after,
    "result_written": result_written,
    "misaligned": lambda d: d["a"] + d["b"].iloc[::-1],
    "shorter": lambda d: d["a"] + d["b"].iloc[:100],
    "names": lambda d: (d["a"] + d["a"]).name == "a" and (d["a"] + d["b"]).name is None,
    "frame": lambda d: pd.DataFrame({"x": d["a"] + 1, "y": d["b"] * 2}),
    "pickle": lambda d: pickle.loads(pickle.dumps(d["a"] + 1)),
    "deepcopy": lambda d: copy.deepcopy(d["a"] + 1),
    "views": lambda d: (d["a"] + 1).copy(deep=False).rename("z"),
    "dtype": lambda d: str((d["a"] + 1).dtype) + str((d["k"] / 2).shape),
    "numpy": lambda d: np.sqrt(d["b"] * d["b"]),
    "to_numpy": lambda d: (d["a"] + 1).to_numpy(),
    "where": lambda d: (d["a"] + 1).where(d["b"] > 0),
    "rolling": lambda d: (d["a"] + 1).rolling(3).sum(),
    "array": lambda d: d["a"] + np.arange(M),
    "text": lambda d: d["a"] + "x",
    "head": lambda d: (d["a"] + 1).head(),
    "row": lambda d: (d["a"] + 1).iloc[7],
    "attrs": lambda d: (d["a"] + 1).attrs,
    "neg": lambda d: -(d["a"] + 1),
    "iadd": lambda d: operator.iadd(d["a"].copy(), 1.0) + d["a"],
    "cumsum": lambda d: (d["a"] * 2).cumsum(),
    "describe": lambda d: (d["a"] * 2).describe(),
}


# ---------------------------------------------------------------------------
# Filters, sorts and group-bys that are answered without making the frame
# ---------------------------------------------------------------------------
F = E.assign(few=E["g"], wide=_r.integers(0, 40_000, M), big=_r.integers(-(2**62), 2**62, M), t=_r.integers(0, 3, M) * 0.5)
G = F.set_index(pd.Index(_r.permutation(M) + 5, name="few2"))
SIDE = pd.DataFrame({"wide": _r.permutation(50_000)[:30_000], "w": _r.integers(0, 7, 30_000), "v": _r.random(30_000)})


WORDS = np.array(["é" * 20, "b", None, "", "word"], dtype=object)[_r.integers(0, 5, M)]
MIXED = np.array([(1, 2), 3.5, None, "x"], dtype=object)[_r.integers(0, 4, M)]
T = F.assign(s=pd.array(WORDS, dtype="str"), s2=pd.array(WORDS, dtype="string"), o=MIXED, o2=MIXED[::-1])


def outlier(at, value):
    def make():
        d = F.copy()
        d.loc[at, "few"] = value
        return d[d["b"] > -9]

    return make


frames = {
    "mask": lambda: F[F["b"] > 0.1],
    "mask_text": lambda: T[T["b"] > 0.1],
    "mask_text_twice": lambda: (lambda d: d[d["a"] < 0.8])(T[T["b"] > -0.5]),
    "mask_index": lambda: G[G["b"] > 0.1],
    "mask_twice": lambda: (lambda d: d[d["a"] < 0.8])(F[F["b"] > -0.5]),
    "mask_thrice": lambda: (lambda d: d[(d["a"] < 0.8) & (d["k"] != 2)])((lambda d: d[d["b"] * 2 < 1])(G[G["b"] > -1])),
    "mask_or": lambda: (lambda d: d[(d["a"] < 0.2) | (d["k"] == 2)])(F[F["b"] > -0.5]),
    "mask_mixed": lambda: (lambda d: d[(d["a"] < 0.8) & d["k"].isin([1, 2, 3])])(F[F["b"] > -0.5]),
    "sort": lambda: F.sort_values("b"),
    "sort_down": lambda: G.sort_values("b", ascending=False),
    "sort_nan": lambda: G.sort_values("a", na_position="first"),
    "sort_nan_last": lambda: F.sort_values("a", ascending=False),
    "sort_ties": lambda: G.sort_values("t"),
    "sort_ties_down": lambda: F.sort_values("few", ascending=False, ignore_index=True),
    "sort_big": lambda: G.sort_values("big"),
    "sort_twice": lambda: F.sort_values("b").sort_values("few"),
    "mask_sort": lambda: G[G["b"] > 0].sort_values("a"),
    "sort_mask": lambda: (lambda d: d[d["a"] > 0.5])(F.sort_values("b")),
    "merge": lambda: F.merge(SIDE, on="wide"),
    "merge_left": lambda: F.merge(SIDE, on="wide", how="left"),
    "mask_merge": lambda: F[F["b"] > 0].merge(SIDE, on="wide", how="left"),
    "negative": lambda: F.assign(few=F["few"] - 100)[lambda d: d["b"] > 0],
    "outlier_first": outlier(0, 9_000_000_000),
    "outlier_middle": outlier(M // 2 + 1, -9_000_000_000),
    "outlier_last": outlier(M - 1, 2**63 - 1),
    "outlier_small": outlier(M // 3 + 1, 300),
    "outlier_least": outlier(M // 3 + 1, -(2**63)),
}


def new_column(d):
    d["r"] = d["a"] * d["b"] + d["k"]
    return d


def grouped_then_changed(d):
    g = d.groupby("few")
    d["few"] = 1
    d["a"] = 2.0
    return g["a"].sum()


def grouped_then_added(d):
    g = d.groupby("few")
    d["new"] = 2.0
    return g["new"].sum()


def grouped_then_made(d):
    g = d.groupby("few")
    d.isna()
    return g["b"].sum()


def named_index(d):
    d.index.name = "changed"
    return d.head(3)


def index_apart(d):
    s, e = d["a"], d.copy()
    d.index.name = "x"
    return str((s.index.name, e.index.name, d.index.name))


actions = {
    **{f"by_{how}": (lambda how: lambda d: getattr(d.groupby("few")["b"], how)())(how) for how in
       ("sum", "mean", "min", "max", "first", "last", "median", "std", "count", "size", "nunique")},
    **{f"by_int_{how}": (lambda how: lambda d: getattr(d.groupby("few")["big"], how)())(how) for how in
       ("sum", "mean", "min", "max")},
    **{f"by_two_{how}": (lambda how: lambda d: getattr(d.groupby("few")[["a", "k"]], how)())(how) for how in
       ("sum", "mean", "min", "max")},
    "by_all": lambda d: d.groupby("few").sum(),
    "by_wide": lambda d: d.groupby("wide")["a"].mean(),
    "by_big": lambda d: d.groupby("big")["a"].max(),
    "by_empty": lambda d: d.groupby("few")["empty"].sum(),
    "by_empty_min": lambda d: d.groupby("few")[["empty", "a"]].min(),
    "by_float": lambda d: d.groupby("t")["a"].sum(),
    "by_list": lambda d: d.groupby(["few"])["a"].sum(),
    "by_no_index": lambda d: d.groupby("few", as_index=False)["a"].sum(),
    "by_missing": lambda d: d.groupby("nope")["a"].sum(),
    "by_missing_value": lambda d: d.groupby("few")["nope"].sum(),
    "by_min_count": lambda d: d.groupby("few")["a"].sum(min_count=10**6),
    "by_agg": lambda d: d.groupby("few").agg({"a": "mean", "k": "max"}),
    "by_agg_name": lambda d: d.groupby("few")["a"].agg("sum"),
    "by_agg_many": lambda d: d.groupby("few")["a"].agg(["sum", "max"]),
    "by_attr": lambda d: d.groupby("few").a.sum(),
    "by_groups": lambda d: d.groupby("few").ngroups,
    "by_iter": lambda d: str([k for k, _ in d.groupby("few")]),
    "by_transform": lambda d: d.groupby("few")["a"].transform("mean"),
    "by_type": lambda d: str((type(d.groupby("few")).__name__, isinstance(d.groupby("few")["a"], pd.api.typing.SeriesGroupBy))),
    "by_expression": lambda d: new_column(d).groupby("few")["r"].sum(),
    "by_apply": lambda d: d.groupby("few")[["a"]].apply(lambda x: x["a"].max()),
    "by_key_itself": lambda d: d.groupby("few")["few"].sum(),
    "grouped_then_changed": grouped_then_changed,
    "grouped_then_added": grouped_then_added,
    "grouped_then_made": grouped_then_made,
    "new_column": lambda d: new_column(d).head(50),
    "new_column_sum": lambda d: new_column(d)["r"].sum(),
    "new_column_filter": lambda d: new_column(d)[lambda x: x["r"] > 1].groupby("few")["r"].mean(),
    "new_column_replaces": lambda d: d.assign(z=1).pipe(lambda x: (x.__setitem__("few", x["a"] + 1), x)[1]),
    **{f"sum_{c}": (lambda c: lambda d: d[c].sum())(c) for c in ("a", "b", "k", "big", "empty")},
    **{f"{how}_{c}": (lambda how, c: lambda d: getattr(d[c], how)())(how, c) for how in ("mean", "min", "max")
       for c in ("a", "big", "empty")},
    "sum_skipna": lambda d: d["a"].sum(skipna=False),
    "sum_twice": lambda d: (d["a"].sum(), d["a"].sum(), d["a"].mean(), d["a"].max()),
    "frame_sum": lambda d: d[["few", "a"]].sum(),
    "frame_sum_ints": lambda d: d[["few", "big"]].sum(),
    "frame_mean": lambda d: d[["a", "b"]].mean(),
    "frame_max": lambda d: d.max(),
    "arithmetic": lambda d: (d["a"] * 2 + d["b"]).sum(),
    "arithmetic_column": lambda d: d["a"] * 2 + d["k"],
    "compare": lambda d: d["a"] * 2 > d["b"],
    "compare_big": lambda d: d["big"] > 2**62 - 1,
    "compare_int_float": lambda d: d["k"] > 0.5,
    "compare_float_int": lambda d: d["a"] <= 1,
    "compare_not": lambda d: ~(d["a"] > 0.5),
    "compare_sum": lambda d: (d["a"] > 0.5).sum(),
    "compare_and": lambda d: (d["a"] > 0.5) & (d["b"] < 0.5),
    "compare_and_plain": lambda d: (d["a"] > 0.5) & True,
    "head": lambda d: d.head(100),
    "head_zero": lambda d: d.head(0),
    "head_back": lambda d: d.head(-5),
    "head_most": lambda d: d.head(len(d) - 1),
    "iloc_head": lambda d: d.iloc[:7],
    "head_column": lambda d: d["a"].head(9),
    "head_after_read": lambda d: (d["a"].max(), d["a"]._values, d.head(3))[2],
    "tail": lambda d: d.tail(4),
    "whole": lambda d: d,
    "index": lambda d: d.index.to_series(),
    "len": lambda d: (len(d), *d.shape, len(d["a"]), d["a"].size),
    "columns": lambda d: str(list(d.columns)) + str(d.columns.name),
    "named_index": named_index,
    "index_apart": index_apart,
    "reset": lambda d: d.reset_index(drop=True),
    "sort_again": lambda d: d.sort_values("k", kind="stable").head(40),
    "sort_by_index_name": lambda d: d.sort_values("few2").head(4),
    "loc_label": lambda d: d.loc[d.index[7]],
    "align": lambda d: (d["a"] + F["a"]).sum(),
}


def pending(shard, shards, count, bad):
    k = 0
    for made, make in frames.items():
        for name, f in actions.items():
            k += 1
            if k % shards != shard:
                continue
            count += 1
            tp.install(fast=False)
            expected = run(f, make)
            tp.install(fast=True)
            try:
                same(expected, run(f, make), CLOSE)
            except AssertionError as e:
                bad += 1
                print("BAD pending", made, name, str(e).replace("\n", " ")[:300], flush=True)
    return count, bad


def set_cell(name, value):
    return lambda d: d.iloc.__setitem__((5, d.columns.get_loc(name)), value)


def change_names(names):
    return lambda d: setattr(d, "columns", names)


# What a program may do to a frame between groupby(), [] and the aggregation.
changes = {
    "nothing": lambda d: None,
    "cell": set_cell("a", 1e6),
    "cells": lambda d: d.iloc.__setitem__((slice(0, 1000), 0), 1e6),
    "column": lambda d: d.__setitem__("a", 1.0),
    "key_cell": set_cell("few", 3),
    "key": lambda d: d.__setitem__("few", 7),
    "new": lambda d: d.__setitem__("new", 2.0),
    "index": lambda d: setattr(d, "index", d.index + 5),
    "delete": lambda d: d.__delitem__("a"),
    "delete_key": lambda d: d.__delitem__("few"),
    "swap": change_names(["b", "a", "few", "wide"]),
    "swap_keys": change_names(["a", "b", "wide", "few"]),
    "rename_key": change_names(["a", "b", "x", "wide"]),
}


def held_groups(shard, shards, count, bad):
    r = np.random.default_rng(8)
    n = fast_numbers.MIN_SCAN + 10_000  # whole frames wait from here on
    columns = {"a": r.random(n), "b": r.random(n), "few": r.integers(0, 50, n), "wide": r.integers(0, n, n)}
    picks = {"all": lambda g: g, "a": lambda g: g["a"], "[a]": lambda g: g[["a"]], "[b, a]": lambda g: g[["b", "a"]]}
    calls = {h: (lambda g, h=h: getattr(g, h)()) for h in ("sum", "std", "cumsum")}
    k = 0
    for made in ("whole", "filtered"):
        for name, change in changes.items():
            for when in ("before", "after"):
                for key in ("few", "wide"):
                    for pick_name, pick in picks.items():
                        k += 1
                        if k % shards != shard:
                            continue
                        for how, call in calls.items():

                            def f(d):
                                if made == "filtered":
                                    d = d[d["b"] > 0.3]
                                g = d.groupby(key)
                                if when == "before":
                                    change(d)
                                g = pick(g)
                                if when == "after":
                                    change(d)
                                return call(g)

                            count += 1
                            tp.install(fast=False)
                            expected = run(f, lambda: pd.DataFrame(columns))
                            tp.install(fast=True)
                            try:
                                same(expected, run(f, lambda: pd.DataFrame(columns)), CLOSE)
                            except AssertionError as e:
                                bad += 1
                                print("BAD held", made, name, when, key, pick_name, how, str(e).replace("\n", " ")[:200], flush=True)
    return count, bad


def mask_changes():
    """Changing the mask after the filter must not change the result."""
    tp.install(fast=True)

    def loc(m):
        m.loc[:] = False

    def item(m):
        m[5] = not m[5]

    def inplace(m):
        m ^= True

    ok = True
    for change in (loc, item, inplace, lambda m: m.iloc.__setitem__(slice(0, 9), True),
                   lambda m: m.mask(m, False, inplace=True), lambda m: m.replace(True, False, inplace=True)):
        m = F["b"] > 0.1
        expected = F["b"].to_numpy()[m.to_numpy()].copy()
        d = F[m]
        change(m)
        ok = ok and np.array_equal(d["b"].to_numpy(), expected) and len(d) == len(expected)
        ok = ok and np.array_equal(d.index.to_numpy(), np.flatnonzero(F["b"].to_numpy() > 0.1))
    memory = F["b"].to_numpy() > 0.1  # the caller's own array, not a pandas one
    for m in (memory, pd.Series(memory, copy=False)):
        memory[:] = F["b"].to_numpy() > 0.1
        d = F[m]
        memory[:] = False
        ok = ok and np.array_equal(d["b"].to_numpy(), F["b"].to_numpy()[F["b"].to_numpy() > 0.1])
    return ok


def references():
    """A filter must count its references to objects exactly."""
    tp.install(fast=True)
    objects = [object() for _ in range(700)]
    d = pd.DataFrame({"a": np.arange(M), "o": pd.Series(objects * (M // 700 + 1), dtype=object)[:M]})
    before = [sys.getrefcount(o) for o in objects]
    kept = d[d["a"] % 3 == 0]
    held = kept["o"].to_numpy()
    after = [sys.getrefcount(o) for o in objects]
    counts = [0] * 700
    for i in range(0, M, 3):
        counts[i % 700] += 1
    ok = [y - x for x, y in zip(before, after)] == counts
    del kept, held
    ok = ok and [sys.getrefcount(o) for o in objects] == before
    return ok


def main(shard, shards):
    tp.install(strict=True)
    gc.collect()  # garbage that still refers to a column keeps work on it from waiting
    before = sources()
    bad = count = 0
    for k, (made, make) in enumerate(makers.items()):
        if k % shards != shard:
            continue
        for name, f in ops.items():
            count += 1
            tp.install(fast=False)
            expected = run(f, make)
            tp.install(fast=True)
            try:
                same(expected, run(f, make))
            except AssertionError as e:
                bad += 1
                print("BAD", made, name, str(e).replace("\n", " ")[:300], flush=True)
    for k, (name, f) in enumerate(arithmetic.items()):
        for d in (E, E2):
            if k % shards != shard:
                continue
            count += 1
            tp.install(fast=False)
            expected = run(f, lambda: d)
            tp.install(fast=True)
            try:
                same(expected, run(f, lambda: d))
            except AssertionError as e:
                bad += 1
                print("BAD arithmetic", name, str(e).replace("\n", " ")[:300], flush=True)
    count, bad = pending(shard, shards, count, bad)
    count, bad = held_groups(shard, shards, count, bad)
    for check in (references, mask_changes):
        count += 1
        if not check():
            bad += 1
            print("BAD", check.__name__, flush=True)
    for x, y in zip(before, [D, D2, DIM, DUP]):
        same(x, y)
    if shard == 0:
        stays_lazy()
        bad += writes_stay_out()
    print(f"{count} cases, {bad} bad")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main(*(int(x) for x in (sys.argv[1:3] or ("0", "1")))))
