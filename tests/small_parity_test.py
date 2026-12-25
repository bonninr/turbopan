"""Tables of a few rows up to some thousand: selections, duplicates, ranks,
casts and totals that skip the general steps of pandas."""
import sys

import numpy as np
import pandas as pd
from parity import APPROX, attempts, case, main
from tables import table

SIZES = [0, 1, 2, 3, 7, 17, 130, 891, 5_000, 33_000, 70_000]
NUMBERS = ["id", "f", "fn", "small", "neg", "few", "zeros", "wide", "none", "inf", "big", "gone", "i32", "f32", "flag"]
OTHERS = ["text", "sex", "gaps", "names", "cat", "band", "when", "obj", "Int"]
inputs = []


def indexed(t, how):
    n = len(t)
    if how == "text":
        return t.set_axis([f"r{k % 7}" for k in range(n)]).rename_axis("key")
    if how == "dates":
        return t.set_axis(pd.date_range("2020-01-01", periods=n, freq="h"))
    if how == "pairs":
        return t.set_axis(pd.MultiIndex.from_arrays([np.arange(n) // 3, np.arange(n) % 3], names=["a", None]))
    return t


def group(name, n, calls, exact=True):
    for k in range(0, len(calls), 60):
        case(f"{name} {n} from {k}", lambda calls=calls[k : k + 60]: attempts(calls), exact=exact)


def written(t, column, mask):
    """A selection does not share the memory of its source."""
    x = t[mask]
    y = x.copy()
    x.loc[x.index[:1], column] = x[column].iloc[-1:].max() if len(x) else 0
    return y, x, t[column]


for n in SIZES:
    base = table(n, n + 3)
    base.attrs = {}
    inputs.append(base)
    for how in ("range", "text", "dates", "pairs") if n in (3, 130, 891) else ("range",):
        t = indexed(base, how)
        masks = {"some": t["f"] > 25, "none": t["f"] > 1e9, "all": t["id"] >= 0, "first": t["id"] == 0, "array": (t["small"] == 2).to_numpy(), "list": (t["small"] == 2).tolist(), "Int": t["Int"] > 1, "object": (t["f"] > 25).astype(object)}
        calls = []
        for m, mask in masks.items():
            calls += [
                (f"{m} frame", lambda t=t, mask=mask: t[mask]),
                (f"{m} numbers", lambda t=t, mask=mask: t[["f", "id", "flag"]][mask]),
                (f"{m} loc", lambda t=t, mask=mask: t.loc[mask]),
                (f"{m} loc column", lambda t=t, mask=mask: (t.loc[mask, "f"], t.loc[mask, ["text", "f"]])),
                (f"{m} columns", lambda t=t, mask=mask: tuple(t[c][mask] for c in NUMBERS + OTHERS)),
                (f"{m} not", lambda t=t, mask=mask: t[~np.asarray(mask, dtype=bool)]),
                (f"{m} written", lambda t=t, mask=mask: written(t, "f", mask)),
            ]
        calls += [
            ("other rows", lambda t=t: t[t["f"].iloc[::-1] > 25]),
            ("short mask", lambda t=t: t[np.ones(len(t) + 1, dtype=bool)]),
            ("query", lambda t=t: t.query("f > 20 and small == 2")),
            ("dropna", lambda t=t: t.dropna()),
            ("dropna all", lambda t=t: t[["fn", "none", "gone"]].dropna(how="all")),
            ("dropna full", lambda t=t: t[["f", "id"]].dropna()),
            ("dropna bad", lambda t=t: t.dropna(subset=["fn", "nowhere"])),
            ("dropna reset", lambda t=t: t.dropna(subset=["fn"], ignore_index=True)),
            ("dropna thresh", lambda t=t: t.dropna(thresh=len(t.columns) - 2)),
            ("dropna Series", lambda t=t: tuple(t[c].dropna() for c in NUMBERS + OTHERS)),
        ]
        for subset in (["fn"], "gaps", ["fn", "gaps"], ["when"], ["cat", "Int"], ["f"], ["none"], ["band", "few"]):
            for more in ({}, {"how": "all"}):
                calls.append((f"dropna {subset} {more}", lambda t=t, subset=subset, more=more: t.dropna(subset=subset, **more)))
        for subset in (None, ["text"], ["text", "small"], ["sex", "gaps"], ["gone", "few"], ["zeros", "flag"], ["when", "cat"], ["names", "neg", "i32"], ["f32", "Int"], ["obj", "sex"], ["small", "small"], ["nowhere"], "text", ("text", "small")):
            for keep in ("first", "last", False):
                calls.append((f"duplicated {subset} {keep}", lambda t=t, subset=subset, keep=keep: t.duplicated(subset, keep=keep)))
                calls.append((f"drop_duplicates {subset} {keep}", lambda t=t, subset=subset, keep=keep: t.drop_duplicates(subset, keep=keep)))
        group(f"rows {how}", n, calls)

    t, calls = base, []
    for c in NUMBERS + OTHERS:
        x = t[c]
        for keep in ("first", "last", False):
            calls.append((f"{c} duplicated {keep}", lambda x=x, keep=keep: (x.duplicated(keep=keep), x.drop_duplicates(keep=keep))))
        for method in ("average", "min", "max", "first", "dense"):
            calls.append((f"{c} rank {method}", lambda x=x, method=method: x.rank(method=method)))
        calls += [
            (f"{c} rank down", lambda x=x: (x.rank(ascending=False), x.rank(pct=True), x.rank(na_option="bottom"))),
            (f"{c} unique", lambda x=x: (x.unique(), x.nunique(), x.nunique(dropna=False), x.value_counts(sort=False))),
            (f"{c} isin", lambda x=x: (x.isin([1, 2, 30]), x.isin(["Mr", "male"]), x.isin(x[:5]), x.isin([np.nan]), x.isin([None, "S"]), x.isin([]), x.isin([1.0, "x"]))),
            (f"{c} where", lambda x=x: (x.where(t["small"] == 2), x.mask(t["small"] == 2))),
            (f"{c} where 0", lambda x=x: x.where(t["small"] == 2, 0)),
            (f"{c} where other", lambda x=x: x.where(t["small"] == 2, x[::-1])),
            (f"{c} fillna", lambda x=x: x.fillna(x[:3].max() if len(x) else 0)),
            (f"{c} fillna 0", lambda x=x: x.fillna(0)),
        ]
        for to in (int, float, bool, "int64", "float64", "int32", "float32", str, "category", np.int64, "Int64", object):
            calls.append((f"{c} astype {to}", lambda x=x, to=to: x.astype(to)))
    calls += [
        ("rank frame", lambda: t[["f", "fn", "small"]].rank()),
        ("rank numbers", lambda: t[NUMBERS].rank(method="min", ascending=False)),
        ("sort two", lambda: t.sort_values(["small", "f"])),
        ("sort many", lambda: t.sort_values(["text", "gaps", "neg", "zeros", "fn"], ascending=[True, False, True, False, True])),
        ("sort first", lambda: t.sort_values(["gone", "gaps", "cat", "when"], na_position="first")),
        ("sort down", lambda: t.sort_values(["Int", "f32", "flag"], ascending=False, ignore_index=True)),
        ("astype frame", lambda: (t[["f", "id"]].astype(int), t[["small", "id"]].astype(float), t[["flag", "small"]].astype("float64"), t[["flag"]].astype(int))),
        ("astype gaps", lambda: t[["fn", "id"]].astype(int)),
        ("astype dict", lambda: t.astype({"small": float, "flag": int})),
        ("astype errors", lambda: t[["fn"]].astype(int, errors="ignore")),
        ("astype labels", lambda: labels_apart(t[["flag", "small"]].astype(float), t)),
        ("dates", lambda: (t["when"].dt.floor("D"), t["when"].dt.ceil("7h"), t["when"].dt.round("D"), t["when"].where(t["small"] == 1).dt.floor("D"))),
        ("dates bad", lambda: t["when"].dt.floor("ME")),
        ("where frame", lambda: (t[["f", "fn"]].where(t[["f", "fn"]] > 20), t[["f", "id"]].mask(t["small"] == 1, 0), t[["f", "id"]].where(t["small"] == 1, t[["id", "f"]].to_numpy()))),
    ]
    group("columns", n, calls)

    calls = []
    for key in ("small", "text", "gaps", "gone", "cat", ["sex", "small"], ["gaps", "gone"]):
        for more in ({}, {"sort": False}, {"dropna": False}, {"as_index": False}):
            g = lambda t=t, key=key, more=more: t.groupby(key, observed=True, **more)
            calls += [
                (f"{key} {more} ends", lambda g=g: (g().head(2), g().tail(1), g()["f"].head(1))),
                (f"{key} {more} cumcount", lambda g=g: (g().cumcount(), g().cumcount(ascending=False))),
                (f"{key} {more} nunique", lambda g=g: tuple(g()[c].nunique() for c in ("id", "few", "zeros", "names", "obj", "when", "band", "flag", "Int"))),
                (f"{key} {more} nunique all", lambda g=g: (g()["gaps"].nunique(dropna=False), g()[["small", "few"]].nunique())),
            ]
    group("groups", n, calls)

    calls = []
    for c in NUMBERS:
        x = t[c]
        for how in ("sum", "mean", "min", "max", "std", "var", "median", "sem", "prod"):
            calls.append((f"{c} {how}", lambda x=x, how=how: (getattr(x, how)(), getattr(x, how)(skipna=False), getattr(x[:0], how)(), getattr(x[:1], how)(), getattr(x[:9], how)(), getattr(x[::-2], how)())))
        calls += [
            (f"{c} counts", lambda x=x: (x.sum(min_count=1), x.sum(min_count=10**6), x.std(ddof=0), x.var(ddof=2), x.std(ddof=10**6))),
            (f"{c} numpy", lambda x=x: (np.mean(x), np.sum(x), np.max(x), np.std(x))),
            (f"{c} flags", lambda x=x: ((x > 1).mean(), (x > 1).sum(), (x > 1).std(), (x > 1).max(), x.isna().mean())),
        ]
    for part in (["f", "id"], ["f", "fn", "few"], ["f", "zeros"], ["small", "id"], ["inf", "f", "none"], NUMBERS, ["f"]):
        for how in ("sum", "mean", "min", "max", "std", "median"):
            calls.append((f"across {part} {how}", lambda part=part, how=how: (getattr(t[part], how)(axis=1), getattr(t[part], how)(axis=1, skipna=False))))
        calls.append((f"across {part} counts", lambda part=part: (t[part].sum(axis=1, min_count=2), t[part].mean(axis="columns"))))
    calls.append(("across numbers", lambda: t.sum(axis=1, numeric_only=True)))
    group("totals", n, calls, exact=True if n < 2**15 else APPROX)


def labels_apart(x, t):
    x.columns.name = "changed"
    return x, t.columns.name


t = inputs[7]
case("filter", lambda: t[t["f"] > 25], "filter_frame")
case("filter column", lambda: t["f"][t["f"] > 25], "filter")
case("loc", lambda: t.loc[t["f"] > 25, ["text"]], "loc_mask")
case("dropna", lambda: t.dropna(subset=["fn"]), "dropna")
case("duplicated", lambda: t.duplicated(["text", "small"]), "duplicated")
case("rank", lambda: t["f"].rank(), "rank")
case("sort", lambda: t.sort_values(["text", "f"]), "sort_multi")
case("isin", lambda: t["small"].isin([1, 2]), "isin")
case("floor", lambda: t["when"].dt.floor("D"), "round_times")
case("astype", lambda: t["f"].astype(int), "astype_small")
case("where", lambda: t["f"].where(t["f"] > 25), "block_where")
case("nunique", lambda: t.groupby("text")["small"].nunique(), "group_nunique")
case("head", lambda: t.groupby("text").head(2), "group_ends")
case("cumcount", lambda: t.groupby("text").cumcount(), "cumcount")
case("totals", lambda: (t["f"].sum(), t["fn"].mean(), t["f"].min(), t["id"].max(), t["fn"].std(), t["f"].var()), "sum_small", "mean_small", "min_small", "max_small", "std_small")
case("across", lambda: t[["f", "zeros"]].mean(axis=1), "mean_small")

if __name__ == "__main__":
    sys.exit(main(*inputs))
