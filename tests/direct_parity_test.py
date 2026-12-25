"""describe, pivot_table, crosstab, get_dummies and value_counts on tables of
many shapes and sizes, each with and without acceleration (parity.py). Up to
2^15 rows the results are the same bit for bit."""
import sys
import warnings

import numpy as np
import pandas as pd

from parity import APPROX, EXACT, attempts, case, main
from tables import table

inputs = []


def renamed_after(x):
    """A name given to the axis of a result stays out of the source."""
    total, gone = x.sum(numeric_only=True), x.isna()
    total.index.name = "changed"
    gone.columns.name = "changed too"
    return x.columns.name, total, gone


plain = ["id", "f", "fn", "small", "text", "sex", "gaps", "flag", "few", "wide", "none", "cat"]
for n in (0, 1, 2, 3, 7, 10, 100, 129, 891, 5_000, 32_768, 70_000):
    t = table(n, n)
    inputs.append(t)
    exact = EXACT if n <= 1 << 15 else APPROX
    used = lambda name, enough=2: (name,) if n >= enough else ()  # noqa: E731

    # Calls that must reach a native one by one, the others in bundles by their first word.
    bundles = {}

    def add(name, fn, *native, exact=exact, n=n, bundles=bundles):
        if native and n in (10, 5_000, 70_000):
            case(f"{name} {n}", fn, *native, exact=exact)
        else:
            bundles.setdefault(name.split()[0], []).append((name, fn))

    # --- describe ------------------------------------------------------------
    for name in t:
        add(f"describe {name}", lambda t=t, name=name: t[name].describe(), exact=exact)
    for name in ("f", "fn", "small", "neg", "few", "none"):
        add(f"describe used {name}", lambda t=t, name=name: t[name].describe(), *used("describe", 1))
    add("describe frame", lambda t=t: t[plain].describe(), *used("describe", 1))
    add("describe other order", lambda t=t: t[["wide", "sex", "small", "f", "id", "flag", "fn"]].describe(), *used("describe", 1))
    add("describe shares", lambda t=t: t[["f", "fn", "small"]].describe(percentiles=[0.9, 0.01, 1 / 3]), *used("describe", 1))
    add("describe ends", lambda t=t: t[["f", "fn", "small"]].describe(percentiles=[0, 1]), *used("describe", 1))
    add("describe no shares", lambda t=t: t[["f", "small"]].describe(percentiles=[]), *used("describe", 1))
    add("describe array of shares", lambda t=t: t["f"].describe(percentiles=np.array([0.2])), *used("describe", 1))
    add("describe strided", lambda t=t: pd.DataFrame(t[["f", "fn", "wide"]].to_numpy(copy=True)).describe(), *used("describe", 1))
    add("describe strided column", lambda t=t: pd.DataFrame(t[["f", "fn", "wide"]].to_numpy(copy=True))[1].describe(), *used("describe", 1))
    add("describe reversed", lambda t=t: t[["f", "fn"]][::-1].describe(), *used("describe", 1))
    add("describe labels", lambda t=t: t[["f", "small"]].rename_axis(columns="what").describe(), *used("describe", 1))
    add("describe twice the name", lambda t=t: pd.concat([t[["f", "small"]], t[["f", "text"]]], axis=1).describe(), *used("describe", 1))
    add("describe levels", lambda t=t: t[["f", "small"]].set_axis(pd.MultiIndex.from_tuples([("x", 1), ("y", 2)], names=["p", None]), axis=1).describe())
    for columns in (["f", "zeros"], ["f", "inf"], ["f", "big"], ["f", "when"], ["f", "i32"], ["f", "f32"], ["f", "Int"], ["text", "sex"], ["flag", "text"], ["f", "obj"], ["f", "band"]):
        add(f"describe with {columns[1]}", lambda t=t, columns=columns: t[columns].describe())
    add("describe all", lambda t=t: t[["f", "text"]].describe(include="all"))
    add("describe include", lambda t=t: t[["f", "text", "small"]].describe(include=[np.number]))
    add("describe exclude", lambda t=t: t[["f", "text", "small"]].describe(exclude="number"))
    for shares in ([0.5, 0.5], [1.5], "a", 0.5, [[0.5]], [None], (0.2, 0.4)):
        add(f"describe odd {shares}", lambda t=t, shares=shares: t["f"].describe(percentiles=shares))

    # --- pivot_table ---------------------------------------------------------
    for how in ("mean", "sum", "min", "max", "count", "size", "median", "std", "first", len, np.mean, ["mean", "sum"]):
        native = used("pivot_table") if type(how) is str and how in ("mean", "sum", "min", "max") else ()
        for values in ("f", "small"):
            add(f"pivot {how} {values}", lambda t=t, how=how, values=values: t.pivot_table(values, "sex", "small" if values == "f" else "text", aggfunc=how), *native)
        for values in ("fn", "gone", "none", "inf", "wide", "big", "flag", "i32", "f32", "Int", "when", "text", "zeros"):
            add(f"pivot {how} {values}", lambda t=t, how=how, values=values: t.pivot_table(values, "sex", "text", aggfunc=how))
    for down in ("small", "few", "gaps", "gone", "names", "flag", "cat", "band", "obj", "i32", "when", "none", "zeros", "big"):
        for across in ("text", "gaps", "few", "cat", "zeros"):
            for how in ("mean", "sum"):
                add(f"pivot by {down} {across} {how}", lambda t=t, down=down, across=across, how=how: t.pivot_table("f", down, across, aggfunc=how))
                add(f"pivot gone by {down} {across} {how}", lambda t=t, down=down, across=across, how=how: t.pivot_table("gone", down, across, aggfunc=how))
    add("pivot lists", lambda t=t: t.pivot_table("f", index=["sex"], columns=["text"]), *used("pivot_table"))
    add("pivot list of values", lambda t=t: t.pivot_table(["f"], index="sex", columns="text"))
    add("pivot two", lambda t=t: t.pivot_table("f", index=["sex", "small"], columns="text"))
    add("pivot index only", lambda t=t: t.pivot_table("f", index="sex"))
    add("pivot columns only", lambda t=t: t.pivot_table("f", columns="sex"))
    add("pivot fill", lambda t=t: t.pivot_table("f", "text", "gaps", fill_value=0))
    add("pivot margins", lambda t=t: t.pivot_table("f", "text", "gaps", margins=True))
    add("pivot keep", lambda t=t: t.pivot_table("f", "text", "gaps", dropna=False))
    add("pivot unsorted", lambda t=t: t.pivot_table("f", "text", "sex", sort=False))
    add("pivot same", lambda t=t: t.pivot_table("f", "text", "text"))
    add("pivot values as key", lambda t=t: t.pivot_table("small", "small", "text"))
    add("pivot no column", lambda t=t: t.pivot_table("nothing", "small", "text"))
    add("pivot no key", lambda t=t: t.pivot_table("f", "nothing", "text"))
    add("pivot function", lambda t=t: pd.pivot_table(t, values="f", index="sex", columns="small"), *used("pivot_table"))
    add("pivot numbered", lambda t=t: t[["f", "small", "text"]].set_axis([0, 1, 2], axis=1).pivot_table(0, 1, 2), *used("pivot_table"))
    add("pivot written to", lambda t=t: t.pivot_table("f", "sex", "small").assign(x=1), *used("pivot_table"))

    # --- crosstab ------------------------------------------------------------
    for down in ("small", "few", "gaps", "gone", "names", "flag", "cat", "band", "obj", "i32", "when", "none", "zeros", "text"):
        for across in ("sex", "gaps", "small", "band", "few"):
            native = used("crosstab", 10) if down in ("small", "few", "text") and across in ("sex", "small") else ()
            add(f"crosstab {down} {across}", lambda t=t, down=down, across=across: pd.crosstab(t[down], t[across]), *native)
    for normalize in (True, "all", "index", "columns", 0, 1, "nothing", 7):
        add(f"crosstab normalize {normalize}", lambda t=t, normalize=normalize: pd.crosstab(t["text"], t["sex"], normalize=normalize))
        add(f"crosstab normalize margins {normalize}", lambda t=t, normalize=normalize: pd.crosstab(t["text"], t["sex"], normalize=normalize, margins=True))
    add("crosstab margins", lambda t=t: pd.crosstab(t["text"], t["sex"], margins=True))
    add("crosstab names", lambda t=t: pd.crosstab(t["text"], t["sex"], rownames=["a"], colnames=["b"]))
    add("crosstab no names", lambda t=t: pd.crosstab(t["text"].rename(None), t["sex"].rename(None)), *used("crosstab", 1))
    add("crosstab same name", lambda t=t: pd.crosstab(t["text"].rename("x"), t["sex"].rename("x")), *used("crosstab", 1))
    add("crosstab itself", lambda t=t: pd.crosstab(t["text"], t["text"]), *used("crosstab", 1))
    add("crosstab arrays", lambda t=t: pd.crosstab(t["text"].to_numpy(), t["sex"].to_numpy()))
    add("crosstab two", lambda t=t: pd.crosstab([t["text"], t["small"]], t["sex"]))
    add("crosstab values", lambda t=t: pd.crosstab(t["text"], t["sex"], values=t["f"], aggfunc="mean"))
    add("crosstab keep", lambda t=t: pd.crosstab(t["text"], t["sex"], dropna=False))
    add("crosstab other index", lambda t=t: pd.crosstab(t["text"], t["sex"][::-1]))
    add("crosstab part", lambda t=t: pd.crosstab(t["text"][: len(t) // 2], t["sex"]))
    add("crosstab equal rows", lambda t=t: pd.crosstab(t["text"].set_axis(np.ones(len(t))), t["sex"].set_axis(np.ones(len(t)))))
    ones = pd.Index(np.ones(n))
    add("crosstab same rows", lambda t=t, ones=ones: pd.crosstab(t["text"].set_axis(ones), t["sex"].set_axis(ones)), *used("crosstab", 1))

    # --- cut and qcut ----------------------------------------------------------
    edges = {"whole": [0, 12, 18, 35, 60, 90], "parts": [0.0, 0.5, 14.5, 30.25], "one": [5, 40], "array": np.array([-np.inf, 10, 20, np.inf]), "wide": list(range(0, 200)), "many": list(np.linspace(0, 50, 129)), "equal": [0, 10, 10, 20], "falling": [3, 2, 1], "missing": [0, np.nan, 3], "same": [4, 4], "few": 4, "ten": 10, "zero": 0, "large": [0, 2**60], "text": ["a", "b"], "nothing": []}
    for key, bins in edges.items():
        size = bins if isinstance(bins, int) else len(bins) - 1
        for column in ("f", "id", "zeros", "gaps", "flag", "inf", "Int", "text", "none", "small") if key in ("whole", "parts", "few") else ("f", "id"):
            x = t[column]
            add(f"cut {key} {column}", lambda x=x, bins=bins: pd.cut(x, bins))
            names = [f"bin {k}" for k in range(max(size, 0))]
            for name, more in {"named": {"labels": names}, "left": {"right": False}, "lowest": {"include_lowest": True}, "left lowest": {"right": False, "include_lowest": True, "labels": names}, "numbers": {"labels": False}, "drop": {"duplicates": "drop"}, "bins": {"retbins": True, "labels": names}, "free": {"labels": names, "ordered": False}, "same names": {"labels": ["x"] * size, "ordered": False}, "same names in order": {"labels": ["x"] * size}, "too few": {"labels": names[1:]}, "other names": {"labels": list(range(max(size, 0)))}, "tuple": {"labels": tuple(names)}, "index": {"labels": pd.Index(names)}, "mixed": {"labels": [None, *names[1:]]}, "fine": {"precision": 1}, "odd": {"labels": True}, "odd duplicates": {"duplicates": "no"}}.items():
                add(f"cut {key} {column} {name}", lambda x=x, bins=bins, more=more: pd.cut(x, bins, **more))
            add(f"cut {key} {column} array", lambda x=x, bins=bins: pd.cut(x.to_numpy(), bins))
    for column in ("f", "id", "zeros", "gaps", "small", "inf"):
        x = t[column]
        for q in (4, 10, [0, 0.1, 0.9, 1]):
            add(f"cut quantiles {column} {q}", lambda x=x, q=q: (pd.qcut(x, q, duplicates="drop"), pd.qcut(x, q, labels=False, duplicates="drop", retbins=True)))
            if column != "zeros" or n < 50_000:  # which of 0.0 and -0.0 is the quantile is open
                add(f"cut quantiles {column} {q} unique", lambda x=x, q=q: pd.qcut(x, q))
    add("cut and group", lambda t=t: t.groupby(pd.cut(t["f"], [0, 10, 20, 90], labels=["a", "b", "c"]), observed=True)["id"].agg(["mean", "size"]))
    add("cut and group all", lambda t=t: t.groupby(pd.cut(t["f"], [0, 10, 20, 90, 1000]), observed=False)["id"].count())
    if n in (10, 5_000, 70_000):
        case(f"cut plain {n}", lambda t=t: pd.cut(t["f"], [0, 12, 18, 35], labels=["a", "b", "c"]), "cut")

    # --- totals and missing values ---------------------------------------------
    parts = {"all": t, "numbers": t[["f", "fn", "id", "small"]], "crossed": t[["id", "f", "small", "fn"]], "floats": t[["f", "fn", "none"]], "whole": t[["small", "id"]], "flags": t[["flag"]].assign(b=t["f"] > 20), "flags and numbers": t[["f", "flag", "id"]], "texts": t[["text", "gaps"]], "zeros": t[["zeros"]], "none": t[[]], "infinite": t[["inf", "f"]], "nullable": t[["Int", "f"]]}
    for part, x in parts.items():
        for name in ("sum", "mean", "min", "max", "median", "std", "var", "prod", "sem", "count", "any", "all", "nunique", "idxmax", "skew"):
            add(f"total {part} {name}", lambda x=x, name=name: getattr(x, name)())
            add(f"total {part} {name} numbers", lambda x=x, name=name: getattr(x, name)(numeric_only=True))
            add(f"total {part} {name} keep", lambda x=x, name=name: getattr(x, name)(skipna=False))
            add(f"total {part} {name} across", lambda x=x, name=name: getattr(x[:300], name)(axis=1))
            add(f"total {part} {name} whole", lambda x=x, name=name: getattr(x[:300], name)(axis=None))
        add(f"total {part} least", lambda x=x: x.sum(min_count=len(x) // 2))
        add(f"total {part} ddof", lambda x=x: x.std(ddof=0))
        add(f"total {part} isna", lambda x=x: (x.isna(), x.isnull(), x.notna(), x.isna().sum(), x.isna().mean(), x.isna().any(), x.isna().values.sum()))
        add(f"total {part} later", lambda x=x: renamed_after(x))
    add("total column", lambda t=t: ((t["f"] > 20).sum(), t["gaps"].isna().sum(), (t["f"] > 20).mean(), t["flag"].sum(min_count=1), t["flag"].sum(min_count=10**6)))

    for column in ("f", "fn", "id", "gaps", "none", "zeros", "inf", "text", "flag", "when", "Int", "cat", "i32", "small"):
        x = t[column] if column in t else t["f"].astype("float32")
        for k, value in enumerate((0, 0.0, -1.5, np.nan, None, 3, True, "x", 2**60, 2**70, np.float32(0.1), np.float64(2.5), np.int64(4), pd.NA, pd.NaT, pd.Timestamp("2020"), [1], {0: 5.0}, {}, pd.Series([1.0, 2.0]))):
            add(f"fill {column} {k}", lambda x=x, value=value: x.fillna(value))
        add(f"fill {column} median", lambda x=x: x.fillna(x.median()))
        add(f"fill {column} odd", lambda x=x: attempts([("limit", lambda: x.fillna(1.0, limit=2)), ("axis", lambda: x.fillna(1.0, axis=0)), ("axis 1", lambda: x.fillna(1.0, axis=1)), ("name", lambda: x.fillna(1.0, axis="index"))]))
        add(f"fill {column} apart", lambda x=x: written(lambda _: x.fillna(1)))
        add(f"fill {column} label", lambda x=x: (x.fillna(1).index.rename("other"), x.index.name))
        add(f"total {column} median", lambda x=x: (x.median(), x[:5].median(), x[:2].median(), x[:1].median(), x[:0].median(), type(x.median())))
        add(f"total {column} median keep", lambda x=x: x.median(skipna=False))
    add("total median warnings", lambda: (pd.Series([1e308, 1e308]).median(), pd.Series([np.inf, -np.inf]).median(), pd.Series([1e308, 1e308, 3]).median()))
    add("fill in place", lambda t=t: filled(t))

    # --- get_dummies ---------------------------------------------------------
    for name in ("text", "small", "few", "gaps", "gone", "cat", "band", "obj", "flag", "i32", "Int", "none", "when", "zeros"):
        if name == "when" and n > 1000:
            continue  # thousands of columns
        native = used("get_dummies", 10) if name in ("text", "small", "few", "gaps") else ()
        for more in ({}, {"drop_first": True}, {"dtype": int}, {"dtype": float}, {"dtype": "float32"}, {"prefix": "p"}, {"dummy_na": True}, {"prefix": "p", "prefix_sep": ".", "drop_first": True, "dtype": np.dtype("int8")}):
            quick = native if "dummy_na" not in more and more.get("dtype") != "float32" else ()
            add(f"dummies {name} {more}", lambda t=t, name=name, more=more: pd.get_dummies(t[name], **more), *quick)
            if "prefix" not in more:
                add(f"dummies frame {name} {more}", lambda t=t, name=name, more=more: pd.get_dummies(t[["f", name, "sex"]], columns=[name, "sex"], **more), *quick)
    three = ["small", "text", "gaps"]
    add("dummies frame", lambda t=t: pd.get_dummies(t[three]), *used("get_dummies", 10))
    add("dummies frame all", lambda t=t: pd.get_dummies(t[three], columns=three), *used("get_dummies", 10))
    add("dummies frame other order", lambda t=t: pd.get_dummies(t[three + ["f"]], columns=["gaps", "small"]), *used("get_dummies", 10))
    add("dummies frame kinds", lambda t=t: pd.get_dummies(t[["f", "text", "flag", "when", "small"]]), *used("get_dummies", 10))
    add("dummies frame categories", lambda t=t: pd.get_dummies(t[["f", "cat", "band", "text"]]))
    add("dummies frame texts", lambda t=t: pd.get_dummies(t[["text", "sex"]]), *used("get_dummies", 10))
    add("dummies frame prefix", lambda t=t: pd.get_dummies(t[["f", "text", "sex"]], prefix=["a", "b"]))
    add("dummies frame none", lambda t=t: pd.get_dummies(t[["f", "small"]]))
    add("dummies frame twice", lambda t=t: pd.get_dummies(t[["f", "text"]], columns=["text", "text"]))
    add("dummies frame no column", lambda t=t: pd.get_dummies(t[["f", "text"]], columns=["nothing"]))
    add("dummies sparse", lambda t=t: pd.get_dummies(t["text"], sparse=True))
    add("dummies object", lambda t=t: pd.get_dummies(t["text"], dtype=object))
    add("dummies list", lambda t=t: pd.get_dummies(list(t["text"])))
    add("dummies many", lambda t=t: pd.get_dummies(t["names"][:1000]))
    add("dummies names of columns", lambda t=t: pd.get_dummies(t[["f", "text"]].rename_axis(columns="what")))
    add("dummies index", lambda t=t: pd.get_dummies(t.set_index("when")[["f", "text"]]), *used("get_dummies", 10))

    # --- value_counts --------------------------------------------------------
    for name in t:
        for more in ({}, {"ascending": True}, {"normalize": True}, {"sort": False}, {"dropna": False}):
            quick = name in ("text", "gaps", "names") or (name in ("small", "few", "id") and n < 50_000)
            native = used("value_counts_direct", 1) if quick and "dropna" not in more else ()
            add(f"value_counts {name} {more}", lambda t=t, name=name, more=more: t[name].value_counts(**more), *native)
    add("value_counts bins", lambda t=t: t["f"].value_counts(bins=3))
    add("value_counts index", lambda t=t: pd.Index(t["text"]).value_counts())

    for name, calls in bundles.items():
        for k in range(0, len(calls), 40):
            # the totals of several columns take the ways of large tables earlier
            case(f"{name} {n} from {k}", lambda calls=calls[k : k + 40]: attempts(calls), exact=APPROX if name == "total" and n > 10_000 else exact)

# --- what the short ways must leave alone ------------------------------------
t = table(300, 5)


class Sub(pd.DataFrame):
    @property
    def _constructor(self):
        return Sub


def marked(f):
    x = t[["f", "small", "text", "sex"]].copy()
    x.attrs["source"] = "here"
    result = f(x)
    return result, tuple(sorted(result.attrs.items()))


def strict(f):
    result = f(t[["f", "small", "text", "sex"]].set_flags(allows_duplicate_labels=False))
    return result, result.flags.allows_duplicate_labels


def kept(f):
    result = f(Sub(t[["f", "small", "text", "sex"]]))
    return pd.DataFrame(result), type(result).__name__


ways = {
    "describe": lambda x: x.describe(),
    "pivot": lambda x: x.pivot_table("f", "sex", "small"),
    "crosstab": lambda x: pd.crosstab(x["sex"], x["small"]),
    "dummies": lambda x: pd.get_dummies(x),
    "value_counts": lambda x: x["text"].value_counts(),
}
for name, way in ways.items():
    case(f"attrs {name}", lambda way=way: marked(way))
    case(f"flags {name}", lambda way=way: strict(way))
    case(f"subclass {name}", lambda way=way: kept(way))


def renamed_statistics():
    """The names of one result are not those of the next."""
    first = t["f"].describe()
    first.index.name = "x"
    return first, t["f"].describe()


def filled(t):
    x = t["fn"].copy()
    y = x
    x.fillna(0.5, inplace=True)
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        t["fn"].fillna(0.5, inplace=True)  # a warning: this fills a copy
        y.fillna(1.5, inplace=True)
    return x, y, [w.category.__name__ for w in log]


def written(way):
    """A write to a result reaches nothing else."""
    first = way(t)
    for k in range(first.shape[1]) if first.ndim == 2 else [0]:
        if first.ndim == 2:
            first.iloc[0, k] = 1
        else:
            first.iloc[0] = 1
    return first, way(t)


case("describe names", renamed_statistics, "describe")
for name in ("describe", "pivot", "crosstab", "value_counts"):
    case(f"write {name}", lambda name=name: written(ways[name]))
case("write dummies", lambda: written(lambda x: pd.get_dummies(x["text"])))
case("empty frame", lambda: pd.DataFrame().describe())
case("no columns", lambda: pd.DataFrame(index=[1, 2]).describe())
case("pending", lambda: t[t["f"] > 20].describe())
case("pending numbers", lambda: t.loc[t["f"] > 20, ["f", "id"]].describe(), "describe")
inputs.append(t)

if __name__ == "__main__":
    sys.exit(main(*inputs))
