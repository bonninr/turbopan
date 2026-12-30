"""Group by over tables of many sizes and kinds of keys, and calls of pandas
by name, each with and without acceleration (parity.py)."""
import inspect
import pickle
import sys

import numpy as np
import pandas as pd

from parity import APPROX, EXACT, attempts, case, main
from tables import table

inputs = []
HOWS = ["sum", "mean", "min", "max", "median", "std", "var", "first", "last", "prod", "count", "size", "nunique", "sem", "any", "all", "skew", "cumsum", "cumcount", "rank", "shift", "ngroup"]
KEYS = ["small", "text", "gaps", "few", "neg", "zeros", "gone", "names", "flag", "cat", "band", "obj", "i32", "f32", "Int", "when", "none", "big", "inf"]


def described(gb):
    """What a group by says of itself."""
    g = gb._grouper
    return g.result_index, g.ids, g.ngroups, tuple(g.names), tuple(p.codes for p in g.groupings), g.size(), tuple(gb.exclusions), g.has_dropped_na


for n in (0, 1, 2, 5, 10, 129, 891, 5_000, 70_000):
    t = table(n, 100 + n)
    inputs.append(t)
    exact = EXACT if n < 50_000 else APPROX
    ordered = t.sort_values(["text", "small"], kind="stable")
    odd = {"sort": {"sort": False}, "dropna": {"dropna": False}, "both": {"sort": False, "dropna": False}, "as_index": {"as_index": False}, "observed": {"observed": False}}

    def bundle(name, calls, n=n, exact=exact, size=40):
        for k in range(0, len(calls), size):
            case(f"{name} {n} from {k}", lambda calls=calls[k : k + size]: attempts(calls), exact=exact)

    calls = []
    for key in KEYS:
        for how in HOWS:
            calls.append((f"{key} {how}", lambda t=t, key=key, how=how: getattr(t.groupby(key)["fn"], how)()))
        for how in ("sum", "mean", "max", "last"):
            calls.append((f"{key} {how} int", lambda t=t, key=key, how=how: getattr(t.groupby(key)["id"], how)()))
            calls.append((f"{key} {how} ordered", lambda t=ordered, key=key, how=how: getattr(t.groupby(key)["fn"], how)()))
            calls.append((f"{key} {how} frame", lambda t=t, key=key, how=how: getattr(t.groupby(key)[["f", "id", "gone"]], how)()))
            for more, options in odd.items():
                calls.append((f"{key} {how} {more}", lambda t=t, key=key, how=how, options=options: getattr(t.groupby(key, **options)["fn"], how)()))
                calls.append((f"{key} {how} {more} frame", lambda t=t, key=key, how=how, options=options: getattr(t.groupby(key, **options)[["fn", "id"]], how)()))
        for t2, more in ((t, ""), (ordered, " ordered")):
            for name, fn in {
                "shift": lambda g: g.shift(), "shift back": lambda g: g.shift(-3), "diff": lambda g: g.diff(), "cumsum": lambda g: g.cumsum(),
                "describe": lambda g: g.describe(), "min": lambda g: g.min(), "prod": lambda g: g.prod(min_count=2),
            }.items():  # fmt: skip
                for column in ("fn", "id", "f", "when"):
                    if column != "when" or name in ("shift", "shift back", "diff", "min"):
                        calls.append((f"{key} {name} {column}{more}", lambda t=t2, key=key, fn=fn, column=column: fn(t[:20_000].groupby(key)[column])))
        calls.append((f"{key} level", lambda t=t, key=key: (lambda x: (x, *x.levels, *x.codes))(pd.MultiIndex.from_arrays([t[key], t["small"]]))))
        calls.append((f"{key} levels", lambda t=t, key=key: t[["f", "id"]].set_index([t[key], t["few"]]).sort_index(kind="stable")))
        calls.append((f"{key} is", lambda t=t, key=key: described(t.groupby(key))))
        calls.append((f"{key} is unsorted", lambda t=t, key=key: described(t.groupby(key, sort=False))))
        calls.append((f"{key} is with missing", lambda t=t, key=key: described(t.groupby(key, dropna=False))))
        calls.append((f"{key} series key", lambda t=t, key=key: t["f"].groupby(t[key]).sum()))
        calls.append((f"{key} index key", lambda t=t, key=key: t["f"].groupby(pd.Index(t[key])).sum()))
        calls.append((f"{key} array key", lambda t=t, key=key: t["f"].groupby(t[key].to_numpy()).sum()))
        calls.append((f"{key} own column", lambda t=t, key=key: t.groupby(key)[key].count()))
        calls.append((f"{key} groups", lambda t=t, key=key: {str(k): v for k, v in t[:200].groupby(key).groups.items()}.__repr__()))
        calls.append((f"{key} loop", lambda t=t, key=key: tuple((str(k), len(g)) for k, g in t[:200].groupby(key))))
    bundle("one key", calls, size=60)

    calls = []
    for pair in (["text", "small"], ["gaps", "few"], ["text", "cat"], ["when", "small"], ["small", "small"], ["names", "neg", "sex"], ["band", "text"], ["none", "text"]):
        for how in ("sum", "mean", "count", "size", "last", "std"):
            calls.append((f"{pair} {how}", lambda t=t, pair=pair, how=how: getattr(t.groupby(pair)["fn"], how)()))
            calls.append((f"{pair} {how} unsorted", lambda t=t, pair=pair, how=how: getattr(t.groupby(pair, sort=False)["fn"], how)()))
            calls.append((f"{pair} {how} plain", lambda t=t, pair=pair, how=how: getattr(t.groupby(pair, as_index=False)["fn"], how)()))
        calls.append((f"{pair} is", lambda t=t, pair=pair: described(t.groupby(pair))))
    bundle("keys", calls)

    calls = []
    for how in (["mean", "size"], ["sum"], ["min", "max", "count", "nunique"], ["mean", "mean"], ["first", "last"], [("a", "mean"), ("b", "max")], ["mean", len], [], ["nothing"], [np.sum], "mean", len, {"a": "mean"}, ["describe"], ["any"], ["cumsum"]):
        for values in ("f", "id", "text", "flag"):
            calls.append((f"agg {how} {values}", lambda t=t, how=how, values=values: t.groupby("text")[values].agg(how)))
            calls.append((f"agg {how} {values} plain", lambda t=t, how=how, values=values: t.groupby("small", as_index=False)[values].agg(how)))
        calls.append((f"agg {how} categories", lambda t=t, how=how: t.groupby("band", observed=True)["f"].agg(how)))
        calls.append((f"agg {how} all categories", lambda t=t, how=how: t.groupby("band", observed=False)["f"].agg(how)))
        calls.append((f"agg {how} frame", lambda t=t, how=how: t.groupby("text")[["f", "id"]].agg(how)))
    calls.append(("agg named", lambda t=t: t.groupby("text").agg(last=("when", "max"), kinds=("id", "nunique"), total=("f", "sum"))))
    calls.append(("agg dict", lambda t=t: t.groupby("text").agg({"f": ["mean", "std"], "id": "sum"})))
    calls.append(("agg options std", lambda t=t: t.groupby("text")["f"].std(ddof=0)))
    calls.append(("sum least", lambda t=t: t.groupby("gaps")["gone"].sum(min_count=1)))
    calls.append(("mean with missing", lambda t=t: t.groupby("text")["fn"].mean(skipna=False)))
    calls.append(("numbers only", lambda t=t: t.groupby("text")[["f", "sex", "id"]].mean(numeric_only=True)))
    calls.append(("numbers only wrong", lambda t=t: t.groupby("text")[["f", "id"]].mean(numeric_only=3)))
    calls.append(("not numbers", lambda t=t: t.groupby("text")[["f", "sex", "id"]].mean()))
    calls.append(("rest", lambda t=t: t[["text", "f", "id"]].groupby("text").mean()))
    calls.append(("reset", lambda t=t: t.groupby("text")["f"].mean().reset_index()))
    calls.append(("function", lambda t=t: t.groupby(lambda k: k % 3)["f"].mean()))
    calls.append(("dict", lambda t=t: t.groupby({0: "a", 1: "b"})["f"].mean()))
    calls.append(("level", lambda t=t: t.set_index("text").groupby(level=0)["f"].mean()))
    calls.append(("level by name", lambda t=t: t.set_index("text").groupby("text")["f"].mean()))
    calls.append(("name in both", lambda t=t: t.set_index("text", drop=False).groupby("text")["f"].mean()))
    calls.append(("no such key", lambda t=t: t.groupby("nothing")["f"].mean()))
    calls.append(("no such column", lambda t=t: t.groupby("text")["nothing"].mean()))
    calls.append(("two columns of a name", lambda t=t: pd.concat([t[["text", "f"]], t[["text"]]], axis=1).groupby("text")["f"].mean()))
    calls.append(("resample", lambda t=t: t.set_index("when").sort_index(kind="stable")[["f", "id"]].resample("7D").last()))
    calls.append(("resample column", lambda t=t: t.set_index("when").sort_index(kind="stable")["fn"].resample("ME").agg(["mean", "size"])))
    calls.append(("year std", lambda t=t: t.set_index("when")[["f", "id"]].groupby(t["when"].dt.year.to_numpy()).std()))
    calls.append(("transform", lambda t=t: t.groupby("text")["f"].transform("mean")))
    calls.append(("apply", lambda t=t: t.groupby("text")["f"].apply(lambda x: x.max() - x.min())))
    calls.append(("filter", lambda t=t: t.groupby("text")[["f"]].filter(lambda x: len(x) > 3)))
    bundle("several", calls)

    # --- a function for each column ----------------------------------------------
    calls = []
    asked = {
        "named": dict(last=("when", "max"), kinds=("id", "nunique"), total=("f", "sum"), rows=("f", "size"), mean=("f", "mean"), text=("names", "first")),
        "named as they are": dict(f=("f", "sum"), id=("id", "max")),
        "named twice": dict(a=("f", "sum"), b=("f", "sum"), c=("id", "max"), d=("f", "sum")),
        "named NamedAgg": dict(a=pd.NamedAgg("f", "median"), b=("id", "count")),
        "named NamedAgg with more": dict(a=pd.NamedAgg("f", lambda x, k: x.sum() * k, 3), b=("id", "count")),
        "named key": dict(a=("text", "first"), b=("text", "count")),
        "named types": dict(a=("Int", "sum"), b=("f32", "mean"), c=("i32", "max"), d=("flag", "sum"), e=("cat", "first"), g=("obj", "last"), h=("band", "nunique"), i=("when", "min"), j=("gone", "sum")),
        "named wrong function": dict(a=("f", "sum"), b=("names", "mean")),
        "named two wrong": dict(a=("f", "sum"), b=("names", "mean"), c=("nowhere", "sum")),
        "named unknown function": dict(a=("f", "nothing")),
        "named unknown column": dict(a=("nowhere", "sum")),
        "named several": dict(a=("f", ["sum"])),
        "named frame": dict(a=("f", "describe")),
        "named rows": dict(a=("f", "cumsum")),
        "named triple": dict(a=("f", "sum", 1)),
        "named function": dict(a=("f", np.sum), b=("f", len), c=("id", lambda x: x.iloc[0])),
        "nothing": {},
    }
    given = [{"f": "sum", "id": "max"}, {"id": "max", "f": "sum", "when": "min"}, {"f": ["mean", "std"], "id": "sum"}, {"f": ["mean"], "names": ["first", "count"]}, {"f": ["sum", "sum"]}, {"f": ("mean", "max")}, {"f": []}, {},
             {"nowhere": "sum"}, {"f": "nothing"}, {"names": "mean"}, {"f": {"a": "sum"}}, {"f": len}, {"text": "count"}, {"f": "cumsum"}, ["mean", "max"], ["size", "count", "nunique"], ["first"], ["mean", "mean"], [], ["mean", len], pd.Series({"f": "sum"})]
    for by in ("text", "gaps", ["small", "text"], ["text"], "band", "gone", pd.Grouper(key="when", freq="ME")):
        for name, more in {"": {}, "plain": {"as_index": False}, "unsorted": {"sort": False}, "every": {"observed": False}, "missing": {"dropna": False}}.items():
            group = lambda t=t, by=by, more=more: t.groupby(by, **more)
            if n not in (10, 891) and name:
                continue
            for what, x in asked.items():
                calls.append((f"{by} {name} {what}", lambda group=group, x=x: group().agg(**x)))
            for x in given:
                if type(x) is list:
                    calls.append((f"{by} {name} {x} columns", lambda group=group, x=x: group()[["f", "id"]].agg(x)))
                    calls.append((f"{by} {name} {x} column", lambda group=group, x=x: group()[["f"]].agg(x)))
                else:
                    calls.append((f"{by} {name} {x}", lambda group=group, x=x: group().agg(x)))
    few = t[["small", "f", "id"]]
    for x in given[:3] + given[15:18]:
        calls.append((f"{x} all", lambda t=t, few=few, x=x: few.groupby("small").agg(x)))
        calls.append((f"{x} by itself", lambda t=t, few=few, x=x: few.groupby("small")[["small", "f", "id"]].agg(x)))
        calls.append((f"{x} chosen", lambda t=t, few=few, x=x: t.groupby("small")[["f"]].agg(x)))
        calls.append((f"{x} head", lambda t=t, few=few, x=x: few.rename_axis(columns="head").groupby("small").agg(x)))
        calls.append((f"{x} numbered", lambda t=t, few=few, x=x: few.set_axis([0, 1, 2], axis=1).groupby(0).agg(x if type(x) is list else {1: "sum", 2: "max"})))
        calls.append((f"{x} twice", lambda t=t, few=few, x=x: few.set_axis(["small", "f", "f"], axis=1).groupby("small").agg(x)))
        calls.append((f"{x} deep", lambda t=t, few=few, x=x: few.set_axis(pd.MultiIndex.from_tuples([("a", "x"), ("a", "y"), ("b", "x")]), axis=1).groupby(("a", "x")).agg(x if type(x) is list else {("a", "y"): "sum"})))
        calls.append((f"{x} marked", lambda t=t, few=few, x=x: few.set_flags(allows_duplicate_labels=False).groupby("small").agg(x)))
        calls.append((f"{x} engine", lambda t=t, few=few, x=x: few.groupby("small").agg(x, engine="cython")))
        calls.append((f"{x} more", lambda t=t, few=few, x=x: few.groupby("small").agg(x, 1)))
    calls.append(("named head", lambda t=t, few=few: few.rename_axis(columns="head").groupby("small").agg(f=("f", "sum"), b=("id", "max"))))
    calls.append(("named chosen", lambda t=t, few=few: t.groupby("small")[["f", "id"]].agg(a=("f", "sum"))))
    for x in (["mean", "max"], {"f": "sum"}, {"f": ["sum", "max"]}):
        calls.append((f"{x} chosen twice", lambda t=t, x=x: t.groupby("small")[["f", "id", "f"]].agg(x)))
        calls.append((f"{x} of objects", lambda few=few, x=x: few.set_axis(few.columns.astype(object), axis=1).groupby("small").agg(x)))
        calls.append((f"{x} chosen with the key", lambda few=few, x=x: few.groupby("small")[["f", "small"]].agg(x)))
        calls.append((f"{x} renamed", lambda few=few, x=x: (few.groupby("small").agg(x).rename_axis(columns=["k", "h"][: 1 + (type(x) is list or type(x["f"]) is list)]), few.groupby("small").agg(x))))
    calls.append(("named chosen wrong", lambda t=t, few=few: t.groupby("small")[["id"]].agg(a=("f", "sum"))))
    calls.append(("named written", lambda t=t, few=few: written(t.groupby("text").agg(a=("f", "sum"), b=("id", "max"), c=("f", "mean")))))
    calls.append(("named again", lambda t=t, few=few: again(t.groupby("text"))))
    bundle("by column", calls)

    # --- several columns at once -------------------------------------------------
    r = np.random.default_rng(n)
    wide = pd.DataFrame(r.normal(size=(n, 17)) * 10.0 ** r.integers(-8, 8, (n, 17)), columns=[f"c{j}" for j in range(17)])
    wide = wide.mask(r.random((n, 17)) < 0.1)
    if n:
        wide.iloc[n // 2, 3] = np.inf
        wide.iloc[n // 3, 4] = -np.inf
    calls = []
    for k in (1, 2, 3, 7, 8, 9, 17):
        for key, by in {"few": t["small"].to_numpy(), "in order": np.arange(n) // 25, "alone": np.arange(n), "gaps": np.where(np.arange(n) % 5, np.arange(n) % 40, np.nan)}.items():
            for how in ("sum", "mean", "var", "std", "min", "last"):
                calls.append((f"{k} {key} {how}", lambda wide=wide, k=k, by=by, how=how: getattr(wide.iloc[:, :k].groupby(by), how)()))
            calls.append((f"{k} {key} least", lambda wide=wide, k=k, by=by: wide.iloc[:, :k].groupby(by).sum(min_count=3)))
            calls.append((f"{k} {key} ddof", lambda wide=wide, k=k, by=by: (wide.iloc[:, :k].groupby(by).std(ddof=0), wide.iloc[:, :k].groupby(by).var(ddof=3))))
            calls.append((f"{k} {key} keep", lambda wide=wide, k=k, by=by: wide.iloc[:, :k].groupby(by).mean(skipna=False)))
    bundle("side by side", calls)

    # --- by name: pandas looks at the signature of what it finds -------------
    calls = []
    for name in ("count", "describe", "rank", "dropna", "copy", "sum", "mean", "nunique", "cumsum", "duplicated", "drop_duplicates", "fillna", "value_counts", "shift", "diff", "abs", "median", "shape", "size", "skew", "corrwith", "nope", "dtypes", "any", "idxmax", "first"):
        calls.append((f"frame agg {name}", lambda t=t, name=name: t[["f", "fn", "id"]].agg(name)))
        calls.append((f"frame agg list {name}", lambda t=t, name=name: t[["f", "fn", "id"]].agg([name])))
        calls.append((f"frame apply {name}", lambda t=t, name=name: t[["f", "fn", "id"]].apply(name)))
        calls.append((f"frame agg across {name}", lambda t=t, name=name: t[["f", "fn", "id"]].agg(name, axis=1)))
        calls.append((f"column agg {name}", lambda t=t, name=name: t["fn"].agg(name)))
        calls.append((f"group agg {name}", lambda t=t, name=name: t.groupby("text")["fn"].agg(name)))
        if name == "value_counts" and n > 50_000:
            continue  # rows of equal counts come in the order of an unstable sort
        calls.append((f"group frame agg {name}", lambda t=t, name=name: t.groupby("text")[["fn", "id"]].agg(name)))
        calls.append((f"group frame transform {name}", lambda t=t, name=name: t.groupby("text")[["fn", "id"]].transform(name)))
    bundle("by name", calls)


def written(x):
    """A result takes new values without touching anything else."""
    kept = x["a"].copy()
    x.loc[x.index[0], "a"] = -1.0
    x["d"] = x["a"] + x["b"]
    return x, kept


def again(group):
    """The grouping stays as it was."""
    first = group.agg(a=("f", "sum"))
    return first, group.as_index, group["f"].sum(), group.agg(a=("f", "sum")), len(group.ngroup())


t = table(300, 7)
inputs.append(t)


def said(f):
    return f.__name__, f.__qualname__, f.__module__, str(inspect.signature(f)), str(inspect.getfullargspec(f)), (f.__doc__ or "")[:50], pickle.loads(pickle.dumps(f)) is f


for name, owner in (("frame", pd.DataFrame), ("series", pd.Series), ("group", type(t.groupby("text"))), ("column group", type(t.groupby("text")["f"])), ("index", pd.Index)):
    methods = [k for k in dir(owner) if not k.startswith("_") and callable(getattr(owner, k)) and hasattr(getattr(owner, k), "__qualname__") and not isinstance(getattr(owner, k), type)]
    case(f"said {name}", lambda owner=owner, methods=methods: attempts([(k, lambda k=k: said(getattr(owner, k))) for k in methods]))
case("said functions", lambda: attempts([(k, lambda k=k: said(getattr(pd, k))) for k in dir(pd) if inspect.isroutine(getattr(pd, k)) or type(getattr(pd, k)).__name__ == "Gate"]))


def names_apart():
    """A new name for one result leaves the others alone."""
    gb = t.groupby("text")["f"]
    first = gb.mean()
    first.index = first.index.rename("other")
    second = t.groupby("text")["f"].agg(["mean", "size"])
    second.columns.name = "x"
    return first, gb.sum(), t.groupby("text")["f"].agg(["mean", "size"]), second


case("names", names_apart, "group_values", "group_several", "get_grouper", "group_codes", "group_ids")

# --- sums past the largest number, infinite keys ---------------------------------
for n in (30, 3_000, 200_000):
    huge = pd.DataFrame({"k": np.arange(n) % 3, "j": np.arange(n) % 2, "x": np.resize([1e308, -1e308, 1.5], n), "y": np.resize([1e308, 1e308, np.inf, -1e308, -np.inf], n)})
    for how in ("sum", "mean"):
        for by in ("k", ["k", "j"]):
            for what in ("x", ["x"], ["x", "y"]):
                case(f"huge {n} {how} {by} {what}", lambda huge=huge, how=how, by=by, what=what: getattr(huge.groupby(by)[what], how)())
        case(f"huge {n} {how} pivot", lambda huge=huge, how=how: huge.pivot_table("x", "k", "j", aggfunc=how))
    ends = pd.DataFrame({"a": np.resize([np.inf, np.nan, -np.inf, 2.0, np.nan], n), "b": np.arange(n) % 4})
    for by in (["a", "b"], ["b", "a"]):
        for up in (True, False, [True, False]):
            case(f"infinite keys {n} {by} {up}", lambda ends=ends, by=by, up=up: ends.sort_values(by, ascending=up, na_position="first"))
    inputs += [huge, ends]


if __name__ == "__main__":
    sys.exit(main(*inputs))
