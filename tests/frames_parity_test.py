"""Everyday calls on whole frames: columns by name, sorts, merges, frames below
each other, tables with totals, dates taken apart, functions for each group."""
import operator
import sys

import numpy as np
import pandas as pd
from parity import APPROX, attempts, case, main
from tables import table

SIZES = [0, 1, 2, 3, 17, 130, 891, 5_000, 33_000, 70_000]
inputs = []


def group(name, n, calls, exact=True):
    for k in range(0, len(calls), 60):
        case(f"{name} {n} from {k}", lambda calls=calls[k : k + 60]: attempts(calls), exact=exact)


def changed(t, how):
    """What a selection shares with its source shows in neither when one is written."""
    x = how(t)
    before = x.copy()
    name = x.columns[-1]
    if len(x):
        x.loc[x.index[0], name] = x[name].iloc[-1]
        x.iloc[-1:, 0] = x.iloc[:1, 0].to_numpy()
    return before, x, t[name] if name in t else None, x.index.name, x.columns.name


def add(n):
    whole = table(n, n + 11)
    whole.attrs = {}
    t = whole.drop(columns="Int")
    split = t.copy()  # columns in blocks of their own
    split["Int"], split["late"], split["f"] = whole["Int"], split["f"] * 2, split["fn"]
    named = t.rename_axis("row").rename_axis(columns="col")
    texts = t.set_index("names")
    dates = t.set_index("when")
    noted = t[["f", "text"]].copy()
    noted.attrs["from"] = "here"
    inputs.extend([t, split, texts])

    calls = []
    for label, x in (("plain", t), ("split", split), ("named", named), ("texts", texts), ("dates", dates), ("noted", noted)):
        calls += [
            (f"{label} column", lambda x=x: tuple((x[c], x[c].name, x[c].index.name, x[c].attrs) for c in x.columns)),
            (f"{label} columns", lambda x=x: (x[["f"]], x[["text", "f"]], x[list(x.columns)], x[list(x.columns[::-1])], x[["f", "f"]])),
            (f"{label} some", lambda x=x: (x[["f", "small", "fn"]], x[["neg", "small", "cat", "when", "gaps"]], x[["i32", "obj", "flag"]])),
            (f"{label} missing column", lambda x=x: x["nowhere"]),
            (f"{label} missing columns", lambda x=x: x[["f", "nowhere"]]),
            (f"{label} other keys", lambda x=x: x[1]),
            (f"{label} key array", lambda x=x: (x[np.array(["f", "text"])], x[pd.Index(["f", "text"])], x[np.str_("f")], x[["f", np.str_("text")]])),
            (f"{label} tuple", lambda x=x: x[("f", "text")]),
            (f"{label} empty", lambda x=x: x[[]]),
            (f"{label} mask", lambda x=x: (x[x["f"] > 25], x[(x["f"] > 25) & (x["text"] == "Mr")], x[x["f"] > 1e9], x[(x["f"] > 25).tolist()])),
            (f"{label} mask all", lambda x=x: x[x["f"] < 1e9]),
            (f"{label} drop", lambda x=x: (x.drop(columns=["f"]), x.drop(columns="text"), x.drop("f", axis=1), x.drop(["text", "f"], axis="columns"))),
            (f"{label} drop index", lambda x=x: x.drop(columns=x.columns[:2])),
            (f"{label} drop missing", lambda x=x: x.drop(columns=["f", "nowhere"])),
            (f"{label} drop ignored", lambda x=x: x.drop(columns=["f", "nowhere"], errors="ignore")),
            (f"{label} drop rows", lambda x=x: x.drop(x.index[:1])),
            (f"{label} rename", lambda x=x: (x.rename(columns={"f": "g", "nowhere": "z"}), x.rename(columns={}), x.rename(columns=str.upper), x.rename(columns={"f": "text"}), x.rename(columns={"f": 1}))),
            (f"{label} rename rows", lambda x=x: x.rename(index={0: 5})),
            (f"{label} loc", lambda x=x: (x.loc[x["f"] > 25, "text"], x.loc[x["f"] > 25, "f"], x.loc[x["f"] > 1e9, "f"], x.loc[x["f"] < 1e9, "text"])),
            (f"{label} loc other", lambda x=x: (x.loc[:, "f"], x.loc[x["f"] > 25, ["f"]], x.loc[(x["f"] > 25).to_numpy(), "f"])),
            (f"{label} iloc", lambda x=x: x.iloc[x["f"] > 25, "f"]),
            (f"{label} head", lambda x=x: (x.head(), x.head(3), x.head(0), x.head(-2), x.tail(3), x["f"].head(2))),
            (f"{label} sorted", lambda x=x: (x.sort_values("f", kind="stable"), x.sort_values(["text", "f"], ascending=[False, True]), x.sort_values(["text"], ascending=[False], kind="stable"))),
            (f"{label} sorted more", lambda x=x: (x.sort_values("f", ignore_index=True, kind="stable"), x.sort_values("f", na_position="first", kind="stable"), x.sort_values("text", key=lambda s: s.str.lower(), kind="stable"))),
            (f"{label} sorted wrong", lambda x=x: x.sort_values(["f", "text"], ascending=[True])),
            (f"{label} sorted missing", lambda x=x: x.sort_values("nowhere")),
            (f"{label} changed", lambda x=x: (changed(x, lambda y: y[["text", "f"]]), changed(x, lambda y: y.drop(columns="f") if "id" in y else y.copy()), changed(x, lambda y: y.rename(columns={"f": "g"})), changed(x, lambda y: y.head(4)))),
        ]
    group("columns", n, calls)

    calls = []
    for by in ("id", "f", "fn", "text", "gaps", "when", "cat", "flag", "obj", "names", "zeros", "big", "f32", ["text", "gaps", "id"], ["when", "zeros"], ["gone", "names"], ["id", "f"]):
        for more in ({"kind": "stable"}, {"ascending": False, "kind": "stable"}, {"kind": "stable", "na_position": "first"}, {"ignore_index": True, "kind": "stable"}):
            calls.append((f"sort {by} {more}", lambda by=by, more=more: t.sort_values(by, **more)))
    for name in ("id", "f", "small", "big", "zeros", "fn", "inf", "f32", "text"):
        for k in (0, 1, 3, 10, 10**6):
            calls.append((f"largest {name} {k}", lambda name=name, k=k: (t[name].nlargest(k), t[name].nsmallest(k), t[name].nlargest(k, keep="last"), t[name].nsmallest(k, keep="all"))))
            calls.append((f"largest rows {name} {k}", lambda name=name, k=k: (t.nlargest(k, name), t.nsmallest(k, [name]), t.nlargest(k, [name, "id"]), texts.nlargest(k, name))))
        for q in (0.0, 0.25, 0.5, 0.333, 1.0, 1, [0.1, 0.9], [0.5], (0.2, 0.7), [], 1.5):
            calls.append((f"quantile {name} {q}", lambda name=name, q=q: (t[name].quantile(q), t[name].quantile(q, interpolation="lower"))))
        calls.append((f"numpy {name}", lambda name=name: (np.sqrt(t[name]), np.log1p(t[name]), np.isnan(t[name]), np.floor(t[name]), np.exp(t[name] / 50), np.sign(t[name]))))
    for name in t.columns:
        calls.append((f"mode {name}", lambda name=name: (t[name].mode(), t[name].mode(dropna=False))))
        calls.append((f"fill {name}", lambda name=name: (t[name].fillna("Mr"), t[name].fillna(1.5), t[name].fillna(t[name].mode().iloc[0] if n else 0))))
    group("rows", n, calls)

    calls = []
    for text in ("f > 20", "small == 2", "text == 'Mr'", "'Mr' == text", "f > 20 and small == 2", "f > 20 or small == 2 and neg < 0", "f < fn", "small <= 2.5", "f > -3", "text != sex", "f > 20 & small == 2",
                 "not f > 20", "20 < f < 30", "f + 1 > 20", "when > '2020-02-01'", "text > 3", "nowhere > 3", "index > 3", "flag", "flag == True", "gaps == 'S'", "f >", "text in ['Mr']", "f == f", "id > 10000000000000000000", "small == '2'", "i32 > 1", "`f` > 3", "f > 1e400"):  # fmt: skip
        calls.append((f"query {text}", lambda text=text: (t.query(text), named.query(text))))
    calls.append(("query dates", lambda: dates.query("f > 20")))
    group("query", n, calls)

    few = pd.DataFrame({"small": [1, 2, 4], "label": ["one", "two", "four"], "f": [0.5, 1.5, np.nan]})
    words = pd.DataFrame({"text": ["Mr", "Dr", "Sir", "Mr"], "rank": [1, 2, 3, 4], "gaps": ["S", None, "C", "S"]})
    half, back = t[: n // 2], t[["id", "neg", "text", "gaps", "when"]][::-1]
    inputs.extend([few, words])
    calls = []
    for how in ("inner", "left", "right", "outer"):
        for name, a, b, more in (
            ("few", t, few, {"on": "small"}), ("few list", t, few, {"on": ["small"]}), ("own names", t, few[["small", "label"]], {}), ("words", t, words, {"on": "text"}),
            ("gaps", t[["gaps", "id"]], words.drop(columns="text"), {"on": "gaps"}), ("two", half, back, {"on": ["id", "text"]}), ("suffixes", half, back, {"on": "id", "suffixes": ("", "_other")}),
            ("same suffixes", half, back, {"on": "id", "suffixes": ("", "")}), ("keys only", t, few[["small"]], {"on": "small"}), ("index names", texts, few, {"on": "small"}), ("missing", t, few, {"on": "nowhere"}),
            ("float key", t, few[["f", "label"]], {"on": "f"}), ("sorted", t, few, {"on": "small", "sort": True}), ("shown", t, few, {"on": "small", "indicator": True}), ("left and right", t, few, {"left_on": "neg", "right_on": "small"}),
            ("other types", t, few.astype({"small": "float64"}), {"on": "small"}), ("named", named, few, {"on": "small"}), ("dates", dates, few, {"on": "small"}), ("itself", few, few, {"on": "small"}), ("mixed", whole[["i32", "cat", "Int", "small"]], few, {"on": "small"}),
        ):  # fmt: skip
            calls.append((f"{how} {name}", lambda how=how, a=a, b=b, more=more: a.merge(b, how=how, **more)))
    calls.append(("changed", lambda: (changed(t, lambda x: x.merge(few, on="small", how="left")), changed(t, lambda x: x.merge(few[["small", "label"]], how="left")))))
    for label, objs, more in (
        ("twice", [t, t], {}), ("halves", [half, t[n // 2 :]], {}), ("new index", [half, back[t.columns[:0].tolist() + ["id", "text"]], half], {"ignore_index": True}), ("split", [split, split], {"ignore_index": True}),
        ("mixed", [t, split[t.columns]], {}), ("texts", [texts, texts], {}), ("dates", [dates, dates], {}), ("other columns", [t[["f", "id"]], t[["id", "f"]]], {}), ("other types", [t[["id"]], t[["f"]].rename(columns={"f": "id"})], {}),
        ("keys", [half, half], {"keys": ["a", "b"]}), ("side by side", [t[["f"]], t[["id"]]], {"axis": 1}), ("one", [t], {}), ("with empty", [t[:0], t], {}), ("inner", [t[["f", "id"]], t[["f"]]], {"join": "inner"}), ("none", [t, None], {}), ("categories", [t[["cat"]], t[["cat"]]], {}),
    ):  # fmt: skip
        calls.append((f"concat {label}", lambda objs=objs, more=more: pd.concat(objs, **more)))
    group("two frames", n, calls)

    calls = []
    for how in ("mean", "sum", "min", "max", "count", "median"):
        for margins in (False, True):
            for values, index, columns in (("f", "text", "sex"), ("id", "text", "small"), (["f", "id"], "sex", "small"), (["f"], ["sex", "small"], "text"), ("fn", "text", "sex"), ("f", ["gaps", "sex"], "small"), (["id", "f"], ["sex"], ["text", "small"]), ("f", "cat", "sex"), ("small", ["names", "text"], "sex")):
                calls.append((f"pivot {how} {margins} {values} {index} {columns}", lambda values=values, index=index, columns=columns, how=how, margins=margins: t.pivot_table(values, index=index, columns=columns, aggfunc=how, margins=margins)))
    for margins in (False, True):
        for normalize in (False, True, "index", "columns"):
            for index, columns in ((t["text"], t["sex"]), ([t["sex"], t["small"]], t["text"]), (t["gaps"], t["sex"]), (t["neg"], t["cat"]), ([t["text"]], [t["sex"]]), (t["text"], [t["sex"], t["small"]]), (t["text"].rename(None), t["sex"].rename(None))):
                calls.append((f"crosstab {margins} {normalize} {len(calls)}", lambda index=index, columns=columns, normalize=normalize, margins=margins: pd.crosstab(index, columns, margins=margins, normalize=normalize)))
    calls += [
        ("crosstab name", lambda: (pd.crosstab(t["text"], t["sex"], margins=True, margins_name="Sum"), pd.crosstab(t["text"], t["sex"], margins=True, margins_name="Mr"))),
        ("pivot filled", lambda: t.pivot_table("f", "names", "sex", fill_value=0, margins=True)),
    ]
    for key in (["text", "sex"], ["sex", "small"], ["names", "sex"], ["gaps", "sex"], ["cat", "sex"], ["when", "sex"], ["text", "sex", "small"]):
        g = lambda key=key: t.groupby(key, observed=True)
        calls += [
            (f"unstack {key}", lambda g=g: (g()["f"].mean().unstack(), g()["id"].sum().unstack(), g()["fn"].mean().unstack(0), g().size().unstack("sex"))),
            (f"unstack {key} filled", lambda g=g: (g()["id"].sum().unstack(fill_value=0), g()["f"].max().unstack(level=-1), g()["text"].first().unstack())),
            (f"unstack {key} part", lambda g=g: (g()["f"].mean()[1:].unstack(), g()["f"].mean()[::-1].unstack(), g()["f"].mean().unstack(5))),
            (f"flat {key}", lambda key=key: tuple(getattr(t.groupby(key, as_index=False, observed=True, sort=s)[c], how)() for s in (True, False) for c in ("f", "id", "fn", "small") for how in ("mean", "sum", "max", "first", "std"))),
            (f"flat {key} agg", lambda key=key: (t.groupby(key, as_index=False, observed=True).agg({"f": "mean", "id": "sum"}), t.groupby(key, as_index=False, observed=True, sort=False).agg(a=("f", "max"), b=("gaps", "count")))),
        ]
    for key, left in {"a few": [5, 1, 4], "all but one": [6, 2, 5, 0, 1, 3], "none": range(7)}.items():
        for turn in (0, 1):
            index = pd.MultiIndex([list("cab"), list("tuvwxyz")], [np.repeat([1, 0, 2], len(left)), np.tile(list(left), 3)], names=["p", "q"])
            calls.append((f"unstack {key} unused {turn}", lambda index=index, turn=turn: (pd.Series(np.arange(len(index)), index).unstack(turn), pd.Series(np.arange(len(index)) * 0.5, index)[1:].unstack(turn))))
    calls.append(("unstack twice", lambda: pd.concat([t.set_index(["sex", "text"])["f"]] * 2).unstack()))
    for id_vars, value_vars in (("text", ["f", "fn"]), (["text", "when"], ["id", "small"]), (["id"], ["f", "small"]), ("id", "f"), (None, ["f", "wide"]), ("text", ["f", "gaps"]), ("cat", ["f"]), ("nowhere", ["f"]), (["gaps"], None)):
        x = t if value_vars else t[["gaps", "f", "fn"]]
        calls.append((f"melt {id_vars} {value_vars}", lambda x=x, id_vars=id_vars, value_vars=value_vars: (x.melt(id_vars, value_vars), x.melt(id_vars, value_vars, var_name="k", value_name="v"), named.melt(id_vars, value_vars))))
    calls += [
        ("dummies", lambda: (pd.get_dummies(t[["cat", "text", "f"]]), pd.get_dummies(t[["band", "gaps"]], drop_first=True, dtype=int), pd.get_dummies(t["cat"]), pd.get_dummies(t["band"]))),
        ("dot", lambda: (t[["id", "small"]].T.dot(t[["id", "small"]]) if n <= 5_000 else None, t[["small", "neg", "id"]].dot(pd.DataFrame(np.arange(9).reshape(3, 3), index=["small", "neg", "id"], columns=list("abc"))))),
    ]
    group("tables", n, calls, exact=APPROX)

    calls = []
    when = t["when"]
    calls = []
    for op in ("eq", "ne", "lt", "le", "gt", "ge"):
        for name, other in {"shifted": when.shift(), "itself": when, "stamp": pd.Timestamp("2020-06-01 12:00"), "text": "2020-06-01", "fine": pd.Timestamp("2020-06-01 12:00:00.000000001"), "NaT": pd.NaT, "zoned": pd.Timestamp("2020-06-01", tz="UTC"), "words": "soon", "seconds": when.astype("M8[s]")}.items():
            calls.append((f"when {op} {name}", lambda op=op, other=other: getattr(when, op)(other)))
            calls.append((f"when {op} {name} operator", lambda op=op, other=other: getattr(operator, op)(when, other)))
    for column, wanted in (("text", ["Mr"]), ("text", ["Mr", "Mrs", "no"]), ("text", ["Mr", "Mrs", "Miss", "a", "b", "c"]), ("text", []), ("gaps", ["Mr", None]), ("id", [1, 5, 10**9]), ("id", list(range(0, 5_000, 3))), ("id", [2**62, -(2**62), 3, 4, 5, 6, 7, 8, 9, 10]), ("neg", t["id"]), ("id", t["neg"]), ("i32", [1, 2, 3]), ("i32", list(range(100))), ("i32", [2**40, 1])):
        calls.append((f"isin {column} {len(wanted)}", lambda column=column, wanted=wanted: t[column].isin(wanted)))
    group("compare", n, calls)

    def assigned(*changes):
        """A frame after some columns were set, and the frames they came from."""
        u = t.copy()
        for name, value in changes:
            u[name] = value(u) if callable(value) else value
        first = u.copy()
        if len(u):
            u.iloc[0, 0] = u.iloc[-1, 0]
        return first, u, t[["f", "id", "text"]], [str(x) for x in u.dtypes]

    calls = [
        (name, lambda changes=changes: assigned(*changes))
        for name, changes in {
            "new": [("new", lambda u: u["f"] * 2), ("more", lambda u: u["text"]), ("newer", lambda u: u["new"] + 1)],
            "over": [("f", lambda u: u["id"]), ("f", lambda u: u["text"]), ("text", lambda u: u["fn"]), ("when", lambda u: u["when"].dt.date)],
            "arrays": [("a", np.arange(n)), ("b", np.arange(n) > 3), ("f", np.arange(n) / 3), ("c", np.arange(n).astype("M8[D]")), ("d", np.array(["x"] * n, dtype=object))],
            "scalars": [("a", 1), ("b", "x"), ("f", None), ("c", 1.5), ("d", pd.NaT)],
            "other rows": [("a", t["f"][::-1]), ("b", t["f"][: n // 2]), ("c", t["f"].reset_index(drop=True))],
            "wrong length": [("a", np.arange(n + 1))],
            "extension": [("a", lambda u: u["cat"]), ("b", lambda u: u["Int"]), ("cat", lambda u: u["Int"]), ("Int", lambda u: u["when"])],
            "shared": [("a", t["f"]), ("id", t["f"]), ("a", lambda u: u["id"])],
            "odd names": [(5, t["f"]), (("a", "b"), t["f"]), ("f", t["id"])],
            "many": [(f"n{k}", t["f"]) for k in range(105)],
        }.items()
    ]
    group("assign", n, calls)
    units = {"us": when, "ns": when.astype("datetime64[ns]"), "s": when.astype("datetime64[s]"), "gaps": when.where(t["small"] > 1), "old": when - pd.Timedelta(days=40_000), "zone": when.dt.tz_localize("Europe/Madrid", ambiguous="NaT", nonexistent="NaT") if n else when}
    for unit, x in units.items():
        for name in ("year", "month", "day", "hour", "minute", "dayofweek", "dayofyear", "quarter", "is_month_end", "is_year_start", "days_in_month", "date", "time"):
            calls.append((f"{unit} {name}", lambda x=x, name=name: getattr(x.dt, name)))
        calls += [
            (f"{unit} names", lambda x=x: (x.dt.day_name(), x.dt.month_name())),
            (f"{unit} days", lambda x=x: ((x - x.min()).dt.days, (x.max() - x).dt.days, (x - x[::-1].to_numpy() if x.dt.tz is None else x - x).dt.days)),
            (f"{unit} less", lambda x=x: (x - pd.Timestamp("2020-03-01", tz=x.dt.tz), x - x.shift(), x.diff())),
            (f"{unit} by date", lambda x=x: (t.groupby(x.dt.date)["f"].mean(), t.groupby([x.dt.date, "sex"])["id"].sum())),
            (f"{unit} long", lambda x=x: ((x - x.min()) * 7 + pd.Timedelta(123_456_789, "us")).dt.total_seconds()),
            (f"{unit} back", lambda x=x: ((x.min() - x) / 3).dt.total_seconds()),
            (f"{unit} seconds", lambda x=x: ((x - x.min()).dt.total_seconds(), (x - x.min()).dt.seconds)),
        ]
        if x.dt.tz is None:
            for freq in ("M", "Q", "Y", "W", "D"):
                calls.append((f"{unit} periods {freq}", lambda x=x, freq=freq: tuple(getattr(x.dt.to_period(freq).dt, name) for name in ("year", "month", "quarter", "day", "dayofweek", "start_time"))))
                calls.append((f"{unit} period steps {freq}", lambda x=x, freq=freq: (x.dt.to_period(freq).astype(str), x.dt.to_period(freq) + 1, t.groupby(x.dt.to_period(freq))["f"].mean())))
    group("dates", n, calls, exact=APPROX)

    calls = []
    seen = []

    def spread(x):
        seen.append(x.name)
        return (x - x.mean()) / (x.std() + 1)

    for key in ("sex", "gaps", ["text", "small"], "cat", "gone", "id" if n <= 130 else "neg"):
        g = lambda key=key: t.groupby(key, observed=True)
        calls += [
            (f"{key} transform", lambda g=g: (seen.clear(), g()["f"].transform(spread), list(seen), g()["id"].transform(lambda x: x.rolling(3).mean()), g()["f"].transform(lambda x: x.max()))),
            (f"{key} transform kinds", lambda g=g: (g()["id"].transform(lambda x: x - x.iloc[0]), g()["f"].transform(lambda x: x.sort_values()), g()["text"].transform(lambda x: x.str.lower()), g()["f"].transform(lambda x: x.to_numpy()[::-1]))),
            (f"{key} transform wrong", lambda g=g: g()["f"].transform(lambda x: 1 / 0)),
        ]
    for window in (1, 2, 3, 7, 24, 100):
        for name in ("f", "fn", "id", "inf", "zeros"):
            calls.append((f"median {window} {name}", lambda window=window, name=name: (t[name].rolling(window).median(), t[name].rolling(window, min_periods=1).median(), t[name].rolling(window, center=True).median())))
    calls.append(("medians", lambda: (t[["f", "id"]].rolling(5).median(), t.groupby("sex")["f"].rolling(5).median())))
    group("functions", n, calls, exact=APPROX)


for n in SIZES:
    add(n)

t = inputs[SIZES.index(891) * 5]
few, long = inputs[SIZES.index(891) * 5 + 3], inputs[SIZES.index(33_000) * 5]
case("column", lambda: t["f"], "columns")
case("columns", lambda: t[["f", "text"]], "columns")
case("mask", lambda: t[t["f"] > 25], "columns", "filter_frame")
case("drop", lambda: t.drop(columns="f"), "frame_drop")
case("rename", lambda: t.rename(columns={"f": "g"}), "frame_rename")
case("set_index", lambda: t.set_index("text"), "frame_set_index")
case("sort_values", lambda: t.sort_values("f"), "frame_sort_values")
case("nlargest", lambda: (t.nlargest(3, "f"), t["f"].nlargest(3)), "frame_nlargest", "series_nlargest")
case("head", lambda: t.head(3), "frame_head")
case("loc", lambda: t.loc[t["f"] > 25, "text"], "loc_column")
case("merge", lambda: (t.merge(few, on="small"), t.merge(few, on="small", how="left")), "frame_merge")
case("concat", lambda: pd.concat([t.drop(columns=["cat", "band"])] * 2, ignore_index=True), "frame_concat")
case("query", lambda: t.query("f > 20 and text == 'Mr'"), "frame_query")
case("quantile", lambda: t["f"].quantile(0.3), "series_quantile")
case("unstack", lambda: t.groupby(["text", "sex"])["f"].mean().unstack(), "series_unstack", exact=APPROX)
case("pivot", lambda: t.pivot_table("f", "text", "sex", margins=True), "pivot_table", exact=APPROX)
case("crosstab", lambda: pd.crosstab(t["text"], t["sex"], margins=True), "crosstab")
case("mode", lambda: t["text"].mode(), "mode")
case("melt", lambda: t.melt("text", ["f", "fn"]), "melt")
case("transform", lambda: t.groupby("text")["f"].transform(lambda x: x - x.mean()), "transform_each", exact=APPROX)
case("days", lambda: (long["when"] - long["when"].min()).dt.days, "date_difference", "timedelta_days")
case("day names", lambda: (t["when"].dt.day_name(), t["when"].dt.date), "date_names", "date_objects")
case("periods", lambda: t["when"].dt.to_period("M").dt.month, "period_field")
case("median", lambda: t["f"].rolling(5).median(), "rolling_median")

if __name__ == "__main__":
    sys.exit(main(*inputs))
