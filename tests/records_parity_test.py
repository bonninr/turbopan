"""Rows as Python objects with and without acceleration (parity.py): loops over
columns and rows, functions for each row, records in and out."""
import collections
import datetime
import decimal

import numpy as np
import pandas as pd

from parity import attempts, case, main

r = np.random.default_rng(8)
N = 400
frame = pd.DataFrame({
    "name": pd.Series(r.choice(["ann", "bob", "\u00e9mile"], N), dtype="str").where(r.random(N) > 0.1), "n": r.integers(-5, 5, N), "v": np.where(r.random(N) < 0.1, np.nan, r.random(N)), "flag": r.random(N) < 0.5, "small": r.integers(-9, 9, N).astype(np.int8), "f32": r.random(N).astype(np.float32),
    "day": pd.date_range("2020", periods=N), "zone": pd.date_range("2020", periods=N, tz="Europe/Paris"), "span": pd.to_timedelta(np.arange(N), unit="h"), "kind": pd.Categorical(r.choice(["x", "y"], N)), "object": pd.Series([1, "a", None, 2.5, np.float64(3), np.int64(4), True, np.bool_(False), pd.NA, pd.NaT] * (N // 10), dtype=object), "nullable": pd.array([1, None] * (N // 2), dtype="Int64"), "period": pd.period_range("2020", periods=N, freq="D"),
})  # fmt: skip
numbers = frame[["n", "v", "small"]]
FRAMES = {"all": frame, "plain": frame[["name", "n", "v", "flag"]], "numbers": numbers, "ints": frame[["n", "small"]], "floats": pd.DataFrame(r.random((N, 3)), columns=list("abc")), "texts": frame[["name", "name"]].set_axis(["a", "b"], axis=1), "dates": frame[["day"]], "two dates": frame[["day", "day"]].set_axis(["a", "b"], axis=1), "objects": frame[["object"]], "nullable": frame[["nullable"]],
          "same names": frame[["n", "v", "n"]], "number names": numbers.set_axis([2, 0, 1], axis=1), "mixed names": numbers.set_axis(["a", 1, None], axis=1), "tuple names": numbers.set_axis([("a", 1), ("a", 2), ("b", 1)], axis=1), "levels": numbers.set_axis(pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)]), axis=1), "date index": numbers.set_index(frame.day), "text index": numbers.set_index(frame.name), "named": numbers.rename_axis("i").rename_axis("j", axis=1), "one row": frame[:1], "few": frame[["name", "n"]][:3], "no rows": frame[:0], "no columns": frame[[]], "odd names": numbers.set_axis(["a b", "class", "_x"], axis=1), "strided": numbers[::-2]}  # fmt: skip


def seen(items):
    """The items with their types."""
    return str([(type(x).__name__, repr(x)) for x in items])


def rows(frame, **options):
    return str([(type(t).__name__, getattr(t, "_fields", None), [(type(x).__name__, repr(x)) for x in t]) for t in frame.itertuples(**options)])


def records(found):
    return str([(type(d).__name__, [(repr(k), type(v).__name__, repr(v)) for k, v in d.items()]) for d in found])


FUNCTIONS = {
    "item": lambda row: row["n"], "two": lambda row: row["v"] * 2 if row["n"] > 0 else 0.0, "row": lambda row: row, "sum": lambda row: row["n"] + row["v"], "types": lambda row: str([type(x).__name__ for x in row]), "name": lambda row: row.name, "missing": lambda row: row["nothing"], "get": lambda row: row.get("nothing", 5), "attribute": lambda row: row.n,
    "list": lambda row: [row["n"], row["v"]], "series": lambda row: pd.Series({"a": row["n"], "b": 1}), "part": lambda row: row[["n", "v"]], "position": lambda row: row.iloc[0], "loc": lambda row: row.loc["n"], "keys": lambda row: "n" in row, "dtype": lambda row: str(row.dtype), "tuple": lambda row: (row["n"], 1), "dict": lambda row: {"a": row["n"]}, "none": lambda row: None, "text": lambda row: f"{row['n']}-{row['v']}", "number": lambda row: row[0], "slice": lambda row: row["n":"v"],
}


def nested(series):
    return series if isinstance(series, pd.DataFrame) else (series.index, str(series.dtype), str(series.tolist()))


def writes(row):
    row["n"] = 100
    row["new"] = 5
    return row["n"] + row["new"]


def keeps(frame):
    kept = []
    frame.apply(lambda row: kept.append(row) or 0, axis=1)
    return str((kept[0], kept[-1], [x["n"] for x in kept[:5]]))


for label, f in FRAMES.items():
    case(f"loops {label}", lambda f=f: attempts([(f"{o}", lambda o=o: rows(f, **o)) for o in ({}, {"index": False}, {"name": None}, {"name": "Row"}, {"index": False, "name": None})] + [("columns", lambda: [seen(f.iloc[:, k]) for k in range(f.shape[1])].__str__()), ("arrays", lambda: [seen(f.iloc[:, k].array) for k in range(f.shape[1])].__str__()), ("index", lambda: seen(f.index)), ("iterrows", lambda: str([(repr(k), s.dtype, s.name, s.to_dict(), s.index.tolist()) for k, s in f.iterrows()])), ("items", lambda: str([(k, seen(s)) for k, s in f.items()])), ("row", lambda: next(f.iterrows())[1])]), *(("iterate",) if len(f) and label != "no columns" else ()))
    case(f"records {label}", lambda f=f: attempts([(f"{o} {into}", lambda o=o, i=into: records(f.to_dict(o, into=i))) for o in ("records",) for into in (dict, collections.OrderedDict)] + [(o, lambda o=o: str(f.to_dict(o))) for o in ("list", "split", "tight", "index", "dict", "Records", "nothing")] + [("no index", lambda: f.to_dict("records", index=False)), ("back", lambda: pd.DataFrame(f.to_dict("records"))), ("json", lambda: f.to_json(orient="records", default_handler=str))]), *(("records",) if label in ("all", "plain", "numbers", "one row") else ()))
    case(f"rows {label}", lambda f=f: attempts([(k, lambda g=g, k=k: nested(f.apply(g, axis=1)) if k in ("list", "tuple", "dict") else f.apply(g, axis=1)) for k, g in FUNCTIONS.items()] + [("writes", lambda: f.apply(writes, axis=1)), ("keeps", lambda: keeps(f)), ("expand", lambda: f.apply(FUNCTIONS["list"], axis=1, result_type="expand")), ("reduce", lambda: f.apply(FUNCTIONS["series"], axis=1, result_type="reduce")), ("broadcast", lambda: f.apply(FUNCTIONS["list"], axis=1, result_type="broadcast")), ("raw", lambda: f.apply(lambda x: x[0], axis=1, raw=True)), ("args", lambda: f.apply(lambda row, a, b: row["n"] * a + b, axis=1, args=(3,), b=4)), ("after", lambda: f)]))
case("rows natively", lambda: frame[["name", "n", "v"]].apply(FUNCTIONS["two"], axis=1), "series_item")

SERIES = {
    "ints": pd.Series([5, 6, 7], index=["a", "b", "c"]), "floats": pd.Series([5.5, np.nan], index=["a", "b"]), "objects": pd.Series([1, "x", None], index=["a", "b", "c"]), "texts": pd.Series(["x", np.nan], index=["a", "b"]), "dates": pd.Series(pd.date_range("2020", periods=2), index=["a", "b"]), "twice": pd.Series([1, 2, 3], index=["a", "b", "a"]), "numbers": pd.Series([1, 2], index=[5, 6]), "mixed": pd.Series([1, 2, 3], index=pd.Index(["a", 5, None], dtype=object)), "category": pd.Series([1, 2], index=pd.CategoricalIndex(["a", "b"])),
    "levels": pd.Series([1, 2], index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])), "days": pd.Series([1, 2], index=pd.to_datetime(["2020-01-01", "2020-01-02"])), "empty": pd.Series([], dtype=float), "many": pd.Series(np.arange(400), index=[f"k{i}" for i in range(400)]), "bools": pd.Series([True, False], index=["a", "b"]), "nullable": pd.Series([1, None], index=["a", "b"], dtype="Int64"), "small": pd.Series([1, 2], index=["a", "b"], dtype=np.int8), "times": pd.Series(pd.to_timedelta([1, 2], unit="s"), index=["a", "b"]),
}  # fmt: skip


def asked(series):
    out = []
    for key in ["a", "b", "a", "z", "a", "k7", "k399", "2020-01-01", np.str_("a"), 5, 0, ("a",), ("a", 1), None, ["a"], slice("a", "b")] * 3:
        try:
            x = series[key]
        except Exception as err:
            x = f"{type(err).__name__}: {err}"
        out.append((type(x).__name__, repr(x)))
    return str(out)


def relabelled():
    s = pd.Series([1, 2, 3], index=["a", "b", "c"])
    first = [s["a"] for _ in range(5)]
    s.index = ["c", "a", "b"]
    second = [s["a"] for _ in range(5)]
    s["a"] = 50
    s["d"] = 7
    third = [s["a"], s["d"], s["a"]]
    s = s.drop("a")
    return str([first, second, third, attempts([("gone", lambda: s["a"])] * 4), [pd.Series([k], index=["a"])["a"] for k in range(300)]])


def scalars():
    with pd.option_context("future.python_scalars", True):
        inside = [type(SERIES["ints"]["a"]).__name__ for _ in range(4)]
    return str(inside + [type(SERIES["ints"]["a"]).__name__ for _ in range(4)])


for label, s in SERIES.items():
    case(f"item {label}", lambda s=s: asked(s), *(("series_item",) if label in ("ints", "objects", "bools", "small") else ()))
case("items relabelled", relabelled)
case("items as Python numbers", lambda: attempts([("scalars", scalars)]))


def while_changing():
    s = pd.Series([1, 2, 3, 4])
    out = []
    for k, x in enumerate(s):
        out.append(x)
        if k < 3:
            s.iloc[k + 1] = x * 10
    return str(out), str(list(zip(s, s, s.index))), str(list(iter(s))), [next(iter(s))].__repr__()


case("loops while changing", while_changing)
PEOPLE = [{"name": f"n{k}", "age": k, "pay": k * 1.5, "start": f"20{k % 90 + 10}-01-01"} for k in range(300)]
RECORDS = {
    "plain": PEOPLE, "few": PEOPLE[:2], "none": [], "gaps": [{k: v for k, v in p.items() if (hash(k) + i) % 5} for i, p in enumerate(PEOPLE)], "orders": [dict(reversed(p.items())) if i % 2 else p for i, p in enumerate(PEOPLE)], "numbers": [{1: 2, 0: 3.5}] * 50, "nested": [{"a": {"b": 1}, "c": [1, 2]}] * 50, "odd": [{"a": 1}, {"a": "x"}, {"a": None}, {"b": np.nan}] * 20, "big": [{"a": 2**70}, {"a": 1}] * 20, "dates": [{"d": datetime.datetime(2020, 1, 1), "e": datetime.date(2020, 1, 2)}] * 40, "stamps": [{"d": pd.Timestamp("2020")}, {"d": pd.NaT}] * 20, "decimals": [{"d": decimal.Decimal("1.5")}] * 40, "ordered": [collections.OrderedDict(a=1, b=2)] * 40, "with None": [{"a": None, "b": 1}] * 40, "bools": [{"a": True}, {"a": False}] * 20, "bools and gaps": [{"a": True}, {}] * 20, "empty dicts": [{}] * 5, "mixed rows": [{"a": 1}, 5] * 5, "ints and floats": [{"a": 1}, {"a": 2.5}] * 20,
}  # fmt: skip
for label, data in RECORDS.items():
    case(f"frame of records {label}", lambda d=data: attempts([(str(o), lambda o=o: pd.DataFrame(d, **o)) for o in ({}, {"columns": ["name", "a"]}, {"index": range(len(d))}, {"dtype": object}, {"dtype": float})] + [("from_records", lambda: pd.DataFrame.from_records(d)), ("tuples", lambda: pd.DataFrame([tuple(x.values()) for x in d]))]))
named = collections.namedtuple("P", "x y")
case("frame of named tuples", lambda: pd.DataFrame([named(k, str(k)) for k in range(60)]))


# ---------------------------------------------------------------------------
# Texts mapped, large copies
# ---------------------------------------------------------------------------
words = pd.Series(r.choice(["Yes", "No", "\u00e9", ""], 5_000), dtype="str", name="w")
COLUMNS = {"full": words, "gaps": words.where(r.random(5_000) > 0.2), "few": words[:5], "none": pd.Series([np.nan] * 60, dtype="str"), "objects": words.astype(object), "string": words.astype("string"), "category": words.astype("category"), "indexed": words.set_axis(words)}
ALL = ["Yes", "No", "\u00e9", ""]
MAPS = {
    "ints": dict(zip(ALL, [1, 0, 5, 7])), "part": {"Yes": 1, "No": 0}, "floats": dict(zip(ALL, [1.5, 0.0, np.nan, 7])), "bools": dict(zip(ALL, [True, False, True, True])), "part bools": {"Yes": True, "No": False}, "texts": dict(zip(ALL, ["a", "b", "c", "d"])), "part texts": {"Yes": "y"}, "none": {"Yes": None, "No": 1}, "None": dict.fromkeys(ALL), "mixed": dict(zip(ALL, [1, "a", 2.5, None])), "big": dict(zip(ALL, [2**62, 2**63, 1, 0])), "huge": dict(zip(ALL, [2**70, 1, 1, 0])),
    "other keys": {"x": 1}, "nan key": {"Yes": 1, np.nan: 5}, "number keys": {1: 2}, "empty": {}, "dates": dict(zip(ALL, pd.date_range("2020", periods=4))), "lists": {"Yes": [1], "No": [2]}, "default": collections.defaultdict(int, {"Yes": 3}), "ordered": collections.OrderedDict(Yes=1), "counter": collections.Counter("Yes"), "np": dict(zip(ALL, np.arange(4, dtype=np.int8))), "tuples": {("Yes",): 1}, "2**53": {"Yes": 2**53 + 1},
    "series": pd.Series([1, 2], index=["Yes", "No"]), "upper": str.upper, "len": len, "half": lambda x: len(str(x)) / 2, "is": lambda x: x == "Yes", "nothing": lambda x: None, "pick": lambda x: 1 if x == "Yes" else "a", "nan or int": lambda x: 1 if x == "Yes" else np.nan, "date": lambda x: pd.Timestamp("2020"), "large": lambda x: 2**63 if x == "Yes" else 1, "error": lambda x: x["a"],
}  # fmt: skip
for label, column in COLUMNS.items():
    case(f"map {label}", lambda c=column: attempts([(k, lambda m=m: c.map(m)) for k, m in MAPS.items()] + [(f"{k} ignore", lambda m=m: c.map(m, na_action="ignore")) for k, m in MAPS.items()] + [(f"{k} apply", lambda m=m: c.apply(m)) for k, m in MAPS.items() if callable(m)] + [(f"{k} replace", lambda m=m: c.replace(m)) for k, m in MAPS.items() if isinstance(m, dict)] + [(f"{k} index", lambda m=m: pd.Index(c).map(m)) for k, m in MAPS.items()]), *(("map_texts", "map_result") if label in ("full", "gaps", "indexed") else ()))
BIG = 1_200_000
big = pd.DataFrame(r.random((BIG // 4, 5)), columns=list("abcde"))
big["i"], big["t"], big["day"], big["b"], big["c"] = r.integers(0, 9, len(big)), pd.Series(r.choice(ALL, len(big)), dtype="str"), pd.date_range("2000", periods=len(big), freq="min"), r.random(len(big)) < 0.5, pd.Categorical(r.choice(["u", "v"], len(big)))
big["o"] = pd.Series([f"text {k}" for k in range(len(big))], dtype=object)


def copied(source):
    """A copy that shares nothing, and what becomes of both."""
    copy = source.copy()
    shared = [np.shares_memory(np.asarray(copy.iloc[:, k]), np.asarray(source.iloc[:, k])) for k in range(source.shape[1]) if source.dtypes.iloc[k].kind != "O"]
    order = [(b.values.flags.c_contiguous, b.values.flags.f_contiguous, b.values.flags.writeable, b.refs.has_reference()) for b in copy._mgr.blocks if isinstance(b.values, np.ndarray)]
    copy.iloc[0, 0] = -1.0
    return copy, str(source.iloc[0, 0]), str(shared), str(order)


for label, source in {"all": big, "floats": big[list("abcde")], "strided": big[list("abcde")].iloc[::2], "turned": pd.DataFrame(np.asfortranarray(r.random((BIG // 6, 6)))), "turned back": pd.DataFrame(r.random((6, BIG // 6)).T)}.items():
    case(f"copy {label}", lambda s=source: copied(s), *(("copy_large",) if label != "strided" else ()))
case("copy one column", lambda: [big[c].copy() for c in ("a", "t", "day", "o", "c", "b")][1], "copy_large")

if __name__ == "__main__":
    main(frame[["n", "v"]], big)
