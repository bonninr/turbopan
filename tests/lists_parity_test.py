"""Texts split into lists, lists taken apart, and numbers from and to text, with
and without acceleration (parity.py)."""
import itertools

import numpy as np
import pandas as pd

from parity import attempts, case, main

r = np.random.default_rng(3)
N = 3_000
WORDS = ["a", "b", "python", "C++", "x y", "", " ", "\u00e9", "\u65e5\u672c", "\U0001f600 z", "Java"]


def joined(sep, n=N, missing=0.05, words=WORDS):
    rows = [sep.join(r.choice(words, r.integers(0, 6))) for _ in range(n)]
    return pd.Series([np.nan if r.random() < missing else x for x in rows], dtype="str", name="t")


semi, spaced, slash, plain = joined(";"), joined(" "), joined("/"), joined(";", missing=0, words=["a", "bb", "c"])
comma = joined(", ")
none = pd.Series([np.nan] * 50, dtype="str")
empty = pd.Series([""] * 50, dtype="str")
short = pd.Series(["a;b", "c"], dtype="str")
labelled = semi.set_axis(pd.date_range("2020", periods=N))
twice = semi.set_axis(np.repeat(np.arange(N // 2), 2))
frame = pd.DataFrame({"k": np.arange(N), "t": semi, "v": r.random(N), "c": pd.Categorical(r.choice(["p", "q"], N))})
COLUMNS = {"semi": semi, "spaced": spaced, "slash": slash, "plain": plain, "comma": comma, "none": none, "empty": empty, "short": short, "labelled": labelled, "twice": twice, "no rows": semi[:0]}
SPLITS = [
    {}, {"pat": ";"}, {"pat": "/"}, {"pat": " "}, {"pat": ", "}, {"pat": ";", "n": 1}, {"n": 2}, {"pat": ";", "n": 0}, {"pat": ";", "n": None}, {"pat": ", ", "n": 1},
    {"pat": ".", "regex": False}, {"pat": ".", "regex": True}, {"pat": "a|b"}, {"pat": "; ?"}, {"pat": ";", "regex": True}, {"pat": "xx", "regex": True}, {"pat": "\u00e9"}, {"pat": ""}, {"pat": ";", "n": -3}, {"pat": "aa"},
]  # fmt: skip


def lists(series):
    """A column of lists for a comparison: the texts of the rows."""
    return [type(series), series.dtype.name, series.name, series.index, [(type(x).__name__, repr(x)) for x in series]].__repr__(), series.index


for label, column in COLUMNS.items():
    calls = []
    for options in SPLITS:
        f = lambda c=column, o=options: c.str.split(**o)
        calls += [
            (f"{options} lists", lambda f=f: lists(f())),
            *((f"{options} [{k}]", lambda f=f, k=k: f().str[k]) for k in (0, 1, -1, 5, -3)),
            (f"{options} get", lambda f=f: f().str.get(1)),
            (f"{options} seen", lambda f=f: (lambda s: (s.iloc[0], s.str[0], s.explode())[1:])(f())),
            (f"{options} explode", lambda f=f: f().explode()),
            (f"{options} explode anew", lambda f=f: f().explode(ignore_index=True)),
            (f"{options} counted", lambda f=f: f().explode().value_counts()),
            (f"{options} len", lambda f=f: f().str.len()),
            (f"{options} join", lambda f=f: f().str.join("+")),
            (f"{options} slice", lambda f=f: lists(f().str[:2])),
            (f"{options} isna", lambda f=f: f().isna()),
            (f"{options} expand", lambda c=column, o=options: c.str.split(expand=True, **o)),
            (f"{options} stack", lambda c=column, o=options: c.str.split(expand=True, **o).stack()),
        ]
    case(f"split {label}", lambda calls=calls: attempts(calls), *(("str_lists", "str_item") if len(column) > 32 and column.notna().any() else ()))
    case(
        f"dummies {label}",
        lambda c=column: attempts([(f"{o}", lambda o=o: c.str.get_dummies(**o)) for o in ({}, {"sep": ";"}, {"sep": " "}, {"sep": ", "}, {"sep": ";", "dtype": bool}, {"sep": ";", "dtype": np.uint8}, {"sep": ";", "dtype": float}, {"sep": ";", "dtype": str}, {"sep": ";", "dtype": object})]),
    )
case("dummies native", lambda: plain.str.get_dummies(";"), "str_dummies")


def changed():
    """A list is an object of its own: what is done to it stays."""
    s = plain.str.split(";")
    s.iloc[0].append("new")
    other = s.copy()
    s.iloc[1].append("more")
    return s.str[-1], other.str[-1], s.explode()


case("lists change", changed)
case("lists are the same", lambda: [s := plain.str.split(";"), s.iloc[3] is s.iloc[3], s[3] is s.to_numpy()[3], s.iloc[3] is plain.str.split(";").iloc[3]][1:])
case("column of lists", lambda: frame.assign(t=frame.t.str.split(";")).explode("t"), "explode")
case("column of lists anew", lambda: frame.assign(t=frame.t.str.split(";")).explode("t", ignore_index=True), "explode")
case("column of lists after a filter", lambda: frame.assign(t=frame.t.str.split(";")).query("v > 0.5").explode("t").groupby("t").v.sum(), "explode", exact=False)
case("columns of lists", lambda: frame.assign(t=plain.str.split(";"), u=plain.str.split(";")).explode(["t", "u"]))
case("explode named", lambda: frame.rename_axis("i").rename_axis("j", axis=1).assign(t=frame.t.str.split(";")).explode("t"))
case("explode wrong", lambda: attempts([("name", lambda: frame.explode("nothing")), ("text", lambda: frame.explode("t")), ("dup", lambda: frame.set_axis(["a", "a", "b", "c"], axis=1).explode("a"))]))
MIXED = pd.Series([[1, 2], (3,), [], np.nan, "text", None, np.array([4, 5]), {6}, [[7, 8], 9], 1.5] * 20, index=range(200))
case("explode mixed", lambda: MIXED.explode())
case("explode lists and scalars", lambda: MIXED[[type(x) not in (tuple, set, np.ndarray) for x in MIXED]].explode(), "explode")
case("item mixed", lambda: attempts([(k, lambda k=k: MIXED.str[k]) for k in (0, 1, -1, 7)]))
case("item of numbers", lambda: attempts([(k, lambda k=k: pd.Series([[1, 2.5], [3, 4], [5]] * 20).str[k]) for k in (0, 1, -1, 7)]))
case("item of tuples", lambda: pd.Series([(1, "a"), (2, "b")] * 20).str[1], "str_item")
case("item of dicts", lambda: attempts([("dict", lambda: pd.Series([{"a": 1}, {"b": 2}] * 20).str["a"]), ("int", lambda: pd.Series([{0: 1}, {1: 2}] * 20).str[0])]))
case("item of texts", lambda: attempts([(k, lambda k=k: semi.str[k]) for k in (0, 1, -1, 7)]))
case("str of lists", lambda: attempts([(m, lambda m=m: getattr(plain.str.split(";").str, m)()) for m in ("upper", "strip", "len")]))

# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
INTS = ["0", "1", "-1", "+7", "007", "12", "123456789012345678", "9223372036854775807", "-9223372036854775808"]
FLOATS = ["0.5", "-0.0", ".5", "5.", "1e5", "1E-5", "1e400", "1e-400", "inf", "-inf", "Infinity", "1.7976931348623157e308", "4.9e-324", "0.1234567890123456789012345", "nan", "NaN", "2.2250738585072011e-308"]
OTHERS = ["", " 5", "5 ", "1_000", "1,5", "1e", "1.2.3", "0x10", "1d5", "--1", "x", "+", "-", ".", "e5", "\u0665", "9223372036854775808", "18446744073709551616", "True", "None", "NA", "1 2", "+inf", "-nan", "\t3", "3\n", "1e5.5", "\u00e9"]


def texts(*pools, n=200, missing=0.0):
    values = [str(r.choice(pools[int(r.integers(len(pools)))])) for _ in range(n)]
    return pd.Series([np.nan if r.random() < missing else x for x in values], dtype="str")


TEXTS = {
    "ints": texts(INTS), "floats": texts(FLOATS), "both": texts(INTS, FLOATS), "missing": texts(INTS, FLOATS, missing=0.1), "ints missing": texts(INTS, missing=0.1),
    "all": texts(INTS, FLOATS, OTHERS), "words": texts(["x", "y"], missing=0.1), "small": texts(["1", "2", "300"]), "empty": texts([""]), "nothing": none, "few": texts(INTS, n=3), "no rows": texts(INTS)[:0],
    "written": pd.Series([repr(x) for x in r.random(500) * 10.0 ** r.integers(-20, 20, 500)], dtype="str"),
    **{f"one {x!r}": pd.Series([x] * 40, dtype="str") for x in OTHERS},
    **{f"with {x!r}": pd.Series(["1"] * 39 + [x], dtype="str") for x in FLOATS + OTHERS},
}  # fmt: skip
KINDS = [int, float, "int64", "float64", "int32", "float32", "uint8", "uint64", "Int64", "Float64", bool, "int8", complex]
for label, column in TEXTS.items():
    calls = [(f"astype {kind}", lambda c=column, k=kind: c.astype(k)) for kind in KINDS]
    for source, how in itertools.product((column, column.astype(object)), ("coerce", "raise")):
        calls.append((f"to_numeric {how} {source.dtype}", lambda c=source, h=how: pd.to_numeric(c, errors=h)))
    calls.append(("downcast", lambda c=column: pd.to_numeric(c, errors="coerce", downcast="integer")))
    case(f"numbers {label}", lambda calls=calls: attempts(calls))
case("numbers native", lambda: TEXTS["small"].astype(int), "str_to_numbers")
case("numbers native, coerced", lambda: pd.to_numeric(TEXTS["words"], errors="coerce"), "str_to_numbers")
bits = pd.Series(r.integers(0, 2**63, 20_000, dtype=np.int64).view(np.float64))
SOURCES = {
    "float": pd.Series(np.concatenate([r.normal(size=5000), r.normal(size=5000) * 10.0 ** r.integers(-300, 300, 5000), np.round(r.random(3000) * 1000, 2), [0.0, -0.0, np.nan, np.inf, -np.inf, 1e16, 1e15, 9999999999999998.0, 1e-4, 1e-5, 123456789012345680.0, 5e-324, 1e22, 1e23]])),
    "bits": bits, "-bits": -bits, "whole": pd.Series(r.integers(-(10**17), 10**17, 3000).astype(float)), "float32": pd.Series(r.normal(size=500).astype(np.float32)),
    "int": pd.Series(r.integers(-(2**63), 2**63 - 1, 3000)), "uint64": pd.Series(r.integers(0, 2**64 - 1, 300, dtype=np.uint64)), "int8": pd.Series(r.integers(-128, 128, 300).astype(np.int8)),
    "bool": pd.Series(r.random(100) < 0.5), "few": pd.Series([1.5, np.nan]), "ends": pd.Series([-(2**63), 2**63 - 1, 0] * 20), "steps": pd.Series(np.arange(300.0).reshape(100, 3)[:, 1]),
}  # fmt: skip
for label, column in SOURCES.items():
    case(
        f"text of {label}",
        lambda c=column: attempts([("str", lambda: c.astype(str)), ("string", lambda: c.astype("string")), ("object", lambda: c.astype(object).astype(str)), ("add", lambda: c.astype(str) + "x"), ("index", lambda: pd.Index(c).astype(str)), ("apply", lambda: c.apply(str)), ("map", lambda: c.map(str)), ("frame", lambda: pd.DataFrame({"a": c, "b": c}).astype(str))]),
        *(("numbers_to_str",) if label in ("float", "bits", "int", "int8") else ()),
    )

if __name__ == "__main__":
    main(frame)
