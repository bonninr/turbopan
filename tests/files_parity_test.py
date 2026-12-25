"""CSV files with options and frames written to CSV, with and without
acceleration (parity.py)."""
import io
import itertools
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from parity import attempts, case, main

folder = tempfile.TemporaryDirectory()
number = itertools.count()
r = np.random.default_rng(5)
N = 4_000


def path_of(data) -> str:
    path = Path(folder.name) / f"in{next(number)}.csv"
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return str(path)


def said(frame):
    """What a comparison of frames does not look at."""
    if not isinstance(frame, pd.DataFrame):
        return frame
    kinds = [(type(x).__name__, str(x.dtype), x.name, getattr(x, "unit", None)) for x in (frame.index, frame.columns)]
    return frame, str(kinds), str([(type(x).__name__, x) for x in frame.columns]), str(frame.dtypes.tolist()), [x.flags.writeable for x in map(np.asarray, (frame[c] for c in frame.columns.unique() if frame.columns.is_unique))]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
days = pd.date_range("2019-12-30", periods=N, freq="7h")
table = pd.DataFrame({"day": days.strftime("%Y-%m-%d"), "name": r.choice(["x", "yy", "zed"], N), "n": r.integers(0, 300, N), "v": r.random(N).round(3), "us": days.strftime("%m/%d/%Y"), "time": days.strftime("%Y-%m-%d %H:%M:%S"), "flag": r.random(N) < 0.5})
gaps = table.copy()
gaps.loc[::7, ["day", "name", "v"]] = np.nan
FILES = {
    "table": table.to_csv(index=False), "no head": table.to_csv(index=False, header=False), "gaps": gaps.to_csv(index=False), "semicolons": table.to_csv(index=False, sep=";", header=False),
    "index": table.to_csv(), "small": table[:50].to_csv(index=False), "tiny": table[:3].to_csv(index=False), "one": table[:1].to_csv(index=False), "windows": table[:200].to_csv(index=False, lineterminator="\r\n"),
    "marks": "a,b,c\n" + "".join(f"{x},{y},{z}\n" for x, y, z in zip(r.choice(["1", "?", "-", "missing"], 90), r.choice(["x", "?", "NA", "-"], 90), r.choice(["2.5", "-", "3"], 90))),
    "text above": "written by a program\nsecond line\n" + table[:90].to_csv(index=False), "quotes above": '"two\nlines"\n' + table[:90].to_csv(index=False), "accents": ("caf\u00e9,b\n" + "\u00e9,1\n" * 50),
    "blank first": "\n" + table[:60].to_csv(index=False), "same names": "a,a,b\n" + "1,2,3\n" * 50, "no name": ",a\n" + "".join(f"{k},{k * 2}\n" for k in range(60)), "odd dates": "day,v\n" + "2020-01-01,1\n" * 60 + "soon,2\n",
    "mixed dates": "day,v\n" + "2020-01-01,1\n" * 60 + "2020-01-02 10:00:00,2\n", "ints as names": "0,1,2\n" + "5,6,7\n" * 50, "wide": "a,b\n" + "1,2,3\n" * 50, "ragged": "a,b,c\n" + "1,2,3\n" * 50 + "1,2\n", "words": "a,b\n" + "True,x\nFalse,y\n" * 40,
    "numbers": "a,b\n" + "1,2.5\n300,1e3\n" * 40, "nothing": "", "head only": "a,b\n", "zones": "day,v\n" + "2020-01-01 10:00:00+01:00,1\n" * 60, "years": "day,v\n" + "2020,1\n2021,2\n" * 30, "no dates": "day,v\n" + ",1\n" * 60,
}  # fmt: skip
PATHS = {name: path_of(data) for name, data in FILES.items()}
SEVEN = list("abcdefg")
OPTIONS = [
    {}, {"header": None}, {"names": SEVEN}, {"names": SEVEN, "header": None}, {"names": SEVEN, "header": 0}, {"names": ["a", "b"]}, {"names": ["a", "b", "c"], "header": None}, {"names": range(7), "header": None}, {"names": (3, 1, 2), "header": 0}, {"names": ["a", "a"]},
    {"index_col": 0}, {"index_col": "day"}, {"index_col": "n"}, {"index_col": False}, {"index_col": -1}, {"index_col": [0, 1]}, {"index_col": 0, "header": None}, {"index_col": "a"}, {"index_col": 99}, {"index_col": "v"},
    {"usecols": ["day", "n"]}, {"usecols": ["n", "day"]}, {"usecols": [0, 2]}, {"usecols": [2, 0]}, {"usecols": lambda c: c != "v"}, {"usecols": ["a"]}, {"usecols": [1], "header": None}, {"usecols": ["day", "nothing"]}, {"usecols": []}, {"usecols": [0, 0]}, {"usecols": [0, "n"]},
    {"usecols": ["n", "day"], "index_col": "day"}, {"usecols": [1, 3], "index_col": 0}, {"usecols": ["n", "v"], "index_col": "day"}, {"usecols": ["day", "v"], "parse_dates": ["day"]}, {"usecols": [0, 3], "parse_dates": [0]}, {"usecols": ["n"], "names": list("nopqrst"), "header": 0},
    {"dtype": str}, {"dtype": "str"}, {"dtype": {"n": float}}, {"dtype": {"n": "float32", "v": np.float32}}, {"dtype": {"n": "int8"}}, {"dtype": {"n": np.int16, "name": "category"}}, {"dtype": {"a": "category", "b": str}}, {"dtype": {"nothing": int}}, {"dtype": {"v": int}}, {"dtype": {"day": "category"}}, {"dtype": object}, {"dtype": float}, {"dtype": {0: str}}, {"dtype": {0: str}, "header": None}, {"dtype": {"flag": bool}}, {"dtype": {"a": float}}, {"dtype": "category"}, {"dtype": {"n": "Int64"}}, {"dtype": {"n": str}, "index_col": "n"},
    {"parse_dates": ["day"]}, {"parse_dates": ["day", "time"]}, {"parse_dates": ["us"]}, {"parse_dates": ["us"], "dayfirst": True}, {"parse_dates": [0]}, {"parse_dates": [0, 5]}, {"parse_dates": ["day"], "index_col": "day"}, {"parse_dates": True, "index_col": "day"}, {"parse_dates": True}, {"parse_dates": ["day", "day"]}, {"parse_dates": ["nothing"]}, {"parse_dates": ["n"]}, {"parse_dates": [0], "header": None}, {"parse_dates": ["day"], "date_format": "%Y-%m-%d"}, {"parse_dates": ["day"], "date_format": "%d/%m/%Y"}, {"date_format": "%Y-%m-%d", "index_col": 0}, {"parse_dates": ["day"], "dtype": {"n": float}}, {"parse_dates": ["day"], "dtype": {"day": str}}, {"parse_dates": ["name"]}, {"parse_dates": ["day"], "cache_dates": False}, {"parse_dates": [2], "index_col": 0}, {"parse_dates": ("day",)},
    {"skiprows": 1}, {"skiprows": 2}, {"skiprows": 1, "header": None}, {"skiprows": [0]}, {"skiprows": [1]}, {"skiprows": 10_000}, {"skiprows": 2, "names": SEVEN}, {"skiprows": 0},
    {"na_values": "?"}, {"na_values": ["?", "-"]}, {"na_values": "missing"}, {"na_values": {"a": ["?"]}}, {"na_values": ["1"]}, {"na_values": 1}, {"na_values": ["", "x"]}, {"na_values": "-", "keep_default_na": False}, {"na_values": "x", "dtype": str}, {"na_values": [" ?"]}, {"na_values": ["nan"]}, {"na_values": "zed", "index_col": "name"},
    {"encoding": "utf-8"}, {"encoding": "latin-1"}, {"encoding": "cp1252"}, {"encoding": "utf-8-sig"}, {"encoding": "ascii"}, {"encoding": "utf-16"}, {"nrows": 5}, {"header": 1}, {"header": [0, 1]}, {"header": True}, {"skipfooter": 1, "engine": "python"}, {"sep": None, "engine": "python"}, {"true_values": ["x"], "false_values": ["yy"]}, {"dtype_backend": "numpy_nullable"}, {"low_memory": False}, {"on_bad_lines": "skip"}, {"thousands": "."},
]  # fmt: skip
DAYS = {"27/02/2015": {}, "2015-02-27": {"dayfirst": True}, "02/03/2015": {"dayfirst": True}}


def warned(path, **options):
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        frame = pd.read_csv(path, **options)
    return said(frame), str([(w.category.__name__, str(w.message), w.filename == __file__) for w in found])


for text, options in DAYS.items():
    case(f"warnings for {text}", lambda p=path_of("d,v\n" + f"{text},1\n" * 50), o=options: warned(p, parse_dates=["d"], **o))
for name, path in PATHS.items():
    sep = {"sep": ";"} if name == "semicolons" else {}
    calls = [(str(o), lambda o=o, p=path, s=sep: said(pd.read_csv(p, **{**s, **o}))) for o in OPTIONS]
    case(f"read {name}", lambda calls=calls: attempts(calls), *(("read_csv", "read_csv_small") if name in ("table", "no head", "small", "tiny") else ()))
NATIVE = {
    "no head": [{"header": None}, {"names": SEVEN}, {"names": SEVEN, "index_col": 0}, {"names": SEVEN, "usecols": ["a", "c"]}, {"names": SEVEN, "dtype": {"c": float}}],
    "table": [{"usecols": ["n", "v"]}, {"index_col": "n"}, {"dtype": str}, {"dtype": {"name": "category"}}, {"parse_dates": ["day"]}, {"parse_dates": ["us", "time"]}, {"parse_dates": ["day"], "index_col": "day"}, {"skiprows": 1}, {"na_values": ["zed"]}],
    "tiny": [{"index_col": 0}, {"parse_dates": ["day"]}, {"usecols": [0]}],
    "small": [{"parse_dates": ["day"]}, {"header": None}],
}
for name, options in NATIVE.items():
    for o in options:
        case(f"read natively {name} {o}", lambda o=o, p=PATHS[name]: said(pd.read_csv(p, **o)), "read_csv")
large = path_of("".join(f"{a};{b:.1f}\n" for a, b in zip(r.choice(["Oslo", "Lima", "S\u00e3o Paulo"], 700_000), r.normal(10, 10, 700_000))))
case("read a large file without a head", lambda: said(pd.read_csv(large, sep=";", header=None, names=["station", "t"])), "read_csv")

# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
TEXT = np.array(["a", "b c", "", 'say "so"', "x,y", "x;y", "line\nbreak", "\u00e9", "\u65e5\u672c", "\U0001f600", "'", "\t", " lead", "#", "NA", "tab\there", "1.5"], dtype=object)
moments = pd.to_datetime(["2020-01-01", "1999-12-31 23:59:59", None, "2020-02-29 01:02:03.004", "2021-05-06 07:08:09.123456"] * 10, format="ISO8601")
wide = pd.DataFrame({
    "f": np.where(r.random(N) < 0.1, np.nan, r.normal(size=N) * 10.0 ** r.integers(-30, 30, N)), "g": r.random(N).round(2), "f32": r.normal(size=N).astype(np.float32), "i": r.integers(-(2**62), 2**62, N), "i8": r.integers(-9, 9, N).astype(np.int8), "u": r.integers(0, 2**63, N, dtype=np.uint64) * 2,
    "b": r.random(N) < 0.5, "t": pd.Series(r.choice(TEXT, N), dtype="str").where(r.random(N) > 0.1), "o": pd.Series(np.where(r.random(N) < 0.1, None, r.choice(TEXT, N)), dtype=object), "c": pd.Categorical(np.where(r.random(N) < 0.1, None, r.choice(TEXT, N))), "day": pd.date_range("2000-01-01", periods=N), "at": pd.date_range("2000-01-01", periods=N, freq="61s"),
})  # fmt: skip
FRAMES = {
    "wide": wide, "tiny": wide[:3], "one": wide[:1], "no rows": wide[:0], "no columns": wide[[]], "strided": wide.iloc[::-3], "one float": wide[["f"]], "one text": wide[["t"]], "one int": wide[["i"]], "named rows": wide.set_index("t"), "dated rows": wide.set_index("day"), "timed rows": wide.set_index("at")[["f", "i"]], "float rows": wide.set_index("g")[["f"]],
    "levels": wide.set_index(["t", "i"])[["f"]], "level names": wide[["f", "i"]].set_axis(pd.MultiIndex.from_tuples([("a", "b"), ("a", "c")]), axis=1), "odd names": wide[["f", "i", "b"]].set_axis(["x,y", 'q"', "n\nl"], axis=1), "number names": wide[["f", "i"]].set_axis([1, 2.5], axis=1), "same names": wide[["f", "i"]].set_axis(["a", "a"], axis=1), "index name": wide[["f"]].rename_axis("rows"),
    "moments": pd.DataFrame({"m": moments, "s": moments.as_unit("s"), "ms": moments.as_unit("ms"), "ns": moments.as_unit("ns"), "days": moments.normalize()}), "zone": pd.DataFrame({"m": moments.tz_localize("Europe/Paris")}), "old": pd.DataFrame({"m": np.array(["0999-01-01", "2020-01-01"] * 20, "M8[us]")}), "late": pd.DataFrame({"m": pd.date_range("2000", periods=250_000, freq="D", unit="us")}),
    "nanoseconds": pd.DataFrame({"m": pd.to_datetime([1, 2_000, 3_000_000, 4_000_000_000] * 10)}), "delta": pd.DataFrame({"d": pd.to_timedelta(np.arange(50), unit="h")}), "period": pd.DataFrame({"p": pd.period_range("2020", periods=50, freq="M")}), "nullable": pd.DataFrame({"i": pd.array([1, None] * 30, "Int64")}), "missing": pd.DataFrame({"a": [np.nan] * 50, "b": pd.Series([None] * 50, dtype=object)}),
    "objects": pd.DataFrame({"o": [1, "a", 2.5, None, True] * 20}), "numbers as category": pd.DataFrame({"c": pd.Categorical([1, 2, None] * 20)}), "carriage": pd.DataFrame({"t": ["a\rb", "c"] * 30}), "surrogate": pd.DataFrame({"t": ["\ud800", "c"] * 30}), "zero byte": pd.DataFrame({"t": ["a\0b", "c"] * 30}), "blank": pd.DataFrame({"t": [""] * 40}), "extremes": pd.DataFrame({"f": [np.inf, -np.inf, 0.0, -0.0, 1e16, 1e15, 1e-5, 1e-4, 5e-324, 1.7976931348623157e308, 1e22, 100.0] * 5}), "complex": pd.DataFrame({"z": np.arange(40) * 1j}),
    "many rows": pd.DataFrame({"a": np.arange(250_000), "at": np.where(np.arange(250_000) == 240_000, np.datetime64("2020-01-01 10:00"), np.datetime64("2020-01-01")).astype("M8[us]")}), "float16": pd.DataFrame({"f": np.arange(40, dtype=np.float16) / 3}), "big endian": pd.DataFrame({"f": np.arange(40, dtype=">f8")}),
}  # fmt: skip
WRITES = [
    {}, {"index": False}, {"index": False, "header": False}, {"index": False, "sep": ";"}, {"sep": "\t"}, {"index": False, "na_rep": "NULL"}, {"na_rep": "a,b"}, {"na_rep": "\u00e9"}, {"index": False, "columns": ["f"]}, {"index_label": "row"}, {"index_label": False}, {"index": False, "header": ["x"]}, {"float_format": "%.2f"}, {"decimal": ","}, {"date_format": "%d.%m.%Y"},
    {"quoting": 1}, {"quoting": 2}, {"quoting": 3}, {"quotechar": "'"}, {"lineterminator": "\r\n"}, {"chunksize": 7}, {"chunksize": 1000, "index": False}, {"doublequote": False, "escapechar": "\\"}, {"escapechar": "\\"}, {"encoding": "utf-8"}, {"encoding": "utf-16"}, {"encoding": "ascii"}, {"errors": "ignore"}, {"compression": "gzip"}, {"mode": "x"}, {"sep": " "}, {"sep": "ab"}, {"sep": '"'},
]  # fmt: skip


def written(frame, options):
    path = Path(folder.name) / f"out{next(number)}.csv"
    try:
        result = frame.to_csv(path, **options)
        data = path.read_bytes()
        return result, data[:4] if options.get("compression") else str(data)
    finally:
        path.unlink(missing_ok=True)


def appended(frame):
    path = Path(folder.name) / f"out{next(number)}.csv"
    frame.to_csv(path, index=False)
    frame.to_csv(path, index=False, header=False, mode="a")
    return str(path.read_bytes())


def into(frame, options):
    out = io.StringIO()
    out.write("before\n")
    frame.to_csv(out, **options)
    return out.getvalue(), out.tell()


for name, frame in FRAMES.items():
    options = WRITES if len(frame) < 100_000 else WRITES[:3]
    calls = [(f"{o}", lambda f=frame, o=o: written(f, o)) for o in options]
    calls += [(f"text {o}", lambda f=frame, o=o: f.to_csv(**o)) for o in options] + [(f"stream {o}", lambda f=frame, o=o: into(f, o)) for o in options]
    calls += [("append", lambda f=frame: appended(f)), ("series", lambda f=frame: f.iloc[:, 0].to_csv()), ("bytes", lambda f=frame: (lambda b: (f.to_csv(b), b.getvalue()))(io.BytesIO())[1])]
    case(f"write {name}", lambda calls=calls: attempts(calls), *(("to_csv",) if name in ("wide", "one", "one text", "dated rows", "moments", "many rows", "extremes", "blank") else ()))
case("write to nowhere", lambda: attempts([("folder", lambda: wide.to_csv(f"{folder.name}/no/such/file.csv")), ("empty", lambda: wide.to_csv("")), ("number", lambda: wide.to_csv(5))]))
case("read what was written", lambda: pd.read_csv(io.StringIO(wide.to_csv(index=False))), "to_csv")

if __name__ == "__main__":
    main()
