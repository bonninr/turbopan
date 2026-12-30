"""Whole-column operations of everyday scripts (quantiles, bins, dates from
text, dummies, ...), each with and without acceleration (parity.py)."""
import sys

import numpy as np
import pandas as pd

from parity import APPROX, case, main

N = 120_000
rng = np.random.default_rng(11)


def with_missing(values, share=0.1):
    values = values.astype(float)
    values[rng.random(len(values)) < share] = np.nan
    return values


f = rng.normal(size=N)
df = pd.DataFrame({
    "f": f,
    "fn": with_missing(f * 3),
    "few": rng.integers(0, 7, N).astype(float),
    "i": rng.integers(-(2**40), 2**40, N),
    "small": rng.integers(0, 90, N),
    "same": np.ones(N),
    "sorted": np.sort(f),
    "inf": np.where(rng.random(N) < 0.01, np.inf, np.where(rng.random(N) < 0.01, -np.inf, f)),
    "none": np.full(N, np.nan),
    "zeros": np.where(rng.random(N) < 0.5, 0.0, -0.0),
    "wide": f * 10.0 ** rng.integers(-300, 300, N),
})
dates = pd.DataFrame({"t": pd.Timestamp("2012-01-01") + pd.to_timedelta(rng.integers(0, 10**9, N), unit="s")})
dates["tn"] = dates["t"].mask(rng.random(N) < 0.1)
floats = [c for c in df if df[c].dtype == float]

# --- quantiles -------------------------------------------------------------
for name in df:
    native = ("quantile",)
    case(f"quantile {name}", lambda name=name: df[name].quantile(), *native)
    case(f"quantile list {name}", lambda name=name: df[name].quantile([0, 0.001, 0.25, 0.5, 0.75, 1 / 3, 1]), *native)
    case(f"quantile unsorted {name}", lambda name=name: df[name].quantile([0.9, 0.1, 0.9]), *native)
    for kind in ("lower", "higher", "midpoint", "nearest"):
        case(f"quantile {kind} {name}", lambda name=name, kind=kind: df[name].quantile([0.2, 0.7], interpolation=kind))
    case(f"describe {name}", lambda name=name: df[name].describe(), exact=APPROX)
    case(f"describe share {name}", lambda name=name: df[name].describe(percentiles=[0.01, 0.99]), exact=APPROX)
case("quantile frame", lambda: df[["f", "wide", "sorted"]].quantile([0.1, 0.5]), "quantile")
case("quantile frame nan", lambda: df[["f", "fn", "none"]].quantile([0.1, 0.5]), "quantile")
case("quantile frame ints", lambda: df[["i", "small"]].quantile(0.3), "quantile")
case("quantile mixed", lambda: df.quantile(0.3), "quantile")
case("quantile columns", lambda: df[["f", "fn"]].quantile(0.3, axis=1))
case("quantile float32", lambda: df["f"].astype("float32").quantile(0.3))
case("quantile bool", lambda: (df["f"] > 0).astype(int).quantile([0.3, 0.6]), "quantile")
case("quantile dates", lambda: dates["t"].quantile([0.1, 0.77]))
case("quantile dates nat", lambda: dates["tn"].quantile([0.1, 0.77]))
case("quantile bad", lambda: df["f"].quantile(1.5))
case("quantile nullable", lambda: df["fn"].astype("Float64").quantile([0.1, 0.5]))
case("quantile few rows", lambda: df["fn"][:9].quantile([0.1, 0.5]))
case("describe frame", lambda: df.describe(), exact=APPROX)
case("describe dates", lambda: dates.describe(), exact=APPROX)

# --- bins ------------------------------------------------------------------
edges = [-2, -1.0, 0, 0.5, 1, 2.5]
for name in ("f", "fn", "few", "inf", "zeros"):
    case(f"cut {name}", lambda name=name: pd.cut(df[name], edges), "cut")
    case(f"cut left {name}", lambda name=name: pd.cut(df[name], edges, right=False, labels=False), "cut")
    case(f"cut labels {name}", lambda name=name: pd.cut(df[name], edges, labels=list("abcde")), "cut")
for name in ("small", "i"):
    case(f"cut ints {name}", lambda name=name: pd.cut(df[name], [-1, 12, 18, 35, 60, 100]), "cut")
    case(f"cut left ints {name}", lambda name=name: pd.cut(df[name], [0, 12, 18, 35, 60, 90], right=False, include_lowest=True), "cut")
    case(f"cut float edges {name}", lambda name=name: pd.cut(df[name], [-1, 12.5, 18, np.inf]), "cut")
case("cut many", lambda: pd.cut(df["f"], np.linspace(-3, 3, 200)), "searchsorted")
case("cut count", lambda: pd.cut(df["f"], 10, retbins=True), "cut")
case("cut infinite", lambda: pd.cut(df["fn"], [-np.inf, 0, np.inf]), "cut")
case("cut unsorted", lambda: pd.cut(df["f"], [0, 1, 0.5]))
case("cut same edges", lambda: pd.cut(df["f"], [0, 1, 1, 2]))
case("cut drop", lambda: pd.cut(df["f"], [0, 1, 1, 2], duplicates="drop"))
case("cut dates", lambda: pd.cut(dates["tn"], pd.to_datetime(["2012-02-01", "2020-01-01", "2030-01-01"])))
case("qcut", lambda: pd.qcut(df["f"], 10), "quantile", "cut")
case("qcut nan", lambda: pd.qcut(df["fn"], [0, 0.1, 0.5, 1], labels=False), "quantile", "cut")
case("qcut few", lambda: pd.qcut(df["few"], 5, duplicates="drop"), "cut")
for side in ("left", "right"):
    for bounds in (np.arange(-3.0, 3), np.array([0.0]), np.array([-0.0, 0.0, 0.5]), np.sort(f[:5000]), np.array([-np.inf, 0, np.inf])):
        for name in ("f", "fn", "inf", "none", "zeros"):
            case(f"searchsorted {name} {side} {len(bounds)}", lambda name=name, side=side, bounds=bounds: pd.Index(bounds).searchsorted(df[name], side=side), "searchsorted")
    case(f"searchsorted nan bound {side}", lambda side=side: pd.Series([0.0, 1, np.nan]).searchsorted(df["fn"], side=side))
    case(f"searchsorted ints {side}", lambda side=side: pd.Series([0, 5, 5, 60]).searchsorted(df["small"], side=side), "searchsorted")

# --- dates from text -------------------------------------------------------
M = 12_000
moments = dates["t"][:M]
some = rng.random(M) < 0.05


def column(texts, missing=False):
    texts = texts.astype(object)
    if missing:
        texts = texts.mask(some, None)
    return texts.astype("str")


formats = {
    "day": "%Y-%m-%d", "iso": "%Y-%m-%d %H:%M:%S", "isoT": "%Y-%m-%dT%H:%M:%S.%f", "digits": "%Y%m%d", "us": "%m/%d/%Y", "us time": "%m/%d/%Y %H:%M",
    "european": "%d.%m.%Y %H:%M:%S", "names": "%d %b %Y", "full names": "%B %d, %Y", "short year": "%d-%b-%y", "clock": "%Y-%m-%d %I:%M %p", "month": "%Y-%m",
    "slashes": "%Y/%m/%d %H:%M",
}
texts = {}
for name, format in formats.items():
    texts[name] = column(moments.dt.strftime(format))
    texts[f"{name} missing"] = column(moments.dt.strftime(format), True)
for name, series in texts.items():
    format = formats[name.removesuffix(" missing")]
    case(f"to_datetime {name}", lambda series=series: pd.to_datetime(series), *(() if name.startswith(("month", "clock", "short")) else ("text_dates",)))
    case(f"to_datetime format {name}", lambda series=series, format=format: pd.to_datetime(series, format=format), "text_dates")
    case(f"to_datetime coerce {name}", lambda series=series: pd.to_datetime(series, errors="coerce"))
    case(f"to_datetime dayfirst {name}", lambda series=series: pd.to_datetime(series, dayfirst=True))
    case(f"to_datetime utc {name}", lambda series=series: pd.to_datetime(series, utc=True))
    case(f"to_datetime few {name}", lambda series=series: pd.to_datetime(series[:60]))
    case(f"to_datetime no cache {name}", lambda series=series: pd.to_datetime(series, cache=False))
short = moments.dt.strftime("%m/%d/%Y %H:%M").str.replace(r"\b0(\d)", r"\1", regex=True)
case("to_datetime one digit", lambda: pd.to_datetime(short, format="%m/%d/%Y %H:%M"), "text_dates")
case("to_datetime one digit guess", lambda: pd.to_datetime(short))
iso = moments.dt.strftime("%Y-%m-%d")
for name, odd in {"bad": "2012-13-01", "leap": "2013-02-29", "space": "2013-02-02 ", "nat": "NaT", "empty": "", "short": "2013-2-2", "now": "now", "zone": "2013-02-02T00:00:00Z",
                  "long": "2013-02-02 10:00:00", "early": "0001-01-01", "late": "9999-12-31", "zero": "0000-01-01", "accent": "2013-02-0\u0664"}.items():
    changed = iso.copy()
    changed.iloc[M // 2] = odd
    if name != "now":
        case(f"to_datetime {name}", lambda changed=changed: pd.to_datetime(changed))
        case(f"to_datetime {name} coerce", lambda changed=changed: pd.to_datetime(changed, errors="coerce"))
    first = iso.copy()
    first.iloc[0] = odd
    if name != "now":
        case(f"to_datetime first {name}", lambda first=first: pd.to_datetime(first, errors="coerce"))
objects = iso.astype(object)
case("to_datetime objects", lambda: pd.to_datetime(objects), "text_dates")
case("to_datetime array", lambda: pd.to_datetime(objects.to_numpy()), "text_dates")
case("to_datetime index", lambda: pd.to_datetime(pd.Index(iso, name="day")), "text_dates")
case("to_datetime list", lambda: pd.to_datetime(objects[:5000].tolist()))
mixed = objects.copy()
mixed.iloc[5] = pd.Timestamp("2012-01-01 05:00")
case("to_datetime mixed", lambda: pd.to_datetime(mixed))
case("to_datetime none", lambda: pd.to_datetime(pd.Series([None] * 1000, dtype="str")))
case("to_datetime names", lambda: pd.to_datetime(iso.rename("x").set_axis(np.arange(M) * 2)), "text_dates")

# --- texts from dates ------------------------------------------------------
far = pd.Series(pd.to_datetime(["1000-01-01 00:00:01", "1969-12-31 23:59:59.999999", None, "1900-02-28", "2000-02-29 12:00", "9999-12-31"] * 50, format="ISO8601"))
early = pd.Series(pd.to_datetime(["0999-01-01", "2000-02-29"] * 50))
parts = pd.Series(pd.to_datetime(rng.integers(-(2**61), 2**61, M)))
for name, series in {"t": moments, "tn": dates["tn"][:M], "far": far, "days": moments.dt.normalize(), "ns": parts, "s": moments.astype("M8[s]"), "ms": moments.astype("M8[ms]")}.items():
    for format in (*formats.values(), "%j|%A|%a|%p %%", "x", "%H%%", "%-d", "%e", "%Y\u00e9", "%c", "%U"):
        native = () if format in ("%-d", "%e", "%Y\u00e9", "%c", "%U") else ("date_texts",)
        if sys.platform == "win32" and "%y" in format and series.dt.year.min() < 1900:
            native = ()
        case(f"strftime {name} {format!a}", lambda series=series, format=format: series.dt.strftime(format), *native)
    case(f"dates to str {name}", lambda series=series: series.astype(str))
    case(f"dates to object str {name}", lambda series=series: series.astype(object).astype(str))
    case(f"dates index {name}", lambda series=series: pd.DatetimeIndex(series).strftime("%d/%m/%Y"), "date_texts")
case("strftime early", lambda: early.dt.strftime("%Y-%m"))
case("dates to str early", lambda: early.astype(str))
case("strftime zone", lambda: moments.dt.tz_localize("UTC").dt.strftime("%Y-%m %Z"))
case("strftime list", lambda: moments.dt.strftime(["%Y"]))


if __name__ == "__main__":
    sys.exit(main(df, dates))
