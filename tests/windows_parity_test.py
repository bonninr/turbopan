"""Moving, growing and weighted windows of tables of many sizes, and dates in
even steps, each with and without acceleration (parity.py)."""
import sys
import warnings

import numpy as np
import pandas as pd

import parity
from parity import APPROX, EXACT, X86, attempts, main

inputs = []
# Off x86 the last bits of all windows differ, see parity.py, and by more in
# columns of numbers of all sizes.
MANY_SIZES = 16_000 if X86 else 0  # rows below which such columns are tried


def case(name, fn, *kernels, exact=EXACT):
    parity.case(name, fn, *kernels, exact=exact and X86)


def frame(n, seed):
    r = np.random.default_rng(seed)
    x = r.normal(100, 5, n)
    return pd.DataFrame({
        "f": x,
        "gaps": np.where(r.random(n) < 0.2, np.nan, x),
        "id": r.integers(-50, 50, n),
        "same": np.where(r.random(n) < 0.8, 3.7, 1.1),
        "wild": x * 10.0 ** r.integers(-9, 10, n) if n < MANY_SIZES else -x,
        "inf": np.where(r.random(n) < 0.05, np.inf, x),
        "zero": r.choice([0.0, -0.0, -1e-300, 1.0], n),
        "gone": np.full(n, np.nan),
    }, index=pd.date_range("2019-12-30", periods=n, freq="6h"))


HOWS = ("sum", "mean", "var", "std", "min", "max", "count", "median")
for n in (0, 1, 2, 3, 10, 129, 891, 5_000, 70_000):
    t = frame(n, 7 + n)
    inputs.append(t)
    exact = EXACT if n < 16_000 else APPROX
    windows = [{"window": 1}, {"window": 5}, {"window": 5, "min_periods": 1}, {"window": 20, "min_periods": 0}, {"window": 4, "center": True}, {"window": n + 3, "min_periods": 2}, {"window": 0}]
    windows += [{"window": 6, "closed": c, "min_periods": 2} for c in ("left", "both", "neither")] + [{"window": 7, "step": 2}, {"window": "2D"}, {"window": 5, "method": "table"}]
    for how in HOWS:
        calls = []
        for w in windows:
            calls.append((f"{how} {w}", lambda t=t, w=w, how=how: getattr(t.rolling(**w), how)()))
            calls.append((f"{how} {w} column", lambda t=t, w=w, how=how: getattr(t["wild"].rolling(**w), how)()))
        calls.append((f"{how} integers", lambda t=t, how=how: getattr(t["id"].rolling(3), how)()))
        calls.append((f"{how} growing", lambda t=t, how=how: getattr(t.expanding(), how)()))
        calls.append((f"{how} growing column", lambda t=t, how=how: getattr(t["gaps"].expanding(3), how)()))
        calls.append((f"{how} mixed", lambda t=t, how=how: getattr(t.assign(s="x").rolling(3), how)()))
        calls.append((f"{how} numeric only", lambda t=t, how=how: getattr(t.assign(s="x").rolling(3), how)(numeric_only=True)))
        calls.append((f"{how} chosen", lambda t=t, how=how: getattr(t.rolling(3)[["f", "id"]], how)()))
        calls.append((f"{how} numbered columns", lambda t=t, how=how: getattr(t.set_axis(range(8), axis=1).rolling(3), how)()))
        calls.append((f"{how} by group", lambda t=t, how=how: getattr(t.assign(k=np.arange(len(t)) % 3).groupby("k")["gaps"].rolling(4, min_periods=1), how)()))
        case(f"windows {how} {n}", lambda calls=calls: attempts(calls), exact=exact)
    calls = [(f"var {d} {how}", lambda t=t, d=d, how=how: getattr(t.rolling(4), how)(ddof=d)) for d in (0, 2, 5) for how in ("var", "std")]
    calls.append(("agg", lambda t=t: t["f"].rolling(3).agg(["mean", "std"])))
    calls.append(("apply", lambda t=t: t["f"][:200].rolling(3).apply(lambda x: x.max() - x.min(), raw=True)))
    calls.append(("bad", lambda t=t: t.rolling(3, min_periods=4).sum()))
    calls.append(("negative", lambda t=t: t.rolling(-1).sum()))
    calls.append(("float32", lambda t=t: t.astype("float32").rolling(3).mean()))
    calls.append(("attrs", lambda t=t: with_attrs(t).rolling(3).mean().attrs))
    calls.append(("nullable", lambda t=t: t["id"].astype("Int64").rolling(3).mean()))
    case(f"windows other {n}", lambda calls=calls: attempts(calls), exact=exact)

    calls = []
    for how in ("mean", "sum", "std", "var"):
        for w in ({"span": 12}, {"alpha": 0.3, "adjust": False}, {"halflife": 2, "ignore_na": True}, {"com": 0.5, "min_periods": 4}, {"alpha": 1}, {"span": 5, "adjust": False, "ignore_na": True}):
            calls.append((f"{how} {w}", lambda t=t, w=w, how=how: getattr(t.ewm(**w), how)()))
            calls.append((f"{how} {w} column", lambda t=t, w=w, how=how: getattr(t["gaps"].ewm(**w), how)()))
    calls.append(("times", lambda t=t: t["f"].ewm(halflife="1D", times=t.index).mean()))
    calls.append(("integers", lambda t=t: t["id"].ewm(span=3).mean()))
    calls.append(("named", lambda t=t: t["id"].ewm(span=3).agg(["mean", "std"])))
    case(f"weighted {n}", lambda calls=calls: attempts(calls), exact=EXACT)


# how columns move together
def of_columns(n, k, gaps, seed):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, k)) @ r.normal(size=(k, k)) + 100
    x[r.random((n, k)) < gaps] = np.nan
    return pd.DataFrame(x, columns=[f"c{j}" for j in range(k)])


for n in (1, 2, 3, 40, 1000, 70_000):
    for k in (1, 2, 5, 9):
        for gaps in (0, 0.001, 0.3, 1):
            t = of_columns(n, k, gaps, n + k)
            late = t[t.index > n // 2].reindex(t.index) if gaps == 0 else t
            calls = [(f"corr {least}", lambda t=t, least=least: t.corr(min_periods=least)) for least in (1, 2, 30)]
            calls.append(("cov", lambda t=t: t.cov()))
            calls.append(("cov least", lambda t=t: t.cov(min_periods=3)))
            calls.append(("late", lambda late=late: late.corr()))
            calls.append(("same", lambda t=t: t.assign(c0=2.5).corr()))
            calls.append(("infinite", lambda t=t: t.replace(t.iloc[0, 0], np.inf).corr()))
            calls.append(("ranks", lambda t=t: t[:500].corr("spearman")))
            calls.append(("corr of two", lambda t=t: t["c0"].corr(t["c0"] * 2 + 1)))
            case(f"together {n} {k} {gaps}", lambda calls=calls: attempts(calls), exact=EXACT if n * k < 50_000 else APPROX)
# several columns at once, among them such that jump, stand still or miss values
def side_by_side(n, k, gaps):
    r = np.random.default_rng(n * k)
    x = r.normal(size=(n, k)).cumsum(axis=0) + 100
    x[:, k // 2] = np.where(np.arange(n) // 25 % 3 == 1, 7.25, x[:, k // 2] * (10.0 ** r.integers(-12, 12, n) if n < MANY_SIZES else 1))
    x[:, 0] = np.where(np.arange(n) % 40 < 25, x[0, 0], -0.0)
    if k > 3:
        x[:, 3] = -np.abs(x[:, 3])
    x[r.random((n, k)) < gaps] = np.nan
    if gaps and n > 50:
        x[n // 2, -1] = np.inf
        x[: n // 3, 1] = np.nan
    return pd.DataFrame(x, columns=[f"c{j}" for j in range(k)])


for n in (1, 2, 30, 3000, 70_000):
    for k in (2, 3, 5, 8, 9, 17):
        if n > 50_000 and k not in (2, 5, 9):
            continue
        for gaps in (0, 0.001) if n > 50_000 else (0, 0.001, 0.4):
            t = side_by_side(n, k, gaps)
            calls = []
            windows = ((1, {}), (20, {}), (20, {"min_periods": 1}), (7, {"center": True}), (30, {"closed": "left"}), (12, {"closed": "both", "min_periods": 0}), (4000, {"min_periods": 2}))
            for window, more in windows[-2:] if n > 50_000 else windows:
                for how in ("sum", "mean", "std", "var", "min"):
                    if n < 16_000 or how not in ("std", "var"):  # there the column of all sizes differs by more
                        calls.append((f"{window} {more} {how}", lambda t=t, window=window, more=more, how=how: getattr(t.rolling(window, **more), how)()))
            for more in ({"span": 20}, {"alpha": 0.9, "min_periods": 3}, {"com": 5, "adjust": False}, {"halflife": 3, "ignore_na": True}):
                calls.append((f"ewm {more}", lambda t=t, more=more: (t.ewm(**more).mean(), t.ewm(**{**more, "adjust": True}).sum())))
            calls.append(("running", lambda t=t: (t.cumsum(), t.cummax(), t.cummin(), (t / 100).cumprod(), t.expanding().mean())))
            loose = APPROX if n >= 16_000 else EXACT
            case(f"beside {n} {k} {gaps}", lambda calls=calls: attempts(calls), exact=loose)


def warned(x):
    found = []
    for how in ("cumsum", "cumprod", "cummax", "cummin"):
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            result = getattr(x, how)()
        found.append((result, str([str(w.message) for w in log])))
    return tuple(found)


for n in (4, 500, 70_000):
    for name, x in {
        "over": np.full(n, 1e308),
        "gap": np.where(np.arange(n) % 3 == 1, np.nan, 1e308),
        "infinite": np.where(np.arange(n) % 2, np.inf, -np.inf),
        "one infinite": np.where(np.arange(n) == 2, np.inf, 1.0),
        "tiny": np.full(n, 1e-300),
        "missing": np.where(np.arange(n) % 3 == 1, np.nan, 1.0),
    }.items():
        case(f"warnings {name} {n}", lambda x=x: (warned(pd.Series(x)), warned(pd.DataFrame({"a": x, "b": x, "c": 1.0})), warned(pd.DataFrame(np.array([x] * 5).T))))
case("corr small", lambda: of_columns(50, 3, 0, 1).corr(), "corr")
case("corr small with gaps", lambda: (of_columns(50, 3, 0.1, 1).corr(), of_columns(50, 3, 0.1, 1).cov()))
case("corr wide with gaps", lambda: of_columns(900, 40, 0.1, 1).corr(), "corr")


def labelled(x):
    return x, x.index.freqstr


def with_attrs(t):
    t = t.copy()
    t.attrs["from"] = "test"
    return t


t = frame(891, 1)
case("rolling column small", lambda t=t: t["f"].rolling(20).mean(), "rolling")
case("rolling frame small", lambda t=t: t[["f", "id"]].rolling(20).std(), "rolling")
case("ewm small", lambda t=t: t["f"].ewm(span=12).mean(), "rolling")
case("expanding small", lambda t=t: t["f"].expanding().max(), "rolling")

# dates in even steps
STEPS = ["ME", "MS", "QE", "QS", "YE", "YS", "W", "W-WED", "2ME", "3MS", "2QE-JAN", "QS-FEB", "QE-NOV", "YE-JUN", "YS-MAR", "5YE", "2W-FRI", "BME", "BMS", "BQE", "SME", "B", "D", "6h", "WOM-2TUE", "-1ME", "-2W", "0ME", "100000MS"]
for unit in ("s", "ms", "us", "ns"):
    calls = []
    for step in STEPS:
        for start, end in (("2020-01-31", "2023-05-31"), ("2020-02-29 13:14:15.123", "2021-03-01 13:14"), ("1960-05-07 23:59:59", "1971-01-01"), ("2020-01-15", "2020-01-20"), ("2021-01-01", "2020-01-01"), ("2020-03-01", "2020-03-01")):
            for more in ({}, {"tz": "Europe/Berlin"}, {"inclusive": "left"}, {"normalize": True}):
                calls.append((f"{step} {start} {end} {more}", lambda step=step, start=start, end=end, more=more, unit=unit: pd.date_range(start, end, freq=step, unit=unit, **more)))
            for periods in (0, 1, 2, 30):
                calls.append((f"{step} {start} {periods}", lambda step=step, start=start, periods=periods, unit=unit: pd.date_range(start, periods=periods, freq=step, unit=unit)))
                calls.append((f"{step} {periods} {end}", lambda step=step, end=end, periods=periods, unit=unit: pd.date_range(end=end, periods=periods, freq=step, unit=unit)))
        calls.append((f"{step} edge", lambda step=step, unit=unit: pd.date_range("2262-01-01", periods=9, freq=step, unit=unit)))
        calls.append((f"{step} edge end", lambda step=step, unit=unit: pd.date_range("2261-11-30", "2262-04-11", freq=step, unit=unit)))
        calls.append((f"{step} early", lambda step=step, unit=unit: pd.date_range(end="1677-12-31", periods=9, freq=step, unit=unit)))
    for k in range(0, len(calls), 200):
        case(f"dates {unit} from {k}", lambda calls=calls[k : k + 200]: attempts(calls))
case("dates normalized step", lambda: pd.date_range("2020-01-01 12:00", periods=4, freq=pd.offsets.MonthEnd(normalize=True)))
case("dates months", lambda: pd.date_range("2020-01-31 12:00", periods=40, freq="ME"), "date_steps")
case("dates weeks", lambda: pd.date_range("2020-01-31", "2024-01-31", freq="W-MON", name="w"), "date_steps")
for step in ("ME", "MS", "QE", "W", "YE", "2ME"):
    for closed in ("left", "right"):
        case(f"resample {step} {closed}", lambda t=t, step=step, closed=closed: t[["f", "id"]].resample(step, closed=closed).agg(["mean", "last"]), "time_bins")

for n in (1, 2, 30, 891, 60_000):
    t = frame(n, n)[["f", "gaps", "id"]]
    uneven = t.set_axis(pd.Timestamp("2021-01-31 23:59:59.999") + pd.to_timedelta(np.random.default_rng(n).integers(0, 10**9, n), unit="s"))
    zoned = t.set_axis(t.index.tz_localize("Europe/Berlin", ambiguous=True, nonexistent="shift_forward"))
    broken = uneven.set_axis(uneven.index.where(np.arange(n) % 7 != 1))
    calls = []
    for step in ("ME", "MS", "QE", "QS", "YE", "YS", "W", "W-THU", "2ME", "3W", "2QE-FEB", "BME", "SME", "B", "D", "36h", "10YE"):
        for name, x in {"even": t, "uneven": uneven, "zoned": zoned, "broken": broken, "seconds": uneven.set_axis(uneven.index.as_unit("s")), "named": t.rename_axis("when")}.items():
            if len(x) > 1000 and step in ("36h", "B", "D"):
                continue
            for more in ({}, {"closed": "left"}, {"closed": "right"}, {"label": "left"}, {"label": "right", "closed": "left"}, {"origin": "end"}):
                calls.append((f"{step} {name} {more}", lambda x=x, step=step, more=more: labelled(x.resample(step, **more).last())))
        for how in ("sum", "min", "first", "count", "size", "std", "ohlc", "ffill"):
            calls.append((f"{step} {how}", lambda t=t, step=step, how=how: labelled(getattr(t["gaps"].resample(step), how)())))
        for name, x in {"even": t, "sorted": uneven.sort_index(kind="stable"), "broken": broken}.items():
            calls.append((f"{step} {name} numbers", lambda x=x, step=step: labelled(x.groupby(pd.Grouper(freq=step)).ngroup())))
            calls.append((f"{step} {name} transform", lambda x=x, step=step: labelled(x["id"].resample(step).transform("max"))))
        calls.append((f"{step} grouper", lambda t=t, step=step: t.reset_index().groupby(pd.Grouper(key="index", freq=step))["f"].max()))
        calls.append((f"{step} grouper and key", lambda t=t, step=step: t.assign(k=t["id"] % 2).groupby(["k", pd.Grouper(freq=step)])["f"].max()))
        calls.append((f"{step} bins", lambda t=t, step=step: {str(k): len(v) for k, v in t.resample(step)}))
    for k in range(0, len(calls), 200):
        case(f"resample {n} from {k}", lambda calls=calls[k : k + 200]: attempts(calls), exact=EXACT if n < 16_000 else APPROX)

# a time step among several keys
def with_levels(x):
    index = x.index
    levels = index.levels if isinstance(index, pd.MultiIndex) else [index]
    return x, [(str(k.dtype), getattr(k, "freqstr", None), list(map(str, k[:400]))) for k in levels]


for n in (1, 40, 3_000, 90_000):
    r = np.random.default_rng(n)
    when = pd.Timestamp("2023-11-28 13:00") + pd.to_timedelta(r.integers(0, 90 * 86400, n), "s")
    t = pd.DataFrame({"when": when, "land": r.choice(["b", "a", "d", "c"], n), "k": r.integers(0, 5, n), "x": r.normal(size=n), "y": r.integers(0, 99, n)})
    t["gone"] = t["when"].where(t["k"] > 0)
    calls = []
    for step in ("MS", "ME", "W", "D", "7D", "6h", "QE", "2MS") if n < 50_000 else ("MS", "W", "6h"):
        for more in ({}, {"closed": "right"}, {"label": "right", "closed": "left"}) if n < 50_000 else ({},):
            by = ["land", pd.Grouper(key="when", freq=step, **more)]
            for how in ("sum", "mean", "count", "max", "nunique"):
                calls.append((f"{step} {how} {more}", lambda t=t, by=by, how=how: with_levels(getattr(t.groupby(by)["x"], how)())))
            calls += [
                (f"{step} unstack {more}", lambda t=t, by=by: with_levels(t.groupby(by)["y"].sum().unstack(0))),
                (f"{step} flat {more}", lambda t=t, by=by: with_levels(t.groupby(by, as_index=False)["y"].sum())),
                (f"{step} frame {more}", lambda t=t, by=by: with_levels(t.groupby(by[::-1])[["x", "y"]].agg({"x": "min", "y": ["max", "sum"]}))),
                (f"{step} rest {more}", lambda t=t, by=by: with_levels(t.drop(columns="gone").groupby(by).max())),
                (f"{step} unsorted {more}", lambda t=t, by=by: with_levels(t.groupby(by, sort=False)["y"].sum())),
                (f"{step} transform {more}", lambda t=t, by=by: with_levels(t.groupby(by)["x"].transform("mean"))),
                (f"{step} numbers {more}", lambda t=t, by=by: (with_levels(t.groupby(by).ngroup()), t.groupby(by).ngroups, with_levels(t.groupby(by).size()))),
                (f"{step} alone {more}", lambda t=t, by=by: with_levels(t.groupby(by[1:])["x"].sum())),
            ]
        if n < 50_000:
            by = ["k", pd.Grouper(key="when", freq=step)]
            calls += [
                (f"{step} parts", lambda t=t, by=by: tuple((str(k), v) for k, v in t.groupby(by))),
                (f"{step} groups", lambda t=t, by=by: {str(k): list(v) for k, v in t.groupby(by).groups.items()}),
                (f"{step} indices", lambda t=t, by=by: {str(k): list(v) for k, v in t.groupby(by).indices.items()}),
                (f"{step} apply", lambda t=t, by=by: with_levels(t.groupby(by)["x"].apply(lambda s: s.iloc[-1]))),
            ]
        calls += [
            (f"{step} gone", lambda t=t, step=step: with_levels(t.groupby(["land", pd.Grouper(key="gone", freq=step)])["x"].sum())),
            (f"{step} not there", lambda t=t, step=step: t.groupby(["land", pd.Grouper(key="no", freq=step)])["x"].sum()),
            (f"{step} of the index", lambda t=t, step=step: with_levels(t.set_index("when").groupby([pd.Grouper(freq=step), "land"])["x"].sum())),
            (f"{step} two", lambda t=t, step=step: with_levels(t.groupby([pd.Grouper(key="when", freq=step), pd.Grouper(key="land")])["x"].sum())),
            (f"{step} twice", lambda t=t, step=step: with_levels(t.groupby([pd.Grouper(key="when", freq=step), pd.Grouper(key="when", freq="YS")])["x"].sum())),
        ]
    case(f"time step among keys {n}", lambda calls=calls: attempts(calls), exact=EXACT if n < 16_000 else APPROX)

# bins of days, hours, minutes
for n, more in ((1, {}), (3_000, {}), (3_000, {"unit": "ns"}), (3_000, {"start": "1969-12-28 23:17:05", "unit": "s"}), (90_000, {})):
    rows = pd.date_range(**{"start": "2021-01-30 23:52:17", "periods": n, "freq": "47s", **more})
    t = pd.DataFrame({"f": np.random.default_rng(n).normal(size=n), "id": np.arange(n)}, index=rows)
    calls = [("s", lambda t=t: labelled(t.resample("s").agg({"f": "mean", "id": "max"})))]  # up to 4 million bins: more of them take gigabytes
    for step in ("D", "7D", "h", "5h", "min", "15min", "90s", "s", "500ms")[: 7 if n > 50_000 else 9]:
        for options in ({}, {"closed": "left"}, {"closed": "right"}, {"label": "right"}, {"closed": "right", "label": "right"}, {"origin": "start"}, {"origin": "epoch"}, {"offset": "3min"}):
            calls.append((f"{step} {options}", lambda t=t, step=step, options=options: labelled(t.resample(step, **options).agg({"f": "mean", "id": "max"}))))
        calls.append((f"{step} ohlc", lambda t=t, step=step: labelled(t["f"].resample(step).ohlc())))
        calls.append((f"{step} mixed", lambda t=t, step=step: labelled(t[::-1]["f"].resample(step).sum())))
        calls.append((f"{step} by", lambda t=t, step=step: t.groupby([pd.Grouper(freq=step), t["id"] % 3])["f"].sum()))
    case(f"clock {n} {more}", lambda calls=calls: attempts(calls), "time_bins", exact=EXACT if n < 16_000 else APPROX)

# windows of two columns on several threads
rng = np.random.default_rng(5)
x, y = pd.Series(rng.normal(size=90_000)), pd.Series(rng.normal(size=90_000))
for window in (5, 1000, 60_000):
    for how in ("corr", "cov"):
        case(f"rolling {how} {window}", lambda window=window, how=how: getattr(x.rolling(window), how)(y), exact=APPROX)
        case(f"rolling {how} {window} gaps", lambda window=window, how=how: getattr(x.where(x > -1).rolling(window, min_periods=2), how)(y), exact=APPROX)

if __name__ == "__main__":
    sys.exit(main(*inputs))
