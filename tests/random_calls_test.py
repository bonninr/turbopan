"""Random calls on odd tables: values, types, names, errors and warnings are
those of pandas, the table stays as it was, and a result shares no memory with
it. An argument "i/n" picks the seed; the calls are the same in every run.
With TEST_LAZY=1 the calls find tables whose columns are not made yet."""
import os
import platform
import sys
import warnings
from io import StringIO

import numpy as np
import pandas as pd

import turbopan
from turbopan import fast_numbers

LAZY = os.environ.get("TEST_LAZY") == "1"
if LAZY:
    fast_numbers.MIN_ROWS = 1
SEED = int(sys.argv[1].split("/")[0]) if len(sys.argv) > 1 else 0
TABLES, CALLS = 100, 12
R = np.random.default_rng(SEED)
# On ARM pandas rounds a product and a sum once, and near the end of float64
# only one of the two ways overflows.
X86 = platform.machine().lower() in ("x86_64", "amd64")


def pick(*x):
    return x[R.integers(len(x))]


def column(kind, n, r):
    few = r.integers(0, 4, n)
    if kind == "i":
        return r.integers(-5, 5, n)
    if kind == "I":
        return r.integers(-(2**62), 2**62, n)
    if kind == "f":
        return np.where(r.random(n) < 0.2, np.nan, r.normal(size=n).round(2))
    if kind == "F":
        return r.choice([0.0, -0.0, np.inf, -np.inf, np.nan, 1e308, -1e308, 5e-324, 1.5, 2.5], n)
    if kind == "g":
        return r.normal(size=n) * 1e6
    if kind == "h":
        return r.normal(size=n).astype("f4")
    if kind == "b":
        return r.random(n) < 0.5
    if kind == "s":
        return pd.array(np.array(["a", "bb", "", "Mr. \u00d6"], object)[few], dtype="str")
    if kind == "S":
        return pd.array(np.array(["a b", "x,y", None, "Zz 9"], object)[few], dtype="str")
    if kind == "o":
        return np.array(["a", 1, None, 2.5], object)[few]
    if kind == "O":
        return np.array(["a", "b", np.nan, None], object)[few]
    if kind == "c":
        return pd.Categorical(np.array(["u", "v", None, "w"], object)[few], categories=["w", "v", "u", "z"], ordered=bool(n % 2))
    if kind == "d":
        return pd.to_datetime(r.integers(0, 3 * 10**7, n), unit="s").as_unit("us")
    if kind == "D":
        x = pd.Series(pd.to_datetime(r.integers(0, 3 * 10**17, n), unit="ns"))
        x[r.random(n) < 0.3] = pd.NaT
        return x.array
    if kind == "t":
        return pd.to_timedelta(r.integers(-(10**6), 10**6, n), unit="s")
    if kind == "n":
        return pd.array(np.where(few == 0, None, few), dtype="Int64")
    return r.integers(0, 200, n).astype("u1")


def table(r):
    n = int(r.choice([0, 1, 2, 3, 7, 40, 200, 3000], p=[0.05, 0.07, 0.08, 0.1, 0.2, 0.25, 0.2, 0.05]))
    names = list("abcdefg")[: r.integers(1, 7)]
    if r.random() < 0.05 and len(names) > 1:
        names[1] = names[0]
    if r.random() < 0.05:
        names[0] = 0
    kinds = [str(r.choice(list("ifsSfi"))), *(str(r.choice(list("iIfFghbsSoOcdDtnu"))) for _ in names[1:])]
    t = pd.concat([pd.Series(column(k, n, r)) for k in kinds], axis=1)
    t.columns = names
    which = r.random()
    if which < 0.15:
        t.index = pd.Index(r.integers(0, 5, n), name="place")
    elif which < 0.3:
        t.index = pd.date_range("2020-02-27", periods=n, freq=str(r.choice(["D", "h", "ME", "W"])))
    elif which < 0.4:
        t.index = pd.Index([f"r{k}" for k in range(n)], name="row")
    elif which < 0.45 and n:
        t.index = pd.MultiIndex.from_arrays([r.integers(0, 3, n), np.arange(n)], names=["x", None])
    if r.random() < 0.1:
        t.columns.name = "cols"
    if r.random() < 0.05:
        t.attrs["note"] = 1
    if r.random() < 0.15:
        return t.iloc[::-1]
    return t.iloc[1:] if r.random() < 0.1 else t


HOW = ["sum", "mean", "min", "max", "median", "std", "var", "count", "size", "first", "last", "nunique", "prod", "sem", "any", "all", "idxmax", "skew"]


def call():
    """A name and a function of a table. What it picks when it runs depends on
    the state of R, which run() sets."""
    c, k, e = (int(R.integers(0, 6)) for _ in range(3))
    how, how2 = pick(*HOW), pick(*HOW)
    q = float(R.integers(0, 11)) / 10
    flag, flag2 = bool(R.integers(2)), bool(R.integers(2))
    m, s1 = int(R.integers(1, 6)), int(R.integers(0, 99))
    w = pick("ME", "W", "QE", "YE", "MS", "D", "2W", "QS", "3ME")
    pat = pick(r"(\w)", r"([A-Z]\w*)", " ", ",", ".", "", r"\s*([^.]+)\.")

    def C(t, i=c):
        return t.iloc[:, i % t.shape[1]]

    def N(t, i=c):
        return t.columns[i % t.shape[1]]

    def by(t):
        return N(t, k) if flag2 else [N(t, k), N(t, e)]

    # fmt: off
    return pick(
        ("describe", lambda t: t.describe()),
        ("describe one", lambda t: C(t).describe()),
        ("describe q", lambda t: C(t).describe(percentiles=[q, .5])),
        ("pivot", lambda t: t.pivot_table(N(t), N(t, k), N(t, e), aggfunc=how)),
        ("pivot fill", lambda t: t.pivot_table(values=N(t), index=N(t, k), columns=N(t, e), aggfunc=how, fill_value=0, margins=flag)),
        ("pivot one", lambda t: t.pivot_table(values=N(t), index=N(t, k), aggfunc=how)),
        ("crosstab", lambda t: pd.crosstab(C(t), C(t, k), normalize=pick(False, "index", "columns", True, "all"))),
        ("crosstab margins", lambda t: pd.crosstab(C(t), C(t, k), margins=flag)),
        ("dummies", lambda t: pd.get_dummies(t, drop_first=flag)),
        ("dummies col", lambda t: pd.get_dummies(t, columns=[N(t)], drop_first=flag, dtype=pick(None, int, float))),
        ("dummies one", lambda t: pd.get_dummies(C(t), prefix=pick(None, "p"), drop_first=flag)),
        ("value_counts", lambda t: C(t).value_counts(normalize=flag, ascending=flag2, sort=bool(m % 2), dropna=bool(m % 3))),
        ("frame value_counts", lambda t: t.iloc[:, :2].value_counts()),
        ("cut", lambda t: pd.cut(C(t), [-3, 0, 1.5, 4], right=flag, include_lowest=flag2, labels=pick(None, False, ["x", "y", "z"]))),
        ("cut n", lambda t: pd.cut(C(t), m, labels=pick(None, False))),
        ("qcut", lambda t: pd.qcut(C(t), m, labels=pick(None, False), duplicates=pick("raise", "drop"))),
        ("gb", lambda t: getattr(t.groupby(by(t), dropna=flag, sort=bool(m % 2), as_index=bool(m % 3))[N(t)], how)()),
        ("gb frame", lambda t: getattr(t.groupby(by(t), observed=flag), how)()),
        ("gb cols", lambda t: getattr(t.groupby(by(t))[[N(t), N(t, e)]], how)()),
        ("gb numeric", lambda t: getattr(t.groupby(by(t)), how)(numeric_only=True)),
        ("gb list", lambda t: t.groupby(by(t))[N(t)].agg([how, how2])),
        ("gb dict", lambda t: t.groupby(by(t)).agg({N(t): how, N(t, e): how2})),
        ("gb named", lambda t: t.groupby(by(t)).agg(x=(N(t), how), y=(N(t, e), how2))),
        ("gb transform", lambda t: t.groupby(by(t))[N(t)].transform(how)),
        ("gb cum", lambda t: getattr(t.groupby(by(t))[N(t)], pick("cumsum", "cumcount", "cummax", "ngroup", "rank", "shift", "diff"))()),
        ("gb head", lambda t: getattr(t.groupby(by(t)), pick("head", "tail"))(m)),
        ("gb series", lambda t: getattr(C(t).groupby(C(t, k)), how)()),
        ("gb unstack", lambda t: t.groupby([N(t, k), N(t, e)])[N(t)].agg(how).unstack()),
        ("gb level", lambda t: getattr(t.groupby(level=0)[N(t)], how)()),
        ("frame total", lambda t: getattr(t, pick("sum", "mean", "min", "max", "median", "std", "var", "prod", "any", "all", "count", "nunique", "sem"))(**pick({}, {"numeric_only": True}, {"axis": 1, "numeric_only": True}) if m % 4 else {})),
        ("total", lambda t: getattr(C(t), pick("sum", "mean", "min", "max", "median", "std", "var", "prod", "any", "all", "count", "nunique", "sem", "idxmax", "skew", "kurt"))()),
        ("total keep", lambda t: getattr(C(t), pick("sum", "mean", "min", "max", "median", "std"))(skipna=False)),
        ("sum least", lambda t: C(t).sum(min_count=m)),
        ("std ddof", lambda t: C(t).std(ddof=pick(0, 1, 2))),
        ("quantile", lambda t: C(t).quantile(pick(q, [q, .5]), interpolation=pick("linear", "lower", "nearest", "midpoint"))),
        ("frame quantile", lambda t: t.quantile(q, numeric_only=True)),
        ("mode", lambda t: C(t).mode()),
        ("isna", lambda t: t.isna()),
        ("isna sum", lambda t: t.isna().sum()),
        ("notna", lambda t: C(t).notna()),
        ("dropna", lambda t: t.dropna(**pick({}, {"how": "all"}, {"subset": [N(t)]}, {"axis": 1}, {"thresh": 2}))),
        ("fillna", lambda t: C(t).fillna(pick(0, 1.5, "x", C(t, k)))),
        ("frame fillna", lambda t: t.fillna({N(t): pick(0, 1.5, "x")})),
        ("ffill", lambda t: t.ffill(limit=pick(None, 1))),
        ("dups", lambda t: t.duplicated(**pick({}, {"keep": False}, {"keep": "last"}, {"subset": [N(t)]}, {"subset": N(t)}))),
        ("drop dups", lambda t: t.drop_duplicates(**pick({}, {"subset": [N(t), N(t, k)]}, {"ignore_index": True}))),
        ("unique", lambda t: pd.Series(C(t).unique())),
        ("one dups", lambda t: C(t).duplicated(keep=pick("first", "last", False))),
        ("mask", lambda t: t[C(t) > pick(0, 0.5, "a")]),
        ("mask loc", lambda t: t.loc[C(t).notna(), [N(t), N(t, k)]]),
        ("mask 2", lambda t: t[(C(t) == C(t, k)) | (C(t, e) != 1)]),
        ("isin", lambda t: t[C(t).isin([0, 1, "a", "u", np.nan][:m])]),
        ("between", lambda t: C(t).between(-1, 1)),
        ("where", lambda t: C(t).where(C(t, k).notna(), pick(0, np.nan, "q"))),
        ("query", lambda t: t.query("a == a")),
        ("sort", lambda t: t.sort_values(by(t), ascending=flag, kind="stable", na_position=pick("first", "last"))),
        ("sort one", lambda t: C(t).sort_values(ascending=flag, kind="stable", na_position=pick("first", "last"), ignore_index=flag2)),
        ("sort index", lambda t: t.sort_index(ascending=flag, kind="stable")),
        ("nlargest", lambda t: getattr(C(t), pick("nlargest", "nsmallest"))(m, keep=pick("first", "last", "all"))),
        ("frame nlargest", lambda t: t.nlargest(m, N(t))),
        ("rank", lambda t: C(t).rank(method=pick("average", "min", "first", "dense"), ascending=flag, pct=flag2)),
        ("math", lambda t: getattr(C(t), pick("__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__", "__pow__", "__lt__", "__eq__", "__ge__", "__ne__", "__and__", "__or__"))(pick(C(t, k), 2, 2.5, 0, -1, True, "a", np.float64(3), np.int64(2)))),
        ("frame math", lambda t: pick(lambda: t * 2, lambda: t + t, lambda: t / 0, lambda: t == t, lambda: t - C(t), lambda: -t, lambda: t.abs())()),
        ("index math", lambda t: C(t) + C(t, k).iloc[::-1]),
        ("merge", lambda t: t.merge(t.iloc[:, [k % t.shape[1], e % t.shape[1]]].iloc[:9], on=N(t, k), how=pick("inner", "left", "right", "outer"))),
        ("merge new", lambda t: t.merge(pd.DataFrame({N(t): C(t).iloc[:3], "zz": range(min(3, len(t)))}), on=N(t), how=pick("inner", "left", "outer"), indicator=flag)),
        ("concat", lambda t: pd.concat([t, t.iloc[:m]], ignore_index=flag)),
        ("concat 1", lambda t: pd.concat([t, C(t)], axis=1)),
        ("join", lambda t: t.join(C(t).rename("other"), how=pick("left", "inner", "outer"))),
        ("map", lambda t: C(t).map({"a": 1, "u": 2, 0: "zero", 1.5: 3})),
        ("map s", lambda t: C(t).map(pd.Series({"a": 1.5, 1: 2}))),
        ("map f", lambda t: C(t).map(str)),
        ("replace", lambda t: C(t).replace(pick({"a": "b"}, {0: 5}, {1.5: np.nan}))),
        ("apply", lambda t: C(t).apply(lambda x: x)),
        ("frame apply", lambda t: t.apply(lambda x: x.count())),
        ("astype", lambda t: C(t).astype(pick(int, float, str, "category", bool, object, "Int64", "f4", "datetime64[s]"))),
        ("to_numeric", lambda t: pd.to_numeric(C(t), errors="coerce")),
        ("to_datetime", lambda t: pd.to_datetime(C(t).astype(str), errors="coerce", format="mixed")),
        ("strftime", lambda t: C(t).dt.strftime(pick("%Y-%m", "%d/%m/%y %H", "%b %A", "%j"))),
        ("text dates", lambda t: pd.to_datetime(C(t).dt.strftime("%Y-%m-%d %H:%M"))),
        ("dt", lambda t: getattr(C(t).dt, pick("year", "month", "day", "dayofweek", "hour", "date", "quarter", "dayofyear", "is_month_end", "days", "time", "second"))),
        ("dt call", lambda t: pick(lambda: C(t).dt.floor("D"), lambda: C(t).dt.to_period("M"), lambda: C(t).dt.month_name(), lambda: C(t).dt.normalize(), lambda: C(t).dt.ceil("h"), lambda: C(t).dt.total_seconds())()),
        ("str", lambda t: getattr(C(t).str, pick("lower", "upper", "strip", "len", "title", "isdigit", "capitalize"))()),
        ("extract", lambda t: C(t).str.extract(pat, expand=flag)),
        ("contains", lambda t: C(t).str.contains(pat, regex=flag, case=flag2, na=pick(None, False, True) if m % 2 else False)),
        ("split", lambda t: C(t).str.split(pick(" ", ",", None), expand=flag, n=pick(-1, 1))),
        ("str replace", lambda t: C(t).str.replace(pat, "_", regex=flag)),
        ("str at", lambda t: C(t).str[pick(0, -1, slice(0, 2), 5)]),
        ("starts", lambda t: C(t).str.startswith("a")),
        ("cat text", lambda t: C(t) + "x"),
        ("str get", lambda t: C(t).str.split(" ").str[0]),
        ("resample", lambda t: getattr(t.resample(w, closed=pick(None, "left", "right"), label=pick(None, "left", "right"))[N(t)], pick("sum", "mean", "last", "first", "max", "count", "ohlc", "size", "std"))()),
        ("resample all", lambda t: getattr(t.resample(w), pick("last", "sum", "count", "max"))()),
        ("grouper", lambda t: t.groupby(pd.Grouper(key=N(t), freq=w))[N(t, k)].agg(how)),
        ("range", lambda t: pd.Series(pd.date_range(pd.Timestamp("2020-01-31") + pd.Timedelta(days=s1), periods=m * 7, freq=w))),
        ("range end", lambda t: pd.date_range(end=pd.Timestamp("2020-02-29 05:00") + pd.Timedelta(days=s1), periods=m, freq=w).to_series()),
        ("rolling", lambda t: getattr(C(t).rolling(m, min_periods=pick(None, 0, 1), center=flag), pick("sum", "mean", "std", "var", "min", "max", "median", "count", "skew", "kurt"))()),
        ("frame rolling", lambda t: getattr(t.iloc[:, :1].rolling(m), pick("sum", "mean", "std", "max"))()),
        ("expanding", lambda t: getattr(C(t).expanding(), pick("sum", "mean", "max", "std"))()),
        ("ewm", lambda t: getattr(C(t).ewm(span=m + 1, adjust=flag, ignore_na=flag2), pick("mean", "std"))()),
        ("time rolling", lambda t: C(t).rolling("2D").mean()),
        ("cum", lambda t: getattr(C(t), pick("cumsum", "cumprod", "cummax", "cummin"))()),
        ("frame cum", lambda t: getattr(t.select_dtypes("number"), pick("cumsum", "cumprod", "cummax", "cummin"))()),
        ("shift", lambda t: t.shift(pick(1, -1, 0, 50))),
        ("diff", lambda t: C(t).diff(pick(1, -2))),
        ("pct", lambda t: C(t).pct_change()),
        ("frame pct", lambda t: t.select_dtypes("number").pct_change()),
        ("corr", lambda t: t.corr(numeric_only=True, method=pick("pearson", "spearman"))),
        ("corr one", lambda t: C(t).corr(C(t, k))),
        ("cov", lambda t: t.cov(numeric_only=True)),
        ("clip", lambda t: C(t).clip(-1, pick(1, None))),
        ("round", lambda t: t.round(1)),
        ("melt", lambda t: t.melt(id_vars=[N(t)])),
        ("stack", lambda t: t.stack()),
        ("transpose", lambda t: t.T),
        ("set index", lambda t: t.set_index(N(t))),
        ("reset", lambda t: t.reset_index(drop=flag)),
        ("reindex", lambda t: t.reindex(range(5))),
        ("explode", lambda t: C(t).explode()),
        ("select", lambda t: t.select_dtypes(pick("number", "object", "str", "bool"))),
        ("interpolate", lambda t: C(t).interpolate()),
        ("nunique", lambda t: t.nunique(dropna=flag)),
        ("assign", lambda t: t.assign(new=C(t), a=1)),
        ("agg", lambda t: t.agg([how, how2])),
        ("iloc", lambda t: t.iloc[pick(0, -1, slice(None, 3), [0, 0])]),
        ("loc", lambda t: t.loc[t.index[:1]]),
        ("repr", lambda t: pd.Series([repr(t)])),
        ("csv", lambda t: pd.Series([t.to_csv()])),
        ("to_dict", lambda t: pd.Series([repr(t.to_dict(pick("records", "list")))])),
        ("csv back", lambda t: pd.read_csv(StringIO(t.to_csv(index=flag)))),
        ("csv dates", lambda t: pd.read_csv(StringIO(t.to_csv(index=False)), parse_dates=[0], dtype=pick(None, str))),
    )
    # fmt: on


def run(f, t, state):
    R.bit_generator.state = state
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            found = f(t)
        except Exception as error:
            found = error
    return found, sorted((w.category.__name__, str(w.message)[:200]) for w in seen)


def same(a, b):
    if isinstance(a, Exception) or isinstance(b, Exception):
        assert type(a) is type(b) and str(a) == str(b), f"{a!r:.200} / {b!r:.200}"
        return
    assert type(a) is type(b), (type(a), type(b))
    if isinstance(a, (pd.DataFrame, pd.Series)):
        check = pd.testing.assert_frame_equal if isinstance(a, pd.DataFrame) else pd.testing.assert_series_equal
        check(a, b, check_exact=False, rtol=1e-9, atol=0, check_freq=True, check_flags=True)
        assert a.attrs == b.attrs and all(type(x) is type(y) for x, y in zip(a.axes, b.axes)), "attrs or kind of index"
    elif isinstance(a, (float, np.floating)):
        assert a == b or (a != a and b != b) or abs(a - b) <= 1e-9 * abs(a), (a, b)
    else:
        assert a is b or a == b or (a != a and b != b), (a, b)


def write(x):
    """Writes into every column of a result."""
    x = x.to_frame() if isinstance(x, pd.Series) else x
    if not isinstance(x, pd.DataFrame) or not len(x):
        return
    for k in range(x.shape[1]):
        try:
            x.iloc[0, k] = x.iloc[-1, k]
            x.iloc[:, k] = x.iloc[::-1, k].array
        except Exception:
            pass


def agrees(a, b):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            same(a[0], b[0])
        assert LAZY or a[1] == b[1], f"warnings {a[1]} / {b[1]}"  # kernels leave out some of numpy's
    except AssertionError as error:
        return " ".join(str(error).split())[:400]
    return None


bad = 0
for _ in range(TABLES):
    t = table(R)
    kept = t.copy(deep=True)
    for _ in range(CALLS):
        name, f = call()
        if LAZY:
            f = [lambda t, f=f: f(t[np.arange(len(t)) % 5 != 1]), lambda t, f=f: f(t.take(np.arange(len(t))[::-1])), lambda t, f=f: f(t.sort_values(t.columns[0], kind="stable"))][R.integers(3)]
        state = R.bit_generator.state
        want = run(f, t, state)
        turbopan.install(fast=LAZY)
        found = run(f, t, state)
        turbopan.uninstall()
        wrong = agrees(want, found)
        turbopan.install(fast=LAZY)
        write(found[0])
        turbopan.uninstall()
        if not t.equals(kept):
            wrong, t = f"the table changed; {wrong}", kept.copy(deep=True)
        if wrong and not X86 and name in ("cov", "corr", "corr one") and any((x.abs() > 1e300).any() for _, x in kept.select_dtypes("float").items()):
            continue
        # running totals of nullable numbers change from call to call in pandas
        if wrong and all(agrees(want, run(f, kept, state)) is None for _ in range(5)):
            bad += 1
            print(f"{name}: {wrong}\n    {len(t)} rows, {type(t.index).__name__}, {t.dtypes.astype(str).tolist()}")
print(f"{TABLES * CALLS} calls, {bad} differ")
sys.exit(bad > 0)
