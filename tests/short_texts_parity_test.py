"""Text columns of some hundred to some thousand rows, sorted, numbered and
counted with and without acceleration (parity.py)."""
import numpy as np
import pandas as pd

from parity import attempts, case, main

r = np.random.default_rng(12)


def texts(n, distinct, gaps=0.1, dtype="str"):
    words = np.array([f"{'\u00e9' if k % 7 == 3 else 'w'}{k * 7919 % 1009}" + "x" * (k % 23) for k in range(distinct)], dtype=object)
    column = pd.Series(words[r.integers(0, distinct, n)], dtype=object, name="t")
    return column.where(r.random(n) >= gaps, np.nan).astype(dtype)


COLUMNS = {f"{dtype} {n} of {distinct}{' gaps' * bool(gaps)}": texts(n, distinct, gaps, dtype) for n in (400, 500, 3_000, 20_000) for distinct in (1, 6, n) for gaps in (0, 0.1) for dtype in ("str", object, "string")}
odd = texts(2_000, 20, 0, object)
for label, value in {"None": None, "NA": pd.NA, "NaT": pd.NaT, "number": 5, "tuple": ("a",), "bytes": b"a", "numpy text": np.str_("w0")}.items():
    items = odd.tolist()
    items[5] = items[700] = value
    COLUMNS[f"with {label}"] = pd.Series(items, dtype=object, name="t")
column = odd.copy()
column.iloc[3], column.iloc[9] = None, np.nan
COLUMNS["None and NaN"] = column
COLUMNS["only NaN"] = pd.Series([np.nan] * 900, dtype="str", name="t")
COLUMNS["only NaN objects"] = pd.Series([np.nan] * 900, dtype=object, name="t")
COLUMNS["strided"] = texts(3_000, 9)[::-3]
COLUMNS["category"] = texts(3_000, 9).astype("category")
COLUMNS["surrogate"] = pd.Series(["\ud800", "a", "\U0001f600", ""] * 300, dtype=object, name="t")


def ordered(column, **options):
    """Sorted by a sort that leaves ties open: the texts, and rows that fit them."""
    found = column.sort_values(**options)
    assert sorted(found.index) == sorted(column.index) and column.loc[found.index].equals(found)
    return found.reset_index(drop=True)


def calls(s):
    n = np.arange(len(s))
    frame = pd.DataFrame({"t": s.array, "n": n % 3, "v": n * 0.5})
    sorts = [(f"sort {list(o)}", lambda o=o: s.sort_values(kind="stable", **o)) for o in ({}, {"ascending": False}, {"na_position": "first"}, {"ascending": False, "na_position": "first"}, {"ignore_index": True}, {"key": lambda x: x.str[::-1] if x.dtype != object else x})]
    counts = [(f"counts {o}", lambda o=o: s.value_counts(**o)) for o in ({}, {"dropna": False}, {"normalize": True}, {"ascending": True}, {"sort": False})]
    return attempts(sorts + counts + [
        ("ordered", lambda: ordered(s)), ("ordered down", lambda: ordered(s, ascending=False)), ("argsort", lambda: s.argsort(kind="stable")), ("array argsort", lambda: s.array.argsort(kind="stable")),
        ("frame", lambda: frame.sort_values("t", kind="stable")), ("two keys", lambda: frame.sort_values(["n", "t"])), ("index", lambda: frame.set_index("t").sort_index(kind="stable")), ("index down", lambda: frame.set_index("t").sort_index(kind="stable", ascending=False)),
        ("factorize", lambda: pd.factorize(s)), ("factorize sort", lambda: pd.factorize(s, sort=True)), ("factorize gaps", lambda: pd.factorize(s, use_na_sentinel=False)), ("factorize array", lambda: pd.factorize(s.array, sort=True)), ("factorize index", lambda: pd.Index(s).factorize()),
        ("unique", lambda: s.unique()), ("unique values", lambda: pd.unique(s.to_numpy())), ("unique index", lambda: pd.Index(s).unique()), ("nunique", lambda: s.nunique()), ("nunique gaps", lambda: s.nunique(dropna=False)), ("frame nunique", lambda: frame.nunique()), ("is_unique", lambda: s.is_unique), ("mode", lambda: s.mode()), ("mode gaps", lambda: s.mode(dropna=False)),
        ("category", lambda: s.astype("category")), ("codes", lambda: s.astype("category").cat.codes), ("dummies", lambda: pd.get_dummies(s) if s.nunique() < 50 else None), ("duplicated", lambda: s.duplicated()), ("drop_duplicates", lambda: s.drop_duplicates(keep="last")),
        ("groupby", lambda: frame.groupby("t")["v"].sum()), ("groupby gaps", lambda: frame.groupby("t", dropna=False, sort=False)["v"].agg(["min", "count"])), ("counts of groups", lambda: frame.groupby("n")["t"].value_counts().sort_index()), ("nunique of groups", lambda: frame.groupby("n")["t"].nunique()), ("index counts", lambda: pd.Index(s).value_counts()), ("array counts", lambda: pd.Series(s.array).value_counts()),
        ("merge", lambda: frame.merge(frame.drop_duplicates("t")[["t", "n"]], on="t", how="left")), ("crosstab", lambda: pd.crosstab(frame["n"], s) if s.nunique() < 50 else None), ("describe", lambda: s.describe()),
    ])  # fmt: skip


for label, s in COLUMNS.items():
    case(label, lambda s=s: calls(s), *(("sort", "factorize", "unique", "value_counts") if label.startswith(("str 3000", "object 20000")) and " of 1" not in label else ()))

if __name__ == "__main__":
    main(pd.DataFrame({"a": np.arange(100_000.0)}))
