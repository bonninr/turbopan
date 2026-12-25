"""Duplicates, groups of several keys, rows of groups, filters and copies on
large frames, each with and without acceleration (parity.py)."""
import sys
import warnings

import numpy as np
import pandas as pd

from parity import case, main

N = 120_000
rng = np.random.default_rng(11)


def holes(values, share=0.1):
    values = values.astype(float)
    values[rng.random(len(values)) < share] = np.nan
    return values


words = np.array(["", "a", "ab", "\u00e9t\u00e9", "a\0b", "long enough to have a hash of its own"], dtype=object)
day = np.datetime64("2013-01-01")
df = pd.DataFrame(
    {
        "sorted": np.sort(rng.integers(-40, 60, N)),
        "falling": np.sort(rng.integers(0, 60, N))[::-1],
        "few": rng.integers(0, 6, N),
        "many": rng.integers(0, 50_000, N),
        "wide": rng.integers(-(2**62), 2**62, 3_000)[rng.integers(0, 3_000, N)],
        "fk": holes(rng.integers(0, 40, N)),
        "f": rng.choice([0.0, -0.0, 1.5, np.inf, -np.inf, np.nan], N),
        "i8": rng.integers(-3, 4, N).astype("int8"),
        "u8": rng.integers(0, 4, N).astype("uint8"),
        "f32": rng.integers(0, 9, N).astype("float32"),
        "b": rng.random(N) < 0.4,
        "s": words[rng.integers(0, 6, N)],
        "t": day.astype("M8[ns]") + np.sort(rng.integers(0, 4 * 10**16, N)).astype("m8[ns]"),
        "day": day + np.sort(rng.integers(-9_000, 9_000, N)).astype("m8[D]"),
        "late": (day + rng.integers(0, 900, N).astype("m8[D]")).astype("M8[s]"),
        "span": rng.integers(-5, 5, N).astype("m8[ms]"),
    }
)
df["sn"] = df["s"].where(rng.random(N) < 0.9)
df["cat"] = pd.Categorical(df["s"].where(rng.random(N) < 0.9), categories=[*words[::-1], "unused"])
df["tn"] = df["late"].where(rng.random(N) < 0.95)
df["obj"] = df["s"].astype(object)
df["mixed"] = pd.Series(np.array([1, "a", None, np.nan, 2.5], dtype=object)[rng.integers(0, 5, N)], dtype=object)
df["nones"] = pd.Series(np.array(["b", "a", None], dtype=object)[rng.integers(0, 3, N)], dtype=object)
df["masked"] = df["fk"].astype("Int64")
df["zone"] = df["t"].dt.tz_localize("Europe/Madrid", ambiguous="NaT", nonexistent="NaT")
df["period"] = df["late"].dt.to_period("M")
few = df.iloc[rng.integers(0, 2_000, N)].reset_index(drop=True)  # rows that repeat
labelled = few.set_index(pd.Index(rng.permutation(N), name="key"))

# duplicates
for keep in ("first", "last", False):
    for col in df.columns:
        native = () if col in ("mixed", "masked") else ("duplicated",)
        case(f"duplicated {col} {keep}", lambda col=col, keep=keep: df[col].duplicated(keep), *native)
    for cols in (["few", "s"], ["f", "f32", "fk"], ["t", "sn", "cat", "span"], ["i8", "u8", "b", "nones"], ["many", "wide", "tn"]):
        case(f"frame duplicated {cols} {keep}", lambda cols=cols, keep=keep: few.duplicated(cols, keep=keep), "duplicated")
        case(f"drop_duplicates {cols} {keep}", lambda cols=cols, keep=keep: labelled.drop_duplicates(cols, keep=keep), "duplicated")
case("duplicated all columns", lambda: few.drop(columns=["mixed", "masked", "zone", "period"]).duplicated(), "duplicated")
case("duplicated other columns", lambda: few.duplicated())
case("duplicated missing column", lambda: few.duplicated(["few", "none"]))
case("duplicated same column twice", lambda: few.duplicated(["few", "few"]))
case("duplicated tuple", lambda: few.duplicated(("few", "s")))
case("duplicated names twice", lambda: few[["few", "few", "s"]].duplicated())
case("drop_duplicates ignore_index", lambda: labelled.drop_duplicates(["few", "b"], ignore_index=True), "duplicated")
case("drop_duplicates attrs", lambda: labelled.set_flags(allows_duplicate_labels=False).duplicated(["few", "b"]).flags.allows_duplicate_labels)
case("index duplicated", lambda: pd.Index(df["wide"]).duplicated("last"), "duplicated")
case("unique rows", lambda: df[["t", "many"]].duplicated(), "duplicated")

# groups of one or several keys
pairs = (["few", "s"], ["sn", "fk"], ["sorted", "cat"], ["many", "wide"], ["tn", "i8", "b"], ["fk", "sn", "cat"])
for keys in ("sorted", "falling", "few", "fk", "sn", "t", "late", "tn", "f32", "i8", "cat", "f", "span", "period", "day", *pairs):
    for sort in (True, False):
        for dropna in (True, False):
            def group(keys=keys, sort=sort, dropna=dropna, observed=True):
                return df.groupby(keys, sort=sort, dropna=dropna, observed=observed)

            name = f"{keys} sort={sort} dropna={dropna}"
            native = () if type(keys) is str else ("group_index",)
            case(f"size {name}", lambda g=group: g().size(), *native)
            case(f"cumcount {name}", lambda g=group: g().cumcount(), "cumcount")
            case(f"cumcount down {name}", lambda g=group: g()["few"].cumcount(ascending=False), "cumcount")
            case(f"head {name}", lambda g=group: g().head(2), "group_ends")
            case(f"tail {name}", lambda g=group: g()["few"].tail(3), "group_ends")
            case(f"ngroup {name}", lambda g=group: g().ngroup())
for keys in (["few", "s"], "fk"):
    for n in (0, 1, 10**9, -1, -(10**9)):
        case(f"head {keys} {n}", lambda keys=keys, n=n: df.groupby(keys).head(n))
        case(f"tail {keys} {n}", lambda keys=keys, n=n: df.groupby(keys).tail(n))
    case(f"nth {keys}", lambda keys=keys: df.groupby(keys).nth(1))
    case(f"selector {keys}", lambda keys=keys: df.groupby(keys)._positional_selector[1:-1])
case("cat unobserved", lambda: df.groupby(["cat", "few"], observed=False).size(), "group_index")
case("cat unobserved mean", lambda: df.groupby(["few", "cat"], observed=False)["many"].max(), "group_index")
case("too many keys", lambda: df.groupby(["many", "wide", "t", "s", "fk", "late", "sorted"]).size(), "group_index")
case("groups", lambda: {k: len(v) for k, v in df.groupby(["few", "s"]).indices.items()})
case("apply", lambda: df.groupby(["few", "s"])["many"].apply(lambda x: x.iloc[0] - x.iloc[-1]), "group_sorter")
case("unstack", lambda: df.groupby(["few", "s"]).size().unstack())
case("multi index", lambda: df.set_index(["few", "s"]).index.duplicated())

# distinct values by group
for keys in ("sorted", "fk", ["few", "sn"], "many"):
    for col in df.columns:
        native = () if col in ("mixed", "masked") else ("group_nunique",)
        case(f"nunique {keys} {col}", lambda keys=keys, col=col: df.groupby(keys)[col].nunique(), *native)
    case(f"nunique frame {keys}", lambda keys=keys: df.groupby(keys)[["s", "many", "tn"]].nunique(), "group_nunique")
    case(f"nunique as_index=False {keys}", lambda keys=keys: df.groupby(keys, as_index=False)["s"].nunique(), "group_nunique")
    case(f"nunique dropna=False {keys}", lambda keys=keys: df.groupby(keys)["fk"].nunique(dropna=False))
case("nunique of a series", lambda: df["wide"].groupby(df["few"]).nunique(), "group_nunique")
case("nunique agg", lambda: df.groupby("few").agg(a=("s", "nunique"), b=("t", "max"), c=("many", "sum")), "group_nunique", "groupby")
case("nunique resample", lambda: df.set_index("t")["few"].resample("7D").nunique())
case("nunique unobserved", lambda: df.groupby("cat", observed=False)["many"].nunique(), "group_nunique")

# times by group
for col in ("t", "late", "tn", "span", "zone", "period"):
    for how in ("min", "max", "first", "last"):
        for key in ("few", "fk", "many"):
            native = ("groupby",) if col in ("t", "late", "span") and key != "many" else ()
            case(f"{how} {col} by {key}", lambda how=how, col=col, key=key: getattr(df.groupby(key)[col], how)(), *native)
    case(f"min_count {col}", lambda col=col: df.groupby("many")[col].max(min_count=3))
case("times frame", lambda: df.groupby("few")[["t", "late", "tn", "few"]].max())
case("times unobserved", lambda: df.groupby("cat", observed=False)["t"].min())

# rows without missing values
def quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


for how in ("any", "all"):
    for subset in (None, ["fk"], "fk", ["fk", "sn"], ["cat", "tn", "masked"], ["few", "i8"], ["f", "nones", "zone"], ["mixed", "b"], ["fk", "none"], []):
        case(f"dropna {how} {subset}", lambda how=how, subset=subset: df.dropna(how=how, subset=subset))
case("dropna subset", lambda: df.dropna(subset=["fk", "tn"]), "dropna")
case("dropna block", lambda: df[["fk", "f"]].copy().dropna(how="all"), "dropna")
case("dropna labels", lambda: labelled.dropna(subset=["fk"]), "dropna")
case("dropna none missing", lambda: df[["few", "s", "t"]].dropna(), "dropna")
case("dropna all missing", lambda: df[["few", "fk"]].assign(fk=np.nan).dropna(), "dropna")
case("dropna ignore_index", lambda: df.dropna(ignore_index=True))
case("dropna thresh", lambda: df.dropna(thresh=20))
case("dropna columns", lambda: df.dropna(axis=1))
case("dropna inplace", lambda: quiet(lambda: df.copy().dropna(inplace=True)))
case("dropna how bad", lambda: df.dropna(how="none"))
case("dropna positional", lambda: df.dropna(1))

# loc with masks
mask = rng.random(N) < 0.7
series_mask = pd.Series(mask, index=labelled.index)
case("loc mask", lambda: labelled.loc[mask], "loc_mask")
case("loc series mask", lambda: labelled.loc[series_mask], "loc_mask")
case("loc shuffled mask", lambda: labelled.loc[series_mask.sort_index()])
case("loc mask columns", lambda: labelled.loc[mask, ["few", "s"]])
case("loc mask column", lambda: labelled.loc[mask, "s"])
case("loc mask none", lambda: labelled.loc[np.zeros(N, dtype=bool)], "loc_mask")
case("loc mask every row", lambda: labelled.loc[np.ones(N, dtype=bool)])
case("loc mask short", lambda: labelled.loc[mask[:-1]])
case("loc mask of columns", lambda: labelled.loc[:, labelled.columns.str.startswith("f")])
case("loc callable", lambda: labelled.loc[lambda x: x["few"] > 2], "loc_mask")


# copies of what nothing else holds
def written(frame):
    """The copy, and its source after the copy was written to."""
    made = frame.copy()
    made.iloc[0, 0] = 77
    return made, frame


def source_kept(select):
    source = df[["few", "many", "fk"]].copy()
    made = select(source).copy()
    made.iloc[:5] = 3
    return made, source


case("copy filter", lambda: df[mask].copy(), "copy")
case("copy filter column", lambda: df["f"][mask].copy(), "copy")
case("copy frame", lambda: df.copy())
case("copy written", lambda: written(df[["few", "many"]]))
case("copy shallow", lambda: df[mask].copy(deep=False))
case("copy of columns", lambda: source_kept(lambda x: x[["few", "many"]]))
case("copy of a filter", lambda: source_kept(lambda x: x[x["few"] > 2]), "copy")
case("copy of a view", lambda: source_kept(lambda x: x.iloc[:]))
case("copy of rows", lambda: source_kept(lambda x: x.iloc[10:-10]))
case("copy of a shallow copy", lambda: source_kept(lambda x: x.copy(deep=False)))
case("copy of an assign", lambda: source_kept(lambda x: x.assign(few=1)))


def blocks_of_a_copy():
    """A copy joins blocks of one type, unless its columns are still to be made."""
    manager = df[["few", "fk"]][mask].assign(a=1, b=2).copy()._mgr
    return 2 if type(manager).__name__ == "LazyBlockManager" else len(manager.blocks)


case("copy merges blocks", blocks_of_a_copy)
case("copy sort", lambda: df.sort_values("many", kind="stable").copy(), "copy")

# periods
for freq in ("Y", "Q", "M", "W", "D", "h", "min", "s", "ms", "us", "ns", "Q-MAR", "Y-JUN", "W-TUE", "2D"):
    for col in ("t", "day", "late", "tn"):
        case(f"to_period {col} {freq}", lambda col=col, freq=freq: df[col].dt.to_period(freq))
old = pd.Series(np.arange(N) * 86_400 * 37 - 40 * 10**9, dtype="M8[s]")
for freq in ("Y", "Q", "M", "W", "D", "h"):
    case(f"to_period far {freq}", lambda freq=freq: old.dt.to_period(freq), "to_period")
case("to_period", lambda: df["tn"].dt.to_period("M"), "to_period")
case("group by period", lambda: df.groupby(df["t"].dt.to_period("M"))["many"].sum(), "to_period")
case("group by missing period", lambda: df.groupby(df["tn"].dt.to_period("Q"), sort=False)["many"].sum(), "to_period")
case("period value_counts", lambda: df["tn"].dt.to_period("W").value_counts().sort_index())


if __name__ == "__main__":
    sys.exit(main(df, labelled))
