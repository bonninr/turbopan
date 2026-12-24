"""Runs the same pandas expressions with and without acceleration.

Results must match exactly (values, dtypes, index, names); only operations
that add floats are compared to a relative tolerance of 1e-9. Each case also
names the kernels it must reach, so a silent fallback fails the test.

An argument "i/n" runs shard i of n (every n-th case, from case i).
"""
import io
import os
import sys
import tempfile
import traceback
import warnings

import numpy as np
import pandas as pd
import pandas.testing as tm

import turbopan.pandas as tp

N = 200_000
rng = np.random.default_rng(7)


def holes(values, share=0.1):
    values = values.astype(float)
    values[rng.random(len(values)) < share] = np.nan
    return values


df = pd.DataFrame(
    {
        "f": rng.normal(size=N),
        "g": rng.normal(size=N) * 1e6,
        "fn": holes(rng.normal(size=N)),
        "i": rng.integers(-1000, 1000, N),
        "big": rng.integers(-(2**62), 2**62, N),
        "wide": rng.integers(0, 50_000, N) * 1_000_003 - 2**40,
        "few": rng.integers(0, 10, N),
        "many": rng.integers(0, 60_000, N),
        "fk": holes(rng.integers(0, 300, N)),
        "i32": rng.integers(-50, 50, N).astype("int32"),
        "f32": rng.normal(size=N).astype("float32"),
        "b": rng.random(N) < 0.5,
    }
)
df["t"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 10**6, N), unit="s")
df.loc[rng.random(N) < 0.05, "t"] = pd.NaT
df["s"] = np.array(["a", "bb", "ccc"])[rng.integers(0, 3, N)]
shuffled = df.set_index(pd.Index(rng.permutation(N), name="key"))

# Zero, negative zero, infinities and NaN next to each other.
special = pd.Series(rng.choice([0.0, -0.0, 1.5, -1.5, np.inf, -np.inf, np.nan], N))
extreme = pd.Series(rng.choice([np.iinfo("int64").min, np.iinfo("int64").max, -1, 0, 1], N))
f2 = pd.DataFrame(rng.normal(size=(N, 4)), columns=list("wxyz"))  # one 2-D block
f2c = pd.DataFrame({c: holes(rng.normal(size=N)) for c in "wxyz"}).copy()

dim = pd.DataFrame({"many": rng.permutation(70_000)[:50_000], "v": rng.normal(size=50_000), "n": np.arange(50_000)})
dup = pd.DataFrame({"many": rng.integers(0, 60_000, 60_000), "v": rng.normal(size=60_000)})
wide_dim = pd.DataFrame({"wide": df["wide"].unique()[::2]})
wide_dim["n"] = np.arange(len(wide_dim))
fk_dim = pd.DataFrame({"fk": [*range(0, 300, 2), np.nan], "n": range(151)})
t_dim = pd.DataFrame({"t": df["t"].drop_duplicates()[::3]})
t_dim["n"] = np.arange(len(t_dim), dtype=float)


def strings(pool, missing=0.05, copies=False):
    """Rows drawn from pool; with copies, every row is its own str object."""
    values = np.array(pool, dtype=object)[rng.integers(0, len(pool), N)]
    if copies:
        values = np.array([(v + "~")[:-1] for v in values], dtype=object)
    values[rng.random(N) < missing] = np.nan
    return values


accents = ["", "a", "ab", "abc", "Zebra", "zebra", "\u00e9t\u00e9", "\u0141\u00f3d\u017a", "\u65e5\u672c", "\U0001f600", "a\0b", "a.b", " x "]
st = pd.DataFrame(
    {
        "few": strings(accents),
        "copies": strings(accents, copies=True),
        "many": strings([f"user_{i:06d}" for i in range(50_000)], copies=True),
        "uniq": [f"key-{i}" for i in rng.permutation(N)],
        "full": strings(["red", "green", "blue"], missing=0),
        "v": rng.normal(size=N),
        "i": rng.integers(0, 100, N),
    }
)
st["obj"] = st["copies"].astype(object)
st["other"] = st["few"].where(rng.random(N) < 0.5, st["copies"])
mixed = pd.Series(np.array([1, "a", None, 2.5], dtype=object)[rng.integers(0, 4, N)])
nones = pd.Series(np.array(["b", "a", None, np.nan], dtype=object)[rng.integers(0, 4, N)], dtype=object)
s_dim = pd.DataFrame({"many": [f"user_{i:06d}" for i in range(0, 60_000, 2)], "n": range(30_000)})
s_dup = pd.DataFrame({"few": [*accents, *accents[:5], np.nan], "n": range(len(accents) + 6)})

idx = rng.integers(0, N, N)
mask = rng.random(N) < 0.3

EXACT, APPROX = True, False
cases = []


def case(name, fn, *kernels, exact=EXACT):
    cases.append((name, fn, kernels, exact))


def tie_order(result, col=None):
    """An unstable sort's result with each run of equal keys put in index order.

    numpy leaves the order inside a run open, so both sides are compared on the
    keys' order and on which rows each run holds.
    """
    keys = (result if col is None else result[col]).to_numpy()
    run = np.cumsum(np.r_[True, keys[1:] != keys[:-1]])
    return result.iloc[np.lexsort((result.index.to_numpy(), run))]


# sort
for col in ["f", "fn", "i", "big", "t", "i32", "f32", "wide"]:
    for asc in (True, False):
        for pos in ("last", "first"):
            case(
                f"sort_values {col} asc={asc} {pos}",
                lambda col=col, asc=asc, pos=pos: df.sort_values(col, ascending=asc, na_position=pos, kind="stable"),
                "sort",
                "take",
            )
for name, s in {"special": special, "extreme": extreme}.items():
    for asc in (True, False):
        case(f"sort {name} {asc}", lambda s=s, asc=asc: s.sort_values(ascending=asc, kind="stable"), "sort_series")
case("sort series", lambda: shuffled["fn"].sort_values(kind="stable", na_position="first"), "sort_series")
zeros = pd.Series(rng.choice([0.0, -0.0, 1.0, -1.0, np.nan, 2.5], N), name="z")
for asc in (True, False):
    for pos in ("last", "first"):
        case(f"sort signed zeros {asc} {pos}", lambda asc=asc, pos=pos: zeros.sort_values(ascending=asc, na_position=pos, kind="stable"), "sort_series")
case("sort float plain", lambda: df["f"].sort_values(), "sort_series")
case("sort keeps zero signs", lambda: pd.Series(np.signbit(zeros.sort_values(kind="stable").to_numpy())), "sort_series")
case("sort float descending", lambda: df["fn"].sort_values(ascending=False), "sort_series")
case("sort range index offset", lambda: pd.Series(df["f"].to_numpy(), index=pd.RangeIndex(5, N + 5)).sort_values(), "sort_series")
case("sort range index step", lambda: pd.Series(df["f"].to_numpy(), index=pd.RangeIndex(0, 2 * N, 2)).sort_values(), "sort_series")
case("sort range index named", lambda: pd.Series(df["f"].to_numpy(), index=pd.RangeIndex(N, name="r")).sort_values(), "sort_series")
case("sort int series ties", lambda: tie_order(df["i"].sort_values(ascending=False)), "sort_series")
case("sort int series ties stable", lambda: df["i"].sort_values(ascending=False, kind="stable"), "sort_series")
perm = rng.permutation(N)
perm_strings = np.array([f"k{x}" for x in perm], dtype=object)
case("sort int series unique", lambda: pd.Series(perm).sort_values(ascending=False), "sort_series")
case("sort float heapsort unique", lambda: df["f"].sort_values(kind="heapsort"), "sort_series")
case("sort frame ties quicksort", lambda: tie_order(df.sort_values("few"), "few"), "sort")
case("sort zeros ties quicksort", lambda: tie_order(zeros.sort_values(na_position="first")), "sort_series")
case("sort frame unique quicksort", lambda: df.assign(u=perm).sort_values("u"), "sort")
case("sort frame string ties quicksort", lambda: tie_order(df.sort_values("s", ascending=False), "s"), "sort")
case("sort frame string unique quicksort", lambda: df.assign(u=perm_strings).sort_values("u"), "sort")
case("sort series string ties", lambda: tie_order(df["s"].sort_values()), "sort_series")
case("sort series sorted", lambda: df["i"].sort_values(kind="stable").sort_values(kind="stable"))
case("sort series ignore_index", lambda: df["f"].sort_values(ignore_index=True, kind="stable"))
case("sort series datetime index", lambda: df.set_index("t")["f"].sort_values(kind="stable"), "sort_series")
case("sort_index", lambda: shuffled.sort_index(), "sort")
case("sort two keys", lambda: df.sort_values(["few", "fn"]), "sort_multi")
case("sort three keys", lambda: df.sort_values(["few", "i32", "i"], ascending=[False, True, False]), "sort_multi")
case("sort keys na first", lambda: df.sort_values(["fk", "i"], ascending=[False, True], na_position="first"), "sort_multi")
case("sort datetime + int", lambda: df.sort_values(["t", "i"], ascending=[False, True]), "sort_multi")
case("sort by string + int", lambda: df.sort_values(["s", "i"], kind="stable"))
case("sort with key", lambda: df.sort_values("i", key=lambda c: -c, kind="stable"))

# group by
for by in ["few", "many", "wide", "fk", "i", "big", "t", "s"]:
    for how in ["sum", "mean", "min", "max", "var", "std", "count", "size", "median", "first"]:
        native = ("groupby",) if how in ("sum", "mean", "min", "max", "var", "std") else ()
        native = {"count": ("group_count",), "size": ("group_size",)}.get(how, native)
        case(
            f"groupby {by} {how}",
            lambda by=by, how=how: getattr(df.groupby(by)[["f", "fn", "i"]], how)(),
            *native,
            exact=how in ("min", "max", "count", "size", "first", "median"),
        )
case("groupby series count", lambda: df.groupby("few")["fn"].count(), "group_count")

# numpy functions of one Series
positive = df["f"].abs() + 0.5


def warned(fn):
    """The result with the warnings it raised: text, class, file, line."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    return result, sorted((str(w.message), w.category.__name__, os.path.basename(w.filename), w.lineno) for w in caught)


def with_errors(fn, **settings):
    def run_it():
        with np.errstate(**settings):
            return warned(fn)

    return run_it


for name in ["sqrt", "cbrt", "square", "exp", "expm1", "log", "log2", "log1p", "sin", "cos", "arctan", "tanh", "floor"]:
    case(f"ufunc {name}", lambda name=name: warned(lambda: getattr(np, name)(positive)), "ufunc")
for name in ["ceil", "rint", "trunc", "sign", "isnan", "isinf", "isfinite", "signbit", "reciprocal", "deg2rad", "fabs"]:
    case(f"ufunc {name} special", lambda name=name: warned(lambda: getattr(np, name)(special)), "ufunc")
case("ufunc missing", lambda: warned(lambda: np.sqrt(df["fn"].abs())), "ufunc")
quiet = pd.Series(np.tile([-0.0, np.inf, 2.0, np.nan, 1e-310], N // 5))
case("ufunc sqrt zeros, inf, nan, subnormal", lambda: warned(lambda: np.sqrt(quiet)), "ufunc")
_bits = np.ones(N + 3)
_bits.view(np.uint64)[N // 2] = 0x7FF0000000000001  # a signalling NaN: numpy warns
signalling = pd.Series(_bits)
case("ufunc sqrt signalling nan", lambda: warned(lambda: np.sqrt(signalling)), "ufunc")
case("ufunc sqrt odd length", lambda: warned(lambda: np.sqrt(positive.iloc[: N - 37])), "ufunc")
case("ufunc named, other index", lambda: np.exp(shuffled["f"].rename("x")), "ufunc")
case("ufunc invalid", lambda: warned(lambda: np.sqrt(df["f"])), "ufunc")
case("ufunc divide", lambda: warned(lambda: np.log(df["few"].astype(float))), "ufunc")
case("ufunc divide and invalid", lambda: warned(lambda: np.log(df["i"].astype(float))), "ufunc")
case("ufunc overflow", lambda: warned(lambda: np.exp(df["g"])), "ufunc")
case("ufunc underflow warned", with_errors(lambda: np.exp(df["g"]), under="warn"), "ufunc")
case("ufunc errors ignored", with_errors(lambda: np.log(df["i"].astype(float)), all="ignore"), "ufunc")
case("ufunc errors raise", with_errors(lambda: np.log(df["i"].astype(float)), all="raise"))
case("ufunc invalid raises", with_errors(lambda: np.log(df["i"].astype(float)), invalid="raise"))
case("ufunc nothing to raise", with_errors(lambda: np.log(positive), all="raise"), "ufunc")
case("ufunc errors printed", with_errors(lambda: np.sqrt(positive), all="print"))
case("ufunc special", lambda: warned(lambda: np.log(special)), "ufunc")
case("ufunc ints", lambda: np.sqrt(df["many"]))
case("ufunc float32", lambda: np.sqrt(df["f32"].abs()))
case("ufunc strided", lambda: np.sqrt(positive[::2]))
case("ufunc frame", lambda: np.sqrt(f2.abs()))
case("ufunc out", lambda: np.sqrt(positive, out=np.empty(N)))
case("ufunc where", lambda: np.sqrt(positive, where=mask, out=np.zeros(N)))
case("ufunc dtype", lambda: np.sqrt(positive, dtype="float32"))
case("ufunc two inputs", lambda: np.hypot(positive, positive))
case("ufunc negative", lambda: np.negative(positive))
case("ufunc reduce", lambda: np.add.reduce(positive))
case("ufunc index", lambda: np.sqrt(pd.Index(positive)))
case("ufunc attrs", lambda: np.sqrt(positive.set_flags(allows_duplicate_labels=False)).flags.allows_duplicate_labels, "ufunc")

# group keys that already are the group numbers: the codes are a view of them
for how in ["cumsum", "cummax", "cumcount", "ngroup", "shift", "diff", "ffill", "nunique", "idxmax", "prod", "sem", "last"]:
    case(f"group keys {how}", lambda how=how: getattr(df.groupby("few")["fn"], how)(), "group_keys", exact=APPROX)
dense = pd.Series(np.random.default_rng(5).permutation(np.arange(N) % 5000), name="dense")  # every number occurs
for how in ["head", "tail", "cumcount", "ngroup", "nunique", "any", "ohlc"]:
    case(f"group keys frame {how}", lambda how=how: getattr(df.groupby(dense)[["fn", "i"]], how)(), "group_keys")
case("group keys indices", lambda: {k: v[:5].tolist() for k, v in df.groupby("few").indices.items()}, "group_keys")
case("group keys get_group", lambda: df.groupby("few").get_group(3), "group_keys")
case("group keys nth", lambda: df.groupby(dense)[["f", "s"]].nth(1), "group_keys")
case("group keys quantile", lambda: df.groupby("few")["fn"].quantile([0.1, 0.5]), "group_keys")
case("group keys apply", lambda: df.groupby("few")[["f", "i"]].apply(lambda g: g["f"].sum() + g["i"].max()), "group_keys")
case("group keys filter", lambda: df.groupby("few")[["f", "i"]].filter(lambda g: g["f"].mean() > 0), "group_keys")
case("group keys value_counts", lambda: df.groupby("few")["i32"].value_counts(), "group_keys")
case("group keys agg", lambda: df.groupby("few").agg(a=("f", "sum"), b=("fn", "median"), c=("s", "first")), "group_keys", exact=APPROX)
case("group keys series", lambda: df["f"].groupby(dense).max(), "group_keys")
case("group keys with gaps", lambda: df["f"].groupby(df["many"]).max(), "groupby")
case("group keys as_index=False", lambda: df.groupby("few", as_index=False)[["f", "t"]].max(), "group_keys")
case("group keys with another", lambda: df.groupby(["few", "s"])["f"].max(), "group_keys")
case("group keys twice", lambda: df.groupby(["few", dense])["f"].max(), "group_keys")
case("group keys unsorted", lambda: df.groupby("few", sort=False)["f"].max(), "groupby")
case("group keys gap", lambda: df["f"].groupby(df["few"].where(df["few"] != 4, 9)).max(), "groupby")
case("group keys offset", lambda: df["f"].groupby(df["few"] + 1).max(), "groupby")
case("group keys negative", lambda: df["f"].groupby(df["few"] - 1).max(), "groupby")
case("group keys int32", lambda: df["f"].groupby(df["few"].astype("int32")).max(), "groupby")
case("group keys strided", lambda: df["f"][::2].groupby(df["few"][::2]).max(), "groupby")


def keys_changed_later():
    """Writing to the key column after grouping leaves the grouping as it was."""
    frame = df[["few", "f"]].copy()
    grouped = frame.groupby("few")
    before = grouped["f"].sum()
    frame.loc[frame.index[:1000], "few"] = 7
    frame.iloc[5, 0] = 3
    return before, grouped["f"].sum(), frame["few"], frame.groupby("few")["f"].sum()


def keys_changed_in_place():
    frame = pd.DataFrame({"k": df["few"].to_numpy().copy(), "f": df["f"].to_numpy()})
    keys = frame["k"]
    grouped = frame["f"].groupby(keys)
    before = grouped.max()
    keys[keys == 2] = 0
    keys.iloc[:10] = 5
    return before, grouped.max(), keys, frame["f"].groupby(keys).max()


def keys_stay_writable():
    frame = df[["few", "f"]].copy()
    out = frame.groupby("few")["f"].sum()
    values = frame["few"].to_numpy(copy=True)
    codes, uniques = pd.factorize(frame["few"], sort=True)
    codes[0] = 1  # the caller owns what factorize returns
    return out, values, codes, uniques, frame["few"]._values.flags.writeable


case("group keys changed later", keys_changed_later, "group_keys", exact=APPROX)
case("group keys changed in place", keys_changed_in_place, "group_keys")
case("group keys stay writable", keys_stay_writable, "group_keys", exact=APPROX)
case("groupby f32 count", lambda: df.groupby("many")[["f32", "i32"]].count(), "group_count")
case("groupby count dropna=False", lambda: df.groupby("fk", dropna=False)[["fn", "i"]].count(), "group_count")
case("groupby count datetime", lambda: df.groupby("few")[["t", "fn"]].count())
case("groupby size dropna=False", lambda: df.groupby("fk", dropna=False).size(), "group_size")
case("groupby series size", lambda: df.groupby("many")["f"].size(), "group_size")
case("groupby two keys size", lambda: df.groupby(["few", "i32"]).size(), "group_size")
case("groupby unsorted", lambda: df.groupby("wide", sort=False)["f"].sum(), "groupby", "factorize_array", exact=APPROX)
case("groupby two keys", lambda: df.groupby(["few", "i32"])[["f", "i"]].mean(), "groupby", exact=APPROX)
case("groupby dropna=False", lambda: df.groupby("fk", dropna=False)["f"].sum(), exact=APPROX)
case("groupby min_count", lambda: df.groupby("many")[["fn", "i"]].sum(min_count=3), "groupby", exact=APPROX)
case("groupby agg", lambda: df.groupby("few").agg({"f": ["sum", "max"], "i": "min"}), "groupby", exact=APPROX)
case("groupby skipna=False", lambda: df.groupby("few")["fn"].sum(skipna=False), exact=APPROX)
case("groupby transform", lambda: df.groupby("many")["f"].transform("mean"), "groupby", exact=APPROX)
case("groupby special", lambda: df["few"].to_frame().assign(v=special).groupby("few")["v"].agg(["min", "max"]), "groupby")
case("groupby int32/float32", lambda: df.groupby("few")[["i32", "f32", "b"]].sum(), exact=APPROX)
case("groupby extreme", lambda: extreme.groupby(df["many"]).agg(["min", "max", "sum"]), "groupby")
case("groupby as_index=False", lambda: df.groupby("many", as_index=False)["f"].max(), "groupby")
case("pivot_table", lambda: df.pivot_table(index="few", columns="i32", values="f", aggfunc="sum"), "groupby", exact=APPROX)

# hashing
for col in ["f", "fn", "i", "big", "wide", "fk", "t", "few"]:
    case(f"factorize {col}", lambda col=col: df[col].factorize(), "factorize_array")
    case(f"factorize sorted {col}", lambda col=col: df[col].factorize(sort=True))
    case(f"unique {col}", lambda col=col: df[col].unique())
    case(f"nunique {col}", lambda col=col: df[col].nunique())
    case(f"value_counts {col}", lambda col=col: df[col].value_counts(), *(() if col == "t" else ("value_counts",)))
    case(f"value_counts na {col}", lambda col=col: df[col].value_counts(dropna=False))
case("factorize special", lambda: special.factorize(), "factorize_array")
case("unique special", lambda: special.dropna().unique(), "unique")
case("drop_duplicates", lambda: df.drop_duplicates(["few", "i32"]))

# join
for how in ["inner", "left", "right", "outer"]:
    native = ("join",) if how == "inner" else ()
    case(f"merge unique right {how}", lambda how=how: df.merge(dim, on="many", how=how), *native)
    case(f"merge many to many {how}", lambda how=how: df.merge(dup, on="many", how=how), *(() if how == "outer" else ("join",)))
    case(f"merge sparse keys {how}", lambda how=how: df.merge(wide_dim, on="wide", how=how), *native)
    case(f"merge float keys with NaN {how}", lambda how=how: df.merge(fk_dim, on="fk", how=how), *native)
    case(f"merge datetime {how}", lambda how=how: df.merge(t_dim, on="t", how=how), *native)
    case(f"merge datetime sort=True {how}", lambda how=how: df.merge(t_dim, on="t", how=how, sort=True), "join")
    case(f"merge sort=True {how}", lambda how=how: df.merge(dim, on="many", how=how, sort=True))
case("merge two keys", lambda: df.merge(df[["few", "i32"]].drop_duplicates().assign(z=1), on=["few", "i32"]))
case("merge indicator", lambda: df.merge(dim, on="many", how="left", indicator=True))
case("merge no match", lambda: df.merge(dim.assign(many=dim["many"] + 10**7), on="many"), "join")
case("join on index", lambda: df.join(dim.set_index("many"), on="many"))

# take / filter / reindex
case("iloc array", lambda: df.iloc[idx], "take")
case("take series", lambda: df["f"].take(idx), "take")
case("take negative", lambda: df["f"].take(idx - N))
case("reindex with missing", lambda: shuffled.reindex(np.arange(-5, N)))
case("reindex ints with missing", lambda: shuffled[["i", "i32", "b"]].reindex(np.arange(-5, N)))
case("reindex int promotes", lambda: df["i"].reindex(np.arange(-5, N - 5)), "take")
case("reindex int no missing", lambda: df["i"].reindex(np.arange(N)[::-1]), "take")
case("reindex uint promotes", lambda: df["big"].astype("uint64").reindex(np.arange(-5, N - 5)), "take")
case("reindex int frame promotes", lambda: df[["i", "big"]].reindex(np.arange(-5, N - 5)), "take")
case("reindex int fill", lambda: df["i"].reindex(np.arange(-5, N - 5), fill_value=-7), "take")
case("reindex int fill frame", lambda: df[["i", "big"]].reindex(np.arange(-5, N - 5), fill_value=0), "take")
case("reindex int32 big fill", lambda: df["i32"].reindex(np.arange(-5, N - 5), fill_value=2**40))
case("reindex uint negative fill", lambda: df["big"].astype("uint64").reindex(np.arange(-5, N - 5), fill_value=-1))
# merges whose key column comes from both frames
later = pd.DataFrame({"many": np.arange(30_000, 90_000), "v": rng.normal(size=60_000), "f": np.arange(60_000.0)})
for how in ["outer", "right", "left", "inner"]:
    native = ("merge_reindex", "merge_keys") if how in ("outer", "right") else ()
    case(f"merge keys {how}", lambda how=how: df[["many", "g", "s", "t"]].merge(later[["many", "v"]], on="many", how=how), *native)
    case(f"merge keys {how} sort", lambda how=how: df[["g", "many"]].merge(later, on="many", how=how, sort=True), *native)
case("merge keys alone", lambda: df[["many"]].merge(later[["many"]], on="many", how="outer"), "merge_reindex", "merge_keys")
case("merge keys in the middle", lambda: df[["g", "many", "b"]].merge(later, on="many", how="outer"), "merge_reindex")
case("merge keys suffixes", lambda: df[["many", "f"]].merge(later, on="many", how="right", suffixes=("_l", "_r")), "merge_reindex")
case("merge keys indicator", lambda: df[["many", "f"]].merge(later[["many", "v"]], on="many", how="outer", indicator=True), "merge_reindex")
case("merge keys validate", lambda: df[["many", "g"]].merge(later, on="many", how="outer", validate="m:1"), "merge_reindex")
case("merge keys left_on", lambda: df[["many", "g"]].merge(later, left_on="many", right_on="many", how="outer"), "merge_reindex")
case("merge keys dense", lambda: df[["few", "g"]].merge(pd.DataFrame({"few": np.arange(20), "v": 1.5}), on="few", how="outer"), "merge_reindex")
case("merge keys dense right", lambda: df[["few", "g"]].merge(pd.DataFrame({"few": np.arange(20)[::-1], "v": 1.5}), on="few", how="right"), "merge_reindex")
case("merge keys other names", lambda: df[["many", "g"]].merge(later.rename(columns={"many": "m"}), left_on="many", right_on="m", how="outer"))
case("merge keys float", lambda: df[["fk", "g"]].merge(fk_dim, on="fk", how="outer"))
case("merge keys two", lambda: df[["many", "few", "g"]].merge(later.assign(few=3), on=["many", "few"], how="outer"))
case("merge keys right index", lambda: df[["many", "g"]].merge(later.set_index("many"), left_on="many", right_index=True, how="outer"))
case("merge keys index name", lambda: df[["many", "g"]].rename_axis("x").merge(later, on="many", how="outer"), "merge_reindex")
case("merge keys int32", lambda: df[["i32", "g"]].merge(pd.DataFrame({"i32": np.arange(-80, 0, dtype="int32"), "v": 1.5}), on="i32", how="outer"))
case("merge keys all right", lambda: df[["many", "g"]].merge(later.assign(many=later["many"] + 100_000), on="many", how="right"), "merge_reindex")
case("merge keys right once", lambda: df[["many", "g"]].drop_duplicates("many").merge(later, on="many", how="right"), "merge_reindex")
case("merge keys right shuffled", lambda: df[["many", "g"]].merge(later.sample(frac=1, random_state=1), on="many", how="right"), "merge_reindex")
case("merge keys cross", lambda: df[["few"]].head(300).merge(later[["v"]].head(300), how="cross"))
case("merge outer int keys", lambda: df[["i", "f"]].merge(pd.DataFrame({"i": np.arange(-50, 50), "v": 1.5}), on="i", how="outer"), "take")
case("merge outer int values", lambda: df[["i", "big"]].merge(pd.DataFrame({"i": np.arange(-1100, 50), "v": 1.5}), on="i", how="outer"), "take")
case("reindex columns and rows", lambda: f2.reindex(idx[:150_000]), "take")
case("take 2-D block", lambda: f2.iloc[idx], "take")
case("take 2-D consolidated", lambda: f2c.iloc[idx], "take")
case("shift", lambda: df.shift(3))
for col in ["f", "fn", "i", "big", "b", "i32", "f32", "t", "s"]:
    native = ("shift",) if col not in ("t", "s", "b") else ()  # bool shifts to object
    if df[col].dtype.kind in "fiu":
        native = ()  # a view where the block allows it, else the kernel
    case(f"shift {col}", lambda col=col: df[col].shift(1), *native)
    case(f"shift {col} back", lambda col=col: df[col].shift(-7), *native)
case("shift fill", lambda: df["i"].shift(2, fill_value=-5), "shift")
case("shift fill float", lambda: df["f"].shift(2, fill_value=1.5), "shift")
case("shift fill upcast", lambda: df["i"].shift(2, fill_value=1.5))
case("shift past end", lambda: df["f"].shift(len(df) + 3), "shift")
case("shift past start", lambda: df["i"].shift(-len(df), fill_value=0), "shift")
case("shift 2-D", lambda: f2.shift(5), "shift")
case("shift 2-D back", lambda: f2.shift(-5, fill_value=0.0), "shift")
case("shift frame mixed", lambda: df[["f", "i", "b", "fn"]].shift(4))
case("shift datetime", lambda: df["t"].shift(3))
case("shift columns", lambda: f2.shift(1, axis=1))
fs = df["fn"] * 1.0  # a block of its own


def shift_views():
    out = {}
    for k in (1, 3, 8, -1, -8):
        out[k] = fs.shift(k)
    out["twice"] = fs.shift(2).shift(3)
    out["back"] = fs.shift(2).shift(-4)
    out["fill nan"] = fs.shift(1, fill_value=np.nan)
    return pd.DataFrame(out)


case("shift view", shift_views, "shift_view")
case("shift view nine", lambda: fs.shift(9), "shift")
case("shift view fill", lambda: fs.shift(1, fill_value=0.0), "shift")
case("shift view frame", lambda: fs.copy().to_frame().shift(2), "shift_view")
case("shift view second column", lambda: f2[f2.columns[1]].shift(1), "shift")


def shift_view_writes():
    s = fs.copy()
    before = s.copy()
    t = s.shift(1)
    t.iloc[0:3] = 7.0  # copy-on-write: s stays
    u = s.shift(-2)
    s.iloc[-1] = 9.0  # u stays
    v = s.shift(1)
    del s
    v.iloc[0] = 5.0  # sole owner: in place
    w = v.shift(1)
    return pd.DataFrame({"before": before, "t": t, "u": u, "v": v, "w": w})


case("shift view writes", shift_view_writes, "shift_view")
for value in [0, 1.5, -2, np.float32(0.25), np.int64(3), np.nan, 2**60, 2**60 + 1, True, "x"]:
    native = ("fillna",) if type(value) in (int, float, np.float32, np.int64) and value != 2**60 + 1 else ()
    case(f"fillna {value!r}", lambda value=value: df["fn"].fillna(value), *native)
case("fillna none missing", lambda: df["f"].fillna(0), "fillna")
case("fillna frame", lambda: f2c.fillna(0.5), "fillna")
case("fillna frame mixed", lambda: df[["fn", "fk", "i", "s"]].fillna(-1))
case("fillna int", lambda: df["i"].fillna(0))
case("fillna limit", lambda: df["fn"].fillna(0, limit=10))
case("fillna dict", lambda: df[["fn", "fk"]].fillna({"fn": 0, "fk": 1}), "fillna")
case("fillna inplace", lambda: df[["fn"]].copy().fillna(0, inplace=True))
case("fillna f32", lambda: df["f32"].where(df["b"]).fillna(0))
for name, fn, native in [
    ("where scalar", lambda: df["f"].where(df["b"], 0), ("block_where", "series_where")),
    ("where equal range index", lambda: df["f"].where(pd.Series(df["b"].to_numpy(), index=pd.RangeIndex(N)), 0), ("block_where", "series_where")),
    ("where shuffled cond", lambda: df["f"].where(df["b"].sample(frac=1, random_state=3), 0), ()),
    ("where cond other index", lambda: df["f"].where(pd.Series(df["b"].to_numpy(), index=pd.RangeIndex(1, N + 1)), 0), ()),
    ("where boolean dtype cond", lambda: df["f"].where(df["b"].astype("boolean"), 0), ()),
    ("where string other", lambda: df["f"].where(df["b"], "x"), ()),
    ("where inplace", lambda: df["f"].copy().where(df["b"], 0, inplace=True), ()),
    ("mask scalar", lambda: df["f"].mask(df["b"], 2.5), ("block_where", "series_where")),
    ("where callable", lambda: df["f"].where(lambda s: s > 0.5, 0), ("block_where",)),
    ("where nan", lambda: df["f"].where(df["b"]), ("block_where",)),
    ("where none", lambda: df["f"].where(df["b"], None), ("block_where",)),
    ("where f32 other", lambda: df["f"].where(df["b"], np.float32(0.1)), ("block_where",)),
    ("where series", lambda: df["f"].where(df["b"], df["g"]), ("block_where",)),
    ("where series int", lambda: df["f"].where(df["b"], df["i"]), ()),
    ("where ndarray cond", lambda: df["f"].where(df["b"].to_numpy(), 1.5), ("block_where",)),
    ("where all false", lambda: df["f"].where(df["f"] != df["f"], 2.0), ("block_where",)),
    ("where int", lambda: df["i"].where(df["b"], -1), ("block_where",)),
    ("where int max", lambda: df["i"].where(df["b"], 2**63 - 1), ("block_where",)),
    ("where uint", lambda: df["big"].astype("uint64").where(df["b"], 7), ("block_where",)),
    ("where uint negative", lambda: df["big"].astype("uint64").where(df["b"], -1), ()),
    ("where int bool", lambda: df["i"].where(df["b"], True), ()),
    ("where frame int", lambda: df[["i", "big"]].where(df[["i", "big"]] > 0, 0), ("block_where",)),
    ("mask frame", lambda: f2.mask(f2 > 0), ("block_where",)),
    ("where int float", lambda: df["i"].where(df["b"], 0.5), ()),
    ("where int big", lambda: df["i"].where(df["b"], 2**70), ()),
    ("where int nan", lambda: df["i"].where(df["b"]), ()),
    ("mask", lambda: df["f"].mask(df["b"], -1.0), ("block_where",)),
    ("where frame", lambda: f2.where(f2 > 0, 0.0), ("block_where",)),
    ("where frame other", lambda: f2.where(f2 > 0, -f2), ("block_where",)),
    ("where datetime", lambda: df["t"].where(df["b"]), ()),
    ("where bool", lambda: df["b"].where(df["f"] > 0, False), ()),
    ("where all true", lambda: df["f"].where(df["f"] == df["f"], 0), ("block_where",)),
    ("np.where", lambda: pd.Series(np.where(df["b"], df["f"], 0.0)), ()),
]:
    case(name, fn, *native)
for how in ("cumsum", "cumprod", "cummax", "cummin"):
    case(f"{how} f", lambda how=how: getattr(df["f"], how)(), "accumulate", exact=True)
    case(f"{how} fn", lambda how=how: getattr(df["fn"], how)(), "accumulate", exact=True)
    case(f"{how} special", lambda how=how: getattr(special, how)(), "accumulate", exact=True)
    case(f"{how} frame", lambda how=how: getattr(f2, how)(), "accumulate", exact=True)
    case(f"{how} frame holes", lambda how=how: getattr(f2c, how)(), "accumulate", exact=True)
    case(f"{how} keep na", lambda how=how: getattr(df["fn"], how)(skipna=False), exact=True)
    case(f"{how} int", lambda how=how: getattr(df["i"], how)(), exact=True)
for col in ("f", "fn", "i", "i32", "f32", "special"):
    for n in (1, 3, -2):
        s_ = special if col == "special" else df[col]
        case(f"diff {col} {n}", lambda s_=s_, n=n: s_.diff(n), "diff", exact=True)
case("diff extreme", lambda: extreme.diff(), "diff", exact=True)
case("diff float periods", lambda: df["f"].diff(2.0), "diff", exact=True)
case("diff past end", lambda: df["f"].diff(N + 5), "diff", exact=True)
case("diff zero", lambda: df["fn"].diff(0), "diff", exact=True)
case("diff frame", lambda: f2.diff(), "diff", exact=True)
case("diff frame holes", lambda: f2c.diff(-3), "diff", exact=True)
case("diff frame axis 1", lambda: f2.diff(axis=1), exact=True)
case("diff mixed frame", lambda: df[["f", "i", "i32", "fn"]].diff(2), "diff", exact=True)
case("diff bool", lambda: (df["f"] > 0).diff())
case("diff datetime", lambda: df["t"].diff())
case("diff int8", lambda: df["i"].astype("int8").diff())
case("astype int", lambda: df["f"].mul(1e6).astype("int64"), "float_to_int")
case("astype int frame", lambda: f2.mul(1e3).astype("int64"), "float_to_int")
case("astype int32 f32", lambda: df["f32"].mul(1e3).astype("int32"), "float_to_int")
case("astype int huge", lambda: (df["f"] * 1e19).astype("int64"))
case("astype int negative zero", lambda: pd.Series(np.tile([-0.0, -0.5, 0.5, -1.5], N // 4)).astype("int64"), "float_to_int")
case("astype int nan raises", lambda: df["fn"].astype("int64"))
case("astype int inf raises", lambda: special.astype("int64"))
case("astype uint", lambda: df["f"].abs().astype("uint64"))
case("astype int32 from f64", lambda: df["f"].mul(100).astype("int32"))
t_full = df["t"].fillna(pd.Timestamp("2020-01-02 03:04:05"))
for how, freq in (("floor", "D"), ("ceil", "h"), ("round", "min"), ("round", "2s"), ("floor", "3us"), ("round", "3us"), ("round", "2us")):
    case(f"dt.{how} {freq}", lambda how=how, freq=freq: getattr(df["t"].dt, how)(freq), "round_times", exact=True)
    case(f"dt.{how} {freq} no NaT", lambda how=how, freq=freq: getattr(t_full.dt, how)(freq), "round_times", exact=True)
case("dt.floor before 1970", lambda: (df["t"] - pd.Timedelta(days=30000)).dt.floor("D"), "round_times", exact=True)
case("dt.round before 1970", lambda: (df["t"] - pd.Timedelta(days=30000)).dt.round("h"), "round_times", exact=True)
case("dt.floor timedelta", lambda: (df["t"] - df["t"].min()).dt.floor("h"), "round_times", exact=True)
case("dt.ceil index", lambda: pd.DatetimeIndex(df["t"]).ceil("D"), "round_times", exact=True)
case("dt.floor tz", lambda: df["t"].dt.tz_localize("UTC").dt.floor("D"), "round_times", exact=True)
case("dt.floor tz dst", lambda: df["t"].dt.tz_localize("Europe/Paris", ambiguous="NaT", nonexistent="NaT").dt.floor("h"), exact=True)
case("dt.floor unit s", lambda: df["t"].astype("datetime64[s]").dt.floor("D"), "round_times", exact=True)
case("dt.floor extreme", lambda: pd.Series(pd.to_datetime([pd.Timestamp.max, pd.Timestamp.min] * (N // 2))).dt.floor("D"), exact=True)
case("dt.floor bad freq", lambda: df["t"].dt.floor("ME"))
case("dt.floor finer than unit", lambda: df["t"].dt.floor("3ns"))
case("cumprod near one", lambda: (1 + df["fn"] / 1e6).cumprod(), "accumulate", exact=True)
case("cumsum all nan", lambda: pd.Series(np.full(N, np.nan)).cumsum(), "accumulate", exact=True)
case("cumsum signed zeros", lambda: pd.Series(np.tile([-0.0, np.nan, -0.0], N // 3)).cumsum(), "accumulate", exact=True)
case("cumsum f32", lambda: df["f32"].cumsum(), exact=True)
case("cumsum axis 1", lambda: f2c.cumsum(axis=1), exact=True)
case("series mask", lambda: df["f"][mask], "filter")
case("series int mask", lambda: df["big"][mask], "filter")
case("series mask index", lambda: shuffled["f"][mask], "filter")
case("series mask none", lambda: df["f"][np.zeros(N, bool)], "filter")
case("series mask all", lambda: df["f"][np.ones(N, bool)])
case("series mask last", lambda: df["f"][np.arange(N) == N - 1], "filter")
case("series mask stepped index", lambda: df["f"][::2][mask[::2]], "filter")
case("frame mask", lambda: df[mask], "filter_frame")
case("frame mask series", lambda: df[df["f"] > 0.5], "filter_frame", "elementwise")
case("frame mask then write", lambda: df[mask].assign(f=1.0), "filter_frame")
case("frame mask mixed layout", lambda: pd.concat([f2, f2c], axis=1)[mask], "filter_frame")
case("frame mask string index", lambda: df.set_index("s")[mask], "filter_frame")
case("frame mask range offset", lambda: df.set_axis(pd.RangeIndex(7, N + 7))[mask], "filter_frame")
case("frame mask range named", lambda: df.set_axis(pd.RangeIndex(N, name="r"))[mask], "filter_frame")
case("frame mask one block", lambda: df[df.index < 5000], "filter_frame")
case("frame mask then index ops", lambda: df[mask].index.get_loc(df[mask].index[10]), "filter_frame")
case("frame mask none", lambda: df[df["f"] > 1e9])
case("loc mask", lambda: shuffled.loc[shuffled["i"] > 10, ["f", "s"]])
case("query", lambda: df.query("f > 0 and i < 5"))

# arithmetic
binary = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "floordiv": lambda a, b: a // b,
    "mod": lambda a, b: a % b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
}
for name, op in binary.items():
    native = () if name in ("floordiv", "mod") else ("elementwise",)
    case(f"{name} f f", lambda op=op: op(df["f"], df["fn"]), *native)
    case(f"{name} special", lambda op=op: op(special, df["fn"].where(df["b"], 0.0)), *native)
    case(f"{name} i i", lambda op=op: op(df["i"], df["big"]), *(() if name == "div" else native))
    case(f"{name} f i", lambda op=op: op(df["f"], df["i"]))
    case(f"{name} scalar", lambda op=op: op(df["fn"], 1.5), *native)
    case(f"{name} int scalar", lambda op=op: op(df["i"], 3), *(() if name == "div" else native))
    case(f"{name} reversed scalar", lambda op=op: op(2, df["f"]), *native)
    case(f"{name} zero scalar", lambda op=op: op(df["f"], 0), *native)
    case(f"{name} int with float scalar", lambda op=op: op(df["i"], 0.5))
    case(f"{name} nan scalar", lambda op=op: op(df["f"], np.nan))
    case(f"{name} frame", lambda op=op: op(f2, f2 * 2), *native)
    case(f"{name} frame scalar", lambda op=op: op(f2c, 0.25), *native)
    case(f"{name} misaligned", lambda op=op: op(df["f"], df["f"].iloc[::-1]) if name in "add sub mul" else None)
case("int overflow", lambda: df["big"] * 7, "elementwise")
case("chained", lambda: (df["f"] * 2 + df["g"]) / df["f"] - 1, "elementwise")
case("huge int scalar", lambda: df["f"] > 2**60)
case("bool add", lambda: df["b"] + df["b"])
case("string compare", lambda: df["s"] == "a")
case("datetime compare", lambda: df["t"] > pd.Timestamp("2020-01-05"))
case("inplace", lambda: df["f"].copy().__iadd__(df["g"]), "elementwise")

# reductions
for how in ["sum", "mean", "min", "max"]:
    exact = how in ("min", "max")
    case(f"{how} f", lambda how=how: getattr(df["f"], how)(), how, exact=exact)
    case(f"{how} fn", lambda how=how: getattr(df["fn"], how)(), how, exact=exact)
    case(f"{how} skipna=False", lambda how=how: getattr(df["fn"], how)(skipna=False), how, exact=exact)
    case(f"{how} special", lambda how=how: getattr(special, how)(), how, exact=exact)
    case(f"{how} inf", lambda how=how: getattr(special.where(special != -np.inf), how)(), how, exact=exact)
    case(f"{how} all nan", lambda how=how: getattr(pd.Series(np.full(N, np.nan)), how)(), how, exact=exact)
    ints = (how,) if how != "mean" else ()
    case(f"{how} ints", lambda how=how: getattr(df["i"], how)(), *ints, exact=exact)
    case(f"{how} ints big", lambda how=how: getattr(df["big"], how)(), *ints, exact=exact)
    case(f"{how} int frame", lambda how=how: getattr(df[["i", "big", "wide", "few"]], how)(), *ints, exact=exact)
    case(f"{how} int frame axis=1", lambda how=how: getattr(df[["i", "big"]], how)(axis=1), exact=exact)
    case(f"{how} int32", lambda how=how: getattr(df["i32"], how)(), exact=exact)
    case(f"{how} frame", lambda how=how: getattr(df, how)(numeric_only=True), exact=exact)
    case(f"{how} frame axis=1", lambda how=how: getattr(f2c, how)(axis=1), exact=exact)
    case(f"{how} f2c", lambda how=how: getattr(f2c, how)(), exact=exact)
    case(f"{how} datetime", lambda how=how: getattr(df["t"], how)() if how != "sum" else None)
case("sum ints wraps", lambda: pd.Series(np.full(N, 2**62)).sum(), "sum")
case("sum ints extremes", lambda: pd.Series(np.r_[np.full(N, -(2**63)), [2**63 - 1]]).agg(["sum", "min", "max"]), "sum", "min", "max")
case("sum ints min_count", lambda: df["i"].sum(min_count=N + 1), "sum")
case("sum int frame min_count", lambda: df[["i", "big"]].sum(min_count=N + 1), "sum")
case("sum uint", lambda: df["i"].astype("uint64").sum())

# strings
STR = ["few", "copies", "many", "uniq", "full", "obj"]
for col in STR:
    for asc in (True, False):
        for pos in ("last", "first"):
            kw = {"ascending": asc, "na_position": pos, "kind": "stable"}
            case(f"str sort_values {col} {asc} {pos}", lambda col=col, kw=kw: st.sort_values(col, **kw), "sort")
            case(f"str sort series {col} {asc} {pos}", lambda col=col, kw=kw: st[col].sort_values(**kw), "sort_series")
    case(f"str factorize {col}", lambda col=col: st[col].factorize())
    case(f"str factorize sorted {col}", lambda col=col: st[col].factorize(sort=True))
    case(f"str factorize na {col}", lambda col=col: st[col].factorize(use_na_sentinel=False))
    case(f"str unique {col}", lambda col=col: st[col].unique(), "unique")
    case(f"str nunique {col}", lambda col=col: st[col].nunique())
    case(f"str value_counts {col}", lambda col=col: st[col].value_counts(), "value_counts")
    case(f"str value_counts na {col}", lambda col=col: st[col].value_counts(dropna=False))
    case(f"str drop_duplicates {col}", lambda col=col: st.drop_duplicates(col))
    case(f"str take {col}", lambda col=col: st[[col]].iloc[idx])
    case(f"str reindex {col}", lambda col=col: st[[col]].reindex(np.arange(-5, N)))
    case(f"str set_index sort {col}", lambda col=col: st.set_index(col)["v"].sort_index(kind="stable"))
    for how in ["sum", "median", "max", "first", "last", "size", "count"]:
        case(f"str groupby {col} {how}", lambda col=col, how=how: getattr(st.groupby(col)["v"], how)(), exact=how != "sum")
    case(f"str groupby unsorted {col}", lambda col=col: st.groupby(col, sort=False)["v"].max(), *(() if col == "uniq" else ("groupby",)))
    case(f"str groupby dropna=False {col}", lambda col=col: st.groupby(col, dropna=False)["v"].max())
    case(f"str isna {col}", lambda col=col: st[col].isna())
    case(f"str dropna {col}", lambda col=col: st[col].dropna())
    case(f"str count {col}", lambda col=col: st[col].count())
    case(f"str fillna {col}", lambda col=col: st[col].fillna("none"))
    case(f"str eq {col}", lambda col=col: st[col] == "zebra")
    case(f"str ne {col}", lambda col=col: st[col] != "a")
    case(f"str eq column {col}", lambda col=col: st[col] == st["other"])
    case(f"str ne column {col}", lambda col=col: st[col] != st["other"])
    case(f"str isin {col}", lambda col=col: st[col].isin(["a", "red", "key-7", "user_000001", "absent"]), "isin")
    for name, fn in {
        "len": lambda s: s.str.len(),
        "upper": lambda s: s.str.upper(),
        "strip": lambda s: s.str.strip(),
        "slice": lambda s: s.str[1:3],
        "contains": lambda s: s.str.contains("a"),
        "contains regex": lambda s: s.str.contains("a.b"),
        "contains literal": lambda s: s.str.contains("a.b", regex=False),
        "contains nocase": lambda s: s.str.contains("Z", case=False),
        "contains na=True": lambda s: s.str.contains("b", na=True),
        "contains accent": lambda s: s.str.contains("\u00e9"),
        "startswith": lambda s: s.str.startswith("a"),
        "startswith tuple": lambda s: s.str.startswith(("a", "Z")),
        "startswith na": lambda s: s.str.startswith("user", na=True),
        "endswith": lambda s: s.str.endswith("b"),
        "replace": lambda s: s.str.replace("a", "\u65e5"),
        "split": lambda s: s.str.split("b"),
        "find": lambda s: s.str.find("b"),
        "isalpha": lambda s: s.str.isalpha(),
        "get": lambda s: s.str.get(0),
        "zfill": lambda s: s.str.zfill(4),
        "cat": lambda s: s + "!",
    }.items():
        case(f"str.{name} {col}", lambda col=col, fn=fn: fn(st[col]))
case("str eq native", lambda: st["few"] == "a", "str_compare")
case("str eq column native", lambda: st["few"] == st["other"], "str_compare")
case("str upper native", lambda: st["full"].str.upper(), "str_map")
case("str contains native", lambda: st["many"].str.contains("99"), "str_contains")
case("str startswith native", lambda: st["many"].str.startswith("user_01"), "str_startswith")
case("str endswith native", lambda: st["many"].str.endswith("7"), "str_endswith")
case("str len native", lambda: st["many"].str.len(), "str_len")
case("str len index", lambda: pd.Index(st["many"]).str.len(), "str_len")
case("str len named attrs", lambda: st["full"].rename("nm").str.len(), "str_len")
case("str callable replace", lambda: st["full"].str.replace("e", lambda m: "E", regex=True))
case("str map python", lambda: st["full"].map(lambda v: v + "x"))
case("str lt", lambda: st["full"] < "green")
case("str sort two keys", lambda: st.sort_values(["few", "i"], kind="stable"), "sort_multi")
case("str sort keys desc", lambda: st.sort_values(["i", "copies"], ascending=[True, False], na_position="first"), "sort_multi")
case("str groupby two keys", lambda: st.groupby(["few", "full"])["v"].max(), "groupby")
case("str pivot", lambda: st.pivot_table(index="few", columns="full", values="v", aggfunc="max"), "groupby")
case("str shift", lambda: st["few"].shift(2))
case("str concat", lambda: pd.concat([st["few"], st["many"]]).value_counts())
case("str groupby agg strings", lambda: st.groupby("i")["few"].first())
for col in ["mixed", "nones"]:
    s = {"mixed": mixed, "nones": nones}[col]
    case(f"{col} factorize", lambda s=s: s.factorize())
    case(f"{col} unique", lambda s=s: s.unique())
    case(f"{col} value_counts", lambda s=s: s.value_counts(dropna=False))
    case(f"{col} isin", lambda s=s: s.isin(["a", None]))
    case(f"{col} isin nan", lambda s=s: s.isin([np.nan]))
    case(f"{col} groupby", lambda s=s: st["v"].groupby(s).max())
    case(f"{col} take", lambda s=s: s.iloc[idx])
case("nones sort", lambda: nones.sort_values(kind="stable"))
case("mixed sort error", lambda: mixed.sort_values(kind="stable"))
case("nullable strings", lambda: st["few"].astype("string").str.upper())
case("nullable strings eq", lambda: st["few"].astype("string") == "a")
case("nullable strings contains", lambda: st["few"].astype("string").str.contains("a"))
for how in ["inner", "left", "right", "outer"]:
    for sort in (False, True):
        kw = {"how": how, "sort": sort}
        case(f"str merge {kw}", lambda kw=kw: st.merge(s_dim, on="many", **kw), "join")
        case(f"str merge few {kw}", lambda kw=kw: st.iloc[:60_000].merge(s_dup, on="few", **kw), "join")
        case(f"merge ordered {kw}", lambda kw=kw: df.merge(dup, on="many", **kw), "join")
        case(f"merge ordered float {kw}", lambda kw=kw: df.merge(fk_dim, on="fk", **kw), "join")
        case(f"merge ordered sparse {kw}", lambda kw=kw: df.merge(wide_dim, on="wide", **kw), "join")
        two = st[["few", "i"]].drop_duplicates().iloc[::2].assign(z=1)
        case(f"merge str + int {kw}", lambda kw=kw, two=two: st.merge(two, on=["few", "i"], **kw), "join_keys")
case("merge str with object", lambda: st.merge(s_dim.astype({"many": object}), on="many"))
big_dim = pd.DataFrame({"many": [f"user_{i:06d}" for i in range(0, 300_000, 2)], "n": range(150_000)})
na_keys = pd.DataFrame({"k": nones, "v": range(N)})
na_dim = pd.DataFrame({"k": ["a", None, np.nan, "c"], "w": range(4)})
for how in ["inner", "left", "right"]:
    case(f"str merge larger right {how}", lambda how=how: st[["many", "v"]].merge(big_dim, on="many", how=how), "join")
    case(f"str merge smaller left {how}", lambda how=how: s_dim.merge(st[["many", "v"]], on="many", how=how), "join")
    case(f"str merge missing keys {how}", lambda how=how: na_keys.merge(na_dim, on="k", how=how))
    case(f"str merge mixed keys {how}", lambda how=how: pd.DataFrame({"k": mixed}).merge(na_dim, on="k", how=how))
    case(f"str merge no common key {how}", lambda how=how: st[["uniq", "v"]].merge(s_dim.rename(columns={"many": "uniq"}), on="uniq", how=how), "join")

# order statistics
for col in ["f", "fn", "i", "big", "fk", "i32", "f32", "t"]:
    for method in ["average", "min", "max", "first", "dense"]:
        for kw in [{}, {"ascending": False}, {"pct": True}]:
            case(f"rank {col} {method} {kw}", lambda col=col, kw=kw, m=method: df[col].rank(method=m, **kw))
            case(
                f"groupby rank {col} {method} {kw}",
                lambda col=col, kw=kw, m=method: df.groupby("many")[col].rank(method=m, **kw),
            )
case("rank native", lambda: df["fn"].rank(), "rank")
case("rank special", lambda: special.rank(), "rank")
case("rank strings", lambda: st["few"].rank())
case("rank objects", lambda: st["obj"].rank(method="min"))
case("rank na top", lambda: df["fn"].rank(na_option="top"))
case("rank frame", lambda: f2c.rank(), "rank")
case("rank frame axis=1", lambda: f2c.rank(axis=1))
case("groupby rank native", lambda: df.groupby("few")["fn"].rank(), "groupby")
case("groupby rank na key", lambda: df.groupby("fk")["fn"].rank())
for how in ["median", "var", "std"]:
    fn = lambda s, how=how, **kw: getattr(s, how)(**kw)
    case(f"{how} f", lambda fn=fn: fn(df["f"]), how, exact=APPROX)
    case(f"{how} fn", lambda fn=fn: fn(df["fn"]), how, exact=APPROX)
    case(f"{how} skipna=False", lambda fn=fn: fn(df["fn"], skipna=False), exact=APPROX)
    case(f"{how} special", lambda fn=fn: fn(special), exact=APPROX)
    case(f"{how} all nan", lambda fn=fn: fn(pd.Series(np.full(N, np.nan))), exact=APPROX)
    case(f"{how} i", lambda fn=fn: fn(df["i"]), exact=APPROX)
    case(f"{how} f32", lambda fn=fn: fn(df["f32"]), exact=APPROX)
    case(f"{how} frame", lambda fn=fn: fn(f2c), exact=APPROX)
    case(f"{how} frame axis=1", lambda fn=fn: fn(f2c, axis=1), exact=APPROX)
    case(f"groupby {how} na keys", lambda how=how: getattr(df.groupby("fk")[["fn", "i"]], how)(), "groupby", exact=APPROX)
case("var ddof=0", lambda: df["fn"].var(ddof=0), "var", exact=APPROX)
case("median datetime", lambda: df["t"].median())
case("median exact", lambda: df["f"].median(), "median")
case("median odd", lambda: df["fn"].iloc[:-1].median(), "median")
case("median ties", lambda: df["few"].astype("float64").median(), "median")
case("median halves", lambda: pd.Series(np.repeat([1.0, 2.0], N // 2)).median(), "median")
case("median sorted", lambda: pd.Series(np.arange(N, dtype="float64")).median(), "median")
case("median offset", lambda: (df["f"] + 1e9).median(), "median")
case("median infinities", lambda: special.median(), "median")
case("median signed zeros", lambda: pd.Series(np.tile([0.0, -0.0], N // 2)).median(), "median")
# At 1e9 pandas itself is off by ~1e-8 (the kernel is exact there), beyond the tolerance.
case("corr offset", lambda: (f2 + 1e3).corr(), "corr", exact=APPROX)
case("cov no missing", lambda: f2.cov(), exact=APPROX)  # pandas uses np.cov here
case("std datetime", lambda: df["t"].std(), exact=APPROX)
case("sem", lambda: df["fn"].sem(), exact=APPROX)
for how in ["first", "last"]:
    case(f"groupby {how}", lambda how=how: getattr(df.groupby("many")[["f", "fn", "i", "t"]], how)(), "groupby")
    case(f"groupby {how} skipna=False", lambda how=how: getattr(df.groupby("many")["fn"], how)(skipna=False))
    case(f"groupby {how} min_count", lambda how=how: getattr(df.groupby("many")[["fn", "i"]], how)(min_count=3))
    case(f"groupby {how} few", lambda how=how: getattr(df.groupby("few")[["f", "fn", "i"]], how)(), "groupby")
    # group 0 is all NaN: the short scan gives up, the full pass decides
    case(
        f"groupby {how} few all-NaN group",
        lambda how=how: getattr(df["f"].where(df["few"] != 0).groupby(df["few"]), how)(),
        "groupby",
    )
for frame, name in [(f2, "finite"), (f2c, "nan"), (df[["f", "i", "few"]], "ints"), (f2.assign(k=1.0), "constant")]:
    case(f"corr {name}", lambda frame=frame: frame.corr(), exact=APPROX)
    case(f"cov {name}", lambda frame=frame: frame.cov(), exact=APPROX)
case("corr native", lambda: f2.corr(), "corr", exact=APPROX)
case("corr series", lambda: df["f"].corr(df["fn"]), exact=APPROX)
case("isin ints", lambda: df["i"].isin([1, 2, 3, 10**12]), "isin")
case("isna float", lambda: df["fn"].isna(), "isna")
case("notna float", lambda: df["fn"].notna(), "isna")
case("isna f32", lambda: df["f32"].where(df["b"]).isna(), "isna")
case("isna special", lambda: special.isna(), "isna")
case("isna datetime", lambda: df["t"].isna(), "isna")
case("isna timedelta", lambda: (df["t"] - df["t"].min()).isna(), "isna")
case("take in order", lambda: df[["fn", "s"]].take(np.arange(N)), "range_indexer")
case("take nearly in order", lambda: df[["fn", "s"]].take(np.r_[np.arange(N - 1), 0]), "range_indexer")
case("isna frame", lambda: f2c.isna(), "isna")
case("isna frame mixed", lambda: df[["fn", "t", "i", "s"]].isna(), "isna")
case("isna strided", lambda: df["fn"].iloc[::2].isna())
case("isna ints", lambda: df["i"].isna())
case("dropna float", lambda: df["fn"].dropna(), "isna")
case("fillna mask", lambda: df["fn"].isna().sum(), "isna")
case("isin one", lambda: df["i"].isin([5]), "isin")
case("isin extremes", lambda: df["big"].isin([-(2**63), 2**63 - 1, 0, int(df["big"].iloc[7])]), "isin")
case("isin eight", lambda: df["i"].isin(list(range(-4, 4))), "isin")
case("isin nine", lambda: df["i"].isin(list(range(-4, 5))), "isin")
case("isin wide", lambda: df["wide"].isin(df["wide"].iloc[:20_000]), "isin")
case("isin int with float", lambda: df["i"].isin([1.0, 2.5]))
case("isin int with str", lambda: df["i"].isin(["1", 2]))
case("isin float", lambda: df["fn"].isin([np.nan]))
case("isin empty", lambda: df["i"].isin([]))
case("isin frame", lambda: df[["i", "few"]].isin([1, 2]))

# rolling windows
for col in ["f", "fn", "i"]:
    for how in ["sum", "mean", "var", "std", "min", "max"]:
        ex = how in ("min", "max")
        native = "rolling" if col != "i" else "rolling_" + ("var" if how == "std" else how)
        for kw in [{"window": 20}, {"window": 7, "min_periods": 1}, {"window": 5, "center": True}, {"window": 1}]:
            case(
                f"rolling {col} {how} {kw}",
                lambda col=col, how=how, kw=kw: getattr(df[col].rolling(**kw), how)(),
                native,
                exact=ex,
            )
for how in ["sum", "mean", "var", "min", "max"]:
    ts = df.dropna(subset="t").sort_values("t", kind="stable").set_index("t")["fn"]
    case(f"rolling time {how}", lambda ts=ts, how=how: getattr(ts.rolling("60s"), how)(), exact=how in ("min", "max"))
    case(f"expanding {how}", lambda how=how: getattr(df["fn"].expanding(), how)(), exact=how in ("min", "max"))
    case(f"groupby rolling {how}", lambda how=how: getattr(df.groupby("few")["fn"].rolling(5), how)(), exact=APPROX)
    case(f"rolling long {how}", lambda how=how: getattr(df["f"].rolling(50_000), how)(), exact=how in ("min", "max"))

for closed in ["left", "right", "both", "neither"]:
    for center in (False, True):
        kw = {"closed": closed, "center": center, "min_periods": 1}
        case(f"rolling {kw}", lambda kw=kw: df["f"].rolling(9, **kw).max(), "rolling")
        case(f"rolling fn {kw} min", lambda kw=kw: df["fn"].rolling(4, **kw).min(), "rolling")
        case(f"rolling fn {kw} sum", lambda kw=kw: df["fn"].rolling(6, **kw).sum(), "rolling", exact=APPROX)
for how in ["sum", "mean", "var", "std", "min", "max"]:
    case(f"rolling special {how}", lambda how=how: getattr(special.rolling(3, min_periods=0), how)(), "rolling", exact=APPROX)
    case(f"rolling frame {how}", lambda how=how: getattr(df[["f", "fn"]].rolling(10), how)(), exact=APPROX)
case("rolling var ddof 0", lambda: df["fn"].rolling(8).var(ddof=0), "rolling", exact=APPROX)
case("rolling std ddof 2", lambda: df["fn"].rolling(8, min_periods=1).std(ddof=2), "rolling", exact=APPROX)
case("rolling max min_periods 0", lambda: df["fn"].rolling(3, min_periods=0).max(), "rolling")
case("rolling max huge", lambda: df["f"].rolling(len(df) + 5, min_periods=1).max(), "rolling")
case("rolling max center huge", lambda: df["fn"].rolling(len(df) // 3, center=True, min_periods=2).max(), "rolling")
case("rolling ties", lambda: pd.Series(np.tile([0.0, -0.0, 1.0, 1.0], len(df) // 4)).rolling(5).max(), "rolling")
for w in (2, 3, 64, 1024, 1025):
    case(f"rolling max {w}", lambda w=w: df["f"].rolling(w).max(), "rolling")
    case(f"rolling min fn {w}", lambda w=w: df["fn"].rolling(w, min_periods=1).min(), "rolling")
    case(f"rolling max special {w}", lambda w=w: special.rolling(w).max(), "rolling")
case("rolling min center", lambda: df["f"].rolling(100, center=True).min(), "rolling")
case("rolling max ties wide", lambda: pd.Series(np.tile([0.0, -0.0, 1.0, 1.0, -0.0], len(df) // 5)).rolling(64).max(), "rolling")
case("rolling step", lambda: df["f"].rolling(9, step=3).max())
case("rolling window 0", lambda: df["f"].rolling(0).sum(), "rolling")
case("rolling window 0 max", lambda: df["f"].rolling(0).max(), "rolling")
case("rolling median", lambda: df["f"].rolling(9).median())
case("rolling named", lambda: df["fn"].rename("x").rolling(9).mean(), "rolling", exact=APPROX)

# dates
far = pd.Series(pd.to_datetime(rng.integers(-(2**62), 2**62, N)))
# around midnight, on days from 1677 to 2262, and the ends of the range
midnights = rng.integers(-106751, 106751, N) * 86_400_000_000_000 + rng.integers(-1, 2, N)
midnights[:3] = [-(2**63), -(2**63) + 1, 2**63 - 1]
midnights = pd.Series(pd.to_datetime(midnights), index=np.arange(N) * 3, name="m")
for unit in ["s", "ms", "us", "ns"]:
    for field in "year month day hour minute second dayofweek dayofyear quarter days_in_month microsecond is_month_end".split():
        native = ("date_field", "date_column") if field not in ("microsecond", "is_month_end") else ()
        case(f"dt.{field} {unit}", lambda f=field, u=unit: getattr(df["t"].dt.as_unit(u).dt, f), *native)
        case(f"dt.{field} far {unit}", lambda f=field, u=unit: getattr(far.dt.as_unit(u).dt, f), *native)
        case(f"dt.{field} midnight {unit}", lambda f=field, u=unit: getattr(midnights.dt.as_unit(u).dt, f), *native)
case("dt tz", lambda: df["t"].dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.hour)
case("dt index year", lambda: pd.DatetimeIndex(df["t"]).year, "date_field")
case("dt weekday", lambda: midnights.dt.weekday, "date_column")
case("dt written", lambda: midnights.dt.year.mask(midnights.dt.day_of_week == 2, -1), "date_column")
case("groupby month", lambda: df.groupby(df["t"].dt.month)["f"].max())


# csv
folder = tempfile.TemporaryDirectory(prefix="turbopan-")
plain = st[["few", "copies"]].apply(lambda c: c.str.replace("\0", "0"))
tables = {
    "numbers": df[["f", "g", "fn", "i", "big", "fk", "b"]],
    "strings": st[["many", "uniq", "full", "v"]].assign(few=plain["few"], copies=plain["copies"]),
    "zero bytes": st[["v", "few", "uniq"]],
    "dates": df[["t", "s", "i32"]],
    "quoted": st[["i"]].assign(few=plain["few"], q=strings(['a,"b"', "line\nbreak", '"', "x,y", "plain"]), w=range(N)),
    "odd floats": pd.DataFrame({"x": np.frombuffer(rng.bytes(8 * N), "f8"), "y": special.replace(np.inf, 9.5), "z": 1}),
    "exponents": pd.DataFrame({"x": rng.normal(size=N) * 10.0 ** rng.integers(-300, 300, N), "k": df["i"], "l": "pad " * 4}),
    "mixed": pd.DataFrame({"i": df["i"], "m": strings(["1", "2.5", "word", "True", "-", "1e5", " 7", "x "]), "v": st["v"]}),
    "halves": pd.DataFrame({"m": [*range(N // 2), *(["word"] * (N - N // 2))], "v": st["v"], "w": st["v"]}),
    "bool gaps": pd.DataFrame({"b": df["b"].astype(object).where(df["fn"].notna()), "v": st["v"], "w": st["v"]}),
    "signs": pd.DataFrame({"a": strings(["+5", "7", "-0"]), "b": strings(["-", "3"]), "c": strings([" 1", "2 "]), "v": st["v"]}),
    "empty column": df[["f", "g"]].assign(none=np.nan, h=df["f"]),
    "dup header": pd.concat([df[["f", "g"]], df[["f", "g"]]], axis=1),
    "huge ints": pd.DataFrame({"u": df["big"].astype("uint64") + 2**63, "v": st["v"], "w": st["v"]}),
    "repeats": pd.DataFrame(  # strings repeating across the whole file, long and short, ASCII or not
        {
            "r": [f"key{x}" for x in rng.integers(0, 3000, N)],
            "l": [f"a much longer key {x:09d} é" if x % 2 else f"k{x}" for x in rng.integers(0, 500, N)],
            "u": [f"unique {x}" for x in range(N)],
            "v": st["v"],
        }
    ),
}
CSV_NATIVE = ("numbers", "strings", "dates", "quoted", "exponents", "mixed", "empty column", "repeats")
paths = {}
for name, table in tables.items():
    for index, newline in ((False, "\n"), (True, "\r\n")):
        path = f"{folder.name}/{name}-{index}.csv"
        pd.concat([table, table]).to_csv(path, index=index, lineterminator=newline, encoding="utf-8")
        paths[name, index] = path
        native = ("read_csv",) if name in CSV_NATIVE else ()
        case(f"csv {name} index={index}", lambda path=path: pd.read_csv(path), *native)
df[["f", "i", "s", "g", "big"]].to_csv(f"{folder.name}/semicolon.csv", sep=";", index=False)
case("csv sep", lambda: pd.read_csv(f"{folder.name}/semicolon.csv", sep=";"), "read_csv")
for kw in [{"usecols": ["i"]}, {"dtype": {"i": float}}, {"names": list("abcdefg"), "header": 0}, {"nrows": 10}, {"na_values": ["1"]}]:
    case(f"csv {kw}", lambda kw=kw: pd.read_csv(paths["numbers", False], **kw))
# Below pandas' parallel size: the scanner takes the file before pandas reads it serially.
small = df[["f", "i", "s"]].iloc[:20_000].assign(w=st["many"].iloc[:20_000].to_numpy())
small.to_csv(f"{folder.name}/small.csv", index=False)
small.iloc[:500].to_csv(f"{folder.name}/tiny.csv", index=False)
small.to_csv(f"{folder.name}/small.csv.gz", index=False)
small.assign(m=["1", "x"] * 10_000).to_csv(f"{folder.name}/small mixed.csv", index=False)
case("csv small", lambda: pd.read_csv(f"{folder.name}/small.csv"), "read_csv_small", "read_csv")
case("csv small twice", lambda: [pd.read_csv(f"{folder.name}/small.csv") for _ in range(2)][1], "read_csv_small", "read_csv")
case("csv small sep", lambda: pd.read_csv(f"{folder.name}/small.csv", sep=","), "read_csv_small")
case("csv small usecols", lambda: pd.read_csv(f"{folder.name}/small.csv", usecols=["i"]))
case("csv small dtype", lambda: pd.read_csv(f"{folder.name}/small.csv", dtype={"i": float}))
case("csv small low_memory", lambda: pd.read_csv(f"{folder.name}/small.csv", low_memory=False))
case("csv small python engine", lambda: pd.read_csv(f"{folder.name}/small.csv", engine="python"))
case("csv small chunks", lambda: pd.concat(pd.read_csv(f"{folder.name}/small.csv", chunksize=7000)))
case("csv small gzip", lambda: pd.read_csv(f"{folder.name}/small.csv.gz"))
case("csv small mixed", lambda: pd.read_csv(f"{folder.name}/small mixed.csv"))
case("csv tiny", lambda: pd.read_csv(f"{folder.name}/tiny.csv"))
case("csv small buffer", lambda: pd.read_csv(io.BytesIO(open(f"{folder.name}/small.csv", "rb").read())))
with open(paths["numbers", False], "rb") as fh:
    body = fh.read()
damaged = {
    "short row": body + b"1,2\n",
    "long row": body + b"1,2,3,4,5,6,7,8,9\n",
    "blank line": body + b"\n" + body.split(b"\n", 1)[1],
    "no last newline": body[:-1],
    "bad utf-8": body + b"1,2,3,\xff,5,6,7\n",
    "open quote": body + b'1,2,3,"4,5,6,7\n',
    "bom": b"\xef\xbb\xbf" + body,
    "quote inside": body + b'1,2,3,4"4,5,6,7\n',
    "spaces": body + b"  1,2,3,4,5,6,7\n",
}
for name, content in damaged.items():
    path = f"{folder.name}/{name}.csv"
    with open(path, "wb") as fh:
        fh.write(content)
    case(f"csv {name}", lambda path=path: pd.read_csv(path))

case("sum min_count", lambda: pd.Series(np.full(N, np.nan)).sum(min_count=1), "sum")
case("describe", lambda: df[["f", "fn", "i"]].describe(), exact=APPROX)
case("clip + round", lambda: df["f"].clip(-1, 1).round(2))
case("masked dtype", lambda: df["i"].astype("Int64").groupby(df["few"]).sum())
case("masked sort", lambda: df["fk"].astype("Int64").sort_values(kind="stable"))
case("categorical groupby", lambda: df.groupby(df["s"].astype("category"), observed=False)["f"].max(), "groupby")
case("concat + sort", lambda: pd.concat([df, df]).sort_values("f", kind="stable"), "sort")


def check(expected, actual, exact):
    kw = {"check_exact": True} if exact else {"check_exact": False, "rtol": 1e-9, "atol": 1e-9}
    if isinstance(expected, pd.DataFrame):
        tm.assert_frame_equal(actual, expected, **kw)
    elif isinstance(expected, pd.Series):
        tm.assert_series_equal(actual, expected, **kw)
    elif isinstance(expected, pd.Index):
        tm.assert_index_equal(actual, expected)
    elif isinstance(expected, tuple):
        assert len(expected) == len(actual)
        for e, a in zip(expected, actual):
            check(e, a, exact)
    elif isinstance(expected, np.ndarray):
        assert expected.dtype == actual.dtype, (expected.dtype, actual.dtype)
        if expected.dtype == object:
            assert expected.shape == actual.shape
            for e, a in zip(expected.ravel().tolist(), actual.ravel().tolist()):
                assert type(e) is type(a) and (e is a or e == a or (e != e and a != a)), (e, a)
        else:
            np.testing.assert_array_equal(actual, expected, strict=True)
    elif hasattr(expected, "dtype") and hasattr(expected, "__len__"):
        tm.assert_extension_array_equal(actual, expected)
    else:
        assert type(expected) is type(actual), (type(expected), type(actual))
        if expected is None or expected is pd.NaT:
            assert actual is expected
        elif expected != expected:
            assert actual != actual, (expected, actual)
        elif isinstance(expected, pd.Timedelta):
            assert expected.unit == actual.unit and np.isclose(expected.value, actual.value, rtol=1e-9)
        elif exact:
            assert expected == actual, (expected, actual)
        else:
            assert np.isclose(expected, actual, rtol=1e-9, atol=1e-9), (expected, actual)


def run(fn):
    try:
        return fn(), None
    except Exception as err:
        return None, err


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    shard, shards = map(int, sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    assert 0 <= shard < shards, sys.argv
    selected = cases[shard::shards]
    failures = 0
    snapshot = df.copy(deep=True)
    for name, fn, native, exact in selected:
        tp.uninstall()
        expected, expected_error = run(fn)
        assert tp.install(strict=True)
        tp.reset_stats()
        actual, actual_error = run(fn)
        used = {k for k, v in tp.stats().items() if v["native"]}
        try:
            assert type(expected_error) is type(actual_error), (expected_error, actual_error)
            if expected_error is None:
                check(expected, actual, exact)
            missing = set(native) - used
            assert not missing, f"not accelerated: {sorted(missing)}, used {sorted(used)}"
        except Exception:
            failures += 1
            print(f"FAIL {name}\n" + "".join(traceback.format_exc(limit=-1).splitlines(True)[-14:]))
    tp.uninstall()
    tm.assert_frame_equal(df, snapshot)  # no kernel wrote to its inputs

    # uninstall leaves no wrapper behind
    from pandas.core import sorting
    from pandas.core.groupby import ops

    assert not tp.installed()
    assert sorting.nargsort.__code__.co_filename.endswith("sorting.py")
    assert pd.core.frame.nargsort is sorting.nargsort
    assert ops.WrappedCythonOp._call_cython_op.__code__.co_filename.endswith("ops.py")

    print(f"shard {shard}/{shards}: {len(selected) - failures}/{len(selected)} cases match, {len(cases)} in all shards")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
