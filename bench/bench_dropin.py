#!/usr/bin/env python3
"""Drop-in benchmark: the same pandas code, stock and accelerated, and the
equivalent polars expression.

Usage: bench_dropin.py [rows]
"""
import math
import os
import statistics
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import polars as pl

import turbopan.pandas as tp

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
ROUNDS = 7

rng = np.random.default_rng(0)
keys = N // 4
pdf = pd.DataFrame(
    {
        "a": rng.random(N),
        "b": rng.random(N),
        "i": rng.integers(0, 2**60, N),
        "few": rng.integers(0, 100, N),
        "many": rng.integers(0, keys, N),
        "sparse": rng.integers(0, keys, N) * 1_000_003,
    }
)
pdim = pd.DataFrame({"many": rng.permutation(keys), "v": rng.random(keys)})
psparse = pd.DataFrame({"sparse": rng.permutation(keys) * 1_000_003, "v": rng.random(keys)})
ldf, ldim, lsparse = (pl.DataFrame({c: f[c].to_numpy() for c in f}) for f in (pdf, pdim, psparse))

names = np.array([f"name_{i}" for i in range(1000)], dtype=object)
users = np.array([f"user{i:07d}" for i in range(keys)], dtype=object)
sdf = pd.DataFrame(
    {
        "name": names[rng.integers(0, 1000, N)],
        "user": users[rng.integers(0, keys, N)],
        "a": pdf["a"],
        "k": rng.integers(0, 1000, N),
        "t": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 10**8, N), unit="s"),
    }
)
sdim = pd.DataFrame({"user": users, "v": rng.random(keys)})
kdim = pd.DataFrame({"k": np.arange(2000), "v": rng.random(2000)})
lsdf = pl.DataFrame({c: sdf[c].to_list() if c in ("name", "user") else sdf[c].to_numpy() for c in sdf})
lsdim = pl.DataFrame({"user": users.tolist(), "v": sdim["v"].to_numpy()})
lkdim = pl.DataFrame({c: kdim[c].to_numpy() for c in kdim})
folder = tempfile.TemporaryDirectory(prefix="turbopan-")
csv_numbers, csv_strings = (os.path.join(folder.name, f) for f in ("numbers.csv", "strings.csv"))
pdf[["a", "b", "few", "many"]].to_csv(csv_numbers, index=False)
sdf[["name", "user", "a", "k"]].to_csv(csv_strings, index=False)

idx = rng.integers(0, N, N)
lidx = pl.Series(idx)

cases = [
    ("a + b", lambda: pdf["a"] + pdf["b"], lambda: ldf["a"] + ldf["b"]),
    ("a * 2.5", lambda: pdf["a"] * 2.5, lambda: ldf["a"] * 2.5),
    ("a < b", lambda: pdf["a"] < pdf["b"], lambda: ldf["a"] < ldf["b"]),
    ("sum", lambda: pdf["a"].sum(), lambda: ldf["a"].sum()),
    ("mean", lambda: pdf["a"].mean(), lambda: ldf["a"].mean()),
    ("max", lambda: pdf["a"].max(), lambda: ldf["a"].max()),
    ("df[a > 0.5]", lambda: pdf[pdf["a"] > 0.5], lambda: ldf.filter(pl.col("a") > 0.5)),
    ("take rows", lambda: pdf.iloc[idx], lambda: ldf[lidx]),
    ("sort float", lambda: pdf["a"].sort_values(), lambda: ldf["a"].sort()),
    ("sort frame", lambda: pdf.sort_values("i"), lambda: ldf.sort("i")),
    ("sort 2 keys", lambda: pdf.sort_values(["few", "a"]), lambda: ldf.sort(["few", "a"])),
    ("groupby few", lambda: pdf.groupby("few")["a"].sum(), lambda: ldf.group_by("few").agg(pl.col("a").sum()).sort("few")),
    (
        "groupby many",
        lambda: pdf.groupby("many")[["a", "b"]].mean(),
        lambda: ldf.group_by("many").agg(pl.col("a", "b").mean()).sort("many"),
    ),
    (
        "groupby sparse",
        lambda: pdf.groupby("sparse")["a"].max(),
        lambda: ldf.group_by("sparse").agg(pl.col("a").max()).sort("sparse"),
    ),
    ("value_counts", lambda: pdf["many"].value_counts(), lambda: ldf["many"].value_counts(sort=True)),
    (
        "merge inner",
        lambda: pdf.merge(pdim, on="many"),
        lambda: ldf.join(ldim, on="many", how="inner", maintain_order="left"),
    ),
    (
        "merge left",
        lambda: pdf.merge(psparse, on="sparse", how="left"),
        lambda: ldf.join(lsparse, on="sparse", how="left", maintain_order="left"),
    ),
    (
        "merge outer",
        lambda: sdf[["k", "a"]].merge(kdim, on="k", how="outer"),
        lambda: lsdf.select("k", "a").join(lkdim, on="k", how="full", coalesce=True).sort("k", maintain_order=True),
    ),
    (
        "str groupby few",
        lambda: sdf.groupby("name")["a"].sum(),
        lambda: lsdf.group_by("name").agg(pl.col("a").sum()).sort("name"),
    ),
    (
        "str groupby many",
        lambda: sdf.groupby("user")["a"].sum(),
        lambda: lsdf.group_by("user").agg(pl.col("a").sum()).sort("user"),
    ),
    (
        "str merge",
        lambda: sdf[["user", "a"]].merge(sdim, on="user"),
        lambda: lsdf.select("user", "a").join(lsdim, on="user", how="inner", maintain_order="left"),
    ),
    ("str sort", lambda: sdf[["user", "a"]].sort_values("user"), lambda: lsdf.select("user", "a").sort("user")),
    ("str counts", lambda: sdf["name"].value_counts(), lambda: lsdf["name"].value_counts(sort=True)),
    ("str unique", lambda: sdf["user"].unique(), lambda: lsdf["user"].unique(maintain_order=True)),
    ("str ==", lambda: sdf["name"] == "name_5", lambda: lsdf["name"] == "name_5"),
    ("str.len", lambda: sdf["name"].str.len(), lambda: lsdf["name"].str.len_chars()),
    ("str.upper", lambda: sdf["name"].str.upper(), lambda: lsdf["name"].str.to_uppercase()),
    (
        "str.contains",
        lambda: sdf["user"].str.contains("99", regex=False),
        lambda: lsdf["user"].str.contains("99", literal=True),
    ),
    (
        "groupby median",
        lambda: sdf.groupby("k")["a"].median(),
        lambda: lsdf.group_by("k").agg(pl.col("a").median()).sort("k"),
    ),
    ("groupby rank", lambda: sdf.groupby("k")["a"].rank(), lambda: lsdf.select(pl.col("a").rank().over("k"))),
    ("rank", lambda: pdf["a"].rank(), lambda: ldf["a"].rank()),
    ("median", lambda: pdf["a"].median(), lambda: ldf["a"].median()),
    ("std", lambda: pdf["a"].std(), lambda: ldf["a"].std()),
    ("corr", lambda: pdf[["a", "b"]].corr(), lambda: ldf.select(pl.corr("a", "b"))),
    ("isin", lambda: sdf["k"].isin([1, 5, 9]), lambda: lsdf["k"].is_in([1, 5, 9])),
    ("rolling mean", lambda: pdf["a"].rolling(20).mean(), lambda: ldf["a"].rolling_mean(20)),
    ("rolling max", lambda: pdf["a"].rolling(20).max(), lambda: ldf["a"].rolling_max(20)),
    ("dt.year", lambda: sdf["t"].dt.year, lambda: lsdf["t"].dt.year()),
    ("csv numbers", lambda: pd.read_csv(csv_numbers), lambda: pl.read_csv(csv_numbers)),
    ("csv strings", lambda: pd.read_csv(csv_strings), lambda: pl.read_csv(csv_strings)),
]


def timed(fn):
    t0 = time.perf_counter()
    fn()
    # Short ops get more rounds (up to 41), the same for every engine: a
    # median of 7 sub-millisecond runs is mostly noise.
    count = max(ROUNDS, min(41, int(0.02 / max(time.perf_counter() - t0, 1e-6))))
    rounds = []
    for _ in range(count):
        t0 = time.perf_counter()
        result = fn()
        rounds.append((time.perf_counter() - t0) * 1e3)
        del result
    return statistics.median(rounds)


print(f"N={N:,}   median of {ROUNDS}+ rounds   pandas {pd.__version__}   polars {pl.__version__}")
print(f"{'op':17} {'accelerated':>12} {'pandas':>11} {'polars':>11} {'vs pandas':>10} {'vs polars':>10}")
ratios = []
for name, pandas_fn, polars_fn in cases:
    stock = timed(pandas_fn)
    tp.install(strict=True)
    fast = timed(pandas_fn)
    tp.uninstall()
    other = timed(polars_fn)
    ratios.append((stock / fast, other / fast))
    print(f"{name:17} {fast:9.2f} ms {stock:8.2f} ms {other:8.2f} ms {stock / fast:9.2f}x {other / fast:9.2f}x")
mean = [math.exp(statistics.fmean(math.log(r[side]) for r in ratios)) for side in (0, 1)]
print(f"{'geometric mean':17} {'':38} {mean[0]:9.2f}x {mean[1]:9.2f}x")
