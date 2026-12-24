#!/usr/bin/env python3
"""Chains of operations: the same pandas code accelerated in standard and in
fast mode, and the equivalent polars code: eager, lazy, and lazy on the streaming
engine. The comparison is with the fastest of the three, chain by chain.

Usage: bench_chains.py [rows] [rounds]

The engines take turns in every round, so that other load on the machine
touches all of them alike. "first" is the first use of the columns in fast mode,
"repeated" the third one, which finds packed copies of them (packs.py). The last
two columns compare both with the fastest polars.
"""
import math
import statistics
import sys
import time

import numpy as np
import pandas as pd
import polars as pl

import turbopan.pandas as tp

try:
    from turbopan import packs
except ImportError:  # an older build, to compare with

    class packs:
        clear = staticmethod(lambda: None)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 7

rng = np.random.default_rng(0)
keys = N // 4
pdf = pd.DataFrame(
    {
        "a": rng.random(N),
        "b": rng.random(N),
        "i": rng.integers(0, 2**60, N),
        "few": rng.integers(0, 100, N),
        "many": rng.integers(0, keys, N),
        "name": np.array([f"name_{i}" for i in range(1000)], dtype=object)[rng.integers(0, 1000, N)],
    }
)
pdim = pd.DataFrame({"many": rng.permutation(keys), "v": rng.random(keys), "w": rng.integers(0, 50, keys)})
# Copies: on shared memory, a program could change what pandas put off reading.
ldf = pl.DataFrame({c: pdf[c].to_list() if c == "name" else pdf[c].to_numpy(copy=True) for c in pdf})
ldim = pl.DataFrame({c: pdim[c].to_numpy(copy=True) for c in pdim})
c = pl.col


def add_columns():
    d = pdf[pdf["a"] > 0.2]
    d["r"] = d["a"] * d["b"]
    return d.groupby("few")["r"].sum()


cases = [
    (
        "filter, groupby",
        lambda: pdf[pdf["a"] > 0.5].groupby("few")["b"].sum(),
        lambda d, _: d.filter(c("a") > 0.5).group_by("few").agg(c("b").sum()).sort("few"),
    ),
    (
        "filter, mean",
        lambda: pdf[pdf["a"] > 0.5]["b"].mean(),
        lambda d, _: d.filter(c("a") > 0.5).select(c("b").mean()),
    ),
    (
        "filter twice, groupby",
        lambda: pdf[pdf["a"] > 0.2][lambda d: d["b"] < 0.8].groupby("few")["i"].max(),
        lambda d, _: d.filter(c("a") > 0.2).filter(c("b") < 0.8).group_by("few").agg(c("i").max()).sort("few"),
    ),
    (
        "sort, head",
        lambda: pdf.sort_values("i").head(100),
        lambda d, _: d.sort("i").head(100),
    ),
    (
        "sort, first of group",
        lambda: pdf.sort_values("b").groupby("few")["a"].first(),
        lambda d, _: d.sort("b").group_by("few", maintain_order=True).agg(c("a").first()).sort("few"),
    ),
    (
        "merge, groupby",
        lambda: pdf.merge(pdim, on="many").groupby("w")["a"].sum(),
        lambda d, e: d.join(e, on="many", maintain_order="left").group_by("w").agg(c("a").sum()).sort("w"),
    ),
    (
        "filter, merge, groupby",
        lambda: pdf[pdf["a"] > 0.5].merge(pdim, on="many", how="left").groupby("few")["v"].mean(),
        lambda d, e: d.filter(c("a") > 0.5)
        .join(e, on="many", how="left", maintain_order="left")
        .group_by("few")
        .agg(c("v").mean())
        .sort("few"),
    ),
    (
        "filter, new column, groupby",
        add_columns,
        lambda d, _: d.filter(c("a") > 0.2).with_columns(r=c("a") * c("b")).group_by("few").agg(c("r").sum()).sort("few"),
    ),
    (
        "filter, sort, two columns",
        lambda: pdf[pdf["a"] > 0.5].sort_values("b")[["few", "a"]].sum(),
        lambda d, _: d.filter(c("a") > 0.5).sort("b").select("few", "a").sum(),
    ),
    (
        "a * 2.5 + b, mean",
        lambda: (pdf["a"] * 2.5 + pdf["b"]).mean(),
        lambda d, _: d.select((c("a") * 2.5 + c("b")).mean()),
    ),
    (
        "(a - b) * (a - b), sum",
        lambda: (lambda x: (x * x).sum())(pdf["a"] - pdf["b"]),
        lambda d, _: d.select(((c("a") - c("b")) * (c("a") - c("b"))).sum()),
    ),
    (
        "a * 2.5 + b - 1, column",
        lambda: (pdf["a"] * 2.5 + pdf["b"] - 1)._values,
        lambda d, _: d.select(c("a") * 2.5 + c("b") - 1),
    ),
    (
        "a * b > 0.25, filter, mean",
        lambda: pdf[pdf["a"] * pdf["b"] > 0.25]["a"].mean(),
        lambda d, _: d.filter(c("a") * c("b") > 0.25).select(c("a").mean()),
    ),
    (
        "filter, whole frame",
        lambda: pdf[pdf["a"] > 0.5]._mgr.blocks,
        lambda d, _: d.filter(c("a") > 0.5),
    ),
]


def once(fn):
    t0 = time.perf_counter()
    result = fn()
    elapsed = (time.perf_counter() - t0) * 1e3
    del result
    return elapsed


print(f"N={N:,}   median of {ROUNDS} rounds   pandas {pd.__version__}   polars {pl.__version__}")
print(f"{'chain':28} {'standard':>9} {'first':>9} {'repeated':>9} {'eager':>9} {'lazy':>9} {'stream':>9} {'rep/std':>9} {'first':>8} {'repeated':>8}")
ratios = []
for name, pandas_fn, polars_fn in cases:
    times = [[], [], [], [], [], []]
    for k in range(ROUNDS + 1):
        tp.install(strict=True, fast=False)
        found = [once(pandas_fn)]
        tp.install(fast=True)
        packs.clear()
        fresh = once(pandas_fn)  # without packed copies of the columns
        once(pandas_fn)  # makes them
        found.append(once(pandas_fn))
        found.append(once(lambda: polars_fn(ldf, ldim)))
        found.append(once(lambda: polars_fn(ldf.lazy(), ldim.lazy()).collect()))
        found.append(once(lambda: polars_fn(ldf.lazy(), ldim.lazy()).collect(engine="streaming")))
        found.append(fresh)
        if k:  # the first round warms up
            for t, x in zip(times, found):
                t.append(x)
    std, fast, *others, first = (statistics.median(t) for t in times)
    ratios.append((std / fast, min(others) / first, min(others) / fast))
    print(f"{name:28} {std:9.2f} {first:9.2f} {fast:9.2f}" + "".join(f" {x:9.2f}" for x in others), end="")
    print(f" {ratios[-1][0]:8.2f}x {ratios[-1][1]:7.2f}x {ratios[-1][2]:7.2f}x")
mean = [math.exp(statistics.fmean(math.log(r[k]) for r in ratios)) for k in range(3)]
print(f"{'geometric mean':28} {'':59} {mean[0]:8.2f}x {mean[1]:7.2f}x {mean[2]:7.2f}x")
