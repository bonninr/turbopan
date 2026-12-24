"""Packed copies and pending conditions: the same results as pandas, and no
write to a column may go unnoticed, whoever makes it."""
import gc
import pickle
import sys

import numpy as np
import pandas as pd

import turbopan.pandas as tp
from turbopan import fast_numbers, packs

N = 200_000
FAILED = []


def frame(seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "a": r.random(N),
            "b": r.random(N),
            "price": r.integers(0, 10_000, N) / 100,
            "few": r.integers(0, 100, N),
            "many": r.integers(0, N // 4, N),
            "big": r.integers(-(2**62), 2**62, N),
            "level": r.integers(0, 5, N) * 0.5,
        }
    )
    d.loc[r.random(N) < 0.05, "b"] = np.nan
    d.loc[[0, 77_777, N - 1], "few"] = [2**60, -(2**60), 5_000_000]  # outliers
    return d


def signature(x):
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return type(x).__name__, str(x.dtypes), np.asarray(x.index).tobytes(), x.to_numpy(copy=True).tobytes()
    return type(x).__name__, repr(x)


def check(name, got, expected):
    if signature(got) != signature(expected):
        FAILED.append(name)
        print("BAD", name, repr(got)[:200], repr(expected)[:200], flush=True)


QUERIES = {
    "sum": lambda d: d[d["a"] > 0.5]["b"].max(),
    "price": lambda d: d[d["price"] <= 49.99]["price"].min(),
    "few": lambda d: d[d["few"] == 7]["few"].sum(),
    "few_ne": lambda d: d[d["few"] != 7]["big"].max(),
    "float_bound": lambda d: d[d["few"] >= 7.5]["few"].min(),
    "nan": lambda d: d[d["b"] != 0.5]["many"].sum(),
    "nan_bound": lambda d: d[d["b"] != float("nan")]["many"].sum(),
    "not": lambda d: d[~(d["b"] > 0.3)]["many"].sum(),
    "and_or": lambda d: d[((d["a"] > 0.2) & (d["b"] < 0.8)) | ~(d["few"] < 50)]["many"].sum(),
    "twice": lambda d: d[d["a"] > 0.2][lambda x: x["b"] < 0.8].groupby("few")["many"].max(),
    "count": lambda d: (d["a"] > 0.25).sum(),
    "share": lambda d: (d["a"] > 0.25).mean(),
    "filtered_count": lambda d: (lambda x: (x["b"] > 0.5).sum())(d[d["a"] > 0.4]),
    "flags": lambda d: (lambda x: x["b"] > 0.5)(d[d["a"] > 0.4]),
    "index": lambda d: d[d["a"] > 0.4][lambda x: x["b"] > 0.5],
    "all": lambda d: d[d["a"] >= 0],
    "none": lambda d: d[d["a"] > 2],
    "test": lambda d: d[d["a"] * d["price"] > 20]["few"].max(),
    "first": lambda d: d.sort_values("b").groupby("level2")["a"].first(),
    "last": lambda d: d.sort_values("b", ascending=False).groupby("level2")["b"].last(),
    "filtered_first": lambda d: d[d["a"] > 0.3].sort_values("price").groupby("level2")[["b", "many"]].first(),
    "plain_first": lambda d: d[d["a"] > 0.3].groupby("level2")[["b", "many"]].first(),
    "head": lambda d: d.sort_values("price").head(50),
    "tail_head": lambda d: d.sort_values("few", ascending=False).head(50),
    "filtered_head": lambda d: d[d["a"] > 0.3].sort_values("b").head(50),
}


def with_keys(d):
    return d.assign(level2=(d["level"] * 2).astype("int64"))


def repeated():
    """The first use, the use that packs, and those that read packed copies."""
    d = with_keys(frame())
    for name, f in QUERIES.items():
        tp.install(fast=False)
        expected = f(d)
        tp.install(fast=True)
        for k in range(4):
            check(f"{name} {k}", f(d), expected)


def query(d):
    return [d[d["a"] > 0.5]["price"].max(), d[d["few"] < 50]["many"].sum(), d[d["price"] > 50]["few"].min()]


def packed():
    d = frame()
    for _ in range(3):
        query(d)
    assert packs.any_made() or not packs.ENABLED
    return d


WRITES = {
    "loc": lambda d: d.loc.__setitem__((slice(10, N // 2), "price"), 200.0),
    "iloc": lambda d: d.iloc.__setitem__((slice(0, N // 2), 0), 0.0),
    "at": lambda d: d.at.__setitem__((5, "price"), 1e6),
    "iat": lambda d: d.iat.__setitem__((5, 2), 1e6),
    "column": lambda d: d.__setitem__("price", d["price"] * 2),
    "inplace": lambda d: d.__setitem__("few", d["few"].__iadd__(3)),
    "fillna": lambda d: d.fillna(9.0, inplace=True),
    "replace": lambda d: d.replace({"price": {0.0: 1e6}}, inplace=True),
    "mask": lambda d: d.mask(d["a"] > 0.5, 0, inplace=True),
    "update": lambda d: d.update(pd.DataFrame({"price": [1e6, 2e6]})),
    "clip": lambda d: d.clip(0, 1, inplace=True),
}


def writable(x):
    x.flags.writeable = True
    return x


HANDED_OUT = {
    "values": lambda s: writable(s.values),
    "array": lambda s: s.array,
    "asarray": lambda s: writable(np.asarray(s)),
    "to_numpy": lambda s: writable(s.to_numpy()),
}


def written():
    for name, write in WRITES.items():
        d = packed()
        lazy = d[d["a"] > 0.4]
        flags = d["a"] > 0.6
        e = d.copy()
        write(d)
        tp.install(fast=False)
        plain = frame()
        old = plain[plain["a"] > 0.4], plain["a"] > 0.6
        write(plain)
        expected = query(plain)
        tp.install(fast=True)
        for k in range(3):
            for j, (x, y) in enumerate(zip(query(d), expected)):
                check(f"written {name} {k} {j}", x, y)
        check(f"kept {name}", lazy, old[0])
        check(f"flags {name}", flags, old[1])
        check(f"copy {name}", e, frame())


def handed_out():
    for name, get in HANDED_OUT.items():
        d = packed()
        s = d["price"]
        lazy, flags, double = d[d["price"] > 20], d["price"] > 60, d["price"] * 2
        array = get(s)
        for k in range(3):  # the array is written to between uses
            array[: N // 2] = 1000.0 + k
            now = s.to_numpy(copy=True)
            check(f"handed {name} {k}", s.max(), now.max())
            check(f"handed filter {name} {k}", d[d["price"] > 500]["price"].min(), pd.Series(d["price"].to_numpy()).loc[lambda x: x > 500].min())
        tp.install(fast=False)
        p = frame()
        expected = p[p["price"] > 20], p["price"] > 60, p["price"] * 2
        tp.install(fast=True)
        for x, y in zip((lazy, flags, double), expected):
            check(f"pending {name}", x, y)


def own_array():
    """A Series on memory of the program is never put off."""
    memory = np.random.default_rng(1).random(N)
    s = pd.Series(memory, copy=False)
    for k in range(4):
        flags, sums = s > 0.5, s * 2 + 1
        now = memory.copy()
        memory[:] = np.random.default_rng(k).random(N)
        check(f"own flags {k}", flags, pd.Series(now > 0.5))
        check(f"own sums {k}", sums, pd.Series(now * 2 + 1))


def unpickled():
    d = pickle.loads(pickle.dumps(frame()))
    tp.install(fast=False)
    expected = query(d)
    tp.install(fast=True)
    for k in range(3):
        for x, y in zip(query(d), expected):
            check(f"unpickled {k}", x, y)


def freed():
    """The copies go with the columns."""
    gc.collect()
    before = len(packs._memories)
    d = packed()
    del d
    gc.collect()
    if len(packs._memories) > before:
        FAILED.append("freed")
        print("BAD freed", before, len(packs._memories))


def used():
    """The benchmarked forms do get packed copies, and stay pending."""
    d = packed()
    assert isinstance((d["a"] > 0.5)._mgr, fast_numbers.LazySingleManager)
    if packs.ENABLED:
        kinds = {k for m in packs._memories.values() for c in m.columns.values() for k, v in c.made.items() if v is not None}
        assert kinds == {"codes", "narrow"}, kinds


def side(seed=3, keys=N // 4, rows=N // 5):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"many": r.permutation(keys)[:rows], "v": r.random(rows), "w": r.integers(0, 50, rows), "a": 1, "s": "x"})


MERGES = {
    "inner": lambda d, e: d.merge(e, on="many"),
    "left": lambda d, e: d.merge(e, on="many", how="left"),
    "key only": lambda d, e: d.merge(e[["many"]], on="many"),
    "groupby": lambda d, e: d.merge(e, on="many").groupby("w")["b"].max(),
    "groupby int": lambda d, e: d.merge(e, on="many", how="left").groupby("few")["w"].max(),
    "left dtypes": lambda d, e: d.merge(e, on="many", how="left").dtypes.astype(str).tolist(),
    "sum of ints": lambda d, e: d.merge(e, on="many", how="left")["w"].max(),
    "overlap": lambda d, e: d.merge(e, on="many")["a_y"].sum(),
    "suffixes": lambda d, e: d.merge(e, on=["many"], suffixes=("", "_r"))["a_r"].sum(),
    "filter before": lambda d, e: d[d["a"] > 0.5].merge(e, on="many", how="left").groupby("few")["v"].max(),
    "filter after": lambda d, e: d.merge(e, on="many")[lambda x: x["w"] > 25].groupby("w")["big"].max(),
    "filter left after": lambda d, e: d.merge(e, on="many", how="left")[lambda x: x["v"] > 0.5],
    "missing after": lambda d, e: d.merge(e, on="many", how="left")[lambda x: x["v"] != 0.5]["w"].min(),
    "flags": lambda d, e: d.merge(e, on="many", how="left")["w"] > 10,
    "twice": lambda d, e: d.merge(e, on="many").merge(e[["w"]].drop_duplicates().rename(columns={"w": "many"}), on="many"),
    "by joined": lambda d, e: d.merge(e, on="many").merge(
        pd.DataFrame({"w": np.arange(50), "z": np.arange(50) * 0.5}), on="w").groupby("w")["z"].max(),
    "sorted": lambda d, e: d.merge(e, on="many").sort_values("v").head(20),
    "new column": lambda d, e: d.merge(e, on="many", how="left").assign(q=lambda x: x["a_x"] * x["v"])["q"].max(),
    "count": lambda d, e: len(d.merge(e, on="many")),
    "index": lambda d, e: d.set_index("few").merge(e, on="many", how="left").index,
}


def merged():
    sides = {
        "part": side(),
        "all": side(rows=N // 4),
        "twice": pd.concat([side(), side().iloc[:9]], ignore_index=True),
        "wide": side().assign(many=lambda x: x["many"] * 10**12),
        "tiny": side(rows=30),
    }
    d = frame()
    for kind, e in sides.items():
        for name, f in MERGES.items():
            tp.install(fast=False)
            expected = f(d, e)
            tp.install(fast=True)
            for k in range(2):
                found = f(d, e)
                if isinstance(expected, pd.DataFrame):
                    pd.testing.assert_frame_equal(found, expected, check_exact=True)
                elif isinstance(expected, pd.Index):
                    pd.testing.assert_index_equal(found, expected, exact=True)
                else:
                    check(f"merge {kind} {name} {k}", found, expected)
    e = side()
    x, y = d.merge(e, on="many", how="left"), d.merge(e, on="many")
    assert not packs.ENABLED or type(x._mgr) is type(y._mgr) is fast_numbers.LazyBlockManager
    if packs.ENABLED:  # the scans did read copies in the order of the keys
        x.groupby("few")["v"].max()
        assert any("by_key" in c.made for m in packs._memories.values() for c in m.columns.values())
    d.loc[:, "a"] = 0.0
    d["many"] = 1
    e.loc[:, "v"] = 7.0
    e["v"].to_numpy()
    tp.install(fast=False)
    p, q = frame(), side()
    expected = p.merge(q, on="many", how="left"), p.merge(q, on="many")
    tp.install(fast=True)
    pd.testing.assert_frame_equal(x, expected[0], check_exact=True)
    pd.testing.assert_frame_equal(y, expected[1], check_exact=True)


def merged_and_written():
    """Copies in the order of the keys see writes to the values and to the keys,
    and do not outlast the lookup they belong to."""
    asks = {
        "values": lambda d, e: d.merge(e, on="many").groupby("w")["v"].max(),
        "left": lambda d, e: d.merge(e, on="many", how="left").groupby("few")["v"].min(),
        "filter": lambda d, e: d[d["a"] > 0.5].merge(e, on="many")["w"].max(),
    }
    writes = {
        "value": lambda e: e.loc.__setitem__((slice(0, 5000), "v"), 7.0),
        "group": lambda e: e.loc.__setitem__((slice(0, 5000), "w"), 99),
        "key": lambda e: e.loc.__setitem__((slice(0, 8), "many"), np.arange(9) + N),
        "column": lambda e: e.__setitem__("v", e["v"] * 3),
        "at": lambda e: e.at.__setitem__((5, "v"), 1e6),
        "array": lambda e: writable(e["v"].to_numpy()).__setitem__(slice(0, 5000), 8.0),
    }
    d = frame()
    for name, write in writes.items():
        e, f = side(), side()
        for k in range(3):
            for how, ask in asks.items():
                found = ask(d, e)
                tp.install(fast=False)
                expected = ask(d, f)
                tp.install(fast=True)
                check(f"merged and written {name} {how} {k}", found, expected)
            write(e)
            tp.install(fast=False)
            write(f)
            tp.install(fast=True)
    # The same values under two sets of keys, by turns.
    e = side()
    e["other"] = e["many"].to_numpy()[::-1].copy()
    f = e.copy(deep=True)
    for k in range(4):
        for key in ("many", "other"):
            ask = lambda e, key=key: d.merge(e[[key, "v", "w"]].rename(columns={key: "many"}), on="many").groupby("w")["v"].max()  # noqa: E731
            found = ask(e)
            tp.install(fast=False)
            expected = ask(f)
            tp.install(fast=True)
            check(f"two keys {key} {k}", found, expected)


def dates():
    """Frames that share a date column still wait."""
    d = frame().assign(t=pd.date_range("2020", periods=N, freq="s"))
    e = d.set_index("many")
    for x in (d, e):
        lazy = x[x["a"] > 0.4]
        assert type(lazy._mgr) is fast_numbers.LazyBlockManager
        check("dates", lazy["t"], x["t"][(x["a"] > 0.4).to_numpy()])
    held = d["t"].array
    assert type(d[d["a"] > 0.4]._mgr) is not fast_numbers.LazyBlockManager
    del held


def small_frame():
    d = frame()
    d["g"] = d["big"] % 37
    return d


def selective():
    """Filters that keep few rows: made at once, and no hold on the source."""
    d, p = small_frame(), small_frame()
    for share in (0.04, 0.01, 0.0005, 0.0):
        for _ in range(3):
            f = lambda x, s=share: x[x["a"] < s]
            got = f(d)
            assert type(got._mgr) is not fast_numbers.LazyBlockManager
            check(f"selective {share}", got, f(p))
            check(f"selective group {share}", f(d).groupby("g")["many"].max(), f(p).groupby("g")["many"].max())
    got = d[d["a"] < 0.01]
    d.loc[:, "price"] = -1.0
    check("selective, source written", got, p[p["a"] < 0.01])
    named = small_frame().set_index("many")
    check("selective, named index", named[named["a"] < 0.01], p.set_index("many")[lambda x: x["a"] < 0.01])


def grouped():
    """Groups of a whole frame, changed between groupby() and the result."""
    changes = {
        "nothing": lambda d: None,
        "loc": lambda d: d.loc.__setitem__((slice(0, 99), "many"), -7),
        "loc key": lambda d: d.loc.__setitem__((slice(0, 99), "g"), 3),
        "column": lambda d: d.__setitem__("many", d["price"] * 2),
        "key": lambda d: d.__setitem__("g", np.arange(N) % 5),
        "new column": lambda d: d.__setitem__("new", 1.5),
        "deleted": lambda d: d.__delitem__("b"),
    }
    for how in ("sum", "max", "min", "first", "last", "mean", "std", "size", "count"):
        for select in ("many", ["many", "big"], ["price"] if how in ("max", "min") else ["many"]):
            for name, change in changes.items():
                found = []
                for d in (small_frame(), small_frame()):
                    first = not found
                    if first:
                        for _ in range(2):
                            d.groupby("g")[select].max()
                    else:
                        tp.uninstall()
                    try:
                        g = d.groupby("g")
                        change(d)
                        x = getattr(g[select], how)()
                        found.append(x)
                    finally:
                        if not first:
                            tp.install(strict=True, fast=True)
                if how in ("mean", "std") or (how, name) == ("sum", "column"):  # sums in another order differ in the last bits
                    got, want = found
                    assert np.allclose(got.to_numpy(), want.to_numpy(), rtol=1e-14, atol=0), (how, select, name)
                    found = [got * 0, want * 0]  # the rest of it
                check(f"grouped {how} {select} {name}", *found)
    d, p = small_frame(), small_frame()
    d.columns.name = p.columns.name = "names"
    check("grouped, named columns", d.groupby("g")[["many", "big"]].max(), p.groupby("g")[["many", "big"]].max())


def uninstalled():
    d = packed()
    lazy = d[d["a"] > 0.4]["price"]
    tp.uninstall()
    d.loc[:, "price"] = 0.0
    p = frame()
    check("uninstalled", lazy, p[p["a"] > 0.4]["price"])
    assert not packs.any_made()
    tp.install(strict=True, fast=True)


if __name__ == "__main__":
    tp.install(strict=True, fast=True)
    for test in (repeated, written, handed_out, own_array, unpickled, freed, used, merged, merged_and_written, dates, selective, grouped, uninstalled):
        try:
            test()
        except Exception as e:  # noqa: BLE001 - go on with the others
            import traceback

            FAILED.append(test.__name__)
            traceback.print_exc()
    print(f"{len(FAILED)} bad")
    sys.exit(bool(FAILED))
