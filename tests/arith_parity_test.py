"""Arithmetic, comparisons and logic of columns and frames of many sizes and
kinds, each with and without acceleration (parity.py)."""
import operator
import sys

import numpy as np
import pandas as pd

from parity import APPROX, EXACT, attempts, case, main
from tables import table

OPS = ["add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "eq", "ne", "lt", "le", "gt", "ge", "and_", "or_", "xor"]
SCALARS = [2, 0, -1, 2.5, 0.0, np.nan, np.inf, None, True, 2**60, 2**70, np.float64(1.5), np.int64(3), np.float32(0.1), np.int8(3), np.bool_(True), "Mr", "3", 1j, pd.NA, pd.NaT, pd.Timestamp("2020-02-01"), np.datetime64("2020-02-01"), pd.Timedelta("1D"), np.array(2.0), [1], (1, 2), np.arange(3)]
COLUMNS = ["id", "f", "fn", "small", "zeros", "text", "gaps", "flag", "when", "cat", "obj", "i32", "Int", "big"]
inputs = []


def both(op, a, b):
    return op(a, b), op(b, a)


def related(x):
    """What tells whether a result shares its labels with where it came from."""
    y = x + 1
    y.index.name = "changed"
    return x.index.name, y


for n in (0, 1, 3, 10, 891, 60_000):
    t = table(n, 300 + n)
    inputs.append(t)
    columns = COLUMNS if n < 50_000 else ["id", "f", "fn", "when", "flag"]
    odd = t.set_axis(np.random.default_rng(n).permutation(n) + 0.5)
    for name in OPS:
        op = getattr(operator, name)
        # a power of 2**60 of a Python integer would fill the memory
        scalars = [x for x in (SCALARS if n < 50_000 else SCALARS[:9]) if name != "pow" or type(x) is not int or x < 100]
        calls = []
        for column in columns:
            for k, x in enumerate(scalars):
                calls.append((f"{column} {name} {k}", lambda t=t, op=op, column=column, x=x: both(op, t[column], x)))
        case(f"numbers {name} {n}", lambda calls=calls: attempts(calls))
        calls = []
        for a in columns:
            for b in columns:
                calls.append((f"{a} {name} {b}", lambda t=t, op=op, a=a, b=b: op(t[a], t[b])))
        calls.append(("other rows", lambda t=t, odd=odd, op=op: op(t["f"], odd["f"])))
        calls.append(("same rows", lambda t=t, op=op: op(t["f"], t["fn"].set_axis(np.arange(len(t))))))
        calls.append(("less rows", lambda t=t, op=op: op(t["f"], t["fn"][:2])))
        calls.append(("array", lambda t=t, op=op: op(t["f"], t["fn"].to_numpy())))
        calls.append(("index", lambda t=t, op=op: op(t["f"], pd.Index(t["fn"]))))
        calls.append(("logic", lambda t=t, op=op: op(t["f"] > 20, t["fn"] < 40)))
        calls.append(("logic other rows", lambda t=t, odd=odd, op=op: op(t["f"] > 20, odd["fn"] < 40)))
        calls.append(("logic rows named anew", lambda t=t, odd=odd, op=op: op(t[t["id"] > 2]["f"] > 20, odd[t["id"].to_numpy() > 2]["fn"] < 40)))
        calls.append(("logic of one filter", lambda t=t, op=op: op(*(lambda x: (x["f"] > 20, x.set_axis(np.arange(len(x)) * 2)["fn"] < 40))(t[t["id"] > 2]))))
        calls.append(("logic missing", lambda t=t, op=op: op(t["f"] > 20, t["fn"])))
        for x in ("f", 1, 1.0, None, ("a", 1), np.nan, pd.NA, pd.Timestamp("2020")):
            calls.append((f"name {x}", lambda t=t, op=op, x=x: op(t["f"].rename(x), t["fn"].rename(x))))
            calls.append((f"name {x} other", lambda t=t, op=op, x=x: op(t["f"].rename(x), t["fn"])))
        case(f"columns {name} {n}", lambda calls=calls: attempts(calls))
        frames = {"numbers": t[["f", "fn", "id", "small"]], "floats": t[["f", "fn"]], "mixed": t[["f", "text", "id"]], "flags": t[["f"]] > 20, "crossed": t[["id", "f", "small", "fn"]], "none": t[[]]}
        if n > 50_000:  # texts repeated, or one after the other, would fill the memory
            del frames["mixed"]
        calls = []
        for key, x in frames.items():
            for k, s in enumerate(scalars):
                calls.append((f"{key} {name} {k}", lambda x=x, op=op, s=s: both(op, x, s)))
            for other, y in frames.items():
                calls.append((f"{key} {name} {other}", lambda x=x, y=y, op=op: op(x, y)))
            calls.append((f"{key} {name} means", lambda x=x, op=op: both(op, x, x.mean())))
            calls.append((f"{key} {name} counts", lambda x=x, op=op: op(x, x.count())))
            if n < 1000:  # a column for each row
                calls.append((f"{key} {name} column", lambda x=x, op=op: op(x, x[x.columns[0]])))
            calls.append((f"{key} {name} less", lambda x=x, op=op: op(x, x.mean()[:1])))
            calls.append((f"{key} {name} other order", lambda x=x, op=op: op(x, x[x.columns[::-1]])))
            calls.append((f"{key} {name} other rows", lambda x=x, op=op: op(x, x[::-1])))
            calls.append((f"{key} {name} doubled", lambda x=x, op=op: op(x.set_axis(["a"] * x.shape[1], axis=1), x.set_axis(["a"] * x.shape[1], axis=1))))
            calls.append((f"{key} {name} array", lambda x=x, op=op: op(x, np.ones(x.shape))))
            calls.append((f"{key} {name} consolidated", lambda x=x, op=op: op(x, x.copy())))
        case(f"frames {name} {n}", lambda calls=calls: attempts(calls))
    calls = []
    for key, x in {**frames, **{column: t[column] for column in columns}, "one row": t[["f"]][:1]}.items():
        for how in ("cumsum", "cumprod", "cummax", "cummin"):
            calls.append((f"{key} {how}", lambda x=x, how=how: getattr(x, how)()))
            calls.append((f"{key} {how} keep", lambda x=x, how=how: getattr(x, how)(skipna=False)))
        for p in (1, -1, 3, -5, 0, n, -n, n + 3, 2.0, np.int64(1), [1, 2], None):
            calls.append((f"{key} shift {p}", lambda x=x, p=p: x.shift(p)))
        calls.append((f"{key} shift fill", lambda x=x: x.shift(1, fill_value=0)))
        calls.append((f"{key} shift across", lambda x=x: x.shift(1, axis=1)))
        calls.append((f"{key} shift by name", lambda x=x: x.shift(periods=2, axis="index")))
        calls.append((f"{key} shift hours", lambda x=x: x.set_axis(pd.date_range("2020", periods=len(x), freq="h")).shift(2, freq="h")))
        calls.append((f"{key} change", lambda x=x: x.pct_change()))
        calls.append((f"{key} change 2", lambda x=x: x.pct_change(2)))
        calls.append((f"{key} diff", lambda x=x: x.diff()))
    for k in range(0, len(calls), 150):
        case(f"moves {n} from {k}", lambda calls=calls[k : k + 150]: attempts(calls))
    calls = [("labels shift", lambda t=t: columns_apart(t[["f", "fn"]].copy(), lambda x: x.shift())), ("labels", lambda t=t: related(t["f"].copy())), ("labels frame", lambda t=t: related(t[["f", "id"]].copy()))]
    calls.append(("attrs", lambda t=t: (with_attrs(t["f"]) + 1).attrs))
    calls.append(("attrs other", lambda t=t: (t["f"] + with_attrs(t["f"])).attrs))
    calls.append(("attrs frame", lambda t=t: (with_attrs(t[["f"]]) * 2).attrs))
    calls.append(("flags", lambda t=t: (t["f"].set_flags(allows_duplicate_labels=False) + 1).flags.allows_duplicate_labels))
    calls.append(("in place", lambda t=t: in_place(t)))
    case(f"scale {n}", lambda t=t: (t[["f", "fn"]] - t[["f", "fn"]].mean()) / t[["f", "fn"]].std(), exact=EXACT if n < 50_000 else APPROX)
    calls.append(("labels of a frame and a row", lambda t=t: columns_apart(t[["f", "fn"]].copy())))
    calls.append(("numbered", lambda t=t: t[["f", "id"]].set_axis([0, 1], axis=1) + t[["f", "id"]].set_axis([0, 1], axis=1).sum()))
    calls.append(("float32", lambda t=t: t[["f"]].astype("float32") + t[["f"]].astype("float32").sum()))
    case(f"other {n}", lambda calls=calls: attempts(calls))


def with_attrs(x):
    x = x.copy()
    x.attrs["from"] = "test"
    return x


def in_place(t):
    x = t["f"].copy()
    y = x
    x += 1
    x *= t["fn"]
    z = t[["f", "id"]].copy()
    z /= 2
    return x, y is x, z


def columns_apart(x, f=lambda x: x - x.mean()):
    y = f(x)
    y.columns.name = "changed"
    return x.columns.name, y


t = table(891, 5)
case("column", lambda: t["f"] * 2, "arithmetic")
case("two columns", lambda: t["f"] / t["id"], "arithmetic")
case("frame", lambda: t[["f", "id"]] - 1, "arithmetic")
case("frame and row", lambda: t[["f", "id"]] - t[["f", "id"]].mean(), "arithmetic")
case("shift", lambda: t[["f", "id"]].shift(2), "shift_small")
case("cumsum", lambda: t[["f", "id"]].cumsum(), "accumulate_small")
case("compare", lambda: t["f"] > 3, "compare")
case("compare text", lambda: t["text"] == "Mr", "compare")
case("compare frame", lambda: t[["f", "id"]] >= t[["f", "id"]], "compare")
case("logic", lambda: (t["f"] > 3) & (t["id"] < 100), "logic", "compare")

if __name__ == "__main__":
    sys.exit(main(*inputs))
