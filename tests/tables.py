"""Made-up tables with a column of every kind, for the parity tests."""
import numpy as np
import pandas as pd


def table(n, seed):
    r = np.random.default_rng(seed)
    f = r.normal(30, 14, n)
    result = pd.DataFrame({
        "id": np.arange(n),
        "f": f,
        "fn": np.where(r.random(n) < 0.2, np.nan, f.round(1)),
        "small": r.integers(1, 4, n),
        "neg": r.integers(-3, 3, n),
        "text": r.choice(["Mr", "Mrs", "Miss", "Dr"], n, p=[0.6, 0.2, 0.15, 0.05]),
        "sex": r.choice(["male", "female"], n),
        "gaps": pd.Series(r.choice(["S", "C", None], n), dtype="str"),
        "flag": r.random(n) < 0.3,
        "few": r.choice([0.5, 1.0, np.nan, 2.5], n),
        "zeros": r.choice([0.0, -0.0, 1.0, -1.0], n),
        "wide": f * 10.0 ** r.integers(-20, 20, n),
        "none": np.full(n, np.nan),
        "inf": np.where(r.random(n) < 0.05, np.inf, f),
        "big": r.integers(-(2**62), 2**62, n),
        "gone": np.where(r.random(n) < 0.7, np.nan, r.integers(0, 3, n)),
        "names": pd.Series([f"n{k}" for k in r.integers(0, max(1, n // 3), n)], dtype="str"),
    })
    result["cat"] = result["text"].astype("category")
    result["band"] = pd.cut(result["f"], [0, 20, 30, 60, 90], labels=["a", "b", "c", "d"])
    result["when"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(r.integers(0, 9999, n), unit="h")
    result["obj"] = result["text"].astype(object)
    result["i32"] = result["small"].astype("int32")
    result["f32"] = result["f"].astype("float32")
    result["Int"] = result["small"].astype("Int64")
    return result
