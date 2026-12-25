"""Runs the same pandas expressions with and without acceleration.

Results must match exactly (values, dtypes, index, names); only operations
that add floats are compared to a relative tolerance of 1e-9. Each case also
names the kernels it must reach, so a silent fallback fails the test.

An argument "i/n" runs shard i of n (every n-th case, from case i).
"""
import sys
import traceback

import numpy as np
import pandas as pd
import pandas.testing as tm

import turbopan.pandas as tp

EXACT, APPROX = True, False
cases = []


def case(name, fn, *kernels, exact=EXACT):
    cases.append((name, fn, kernels, exact))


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


def main(*inputs):
    """Runs the cases; no kernel may write to the frames in `inputs`."""
    sys.stdout.reconfigure(errors="backslashreplace")
    shard, shards = map(int, sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    assert 0 <= shard < shards, sys.argv
    selected = cases[shard::shards]
    failures = 0
    snapshots = [x.copy(deep=True) for x in inputs]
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
            lines = traceback.format_exc(limit=-1).splitlines()[-14:]
            print("\n".join([f"FAIL {name}", *(line[:300] for line in lines), ""]))
    tp.uninstall()
    for x, snapshot in zip(inputs, snapshots):
        tm.assert_frame_equal(x, snapshot)

    # uninstall leaves no wrapper behind
    from pandas.core import sorting
    from pandas.core.groupby import ops

    assert not tp.installed()
    assert sorting.nargsort.__code__.co_filename.endswith("sorting.py")
    assert pd.core.frame.nargsort is sorting.nargsort
    assert ops.WrappedCythonOp._call_cython_op.__code__.co_filename.endswith("ops.py")

    print(f"shard {shard}/{shards}: {len(selected) - failures}/{len(selected)} cases match, {len(cases)} in all shards")
    return 1 if failures else 0
