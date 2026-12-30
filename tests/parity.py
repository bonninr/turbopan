"""Runs the same pandas expressions with and without acceleration.

Results must match exactly (values, dtypes, index, names); only operations
that add floats are compared to a relative tolerance of 1e-9. Each case also
names the kernels it must reach, so a silent fallback fails the test.

An argument "i/n" runs shard i of n (every n-th case, from case i).
"""
import platform
import re
import sys
import traceback

import numpy as np
import pandas as pd
import pandas.testing as tm

import turbopan.pandas as tp

EXACT, APPROX = True, False
cases = []
# Compilers for ARM round a * b + c once: there the last bits of the variances
# of pandas are others, and calls named after them are compared like sums.
X86 = platform.machine().lower() in ("x86_64", "amd64")
VARIANCES = re.compile(r"\b(std|var|sem|ddof|cov|corr)\b")


def rounded_alike(name):
    if type(name) is not str:
        return True
    if name == "corr of two" and sys.platform == "darwin":  # by numpy, where Apple's BLAS rounds by places in memory
        return False
    return X86 or not VARIANCES.search(name)


def case(name, fn, *kernels, exact=EXACT):
    cases.append((name, fn, kernels, exact))


def check(expected, actual, exact):
    if type(expected) is not type(actual) and str in (type(expected), type(actual)):
        raise AssertionError(f"expected {str(expected)[:200]}, got {str(actual)[:200]}")  # one of them raised
    kw = {"check_exact": True} if exact else {"check_exact": False, "rtol": 1e-9, "atol": 1e-9}
    if isinstance(expected, pd.DataFrame):
        tm.assert_frame_equal(actual, expected, **kw)
    elif isinstance(expected, pd.Series):
        tm.assert_series_equal(actual, expected, **kw)
    elif isinstance(expected, pd.Index):
        tm.assert_index_equal(actual, expected)
    elif isinstance(expected, tuple):
        assert len(expected) == len(actual)
        for k, (e, a) in enumerate(zip(expected, actual)):
            try:
                check(e, a, exact and rounded_alike(e[0] if isinstance(e, tuple) and e else None))
            except AssertionError as err:
                raise AssertionError(f"part {k} ({str(e if isinstance(e, str) else e[0] if isinstance(e, tuple) and e else expected[0])[:80]}): {err}") from None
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
        if expected is None or expected is pd.NaT or expected is pd.NA:
            assert actual is expected
        elif expected != expected:
            assert actual != actual, (expected, actual)
        elif isinstance(expected, pd.Timedelta):
            assert expected.unit == actual.unit and np.isclose(expected.value, actual.value, rtol=1e-9)
        elif exact or not isinstance(expected, (float, complex, np.inexact)):
            assert expected == actual, (expected, actual)
        else:
            assert np.isclose(expected, actual, rtol=1e-9, atol=1e-9), (expected, actual)


def attempts(calls):
    """What each call returns or raises, as ((name, result), ...): many small
    calls for one switch between pandas and the accelerated one."""
    results = []
    for name, fn in calls:
        try:
            results.append((name, fn()))
        except Exception as err:
            results.append((name, f"{type(err).__name__}: {err}"))
    return tuple(results)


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
        for defer in (False, True):  # columns made at once, or when they are read
            tp.uninstall()
            assert tp.install(strict=True, defer=defer)
            tp.reset_stats()
            actual, actual_error = run(fn)
            used = {k for k, v in tp.stats().items() if v["native"]}
            try:
                assert type(expected_error) is type(actual_error), (expected_error, actual_error)
                if expected_error is None:
                    check(expected, actual, exact and rounded_alike(name))
                missing = set() if defer else set(native) - used
                assert not missing, f"not accelerated: {sorted(missing)}, used {sorted(used)}"
            except Exception:
                failures += 1
                lines = traceback.format_exc(limit=-1).splitlines()[-14:]
                print("\n".join([f"FAIL {name}{' (deferred)' if defer else ''}", *(line[:300] for line in lines), ""]))
                break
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
