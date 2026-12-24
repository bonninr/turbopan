"""Checks the numpy memory handler that install() puts in place.

Blocks of 256 KiB and more are kept when freed and handed out again; zeroed
requests must still read as zeros, resizing must keep the data, and arrays
must survive uninstall().
"""
import gc
import sys
import threading

import numpy as np

import turbopan.pandas as tp
from turbopan._core import kernels

failures = []


def check(name, ok):
    print(("ok  " if ok else "FAIL"), name)
    if not ok:
        failures.append(name)


def handler_name():
    return np._core.multiarray.get_handler_name()


before = handler_name()
tp.install()
check("handler installed", handler_name() == "turbopan_cache")

n = 1 << 20  # 8 MiB of float64
a = np.ones(n)
del a
gc.collect()
start = kernels.allocator_stats()
check("freed block kept", start["kept_blocks"] >= 1)

b = np.empty(n)
check("block reused", kernels.allocator_stats()["hits"] == start["hits"] + 1)
b[:] = 7.0
del b

z = np.zeros(n)
check("zeros after reuse", not z.any())
z[:] = 3.0
del z

c = np.arange(n, dtype=np.float64)
c.resize(2 * n, refcheck=False)
check("resize grows, keeps data", c[n - 1] == n - 1 and not c[n:].any())
c.resize(n // 2, refcheck=False)
check("resize shrinks, keeps data", c[-1] == n // 2 - 1)
c.resize(1000, refcheck=False)
check("resize to small", c[999] == 999)
del c

d = np.arange(n, dtype=np.float64)
fwd, back = kernels.shift_view(d, 8), kernels.shift_view(d, -3)
check("shift view forward", fwd is not None and np.isnan(fwd[:8]).all() and (fwd[8:] == d[:-8]).all())
check("shift view back", back is not None and np.isnan(back[-3:]).all() and (back[:-3] == d[3:]).all())
check("shift view keeps base", fwd.base is d and not fwd.flags.owndata)
check("shift view of view", kernels.shift_view(fwd, -8) is None and kernels.shift_view(d[1:], 1) is None)
check("shift view nine", kernels.shift_view(d, 9) is None)
e = np.arange(1000, dtype=np.float64)
e.resize(n, refcheck=False)  # small -> large keeps the data behind a pad
check("resize small to large", (e[:1000] == np.arange(1000)).all() and kernels.shift_view(e, 1) is not None)
del d, fwd, back, e

small = np.ones(1000)
check("small arrays untouched", small.sum() == 1000)

big = np.ones(40 << 20)  # 320 MiB: never kept
del big
check("cap respected", kernels.allocator_stats()["kept_bytes"] <= 256 << 20)

many = [np.full(n // 4, i, dtype=np.float64) for i in range(200)]
check("many blocks distinct", all(m[0] == i and m[-1] == i for i, m in enumerate(many)))
del many
check("cap after many", kernels.allocator_stats()["kept_bytes"] <= 256 << 20)

results = []


def worker(i):
    x = np.full(n, i, dtype=np.float64)
    results.append(bool((x == i).all()))


threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check("threads", results == [True] * 8)

survivor = np.full(n, 5.0)
tp.uninstall()
check("handler restored", handler_name() == before)
check("kept blocks released", kernels.allocator_stats()["kept_blocks"] == 0)
check("array outlives uninstall", survivor.sum() == 5.0 * n)
del survivor
check("free after uninstall keeps nothing", kernels.allocator_stats()["kept_blocks"] == 0)

tp.install()
check("reinstalled", handler_name() == "turbopan_cache")
d = np.full(n, 2.0)
check("reinstalled works", d.sum() == 2.0 * n)
del d
tp.uninstall()

print(f"{len(failures)} failures")
sys.exit(1 if failures else 0)
