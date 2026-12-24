"""turbopan where the system gives few threads or none, and after fork: the
results stay those of pandas, and nothing hangs. Linux only."""
import os
import subprocess
import sys

CHILD = """
import os, sys, threading
import numpy as np, pandas as pd, turbopan
def results():
    r = np.random.default_rng(0)
    t = pd.DataFrame({"k": r.integers(0, 1000, 400_000), "v": r.normal(size=400_000)})
    return [t.sort_values("v"), t[t["v"] > 0], t.groupby("k")["v"].max().to_frame(), (t["v"] * 2 + 1).to_frame(), t.merge(t.head(500), on="k")]
expected = results()
turbopan.install()
if sys.argv[1] == "fork":
    y = np.random.default_rng(1).normal(size=400_000)
    want = (pd.Series(y) * 2 + 1).to_numpy().tobytes()
    for _ in range(30):  # a worker may hold a lock just when the process divides
        (pd.Series(y) * 2 + 1).to_numpy().tobytes()
        child = os.fork()
        if not child:
            os._exit(((pd.Series(y) * 2 + 1).to_numpy().tobytes() != want))
        if os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]):
            sys.exit("wrong after fork")
    results()
    child = os.fork()
    if child:
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
elif sys.argv[1] == "none":
    try:
        threading.Thread(target=int).start()
        print("this system gives threads all the same")
        sys.exit(0)
    except RuntimeError:
        pass
for k, (a, b) in enumerate(zip(expected, results())):
    pd.testing.assert_frame_equal(a, b, check_exact=True)
sys.exit(0)  # by the usual way out, also after fork
"""


def run(way):
    import resource

    def limit():  # no thread has room for a stack of 2^47 bytes
        if way == "none":
            resource.setrlimit(resource.RLIMIT_STACK, (1 << 47, resource.getrlimit(resource.RLIMIT_STACK)[1]))

    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore"}
    done = subprocess.run([sys.executable, "-c", CHILD, way], env=environment, preexec_fn=limit, capture_output=True, text=True, timeout=120)
    print("ok  " if done.returncode == 0 else "FAIL", way, done.stdout[-300:], done.stderr[-2000:])
    return done.returncode


sys.exit(any([run(way) for way in ("fork", "none")]) if sys.platform == "linux" else 0)
