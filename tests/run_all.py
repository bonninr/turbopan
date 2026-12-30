"""Runs the Python tests against the installed package, up to eight at a
time (each takes about 1 GB). An argument "i/n" runs every n-th, from i."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CORES = os.cpu_count() or 1
JOBS = [("allocator_test.py", {}), ("threads_test.py", {}), ("steps_test.py", {})]
JOBS += [("fast_numbers_test.py", {}, str(i), "2") for i in range(2)]
JOBS += [("fast_numbers_test.py", {"TURBOPAN_BITS": "1"}, str(i), "2") for i in range(2)]
JOBS += [("packs_test.py", env) for env in ({}, {"TURBOPAN_PACKS": "0"}, {"TURBOPAN_BITS": "1"})]
JOBS += [("pandas_parity_test.py", env, f"{i}/4") for env in ({}, {"TURBOPAN_CLUSTER_ROWS": "1"}) for i in range(4)]
JOBS += [("rows_parity_test.py", env) for env in ({}, {"TURBOPAN_CLUSTER_ROWS": "1"}, {"TURBOPAN_THREADS": "2"})]
JOBS += [("text_parity_test.py", {}, arg) for arg in ("patterns", "0/4", "1/4", "2/4", "3/4")]
SHARDS = {"direct": 3, "groups": 5, "windows": 3, "arith": 3, "small": 3, "frames": 6, "lists": 2, "dates": 2, "files": 2, "records": 3, "short_texts": 4}
JOBS += [(f"{name}_parity_test.py", env, f"{i}/{n}") for name, n in SHARDS.items() for env in ({}, {"TURBOPAN_THREADS": "2"}) for i in range(n)]
JOBS += [("csv_parity_test.py", {})]
JOBS += [("random_calls_test.py", {}, f"{i}/4") for i in range(4)]
JOBS += [("random_calls_test.py", env, f"{i}/4") for env in ({"TURBOPAN_DEFER": "0"}, {"TEST_LAZY": "1"}) for i in range(4)]
JOBS += [("columns_parity_test.py", env) for env in ({}, {"TURBOPAN_THREADS": "2"})]
if len(sys.argv) > 1:
    first, step = map(int, sys.argv[1].split("/"))
    JOBS = JOBS[first::step]


def run(job):
    name, env, *args = job
    done = subprocess.run([sys.executable, os.path.join(HERE, name), *args], env={**os.environ, **env},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace")
    print(f"{'ok' if done.returncode == 0 else 'FAILED'}: {name} {' '.join(args)} {env or ''}", flush=True)
    if done.returncode:
        print(done.stdout[-6000:], flush=True)
    return done.returncode


with ThreadPoolExecutor(min(8, max(min(4, CORES), CORES // 4))) as pool:
    sys.exit(any(list(pool.map(run, JOBS))))
