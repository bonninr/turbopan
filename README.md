# turbopan

Runs pandas on all cores. Programs stay as they are: every object remains a real pandas object, and whatever has no kernel here runs in pandas itself.

```python
import turbopan
turbopan.install()           # same results, faster
turbopan.install(fast=True)  # also holds back filters, sorts and arithmetic until their result is needed
```

Status: draft for pandas 3.1.

## What may differ from pandas

- The order of ties under the default, unstable sort: always stable here.
- The last bits of floating-point sums: another order of addition, the same one on every processor.

## Speed

Chains of operations in fast mode against the fastest of three polars modes (eager, lazy, streaming), chosen per chain. Xeon E3-1240 v5, 4 cores, Linux, otherwise idle, median of 5 rounds (`python bench/bench_chains.py 4000000 5`):

| Chain | 1,000,000 rows | 4,000,000 rows |
|---|---|---|
| (a - b) * (a - b), sum | 3.84x | 4.61x |
| filter, new column, groupby | 2.86x | 3.11x |
| merge, groupby | 2.91x | 2.74x |
| sort, head | 2.71x | 2.71x |
| filter, merge, groupby | 1.81x | 2.59x |
| a * 2.5 + b - 1, column | 1.63x | 2.31x |
| a * 2.5 + b, mean | 1.57x | 2.11x |
| filter, groupby | 2.12x | 2.07x |
| filter twice, groupby | 1.68x | 1.92x |
| sort, first of group | 3.21x | 1.47x |
| a * b > 0.25, filter, mean | 1.25x | 1.40x |
| filter, sort, two columns | 1.07x | 1.17x |
| filter, mean | 1.04x | 0.96x |
| filter, whole frame | 0.81x | 0.81x |
| geometric mean | 1.84x | 1.93x |

## Limits

- Text columns stored by pyarrow, which pandas uses when pyarrow is installed, run in pandas.

## Tests

```
cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build
python tests/run_all.py      # the installed package against pandas
```
