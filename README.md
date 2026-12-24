# turbopan

Runs pandas on all cores. Programs stay as they are: every object remains a real pandas object, and whatever has no kernel here runs in pandas itself.

```python
import turbopan
turbopan.install()           # same results, faster
turbopan.install(fast=True)  # also holds back filters, sorts, merges and arithmetic until their result is needed
```

Status: draft for pandas 3.1.

## What may differ from pandas

- The order of ties under the default, unstable sort: always stable here.
- The last bits of floating-point sums: another order of addition, the same one on every processor.

## Speed

Xeon E3-1240 v3, 4 cores, Linux, pandas 3.1.2 and polars 2.2.0.

Chains of operations in fast mode against the fastest of three polars modes (eager, lazy, streaming), chosen per chain; 4,000,000 rows, median of 5 rounds (`python bench/bench_chains.py 4000000 5`). A column that is read again gets a packed copy of 1 to 4 bytes per value, so repeated use is faster than the first. Copies larger than the last cache take only the bits that each block of 1024 values needs, where that saves at least a fifth:

| Chain | First use | Repeated use |
|---|---|---|
| (a - b) * (a - b), sum | 4.14x | 4.37x |
| filter, new column, groupby | 3.11x | 4.23x |
| merge, groupby | 3.34x | 5.68x |
| sort, head | 2.10x | 9.56x |
| filter, merge, groupby | 2.65x | 5.04x |
| a * 2.5 + b - 1, column | 2.35x | 2.35x |
| a * 2.5 + b, mean | 1.76x | 1.82x |
| filter, groupby | 2.39x | 3.49x |
| filter twice, groupby | 2.17x | 3.90x |
| sort, first of group | 19.94x | 54.29x |
| a * b > 0.25, filter, mean | 2.14x | 2.19x |
| filter, sort, two columns | 1.36x | 2.41x |
| filter, mean | 1.31x | 1.91x |
| filter, whole frame | 1.15x | 1.20x |
| geometric mean | 2.53x | 3.91x |

Single operations without fast mode, 1,000,000 rows (`python bench/bench_dropin.py 1000000`):

| Operation | Against pandas | Against polars |
|---|---|---|
| a + b | 1.55x | 1.31x |
| a * 2.5 | 2.04x | 1.83x |
| a < b | 1.28x | 0.97x |
| sum | 5.94x | 1.57x |
| mean | 9.36x | 1.47x |
| max | 8.96x | 1.88x |
| df[a > 0.5] | 2.05x | 1.17x |
| take rows | 3.38x | 2.44x |
| sort float | 10.58x | 1.72x |
| sort frame | 6.97x | 2.56x |
| sort 2 keys | 11.33x | 3.41x |
| groupby few | 5.74x | 1.59x |
| groupby many | 8.37x | 3.58x |
| groupby sparse | 6.90x | 3.01x |
| value_counts | 3.72x | 10.54x |
| merge inner | 6.11x | 4.46x |
| merge left | 5.08x | 1.96x |
| merge outer | 5.45x | 4.23x |
| str groupby few | 14.97x | 2.40x |
| str groupby many | 16.13x | 1.82x |
| str merge | 14.16x | 2.00x |
| str sort | 28.54x | 2.45x |
| str counts | 10.04x | 4.71x |
| str unique | 10.76x | 4.09x |
| str == | 23.53x | 0.97x |
| str.len | 34.30x | 2.34x |
| str.upper | 19.38x | 5.93x |
| str.contains | 23.49x | 2.68x |
| groupby median | 5.96x | 1.21x |
| groupby rank | 35.30x | 3.25x |
| rank | 22.31x | 6.66x |
| median | 19.88x | 1.23x |
| std | 15.27x | 2.39x |
| corr | 11.46x | 1.34x |
| isin | 21.64x | 0.92x |
| rolling mean | 6.70x | 4.96x |
| rolling max | 18.97x | 1.75x |
| dt.year | 3.62x | 3.65x |
| csv numbers | 1.86x | 1.62x |
| csv strings | 4.98x | 0.52x |
| geometric mean | 8.49x | 2.25x |

## Limits

- Packed copies take up to 5 more bytes per value of the columns that fast mode reads again; `TURBOPAN_PACKS=0` turns them off, `TURBOPAN_BITS=0` keeps whole bytes.
- Fast mode does work at once while a program holds an array on the memory of the frame.
- Text columns stored by pyarrow, which pandas uses when pyarrow is installed, run in pandas.
- The hand-written loops for SSE4.2 and for ARM64 (NEON) are untested and off: `TURBOPAN_SIMD=sse4` or `TURBOPAN_SIMD=neon` turns them on. Without it, processors below AVX2 and ARM run the plain C++ loops, which are tested.

## Tests

```
cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build
python tests/run_all.py      # the installed package against pandas
```
