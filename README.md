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
- The last bits of floating-point sums, and of rolling windows in long columns: another order of addition, the same one on every processor. A sum whose parts cancel out may be a different tiny number instead of zero.
- Warnings of numpy about overflow and invalid values in long columns: some are left out.

## Speed

AMD Ryzen 9 3900X, 12 cores, Linux, pandas 3.1.2 and polars 2.2.0.

Chains of operations in fast mode against the fastest of three polars modes (eager, lazy, streaming), chosen per chain; 4,000,000 rows, median of 5 rounds (`python bench/bench_chains.py 4000000 5`). A column that is read again gets a packed copy of 1 to 4 bytes per value, so repeated use is faster than the first. Copies larger than the last cache take only the bits that each block of 1024 values needs, where that saves at least a fifth. Threads work on the same part of a column every time, so columns that fit the caches of all cores together stay in them:

| Chain | First use | Repeated use |
|---|---|---|
| (a - b) * (a - b), sum | 2.40x | 5.35x |
| filter, new column, groupby | 3.19x | 4.85x |
| merge, groupby | 5.75x | 17.37x |
| sort, head | 1.72x | 7.19x |
| filter, merge, groupby | 3.41x | 13.63x |
| a * 2.5 + b - 1, column | 1.80x | 2.25x |
| a * 2.5 + b, mean | 1.16x | 1.53x |
| filter, groupby | 1.48x | 4.37x |
| filter twice, groupby | 1.62x | 6.06x |
| sort, first of group | 18.12x | 72.48x |
| a * b > 0.25, filter, mean | 0.98x | 2.46x |
| filter, sort, two columns | 0.96x | 1.96x |
| filter, mean | 0.82x | 4.02x |
| filter, whole frame | 1.85x | 1.86x |
| geometric mean | 2.11x | 5.20x |

Single operations without fast mode, 1,000,000 rows (`python bench/bench_dropin.py 1000000`):

| Operation | Against pandas | Against polars |
|---|---|---|
| a + b | 3.58x | 3.14x |
| a * 2.5 | 1.96x | 1.91x |
| a < b | 3.02x | 2.07x |
| sum | 5.71x | 1.54x |
| mean | 10.40x | 1.57x |
| max | 8.86x | 1.67x |
| df[a > 0.5] | 2.74x | 1.89x |
| take rows | 1.89x | 1.54x |
| sort float | 13.65x | 1.47x |
| sort frame | 5.46x | 2.24x |
| sort 2 keys | 13.74x | 3.32x |
| groupby few | 12.29x | 2.20x |
| groupby many | 6.26x | 2.46x |
| groupby sparse | 9.15x | 2.48x |
| value_counts | 3.94x | 9.61x |
| merge inner | 5.77x | 4.71x |
| merge left | 7.63x | 1.81x |
| merge outer | 3.91x | 4.97x |
| str groupby few | 23.00x | 4.44x |
| str groupby many | 16.56x | 1.43x |
| str merge | 15.02x | 1.62x |
| str sort | 22.81x | 1.59x |
| str counts | 25.31x | 9.13x |
| str unique | 11.93x | 3.04x |
| str == | 28.67x | 1.18x |
| str.len | 58.40x | 3.37x |
| str.upper | 28.06x | 6.81x |
| str.contains | 25.80x | 4.87x |
| groupby median | 11.57x | 2.39x |
| groupby rank | 46.06x | 3.73x |
| rank | 38.20x | 5.12x |
| median | 52.45x | 2.59x |
| std | 35.11x | 6.68x |
| corr | 25.48x | 2.77x |
| isin | 61.47x | 1.67x |
| rolling mean | 13.88x | 13.07x |
| rolling max | 73.75x | 4.84x |
| dt.year | 8.63x | 9.79x |
| csv numbers | 3.17x | 1.84x |
| csv strings | 6.37x | 0.47x |
| geometric mean | 11.99x | 2.82x |

On an Intel Core i3-3220 (2012: 2 cores, 4 threads, SSE4.2 without AVX2) the same operations reach **5.97x** against pandas and **1.96x** against polars in its build for such processors. Highest against pandas: groupby rank 27.3x, str sort 19.0x. Lowest: `a < b` 0.99x, `a + b` 1.26x, `a * 2.5` 1.36x.

Whole programs without fast mode, over made-up data in the shape of well-known tables, on an AMD Ryzen 9 5900X with 12 cores: the median of 5 rounds, and one run in a new process (`python bench/programs.py --rounds 5`, and with `--first`):

| Program | Rows | pandas ms | turbopan ms | Faster | First run |
|---|---|---|---|---|---|
| ratings: merges, pivot table, top lists | 1,000,209 | 470.3 | 31.2 | 15.07x | 13.32x |
| names by year: ranks, shares, pivot table | 2,211,630 | 1350.5 | 98.1 | 13.76x | 11.84x |
| passengers: text, bins, crosstab, dummies | 200,000 | 286.6 | 39.1 | 7.34x | 6.61x |
| passengers | 891 | 15.8 | 2.8 | 5.71x | 3.37x |
| orders: duplicates, masks, named groups | 541,909 | 205.5 | 36.5 | 5.63x | 4.71x |
| flights: CSV, dates, groups | 336,776 | 236.7 | 44.3 | 5.34x | 4.30x |
| prices: windows, resampling, correlation | 2,520 | 4.1 | 1.2 | 3.47x | 1.72x |
| geometric mean | | | | **7.10x** | **5.33x** |

Small tables take shorter ways through the steps of pandas; the objects, names, types and errors are the same.

## Limits

- Packed copies take up to 5 more bytes per value of the columns that fast mode reads again, and up to 8 per key of the columns that a merge reads from its right side; `TURBOPAN_PACKS=0` turns them off, `TURBOPAN_BITS=0` keeps whole bytes.
- Fast mode does work at once while a program holds an array on the memory of the frame.
- Text columns stored by pyarrow, which pandas uses when pyarrow is installed, run in pandas.
- Processors with SSE4.2 but without AVX2 have loops of their own; on Windows only `TURBOPAN_SIMD=sse4` turns them on. The loops for ARM64 (NEON) are untested and off: `TURBOPAN_SIMD=neon` turns them on. Without it, ARM runs the plain C++ loops.

## Tests

```
cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build
python tests/run_all.py      # the installed package against pandas
```
