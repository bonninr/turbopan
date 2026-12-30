# turbopan

[![Wheels](https://github.com/bonninr/turbopan/actions/workflows/wheels.yml/badge.svg)](https://github.com/bonninr/turbopan/actions/workflows/wheels.yml) [![Release](https://img.shields.io/github/v/release/bonninr/turbopan)](https://github.com/bonninr/turbopan/releases) [![BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

turbopan runs pandas on all cores. Programs stay as they are: every object remains a real pandas object, and whatever has no kernel here runs in pandas itself.

| Measured on 12 cores | Against pandas |
|---|---|
| 32 whole programs, geometric mean | **4.84x** |
| the same, first run in a new process | **4.00x** |
| single operations on 1,000,000 rows, geometric mean | **11.99x** |

Conditions and every single figure are under [Speed](#speed).

## Install

```
pip install --find-links https://github.com/bonninr/turbopan/releases/expanded_assets/v0.1.0 \
    turbopan==0.1.0
```

Wheels for Python 3.11 to 3.15 on Linux (x86-64, ARM64), Windows (x86-64, ARM64) and macOS (Intel, Apple silicon). Needs pandas 3.1. From source, with a C++20 compiler: `pip install git+https://github.com/bonninr/turbopan`.

With pyarrow installed, pandas stores text columns through it, and the work on those runs in pandas. `pandas.set_option("mode.string_storage", "python")`, before any data is loaded, gives turbopan the text as well. The figures below are from an environment without pyarrow.

## Use

```python
import turbopan
turbopan.install()             # everything after this line is faster
turbopan.install(fast=True)    # also keeps the text of CSV files in flat buffers until it is read
turbopan.install(defer=False)  # makes every column at once
```

Filters, sorts and merges of tables from 50,000 rows on make each column of their result when it is first used, and chains of arithmetic run in one pass. Columns that nothing reads cost nothing. `defer=False`, or `TURBOPAN_DEFER=0` in the environment, turns this off.

## What may differ from pandas

- The order of ties under the default, unstable sort: always stable here.
- The last bits of floating-point sums, and of rolling windows in long columns: another order of addition, the same one on every processor. On ARM64 this goes for moving, growing and weighted windows, variances and correlations of any length, as pandas itself is compiled to round once there; near the end of the range of float64 only one of the two may overflow. A sum whose parts cancel out may be a different tiny number instead of zero.
- Warnings of numpy about overflow and invalid values in long columns: some are left out.

## Speed

AMD Ryzen 9 3900X, 12 cores, Linux, pandas 3.1.2 and polars 2.2.0.

Chains of operations with `fast=True` against the fastest of three polars modes (eager, lazy, streaming), chosen per chain; 4,000,000 rows, median of 5 rounds (`python bench/bench_chains.py 4000000 5`). A column that is read again gets a packed copy of 1 to 4 bytes per value, so repeated use is faster than the first. Copies larger than the last cache take only the bits that each block of 1024 values needs, where that saves at least a fifth. Threads work on the same part of a column every time, so columns that fit the caches of all cores together stay in them:

<details>
<summary>14 chains against the fastest polars mode</summary>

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

</details>

Single operations, 1,000,000 rows (`python bench/bench_dropin.py 1000000`):

<details>
<summary>Single operations against pandas and polars</summary>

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

</details>

On an Intel Core i3-3220 (2012: 2 cores, 4 threads, SSE4.2 without AVX2) the same operations reach **5.97x** against pandas and **1.96x** against polars in its build for such processors. Highest against pandas: groupby rank 27.3x, str sort 19.0x. Lowest: `a < b` 0.99x, `a + b` 1.26x, `a * 2.5` 1.36x.

32 whole programs in the shape of well-known tutorials and benchmarks, over made-up data, on the AMD Ryzen 9 3900X with the plain `install()`: the median of 3 rounds after a first one (`python bench/programs.py --rounds 3`), and one run in a new process (`--rounds 1 --first`). All results are identical, or within 1e-9 where sums are added up in another order:

<details>
<summary>All 32 programs</summary>

| Program | pandas ms | turbopan ms | Faster | First run |
|---|---|---|---|---|
| `bought_together`: baskets: pairs with support and lift, 150,000 rows | 933.0 | 46.8 | 19.95x | 14.50x |
| `baby_names`: names by year: ranks, shares, pivot table, 2,211,630 rows | 1,378.8 | 111.4 | 12.38x | 12.74x |
| `web_server`: lines of a web server taken apart and counted, 200,000 rows | 1,513.4 | 129.5 | 11.69x | 9.96x |
| `movielens`: ratings: merges, pivot table, top lists, 1,000,209 rows | 431.5 | 41.7 | 10.34x | 10.19x |
| `five_joins`: the five join questions of the h2o benchmark, 500,000 rows | 159.9 | 15.5 | 10.31x | 9.63x |
| `billion_rows`: weather stations, from a text file, 2,000,000 rows | 256.7 | 27.5 | 9.33x | 8.37x |
| `shop_totals`: TPC-H 1 and 6: filters and sums, 600,000 rows | 107.5 | 14.8 | 7.25x | 6.33x |
| `titanic`: passengers: text, bins, crosstab, dummies, 891 rows | 12.6 | 1.8 | 7.10x | 3.37x |
| `demand`: lags and windows within shop and article, 500,000 rows | 730.9 | 111.6 | 6.55x | 6.28x |
| `tips`: restaurant bills: every kind of group, 244 rows | 23.8 | 3.8 | 6.35x | 3.93x |
| `titanic_large`: more passengers, 200,000 rows | 269.7 | 47.8 | 5.64x | 5.02x |
| `pandemic`: cases by day: wide to long, weekly means, 308,000 rows | 307.5 | 54.7 | 5.62x | 4.59x |
| `ten_groupings`: the ten group questions of the h2o benchmark, 1,000,000 rows | 830.3 | 157.6 | 5.27x | 4.87x |
| `cleaning`: names, spaces, telephone numbers, doubles, 100,000 rows | 471.0 | 90.7 | 5.19x | 5.53x |
| `developers`: a survey: several answers in a cell, 60,000 rows | 267.0 | 52.3 | 5.10x | 4.08x |
| `online_retail`: orders: duplicates, masks, named groups, 541,909 rows | 208.7 | 43.3 | 4.82x | 4.31x |
| `trading_rules`: indicators and a strategy over minutes, 300,000 rows | 167.4 | 34.8 | 4.81x | 3.85x |
| `cohorts`: who comes back, by month of the first order, 300,000 rows | 200.0 | 43.6 | 4.59x | 4.20x |
| `row_by_row`: records, functions for each row, loops, 20,000 rows | 256.9 | 59.5 | 4.32x | 3.89x |
| `flights`: flights: CSV, dates, groups, 336,776 rows | 224.9 | 52.5 | 4.29x | 3.71x |
| `taxi`: taxi trips: times, distances, speeds, 500,000 rows | 281.5 | 66.2 | 4.25x | 4.24x |
| `stocks`: prices: windows, resampling, correlation, 2,520 rows | 3.5 | 1.0 | 3.46x | 1.62x |
| `leaving_customers`: customers: cleaning, shares, tables, 7,043 rows | 23.0 | 6.7 | 3.45x | 2.54x |
| `shop_joins`: TPC-H 3, 5 and 10: merges of several tables, 600,000 rows | 95.4 | 29.8 | 3.20x | 2.52x |
| `trades_and_quotes`: each trade with the last quote before it, 400,000 rows | 47.9 | 17.1 | 2.81x | 2.41x |
| `films_and_shows`: a catalogue: lists in cells, dates as text, 8,807 rows | 59.4 | 21.3 | 2.79x | 2.27x |
| `house_prices`: 80 columns made ready for a model, 1,460 rows | 36.8 | 13.4 | 2.74x | 2.25x |
| `countries`: every way to turn a table, 1,704 rows | 14.3 | 5.6 | 2.56x | 1.64x |
| `shop_service`: TPC-H 4, 12, 14 and 18: late parcels, large orders, 600,000 rows | 65.8 | 29.7 | 2.22x | 2.03x |
| `rooms_to_let`: rooms: prices as text, streets, outliers, 48,895 rows | 147.6 | 66.7 | 2.21x | 1.86x |
| `bicycles`: two years of hours: calendar, lags, windows, 17,544 rows | 12.7 | 6.2 | 2.06x | 1.47x |
| `sixty_files`: sixty CSV files read and put together, 120,000 rows | 63.1 | 37.6 | 1.68x | 1.82x |
| geometric mean | | | **4.84x** | **4.00x** |

</details>

Slower than pandas:

| Case | Speed |
|---|---|
| `get_dummies(drop_first=True)` of a small table | 0.90x |
| nested records to a table, Intel Core i3-3220 | 0.97x |

Small tables take shorter ways through the steps of pandas; the objects, names, types and errors are the same.

## Limits

- Packed copies take up to 5 more bytes per value of the columns that are read again, and up to 8 per key of the columns that a merge reads from its right side; `TURBOPAN_PACKS=0` turns them off, `TURBOPAN_BITS=0` keeps whole bytes.
- Columns are made at once while a program holds an array on the memory of the frame.
- A table that waits for its columns keeps the tables it comes from in memory until they are made.
- Text columns stored by pyarrow, which pandas uses when pyarrow is installed, run in pandas; see Install for the option that changes this.
- Processors with SSE4.2 but without AVX2 have loops of their own; on Windows only `TURBOPAN_SIMD=sse4` turns them on. On ARM64 the plain C++ loops run; those for NEON are experimental, and `TURBOPAN_SIMD=neon` turns them on.

## Tests

```
cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build
python tests/run_all.py      # the installed package against pandas
```

Same family: [turbonum](https://github.com/bonninr/turbonum) for numpy, [turbosci](https://github.com/bonninr/turbosci) for scipy, [turbosk](https://github.com/bonninr/turbosk) for scikit-learn.

## Licence

BSD 3-Clause, the licence of pandas itself: see `LICENSE`. `NOTICE` names the works whose formulas and order of operations the code follows, with their licences.

turbopan is an independent project, not affiliated with or endorsed by the pandas project.
