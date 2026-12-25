// Hash, sort, group-by and join kernels over raw contiguous buffers.
//
// These take pointers rather than Columns so the Python layer can run them on
// numpy memory without copying. Ordering contracts match pandas: sorts are
// stable, joins keep left order (right matches in right order), and
// factorize numbers groups by first appearance or by sorted value.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "turbopan/buffer.h"

namespace turbopan::algo {

// How 8-byte keys are interpreted.
enum class KeyKind {
  I64,       // no missing values
  F64,       // NaN is missing; -0.0 == 0.0
  DateTime,  // int64 with INT64_MIN (NaT) as missing
  Code,      // int64 with every negative number as missing: for factorize and labels.h only
};

// Stable argsort; missing values keep their order and go last or first.
// With `sorted`, also writes the values in that order (n items of the values' type).
void argsort(KeyKind kind, const void* values, std::int64_t n, bool ascending, bool na_last,
             std::int64_t* out, void* sorted = nullptr);

// Stable order of rows by several keys, the first one the most significant.
// Missing values go last or first in every key.
struct SortKey {
  KeyKind kind;
  const void* values;
  bool ascending;
};
void argsort_keys(const SortKey* keys, int nkeys, std::int64_t n, bool na_last, std::int64_t* out);

// Writes a group number per row (-1 for missing) and the 8-byte unique values.
// Returns the number of groups.
std::int64_t factorize(KeyKind kind, const void* values, std::int64_t n, bool sort,
                       std::int64_t* codes, Buffer& uniques);

// The distinct values and how often each occurs (int64), in the order asked
// for: ties and Appearance go by the first row. Returns the number of values;
// `missing` receives the number of missing ones, which are left out.
enum class CountOrder { Appearance, Descending, Ascending };
std::int64_t value_counts(KeyKind kind, const void* values, std::int64_t n, CountOrder order, Buffer& uniques,
                          Buffer& counts, std::int64_t& missing);

// The number of groups g when the values already are the codes a sorted
// factorize would give them: every number in [0, g) occurs and nothing else
// does. -1 otherwise, and for g above 65536. With `other`, both arrays are
// numbered together.
std::int64_t dense_labels(const std::int64_t* values, std::int64_t n, const std::int64_t* other = nullptr,
                          std::int64_t n_other = 0);

enum class Agg { Sum, Mean, Min, Max, Var, Std, First, Last };

// Aggregates `cols` consecutive columns of n values, float64 or int64, by
// label: labels < 0 and NaN values are skipped. out and counts hold ngroups
// items per column. counts is the number of values used (First and Last: 1
// for every group that has a value, when a short scan finds them all).
// Groups without enough values are NaN for floating output and 0 for integer
// output; only float64 values heed min_count. The output is float64 for
// float64 values and for Mean, Var and Std, else int64. False when a label is
// not below ngroups.
bool group_agg(Agg op, const std::int64_t* labels, std::int64_t n, std::int64_t ngroups, const void* values,
               bool is_float, std::int64_t cols, std::int64_t min_count, int ddof, void* out, std::int64_t* counts);

// Equi-join on one key. Missing keys match each other, as in pandas.
// Returns the row count; indexers are int64, with -1 for unmatched right rows.
std::int64_t join(KeyKind kind, const void* left, std::int64_t nl, const void* right,
                  std::int64_t nr, bool left_outer, Buffer& left_idx, Buffer& right_idx);

enum class TakeStatus { Ok, Missing, OutOfBounds };

// One column of a gather: n_src items of item_size (1, 2, 4 or 8) bytes in, n
// out. Index -1 writes the item whose bits are the low ones of `fill`. An
// 8-byte integer column with promote 'i' (int64) or 'u' (uint64) becomes
// float64 instead, with NaN at those places, when some index is -1.
struct TakeColumn {
  const void* src;
  void* out;
  std::size_t item_size;
  std::uint64_t fill;
  char promote;
};

// out[i] = src[idx[i]] for every column. Reports Missing when some index is
// -1, or OutOfBounds unless allow_fill is set.
TakeStatus take_columns(const TakeColumn* columns, std::int64_t ncols, std::int64_t n_src, const std::int64_t* idx,
                        std::int64_t n, bool allow_fill);

// The same for `rows` consecutive columns of one item size and fill value.
TakeStatus take(const void* src, std::size_t item_size, std::int64_t rows, std::int64_t n_src,
                const std::int64_t* idx, std::int64_t n, bool allow_fill, const void* fill,
                void* out);

// One column of 8-byte items out of two sources: out[k] is left[li[k]] where
// li[k] >= 0, else right[ri[k]], else zero when both are -1. False when an
// index is out of range.
bool take_either(const void* left, std::int64_t nl, const std::int64_t* li, const void* right, std::int64_t nr,
                 const std::int64_t* ri, std::int64_t n, void* out);

// Gathers whole records of `record_bytes`; every index must be in range.
TakeStatus take_records(const void* src, std::size_t record_bytes, std::int64_t n_src,
                        const std::int64_t* idx, std::int64_t n, void* out);

// Positions where mask is non-zero.
std::int64_t nonzero(const std::uint8_t* mask, std::int64_t n, Buffer& out);

// The ascending positions of the values (float64, or int64 if `integer`) that
// are <= *bound, or >= it if `above`: for few of them, in one pass.
std::vector<std::int64_t> within(const void* values, bool integer, std::int64_t n, const void* bound, bool above);

// Compacts each of `rows` rows of n 8-byte items where mask is non-zero.
// Returns the new row length.
std::int64_t filter8(const void* src, const std::uint8_t* mask, std::int64_t rows, std::int64_t n, Buffer& out);

// The same for any columns of n items in one go. allocate(items kept) sets
// their `out`, or returns false to give up (-1). What is kept of a column with
// `visit` goes to a visitor as well, in small runs, each task having its own.
struct Filter8 {
  const void* src;
  bool visit;
  void* out;
};
using Filter8Visitor = std::function<void(const std::int64_t* kept, std::int64_t count)>;
std::int64_t filter8(std::vector<Filter8>& columns, const std::uint8_t* mask, std::int64_t n,
                     const std::function<bool(std::int64_t)>& allocate,
                     const std::function<Filter8Visitor()>& make_visitor);

struct Reduced {
  double value = 0;
  std::int64_t count = 0;  // values that were not NaN
};
Reduced nansum(const double* p, std::int64_t n);
Reduced nanmin(const double* p, std::int64_t n);
Reduced nanmax(const double* p, std::int64_t n);
// Sum (wrapping, as numpy does), min or max of n > 0 integers.
enum class IntReduce { Sum, Min, Max };
std::int64_t int_reduce(IntReduce op, const std::int64_t* p, std::int64_t n);

// Median of the values that are not NaN.
Reduced nanmedian(const double* p, std::int64_t n);
// Sum of squared deviations from the mean.
Reduced nansumsq(const double* p, std::int64_t n);
// Co-moments of k columns, sum((x_i - mean_i) * (x_j - mean_j)), into the
// k x k matrix `out`. False when a value is not finite.
bool comoments(const double* const* columns, std::int64_t k, std::int64_t n, double* out);

// out[i] = values[i] is one of set[0, m).
void isin(const std::int64_t* values, std::int64_t n, const std::int64_t* set, std::int64_t m, std::uint8_t* out);

// Median per label, skipping NaN; NaN for groups with fewer than
// max(1, min_count) values.
void group_median(const std::int64_t* labels, const double* values, std::int64_t n, std::int64_t ngroups,
                  std::int64_t min_count, double* out);

enum class RankTies { Average, Min, Max, First, Dense };
// Ranks from 1 within each label, or over everything when labels is null.
// Missing values and negative labels get NaN. `pct` divides by the group size
// (by the number of distinct values for Dense).
void rank(KeyKind kind, const void* values, const std::int64_t* labels, std::int64_t n, std::int64_t ngroups,
          RankTies ties, bool ascending, bool pct, double* out);

// Joins rows with equal codes in [0, ngroups), ordered by code. Within a code
// the left rows are the outer loop. Unmatched rows are kept on request, with
// -1 on the other side.
std::int64_t join_codes(const std::int64_t* left, std::int64_t nl, const std::int64_t* right, std::int64_t nr,
                        std::int64_t ngroups, bool keep_left, bool keep_right, Buffer& left_idx, Buffer& right_idx);

enum class Roll { Sum, Mean, Var, Min, Max };
// Windowed aggregation over values[start[i], end[i]). False (and no output)
// unless both bounds never decrease and stay inside [0, n].
bool roll(Roll op, const double* values, std::int64_t n, const std::int64_t* start, const std::int64_t* end,
          std::int64_t windows, std::int64_t min_periods, int ddof, double* out);
// The same over n fixed windows [i + 1 - window + start_shift, i + 1 + end_shift)
// clipped to [0, n]. Infinities count as missing values, as pandas makes them.
void roll_fixed(Roll op, const double* values, std::int64_t n, std::int64_t window, std::int64_t start_shift,
                std::int64_t end_shift, std::int64_t min_periods, int ddof, double* out);
// The same for each of the columns, n values after n values, with the threads
// this is worth.
void roll_fixed_columns(Roll op, const double* values, std::int64_t columns, std::int64_t n, std::int64_t window, std::int64_t start_shift,
                        std::int64_t end_shift, std::int64_t min_periods, int ddof, double* out);

// The bin of each value: the k with edges[k] < value <= edges[k + 1], or with
// `right` false edges[k] <= value < edges[k + 1]; -1 outside and for NaN. With
// `lowest` a value on the first edge is in the first bin either way. The edges
// grow, m of them, at most 128 bins.
void bins_of(const double* values, std::int64_t n, const double* edges, std::int64_t m, bool right, bool lowest, std::int8_t* out);

// The correlation of each pair of the k columns, or with `cov` the covariance,
// over the rows where both have a finite value; NaN below min_rows of them.
// Steps are in numbers. The arithmetic is that of pandas, bit for bit.
void correlations(const double* values, std::int64_t row_step, std::int64_t column_step, std::int64_t n, std::int64_t k, bool cov,
                  std::int64_t min_rows, double* out);

// The exponentially weighted mean or sum of the values so far, over windows
// that begin with the first one. NaN and infinities are missing.
void ewm(const double* values, std::int64_t n, double com, std::int64_t min_periods, bool adjust, bool ignore_missing, bool mean, double* out);
void ewm_columns(const double* values, std::int64_t columns, std::int64_t n, double com, std::int64_t min_periods, bool adjust,
                 bool ignore_missing, bool mean, double* out);

// The values at the places at[0] <= at[1] <= ... of the sorted column, which
// holds no NaN. float64 or int64; places from 0 to n - 1.
void order_statistics(const double* values, std::int64_t n, const std::vector<std::int64_t>& at, double* out);
void order_statistics(const std::int64_t* values, std::int64_t n, const std::vector<std::int64_t>& at, std::int64_t* out);

// How many of the ascending bounds lie before each value: those below it, or
// with `right` also those equal to it. A NaN comes after all bounds.
void place_among(const double* values, std::int64_t n, const double* bounds, std::int64_t count, bool right, std::int64_t* out);
void place_among(const std::int64_t* values, std::int64_t n, const std::int64_t* bounds, std::int64_t count, bool right, std::int64_t* out);

// For each of `columns` columns of n doubles (NaN is missing) or int64 (`whole`),
// with the given steps in bytes: count, mean, deviation, least, the linear
// quantiles at `shares`, most. Up to 2^15 numbers the rounding is numpy's.
// false: a sum is not finite or may lose digits, or the sign of a zero matters.
bool describe(const void* values, bool whole, std::int64_t column_step, std::int64_t step, std::int64_t columns, std::int64_t n,
              const double* shares, std::int64_t asked, double* out);

// The sum (0), mean (1), least (2), most (3) or variance (4) of n <= 2^15 doubles,
// of which NaN is missing, with the rounding of numpy. false as for describe,
// for a sum of zero, and when no number, or for the variance no more than ddof, is there.
bool column_total(const double* v, std::int64_t n, int how, std::int64_t ddof, double* out);

// out[g * n + i] = codes[i] == g, for codes below `groups`; one below 0 is of no group.
void one_hot(const std::int64_t* codes, std::int64_t n, std::int64_t groups, std::uint8_t* out);

enum class DateField { Year, Month, Day, Hour, Minute, Second, DayOfWeek, DayOfYear, Quarter, DaysInMonth };
// Calendar field of timestamps counted in 1/ticks_per_second seconds since
// 1970; -1 for INT64_MIN (NaT).
void date_field(DateField field, const std::int64_t* values, std::int64_t n, std::int64_t ticks_per_second,
                std::int32_t* out);

enum class PeriodUnit { Year, Quarter, Month, Week, Day, Hour, Minute, Second, Milli, Micro, Nano };
// The numbers of the calendar periods that hold such timestamps, counted from
// 1970; NaT stays. False when the timestamps are coarser than the periods.
bool period_number(PeriodUnit unit, const std::int64_t* values, std::int64_t n, std::int64_t ticks_per_second,
                   std::int64_t* out);

// The date a period of a month or a day lies in, for periods counted from 1970;
// -1 for INT64_MIN (NaT). False for periods beyond the years of datetimes, and
// for days of months.
bool period_field(DateField field, bool months, const std::int64_t* periods, std::int64_t n, std::int64_t* out);

// out[i] = a[i] - b[i * step] for timestamps; NaT in either gives NaT. False if one overflows.
bool date_differences(const std::int64_t* a, const std::int64_t* b, std::int64_t step, std::int64_t n, std::int64_t* out);
// How many whole units, rounded down, lie in each value; 0 for NaT.
void whole_units(const std::int64_t* values, std::int64_t n, std::int64_t unit, std::int64_t* out);
// The seconds of durations in ticks: the whole ones, rounded down, and what is
// left; NaN for NaT. False for one beyond 2^53 ticks.
bool total_seconds(const std::int64_t* values, std::int64_t n, std::int64_t ticks, double* out);

// The medians of windows [start, end) that move on, NaN with less than `least`
// numbers. False for windows that do not, or are too long for this way.
bool roll_median(const double* values, std::int64_t n, const std::int64_t* start, const std::int64_t* end, std::int64_t windows,
                 std::int64_t least, double* out);

// Numbers of groups that never fall (runs.cpp). Each returns false, with `out`
// half written, if they do or where the general way has to decide.
bool never_falls(const std::int64_t* ids, std::int64_t n);
enum class Runs { sum, mean, least, most };
// `values`: cols rows of n float64 or int64; out: cols rows of `groups` of the
// same type, float64 for means. False for a NaN and, but for sums, empty groups.
bool group_runs(Runs how, const std::int64_t* ids, const void* values, bool is_float, std::int64_t cols, std::int64_t n,
                std::int64_t groups, void* out);
// out[i] = values[i - by] of the same group, else `missing`; to_float: of int64 as float64.
bool shift_runs(const std::int64_t* ids, std::int64_t n, std::int64_t by, const std::uint64_t* values, bool to_float,
                std::uint64_t missing, std::uint64_t* out);
bool cumsum_runs(const std::int64_t* ids, std::int64_t n, std::int64_t groups, const void* values, bool is_float, void* out);

struct Matrix {
  const std::int64_t* items;
  std::int64_t row, column;  // steps, in items
};
// out (m x n) = a (m x k) @ b (k x n), modulo 2^64. False without kernels for this processor.
bool product(const Matrix& a, const Matrix& b, std::int64_t m, std::int64_t k, std::int64_t n, std::int64_t* out);

// out = a <op> b for Float64 or Int64; either side may be a broadcast scalar.
// Comparison output is one byte per element. `out` is 64-byte aligned. Returns false when the active
// backend has no kernel for the combination. `op` is a simd::Op.
bool elementwise(int op, bool integer, const void* a, bool a_scalar, const void* b, bool b_scalar,
                 std::int64_t n, void* out);

}  // namespace turbopan::algo
