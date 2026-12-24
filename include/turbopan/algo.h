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

// The same into memory from allocate(rows * items kept); null gives up (-1).
// Each task passes what it keeps, in small runs, to a visitor of its own.
using Filter8Visitor = std::function<void(const std::int64_t* kept, std::int64_t count)>;
std::int64_t filter8(const void* src, const std::uint8_t* mask, std::int64_t rows, std::int64_t n,
                     const std::function<void*(std::int64_t)>& allocate,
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

enum class DateField { Year, Month, Day, Hour, Minute, Second, DayOfWeek, DayOfYear, Quarter, DaysInMonth };
// Calendar field of timestamps counted in 1/ticks_per_second seconds since
// 1970; -1 for INT64_MIN (NaT).
void date_field(DateField field, const std::int64_t* values, std::int64_t n, std::int64_t ticks_per_second,
                std::int32_t* out);

// out = a <op> b for Float64 or Int64; either side may be a broadcast scalar.
// Comparison output is one byte per element. `out` is 64-byte aligned. Returns false when the active
// backend has no kernel for the combination. `op` is a simd::Op.
bool elementwise(int op, bool integer, const void* a, bool a_scalar, const void* b, bool b_scalar,
                 std::int64_t n, void* out);

// An expression over float64 values, computed a cache-sized block at a time
// so that nothing in between is written to memory. Operands are numbered:
// the columns, then the scalars, then the results of the steps in order.
struct Expression {
  struct Column {
    const void* data;
    bool integer;  // int64, converted to float64
    // Row i has data[rows[i]], NaN if rows[i] is -1; null: data[i].
    const std::int64_t* rows = nullptr;
  };
  struct Step {
    int op;  // a simd::Op; a comparison only as the last step
    int a, b;
  };
  std::vector<Column> columns;
  std::vector<double> scalars;
  std::vector<Step> steps;
  std::int64_t n = 0;
  const std::uint8_t* mask = nullptr;  // for scans: the rows to use
};
constexpr int kMaxExpressionSteps = 16;
constexpr int kMaxExpressionColumns = 16;

// Writes the last step to `out`: n float64, or n bytes for a comparison.
// 64-byte aligned. False when the active backend lacks a kernel.
bool evaluate(const Expression& e, void* out);

// Scans take an expression without steps too: its one column.
//
// Sum, minimum or maximum of the values that are not NaN. Without a mask the
// sum has the bits of nansum on the evaluated column.
bool scan(const Expression& e, Agg op, Reduced& total);
// The same for a lone int64 column, whose rows must not be -1. The sum wraps.
bool scan_int(const Expression& e, Agg op, std::int64_t& value, std::int64_t& count);
// Sum, Mean, Min or Max of every expression (which share n) by int64 key, for
// the rows that `mask` keeps (null: all). `groups` gets the keys that occur,
// ascending, and out[c] one 8-byte value for each: int64 for a lone int64
// column under Sum, Min and Max, else float64. False when the keys span more
// than a small table.
bool group_scan(Agg op, const std::int64_t* keys, const std::int64_t* key_rows, const std::uint8_t* mask,
                std::int64_t n, const std::vector<Expression>& values, Buffer& groups, std::vector<Buffer>& out);

}  // namespace turbopan::algo
