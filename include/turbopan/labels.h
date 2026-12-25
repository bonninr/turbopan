// Kernels over group numbers (labels: int64, negative for a row without a
// group) and over rows of several columns.
#pragma once

#include <cstdint>
#include <vector>

#include "turbopan/algo.h"

namespace turbopan::algo {

// out[i] = the sum of (label + lift) * stride over the columns; with
// pass_missing, -1 where a label is negative.
struct LabelColumn {
  const std::int64_t* labels;
  std::int64_t stride;
  std::int64_t lift;
};
void combine_labels(const std::vector<LabelColumn>& columns, std::int64_t n, bool pass_missing, std::int64_t* out);

// The reverse: the label of every column for ids below 2^52; -1 in all of them for -1.
void split_labels(const std::int64_t* ids, std::int64_t n, const std::vector<std::int64_t>& sizes,
                  const std::vector<std::int64_t*>& out);

// Numbers the runs of equal values in a column that never falls, and tells the
// first row of each. -1 if it falls or a value is NaN.
std::int64_t number_runs(KeyKind kind, const void* values, std::int64_t n, std::int64_t* codes, Buffer& first_rows);

// The number of every row in its group: 0, 1 ... or, if `down`, ... 1, 0; -1
// without a group.
void number_in_group(const std::int64_t* labels, std::int64_t n, std::int64_t ngroups, bool down, std::int64_t* out);

// Marks the first (or last) `most` rows of every group.
void ends_of_groups(const std::int64_t* labels, std::int64_t n, std::int64_t ngroups, std::int64_t most, bool last,
                    std::uint8_t* out);

// How many distinct values each group has, missing ones left out. The kind may
// be Code.
void group_nunique(const std::int64_t* labels, std::int64_t n, std::int64_t ngroups, KeyKind kind, const void* values,
                   std::int64_t* out);

// Marks the rows that repeat another one in all columns: all but the first of
// equal rows, all but the last, or all of them. Missing values are equal.
// False when there are too many rows.
enum class Repeats { ButFirst, ButLast, All };
struct RowColumn {
  KeyKind kind;  // may be Code
  const void* values;
};
bool repeated_rows(const std::vector<RowColumn>& columns, std::int64_t n, Repeats keep, std::uint8_t* out);

}  // namespace turbopan::algo
