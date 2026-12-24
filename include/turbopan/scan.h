// Scans: one pass over columns that filters, finds the rows of a joined frame,
// computes and aggregates, a cache-sized block at a time, so that nothing in
// between goes to memory.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "turbopan/algo.h"
#include "turbopan/packed.h"

namespace turbopan::algo {

// A float64 or int64 column of a scan. Item i is data[i]; or data[rows[i]]; or
// data[r] for the row r that join number `join` finds for row i. A row of -1
// gives NaN.
struct Column {
  const void* data = nullptr;
  bool integer = false;
  const std::int64_t* rows = nullptr;
  const Narrow* narrow = nullptr;  // the items of `data` once more
  int join = -1;
  const ByKey* by_key = nullptr;  // and once more, by the keys of the join
};

// Steps over float64 values; int64 columns are converted. Operands are
// numbered: the columns, then the scalars, then the results of the steps in
// order. Without steps it is its one column, which keeps its type.
struct Expression {
  struct Step {
    int op;  // a simd::Op; a comparison only as the last step
    int a, b;
  };
  std::vector<Column> columns;
  std::vector<double> scalars;
  std::vector<Step> steps;
};
constexpr int kMaxExpressionSteps = 16;
constexpr int kMaxExpressionColumns = 16;

// One thing asked of a row: `column op bound`, or an expression that ends in a
// comparison, or a byte that is not 0.
struct Condition {
  Column column;
  const Codes* codes = nullptr;  // of the items of column.data
  int op = 0;
  std::int64_t whole = 0;  // the bound, if the column and the bound are integers
  double bound = 0;
  bool is_whole = false;
  std::optional<Expression> expression;
  const std::uint8_t* mask = nullptr;
};

// Conditions put together. The program pushes them by number; And, Or and Not
// replace the last results.
struct Clause {
  enum { kAnd = -1, kOr = -2, kNot = -3 };
  std::vector<Condition> conditions;
  std::vector<int> program;
};

// The one row of another frame whose key is the item of `key`.
struct Join {
  Column key;  // int64
  const Lookup* table = nullptr;
  bool required = false;  // whether a row without a match is left out
};

struct Scan {
  std::int64_t n = 0;
  std::vector<Join> joins;     // the key of one may come from an earlier one
  std::vector<Clause> where;  // all of them hold for a row that is kept
};

// Every function returns false (or -1) when it does not take the scan.

// The number of rows kept; with `out`, also n bytes: 1 for those rows, else 0.
std::int64_t keep_rows(const Scan& scan, std::uint8_t* out = nullptr);

// The numbers of the rows kept, ascending, or with `join` those of the rows
// that this join finds for them. False when it does not take the scan.
bool list_rows(const Scan& scan, int join, Buffer& rows);

// About which share of the rows is kept: 0 to 1, by a few blocks from all over.
double kept_share(const Scan& scan);

// Writes an expression for all n rows of a scan without joins or clauses: n
// float64, or n bytes for a comparison. 64-byte aligned.
bool evaluate(const Expression& e, std::int64_t n, void* out);

struct Output {
  Expression value;
  Agg op;
};
struct Total {
  double value = 0;
  std::int64_t whole = 0;  // the value for a lone int64 column
  std::int64_t count = 0;  // values that were not NaN
};
// Sum (integers wrap), Min or Max of every output. Without clauses a sum has
// the bits of nansum on the column.
bool reduce(const Scan& scan, const std::vector<Output>& outputs, std::vector<Total>& totals);

// Sum, Mean, Min, Max, First or Last of every output by int64 key. `groups`
// gets the keys that occur, ascending, and out[c] one 8-byte value for each:
// int64 for a lone int64 column (but float64 for Mean), else float64. False
// when the keys span more than a small table.
bool group(const Scan& scan, const Column& key, const std::vector<Output>& outputs, Buffer& groups,
           std::vector<Buffer>& out);

// First or Last by key of columns, in the stable order of another one, NaN
// last. A NaN among the values is passed over. Output as from group().
struct Order {
  Column column;
  const Codes* codes = nullptr;
  bool ascending = true;
};
bool group_in_order(const Scan& scan, const Column& key, const Order& order, bool last,
                    const std::vector<Column>& values, Buffer& groups, std::vector<Buffer>& out);

// The first k rows in the stable order of a column, NaN last. False when
// fewer than k are not NaN, or when k is too large for it without `codes`,
// which may be null.
bool first_in_order(const void* values, bool integer, std::int64_t n, const Codes* codes, bool ascending,
                    std::int64_t k, std::int64_t* rows);

}  // namespace turbopan::algo
