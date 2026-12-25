// Aggregation of columns by group label.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "cells.h"
#include "clusters.h"
#include "lanes.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// The rows of columns that share their labels. With many groups they are
// dealt out by label range first, once for all columns, so that the cells of a
// range stay in cache.
class LabelledRows {
 public:
  LabelledRows(const i64* labels, i64 n, i64 ngroups) : labels_(labels), n_(n), ngroups_(ngroups) {
    if (ngroups <= kOneTable || n <= kGrain) return;
    while (shift_ < kLocalBits && ((ngroups - 1) >> shift_) >= 1024) ++shift_;
    const i64 ranges = ((ngroups - 1) >> shift_) + 1;
    if (ranges >= Clusters::kMax) return;
    clustered_ = true;
    std::atomic<bool> outside{false};
    clusters_.assign_ranges(n, ranges + 1, [&](i64 lo, i64 hi, Clusters::Part* part) {
      i64 over = 0;
      for (i64 i = lo; i < hi; ++i) {
        const i64 g = labels[i];
        over |= ngroups - 1 - g;  // negative for a label that is too large
        part[i - lo] = static_cast<Clusters::Part>(static_cast<u64>(g) < static_cast<u64>(ngroups) ? g >> shift_ : ranges);
      }
      if (over < 0) outside.store(true, std::memory_order_relaxed);
    });
    ok_ = !outside.load();
    if (ok_) local_ = clusters_.scatter<Local>([&](i64 i) { return labels[i] & ((i64{1} << shift_) - 1); });
  }

  i64 size() const { return n_; }
  i64 groups() const { return ngroups_; }
  const i64* labels() const { return labels_; }

  // Calls emit(group, cell) once for every group. False when a label is not
  // below the number of groups.
  template <class Cell, class V, class Emit>
  bool aggregate(const V* values, Emit&& emit) const {
    if (!ok_) return false;
    if (clustered_) return by_range<Cell>(values, emit);
    return by_table<Cell, 1>([values](Cell* cell, i64 i) { feed(*cell, values[i]); }, [&](i64 g, const Cell* cell) { emit(g, *cell); });
  }

  // The same for several columns at once: emit(group, pair, cell of the pair).
  // Only where `one_table`.
  bool one_table() const { return ok_ && !clustered_; }
  template <class Cell, size_t P, class Emit>
  bool aggregate(const Lanes& at, Emit&& emit) const {
    return by_table<Cell, P>(
        [&at](Cell* cells, i64 i) {
          for (size_t p = 0; p < P; ++p) cells[p].add(at.load(p, i));
        },
        [&](i64 g, const Cell* cells) {
          for (size_t p = 0; p < P; ++p) emit(g, p, cells[p]);
        });
  }

 private:
  using Local = std::uint16_t;
  static constexpr int kLocalBits = 16;
  static constexpr i64 kOneTable = i64{1} << 15;  // groups whose cells one core can keep near

  // One table per chunk of the rows, merged in row order; P cells for a group.
  // feed(cells of the row's group, row), emit(group, its cells).
  template <class Cell, size_t P, class Feed, class Emit>
  bool by_table(Feed&& feed, Emit&& emit) const {
    const int chunks = chunk_count(n_, std::max(kGrain, 4 * ngroups_));
    std::vector<std::vector<Cell>> tables(static_cast<size_t>(chunks));
    std::atomic<bool> outside{false};
    run_chunks(chunks, n_, [&](int t, i64 lo, i64 hi) {
      std::vector<Cell> table(static_cast<size_t>(ngroups_) * P);
      Cell* cells = table.data();
      constexpr i64 kStep = 1024;
      for (; lo < hi; lo += kStep) {
        const i64 end = std::min(hi, lo + kStep);
        i64 over = 0;
        for (i64 i = lo; i < end; ++i) over |= ngroups_ - 1 - labels_[i];
        if (over < 0) return outside.store(true, std::memory_order_relaxed);
        for (i64 i = lo; i < end; ++i)
          if (labels_[i] >= 0) feed(cells + static_cast<size_t>(labels_[i]) * P, i);
      }
      tables[static_cast<size_t>(t)] = std::move(table);
    });
    if (outside.load()) return false;
    run_chunks(chunk_count(ngroups_), ngroups_, [&](int, i64 lo, i64 hi) {
      for (i64 g = lo; g < hi; ++g) {
        Cell* total = tables[0].data() + static_cast<size_t>(g) * P;
        for (size_t t = 1; t < tables.size(); ++t)
          for (size_t p = 0; p < P; ++p) total[p].merge(tables[t][static_cast<size_t>(g) * P + p]);
        emit(g, total);
      }
    });
    return true;
  }

  template <class Cell, class V, class Emit>
  bool by_range(const V* values, Emit&& emit) const {
    const Buffer dealt = clusters_.scatter<V>([values](i64 i) { return values[i]; });
    const V* v = static_cast<const V*>(dealt.data());
    const auto* local = static_cast<const Local*>(local_.data());
    parallel_run(static_cast<int>(clusters_.count - 1), [&](int r) {
      const i64 first = static_cast<i64>(r) << shift_;
      std::vector<Cell> cells(static_cast<size_t>(std::min(ngroups_ - first, i64{1} << shift_)));
      const i64 lo = clusters_.start[static_cast<size_t>(r)], hi = clusters_.start[static_cast<size_t>(r) + 1];
      for (i64 k = lo; k < hi; ++k) feed(cells[local[k]], v[k]);
      for (size_t g = 0; g < cells.size(); ++g) emit(first + static_cast<i64>(g), cells[g]);
    });
    return true;
  }

  const i64* labels_;
  i64 n_, ngroups_;
  bool clustered_ = false, ok_ = true;
  int shift_ = 12;
  Clusters clusters_;  // by label range; the last one takes the negative labels
  Buffer local_;       // Local per stream position: the label inside its range
};

// First (Last: last) valid value of every group, scanning from the front
// (back) until each group has one: with few groups that is a short prefix.
// False when it takes more than an eighth of the rows, or a label is out of
// range. Found groups count 1.
template <bool Last, class V>
bool group_edge(const LabelledRows& rows, const V* values, V* out, i64* counts) {
  const i64 n = rows.size(), ngroups = rows.groups(), stop = n / 8;
  const i64* labels = rows.labels();
  std::vector<std::uint8_t> seen(static_cast<size_t>(ngroups), 0);
  i64 left = ngroups;
  for (i64 k = 0; k < stop && left > 0; ++k) {
    const i64 i = Last ? n - 1 - k : k;
    const i64 g = labels[i];
    if (g >= ngroups) return false;
    if (g < 0 || seen[static_cast<size_t>(g)]) continue;
    const V x = values[i];
    if constexpr (std::is_floating_point_v<V>) {
      if (x != x) continue;
    }
    seen[static_cast<size_t>(g)] = 1;
    out[g] = x;
    --left;
  }
  if (left > 0) return false;
  std::fill(counts, counts + ngroups, i64{1});
  return true;
}

// Sums, means and variances of float64 columns, several at once.
bool aggregate_lanes(Agg op, const LabelledRows& rows, const Lanes& at, i64 min_count, int ddof, i64* counts) {
  bool ok = false;
  with_pairs(at.pairs, [&](auto pairs) {
    constexpr size_t P = decltype(pairs)::value;
    const auto put = [&](i64 g, size_t p, Two n, Two result) {
      at.store(p, g, result);
      // the last column may stand for both of its pair
      counts[(at.out[2 * p] - at.out[0]) + g] = static_cast<i64>(n.first());
      counts[(at.out[2 * p + 1] - at.out[0]) + g] = static_cast<i64>(n.second());
    };
    const Two nan(kNaN), least(static_cast<double>(min_count)), zero(0.0), free(static_cast<double>(ddof));
    if (op == Agg::Sum) {
      ok = rows.aggregate<SumTwo<false>, P>(at, [&](i64 g, size_t p, const SumTwo<false>& c) { put(g, p, c.n, pick(c.n >= least, c.s, nan)); });
    } else if (op == Agg::Mean) {
      ok = rows.aggregate<SumTwo<true>, P>(at, [&](i64 g, size_t p, const SumTwo<true>& c) { put(g, p, c.n, pick(c.n > zero, c.s / c.n, nan)); });
    } else {
      ok = rows.aggregate<VarTwo, P>(at, [&](i64 g, size_t p, const VarTwo& c) {
        const Two var = pick(c.n > free, c.m2 / (c.n - free), nan);
        put(g, p, c.n, op == Agg::Std ? root(var) : var);
      });
    }
  });
  return ok;
}

template <class V>
bool aggregate_column(Agg op, const LabelledRows& rows, const V* values, i64 min_count, int ddof, void* out,
                      i64* counts) {
  constexpr bool kFloat = std::is_floating_point_v<V>;
  V* ov = static_cast<V*>(out);
  double* od = static_cast<double*>(out);
  const i64 need = kFloat ? std::max<i64>(1, min_count) : 1;
  const V none = kFloat ? static_cast<V>(kNaN) : V{0};
  const auto pick = [&](i64 g, const auto& c) {
    counts[g] = c.n;
    ov[g] = c.n >= need ? c.v : none;
  };
  switch (op) {
    case Agg::Sum:
      if constexpr (kFloat) {
        return rows.aggregate<SumCell>(values, [&](i64 g, const SumCell& c) {
          counts[g] = c.n;
          od[g] = c.n >= min_count ? c.s : kNaN;
        });
      } else {
        return rows.aggregate<IntSumCell>(values, [&](i64 g, const IntSumCell& c) {
          counts[g] = c.n;
          ov[g] = static_cast<i64>(c.s);
        });
      }
    case Agg::Mean:
      return rows.aggregate<MeanCell>(values, [&](i64 g, const MeanCell& c) {
        counts[g] = c.n;
        od[g] = c.n > 0 ? c.s / static_cast<double>(c.n) : kNaN;
      });
    case Agg::Min: return rows.aggregate<MinCell<V>>(values, pick);
    case Agg::Max: return rows.aggregate<MaxCell<V>>(values, pick);
    case Agg::First:
      return (need == 1 && group_edge<false>(rows, values, ov, counts)) || rows.aggregate<FirstCell<V>>(values, pick);
    case Agg::Last:
      return (need == 1 && group_edge<true>(rows, values, ov, counts)) || rows.aggregate<LastCell<V>>(values, pick);
    default:
      return rows.aggregate<VarCell>(values, [&](i64 g, const VarCell& c) {
        counts[g] = c.n;
        const double var = c.n > ddof ? c.m2 / static_cast<double>(c.n - ddof) : kNaN;
        od[g] = op == Agg::Std ? std::sqrt(var) : var;
      });
  }
}

}  // namespace

bool group_agg(Agg op, const i64* labels, i64 n, i64 ngroups, const void* values, bool is_float, i64 cols,
               i64 min_count, int ddof, void* out, i64* counts) {
  if (ngroups <= 0) return std::all_of(labels, labels + n, [](i64 g) { return g < 0; });
  const LabelledRows rows(labels, n, ngroups);
  if (is_float && cols > 1 && rows.one_table() && (op == Agg::Sum || op == Agg::Mean || op == Agg::Var || op == Agg::Std)) {
    for (i64 c = 0; c < cols; c += kLanes) {
      const Lanes at(static_cast<const double*>(values) + c * n, n, static_cast<double*>(out) + c * ngroups, ngroups, std::min(kLanes, cols - c));
      if (!aggregate_lanes(op, rows, at, min_count, ddof, counts + c * ngroups)) return false;
    }
    return true;
  }
  for (i64 c = 0; c < cols; ++c) {
    void* o = static_cast<i64*>(out) + c * ngroups;
    i64* k = counts + c * ngroups;
    const bool ok = is_float
                        ? aggregate_column(op, rows, static_cast<const double*>(values) + c * n, min_count, ddof, o, k)
                        : aggregate_column(op, rows, static_cast<const i64*>(values) + c * n, min_count, ddof, o, k);
    if (!ok) return false;
  }
  return true;
}

}  // namespace turbopan::algo
