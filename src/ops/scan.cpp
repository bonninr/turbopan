// What scans give: counts, columns, totals, groups and first rows.
#include <atomic>
#include <memory>
#include <utility>

#include "cells.h"
#include "rows.h"
#include "sum_blocks.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

bool known(const Scan& s, const Column& c) { return c.join < static_cast<int>(s.joins.size()); }

bool compares(const Expression& e) { return !e.steps.empty() && simd::compares(e.steps.back().op); }

// A lone int64 column, which keeps its type.
bool whole(const Expression& e) { return e.steps.empty() && e.columns[0].integer; }

// The outputs' plans; empty if one of them cannot be done.
std::vector<Plan> plans_of(const Scan& scan, const std::vector<Output>& outputs) {
  std::vector<Plan> plans;
  plans.reserve(outputs.size());
  for (const Output& o : outputs) {
    plans.emplace_back(o.value);
    bool fine = plans.back().ok && !compares(o.value);
    for (const Column& c : o.value.columns) fine = fine && known(scan, c);
    if (!fine) return {};
  }
  return plans;
}

}  // namespace

i64 keep_rows(const Scan& scan, std::uint8_t* out) {
  const Asked asked(scan);
  if (!asked.ok) return -1;
  const int parts = block_parts(scan.n);
  std::vector<i64> counts(static_cast<size_t>(parts), 0);
  run_blocks(scan.n, parts, [&](int t, i64 first, i64 last) {
    Rows rows(asked);
    i64 count = 0;
    for (i64 b = first; b < last; ++b) {
      count += rows.go(b);
      if (!out) continue;
      std::uint8_t* to = out + rows.start();
      if (rows.all() || !rows.count()) {
        std::memset(to, rows.count() ? 1 : 0, static_cast<size_t>(rows.length()));
        continue;
      }
      const Bits& bits = rows.bits();
      for (i64 i = 0; i < rows.length(); i += 8) {
        const u64 byte = bits.word[i / 64] >> (i % 64) & 0xFF;
        // Bit k to byte k: seven shifted copies, and bit 7 by itself.
        const u64 eight = ((byte & 0x7F) * 0x0002040810204081ull & 0x0001010101010101ull) | byte >> 7 << 56;
        std::memcpy(to + i, &eight, static_cast<size_t>(std::min<i64>(8, rows.length() - i)));
      }
    }
    counts[static_cast<size_t>(t)] = count;
  });
  i64 total = 0;
  for (const i64 c : counts) total += c;
  return total;
}

bool list_rows(const Scan& scan, int join, Buffer& out) {
  const Asked asked(scan);
  if (!asked.ok || join >= static_cast<int>(scan.joins.size())) return false;
  const int parts = block_parts(scan.n);
  std::vector<Buffer> found(static_cast<size_t>(parts));
  std::vector<i64> counts(static_cast<size_t>(parts), 0);
  run_blocks(scan.n, parts, [&](int t, i64 first, i64 last) {
    Rows rows(asked);
    Buffer& mine = found[static_cast<size_t>(t)];
    mine = make<i64>((last - first) * kBlock);  // only the start of it is touched
    i64* to = as<i64>(mine);
    for (i64 b = first; b < last; ++b) {
      const i64 count = rows.go(b);
      if (!count) continue;
      rows.numbers(join, to);
      to += count;
    }
    counts[static_cast<size_t>(t)] = to - as<i64>(mine);
  });
  std::vector<i64> start(static_cast<size_t>(parts) + 1, 0);
  for (size_t t = 0; t < counts.size(); ++t) start[t + 1] = start[t] + counts[t];
  out = make<i64>(start.back());
  parallel_run(parts, [&](int t) {
    const auto k = static_cast<size_t>(t);
    if (counts[k]) std::memcpy(as<i64>(out) + start[k], found[k].data(), static_cast<size_t>(counts[k]) * 8);
  });
  return true;
}

double kept_share(const Scan& scan) {
  const Asked asked(scan);
  const i64 blocks = (scan.n + kBlock - 1) / kBlock, tried = std::min<i64>(blocks, 16);
  if (!asked.ok || !blocks) return 1;
  Rows rows(asked);
  i64 kept = 0, seen = 0;
  for (i64 k = 0; k < tried; ++k) {
    kept += rows.go(tried > 1 ? (blocks - 1) * k / (tried - 1) : 0);
    seen += rows.length();
  }
  return static_cast<double>(kept) / static_cast<double>(seen);
}

bool evaluate(const Expression& e, i64 n, void* out) {
  const Plan plan(e);
  if (!plan.ok || e.steps.empty()) return false;
  const Scan scan{n, {}, {}};
  const Asked asked(scan);
  const bool cmp = compares(e), stream = !cmp && n * 8 * static_cast<i64>(e.columns.size() + 1) > last_cache_bytes();
  run_blocks(n, block_parts(n, i64{64} * kBlock), [&](int, i64 first, i64 last) {
    Rows rows(asked);
    Evaluator values(e, plan);
    for (i64 b = first; b < last; ++b) {
      const i64 m = rows.go(b);
      std::byte* to = static_cast<std::byte*>(out) + rows.start() * (cmp ? 1 : 8);
      if (stream && m == kBlock) stream_lines(to, values.run(rows), kBlock / 8);
      else values.run(rows, to);
    }
    if (stream) stream_fence();
  });
  return true;
}

// ---------------------------------------------------------------------------
// Totals
// ---------------------------------------------------------------------------
namespace {

// One output of a scan in one thread.
struct Folding {
  Evaluator values;
  double best;
  u64 sum = 0;
  i64 least = std::numeric_limits<i64>::max(), most = std::numeric_limits<i64>::min(), count = 0;
};

void fold_floats(Agg op, const double* v, i64 n, Folding& f, double* block_sum) {
  const auto& loops = simd::loops();
  if (op == Agg::Sum) {
    *block_sum = sum_block(loops.sum, v, n, f.count);
    return;
  }
  const bool min = op == Agg::Min;
  if (const double s = loops.sum(v, n); s == s) {
    const double x = min ? loops.min(v, n) : loops.max(v, n);
    f.best = min ? std::min(f.best, x) : std::max(f.best, x);
    f.count += n;
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    if (v[i] != v[i]) continue;
    f.best = min ? std::min(f.best, v[i]) : std::max(f.best, v[i]);
    ++f.count;
  }
}

void fold_ints(Agg op, const i64* v, i64 n, Folding& f) {
  if (op == Agg::Sum)
    for (i64 i = 0; i < n; ++i) f.sum += static_cast<u64>(v[i]);
  else if (op == Agg::Min)
    for (i64 i = 0; i < n; ++i) f.least = std::min(f.least, v[i]);
  else
    for (i64 i = 0; i < n; ++i) f.most = std::max(f.most, v[i]);
  f.count += n;
}

}  // namespace

bool reduce(const Scan& scan, const std::vector<Output>& outputs, std::vector<Total>& totals) {
  const Asked asked(scan);
  const std::vector<Plan> plans = plans_of(scan, outputs);
  if (!asked.ok || plans.empty()) return false;
  for (const Output& o : outputs)
    if (o.op != Agg::Sum && o.op != Agg::Min && o.op != Agg::Max) return false;
  const size_t width = outputs.size();
  const i64 blocks = (scan.n + kBlock - 1) / kBlock;
  std::vector<double> sums(static_cast<size_t>(blocks) * width);  // added up in the order of the blocks
  const int parts = block_parts(scan.n);
  std::vector<std::vector<Folding>> found(static_cast<size_t>(parts));
  run_blocks(scan.n, parts, [&](int t, i64 first, i64 last) {
    std::vector<Folding>& mine = found[static_cast<size_t>(t)];
    for (size_t c = 0; c < width; ++c)
      mine.push_back({Evaluator(outputs[c].value, plans[c]), outputs[c].op == Agg::Min ? kInf : -kInf});
    Rows rows(asked);
    alignas(64) i64 stage[kBlock];
    for (i64 b = first; b < last; ++b) {
      const i64 count = rows.go(b);
      if (!count) continue;
      for (size_t c = 0; c < width; ++c) {
        const Output& o = outputs[c];
        if (whole(o.value)) fold_ints(o.op, rows.ints(o.value.columns[0], stage), count, mine[c]);
        else fold_floats(o.op, mine[c].values.run(rows), count, mine[c], &sums[static_cast<size_t>(b) * width + c]);
      }
    }
  });
  totals.assign(width, {});
  for (size_t c = 0; c < width; ++c) {
    Total& total = totals[c];
    const Agg op = outputs[c].op;
    if (op == Agg::Sum && !whole(outputs[c].value)) {
      SumCell sum;
      for (i64 b = 0; b < blocks; ++b) sum.add_raw(sums[static_cast<size_t>(b) * width + c]);
      total.value = sum.s;
    } else {
      total.value = op == Agg::Min ? kInf : -kInf;
    }
    u64 wrapped = 0;
    i64 least = std::numeric_limits<i64>::max(), most = std::numeric_limits<i64>::min();
    for (const auto& mine : found) {
      if (mine.empty()) continue;
      const Folding& f = mine[c];
      if (op == Agg::Min) total.value = std::min(total.value, f.best);
      if (op == Agg::Max) total.value = std::max(total.value, f.best);
      wrapped += f.sum, least = std::min(least, f.least), most = std::max(most, f.most);
      total.count += f.count;
    }
    total.whole = op == Agg::Sum ? static_cast<i64>(wrapped) : op == Agg::Min ? least : most;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Groups
// ---------------------------------------------------------------------------
namespace {

constexpr i64 kMostGroups = i64{1} << 15;

// Keys in [base, base + span) have a slot each in a table.
struct Slots {
  u64 base = 0;
  i64 span = 0;
  bool sure = false;  // no key lies outside
};

// The place of each key kept, relative to the table. False if one is outside.
class Keys {
 public:
  Keys(const Column& column, const Slots& slots) : column_(column), slots_(slots) {}

  bool read(Rows& rows, std::uint32_t* out) {
    const i64 count = rows.count();
    const Narrow* packed = column_.narrow;
    if (packed && !column_.rows && column_.join < 0 && packed->holds(rows.start()) && slots_.sure) {
      const auto from = static_cast<i64>(slots_.base);
      if (rows.all()) {
        packed->offsets(rows.start(), count, from, out);
        return true;
      }
      std::uint32_t whole[kBlock];
      packed->offsets(rows.start(), rows.length(), from, whole);
      const std::uint16_t* at = rows.places();
      for (i64 k = 0; k < count; ++k) out[k] = whole[at[k]];
      return true;
    }
    const i64* keys = rows.ints(column_, stage_);
    u64 most = 0;
    for (i64 k = 0; k < count; ++k) {
      const u64 slot = static_cast<u64>(keys[k]) - slots_.base;
      most = std::max(most, slot);
      out[k] = static_cast<std::uint32_t>(slot);
    }
    return most < static_cast<u64>(slots_.span);
  }

 private:
  const Column& column_;
  const Slots& slots_;
  alignas(64) i64 stage_[kBlock];
};

// Tries `work` with a table for the range of the keys: a guess from a sample
// first, then measured. False if the range is too large.
template <class Work>
bool with_slots(const Scan& scan, const Asked& asked, const Column& key, Work&& work) {
  const auto fits = [](i64 lo, i64 hi, i64 pad, Slots& slots) {
    const u64 width = static_cast<u64>(hi) - static_cast<u64>(lo);
    if (width >= static_cast<u64>(kMostGroups)) return false;
    slots.base = static_cast<u64>(lo) - static_cast<u64>(pad);
    slots.span = static_cast<i64>(width) + 1 + 2 * pad;
    return true;
  };
  Slots slots;
  if (key.narrow && key.narrow->integer() && !key.rows) {  // bounds of the whole column
    slots.sure = true;
    return fits(key.narrow->least(), key.narrow->most(), 0, slots) && work(slots);
  }
  if (key.join >= 0) {  // of the whole column, which is shorter than the scan as a rule
    const i64* v = static_cast<const i64*>(key.data);
    const i64 n = scan.joins[static_cast<size_t>(key.join)].table->size();
    if (n > 0 && n <= scan.n) {
      const auto [lo, hi] = std::minmax_element(v, v + n);
      if (fits(*lo, *hi, 0, slots)) {
        slots.sure = true;
        return work(slots);
      }
    }
  } else {
    const i64* v = static_cast<const i64*>(key.data);
    const auto item = [&](i64 i) { return v[key.rows ? key.rows[i] : i]; };
    i64 lo = item(0), hi = lo;
    const i64 stride = std::max<i64>(1, scan.n / 1024);
    for (i64 i = 0; i < scan.n; i += stride) lo = std::min(lo, item(i)), hi = std::max(hi, item(i));
    if (!fits(lo, hi, static_cast<i64>((static_cast<u64>(hi) - static_cast<u64>(lo)) / 8 + 8), slots)) return false;
    if (work(slots)) return true;
  }
  const int parts = block_parts(scan.n);
  constexpr i64 kMost = std::numeric_limits<i64>::max(), kLeast = std::numeric_limits<i64>::min();
  std::vector<std::pair<i64, i64>> ends(static_cast<size_t>(parts), {kMost, kLeast});
  run_blocks(scan.n, parts, [&](int t, i64 first, i64 last) {
    Rows rows(asked);
    alignas(64) i64 stage[kBlock];
    auto [lo, hi] = ends[static_cast<size_t>(t)];
    for (i64 b = first; b < last; ++b) {
      const i64 count = rows.go(b);
      if (!count) continue;
      const i64* keys = rows.ints(key, stage);
      for (i64 k = 0; k < count; ++k) lo = std::min(lo, keys[k]), hi = std::max(hi, keys[k]);
    }
    ends[static_cast<size_t>(t)] = {lo, hi};
  });
  i64 lo = kMost, hi = kLeast;
  for (const auto& [a, b] : ends) lo = std::min(lo, a), hi = std::max(hi, b);
  if (lo > hi) lo = hi = 0;  // no rows
  slots.sure = true;
  return fits(lo, hi, 0, slots) && work(slots);
}

// One output of a grouped scan, in one thread.
class GroupColumn {
 public:
  virtual ~GroupColumn() = default;
  // The rows kept, which belong to slots[0 ... count).
  virtual void add(Rows& rows, const std::uint32_t* slots) = 0;
  virtual void merge(const GroupColumn& later) = 0;
  virtual void write(const std::vector<i64>& present, void* out) const = 0;
};

template <class Cell, class V>
class GroupCells final : public GroupColumn {
 public:
  GroupCells(const Output& o, const Plan& plan, i64 span)
      : o_(o), values_(o.value, plan), cells_(static_cast<size_t>(span)) {}

  void add(Rows& rows, const std::uint32_t* slots) override {
    const V* v = nullptr;
    alignas(64) i64 stage[kBlock];
    if constexpr (std::is_same_v<V, double>) v = values_.run(rows);
    else v = rows.ints(o_.value.columns[0], stage);
    Cell* cells = cells_.data();
    const i64 count = rows.count();
    for (i64 k = 0; k < count; ++k) feed(cells[slots[k]], v[k]);
  }

  void merge(const GroupColumn& later) override {
    const auto& other = static_cast<const GroupCells&>(later).cells_;
    for (size_t g = 0; g < cells_.size(); ++g) cells_[g].merge(other[g]);
  }

  void write(const std::vector<i64>& present, void* out) const override {
    for (size_t k = 0; k < present.size(); ++k) {
      const Cell& c = cells_[static_cast<size_t>(present[k])];
      if constexpr (std::is_same_v<Cell, SumCell>)
        static_cast<double*>(out)[k] = o_.op == Agg::Sum ? c.s : c.n > 0 ? c.s / static_cast<double>(c.n) : kNaN;
      else if constexpr (std::is_same_v<Cell, IntSumCell>)
        static_cast<i64*>(out)[k] = static_cast<i64>(c.s);
      else if constexpr (std::is_same_v<V, double>)
        static_cast<double*>(out)[k] = c.n > 0 ? c.v : kNaN;
      else
        static_cast<i64*>(out)[k] = c.v;
    }
  }

 private:
  const Output& o_;
  Evaluator values_;
  std::vector<Cell> cells_;
};

std::unique_ptr<GroupColumn> group_column(const Output& o, const Plan& plan, i64 span) {
  const auto make = [&]<template <class> class Cell>() -> std::unique_ptr<GroupColumn> {
    if (whole(o.value)) return std::make_unique<GroupCells<Cell<i64>, i64>>(o, plan, span);
    return std::make_unique<GroupCells<Cell<double>, double>>(o, plan, span);
  };
  switch (o.op) {
    case Agg::Sum:
      if (whole(o.value)) return std::make_unique<GroupCells<IntSumCell, i64>>(o, plan, span);
      [[fallthrough]];
    case Agg::Mean: return std::make_unique<GroupCells<SumCell, double>>(o, plan, span);
    case Agg::Min: return make.template operator()<MinCell>();
    case Agg::Max: return make.template operator()<MaxCell>();
    case Agg::First: return make.template operator()<FirstCell>();
    case Agg::Last: return make.template operator()<LastCell>();
    default: return nullptr;
  }
}

// The keys of the slots that are used, ascending.
std::vector<i64> present_slots(const std::vector<i64>& rows, const Slots& slots, Buffer& groups) {
  std::vector<i64> present;
  for (size_t g = 0; g < rows.size(); ++g)
    if (rows[g]) present.push_back(static_cast<i64>(g));
  groups = Buffer(present.size() * 8);
  for (size_t k = 0; k < present.size(); ++k)
    static_cast<i64*>(groups.data())[k] = static_cast<i64>(slots.base + static_cast<u64>(present[k]));
  return present;
}

}  // namespace

bool group(const Scan& scan, const Column& key, const std::vector<Output>& outputs, Buffer& groups,
           std::vector<Buffer>& out) {
  const Asked asked(scan);
  const std::vector<Plan> plans = plans_of(scan, outputs);
  if (!asked.ok || plans.empty() || scan.n <= 0 || !key.integer || !known(scan, key)) return false;
  for (const Output& o : outputs)
    if (o.op == Agg::Var || o.op == Agg::Std) return false;
  return with_slots(scan, asked, key, [&](const Slots& slots) {
    struct Table {
      std::vector<i64> rows;
      std::vector<std::unique_ptr<GroupColumn>> columns;
    };
    const int parts = block_parts(scan.n, std::max(kGrain, 4 * slots.span));
    std::vector<Table> tables(static_cast<size_t>(parts));
    std::atomic<bool> outside{false};
    run_blocks(scan.n, parts, [&](int t, i64 first, i64 last) {
      Table& table = tables[static_cast<size_t>(t)];
      table.rows.assign(static_cast<size_t>(slots.span), 0);
      for (size_t c = 0; c < outputs.size(); ++c) table.columns.push_back(group_column(outputs[c], plans[c], slots.span));
      i64* counts = table.rows.data();
      Rows rows(asked);
      Keys keys(key, slots);
      std::uint32_t slot[kBlock];
      for (i64 b = first; b < last && !outside.load(std::memory_order_relaxed); ++b) {
        const i64 count = rows.go(b);
        if (!count) continue;
        if (!keys.read(rows, slot)) return outside.store(true, std::memory_order_relaxed);
        for (i64 k = 0; k < count; ++k) ++counts[slot[k]];
        for (auto& c : table.columns) c->add(rows, slot);
      }
    });
    if (outside.load()) return false;
    Table& total = tables[0];
    for (size_t t = 1; t < tables.size(); ++t) {
      for (size_t g = 0; g < total.rows.size(); ++g) total.rows[g] += tables[t].rows[g];
      for (size_t c = 0; c < outputs.size(); ++c) total.columns[c]->merge(*tables[t].columns[c]);
    }
    const std::vector<i64> present = present_slots(total.rows, slots, groups);
    out.clear();
    for (const auto& c : total.columns) {
      out.emplace_back(present.size() * 8);
      c->write(present, out.back().data());
    }
    return true;
  });
}

// ---------------------------------------------------------------------------
// In the order of a column
// ---------------------------------------------------------------------------
namespace {

// The row that comes first so far (or last), by a value and then by its number.
template <class T>
struct Leader {
  T value{};
  i64 row = -1;
};

// Whether x comes before y. NaN comes last, also in a descending order.
template <class T>
bool ahead(T x, T y, bool ascending) {
  if constexpr (std::is_floating_point_v<T>) {
    if (x != x || y != y) return x == x && y != y;
  }
  return ascending ? x < y : y < x;
}

template <class T>
bool ends(const Scan& scan, const Asked& asked, const Column& key, const Order& order, bool last,
          const std::vector<Column>& values, const Slots& slots, std::vector<i64>& seen,
          std::vector<std::vector<Leader<T>>>& leaders) {
  const int parts = block_parts(scan.n, std::max(kGrain, 4 * slots.span));
  const size_t span = static_cast<size_t>(slots.span), width = values.size();
  std::vector<std::vector<i64>> present(static_cast<size_t>(parts));
  std::vector<std::vector<std::vector<Leader<T>>>> tables(static_cast<size_t>(parts));
  const auto better = [&](const Leader<T>& x, const Leader<T>& y) {
    if (y.row < 0) return x.row >= 0;
    if (x.row < 0) return false;
    if (last ? ahead(y.value, x.value, order.ascending) : ahead(x.value, y.value, order.ascending)) return true;
    if (last ? ahead(x.value, y.value, order.ascending) : ahead(y.value, x.value, order.ascending)) return false;
    return last ? x.row > y.row : x.row < y.row;
  };
  // Codes as ranks: a lower one is nearer to the row looked for.
  std::uint8_t rank[256];
  for (int c = 0; c < 256; ++c) {
    const bool nan = c == Codes::kNan;
    const int up = order.ascending || nan ? c : Codes::kNan - 1 - c;  // place in the order, NaN last
    rank[c] = static_cast<std::uint8_t>(last ? 255 - up : up);
  }
  std::atomic<bool> outside{false};
  const T* by = static_cast<const T*>(order.column.data);
  run_blocks(scan.n, parts, [&](int t, i64 first, i64 end) {
    auto& mine = tables[static_cast<size_t>(t)];
    mine.assign(width, std::vector<Leader<T>>(span));
    auto& rows_seen = present[static_cast<size_t>(t)];
    rows_seen.assign(span, 0);
    std::vector<std::uint8_t> nearest(span, 255);  // rank of the leader that is furthest behind, over all values
    Rows rows(asked);
    Keys keys(key, slots);
    std::uint32_t slot[kBlock];
    alignas(64) i64 stage[kBlock];
    for (i64 b = first; b < end && !outside.load(std::memory_order_relaxed); ++b) {
      const i64 count = rows.go(b);
      if (!count) continue;
      if (!keys.read(rows, slot)) return outside.store(true, std::memory_order_relaxed);
      const std::uint16_t* at = rows.places();
      const std::uint8_t* codes = order.codes ? order.codes->data() + rows.start() : nullptr;
      const T* ordered = nullptr;
      if (!codes) {
        if constexpr (std::is_same_v<T, double>) ordered = rows.floats(order.column, reinterpret_cast<double*>(stage));
        else ordered = rows.ints(order.column, stage);
      }
      for (i64 k = 0; k < count; ++k) {
        const size_t g = slot[k];
        rows_seen[g] = 1;
        if (codes && rank[codes[at[k]]] > nearest[g]) continue;
        const i64 row = rows.start() + at[k];
        const Leader<T> next{codes ? by[row] : ordered[k], row};
        std::uint8_t furthest = 0;
        for (size_t c = 0; c < width; ++c) {
          Leader<T>& leader = mine[c][g];
          if (better(next, leader)) {
            const Column& v = values[c];
            const bool there = v.integer || static_cast<const double*>(v.data)[row] == static_cast<const double*>(v.data)[row];
            if (there) leader = next;
          }
          if (codes) furthest = std::max(furthest, leader.row < 0 ? std::uint8_t{255} : rank[order.codes->data()[leader.row]]);
        }
        if (codes) nearest[g] = furthest;
      }
    }
  });
  if (outside.load()) return false;
  seen = std::move(present[0]);
  leaders = std::move(tables[0]);
  for (size_t t = 1; t < tables.size(); ++t) {
    for (size_t g = 0; g < span; ++g) seen[g] |= present[t][g];
    for (size_t c = 0; c < width; ++c)
      for (size_t g = 0; g < span; ++g)
        if (better(tables[t][c][g], leaders[c][g])) leaders[c][g] = tables[t][c][g];
  }
  return true;
}

}  // namespace

bool group_in_order(const Scan& scan, const Column& key, const Order& order, bool last,
                    const std::vector<Column>& values, Buffer& groups, std::vector<Buffer>& out) {
  const Asked asked(scan);
  const auto plain = [](const Column& c) { return !c.rows && c.join < 0; };
  if (!asked.ok || scan.n <= 0 || !key.integer || !known(scan, key) || !plain(order.column) || values.empty()) return false;
  for (const Column& v : values)
    if (!plain(v)) return false;
  return with_slots(scan, asked, key, [&](const Slots& slots) {
    const auto run = [&]<class T>(T) {
      std::vector<i64> seen;
      std::vector<std::vector<Leader<T>>> leaders;
      if (!ends<T>(scan, asked, key, order, last, values, slots, seen, leaders)) return false;
      const std::vector<i64> present = present_slots(seen, slots, groups);
      out.clear();
      for (size_t c = 0; c < values.size(); ++c) {
        out.emplace_back(present.size() * 8);
        for (size_t k = 0; k < present.size(); ++k) {
          const i64 row = leaders[c][static_cast<size_t>(present[k])].row;
          if (values[c].integer) static_cast<i64*>(out.back().data())[k] = static_cast<const i64*>(values[c].data)[row];
          else static_cast<double*>(out.back().data())[k] = row < 0 ? kNaN : static_cast<const double*>(values[c].data)[row];
        }
      }
      return true;
    };
    return order.column.integer ? run(i64{}) : run(double{});
  });
}

bool first_in_order(const void* values, bool integer, i64 n, const Codes& codes, bool ascending, i64 k, i64* rows) {
  if (k <= 0 || k > n || codes.size() != n) return false;
  // The codes that hold the first k values.
  i64 held = 0;
  int least = ascending ? 0 : Codes::kNan - 1, most = least;
  for (int step = 0; step < Codes::kNan && held < k; ++step) {
    const int c = ascending ? step : Codes::kNan - 1 - step;
    held += codes.count(c);
    if (ascending) most = c;
    else least = c;
  }
  if (held < k) return false;
  const int parts = block_parts(n);
  const auto run = [&]<class T>(T) {
    const T* v = static_cast<const T*>(values);
    using Item = Leader<T>;
    const auto before = [ascending](const Item& x, const Item& y) {
      if (x.value != y.value) return ascending ? x.value < y.value : y.value < x.value;
      return x.row < y.row;
    };
    const auto shorten = [&](std::vector<Item>& items) {
      if (static_cast<i64>(items.size()) <= k) return;
      std::nth_element(items.begin(), items.begin() + k, items.end(), before);
      items.resize(static_cast<size_t>(k));
    };
    std::vector<std::vector<Item>> found(static_cast<size_t>(parts));
    run_blocks(n, parts, [&](int t, i64 first, i64 last) {
      auto& mine = found[static_cast<size_t>(t)];
      Bits bits;
      for (i64 b = first; b < last; ++b) {
        if (codes.least(b) > most || codes.most(b) < least) continue;
        const i64 at = b * kBlock, m = std::min(kBlock, n - at);
        std::memset(&bits, 0, sizeof bits);
        simd::loops().between(codes.data() + at, static_cast<std::uint8_t>(least), static_cast<std::uint8_t>(most), m, bits.word);
        for (i64 w = 0; w < kWords; ++w)
          for (u64 word = bits.word[w]; word; word &= word - 1) {
            const i64 row = at + 64 * w + std::countr_zero(word);
            mine.push_back({v[row], row});
          }
      }
      shorten(mine);
    });
    std::vector<Item> all;
    for (const auto& mine : found) all.insert(all.end(), mine.begin(), mine.end());
    shorten(all);
    std::sort(all.begin(), all.end(), before);
    for (i64 i = 0; i < k; ++i) rows[i] = all[static_cast<size_t>(i)].row;
  };
  if (integer) run(i64{});
  else run(double{});
  return true;
}

// ---------------------------------------------------------------------------
std::vector<i64> within(const void* values, bool integer, i64 n, const void* bound, bool above) {
  const auto fn = (integer ? simd::loops().i64 : simd::loops().f64)[static_cast<int>(above ? simd::Op::Ge : simd::Op::Le)];
  alignas(64) i64 limit[kBlock];
  std::memcpy(limit, bound, 8);
  std::fill(limit + 1, limit + kBlock, limit[0]);
  const auto* data = static_cast<const i64*>(values);
  const int parts = block_parts(n);
  std::vector<std::vector<i64>> found(static_cast<size_t>(parts));
  run_blocks(n, parts, [&](int t, i64 lo, i64 hi) {
    alignas(64) std::uint8_t hit[kBlock + 64] = {};
    std::vector<i64> mine;
    for (i64 b = lo; b < hi; ++b) {
      const i64 at = b * kBlock, m = std::min(kBlock, n - at);
      fn(data + at, limit, hit, m);
      for (i64 i = 0; i < m; i += 8) {
        u64 word;
        std::memcpy(&word, hit + i, 8);
        if (!word) continue;
        for (i64 j = i; j < std::min(i + 8, m); ++j)
          if (hit[j]) mine.push_back(at + j);
      }
    }
    found[static_cast<size_t>(t)] = std::move(mine);
  });
  std::vector<i64> all;
  for (const auto& mine : found) all.insert(all.end(), mine.begin(), mine.end());
  return all;
}

}  // namespace turbopan::algo
