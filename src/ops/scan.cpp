// One pass over columns: row lookup, arithmetic, filter and aggregation, a
// cache-sized block at a time, so that nothing in between goes to memory.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "cells.h"
#include "sum_blocks.h"

namespace turbopan::algo {

using namespace detail;

namespace {

constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();

using BinFn = simd::Binary;

// The expression with a scratch slot for every intermediate result; a slot is
// free again after the last step that reads it.
struct Plan {
  struct Operand {
    const std::byte* data = nullptr;  // a column
    const i64* rows = nullptr;        // and where its values are, if not in order
    int slot = -1;                    // scratch, unless a column is read in place
    bool integer = false;
  };
  struct Step {
    BinFn fn;
    int a, b, out;
  };
  std::vector<Operand> operands;
  std::vector<Step> steps;
  std::vector<double> scalars;
  int slots = 0, first_scalar = 0;
  bool ok = false;

  explicit Plan(const Expression& e) {
    const int columns = static_cast<int>(e.columns.size()), count = static_cast<int>(e.steps.size());
    const int given = columns + static_cast<int>(e.scalars.size());
    if (!columns || count > kMaxExpressionSteps || columns > kMaxExpressionColumns) return;
    if (!count && given != 1) return;
    scalars = e.scalars;
    first_scalar = columns;
    for (const auto& c : e.columns)
      operands.push_back(
          {static_cast<const std::byte*>(c.data), c.rows, c.integer || c.rows ? slots++ : -1, c.integer});
    for (size_t i = 0; i < scalars.size(); ++i) operands.push_back({nullptr, nullptr, slots++, false});
    std::vector<int> last(static_cast<size_t>(given + count), -1), idle;
    for (int k = 0; k < count; ++k)
      for (const int x : {e.steps[static_cast<size_t>(k)].a, e.steps[static_cast<size_t>(k)].b}) {
        if (x < 0 || x >= given + k) return;
        last[static_cast<size_t>(x)] = k;
      }
    for (int k = 0; k < count; ++k) {
      const auto& s = e.steps[static_cast<size_t>(k)];
      const bool cmp = simd::compares(s.op);
      if (s.op < 0 || s.op >= simd::kOps || (cmp && k + 1 < count)) return;
      const auto fn = simd::loops().f64[s.op];
      if (!fn) return;
      int slot = -1;
      if (idle.empty()) {
        slot = slots++;
      } else {
        slot = idle.back();
        idle.pop_back();
      }
      operands.push_back({nullptr, nullptr, slot, false});
      steps.push_back({fn, s.a, s.b, slot});
      for (const int x : {s.a, s.b})
        if (x >= given && last[static_cast<size_t>(x)] == k) {
          const int free = operands[static_cast<size_t>(x)].slot;
          if (std::find(idle.begin(), idle.end(), free) == idle.end()) idle.push_back(free);
        }
    }
    ok = true;
  }
};

// One thread's scratch for a plan.
class Evaluator {
 public:
  explicit Evaluator(const Plan& plan)
      : plan_(plan), scratch_(static_cast<size_t>(plan.slots) * kBlock + 8) {
    const auto at = reinterpret_cast<std::uintptr_t>(scratch_.data());
    base_ = scratch_.data() + ((64 - at % 64) % 64) / 8;
    for (size_t i = 0; i < plan.scalars.size(); ++i) {
      double* s = slot(plan.operands[static_cast<size_t>(plan.first_scalar) + i].slot);
      std::fill(s, s + kBlock, plan.scalars[i]);
    }
  }

  Evaluator(Evaluator&&) = default;  // the scratch stays where it is
  Evaluator(const Evaluator&) = delete;

  // Rows at to at + m; the last step goes to `out`, or to scratch if null.
  const double* run(i64 at, i64 m, void* out) {
    for (const auto& c : plan_.operands) {
      if (!c.data || c.slot < 0) continue;
      double* s = slot(c.slot);
      if (!c.rows) {
        const i64* p = reinterpret_cast<const i64*>(c.data) + at;
        for (i64 i = 0; i < m; ++i) s[i] = static_cast<double>(p[i]);
      } else if (c.integer) {
        const i64* p = reinterpret_cast<const i64*>(c.data);
        const i64* rows = c.rows + at;
        for (i64 i = 0; i < m; ++i) s[i] = rows[i] < 0 ? kMissing : static_cast<double>(p[rows[i]]);
      } else {
        const double* p = reinterpret_cast<const double*>(c.data);
        const i64* rows = c.rows + at;
        for (i64 i = 0; i < m; ++i) s[i] = rows[i] < 0 ? kMissing : p[rows[i]];
      }
    }
    const void* result = plan_.steps.empty() ? source(0, at) : nullptr;
    for (size_t k = 0; k < plan_.steps.size(); ++k) {
      const auto& s = plan_.steps[k];
      void* to = out && k + 1 == plan_.steps.size() ? out : slot(s.out);
      s.fn(source(s.a, at), source(s.b, at), to, m);
      result = to;
    }
    return static_cast<const double*>(result);
  }

 private:
  double* slot(int i) { return base_ + static_cast<i64>(i) * kBlock; }
  const void* source(int x, i64 at) {
    const auto& o = plan_.operands[static_cast<size_t>(x)];
    return o.slot < 0 ? static_cast<const void*>(o.data + at * 8) : slot(o.slot);
  }

  const Plan& plan_;
  std::vector<double> scratch_;
  double* base_;
};

// The rows of a block that a filter keeps.
struct Kept {
  std::uint16_t at[kBlock];
  i64 n = 0;
  void find(const std::uint8_t* mask, i64 m) {
    n = 0;
    for (i64 i = 0; i < m; ++i) {
      at[n] = static_cast<std::uint16_t>(i);
      n += mask[i] != 0;
    }
  }
};

bool compares(const Expression& e) {
  return !e.steps.empty() && simd::compares(e.steps.back().op);
}

}  // namespace

bool evaluate(const Expression& e, void* out) {
  const Plan plan(e);
  if (!plan.ok || e.mask || e.steps.empty()) return false;
  const bool cmp = simd::compares(e.steps.back().op);
  const bool stream = !cmp && e.n >= (i64{1} << 20);
  const i64 blocks = (e.n + kBlock - 1) / kBlock;
  run_chunks(chunk_count(blocks, 64), blocks, [&](int, i64 lo, i64 hi) {
    Evaluator evaluator(plan);
    for (i64 b = lo; b < hi; ++b) {
      const i64 at = b * kBlock, m = std::min(kBlock, e.n - at);
      std::byte* to = static_cast<std::byte*>(out) + at * (cmp ? 1 : 8);
      if (stream && m == kBlock)
        stream_lines(to, evaluator.run(at, m, nullptr), kBlock / 8);
      else
        evaluator.run(at, m, to);
    }
    if (stream) stream_fence();
  });
  return true;
}

std::vector<i64> within(const void* values, bool integer, i64 n, const void* bound, bool above) {
  const auto fn = (integer ? simd::loops().i64 : simd::loops().f64)[static_cast<int>(above ? simd::Op::Ge : simd::Op::Le)];
  alignas(64) i64 limit[kBlock];
  std::memcpy(limit, bound, 8);
  std::fill(limit + 1, limit + kBlock, limit[0]);
  const auto* data = static_cast<const i64*>(values);
  const i64 blocks = (n + kBlock - 1) / kBlock;
  const int chunks = chunk_count(blocks, kGrain / kBlock);
  std::vector<std::vector<i64>> parts(static_cast<size_t>(chunks));
  run_chunks(chunks, blocks, [&](int t, i64 lo, i64 hi) {
    alignas(64) std::uint8_t hit[kBlock + 64] = {};
    std::vector<i64> found;
    for (i64 b = lo; b < hi; ++b) {
      const i64 at = b * kBlock, m = std::min(kBlock, n - at);
      fn(data + at, limit, hit, m);
      for (i64 i = 0; i < m; i += 8) {
        u64 word;
        std::memcpy(&word, hit + i, 8);
        if (!word) continue;
        for (i64 j = i; j < std::min(i + 8, m); ++j)
          if (hit[j]) found.push_back(at + j);
      }
    }
    parts[static_cast<size_t>(t)] = std::move(found);
  });
  std::vector<i64> all;
  for (const auto& part : parts) all.insert(all.end(), part.begin(), part.end());
  return all;
}

namespace {

// The values of the last step that the filter keeps, block by block.
auto kept_values(const Expression& e, const Plan& plan) {
  return [&e, &plan] {
    return [&e, evaluator = Evaluator(plan), stage = std::vector<double>(e.mask ? kBlock : 0),
            fn = simd::loops().keep](i64 at, i64 m) mutable {
      const double* p = evaluator.run(at, m, nullptr);
      if (!e.mask) return Values{p, m};
      const i64 kept = fn(p, e.mask + at, m, stage.data());
      return Values{stage.data(), kept};
    };
  };
}

template <bool Min>
Reduced extreme(const Expression& e, const Plan& plan) {
  const auto& k = simd::loops();
  const auto fn = Min ? k.min : k.max;
  constexpr double kInf = std::numeric_limits<double>::infinity();
  const double init = Min ? kInf : -kInf;
  const auto pick = [](double a, double b) { return Min ? (b < a ? b : a) : (b > a ? b : a); };
  const i64 blocks = (e.n + kBlock - 1) / kBlock;
  const int chunks = chunk_count(blocks, kGrain / kBlock);
  std::vector<Reduced> parts(static_cast<size_t>(chunks));
  const auto make = kept_values(e, plan);
  run_chunks(chunks, blocks, [&](int t, i64 lo, i64 hi) {
    Reduced best{init, 0};
    auto source = make();
    for (i64 b = lo; b < hi; ++b) {
      const Values v = source(b * kBlock, std::min(kBlock, e.n - b * kBlock));
      if (!v.n) continue;
      const double s = k.sum(v.data, v.n);
      if (s == s) {
        best.value = pick(best.value, fn(v.data, v.n));
        best.count += v.n;
      } else {
        for (i64 j = 0; j < v.n; ++j) {
          if (v.data[j] != v.data[j]) continue;
          best.value = pick(best.value, v.data[j]);
          ++best.count;
        }
      }
    }
    parts[static_cast<size_t>(t)] = best;
  });
  Reduced r{init, 0};
  for (const Reduced& x : parts) {
    r.value = pick(r.value, x.value);
    r.count += x.count;
  }
  return r;
}

}  // namespace

bool scan(const Expression& e, Agg op, Reduced& total) {
  const Plan plan(e);
  if (!plan.ok || compares(e)) return false;
  total = {};
  if (op == Agg::Sum) {
    if (e.n > 0) total = sum_blocks(e.n, kept_values(e, plan));
  } else if (op == Agg::Min || op == Agg::Max) {
    total = op == Agg::Min ? extreme<true>(e, plan) : extreme<false>(e, plan);
  } else {
    return false;
  }
  return true;
}

bool scan_int(const Expression& e, Agg op, i64& value, i64& count) {
  if (e.columns.size() != 1 || !e.steps.empty() || !e.columns[0].integer) return false;
  if (op != Agg::Sum && op != Agg::Min && op != Agg::Max) return false;
  const i64* p = static_cast<const i64*>(e.columns[0].data);
  const i64* rows = e.columns[0].rows;
  const std::uint8_t* mask = e.mask;
  const auto fold = [&](auto combine, i64 none) {
    const i64 blocks = (e.n + kBlock - 1) / kBlock;
    const int chunks = chunk_count(blocks, kGrain / kBlock);
    std::vector<std::pair<i64, i64>> parts(static_cast<size_t>(chunks));
    run_chunks(chunks, blocks, [&](int t, i64 lo, i64 hi) {
      const i64 end = std::min(hi * kBlock, e.n);
      i64 r = none, kept = 0;
      for (i64 i = lo * kBlock; i < end; ++i) {
        const i64 x = combine(r, p[rows ? rows[i] : i]);
        const bool keep = !mask || mask[i];
        r = keep ? x : r;
        kept += keep;
      }
      parts[static_cast<size_t>(t)] = {r, kept};
    });
    value = none;
    count = 0;
    for (const auto& [r, kept] : parts) {
      value = combine(value, r);
      count += kept;
    }
  };
  if (op == Agg::Sum) fold([](i64 a, i64 b) { return static_cast<i64>(static_cast<u64>(a) + static_cast<u64>(b)); }, 0);
  else if (op == Agg::Min) fold([](i64 a, i64 b) { return std::min(a, b); }, std::numeric_limits<i64>::max());
  else fold([](i64 a, i64 b) { return std::max(a, b); }, std::numeric_limits<i64>::min());
  return true;
}

// ---------------------------------------------------------------------------
// Groups
// ---------------------------------------------------------------------------
namespace {

// One value column of a grouped scan, in one thread.
class GroupColumn {
 public:
  virtual ~GroupColumn() = default;
  // Rows at to at + m, of which `kept` (null: all) belong to groups[k].
  virtual void add(i64 at, i64 m, const Kept* kept, const std::uint32_t* groups) = 0;
  virtual void merge(const GroupColumn& o) = 0;
  virtual void write(const std::vector<i64>& present, void* out) const = 0;
};

template <class Cell, class V>
class GroupCells final : public GroupColumn {
 public:
  GroupCells(const Expression& e, const Plan& plan, Agg op, i64 span)
      : column_(e.columns[0]), evaluator_(plan), op_(op), cells_(static_cast<size_t>(span)) {}

  void add(i64 at, i64 m, const Kept* kept, const std::uint32_t* groups) override {
    const V* v = nullptr;
    if constexpr (std::is_same_v<V, double>) {
      v = evaluator_.run(at, m, nullptr);
    } else {
      v = static_cast<const i64*>(column_.data);
      if (column_.rows) {
        for (i64 i = 0; i < m; ++i) picked_[i] = v[column_.rows[at + i]];
        v = picked_;
      } else {
        v += at;
      }
    }
    Cell* cells = cells_.data();
    if (kept)
      for (i64 k = 0; k < kept->n; ++k) feed(cells[groups[k]], v[kept->at[k]]);
    else
      for (i64 i = 0; i < m; ++i) feed(cells[groups[i]], v[i]);
  }

  void merge(const GroupColumn& o) override {
    const auto& other = static_cast<const GroupCells&>(o).cells_;
    for (size_t g = 0; g < cells_.size(); ++g) cells_[g].merge(other[g]);
  }

  void write(const std::vector<i64>& present, void* out) const override {
    for (size_t k = 0; k < present.size(); ++k) {
      const Cell& c = cells_[static_cast<size_t>(present[k])];
      if constexpr (std::is_same_v<Cell, SumCell>)
        static_cast<double*>(out)[k] =
            op_ == Agg::Sum ? c.s : c.n > 0 ? c.s / static_cast<double>(c.n) : kMissing;
      else if constexpr (std::is_same_v<Cell, IntSumCell>)
        static_cast<i64*>(out)[k] = static_cast<i64>(c.s);
      else if constexpr (std::is_same_v<V, double>)
        static_cast<double*>(out)[k] = c.n > 0 ? c.v : kMissing;
      else
        static_cast<i64*>(out)[k] = c.v;
    }
  }

 private:
  Expression::Column column_;
  Evaluator evaluator_;  // float64 values
  Agg op_;
  std::vector<Cell> cells_;
  i64 picked_[std::is_same_v<V, double> ? 1 : kBlock];
};

bool plain_int(const Expression& e) { return e.steps.empty() && e.columns[0].integer; }

std::unique_ptr<GroupColumn> group_column(const Expression& e, const Plan& plan, Agg op, i64 span) {
  const bool ints = plain_int(e);
  if (op == Agg::Mean || (op == Agg::Sum && !ints)) {
    return std::make_unique<GroupCells<SumCell, double>>(e, plan, op, span);
  }
  if (op == Agg::Sum) return std::make_unique<GroupCells<IntSumCell, i64>>(e, plan, op, span);
  if (op == Agg::Min) {
    if (ints) return std::make_unique<GroupCells<MinCell<i64>, i64>>(e, plan, op, span);
    return std::make_unique<GroupCells<MinCell<double>, double>>(e, plan, op, span);
  }
  if (ints) return std::make_unique<GroupCells<MaxCell<i64>, i64>>(e, plan, op, span);
  return std::make_unique<GroupCells<MaxCell<double>, double>>(e, plan, op, span);
}

}  // namespace

bool group_scan(Agg op, const i64* keys, const i64* key_rows, const std::uint8_t* mask, i64 n,
                const std::vector<Expression>& values, Buffer& groups, std::vector<Buffer>& out) {
  constexpr i64 kMostGroups = i64{1} << 15;
  if (n <= 0 || (op != Agg::Sum && op != Agg::Mean && op != Agg::Min && op != Agg::Max)) return false;
  std::vector<Plan> plans;
  plans.reserve(values.size());
  for (const Expression& e : values) {
    if (e.columns.empty() || compares(e) || e.n != n) return false;
    // A missing row has no integer to give.
    if (plain_int(e) && op != Agg::Mean && e.columns[0].rows &&
        std::any_of(e.columns[0].rows, e.columns[0].rows + n, [](i64 r) { return r < 0; }))
      return false;
    plans.emplace_back(e);
    if (!plans.back().ok) return false;
  }
  const auto key = [&](i64 i) { return keys[key_rows ? key_rows[i] : i]; };

  // Keys in [base, base + span) have a table slot each. A sample guesses the
  // range; if a key turns up outside, it is measured.
  for (const bool guess : {true, false}) {
    i64 lo = key(0), hi = lo;
    if (guess) {
      const i64 stride = std::max<i64>(1, n / 1024);
      for (i64 i = 0; i < n; i += stride) lo = std::min(lo, key(i)), hi = std::max(hi, key(i));
    } else {
      const int chunks = chunk_count(n);
      std::vector<std::pair<i64, i64>> parts(static_cast<size_t>(chunks), {lo, hi});
      run_chunks(chunks, n, [&](int t, i64 from, i64 to) {
        auto [a, b] = parts[static_cast<size_t>(t)];
        for (i64 i = from; i < to; ++i) a = std::min(a, key(i)), b = std::max(b, key(i));
        parts[static_cast<size_t>(t)] = {a, b};
      });
      for (const auto& [a, b] : parts) lo = std::min(lo, a), hi = std::max(hi, b);
    }
    const u64 width = static_cast<u64>(hi) - static_cast<u64>(lo);
    if (width >= static_cast<u64>(kMostGroups)) return false;
    const i64 pad = guess ? static_cast<i64>(width) / 8 + 8 : 0;
    const u64 base = static_cast<u64>(lo) - static_cast<u64>(pad);
    const i64 span = static_cast<i64>(width) + 1 + 2 * pad;

    struct Table {
      std::vector<i64> rows;
      std::vector<std::unique_ptr<GroupColumn>> columns;
    };
    const i64 blocks = (n + kBlock - 1) / kBlock;
    const int chunks = chunk_count(blocks, std::max(kGrain, 4 * span) / kBlock);
    std::vector<Table> tables(static_cast<size_t>(chunks));
    std::atomic<bool> outside{false};
    run_chunks(chunks, blocks, [&](int t, i64 first, i64 last) {
      Table& table = tables[static_cast<size_t>(t)];
      table.rows.assign(static_cast<size_t>(span), 0);
      for (size_t c = 0; c < values.size(); ++c)
        table.columns.push_back(group_column(values[c], plans[c], op, span));
      i64* rows = table.rows.data();
      Kept kept;
      std::uint32_t slot[kBlock];
      for (i64 b = first; b < last && !outside.load(std::memory_order_relaxed); ++b) {
        const i64 at = b * kBlock, m = std::min(kBlock, n - at);
        if (mask) kept.find(mask + at, m);
        const i64 count = mask ? kept.n : m;
        u64 most = 0;
        for (i64 k = 0; k < count; ++k) {
          const u64 g = static_cast<u64>(key(at + (mask ? kept.at[k] : k))) - base;
          most = std::max(most, g);
          slot[k] = static_cast<std::uint32_t>(g);
        }
        if (most >= static_cast<u64>(span)) return outside.store(true, std::memory_order_relaxed);
        if (!count) continue;
        for (i64 k = 0; k < count; ++k) ++rows[slot[k]];
        for (auto& c : table.columns) c->add(at, m, mask ? &kept : nullptr, slot);
      }
    });
    if (outside.load()) continue;
    Table& total = tables[0];
    for (size_t t = 1; t < tables.size(); ++t) {
      for (i64 g = 0; g < span; ++g) total.rows[static_cast<size_t>(g)] += tables[t].rows[static_cast<size_t>(g)];
      for (size_t c = 0; c < values.size(); ++c) total.columns[c]->merge(*tables[t].columns[c]);
    }
    std::vector<i64> present;
    for (i64 g = 0; g < span; ++g)
      if (total.rows[static_cast<size_t>(g)]) present.push_back(g);
    groups = Buffer(present.size() * 8);
    for (size_t k = 0; k < present.size(); ++k)
      static_cast<i64*>(groups.data())[k] = static_cast<i64>(base + static_cast<u64>(present[k]));
    out.clear();
    for (const auto& c : total.columns) {
      out.emplace_back(present.size() * 8);
      c->write(present, out.back().data());
    }
    return true;
  }
  return false;
}

}  // namespace turbopan::algo
