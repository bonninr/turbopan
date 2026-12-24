#include "rows.h"

namespace turbopan::algo::detail {

Plan::Plan(const Expression& e)
    : columns(static_cast<int>(e.columns.size())), scalars(static_cast<int>(e.scalars.size())) {
  const int count = static_cast<int>(e.steps.size()), given = columns + scalars;
  if (!columns || count > kMaxExpressionSteps || columns > kMaxExpressionColumns) return;
  if (!count) {
    ok = given == 1;
    return;
  }
  std::vector<int> last(static_cast<size_t>(given + count), -1), place(static_cast<size_t>(given + count)), idle;
  for (int i = 0; i < given; ++i) place[static_cast<size_t>(i)] = i;
  for (int k = 0; k < count; ++k)
    for (const int x : {e.steps[static_cast<size_t>(k)].a, e.steps[static_cast<size_t>(k)].b}) {
      if (x < 0 || x >= given + k) return;
      last[static_cast<size_t>(x)] = k;
    }
  for (int k = 0; k < count; ++k) {
    const auto& s = e.steps[static_cast<size_t>(k)];
    if (s.op < 0 || s.op >= simd::kOps || (simd::compares(s.op) && k + 1 < count)) return;
    const auto fn = simd::loops().f64[s.op];
    if (!fn) return;
    int slot = slots;
    if (idle.empty()) {
      ++slots;
    } else {
      slot = idle.back();
      idle.pop_back();
    }
    place[static_cast<size_t>(given + k)] = given + slot;
    steps.push_back({fn, place[static_cast<size_t>(s.a)], place[static_cast<size_t>(s.b)], given + slot});
    for (const int x : {s.a, s.b})
      if (x >= given && last[static_cast<size_t>(x)] == k) {
        const int free = place[static_cast<size_t>(x)] - given;
        if (std::find(idle.begin(), idle.end(), free) == idle.end()) idle.push_back(free);
      }
  }
  ok = true;
}

Evaluator::Evaluator(const Expression& e, const Plan& plan)
    : e_(e), plan_(plan),
      scratch_(static_cast<size_t>(plan.columns + plan.scalars + plan.slots) * kBlock + 8),
      operands_(static_cast<size_t>(plan.columns + plan.scalars + plan.slots)) {
  const auto at = reinterpret_cast<std::uintptr_t>(scratch_.data());
  base_ = scratch_.data() + ((64 - at % 64) % 64) / 8;
  for (size_t i = 0; i < operands_.size(); ++i) operands_[i] = slot(static_cast<int>(i));
  for (int i = 0; i < plan.scalars; ++i) {
    double* s = slot(plan.columns + i);
    std::fill(s, s + kBlock, e.scalars[static_cast<size_t>(i)]);
  }
}

const double* Evaluator::run(Rows& rows, void* out) {
  for (int i = 0; i < plan_.columns; ++i)
    operands_[static_cast<size_t>(i)] = rows.floats(e_.columns[static_cast<size_t>(i)], slot(i));
  const void* result = operands_[0];
  for (size_t k = 0; k < plan_.steps.size(); ++k) {
    const auto& s = plan_.steps[k];
    void* to = out && k + 1 == plan_.steps.size() ? out : slot(s.out);
    s.fn(operands_[static_cast<size_t>(s.a)], operands_[static_cast<size_t>(s.b)], to, rows.count());
    result = to;
  }
  return static_cast<const double*>(result);
}

// ---------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------
Asked::Asked(const Scan& s) : scan(s) {
  const auto known = [&](const Column& c, size_t joins) { return c.join < static_cast<int>(joins); };
  for (size_t j = 0; j < s.joins.size(); ++j) {
    const Column& key = s.joins[j].key;
    const Lookup* table = s.joins[j].table;
    ok = ok && table && key.integer && known(key, j);
    const bool bounds = ok && key.narrow && key.narrow->whole() && key.join < 0 && !key.rows;
    inside.push_back(bounds && key.narrow->least() >= table->least() &&
                     static_cast<u64>(key.narrow->most()) - static_cast<u64>(table->least()) < table->span());
  }
  for (const Clause& clause : s.where) {
    bool joins = false;
    int depth = 0;
    for (const int step : clause.program) {
      if (step >= 0) {
        ok = ok && step < static_cast<int>(clause.conditions.size());
        ++depth;
      } else if (step == Clause::kNot) {
        ok = ok && depth > 0;
      } else {
        ok = ok && depth > 1;
        --depth;
      }
    }
    ok = ok && depth == 1;
    for (const Condition& c : clause.conditions) {
      std::unique_ptr<Plan> plan;
      Codes::Range range;
      if (c.expression) {
        plan = std::make_unique<Plan>(*c.expression);
        ok = ok && plan->ok && !c.expression->steps.empty() && simd::compares(c.expression->steps.back().op);
        for (const Column& x : c.expression->columns) {
          ok = ok && known(x, s.joins.size());
          joins |= x.join >= 0 || x.rows;
        }
      } else if (!c.mask) {
        ok = ok && simd::compares(c.op) && c.op < simd::kOps && known(c.column, s.joins.size());
        ok = ok && (!c.is_whole || c.column.integer);
        joins |= c.column.join >= 0 || c.column.rows;
        if (c.codes && ok) range = c.is_whole ? c.codes->where(c.op, c.whole) : c.codes->where(c.op, c.bound);
      }
      plans.push_back(std::move(plan));
      ranges.push_back(range);
    }
    joined.push_back(joins);
  }
}

Rows::Rows(const Asked& asked)
    : asked_(asked), stage_(kBlock), other_(kBlock), slots_(asked.scan.joins.size() * kBlock),
      looked_(asked.scan.joins.size()) {
  size_t number = 0;
  for (const Clause& clause : asked.scan.where)
    for (const Condition& c : clause.conditions) {
      evaluators_.push_back(c.expression ? std::make_unique<Evaluator>(*c.expression, *asked.plans[number]) : nullptr);
      ++number;
    }
}

Rows::~Rows() = default;

i64 Rows::go(i64 block) {
  const Scan& scan = asked_.scan;
  start_ = block * kBlock;
  length_ = std::min(kBlock, scan.n - start_);
  count_ = length_;
  all_ = true;
  listed_ = false;
  std::fill(looked_.begin(), looked_.end(), char{0});
  if (scan.where.empty() && scan.joins.empty()) return count_;
  for (i64 w = 0; w < kWords; ++w) {
    const i64 left = length_ - 64 * w;
    full_.word[w] = left >= 64 ? ~u64{0} : left > 0 ? (u64{1} << left) - 1 : 0;
  }
  bits_ = full_;
  size_t number = 0;
  std::vector<Bits> stack;
  // First what needs no join: fewer rows are left to look up.
  for (const char joined : {char{0}, char{1}}) {
    if (joined) {
      // Rows without a match go before anything reads what the match gives.
      for (size_t j = 0; j < scan.joins.size(); ++j) {
        if (!scan.joins[j].required) continue;
        require(j);
        if (!count_) return 0;
      }
    }
    number = 0;
    for (size_t k = 0; k < scan.where.size(); ++k) {
      const Clause& clause = scan.where[k];
      const size_t first = number;
      number += clause.conditions.size();
      if (asked_.joined[k] != joined) continue;
      if (clause.program.size() == 1) {
        const auto at = static_cast<size_t>(clause.program[0]);
        Bits these;
        if (ask(clause.conditions[at], first + at, these)) keep(these);
      } else {
        stack.clear();
        for (const int step : clause.program) {
          if (step >= 0) {
            stack.emplace_back();
            if (!ask(clause.conditions[static_cast<size_t>(step)], first + static_cast<size_t>(step), stack.back()))
              stack.back() = full_;
          } else if (step == Clause::kNot) {
            for (i64 w = 0; w < kWords; ++w) stack.back().word[w] ^= full_.word[w];
          } else {
            const Bits top = stack.back();
            stack.pop_back();
            for (i64 w = 0; w < kWords; ++w) {
              u64& x = stack.back().word[w];
              x = step == Clause::kAnd ? x & top.word[w] : x | top.word[w];
            }
          }
        }
        keep(stack.back());
      }
      if (!count_) return 0;
    }
  }
  return count_;
}

void Rows::keep(const Bits& these) {
  const i64 count = simd::loops().both(bits_.word, these.word, kWords);
  if (count == count_) return;
  count_ = count;
  all_ = false;
  listed_ = false;
}

const std::uint16_t* Rows::places() {
  if (listed_) return places_;
  listed_ = true;
  if (all_) {
    for (i64 i = 0; i < length_; ++i) places_[i] = static_cast<std::uint16_t>(i);
    return places_;
  }
  simd::loops().places(bits_.word, kWords, places_);
  return places_;
}

// The rows whose place among the rows kept has a byte that is not 0.
void Rows::spread(const std::uint8_t* found, Bits& out) {
  std::memset(&out, 0, sizeof out);
  const std::uint16_t* at = places();
  for (i64 k = 0; k < count_; ++k) out.word[at[k] / 64] |= static_cast<u64>(found[k] != 0) << (at[k] % 64);
}

template <class T, class Get>
void Rows::ask_item(int op, T bound, Bits& unsure, Bits& out, Get get) {
  using simd::Op;
  for (i64 w = 0; w < kWords; ++w) {
    for (u64 word = unsure.word[w]; word; word &= word - 1) {
      const int bit = std::countr_zero(word);
      const T v = get(start_ + 64 * w + bit);
      bool yes = false;
      switch (static_cast<Op>(op)) {
        case Op::Lt: yes = v < bound; break;
        case Op::Le: yes = v <= bound; break;
        case Op::Gt: yes = v > bound; break;
        case Op::Ge: yes = v >= bound; break;
        default: yes = v == bound;  // Ne is inverted afterwards
      }
      out.word[w] |= static_cast<u64>(yes) << bit;
    }
  }
}

// The rows of the block for which a condition holds, at least right for those
// still kept. False: all of them.
bool Rows::ask(const Condition& c, size_t number, Bits& out) {
  const auto& loops = simd::loops();
  std::memset(&out, 0, sizeof out);
  if (c.mask) {
    loops.bits(c.mask + start_, length_, out.word);
    return true;
  }
  if (c.expression) {
    alignas(64) std::uint8_t found[kBlock];
    evaluators_[number]->run(*this, found);
    if (all_) loops.bits(found, length_, out.word);
    else spread(found, out);
    return true;
  }
  if (!c.codes) {
    ask_values(c, out);
    return true;
  }
  const Codes::Range& r = asked_.ranges[number];
  const i64 block = start_ / kBlock;
  const int least = c.codes->least(block), most = c.codes->most(block);
  const bool open = r.unsure >= least && r.unsure <= most;
  const bool some = r.first <= r.last && r.first <= most && r.last >= least;
  if (!open && !some) {  // for none
    if (r.inverted) return false;
    return true;
  }
  if (r.first <= least && most <= r.last) {  // for all
    if (r.inverted) return true;
    return false;
  }
  const std::uint8_t* codes = c.codes->data() + start_;
  if (some) loops.between(codes, static_cast<std::uint8_t>(r.first), static_cast<std::uint8_t>(r.last), length_, out.word);
  if (open) {
    Bits unsure{};
    const auto code = static_cast<std::uint8_t>(r.unsure);
    loops.between(codes, code, code, length_, unsure.word);
    for (i64 w = 0; w < kWords; ++w) unsure.word[w] &= bits_.word[w];
    if (c.is_whole) {
      const auto* v = static_cast<const i64*>(c.column.data);
      ask_item(c.op, c.whole, unsure, out, [v](i64 row) { return v[row]; });
    } else if (c.column.integer) {
      const auto* v = static_cast<const i64*>(c.column.data);
      ask_item(c.op, c.bound, unsure, out, [v](i64 row) { return static_cast<double>(v[row]); });
    } else {
      const auto* v = static_cast<const double*>(c.column.data);
      ask_item(c.op, c.bound, unsure, out, [v](i64 row) { return v[row]; });
    }
  }
  if (r.inverted)
    for (i64 w = 0; w < kWords; ++w) out.word[w] ^= full_.word[w];
  return true;
}

void Rows::ask_values(const Condition& c, Bits& out) {
  const auto& loops = simd::loops();
  const int how = c.op - static_cast<int>(simd::Op::Eq);
  if (c.column.join < 0 && !c.column.rows && !all_) {
    // The whole block at once is quicker than its rows one by one.
    const Bits kept = bits_;
    const i64 count = count_;
    all_ = true, count_ = length_;
    ask_values(c, out);
    all_ = false, count_ = count, bits_ = kept;
    return;
  }
  Bits packed{};
  if (c.is_whole) {
    const i64* v = ints(c.column, reinterpret_cast<i64*>(other_.data()));
    loops.i64_where[how](v, &c.whole, count_, packed.word);
  } else {
    const double* v = floats(c.column, other_.data());
    loops.f64_where[how](v, &c.bound, count_, packed.word);
  }
  if (all_) {
    out = packed;
    return;
  }
  std::memset(&out, 0, sizeof out);
  const std::uint16_t* at = places();
  for (i64 k = 0; k < count_; ++k) out.word[at[k] / 64] |= (packed.word[k / 64] >> (k % 64) & 1) << (at[k] % 64);
}

// Where the keys of a join are in its table, for every row kept.
void Rows::find(size_t j) {
  if (looked_[j]) return;
  looked_[j] = 1;
  const auto& loops = simd::loops();
  const Join& join = asked_.scan.joins[j];
  const Lookup& table = *join.table;
  const Column& key = join.key;
  const std::uint32_t none = table.span();
  std::uint32_t* to = slots_.data() + j * static_cast<size_t>(kBlock);
  alignas(64) i64 stage[kBlock];
  if (key.join >= 0 || key.rows || (!all_ && count_ * 4 < length_)) {
    std::uint32_t found[kBlock];
    loops.slots(ints(key, stage), table.least(), none, count_, found);
    const std::uint16_t* at = places();
    for (i64 k = 0; k < count_; ++k) to[at[k]] = found[k];
    return;
  }
  // The whole block at once is quicker than its rows one by one.
  if (asked_.inside[j]) {
    key.narrow->offsets(start_, length_, table.least(), to);
    return;
  }
  const i64* keys = static_cast<const i64*>(key.data) + start_;
  if (key.narrow && key.narrow->holds(start_)) {
    key.narrow->ints(start_, length_, stage);
    keys = stage;
  }
  loops.slots(keys, table.least(), none, length_, to);
}

// Drops the rows for which a join finds nothing.
void Rows::require(size_t j) {
  const Lookup& table = *asked_.scan.joins[j].table;
  if (table.full() && asked_.inside[j]) return;
  find(j);
  const std::uint32_t* slot = slots_.data() + j * static_cast<size_t>(kBlock);
  const std::int32_t* rows = table.rows();
  Bits these{};
  const auto mark = [&](auto place) {
    const std::uint32_t none = table.span();
    if (table.full())
      for (i64 k = 0; k < count_; ++k) these.word[place(k) / 64] |= static_cast<u64>(slot[place(k)] < none) << (place(k) % 64);
    else
      for (i64 k = 0; k < count_; ++k) these.word[place(k) / 64] |= static_cast<u64>(rows[slot[place(k)]] >= 0) << (place(k) % 64);
  };
  if (all_) mark([](i64 k) { return k; });
  else mark([at = places()](i64 k) -> i64 { return at[k]; });
  keep(these);
}

const std::uint32_t* Rows::slots(int join) {
  find(static_cast<size_t>(join));
  return slots_.data() + static_cast<size_t>(join) * static_cast<size_t>(kBlock);
}

void Rows::numbers(int join, i64* out) {
  if (join < 0) {
    const std::uint16_t* at = places();
    for (i64 k = 0; k < count_; ++k) out[k] = start_ + at[k];
    return;
  }
  const std::uint32_t* slot = slots(join);
  const std::int32_t* rows = asked_.scan.joins[static_cast<size_t>(join)].table->rows();
  const std::uint16_t* at = places();
  for (i64 k = 0; k < count_; ++k) out[k] = rows[slot[at[k]]];
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------
template <class T>
const T* Rows::at_rows(const Column& c, T* stage) {
  constexpr bool kFloat = std::is_same_v<T, double>;
  constexpr T kNone = kFloat ? static_cast<T>(kNaN) : T{0};
  // value(place) for every row kept.
  const auto each = [&](auto value) {
    if (all_) {
      for (i64 k = 0; k < count_; ++k) stage[k] = value(k);
    } else {
      const std::uint16_t* at = places();
      for (i64 k = 0; k < count_; ++k) stage[k] = value(at[k]);
    }
  };
  const auto fill = [&](auto row_of) {
    const auto get = [&](auto item) {
      each([&](i64 place) {
        const i64 row = row_of(place);
        return row < 0 ? kNone : item(row);
      });
    };
    if (c.narrow && c.narrow->whole()) {
      const Narrow& packed = *c.narrow;
      if (packed.integer()) get([&](i64 row) { return static_cast<T>(packed.integer_at(row)); });
      else if constexpr (kFloat) get([&](i64 row) { return packed.float_at(row); });
    } else if (c.integer) {
      const auto* v = static_cast<const i64*>(c.data);
      get([&](i64 row) { return static_cast<T>(v[row]); });
    } else if constexpr (kFloat) {
      const auto* v = static_cast<const double*>(c.data);
      get([&](i64 row) { return v[row]; });
    }
  };
  if (c.join < 0) {
    fill([rows = c.rows + start_](i64 place) { return rows[place]; });
    return stage;
  }
  const std::uint32_t* slot = slots(c.join);
  if (!c.by_key) {
    fill([slot, rows = asked_.scan.joins[static_cast<size_t>(c.join)].table->rows()](i64 place) -> i64 { return rows[slot[place]]; });
    return stage;
  }
  const auto whole = [&](auto item) {
    using U = decltype(item);
    const U* v = static_cast<const U*>(c.by_key->data());
    each([slot, v, least = static_cast<u64>(c.by_key->least())](i64 place) {
      const U x = v[slot[place]];
      return x == std::numeric_limits<U>::max() ? kNone : static_cast<T>(static_cast<i64>(least + x));
    });
  };
  if (c.by_key->width() == 1) whole(std::uint8_t{});
  else if (c.by_key->width() == 2) whole(std::uint16_t{});
  else if (c.by_key->width() == 4) whole(std::uint32_t{});
  else if constexpr (kFloat) each([slot, v = static_cast<const double*>(c.by_key->data())](i64 place) { return v[slot[place]]; });
  return stage;
}

const i64* Rows::ints(const Column& c, i64* stage) {
  if (c.rows || c.join >= 0) return at_rows(c, stage);
  const i64* v = static_cast<const i64*>(c.data) + start_;
  const bool held = c.narrow && c.narrow->holds(start_);
  if (count_ * 8 < length_) {  // few: only the lines they are in
    const std::uint16_t* at = places();
    if (held)
      for (i64 k = 0; k < count_; ++k) stage[k] = c.narrow->integer_at(start_ + at[k]);
    else
      for (i64 k = 0; k < count_; ++k) stage[k] = v[at[k]];
    return stage;
  }
  if (held) {
    auto* to = all_ ? stage : reinterpret_cast<i64*>(stage_.data());
    c.narrow->ints(start_, length_, to);
    if (all_) return stage;
    v = to;
  }
  if (all_) return v;
  simd::loops().keep_bits(v, bits_.word, length_, stage);
  return stage;
}

const double* Rows::floats(const Column& c, double* stage) {
  if (c.rows || c.join >= 0) return at_rows(c, stage);
  if (c.integer) {
    alignas(64) i64 whole[kBlock];
    const i64* v = ints(c, whole);
    for (i64 k = 0; k < count_; ++k) stage[k] = static_cast<double>(v[k]);
    return stage;
  }
  const double* v = static_cast<const double*>(c.data) + start_;
  const bool held = c.narrow && c.narrow->holds(start_);
  if (count_ * 8 < length_) {
    const std::uint16_t* at = places();
    if (held)
      for (i64 k = 0; k < count_; ++k) stage[k] = c.narrow->float_at(start_ + at[k]);
    else
      for (i64 k = 0; k < count_; ++k) stage[k] = v[at[k]];
    return stage;
  }
  if (held) {
    double* to = all_ ? stage : stage_.data();
    c.narrow->floats(start_, length_, to);
    if (all_) return stage;
    v = to;
  }
  if (all_) return v;
  simd::loops().keep_bits(v, bits_.word, length_, stage);
  return stage;
}

}  // namespace turbopan::algo::detail
