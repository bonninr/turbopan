// The rows that a scan keeps, block by block, and their values. Internal.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "algo_detail.h"
#include "sum_blocks.h"
#include "turbopan/scan.h"
#include "turbopan/simd.h"

namespace turbopan::algo::detail {

static_assert(kBlock == kScanBlock);
constexpr i64 kWords = kBlock / 64;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct alignas(64) Bits {
  u64 word[kWords];
};

// Which bits of a byte are set, one after the other.
struct BitPlaces {
  std::uint8_t at[256][8];
  constexpr BitPlaces() : at{} {
    for (unsigned b = 0; b < 256; ++b) {
      unsigned k = 0;
      for (unsigned i = 0; i < 8; ++i)
        if (b >> i & 1) at[b][k++] = static_cast<std::uint8_t>(i);
    }
  }
};
inline constexpr BitPlaces kBitPlaces;

// The steps of an expression, with a place for every result in between; one
// is free again after the last step that reads it.
struct Plan {
  struct Step {
    simd::Binary fn;
    int a, b, out;  // operands: inputs, scalars, then slots
  };
  std::vector<Step> steps;
  int columns = 0, scalars = 0, slots = 0;
  bool ok = false;

  explicit Plan(const Expression& e);
};

// What a scan asks, worked out once for all threads.
struct Asked {
  const Scan& scan;
  // One per condition, in the order of the clauses.
  std::vector<Codes::Range> ranges;
  std::vector<std::unique_ptr<Plan>> plans;
  std::vector<char> joined;  // whether a clause reads a joined column
  bool ok = true;

  explicit Asked(const Scan& s);
};

class Evaluator;

// One thread's place in a scan.
class Rows {
 public:
  explicit Rows(const Asked& asked);
  ~Rows();

  // Moves to a block and returns how many of its rows are kept.
  i64 go(i64 block);

  i64 count() const { return count_; }
  bool all() const { return all_; }
  i64 start() const { return start_; }
  i64 length() const { return length_; }
  const Bits& bits() const { return bits_; }
  // The places in the block of the rows kept.
  const std::uint16_t* places();

  // The numbers of the rows kept, or of those that a join finds for them.
  void numbers(int join, i64* out);

  // The items of the rows kept, one after the other: in `stage` (kBlock
  // items), or where they are. ints() is for int64 columns without a -1.
  const double* floats(const Column& c, double* stage);
  const i64* ints(const Column& c, i64* stage);

 private:
  bool ask(const Condition& c, size_t number, Bits& out);
  void ask_values(const Condition& c, Bits& out);
  template <class T, class Get>
  void ask_item(int op, T bound, Bits& unsure, Bits& out, Get get);
  void spread(const std::uint8_t* found, Bits& out);
  void keep(const Bits& these);
  void find(size_t join);
  template <class T>
  const T* at_rows(const Column& c, T* stage);

  const Asked& asked_;
  Bits bits_, full_;
  i64 start_ = 0, length_ = 0, count_ = 0;
  bool all_ = true, listed_ = false;
  std::uint16_t places_[kBlock + 8];
  std::vector<double> stage_, other_;
  std::vector<i64> found_;     // per join and place in the block
  std::vector<char> looked_;  // per join: whether found_ is up to date
  std::vector<std::unique_ptr<Evaluator>> evaluators_;
};

// Runs a plan over the rows kept in a block, in one thread.
class Evaluator {
 public:
  Evaluator(const Expression& e, const Plan& plan);

  // The value per row kept: in `out`, or if that is null in place or in
  // scratch. A comparison gives bytes.
  const double* run(Rows& rows, void* out = nullptr);

 private:
  double* slot(int i) { return base_ + static_cast<i64>(i) * kBlock; }

  const Expression& e_;
  const Plan& plan_;
  std::vector<double> scratch_;
  double* base_;
  std::vector<const void*> operands_;
};

// f(thread's part, first block, last block) over all blocks.
template <class F>
void run_blocks(i64 n, int parts, F&& f) {
  const i64 blocks = (n + kBlock - 1) / kBlock;
  run_chunks(parts, blocks, f);
}
inline int block_parts(i64 n, i64 grain = kGrain) {
  return chunk_count((n + kBlock - 1) / kBlock, std::max<i64>(1, grain / kBlock));
}

}  // namespace turbopan::algo::detail
