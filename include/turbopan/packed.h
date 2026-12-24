// Small copies of columns, made beside them. A scan waits for memory and not
// for the processor, so the bytes it reads decide how long it takes.
//
// Both kinds are cut into blocks of kScanBlock rows and are exact: what they
// cannot tell is looked up in the column itself.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "turbopan/buffer.h"

namespace turbopan::algo {

inline constexpr std::int64_t kScanBlock = 1024;

// One byte per value of an int64 or float64 column, in the order of the
// values: a value with a smaller code is a smaller value. For filters.
class Codes {
 public:
  static constexpr int kNan = 255;

  // Null when there is nothing to tell apart (NaN only, say).
  static std::shared_ptr<const Codes> make(const void* values, bool integer, std::int64_t n);

  // The codes whose values all satisfy `value op bound` (op: a comparison of
  // simd::Op) are first to last, or all others if `inverted`. Of the code
  // `unsure`, if there is one, only the values themselves tell.
  struct Range {
    int first = 1, last = 0, unsure = -1;
    bool inverted = false;
  };
  Range where(int op, double bound) const;  // integers are compared as float64
  Range where(int op, std::int64_t bound) const;

  std::int64_t size() const { return n_; }
  bool integer() const { return integer_; }
  const std::uint8_t* data() const { return static_cast<const std::uint8_t*>(codes_.data()); }  // 64 more can be read
  std::int64_t count(int code) const { return count_[static_cast<std::size_t>(code)]; }
  // The smallest and the largest code of a block.
  std::uint8_t least(std::int64_t block) const { return zones_[static_cast<std::size_t>(2 * block)]; }
  std::uint8_t most(std::int64_t block) const { return zones_[static_cast<std::size_t>(2 * block + 1)]; }
  // The value of every code when each stands for a single one, bit for bit;
  // else null.
  const double* floats() const { return exact_ && !integer_ ? low_f_.data() : nullptr; }
  std::size_t bytes() const { return codes_.size() + zones_.size() + sizeof *this; }

 private:
  Codes() = default;
  template <class T>
  Range range(int op, T bound, const std::array<T, 256>& low, const std::array<T, 256>& high) const;

  Buffer codes_;
  std::vector<std::uint8_t> zones_;
  std::array<std::int64_t, 256> count_{};
  std::array<double, 256> low_f_{}, high_f_{};       // of the values of each code
  std::array<std::int64_t, 256> low_i_{}, high_i_{};  // for integers
  std::int64_t n_ = 0;
  bool integer_ = false, exact_ = false;
};

// The values of an int64 or float64 column in 1, 2 or 4 bytes each: integers
// in a small range, decimals like 12.34, or float64 with few distinct values.
//
// Bytes that do not fit in the last cache are waited for, so there every block
// takes only as many bits per value as it needs, where that is a good deal
// less. In the cache bytes are faster: there is nothing to unpack.
class Narrow {
 public:
  // Null when no such form fits nearly all blocks.
  static std::shared_ptr<const Narrow> make(const void* values, bool integer, std::int64_t n);
  static std::shared_ptr<const Narrow> make(std::shared_ptr<const Codes> codes);

  bool integer() const { return integer_; }
  int width() const { return width_; }
  bool in_bits() const { return !blocks_.empty(); }
  std::int64_t size() const { return n_; }
  // Whether the block at row `at` is in here; if not, read the column.
  bool holds(std::int64_t at) const { return whole_ || fits_[static_cast<std::size_t>(at / kScanBlock)]; }
  bool whole() const { return whole_; }
  // Bounds of all values of an int64 column.
  std::int64_t least() const { return least_; }
  std::int64_t most() const { return most_; }
  std::size_t bytes() const { return (codes_ ? codes_->bytes() : data_.size()) + fits_.size() + blocks_.size() * sizeof(Block) + sizeof *this; }

  // Rows at to at + m of a block that is held.
  void ints(std::int64_t at, std::int64_t m, std::int64_t* out) const;
  void floats(std::int64_t at, std::int64_t m, double* out) const;
  // out[i] = value - from, which has to fit.
  void offsets(std::int64_t at, std::int64_t m, std::int64_t from, std::uint32_t* out) const;
  std::int64_t integer_at(std::int64_t row) const;
  double float_at(std::int64_t row) const;

 private:
  Narrow() = default;
  template <class U>
  static std::shared_ptr<Narrow> pack(const std::int64_t* values, std::int64_t n, std::int64_t base);
  template <class U>
  static std::shared_ptr<Narrow> pack(const double* values, std::int64_t n, double base, double unit);

  // A block in bits: `width` for each value less `low`; those that need more
  // have 0 there and follow, first the values, then their 16-bit places.
  struct Block {
    std::int64_t at = 0;  // byte in data_
    std::uint32_t low = 0;
    std::uint16_t odd = 0;
    std::uint8_t width = 0;
    bool gaps = false;  // 0 stands for NaN
  };
  template <class U>
  void squeeze();
  static std::shared_ptr<Narrow> finish(std::shared_ptr<Narrow> made);
  // The block at row `at` as 32-bit items; `low` has to be added to each.
  const std::uint32_t* unpack(std::int64_t at, std::uint32_t* stage, std::uint32_t& low) const;
  std::uint32_t item(std::int64_t row) const;

  const void* data() const { return codes_ ? codes_->data() : data_.data(); }

  std::shared_ptr<const Codes> codes_;  // for few distinct float64 values
  Buffer data_;
  std::vector<std::uint8_t> fits_;
  std::vector<Block> blocks_;  // none: bytes
  std::int64_t base_ = 0, least_ = 0, most_ = 0, n_ = 0;
  double base_f_ = 0, unit_ = 1;  // value = (base + item) / unit
  int width_ = 0;
  bool integer_ = false, whole_ = false;
};

// Row numbers by key, for joins on int64 keys that occur once each and lie
// close together.
class Lookup {
 public:
  // Null when a key repeats or the keys lie too far apart.
  static std::shared_ptr<const Lookup> make(const std::int64_t* keys, std::int64_t n);

  std::int64_t row(std::int64_t key) const {  // -1: no such key
    const auto at = static_cast<std::uint64_t>(key) - static_cast<std::uint64_t>(least_);
    return at < span_ ? rows()[at] : -1;
  }
  std::int64_t size() const { return n_; }
  // Key least() + k has the slot k, below span(). Slot span() is there as well
  // and has no row, like every slot whose key does not occur.
  const std::int32_t* rows() const { return static_cast<const std::int32_t*>(rows_.data()); }
  std::int64_t least() const { return least_; }
  std::uint32_t span() const { return span_; }
  bool full() const { return n_ == static_cast<std::int64_t>(span_); }  // every slot has a row
  std::size_t bytes() const { return rows_.size() + sizeof *this; }

 private:
  Lookup() = default;

  Buffer rows_;
  std::int64_t least_ = 0, n_ = 0;
  std::uint32_t span_ = 0;
};

// A column of the frame a Lookup was made for, in the order of the slots: a
// join that wants the value of a row need not look up the row first.
class ByKey {
 public:
  // `values` has a row for each of the keys. Null for integers that lie too
  // far apart.
  static std::shared_ptr<const ByKey> make(const void* values, bool integer, const Lookup& keys);

  bool integer() const { return integer_; }
  bool belongs(const Lookup& keys) const { return keys_ == &keys; }
  // Integers are 1, 2 or 4 bytes wide, less least(), and the largest item
  // stands for no row. float64 are 8 wide, with NaN for no row.
  int width() const { return width_; }
  std::int64_t least() const { return least_; }
  std::int64_t most() const { return most_; }
  const void* data() const { return data_.data(); }
  std::size_t bytes() const { return data_.size() + sizeof *this; }

 private:
  ByKey() = default;

  Buffer data_;
  const Lookup* keys_ = nullptr;  // only to tell them apart
  std::int64_t least_ = 0, most_ = 0;
  int width_ = 8;
  bool integer_ = false;
};

}  // namespace turbopan::algo
