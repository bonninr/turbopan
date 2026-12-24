// Memory for results: aligned to a cache line, kept for reuse when freed.
#pragma once

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace turbopan {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Bytes that nothing has written yet. From kPadFrom bytes on, kPad bytes of
// NaN (as float64) lie on either side, so that a shift by a few places can be
// a view.
class Buffer {
 public:
  static constexpr std::size_t kPad = 64;
  static constexpr std::size_t kPadFrom = std::size_t{1} << 16;

  Buffer() = default;
  explicit Buffer(std::size_t bytes);
  Buffer(Buffer&& from) noexcept : at_(std::exchange(from.at_, nullptr)), bytes_(std::exchange(from.bytes_, 0)) {}
  Buffer(const Buffer& from) : Buffer(from.bytes_) {
    if (bytes_) std::memcpy(at_, from.at_, bytes_);
  }
  Buffer& operator=(Buffer from) noexcept {
    std::swap(at_, from.at_);
    std::swap(bytes_, from.bytes_);
    return *this;
  }
  ~Buffer();

  void* data() { return at_; }
  const void* data() const { return at_; }
  std::size_t size() const { return bytes_; }
  bool padded() const { return bytes_ >= kPadFrom; }

  // Keeps what fits.
  void resize(std::size_t bytes);

 private:
  char* at_ = nullptr;
  std::size_t bytes_ = 0;
};

}  // namespace turbopan
