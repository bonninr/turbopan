#include "turbopan/buffer.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace turbopan {
namespace {

constexpr std::align_val_t kLine{64};
constexpr std::size_t kMostKept = std::size_t{256} << 20;

// Freed blocks of this thread, the latest last. A block touched before costs
// no page faults.
struct Kept {
  struct Block {
    void* start;
    std::size_t room;
  };
  std::vector<Block> blocks;
  std::size_t bytes = 0;
};

// Never destroyed: a buffer may be freed while the thread ends.
Kept& kept() {
  static thread_local Kept* k = new Kept;
  return *k;
}

std::size_t room_for(std::size_t bytes) { return bytes >= Buffer::kPadFrom ? bytes + 2 * Buffer::kPad : bytes; }

void* obtain(std::size_t room) {
  if (room >= Buffer::kPadFrom) {
    Kept& k = kept();
    const auto found = std::find_if(k.blocks.rbegin(), k.blocks.rend(), [&](const auto& b) { return b.room == room; });
    if (found != k.blocks.rend()) {
      void* start = found->start;
      k.blocks.erase(std::next(found).base());
      k.bytes -= room;
      return start;
    }
  }
  return ::operator new(room, kLine);
}

void give_back(void* start, std::size_t room) noexcept {
  Kept& k = kept();
  if (room >= Buffer::kPadFrom && k.bytes + room <= kMostKept) {
    try {
      k.blocks.push_back({start, room});
      k.bytes += room;
      return;
    } catch (const std::bad_alloc&) {
    }
  }
  ::operator delete(start, kLine);
}

void write_nan(char* to) {
  static_assert(Buffer::kPad % sizeof(double) == 0);
  const std::uint64_t nan = 0x7FF8000000000000;  // the one numpy writes
  for (std::size_t i = 0; i < Buffer::kPad; i += sizeof nan) std::memcpy(to + i, &nan, sizeof nan);
}

}  // namespace

Buffer::Buffer(std::size_t bytes) {
  if (!bytes) return;
  if (bytes > std::numeric_limits<std::size_t>::max() - 4 * kPad) throw std::bad_alloc();
  at_ = static_cast<char*>(obtain(room_for(bytes)));
  bytes_ = bytes;
  if (!padded()) return;
  write_nan(at_);
  at_ += kPad;
  write_nan(at_ + bytes);
}

Buffer::~Buffer() {
  if (at_) give_back(padded() ? at_ - kPad : at_, room_for(bytes_));
}

void Buffer::resize(std::size_t bytes) {
  if (bytes == bytes_) return;
  Buffer other(bytes);
  if (const std::size_t same = std::min(bytes, bytes_)) std::memcpy(other.at_, at_, same);
  *this = std::move(other);
}

}  // namespace turbopan
