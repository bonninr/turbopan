// Kernels for products of matrices of 64-bit whole numbers. Internal.
#pragma once

#include <cstdint>

namespace turbopan::simd {

// tile(k, a, b, out, row): out[i * row + j] += the sum over k of a and b, which
// lie in strips of `rows` and `columns` items side by side.
struct Tiles {
  std::int64_t rows, columns;
  void (*tile)(std::int64_t k, const std::uint64_t* a, const std::uint64_t* b, std::uint64_t* out, std::int64_t row);
};
struct Products {
  Tiles narrow, wide;  // narrow: all items fit 32 bits, with their sign
};
namespace avx2_product {
Products products();
}
namespace sse4_product {
Products products();
}
const Products* products();  // null where there are none for this processor

}  // namespace turbopan::simd
