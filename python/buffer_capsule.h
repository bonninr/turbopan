// The capsule that owns a Buffer under a numpy array. Its name lets
// shift_view recognise the Buffer (and its NaN padding) behind an array.
#pragma once

#include <pybind11/pybind11.h>

#include "turbopan/buffer.h"

namespace turbopan_py {

inline constexpr const char* kBufferCapsule = "turbopan.buffer";
// The same for memory of references to objects, which end with it.
inline constexpr const char* kObjectsCapsule = "turbopan.objects";

inline pybind11::capsule buffer_capsule(turbopan::Buffer* holder) {
  return pybind11::capsule(holder, kBufferCapsule, [](void* p) { delete static_cast<turbopan::Buffer*>(p); });
}

}  // namespace turbopan_py
