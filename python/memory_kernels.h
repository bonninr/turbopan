// A numpy memory handler that keeps freed large blocks for reuse and pads
// them with NaN on both sides.
//
// A fresh block of a few MiB costs a page fault per 4 KiB page on its first
// touch (about 2.5 ms for 8 MiB on Windows), more than most array operations
// themselves. The handler keeps blocks of at least `min_bytes` when numpy
// frees them, up to `max_bytes` in all, and hands them out again for
// requests of the same rounded size. Everything else, and all real
// allocation, goes to the handler that was active before.
//
// numpy's API: PyDataMem_SetHandler / PyDataMem_GetHandler (C-API slots 304
// and 305, numpy >= 1.22), the PyDataMem_Handler struct (version 1) and the
// "mem_handler" capsule name.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "buffer_capsule.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace turbopan_py {

namespace py = pybind11;

namespace detail_memory {

struct Allocator {  // numpy's PyDataMemAllocator
  void* ctx;
  void* (*malloc)(void* ctx, std::size_t size);
  void* (*calloc)(void* ctx, std::size_t nelem, std::size_t elsize);
  void* (*realloc)(void* ctx, void* ptr, std::size_t new_size);
  void (*free)(void* ctx, void* ptr, std::size_t size);
};

struct Handler {  // numpy's PyDataMem_Handler
  char name[127];
  std::uint8_t version;
  Allocator allocator;
};

// Large blocks carry kPad bytes of NaN on each side, so a float64 shift by up
// to kPad / 8 places can be a view (shift_view).
constexpr std::size_t kPad = 64;
constexpr std::uint64_t kNaN = 0x7FF8000000000000ULL;  // numpy's nan
constexpr std::size_t kLargest = SIZE_MAX - (std::size_t{1} << 16);

struct Block {
  std::size_t size;  // kept: rounded size; drop: real allocation size
  void* ptr;         // kept: user pointer; drop: allocation start
};

struct Live {
  std::size_t rounded;
  std::size_t size;  // requested
};

struct State {
  std::mutex lock;
  Allocator next{};  // set once; it allocated every block this handler gave out
  bool chained = false;
  std::atomic<std::size_t> min_bytes{std::size_t{1} << 18};
  std::size_t max_bytes = 0;  // 0: keep nothing
  std::unordered_map<void*, Live> live;  // large blocks given out (user pointer)
  std::vector<Block> kept;               // oldest first
  std::size_t kept_bytes = 0;
  std::uint64_t hits = 0, misses = 0;
  PyObject* ours = nullptr;      // our capsule
  PyObject* previous = nullptr;  // the handler ours replaced
};

// Never destroyed: arrays may be freed while the interpreter shuts down.
inline State& state() {
  static State* s = new State;
  return *s;
}

inline std::size_t rounded(std::size_t size) { return (size + 4095) & ~std::size_t{4095}; }

inline void fill_pad(char* p) {
  for (std::size_t i = 0; i < kPad; i += 8) std::memcpy(p + i, &kNaN, 8);
}

inline void mark(void* user, std::size_t size) {
  fill_pad(static_cast<char*>(user) - kPad);
  fill_pad(static_cast<char*>(user) + size);
}

inline Block dropped(std::size_t rounded_size, void* user) {
  return {rounded_size + 2 * kPad, static_cast<char*>(user) - kPad};
}

// A kept block of exactly `size` bytes, or null. Lock held.
inline void* take(State& s, std::size_t size) {
  for (std::size_t i = s.kept.size(); i-- > 0;) {
    if (s.kept[i].size != size) continue;
    void* p = s.kept[i].ptr;
    s.kept.erase(s.kept.begin() + static_cast<std::ptrdiff_t>(i));
    s.kept_bytes -= size;
    ++s.hits;
    return p;
  }
  ++s.misses;
  return nullptr;
}

// Keeps a large block for reuse or queues it for freeing. Lock held.
inline void retire(State& s, void* user, std::size_t r, std::vector<Block>& drop) {
  if (r > s.max_bytes) {
    drop.push_back(dropped(r, user));
    return;
  }
  std::size_t evict = 0;
  while (s.kept_bytes + r > s.max_bytes) {
    s.kept_bytes -= s.kept[evict].size;
    drop.push_back(dropped(s.kept[evict].size, s.kept[evict].ptr));
    ++evict;
  }
  s.kept.erase(s.kept.begin(), s.kept.begin() + static_cast<std::ptrdiff_t>(evict));
  s.kept.push_back({r, user});
  s.kept_bytes += r;
}

inline void free_all(State& s, const std::vector<Block>& drop) {
  for (const Block& b : drop) s.next.free(s.next.ctx, b.ptr, b.size);
}

inline bool is_large(const State& s, std::size_t size) {
  return size >= s.min_bytes.load(std::memory_order_relaxed) && size <= kLargest;
}

inline void* cached_malloc(void*, std::size_t size) {
  State& s = state();
  if (!is_large(s, size)) return s.next.malloc(s.next.ctx, size);
  const std::size_t r = rounded(size);
  std::unique_lock guard(s.lock);
  void* p = take(s, r);
  if (!p) {
    guard.unlock();
    void* base = s.next.malloc(s.next.ctx, r + 2 * kPad);
    if (!base) return nullptr;
    p = static_cast<char*>(base) + kPad;
    guard.lock();
  }
  s.live[p] = {r, size};
  guard.unlock();
  mark(p, size);
  return p;
}

// Set for the time of one array: whoever asks writes every byte, zeros would
// be for nothing. The allocator clears it if it went along.
inline bool& without_zeros() {
  static thread_local bool set = false;
  return set;
}

inline void* cached_calloc(void* ctx, std::size_t nelem, std::size_t elsize) {
  State& s = state();
  if (elsize != 0 && nelem > SIZE_MAX / elsize) return s.next.calloc(s.next.ctx, nelem, elsize);
  const std::size_t size = nelem * elsize;
  if (!is_large(s, size)) return s.next.calloc(s.next.ctx, nelem, elsize);
  if (std::exchange(without_zeros(), false)) return cached_malloc(ctx, size);
  const std::size_t r = rounded(size);
  std::unique_lock guard(s.lock);
  void* p = take(s, r);
  if (p) {
    s.live[p] = {r, size};
    guard.unlock();
    std::memset(p, 0, size);
  } else {
    guard.unlock();
    void* base = s.next.calloc(s.next.ctx, 1, r + 2 * kPad);
    if (!base) return nullptr;
    p = static_cast<char*>(base) + kPad;
    guard.lock();
    s.live[p] = {r, size};
    guard.unlock();
  }
  mark(p, size);
  return p;
}

inline void cached_free(void*, void* ptr, std::size_t size) {
  State& s = state();
  if (!ptr) return;
  if (!is_large(s, size)) {
    s.next.free(s.next.ctx, ptr, size);
    return;
  }
  std::vector<Block> drop;
  {
    std::lock_guard guard(s.lock);
    const auto it = s.live.find(ptr);
    if (it == s.live.end()) {
      drop.push_back({size, ptr});  // not one of ours
    } else {
      const std::size_t r = it->second.rounded;
      s.live.erase(it);
      retire(s, ptr, r, drop);
    }
  }
  free_all(s, drop);
}

inline void* cached_realloc(void* ctx, void* ptr, std::size_t new_size) {
  State& s = state();
  if (!ptr) return cached_malloc(ctx, new_size);
  Live old{};
  bool padded = false;
  {
    std::lock_guard guard(s.lock);
    const auto it = s.live.find(ptr);
    if (it != s.live.end()) {
      old = it->second;
      padded = true;
      s.live.erase(it);
    }
  }
  const bool large = is_large(s, new_size);
  if (!padded && !large) return s.next.realloc(s.next.ctx, ptr, new_size);
  if (!padded) {
    // Unpadded -> large: grow, then move the data behind the head pad. The
    // old size is unknown; bytes past it are indeterminate either way.
    const std::size_t r = rounded(new_size);
    char* base = static_cast<char*>(s.next.realloc(s.next.ctx, ptr, r + 2 * kPad));
    if (!base) return nullptr;
    std::memmove(base + kPad, base, new_size);
    char* p = base + kPad;
    {
      std::lock_guard guard(s.lock);
      s.live[p] = {r, new_size};
    }
    mark(p, new_size);
    return p;
  }
  if (!large) {  // padded -> small: plain block
    void* q = s.next.malloc(s.next.ctx, new_size);
    if (!q) {
      std::lock_guard guard(s.lock);
      s.live[ptr] = old;
      return nullptr;
    }
    std::memcpy(q, ptr, std::min(old.size, new_size));
    std::vector<Block> drop;
    {
      std::lock_guard guard(s.lock);
      retire(s, ptr, old.rounded, drop);
    }
    free_all(s, drop);
    return q;
  }
  const std::size_t r = rounded(new_size);
  char* p = static_cast<char*>(ptr);
  if (r != old.rounded) {
    char* base = static_cast<char*>(s.next.realloc(s.next.ctx, p - kPad, r + 2 * kPad));
    if (!base) {
      std::lock_guard guard(s.lock);
      s.live[ptr] = old;
      return nullptr;
    }
    p = base + kPad;
  }
  {
    std::lock_guard guard(s.lock);
    s.live[p] = {r, new_size};
  }
  fill_pad(p + new_size);
  return p;
}

// Requested size of the live large block that starts at p.
inline bool padded_block(const void* p, std::size_t& size) {
  State& s = state();
  std::lock_guard guard(s.lock);
  const auto it = s.live.find(const_cast<void*>(p));
  if (it == s.live.end()) return false;
  size = it->second.size;
  return true;
}

inline Handler& handler() {
  static Handler h = [] {
    Handler x{};
    std::strncpy(x.name, "turbopan_cache", sizeof(x.name) - 1);
    x.version = 1;
    x.allocator = Allocator{nullptr, cached_malloc, cached_calloc, cached_realloc, cached_free};
    return x;
  }();
  return h;
}

using GetHandler = PyObject* (*)();
using SetHandler = PyObject* (*)(PyObject*);

// numpy's C-API table, or null.
inline void** numpy_api() {
  for (const char* name : {"numpy._core._multiarray_umath", "numpy.core._multiarray_umath"}) {
    try {
      py::object capsule = py::module_::import(name).attr("_ARRAY_API");
      void* table = PyCapsule_GetPointer(capsule.ptr(), nullptr);
      if (table) return static_cast<void**>(table);
      PyErr_Clear();
    } catch (const py::error_already_set&) {
    }
  }
  return nullptr;
}

inline void release_kept(State& s) {
  std::vector<Block> drop;
  {
    std::lock_guard guard(s.lock);
    drop.swap(s.kept);
    s.kept_bytes = 0;
  }
  for (Block& b : drop) b = dropped(b.size, b.ptr);
  free_all(s, drop);
}

}  // namespace detail_memory

// Makes the caching handler numpy's handler in the current context. The
// caller checks that numpy is at least 1.22. min_bytes counts from the first
// call on.
// Lets the C library keep the memory of freed blocks at once as it does by
// itself after a block of 32 MiB was freed. That never happens where the
// handler above keeps the large blocks, and then blocks of some 100 KiB go back
// to the system at every free, for page faults at the next use.
inline void keep_freed_memory() {
#if defined(__GLIBC__)
  static std::once_flag once;
  std::call_once(once, [] {
    const char* tuned = std::getenv("GLIBC_TUNABLES");
    if ((tuned && std::strstr(tuned, "glibc.malloc.")) || std::getenv("MALLOC_MMAP_THRESHOLD_") || std::getenv("MALLOC_TRIM_THRESHOLD_")) return;
    mallopt(M_MMAP_THRESHOLD, 32 << 20);
    mallopt(M_TRIM_THRESHOLD, 64 << 20);
  });
#endif
}

inline bool install_allocator(std::size_t min_bytes, std::size_t max_bytes) {
  using namespace detail_memory;
  keep_freed_memory();
  void** api = numpy_api();
  if (!api) return false;
  const auto get = reinterpret_cast<GetHandler>(api[305]);
  const auto set = reinterpret_cast<SetHandler>(api[304]);
  State& s = state();
  if (!s.ours) {
    s.ours = PyCapsule_New(&handler(), "mem_handler", nullptr);  // kept for good
    if (!s.ours) throw py::error_already_set();
  }
  PyObject* current = get();
  if (!current) throw py::error_already_set();
  py::object current_ref = py::reinterpret_steal<py::object>(current);
  if (current == s.ours) return true;
  if (!s.chained) {
    auto* h = static_cast<Handler*>(PyCapsule_GetPointer(current, "mem_handler"));
    if (!h) throw py::error_already_set();
    if (h->version < 1) return false;
    s.next = h->allocator;  // fixed from now on: live blocks came from it
    s.min_bytes.store(std::max<std::size_t>(min_bytes, 4096), std::memory_order_relaxed);
    s.chained = true;
    Py_INCREF(current);
    s.previous = current;
  } else if (current != s.previous) {
    return false;  // another handler took over since; leave it alone
  }
  {
    std::lock_guard guard(s.lock);
    s.max_bytes = max_bytes;
  }
  PyObject* old = set(s.ours);
  if (!old) throw py::error_already_set();
  Py_DECREF(old);
  return true;
}

// Restores the previous handler in the current context and frees the kept
// blocks. Arrays allocated meanwhile still free through this handler.
inline void uninstall_allocator() {
  using namespace detail_memory;
  State& s = state();
  if (!s.chained) return;
  {
    std::lock_guard guard(s.lock);
    s.max_bytes = 0;
  }
  release_kept(s);
  void** api = numpy_api();
  if (!api) return;
  PyObject* current = reinterpret_cast<GetHandler>(api[305])();
  if (!current) throw py::error_already_set();
  const bool ours = current == s.ours;
  Py_DECREF(current);
  if (!ours) return;
  PyObject* old = reinterpret_cast<SetHandler>(api[304])(s.previous);
  if (!old) throw py::error_already_set();
  Py_DECREF(old);
}

// x shifted by `periods` (fill NaN) as a view of x's own block, when the
// places it exposes lie in the block's NaN padding; else None. x: float64,
// 1-D or one row, contiguous along the shifted axis.
inline py::object shift_view(const py::array& values, std::int64_t periods) {
  using namespace detail_memory;
  if (!values.dtype().is(py::dtype::of<double>()) || !values.writeable()) return py::none();
  const py::ssize_t nd = values.ndim();
  if (nd != 1 && !(nd == 2 && values.shape(0) == 1)) return py::none();
  const std::int64_t n = values.shape(nd - 1);
  constexpr std::int64_t most = kPad / 8;
  if (n == 0 || values.strides(nd - 1) != 8 || periods == 0 || periods > most || periods < -most) {
    return py::none();
  }
  // The block under values: a numpy allocation of ours, or a padded Buffer.
  static_assert(turbopan::Buffer::kPad == kPad);
  std::uintptr_t P = 0;
  std::size_t S = 0;
  py::object o = values;
  for (;;) {
    const auto a = py::reinterpret_borrow<py::array>(o);
    if (a.owndata()) {
      P = reinterpret_cast<std::uintptr_t>(a.data());
      if (!padded_block(a.data(), S)) return py::none();
      break;
    }
    py::object b = a.base();
    if (!b) return py::none();
    if (PyCapsule_CheckExact(b.ptr())) {
      const char* name = PyCapsule_GetName(b.ptr());
      if (!name || std::strcmp(name, kBufferCapsule) != 0) return py::none();
      const auto* buf = static_cast<const turbopan::Buffer*>(PyCapsule_GetPointer(b.ptr(), kBufferCapsule));
      if (!buf || !buf->padded()) return py::none();
      P = reinterpret_cast<std::uintptr_t>(buf->data());
      S = buf->size();
      break;
    }
    if (!py::isinstance<py::array>(b)) return py::none();
    o = std::move(b);
  }
  const auto d = reinterpret_cast<std::uintptr_t>(values.data());
  const std::uintptr_t lo = P - kPad, hi = P + S + kPad, bytes = static_cast<std::uintptr_t>(n) * 8;
  if (d < lo || d + bytes > hi) return py::none();
  const std::uintptr_t k = static_cast<std::uintptr_t>(periods > 0 ? periods : -periods) * 8;
  std::uintptr_t e0, e1;  // places the shift exposes
  if (periods > 0) {
    if (d < lo + k || d > P) return py::none();
    e0 = d - k;
    e1 = d;
  } else {
    e0 = d + bytes;
    e1 = e0 + k;
    if (e1 > hi || e0 < P + S) return py::none();
  }
  for (std::uintptr_t q = e0; q < e1; q += 8) {
    std::uint64_t x;
    std::memcpy(&x, reinterpret_cast<const void*>(q), 8);
    if (x != kNaN) return py::none();
  }
  std::vector<py::ssize_t> shape(values.shape(), values.shape() + nd);
  std::vector<py::ssize_t> strides(values.strides(), values.strides() + nd);
  const std::uintptr_t start = periods > 0 ? d - k : d + k;
  return py::array(values.dtype(), shape, strides, reinterpret_cast<const void*>(start), values);
}

inline void bind_memory_kernels(py::module_& m) {
  m.def("shift_view", &shift_view, py::arg("values"), py::arg("periods"));
  m.def("install_allocator", &install_allocator, py::arg("min_bytes") = std::size_t{1} << 18,
        py::arg("max_bytes") = std::size_t{256} << 20);
  m.def("uninstall_allocator", &uninstall_allocator);
  m.def("trim_allocator", [] { detail_memory::release_kept(detail_memory::state()); });
  m.def("allocator_stats", [] {
    auto& s = detail_memory::state();
    std::uint64_t hits, misses;
    std::size_t kept_bytes, kept_blocks, live_blocks;
    {
      // No Python objects while the lock is held: a collection could free an
      // array, which takes the lock.
      std::lock_guard guard(s.lock);
      hits = s.hits;
      misses = s.misses;
      kept_bytes = s.kept_bytes;
      kept_blocks = s.kept.size();
      live_blocks = s.live.size();
    }
    py::dict d;
    d["hits"] = hits;
    d["misses"] = misses;
    d["kept_bytes"] = kept_bytes;
    d["kept_blocks"] = kept_blocks;
    d["live_blocks"] = live_blocks;
    return d;
  });
}

}  // namespace turbopan_py
