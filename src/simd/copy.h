#pragma once

#include <cstring>

// memcpy for loops: the checks that some systems build into it keep a call
// where a load or a store would do.
#if defined(__GNUC__)
#define TURBOPAN_COPY __builtin_memcpy
#else
#define TURBOPAN_COPY std::memcpy
#endif
