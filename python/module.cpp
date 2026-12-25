// The kernels as a Python module.
#include <pybind11/pybind11.h>

#include <string>

#include "array_kernels.h"
#include "block_memory.h"
#include "calendar_kernels.h"
#include "csv_kernels.h"
#include "gate.h"
#include "label_kernels.h"
#include "list_kernels.h"
#include "memory_kernels.h"
#include "number_kernels.h"
#include "numpy_kernels.h"
#include "object_kernels.h"
#include "record_kernels.h"
#include "scan_kernels.h"
#include "small_steps.h"
#include "stats_kernels.h"
#include "string_column_kernels.h"
#include "text_kernels.h"
#include "turbopan/parallel.h"
#include "turbopan/simd.h"

PYBIND11_MODULE(_core, m) {
  m.def("simd", [] { return std::string(turbopan::simd::loops().name); });
  auto kernels = m.def_submodule("kernels", "Kernels over numpy arrays");
  kernels.def("thread_count", &turbopan::num_threads);
  turbopan_py::bind_numpy_kernels(kernels);
  turbopan_py::bind_scan_kernels(kernels);
  turbopan_py::bind_block_memory(kernels);
  turbopan_py::bind_gate(kernels);
  turbopan_py::bind_small_steps(kernels);
  turbopan_py::bind_label_kernels(kernels);
  turbopan_py::bind_text_kernels(kernels);
  turbopan_py::bind_array_kernels(kernels);
  turbopan_py::bind_object_kernels(kernels);
  turbopan_py::bind_stats_kernels(kernels);
  turbopan_py::bind_csv_kernels(kernels);
  turbopan_py::bind_list_kernels(kernels);
  turbopan_py::bind_number_kernels(kernels);
  turbopan_py::bind_record_kernels(kernels);
  turbopan_py::bind_string_column_kernels(kernels);
  turbopan_py::bind_memory_kernels(kernels);
  turbopan_py::bind_calendar_kernels(kernels);
}
