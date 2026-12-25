cmake_minimum_required(VERSION 3.20)
project(turbopan LANGUAGES CXX)

option(TURBOPAN_TESTS "Build the tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(MSVC)
  add_compile_options(/W4 /permissive- /EHsc /D_CRT_SECURE_NO_WARNINGS)
else()
  # a * b + c rounds twice, as in pandas, also where the processor could do it in one.
  add_compile_options(-Wall -Wextra -ffp-contract=off)
endif()
include(CheckIPOSupported)
check_ipo_supported(RESULT TURBOPAN_LTO OUTPUT _ignored)
if(TURBOPAN_LTO AND CMAKE_BUILD_TYPE STREQUAL "Release")
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
endif()

find_package(Threads REQUIRED)
add_library(turbopan STATIC
  src/core/buffer.cpp src/core/parallel.cpp
  src/io/csv_scan.cpp src/io/csv_write.cpp
  src/ops/aggregate.cpp src/ops/algo.cpp src/ops/factorize.cpp src/ops/join.cpp src/ops/labels.cpp src/ops/numbers.cpp src/ops/packed.cpp
  src/ops/calendar.cpp src/ops/product.cpp src/ops/runs.cpp src/ops/windows.cpp
  src/ops/rank.cpp src/ops/rows.cpp src/ops/scan.cpp src/ops/sort.cpp src/ops/stats.cpp src/ops/strings.cpp src/ops/take.cpp src/ops/text.cpp
  src/simd/basic.cpp src/simd/pick.cpp)
target_include_directories(turbopan PUBLIC include PRIVATE src)
target_link_libraries(turbopan PUBLIC Threads::Threads)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
  target_sources(turbopan PRIVATE src/simd/sse4.cpp src/simd/avx2.cpp src/simd/avx512.cpp src/simd/product_sse4.cpp src/simd/product_avx2.cpp)
  target_compile_definitions(turbopan PRIVATE TURBOPAN_X86)
  if(MSVC)
    set_source_files_properties(src/simd/avx2.cpp src/simd/product_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    set_source_files_properties(src/simd/avx512.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX512)
  else()
    set_source_files_properties(src/simd/sse4.cpp src/simd/product_sse4.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2;-mpopcnt")
    set_source_files_properties(src/simd/avx2.cpp src/simd/product_avx2.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
    set_source_files_properties(src/simd/avx512.cpp PROPERTIES COMPILE_OPTIONS
      "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mpopcnt")
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" OR CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
  target_sources(turbopan PRIVATE src/simd/neon.cpp)  # part of every such processor: no option needed
  target_compile_definitions(turbopan PRIVATE TURBOPAN_ARM64)
endif()

find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
if(NOT pybind11_DIR)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_core python/module.cpp)
target_link_libraries(_core PRIVATE turbopan)
install(TARGETS _core DESTINATION turbopan)

if(TURBOPAN_TESTS)
  enable_testing()
  foreach(name simd algo labels scan strings text csv_scan)
    add_executable(${name}_test tests/${name}_test.cpp)
    target_include_directories(${name}_test PRIVATE src)
    target_link_libraries(${name}_test PRIVATE turbopan)
    add_test(NAME ${name} COMMAND ${name}_test)
  endforeach()
endif()
