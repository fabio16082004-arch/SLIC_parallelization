cmake_minimum_required(VERSION 3.20)
project(SLIC CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(OpenMP REQUIRED)

# =====================================================================
#  Library: the SLIC algorithm (sequential, AoS, SoA, experimental variants)
# =====================================================================
add_library(slic_lib
        src/color.cpp
        src/draw.cpp
        src/slic_sequential.cpp
        src/slic_aos.cpp
        src/slic_soa.cpp
        src/connectivity.cpp
        src/variants_strategy.cpp
        src/variants_sync.cpp)

target_include_directories(slic_lib PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(slic_lib PUBLIC ${OpenCV_LIBS} OpenMP::OpenMP_CXX)
target_compile_definitions(slic_lib PUBLIC PROJECT_DIR="${CMAKE_SOURCE_DIR}")

# =====================================================================
#  Vectorization: native (with SIMD) or none (scalar)
# =====================================================================
set(SIMD_MODE "native" CACHE STRING "Vectorization: native or none")

if (SIMD_MODE STREQUAL "native")
    target_compile_options(slic_lib PUBLIC -O3 -march=native)
elseif (SIMD_MODE STREQUAL "none")
    target_compile_options(slic_lib PUBLIC -O3 -fno-tree-vectorize)
    target_compile_definitions(slic_lib PUBLIC SLIC_NO_SIMD)
else()
    message(FATAL_ERROR "SIMD_MODE must be native or none")
endif()

target_compile_definitions(slic_lib PUBLIC SIMD_MODE_NAME="${SIMD_MODE}")
message(STATUS "SIMD_MODE = ${SIMD_MODE}")

# =====================================================================
#  Sanitizers (for correctness checks, not for measurements)
# =====================================================================
option(USE_ASAN "AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(USE_TSAN "ThreadSanitizer" OFF)

if (USE_ASAN AND USE_TSAN)
    message(FATAL_ERROR "ASan and TSan can't be used at the same time")
endif()

if (USE_ASAN)
    target_compile_options(slic_lib PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(slic_lib PUBLIC -fsanitize=address,undefined)
endif()

if (USE_TSAN)
    target_compile_options(slic_lib PUBLIC -fsanitize=thread -fno-omit-frame-pointer -g)
    target_link_options(slic_lib PUBLIC -fsanitize=thread)
endif()

# =====================================================================
#  Benchmark: timing, correctness checks, datasets and experiments
# =====================================================================
add_library(bench_lib
        bench/benchmark.cpp
        bench/correctness.cpp
        bench/datasets.cpp
        bench/experiments.cpp)

target_include_directories(bench_lib PUBLIC ${CMAKE_SOURCE_DIR}/bench)
target_link_libraries(bench_lib PUBLIC slic_lib)

# =====================================================================
#  Executables
# =====================================================================
add_executable(slic_bench bench/main.cpp)              # ./slic_bench <experiment> ...
target_link_libraries(slic_bench PRIVATE bench_lib)

add_executable(slic_pagefault bench/main_pagefault.cpp)
target_link_libraries(slic_pagefault PRIVATE bench_lib)
