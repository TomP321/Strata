# Strata Engine - top-level build.
#
# Keep native code for the reference RTX 4060 Ti cards and PTX for other
# Ampere or newer cards. Each host can also supply its own CUDAARCHS.
cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES "89-real;80-virtual" CACHE STRING "CUDA architectures for the local GPUs")
endif()
project(strata VERSION 0.1.92 LANGUAGES CXX CUDA)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  message(FATAL_ERROR "This distribution targets Linux x86-64 with NVIDIA CUDA.")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# A distribution's CUDA libraries can precede the ones beside nvcc.
# Use the selected compiler's toolkit unless the builder chose a root.
if(NOT CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
  set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
endif()
# Reconfiguring an existing build can leave find_library results from
# another CUDA major. Only refresh a library whose version disagrees.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  foreach(_lib CUDA_CUDART CUDA_cudart_LIBRARY CUDA_cublas_LIBRARY CUDA_cublasLt_LIBRARY)
    if(EXISTS "${${_lib}}")
      file(REAL_PATH "${${_lib}}" _path)
      if(_path MATCHES "[.]so[.]([0-9]+)([.]|$)")
        if(NOT CMAKE_CUDA_COMPILER_VERSION MATCHES "^${CMAKE_MATCH_1}[.]")
          unset(${_lib} CACHE)
        endif()
      endif()
    endif()
  endforeach()
endif()
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")

option(STRATA_BUILD_TESTS "Build the host tests for strata-dsv41" ON)
option(STRATA_BUILD_CUDA_TESTS "Build the CUDA output head and prefill tests for strata-dsv41" OFF)
if(STRATA_BUILD_TESTS OR STRATA_BUILD_CUDA_TESTS)
  enable_testing()
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/quant.cmake)
strata_quant_layer()

# ---- strata-dsv41: DeepSeek-V4.1-Flash-1214 CUDA + AVX2/AVX-512 engine (src/dsv41) ----
add_subdirectory(src/dsv41 dsv41)
