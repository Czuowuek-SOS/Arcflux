cmake_minimum_required(VERSION 3.24)
project(arcflux CXX)

# ArcFlux: Native SYCL / Level Zero inference engine for FLUX.3 Image Klein on Intel Arc Battlemage (Xe2).
# Configure with Intel oneAPI:
#   source /opt/intel/oneapi/setvars.sh --force
#   cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DARCFLUX_AOT_TARGETS=bmg_g21

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ARCFLUX_AOT "Compile SYCL kernels ahead of time for Battlemage" ON)
set(ARCFLUX_AOT_TARGETS "bmg_g21" CACHE STRING "Target Intel GPU architectures (e.g. bmg_g21, bmg_g31)")

set(ARCFLUX_SYCL_FLAGS -fsycl)
if(ARCFLUX_AOT)
  string(REPLACE "," ";" _af_targets "${ARCFLUX_AOT_TARGETS}")
  list(TRANSFORM _af_targets PREPEND "intel_gpu_")
  list(JOIN _af_targets "," _af_targets)
  list(APPEND ARCFLUX_SYCL_FLAGS -fsycl-targets=${_af_targets})
endif()

find_package(ZLIB REQUIRED)

add_library(arcflux_core STATIC
  src/config.cpp
  src/device.cpp
  src/safetensors_mmap.cpp
  src/gguf_file.cpp
  src/kernels.cpp
  src/flux3_dit.cpp
  src/qwen_image21_dit.cpp
  src/qwen_image21_vae.cpp
  src/qwen3_te.cpp
  src/vae.cpp
  src/img_io.cpp
  src/ref_cache.cpp
  src/engine.cpp
  src/hf_download.cpp
  src/http_server.cpp
  src/setup_wizard.cpp
  src/term_preview.cpp
)

target_include_directories(arcflux_core PUBLIC src)
target_link_libraries(arcflux_core PUBLIC ZLIB::ZLIB)
target_compile_options(arcflux_core PUBLIC ${ARCFLUX_SYCL_FLAGS} -O3 -Wall -Wextra)
target_link_options(arcflux_core PUBLIC ${ARCFLUX_SYCL_FLAGS})

# oneMKL SYCL BLAS (INT8 / BF16 / FP16 XMX GEMMs)
file(GLOB _af_mkl_versions /opt/intel/oneapi/mkl/*/lib)
find_library(ARCFLUX_MKL_SYCL_BLAS mkl_sycl_blas HINTS $ENV{MKLROOT}/lib /opt/intel/oneapi/mkl/latest/lib ${_af_mkl_versions})
if(ARCFLUX_MKL_SYCL_BLAS)
  set(_af_mkl_default ON)
else()
  set(_af_mkl_default OFF)
endif()
option(ARCFLUX_MKL "Use oneMKL SYCL BLAS for XMX GEMMs" ${_af_mkl_default})

if(ARCFLUX_MKL)
  if(NOT ARCFLUX_MKL_SYCL_BLAS)
    message(FATAL_ERROR "ARCFLUX_MKL=ON but libmkl_sycl_blas was not found. Source oneAPI setvars.sh or set MKLROOT.")
  endif()
  get_filename_component(_af_mkl_dir "${ARCFLUX_MKL_SYCL_BLAS}" DIRECTORY)
  get_filename_component(_af_mkl_root "${_af_mkl_dir}" DIRECTORY)
  target_include_directories(arcflux_core PUBLIC "${_af_mkl_root}/include")
  target_compile_definitions(arcflux_core PUBLIC ARCFLUX_MKL)
  target_link_directories(arcflux_core PUBLIC "${_af_mkl_dir}")
  target_link_libraries(arcflux_core PUBLIC mkl_sycl_blas mkl_intel_ilp64 mkl_sequential mkl_core)
  target_link_options(arcflux_core PUBLIC "-Wl,-rpath,${_af_mkl_dir}")
  message(STATUS "ArcFlux oneMKL SYCL BLAS: ON (${_af_mkl_dir})")
else()
  message(STATUS "ArcFlux oneMKL SYCL BLAS: OFF")
endif()

# Optional oneDNN SYCL Graph SDPA (hardware Xe2 XMX FlashAttention + Conv2D for VAE)
find_library(ARCFLUX_DNNL_LIB dnnl HINTS /usr/local/lib /usr/lib)
find_path(ARCFLUX_DNNL_INC oneapi/dnnl/dnnl_sycl.hpp HINTS /usr/local/include /usr/include)
if(ARCFLUX_DNNL_LIB AND ARCFLUX_DNNL_INC)
  set(_af_dnnl_default ON)
else()
  set(_af_dnnl_default OFF)
endif()
option(ARCFLUX_ONEDNN "Use oneDNN SYCL Graph SDPA (Xe2 XMX FlashAttention)" ${_af_dnnl_default})
if(ARCFLUX_ONEDNN)
  get_filename_component(_af_dnnl_dir "${ARCFLUX_DNNL_LIB}" DIRECTORY)
  target_include_directories(arcflux_core PUBLIC "${ARCFLUX_DNNL_INC}")
  target_compile_definitions(arcflux_core PUBLIC ARCFLUX_ONEDNN)
  target_link_libraries(arcflux_core PUBLIC "${ARCFLUX_DNNL_LIB}")
  target_link_options(arcflux_core PUBLIC "-Wl,-rpath,${_af_dnnl_dir}")
  message(STATUS "ArcFlux oneDNN SYCL Graph SDPA: ON (${ARCFLUX_DNNL_LIB})")
else()
  message(STATUS "ArcFlux oneDNN SYCL Graph SDPA: OFF")
endif()

# Diagnostic & kernel verification tool
add_executable(arcflux-probe tools/probe.cpp)
target_link_libraries(arcflux-probe PRIVATE arcflux_core)

add_executable(test-kernels tests/test_kernels.cpp)
target_link_libraries(test-kernels PRIVATE arcflux_core)

add_executable(test-dit tests/test_dit.cpp)
target_link_libraries(test-dit PRIVATE arcflux_core)

add_executable(test-qwen3-te tests/test_qwen3_te.cpp)
target_link_libraries(test-qwen3-te PRIVATE arcflux_core)

add_executable(test-qwen21 tools/test_qwen21.cpp)
target_link_libraries(test-qwen21 PRIVATE arcflux_core)

add_executable(arcflux tools/arcflux_cli.cpp)
target_link_libraries(arcflux PRIVATE arcflux_core)
