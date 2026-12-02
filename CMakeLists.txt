#-------------------------------------------------------------------#
# Project configuration
#-------------------------------------------------------------------#
cmake_minimum_required(VERSION 3.26)

# Selects include/fast_deconv/backend/<name> (headers) and src/fast_deconv/backend/<name> (implementations).
set(FAST_DECONV_BACKEND "host" CACHE STRING "Compute backend: cuda | hip | host")
set_property(CACHE FAST_DECONV_BACKEND PROPERTY STRINGS cuda hip host)

if(NOT FAST_DECONV_BACKEND MATCHES "^(cuda|hip|host)$")
  message(FATAL_ERROR "FAST_DECONV_BACKEND must be 'cuda', 'hip', or 'host', got '${FAST_DECONV_BACKEND}'")
endif()

set(FAST_DECONV_WITH_CUDA OFF)
set(FAST_DECONV_WITH_HIP OFF)
set(FAST_DECONV_WITH_HOST OFF)
if(FAST_DECONV_BACKEND STREQUAL "cuda")
  set(FAST_DECONV_WITH_CUDA ON)
elseif(FAST_DECONV_BACKEND STREQUAL "hip")
  set(FAST_DECONV_WITH_HIP ON)
elseif(FAST_DECONV_BACKEND STREQUAL "host")
  set(FAST_DECONV_WITH_HOST ON)
endif()

set(_fd_languages CXX)
if(FAST_DECONV_WITH_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA architectures to build")
  endif()
  list(APPEND _fd_languages CUDA)
elseif(FAST_DECONV_WITH_HIP)
  if(DEFINED ENV{ROCM_PATH})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
  elseif(EXISTS "/opt/rocm")
    list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
  endif()
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    if(DEFINED ENV{HIPARCHS})
      set(CMAKE_HIP_ARCHITECTURES "$ENV{HIPARCHS}" CACHE STRING "HIP architectures to build")
    elseif(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
      set(CMAKE_HIP_ARCHITECTURES "native" CACHE STRING "HIP architectures to build")
    endif()
  endif()
  list(APPEND _fd_languages HIP)
endif()

project(fast_deconv LANGUAGES ${_fd_languages})

# The provider reads CMAKE_CXX_STANDARD when constructing its Conan profile.
# Keep the target feature below too, so consumers inherit the API requirement.
if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# clangd cannot read nvcc --options-file; keep GPU include paths inline in compile_commands.json.
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)
set(CMAKE_HIP_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

option(FAST_DECONV_BUILD_TOOLS "Build the replay executable" OFF)
option(FAST_DECONV_BUILD_BENCHMARKS "Build the Google Benchmark suite" OFF)
option(FAST_DECONV_WITH_PROFILER "Enable core/profiler.hpp: NVTX on cuda, ROCTX on hip, Tracy on host" OFF)
if(SKBUILD)
  # Disable C++ tests and benchmarks for Python builds, even if the cache previously enabled them.
  set(BUILD_TESTING OFF)
  set(FAST_DECONV_BUILD_BENCHMARKS OFF)
endif()
include(CTest)

set(CONAN_ARGS "" CACHE STRING "Additional Conan arguments (semicolon-separated)")
# The dependency provider runs on the first find_package(), including toolkit
# discovery. Set all graph options before any such call.
if(SKBUILD)
  set(_fd_python_module True)
else()
  set(_fd_python_module False)
endif()
if(BUILD_TESTING)
  set(_fd_with_tests True)
else()
  set(_fd_with_tests False)
endif()
if(FAST_DECONV_BUILD_BENCHMARKS)
  set(_fd_with_benchmarks True)
else()
  set(_fd_with_benchmarks False)
endif()
list(APPEND CONAN_INSTALL_ARGS
  ${CONAN_ARGS}
  "--options=fast-deconv/*:python_module=${_fd_python_module}"
  "--options=fast-deconv/*:backend=${FAST_DECONV_BACKEND}"
  "--options=fast-deconv/*:with_tests=${_fd_with_tests}"
  "--options=fast-deconv/*:with_benchmarks=${_fd_with_benchmarks}"
)
if(BUILD_TESTING OR FAST_DECONV_BUILD_BENCHMARKS)
  # Dependencies never build their own tests; `&:` scopes the second conf to this project.
  list(APPEND CONAN_INSTALL_ARGS "--conf=tools.build:skip_test=True" "--conf=&:tools.build:skip_test=False")
endif()

#-------------------------------------------------------------------#
# Host sanitizers (ASan + UBSan)
#-------------------------------------------------------------------#
# Instruments host code; use compute-sanitizer for CUDA device code.
# Environment workarounds for GPU sanitizer test runs, when needed:
#   ASAN_OPTIONS=protect_shadow_gap=0               # add :alloc_dealloc_mismatch=0 on ROCm 6.1 (librocfft)
#   LSAN_OPTIONS=suppressions=<repo>/tests/lsan_suppressions.txt
option(FAST_DECONV_SANITIZE "Build host code with ASan + UBSan" OFF)

if(FAST_DECONV_SANITIZE)
  # nvcc splits -Xcompiler arguments on commas, so -fsanitize=address,undefined
  # must be passed as separate flags.
  set(_fd_san_flags
    -fsanitize=address
    -fsanitize=undefined
    -fno-sanitize-recover=undefined  # make UBSan findings fail the test
    -fno-omit-frame-pointer
  )
  set(_fd_san_flags_cuda "")
  set(_fd_san_flags_hip "")
  foreach(_flag IN LISTS _fd_san_flags)
    list(APPEND _fd_san_flags_cuda "-Xcompiler=${_flag}")
    # -Xarch_host keeps ASan/UBSan on host code only; bare flags would instrument HIP device bitcode.
    list(APPEND _fd_san_flags_hip "SHELL:-Xarch_host ${_flag}")
  endforeach()

  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:${_fd_san_flags}>"
    "$<$<COMPILE_LANGUAGE:CUDA>:${_fd_san_flags_cuda}>"
    "$<$<COMPILE_LANGUAGE:HIP>:${_fd_san_flags_hip}>"
  )
  # Sanitized executables and the Python module link with the CXX driver.
  add_link_options(-fsanitize=address -fsanitize=undefined)
endif()

#-------------------------------------------------------------------#
# Dependencies
#-------------------------------------------------------------------#
if(FAST_DECONV_WITH_CUDA)
  find_package(CUDAToolkit REQUIRED)
elseif(FAST_DECONV_WITH_HIP)
  find_package(hip CONFIG REQUIRED)
  find_package(hipfft CONFIG REQUIRED)
  find_package(hipcub CONFIG REQUIRED)
  find_package(rocthrust CONFIG REQUIRED)
endif()

find_package(fmt CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(emu CONFIG REQUIRED)

if(FAST_DECONV_WITH_PROFILER AND FAST_DECONV_WITH_HOST)
  # Not from conan: conancenter tops out at 0.13.1, and the client must match
  # the server version exactly. One .cpp file, so building it here is cheap.
  include(FetchContent)
  FetchContent_Declare(tracy
    GIT_REPOSITORY https://github.com/wolfpld/tracy.git
    GIT_TAG v0.14.1
    GIT_SHALLOW TRUE
  )
  # Both default OFF upstream; TRACY_ENABLE is what compiles the client in at all,
  # and on_demand keeps a run with no profiler attached from buffering or costing.
  set(TRACY_ENABLE ON CACHE BOOL "" FORCE)
  set(TRACY_ON_DEMAND ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(tracy)
endif()

if(FAST_DECONV_WITH_HOST)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  find_package(Threads REQUIRED)

  # Not on conancenter, and its own CMakeLists builds only the Python module:
  # SOURCE_SUBDIR points at a directory without one, so only the sources are fetched.
  include(FetchContent)
  FetchContent_Declare(ducc
    GIT_REPOSITORY https://gitlab.mpcdf.mpg.de/mtr/ducc.git
    GIT_TAG ducc0_0_41_1
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR src
  )
  FetchContent_MakeAvailable(ducc)
  # fft_inst1.cc instantiates the float transforms; the infra sources back mav and the thread pool.
  add_library(ducc0_fft STATIC
    ${ducc_SOURCE_DIR}/src/ducc0/fft/fft_inst1.cc
    ${ducc_SOURCE_DIR}/src/ducc0/infra/threading.cc
    ${ducc_SOURCE_DIR}/src/ducc0/infra/mav.cc
    ${ducc_SOURCE_DIR}/src/ducc0/infra/string_utils.cc
  )
  target_include_directories(ducc0_fft SYSTEM PUBLIC ${ducc_SOURCE_DIR}/src)
  target_compile_features(ducc0_fft PUBLIC cxx_std_17)
  set_target_properties(ducc0_fft PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(ducc0_fft PRIVATE Threads::Threads)
  target_compile_options(ducc0_fft PRIVATE -march=native)
endif()

#-------------------------------------------------------------------#
# Core library
#-------------------------------------------------------------------#

# Collect the selected backend's implementations. CONFIGURE_DEPENDS makes
# additions and removals trigger CMake regeneration during the build.
file(GLOB_RECURSE FAST_DECONV_BACKEND_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/fast_deconv/backend/${FAST_DECONV_BACKEND}/*.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/fast_deconv/backend/${FAST_DECONV_BACKEND}/*.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/src/fast_deconv/backend/${FAST_DECONV_BACKEND}/*.cpp
)

# Written once against fd_backend/core/{reduce,for_each}.hpp; under CUDA/HIP, the GPU compiler
# builds them to instantiate the device side.
set(FAST_DECONV_GENERIC_SOURCES
    src/fast_deconv/matrix/argmax.cpp
    src/fast_deconv/morphology/roi.cpp
    src/fast_deconv/matrix/tiled_argmax.cpp
    src/fast_deconv/matrix/stats.cpp
    src/fast_deconv/common/mask.cpp
    src/fast_deconv/common/subtract.cpp
    src/fast_deconv/common/multi_frequency.cpp
    src/fast_deconv/linalg/linalg.cpp
)
if(FAST_DECONV_WITH_CUDA)
  set_source_files_properties(${FAST_DECONV_GENERIC_SOURCES} PROPERTIES LANGUAGE CUDA)
elseif(FAST_DECONV_WITH_HIP)
  set_source_files_properties(${FAST_DECONV_GENERIC_SOURCES} PROPERTIES LANGUAGE HIP)
endif()

add_library(fast_deconv STATIC
        src/fast_deconv/algorithm/ddmsc.cpp
        src/fast_deconv/common/psf_convolution.cpp
        src/fast_deconv/common/scales.cpp
        src/fast_deconv/linalg/gaussian_convolution.cpp
        src/fast_deconv/common/convergence.cpp
        src/fast_deconv/common/gain.cpp
        ${FAST_DECONV_GENERIC_SOURCES}
        ${FAST_DECONV_BACKEND_SOURCES}
)

target_link_libraries(fast_deconv PUBLIC
  fmt::fmt
  spdlog::spdlog
)

if(FAST_DECONV_WITH_CUDA)
  target_link_libraries(fast_deconv PUBLIC emu::emu CUDA::cufft)
  if(FAST_DECONV_WITH_PROFILER)
    # PUBLIC: core/profiler.hpp is a public header, so consumers need FD_NVTX_ENABLE too.
    target_link_libraries(fast_deconv PUBLIC CUDA::nvtx3)
    target_compile_definitions(fast_deconv PUBLIC FD_NVTX_ENABLE)
  endif()
elseif(FAST_DECONV_WITH_HIP)
  target_link_libraries(fast_deconv PUBLIC emu::core hip::host hip::hipfft)
  # hipcub and rocthrust are header-only but transitively pull in hip::device, whose
  # compile options can leak onto plain CXX TUs compiled with GCC. Forward only their
  # headers and definitions (and rocprim's) for HIP translation units.
  foreach(_hip_hdr_target IN ITEMS hip::hipcub roc::rocthrust roc::rocprim)
    if(TARGET ${_hip_hdr_target})
      target_include_directories(fast_deconv SYSTEM PUBLIC
        "$<$<COMPILE_LANGUAGE:HIP>:$<TARGET_PROPERTY:${_hip_hdr_target},INTERFACE_INCLUDE_DIRECTORIES>>"
      )
      target_compile_definitions(fast_deconv PUBLIC
        "$<$<COMPILE_LANGUAGE:HIP>:$<TARGET_PROPERTY:${_hip_hdr_target},INTERFACE_COMPILE_DEFINITIONS>>"
      )
    endif()
  endforeach()
  if(FAST_DECONV_WITH_PROFILER)
    # PUBLIC: core/profiler.hpp is a public header, so consumers need FD_ROCTX_ENABLE and the header too.
    find_package(rocprofiler-sdk-roctx CONFIG QUIET)
    if(TARGET rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
      target_link_libraries(fast_deconv PUBLIC rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
    else()
      find_library(_fd_roctx_lib
        NAMES rocprofiler-sdk-roctx roctx64
        HINTS "$ENV{ROCM_PATH}/lib" "/opt/rocm/lib"
      )
      find_path(_fd_roctx_inc
        NAMES rocprofiler-sdk-roctx/roctx.h roctracer/roctx.h roctx.h
        HINTS "$ENV{ROCM_PATH}/include" "/opt/rocm/include"
      )
      if(NOT _fd_roctx_lib OR NOT _fd_roctx_inc)
        message(FATAL_ERROR "FAST_DECONV_WITH_PROFILER=ON on HIP requires rocprofiler-sdk-roctx or libroctx64")
      endif()
      target_link_libraries(fast_deconv PUBLIC "${_fd_roctx_lib}")
      target_include_directories(fast_deconv SYSTEM PUBLIC "${_fd_roctx_inc}")
    endif()
    target_compile_definitions(fast_deconv PUBLIC FD_ROCTX_ENABLE)
  endif()
elseif(FAST_DECONV_WITH_HOST)
  # Use only the backend-neutral emu component for host builds.
  target_link_libraries(fast_deconv PUBLIC emu::core)
  # ducc0 headers are needed only when compiling backend sources.
  target_link_libraries(fast_deconv PRIVATE ducc0_fft)
  # Static-library link dependencies still reach consumers with PRIVATE scope.
  target_link_libraries(fast_deconv PRIVATE OpenMP::OpenMP_CXX)
  target_compile_options(fast_deconv PRIVATE -march=native)
  if(FAST_DECONV_WITH_PROFILER)
    # PUBLIC: core/profiler.hpp is a public header, so consumers need TRACY_ENABLE too.
    target_link_libraries(fast_deconv PUBLIC Tracy::TracyClient)
  endif()
endif()

target_include_directories(fast_deconv PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/fast_deconv/backend/${FAST_DECONV_BACKEND}>
)

# The static core is linked into the Python shared module.
set_target_properties(fast_deconv PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(fast_deconv PUBLIC cxx_std_20)
if(FAST_DECONV_WITH_CUDA)
  target_compile_features(fast_deconv PUBLIC cuda_std_20)
elseif(FAST_DECONV_WITH_HIP)
  target_compile_features(fast_deconv PUBLIC hip_std_20)
endif()

target_compile_definitions(fast_deconv PUBLIC
  $<$<CONFIG:Release,RelWithDebInfo>:SPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_INFO>
  $<$<CONFIG:Debug>:SPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_DEBUG>
)

# Propagate CUDA language-extension flags to consumers compiling CUDA sources.
target_compile_options(fast_deconv PUBLIC
  "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--expt-relaxed-constexpr>"
)

# Apply build preferences to our CUDA/HIP targets without exporting them to consumers.
function(fast_deconv_cuda_options target)
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--compiler-options=-Wall>"
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release,RelWithDebInfo>>:--restrict;--generate-line-info>"
  )
endfunction()
fast_deconv_cuda_options(fast_deconv)

function(fast_deconv_hip_options target)
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:HIP>:-Wall>"
    "$<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:Release,RelWithDebInfo>>:-gline-tables-only>"
  )
endfunction()
fast_deconv_hip_options(fast_deconv)

#-------------------------------------------------------------------#
# Python extension
#-------------------------------------------------------------------#

if(SKBUILD)
  # Use pybind11's CMake FindPython mode.
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)

  if(FAST_DECONV_WITH_HIP)
    # CXX (GCC) objects are linked by the HIP (Clang) linker, which cannot read GCC LTO bytecode.
    set(_fd_pybind_extras NO_EXTRAS)
  else()
    set(_fd_pybind_extras "")
  endif()

  # Plain C++: the bindings only touch the backend-agnostic public API.
  pybind11_add_module(_fast_deconv ${_fd_pybind_extras}
    src/python/fast_deconv_module.cpp
    src/python/bindings/ddmsc.cpp
  )
  if(FAST_DECONV_WITH_HIP)
    pybind11_strip(_fast_deconv)
  endif()

  target_link_libraries(_fast_deconv PRIVATE fast_deconv)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(_fast_deconv PROPERTIES INSTALL_RPATH "$ORIGIN")
    # Resolve the built module's dependency graph at install time. Keep the
    # platform C/C++ runtime, NVIDIA driver, and ROCm/HIP stack external;
    # bundle other shared dependencies (including OpenMP and CUDA math runtimes) beside it.
    install(TARGETS _fast_deconv LIBRARY DESTINATION "${SKBUILD_PROJECT_NAME}")
    install(CODE "
      set(_fd_module \"$<TARGET_FILE:_fast_deconv>\")
      set(_fd_runtime_destination \"\${CMAKE_INSTALL_PREFIX}/${SKBUILD_PROJECT_NAME}\")
    ")
    install(SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/cmake/install_runtime_dependencies.cmake")
  else()
    if(APPLE)
      set_target_properties(_fast_deconv PROPERTIES INSTALL_RPATH "@loader_path")
    endif()
    # Non-Linux dependency bundling is left to external wheel-repair tooling.
    install(TARGETS _fast_deconv DESTINATION "${SKBUILD_PROJECT_NAME}")
  endif()
endif()

#-------------------------------------------------------------------#
# Executables
#-------------------------------------------------------------------#
# Plain C++ driving the public API, so it builds for both backends.
if(FAST_DECONV_BUILD_TOOLS AND NOT SKBUILD)
  add_executable(replay_ddmsc src/replay_ddmsc.cpp)
  target_link_libraries(replay_ddmsc PRIVATE fast_deconv)
endif()

#-------------------------------------------------------------------#
# Tests
#-------------------------------------------------------------------#
if(BUILD_TESTING AND NOT SKBUILD)
  add_subdirectory(tests/cpp)
endif()

#-------------------------------------------------------------------#
# Benchmarks
#-------------------------------------------------------------------#
if(FAST_DECONV_BUILD_BENCHMARKS AND NOT SKBUILD)
  add_subdirectory(benchmarks)
endif()
