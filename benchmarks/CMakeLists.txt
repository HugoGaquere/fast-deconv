find_package(benchmark CONFIG REQUIRED)

#-------------------------------------------------------------------#
# Google Benchmark suite. The sources are backend-agnostic: every
# operation runs through core::exec_ctx and backend-specific timing
# lives under benchmarks/backend/${FAST_DECONV_BACKEND}/bench_timer.hpp.
#-------------------------------------------------------------------#
add_executable(fast_deconv_benchmarks
  bench_main.cpp
  bench_linalg.cpp
  bench_matrix.cpp
  bench_morphology.cpp
  bench_subtract.cpp
  bench_multi_frequency.cpp
  bench_mask.cpp
  bench_scales.cpp
  bench_psf_convolution.cpp
  bench_ddmsc.cpp
)

target_link_libraries(fast_deconv_benchmarks PRIVATE
  fast_deconv
  benchmark::benchmark
)

if(FAST_DECONV_WITH_CUDA)
  target_link_libraries(fast_deconv_benchmarks PRIVATE CUDA::cudart)
elseif(FAST_DECONV_WITH_HIP)
  target_link_libraries(fast_deconv_benchmarks PRIVATE hip::host)
endif()

target_include_directories(fast_deconv_benchmarks PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/backend/${FAST_DECONV_BACKEND}
)
