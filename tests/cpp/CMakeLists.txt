find_package(GTest CONFIG REQUIRED)

#-------------------------------------------------------------------#
# Unit tests (label UNIT). The sources are backend-agnostic: every
# transfer goes through core::exec_ctx's neutral primitives, so the
# same files compile for both backends.
#-------------------------------------------------------------------#
add_executable(fast_deconv_unit_tests
  test_convergence.cpp
  test_fft.cpp
  test_linalg.cpp
  test_matrix.cpp
  test_morphology.cpp
  test_mask.cpp
  test_tiled_argmax.cpp
  test_subtract.cpp
  test_gain.cpp
  test_multi_frequency.cpp
  test_core_parallel.cpp
  test_ddmsc_auto_mask.cpp
  test_ddmsc_local_rms.cpp
  test_ddmsc_scales.cpp
  test_ddmsc_signed_log.cpp
)

# Includes fd_backend/core/{reduce,for_each}.hpp directly, so under CUDA nvcc must compile it.
if(FAST_DECONV_WITH_CUDA)
  set_source_files_properties(test_core_parallel.cpp PROPERTIES LANGUAGE CUDA)
endif()

target_link_libraries(fast_deconv_unit_tests PRIVATE
  fast_deconv
  GTest::gtest_main
)

target_include_directories(fast_deconv_unit_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
)

if(FAST_DECONV_WITH_CUDA)
  target_compile_definitions(fast_deconv_unit_tests PRIVATE FAST_DECONV_WITH_CUDA)
endif()

include(GoogleTest)
gtest_discover_tests(fast_deconv_unit_tests PROPERTIES LABELS "UNIT")

#-------------------------------------------------------------------#
# Non-regression test (label NONREG): full synthetic DDMSC run whose
# scalar metrics are compared against a committed JSON baseline. Backend
# agnostic like the unit tests; both backends share the one baseline.
# Regenerate the baseline with FAST_DECONV_UPDATE_BASELINE=1.
#-------------------------------------------------------------------#
find_package(nlohmann_json CONFIG REQUIRED)

add_executable(fast_deconv_nonreg_tests
  test_ddmsc_nonreg.cpp
)

target_link_libraries(fast_deconv_nonreg_tests PRIVATE
  fast_deconv
  GTest::gtest_main
  nlohmann_json::nlohmann_json
)

target_include_directories(fast_deconv_nonreg_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
)

# Baseline lives in the source tree so a regeneration shows up as a git diff.
target_compile_definitions(fast_deconv_nonreg_tests PRIVATE
  FAST_DECONV_BASELINE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../baselines/ddmsc_synthetic.json"
)

gtest_discover_tests(fast_deconv_nonreg_tests PROPERTIES LABELS "NONREG" TIMEOUT 300)
