#pragma once

#include <hip/hip_runtime_api.h>

#include <fd_backend/core/hip_macros.hpp>

namespace fast_deconv::bench {

/**
 * @brief Manual benchmark timer for the HIP backend using events on the NULL stream (0).
 *
 * Because core::exec_ctx_impl creates streams with hipStreamDefault, recording start and stop
 * on the NULL stream implicitly synchronizes with every exec_ctx stream on the device—measuring
 * both single-stream kernels and multi-stream operations (such as Ddmsc::run) uniformly.
 */
class bench_timer {
 public:
  bench_timer()
  {
    CHECK_HIP(hipEventCreate(&start_));
    CHECK_HIP(hipEventCreate(&stop_));
  }

  bench_timer(const bench_timer&) = delete;
  bench_timer& operator=(const bench_timer&) = delete;
  bench_timer(bench_timer&&) = delete;
  bench_timer& operator=(bench_timer&&) = delete;

  ~bench_timer()
  {
    REPORT_HIP(hipEventDestroy(stop_));
    REPORT_HIP(hipEventDestroy(start_));
  }

  void start() const { CHECK_HIP(hipEventRecord(start_, nullptr)); }

  double stop_seconds() const
  {
    CHECK_HIP(hipEventRecord(stop_, nullptr));
    CHECK_HIP(hipEventSynchronize(stop_));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, start_, stop_));
    return static_cast<double>(ms) * 1e-3;
  }

 private:
  hipEvent_t start_{};
  hipEvent_t stop_{};
};

}  // namespace fast_deconv::bench
