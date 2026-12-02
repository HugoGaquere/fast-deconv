#pragma once

#include <cuda_runtime_api.h>

#include <fast_deconv/util/cuda_macros.hpp>

namespace fast_deconv::bench {

/**
 * @brief Manual benchmark timer for the CUDA backend using events on the NULL stream (0).
 *
 * Because core::exec_ctx_impl creates streams with cudaStreamDefault, recording start and stop
 * on the NULL stream implicitly synchronizes with every exec_ctx stream on the device—measuring
 * both single-stream kernels and multi-stream operations (such as Ddmsc::run) uniformly.
 */
class bench_timer {
 public:
  bench_timer()
  {
    CHECK_CUDA(cudaEventCreate(&start_));
    CHECK_CUDA(cudaEventCreate(&stop_));
  }

  bench_timer(const bench_timer&) = delete;
  bench_timer& operator=(const bench_timer&) = delete;
  bench_timer(bench_timer&&) = delete;
  bench_timer& operator=(bench_timer&&) = delete;

  ~bench_timer()
  {
    REPORT_CUDA(cudaEventDestroy(stop_));
    REPORT_CUDA(cudaEventDestroy(start_));
  }

  void start() const { CHECK_CUDA(cudaEventRecord(start_, nullptr)); }

  double stop_seconds() const
  {
    CHECK_CUDA(cudaEventRecord(stop_, nullptr));
    CHECK_CUDA(cudaEventSynchronize(stop_));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start_, stop_));
    return static_cast<double>(ms) * 1e-3;
  }

 private:
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
};

}  // namespace fast_deconv::bench
