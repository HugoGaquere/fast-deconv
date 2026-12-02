#pragma once

#include <chrono>

namespace fast_deconv::bench {

/**
 * @brief Manual benchmark timer for the host backend using std::chrono::steady_clock.
 */
class bench_timer {
 public:
  bench_timer() = default;

  bench_timer(const bench_timer&) = delete;
  bench_timer& operator=(const bench_timer&) = delete;
  bench_timer(bench_timer&&) = delete;
  bench_timer& operator=(bench_timer&&) = delete;

  void start() { start_ = clock::now(); }

  double stop_seconds() const { return std::chrono::duration<double>(clock::now() - start_).count(); }

 private:
  using clock = std::chrono::steady_clock;
  clock::time_point start_{};
};

}  // namespace fast_deconv::bench
