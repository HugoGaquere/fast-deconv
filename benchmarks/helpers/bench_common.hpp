#pragma once

#include <benchmark/benchmark.h>

#include <concepts>
#include <cstdint>
#include <fast_deconv/core/exec_ctx.hpp>
#include <type_traits>

// Resolved by the include path: benchmarks/CMakeLists.txt puts backend/${FAST_DECONV_BACKEND} on it.
#include <bench_timer.hpp>

namespace fast_deconv::bench {

namespace detail {

template <typename T>
concept bench_timer_backend = std::default_initializable<T> && requires(T t) {
  { t.start() } -> std::same_as<void>;
  { t.stop_seconds() } -> std::same_as<double>;
};

static_assert(bench_timer_backend<bench_timer>, "bench_timer.hpp must model bench_timer_backend");

}  // namespace detail

/// Shared per-process backend resources (device 0 + memory pool).
inline core::exec_resources& bench_resources()
{
  static core::exec_resources res{0};
  return res;
}

/// Trims idle pool blocks on scope exit, after all exec_ctx instances created later have synced and destroyed.
struct pool_trim_guard {
  pool_trim_guard() = default;
  pool_trim_guard(const pool_trim_guard&) = delete;
  pool_trim_guard& operator=(const pool_trim_guard&) = delete;
  ~pool_trim_guard() { bench_resources().trim(); }
};

/**
 * @brief Per-benchmark execution environment.
 *
 * Member declaration order guarantees:
 *   1. Construction: pool_trim_guard -> exec_ctx (selects device 0) -> bench_timer (creates events on device 0).
 *   2. Destruction: bench_timer -> exec_ctx (syncs stream, returns blocks) -> pool_trim_guard (trims idle pool).
 * Declare backend containers after bench_env so they free back to the pool before exec_ctx syncs.
 */
struct bench_env {
  pool_trim_guard trim_{};
  core::exec_ctx ctx{bench_resources().make_ctx()};
  bench_timer timer{};
};

/// Warm up and time @p fn with manual timing via @p timer.
template <typename Fn>
void time_loop(benchmark::State& state, bench_timer& timer, Fn&& fn, int warmup = 2)
{
  for (int i = 0; i < warmup; ++i) fn();
  // Drain any in-flight GPU work from warmup before starting timed iterations.
  timer.start();
  (void)timer.stop_seconds();

  for (auto _ : state) {
    timer.start();
    fn();
    state.SetIterationTime(timer.stop_seconds());
  }
}

/// Warm up and time @p fn, running @p before_each outside the timed region on every iteration.
template <typename Fn, typename SetupFn>
void time_loop(benchmark::State& state, bench_timer& timer, Fn&& fn, SetupFn&& before_each, int warmup = 2)
{
  for (int i = 0; i < warmup; ++i) {
    before_each();
    fn();
  }
  timer.start();
  (void)timer.stop_seconds();

  for (auto _ : state) {
    before_each();
    timer.start();
    fn();
    state.SetIterationTime(timer.stop_seconds());
  }
}

/// Convenience helper for setting bytes/items processed counters from per-iteration counts.
inline void set_throughput(benchmark::State& state, std::int64_t bytes_per_iter, std::int64_t items_per_iter = 0)
{
  const auto iters = static_cast<std::int64_t>(state.iterations());
  if (bytes_per_iter > 0) state.SetBytesProcessed(iters * bytes_per_iter);
  if (items_per_iter > 0) state.SetItemsProcessed(iters * items_per_iter);
}

}  // namespace fast_deconv::bench
