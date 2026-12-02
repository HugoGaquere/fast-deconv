#include <benchmark/benchmark.h>

#include <cstdint>
#include <fast_deconv/common/scales.hpp>
#include <fast_deconv/core/host_memory_types.hpp>
#include <fast_deconv/linalg/gaussian_convolution.hpp>
#include <vector>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_SelectBestScale(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::vector<float> sigmas = default_scale_sigmas();
  const std::vector<float> bias_vec = default_scale_bias();
  const core::host_span1d<const float> bias(bias_vec.data(), static_cast<std::int64_t>(bias_vec.size()));
  const std::vector<int> retired;

  bench_env env;
  const auto h_dirty = make_residual_2d(n, n);
  const auto h_mask = make_mask_2d(n, n);
  const auto d_dirty = env.ctx.stage(h_dirty);
  const auto d_mask = env.ctx.stage(h_mask);
  const linalg::gaussian_convolution_ctx conv{env.ctx, 1, n, n, sigmas};
  env.ctx.wait();

  time_loop(state, env.timer, [&] {
    auto res = common::select_best_scale(env.ctx, conv, d_dirty, sigmas, bias, retired, d_mask, true);
    benchmark::DoNotOptimize(res.peak);
  });

  set_throughput(state, 0, n * n);
}

BENCHMARK(BM_SelectBestScale)
    ->Name("Stage/SelectBestScale")
    ->ArgNames({"img"})
    ->ArgsProduct({{512, 1024, 2048, 4096}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
