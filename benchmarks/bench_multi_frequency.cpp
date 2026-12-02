#include <benchmark/benchmark.h>

#include <cstdint>
#include <fast_deconv/common/multi_frequency.hpp>
#include <fast_deconv/core/index.hpp>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_FitCoefficients(benchmark::State& state)
{
  const std::int64_t n_freq = state.range(0);
  const std::int64_t n_order = state.range(1);
  constexpr std::int64_t kImgSize = 512;

  bench_env env;
  const auto h_res = make_residual_cube(n_freq, kImgSize, kImgSize);
  const auto h_jones = make_jones_norm(n_freq, kImgSize, kImgSize);
  const auto h_weights = make_weights_freq(n_freq);
  const auto h_xdes = make_xdes(n_freq, n_order);

  const auto d_res = env.ctx.stage(h_res);
  const auto d_jones = env.ctx.stage(h_jones);
  const auto d_weights = env.ctx.stage(h_weights);
  const auto d_xdes = env.ctx.stage(h_xdes);
  auto d_compact = env.ctx.alloc_mdcontainer<float>(n_order);
  auto d_per_chan = env.ctx.alloc_mdcontainer<float>(n_freq);
  const core::index2d peak{.row = kImgSize / 2, .col = kImgSize / 2};
  env.ctx.wait();

  time_loop(state, env.timer,
            [&] { common::fit_coefficients(env.ctx, d_res, d_jones, d_weights, d_xdes, peak, d_compact, d_per_chan); });
}

BENCHMARK(BM_FitCoefficients)
    ->Name("Kernel/FitCoefficients")
    ->ArgNames({"n_freq", "n_order"})
    ->ArgsProduct({{4, 8, 16}, {2, 4}})
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

}  // namespace
