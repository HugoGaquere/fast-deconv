#include <benchmark/benchmark.h>

#include <cstdint>
#include <fast_deconv/common/subtract.hpp>
#include <fast_deconv/core/index.hpp>
#include <fast_deconv/matrix/peak.hpp>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_Subtract2D(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::int64_t psf = state.range(1);

  bench_env env;
  const auto h_res = make_residual_2d(n, n);
  const auto h_psf = make_psf_2d(psf, psf);
  auto d_res = env.ctx.alloc_mdcontainer<float>(n, n);
  env.ctx.copy(d_res, h_res);
  const auto d_psf = env.ctx.stage(h_psf);
  const core::index2d peak{.row = n / 2, .col = n / 2};
  env.ctx.wait();

  time_loop(state, env.timer, [&] { common::subtract_component(env.ctx, d_res, d_psf, peak, 0.1f); });

  const std::int64_t pixels = psf * psf;
  const std::int64_t bytes = 3 * pixels * static_cast<std::int64_t>(sizeof(float));
  set_throughput(state, bytes, pixels);
}

void BM_Subtract2DThreshold(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::int64_t psf = state.range(1);

  bench_env env;
  const auto h_clean = make_residual_2d(n, n);
  const auto h_psf = make_psf_2d(psf, psf);
  const auto h_mask = make_mask_2d(n, n);
  const auto d_clean = env.ctx.stage(h_clean);
  auto d_res = env.ctx.alloc_mdcontainer<float>(n, n);
  const auto d_psf = env.ctx.stage(h_psf);
  const auto d_mask = env.ctx.stage(h_mask);
  const matrix::peak_criterion crit{.mask = d_mask.data_handle(), .absolute = true};
  const core::index2d peak{.row = n / 2, .col = n / 2};
  env.ctx.wait();

  // Reset residual outside the timed region so threshold skipping stays identical across iterations.
  time_loop(
      state, env.timer, [&] { common::subtract_component(env.ctx, d_res, d_psf, peak, 0.1f, crit, 0.05f); },
      [&] { env.ctx.copy(d_res, d_clean); });

  const std::int64_t pixels = psf * psf;
  const std::int64_t bytes = 3 * pixels * static_cast<std::int64_t>(sizeof(float));
  set_throughput(state, bytes, pixels);
}

void BM_Subtract3D(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::int64_t n_freq = state.range(1);
  const std::int64_t psf = state.range(2);

  bench_env env;
  const auto h_res = make_residual_cube(n_freq, n, n);
  const auto h_psf = make_psf_cube(n_freq, psf, psf);
  const auto h_coeffs = make_weights_freq(n_freq);
  auto d_res = env.ctx.alloc_mdcontainer<float>(n_freq, n, n);
  env.ctx.copy(d_res, h_res);
  const auto d_psf = env.ctx.stage(h_psf);
  const auto d_coeffs = env.ctx.stage(h_coeffs);
  const core::index2d peak{.row = n / 2, .col = n / 2};
  env.ctx.wait();

  time_loop(state, env.timer, [&] { common::subtract_component(env.ctx, d_res, d_psf, d_coeffs, peak, 0.1f); });

  const std::int64_t pixels = n_freq * psf * psf;
  const std::int64_t bytes = 3 * pixels * static_cast<std::int64_t>(sizeof(float));
  set_throughput(state, bytes, pixels);
}

BENCHMARK(BM_Subtract2D)
    ->Name("Kernel/Subtract2D")
    ->ArgNames({"img", "psf"})
    ->ArgsProduct({{1024, 2048, 4096, 8192}, {128, 256, 512}})
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_Subtract2DThreshold)
    ->Name("Kernel/Subtract2DThreshold")
    ->ArgNames({"img", "psf"})
    ->ArgsProduct({{1024, 2048, 4096}, {256, 512}})
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_Subtract3D)
    ->Name("Kernel/Subtract3D")
    ->ArgNames({"img", "n_freq", "psf"})
    ->ArgsProduct({{1024, 2048, 4096}, {4, 8}, {128, 256, 512}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
