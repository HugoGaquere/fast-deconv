#include <benchmark/benchmark.h>

#include <cstdint>
#include <fast_deconv/linalg/gaussian_convolution.hpp>
#include <fast_deconv/linalg/linalg.hpp>
#include <vector>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_WeightedSum(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::int64_t n_freq = state.range(1);

  bench_env env;
  const auto h_cube = make_residual_cube(n_freq, n, n);
  const auto h_weights = make_weights_freq(n_freq);

  const auto d_cube = env.ctx.stage(h_cube);
  const auto d_weights = env.ctx.stage(h_weights);
  auto d_out = env.ctx.alloc_mdcontainer<float>(n, n);
  env.ctx.wait();

  time_loop(state, env.timer, [&] { linalg::weighted_sum(env.ctx, d_cube, d_weights, d_out); });

  const std::int64_t pixels = n * n;
  const std::int64_t bytes = (n_freq + 1) * pixels * static_cast<std::int64_t>(sizeof(float));
  set_throughput(state, bytes, pixels);
}

void BM_GaussianConvForward(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::int64_t batch = state.range(1);
  const std::vector<float> sigmas = default_scale_sigmas();

  bench_env env;
  const auto h_in = make_residual_cube(batch, n, n);
  const auto d_in = env.ctx.stage(h_in);
  linalg::gaussian_convolution_ctx conv{env.ctx, batch, n, n, sigmas};
  auto spectrum = conv.make_spectrum();
  env.ctx.wait();

  time_loop(state, env.timer, [&] { conv.forward(d_in, spectrum); });

  set_throughput(state, 0, batch * n * n);
}

void BM_GaussianConvConvolve(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::int64_t batch = state.range(1);
  const std::vector<float> sigmas = default_scale_sigmas();
  const float sigma = sigmas.at(2);

  bench_env env;
  const auto h_in = make_residual_cube(batch, n, n);
  const auto d_in = env.ctx.stage(h_in);
  linalg::gaussian_convolution_ctx conv{env.ctx, batch, n, n, sigmas};
  auto spectrum = conv.make_spectrum();
  auto d_out = env.ctx.alloc_mdcontainer<float>(batch, n, n);
  conv.forward(d_in, spectrum);
  env.ctx.wait();

  time_loop(state, env.timer, [&] { conv.convolve(spectrum, sigma, d_out); });

  set_throughput(state, 0, batch * n * n);
}

BENCHMARK(BM_WeightedSum)
    ->Name("Kernel/WeightedSum")
    ->ArgNames({"img", "n_freq"})
    ->ArgsProduct({{512, 1024, 2048, 4096}, {4, 8}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_GaussianConvForward)
    ->Name("Kernel/GaussianConvForward")
    ->ArgNames({"img", "batch"})
    ->ArgsProduct({{512, 1024, 2048, 4096}, {1, 4, 8}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_GaussianConvConvolve)
    ->Name("Kernel/GaussianConvConvolve")
    ->ArgNames({"img", "batch"})
    ->ArgsProduct({{512, 1024, 2048, 4096}, {1, 4, 8}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
