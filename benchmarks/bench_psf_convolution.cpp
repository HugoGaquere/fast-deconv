#include <benchmark/benchmark.h>

#include <cstdint>
#include <fast_deconv/common/psf_convolution.hpp>
#include <vector>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_PsfConvolutionBuild(benchmark::State& state)
{
  const std::int64_t psf = state.range(0);
  const std::int64_t n_freq = state.range(1);
  const std::vector<float> sigmas = default_scale_sigmas();

  bench_env env;
  const auto h_psfs = make_psf_facets(1, n_freq, psf, psf);
  const auto h_weights = make_weights_freq(n_freq);
  const auto d_psfs = env.ctx.stage(h_psfs);
  const auto d_weights = env.ctx.stage(h_weights);
  common::psf_convolution cache{env.ctx, d_psfs, sigmas, d_weights, 0.1f};
  env.ctx.wait();

  // Alternate between two non-delta scales so every call triggers a cache-miss build without rebuilding FFT plans.
  bool toggle = false;
  time_loop(state, env.timer, [&] {
    toggle = !toggle;
    auto entry = cache.get(toggle ? 1 : 2, 0);
    benchmark::DoNotOptimize(entry.gain);
  });

  set_throughput(state, 0, n_freq * psf * psf);
}

BENCHMARK(BM_PsfConvolutionBuild)
    ->Name("Stage/PsfConvolutionBuild")
    ->ArgNames({"psf", "n_freq"})
    ->ArgsProduct({{128, 256, 512}, {4, 8}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
