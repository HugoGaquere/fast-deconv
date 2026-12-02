#include <benchmark/benchmark.h>

#include <cstdint>
#include <fast_deconv/matrix/argmax.hpp>
#include <fast_deconv/matrix/peak.hpp>
#include <fast_deconv/matrix/stats.hpp>
#include <fast_deconv/matrix/tiled_argmax.hpp>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_FindPeak(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const bool masked = state.range(1) != 0;

  bench_env env;
  const auto h_img = make_residual_2d(n, n);
  const auto h_mask = make_mask_2d(n, n);
  const auto d_img = env.ctx.stage(h_img);
  const auto d_mask = env.ctx.stage(h_mask);
  const matrix::peak_criterion crit{.mask = masked ? d_mask.data_handle() : nullptr, .absolute = true};
  env.ctx.wait();

  time_loop(state, env.timer, [&] {
    auto p = matrix::find_peak(env.ctx, d_img, crit);
    benchmark::DoNotOptimize(p);
  });

  const std::int64_t pixels = n * n;
  const std::int64_t bytes =
      pixels * static_cast<std::int64_t>(sizeof(float) + (masked ? sizeof(bool) : std::size_t{0}));
  set_throughput(state, bytes, pixels);
}

void BM_MaxAndRms(benchmark::State& state)
{
  const std::int64_t n = state.range(0);

  bench_env env;
  const auto h_img = make_residual_2d(n, n);
  const auto h_mask = make_mask_2d(n, n);
  const auto d_img = env.ctx.stage(h_img);
  const auto d_mask = env.ctx.stage(h_mask);
  env.ctx.wait();

  time_loop(state, env.timer, [&] {
    auto stats = matrix::max_and_rms(env.ctx, d_img, d_mask, true);
    benchmark::DoNotOptimize(stats);
  });

  const std::int64_t pixels = n * n;
  const std::int64_t bytes = pixels * static_cast<std::int64_t>(sizeof(float) + sizeof(bool));
  set_throughput(state, bytes, pixels);
}

void BM_TiledArgmaxFull(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  constexpr std::int64_t kTileSize = 64;

  bench_env env;
  const auto h_img = make_residual_2d(n, n);
  const auto h_mask = make_mask_2d(n, n);
  const auto d_img = env.ctx.stage(h_img);
  const auto d_mask = env.ctx.stage(h_mask);
  const matrix::peak_criterion crit{.mask = d_mask.data_handle(), .absolute = true};
  matrix::tiled_argmax_ctx tiled{env.ctx, d_img.extents(), kTileSize};
  env.ctx.wait();

  time_loop(state, env.timer, [&] {
    auto p = tiled.run(d_img, crit);
    benchmark::DoNotOptimize(p);
  });

  const std::int64_t pixels = n * n;
  const std::int64_t bytes = pixels * static_cast<std::int64_t>(sizeof(float) + sizeof(bool));
  set_throughput(state, bytes, pixels);
}

void BM_TiledArgmaxIncremental(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::int64_t psf = state.range(1);
  constexpr std::int64_t kTileSize = 64;

  bench_env env;
  const auto h_img = make_residual_2d(n, n);
  const auto h_mask = make_mask_2d(n, n);
  const auto d_img = env.ctx.stage(h_img);
  const auto d_mask = env.ctx.stage(h_mask);
  const matrix::peak_criterion crit{.mask = d_mask.data_handle(), .absolute = true};
  matrix::tiled_argmax_ctx tiled{env.ctx, d_img.extents(), kTileSize};
  (void)tiled.run(d_img, crit);
  env.ctx.wait();

  time_loop(state, env.timer, [&] {
    auto p = tiled.run_incremental(d_img, n / 2, n / 2, psf, psf);
    benchmark::DoNotOptimize(p);
  });

  const std::int64_t pixels = psf * psf;
  const std::int64_t bytes = pixels * static_cast<std::int64_t>(sizeof(float) + sizeof(bool));
  set_throughput(state, bytes, pixels);
}

BENCHMARK(BM_FindPeak)
    ->Name("Kernel/FindPeak")
    ->ArgNames({"img", "masked"})
    ->ArgsProduct({{512, 1024, 2048, 4096, 8192}, {0, 1}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_MaxAndRms)
    ->Name("Kernel/MaxAndRms")
    ->ArgNames({"img"})
    ->ArgsProduct({{512, 1024, 2048, 4096, 8192}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_TiledArgmaxFull)
    ->Name("Kernel/TiledArgmaxFull")
    ->ArgNames({"img"})
    ->ArgsProduct({{512, 1024, 2048, 4096, 8192}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_TiledArgmaxIncremental)
    ->Name("Kernel/TiledArgmaxIncremental")
    ->ArgNames({"img", "psf"})
    ->ArgsProduct({{1024, 2048, 4096, 8192}, {128, 256, 512}})
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

}  // namespace
