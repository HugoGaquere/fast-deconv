#include <benchmark/benchmark.h>

#include <cstdint>
#include <fast_deconv/common/mask.hpp>
#include <vector>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_CombineScaleMasks(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::vector<int> active = {0, 1, 2, 3};
  const std::int64_t n_scales = static_cast<std::int64_t>(active.size());

  bench_env env;
  const auto h_masks = make_scale_masks(n_scales, n, n);
  const auto d_masks = env.ctx.stage(h_masks);
  auto d_out = env.ctx.alloc_mdcontainer<bool>(n, n);
  env.ctx.wait();

  time_loop(state, env.timer, [&] { common::combine_scale_masks(env.ctx, d_masks, active, d_out); });

  const std::int64_t pixels = n * n;
  const std::int64_t bytes = (n_scales + 1) * pixels * static_cast<std::int64_t>(sizeof(bool));
  set_throughput(state, bytes, pixels);
}

void BM_BuildAutoMask(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  constexpr std::int64_t kPsfSize = 256;
  constexpr std::int64_t kNFreq = 4;
  const std::vector<float> sigmas = default_scale_sigmas();
  const int n_scales = static_cast<int>(sigmas.size());

  bench_env env;
  const auto hist = make_component_history(n, n, n_scales, 200);
  const auto h_psf = make_psf_cube(kNFreq, kPsfSize, kPsfSize);
  const auto h_weights = make_weights_freq(kNFreq);
  const auto h_ext_mask = make_mask_2d(n, n);

  const auto d_psf = env.ctx.stage(h_psf);
  const auto d_weights = env.ctx.stage(h_weights);
  const auto d_ext_mask = env.ctx.stage(h_ext_mask);
  auto d_mask_per_scale = env.ctx.alloc_mdcontainer<bool>(n_scales, n, n);
  env.ctx.wait();

  time_loop(state, env.timer, [&] {
    common::build_auto_mask(env.ctx, hist.coords, hist.scales, d_psf, d_weights, sigmas, d_ext_mask, d_mask_per_scale);
  });

  set_throughput(state, 0, static_cast<std::int64_t>(n_scales) * n * n);
}

BENCHMARK(BM_CombineScaleMasks)
    ->Name("Kernel/CombineScaleMasks")
    ->ArgNames({"img"})
    ->ArgsProduct({{512, 1024, 2048, 4096, 8192}})
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_BuildAutoMask)
    ->Name("Stage/BuildAutoMask")
    ->ArgNames({"img"})
    ->ArgsProduct({{512, 1024, 2048, 4096}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
