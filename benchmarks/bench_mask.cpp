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

BENCHMARK(BM_CombineScaleMasks)
    ->Name("Kernel/CombineScaleMasks")
    ->ArgNames({"img"})
    ->ArgsProduct({{512, 1024, 2048, 4096, 8192}})
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

}  // namespace
