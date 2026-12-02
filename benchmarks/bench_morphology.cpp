#include <benchmark/benchmark.h>

#include <cstdint>
#include <fast_deconv/morphology/dilation.hpp>
#include <fast_deconv/morphology/roi.hpp>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_BinaryDilation(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  const std::int64_t se_size = state.range(1);

  bench_env env;
  const auto h_data = make_sparse_mask_2d(n, n);
  const auto h_se = make_structuring_element(se_size);
  const auto d_data = env.ctx.stage(h_data);
  const auto d_se = env.ctx.stage(h_se);
  auto d_out = env.ctx.alloc_mdcontainer<bool>(n, n);
  const morphology::roi se_roi{.rmin = 0, .rmax = se_size, .cmin = 0, .cmax = se_size};
  env.ctx.wait();

  time_loop(state, env.timer, [&] { morphology::binary_dilation(env.ctx, d_data, d_se, se_roi, d_out); });

  set_throughput(state, 0, n * n);
}

void BM_ComputeMaskRoi(benchmark::State& state)
{
  const std::int64_t n = state.range(0);

  bench_env env;
  const auto h_data = make_sparse_mask_2d(n, n);
  const auto d_data = env.ctx.stage(h_data);
  env.ctx.wait();

  time_loop(state, env.timer, [&] {
    auto box = morphology::compute_mask_roi(env.ctx, d_data);
    benchmark::DoNotOptimize(box);
  });

  const std::int64_t pixels = n * n;
  set_throughput(state, pixels * static_cast<std::int64_t>(sizeof(bool)), pixels);
}

BENCHMARK(BM_BinaryDilation)
    ->Name("Kernel/BinaryDilation")
    ->ArgNames({"img", "se"})
    ->ArgsProduct({{512, 1024, 2048, 4096}, {9, 25, 51}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_ComputeMaskRoi)
    ->Name("Kernel/ComputeMaskRoi")
    ->ArgNames({"img"})
    ->ArgsProduct({{512, 1024, 2048, 4096}})
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

}  // namespace
