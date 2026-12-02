#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>
#include <fast_deconv/algorithm/ddmsc.hpp>
#include <fast_deconv/core/host_memory_types.hpp>
#include <vector>

#include "helpers/bench_common.hpp"
#include "helpers/bench_data.hpp"

namespace {

using namespace fast_deconv;
using namespace fast_deconv::bench;

void BM_DdmscRun(benchmark::State& state)
{
  const std::int64_t n = state.range(0);
  constexpr std::int64_t kNFreq = 4;
  constexpr std::int64_t kNOrder = 2;
  constexpr std::int64_t kNFacets = 4;
  constexpr std::int64_t kPsfSize = 256;

  const auto h_psfs = make_psf_facets(kNFacets, kNFreq, kPsfSize, kPsfSize);
  const auto h_xdes = make_xdes(kNFreq, kNOrder);
  const auto h_mask = make_mask_2d(n, n, /*masked_fraction=*/0.05f);
  const auto h_map = make_map_pixel_facet(n, n, static_cast<int>(kNFacets));
  const auto h_clean_dirty = make_residual_cube(kNFreq, n, n);
  auto h_dirty = make_host_cont<float>(kNFreq, n, n);
  const auto h_jones = make_jones_norm(kNFreq, n, n);
  const auto h_weights = make_weights_freq(kNFreq);

  const std::vector<float> sigmas = default_scale_sigmas();
  const std::vector<float> bias = default_scale_bias();
  const core::host_span1d<const float> sigmas_span(sigmas.data(), static_cast<std::int64_t>(sigmas.size()));
  const core::host_span1d<const float> bias_span(bias.data(), static_cast<std::int64_t>(bias.size()));

  algorithm::ddmsc::Ddmsc deconv(h_psfs, h_xdes, h_mask, sigmas_span, bias_span, h_map, n, n, /*exec_device=*/0);
  deconv.cfg.gamma = 0.1f;
  deconv.cfg.max_iteration = 200;
  deconv.cfg.max_clean_iteration = 50;
  deconv.cfg.peak_factor = 0.15f;
  deconv.cfg.flux_threshold = 0.01f;
  deconv.cfg.clean_negative = true;

  // Constructed after Ddmsc so device 0 is already initialized before CUDA event creation.
  bench_timer timer;
  const std::int64_t cube_elems = kNFreq * n * n;
  std::size_t last_components = 0;
  int last_outer = 0;

  time_loop(
      state, timer,
      [&] {
        auto res = deconv.run(h_dirty, h_jones, h_weights);
        last_components = res.n_components();
        last_outer = res.outer_iterations;
        benchmark::DoNotOptimize(res.final_flux);
      },
      [&] {
        std::copy_n(h_clean_dirty.data_handle(), cube_elems, h_dirty.data_handle());
        deconv.ctx.historical_peak_coords.clear();
        deconv.ctx.historical_scales.clear();
      },
      /*warmup=*/1);

  state.counters["components"] = static_cast<double>(last_components);
  state.counters["outer_iters"] = static_cast<double>(last_outer);
}

BENCHMARK(BM_DdmscRun)
    ->Name("E2E/DdmscRun")
    ->ArgNames({"img"})
    ->ArgsProduct({{512, 1024, 2048}})
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
