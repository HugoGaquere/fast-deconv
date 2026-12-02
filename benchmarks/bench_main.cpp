#include <benchmark/benchmark.h>

#include <fast_deconv/core/logger.hpp>

#include "helpers/bench_common.hpp"

int main(int argc, char** argv)
{
  // Suppress INFO banners (e.g., Ddmsc::run) so logging never skews timings or output.
  fast_deconv::log::set_level(spdlog::level::warn);

  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
