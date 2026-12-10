#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fast_deconv/core/macro.hpp>
#include <fast_deconv/core/profiler.hpp>
#include <fast_deconv/matrix/stats.hpp>
#include <fd_backend/core/for_each.hpp>
#include <fd_backend/core/reduce.hpp>
#include <fd_backend/matrix/stats_types.hpp>
#include <vector>

namespace fast_deconv::matrix {

namespace {

// The max and the two sums the standard deviation needs, in one sweep.
struct stats_acc {
  float max_v;
  stats_sum_type sum;
  stats_sum_type sum_sq;
};

// -inf is the masked-pixel value, so the identity ties with it instead of beating it: an all-masked image
// reports -inf, not a finite floor.
constexpr stats_acc kNoStats{-INFINITY, 0, 0};

// Pixel i: excluded from the max where masked, but every pixel feeds the standard deviation.
struct pixel_stats {
  const float* data;
  const bool* mask;
  bool use_abs;

  FD_HOST_DEVICE stats_acc operator()(std::int64_t i) const
  {
    const float v = data[i];
    const stats_sum_type s = v;
    return {mask[i] ? -INFINITY : (use_abs ? fabsf(v) : v), s, s * s};
  }
};

struct stats_combine {
  FD_HOST_DEVICE stats_acc operator()(const stats_acc& a, const stats_acc& b) const
  {
    return {fmaxf(a.max_v, b.max_v), a.sum + b.sum, a.sum_sq + b.sum_sq};
  }
};

// Sample k of n_samples, evenly spread over the n pixels (linspace(0, n-1, n_samples), truncated).
struct gather_sample {
  const float* data = nullptr;
  float* out = nullptr;
  std::int64_t n = 0;
  std::int64_t n_samples = 0;

  FD_HOST_DEVICE void operator()(std::int64_t k) const
  {
    const std::int64_t idx = n_samples > 1 ? (k * (n - 1)) / (n_samples - 1) : 0;
    out[k] = data[idx];
  }
};

// Median of v (reorders v).
float median_inplace(std::vector<float>& v)
{
  const std::size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
  float m = v[mid];
  if (v.size() % 2 == 0) {
    const float lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    m = 0.5f * (m + lo);
  }
  return m;
}

// MAD-clipped standard deviation of the finite values in sample; fallback if it cannot be formed.
float clipped_std(std::vector<float> sample, float fallback)
{
  sample.erase(std::remove_if(sample.begin(), sample.end(), [](float x) { return !std::isfinite(x); }), sample.end());
  if (sample.empty()) return fallback;

  std::vector<float> work = sample;
  const float med = median_inplace(work);
  for (float& x : work) x = std::fabs(x - med);
  const float mad = median_inplace(work);
  if (!(mad > 0.f)) return fallback;

  const double clip = 3.0 * 1.4826 * static_cast<double>(mad);
  double sum = 0.0, sum_sq = 0.0;
  std::int64_t count = 0;
  for (const float x : sample) {
    if (std::fabs(static_cast<double>(x) - med) <= clip) {
      sum += x;
      sum_sq += static_cast<double>(x) * x;
      ++count;
    }
  }
  if (count == 0) return fallback;
  const double mean = sum / static_cast<double>(count);
  return static_cast<float>(std::sqrt(std::max(sum_sq / static_cast<double>(count) - mean * mean, 0.0)));
}

}  // namespace

stats_result max_and_rms(const core::exec_ctx& ctx, core::span2d<const float> data, core::span2d<const bool> mask,
                         bool use_abs)
{
  FD_PROFILE_FN();
  assert(data.is_exhaustive() && mask.is_exhaustive());
  assert(data.extents() == mask.extents());

  const std::int64_t n = core::count(data);
  if (n == 0) return {-INFINITY, 0.f};

  const stats_acc acc =
      core::reduce(ctx, n, pixel_stats{data.data_handle(), mask.data_handle(), use_abs}, stats_combine{}, kNoStats);

  const float inv_n = 1.f / static_cast<float>(n);
  const float mean = static_cast<float>(acc.sum) * inv_n;
  const float msq = static_cast<float>(acc.sum_sq) * inv_n;
  const float plain_std = std::sqrt(std::max(msq - mean * mean, 0.f));

  // Robust rms: gather a deterministic sample on the backend, then MAD-clip it on host.
  const std::int64_t n_samples = std::min<std::int64_t>(n, kRobustRmsSamples);
  auto dev_sample = ctx.alloc_ptr<float>(n_samples);
  core::for_each_index(ctx, n_samples, gather_sample{data.data_handle(), dev_sample.get(), n, n_samples});
  std::vector<float> sample(static_cast<std::size_t>(n_samples));
  ctx.copy(sample.data(), dev_sample.get(), n_samples);
  ctx.wait();

  return {acc.max_v, clipped_std(std::move(sample), plain_std)};
}

}  // namespace fast_deconv::matrix
