#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fast_deconv/algorithm/ddmsc.hpp>
#include <fast_deconv/common/convergence.hpp>
#include <fast_deconv/core/memory_types.hpp>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "helpers/backend_test.hpp"
#include "helpers/host_oracles.hpp"
#include "helpers/rng.hpp"

// Full DDMSC runs on scenes that decide which scale cleans, and for how long.

namespace common = fast_deconv::common;
namespace core = fast_deconv::core;
namespace ddmsc = fast_deconv::algorithm::ddmsc;
namespace fdtest = fast_deconv::test;

using fdtest::flat;

namespace {

constexpr int kN = 128;
constexpr int kNpix = kN * kN;
constexpr int kFreq = 2;
constexpr int kMid = kN / 2;
constexpr double kSigmaPsf = 2.0;
constexpr double kSigmaBlob = 8.0;

// Adds a Gaussian centred in the plane.
void add_gaussian(std::vector<float>& plane, double amplitude, double sigma)
{
  for (int r = 0; r < kN; ++r)
    for (int c = 0; c < kN; ++c) {
      const double d2 = (r - kMid) * static_cast<double>(r - kMid) + (c - kMid) * static_cast<double>(c - kMid);
      plane.at(flat(r, c, kN)) += static_cast<float>(amplitude * std::exp(-d2 / (2.0 * sigma * sigma)));
    }
}

// Only flux_threshold ends the run; each test sets it, and whatever else it needs.
ddmsc::params base_params()
{
  return {
      .max_iteration = 2000,
      .divergence_factor = 10.0f,
      .flux_threshold = 0.0f,
      .stop_rms_factor = 0.0f,
      .stop_peak_factor = 0.0f,
      .stop_cycle_factor = 0.0f,
      .stop_sidelobe_level = 0.0f,
      .clean_negative = true,
      .peak_factor = 0.85f,
      .gamma = 0.1f,
      .max_clean_iteration = 50,
      .scale_stall_threshold = 0.0f,
      .enable_auto_mask = false,
      .force_enable_auto_mask = false,
      .auto_mask_peak_threshold = std::nullopt,
      .auto_mask_rms_threshold = std::nullopt,
  };
}

// One run on the same plane and PSF in every band: the result and the residual cube.
std::pair<ddmsc::ddmsc_result, std::vector<float>> clean(const std::vector<float>& plane,
                                                         const std::vector<float>& sigmas,
                                                         const std::vector<float>& bias, const ddmsc::params& cfg)
{
  std::vector<float> psf(kNpix, 0.0f);
  add_gaussian(psf, 1.0, kSigmaPsf);
  std::vector<float> dirty, psfs;
  for (int f = 0; f < kFreq; ++f) {
    dirty.insert(dirty.end(), plane.begin(), plane.end());
    psfs.insert(psfs.end(), psf.begin(), psf.end());
  }
  const std::vector<float> xdes(kFreq, 1.0f), jones(static_cast<std::size_t>(kFreq) * kNpix, 1.0f);
  const std::vector<float> weights(kFreq, 1.0f / kFreq);
  const std::vector<int> map(kNpix, 0);
  const auto mask = std::make_unique<bool[]>(kNpix);
  const auto n_scales = static_cast<std::int64_t>(sigmas.size());

  ddmsc::Ddmsc session(
      core::host_span4d<const float>(psfs.data(), 1, kFreq, kN, kN),
      core::host_span2d<const float>(xdes.data(), kFreq, 1), core::host_span2d<const bool>(mask.get(), kN, kN),
      core::host_span1d<const float>(sigmas.data(), n_scales), core::host_span1d<const float>(bias.data(), n_scales),
      core::host_span2d<const int>(map.data(), kN, kN), kN, kN);
  session.cfg = cfg;
  auto result = session.run(core::host_span3d<float>(dirty.data(), kFreq, kN, kN),
                            core::host_span3d<const float>(jones.data(), kFreq, kN, kN),
                            core::host_span1d<const float>(weights.data(), kFreq));
  return {std::move(result), std::move(dirty)};
}

}  // namespace

class DdmscScales : public fdtest::BackendTest {};

// A point source (peak 4) in the middle of a negative blob (peak -3, sigma 8): the centre pixel is +1, but smoothed to
// sigma 8 it is 4 * 4 / 68 - 3 / 2 = -1.26 and scale 1 picks it first. The component has to take the negative flux out.
// Following the pixel instead adds flux, which deepens the blob.
TEST_F(DdmscScales, NegativeBlobUnderAPositivePixelIsRemoved)
{
  std::vector<float> plane(kNpix, 0.0f);
  add_gaussian(plane, 4.0, kSigmaPsf);
  add_gaussian(plane, -3.0, kSigmaBlob);
  ASSERT_GT(plane.at(flat(kMid, kMid, kN)), 0.9f);

  auto cfg = base_params();
  cfg.flux_threshold = 0.2f;
  const auto [result, residual] = clean(plane, {0.0f, static_cast<float>(kSigmaBlob)}, {1.0f, 2.5f}, cfg);

  EXPECT_EQ(result.status, common::convergence_status::converged) << common::to_string(result.status);
  ASSERT_GT(result.n_components(), 0u);
  ASSERT_EQ(result.scales.front(), 1) << "the scene must start on the smoothed peak";
  EXPECT_LT(result.coeffs.front(), 0.0f) << "the first component adds flux to a negative peak";

  double blob_flux = 0.0;
  for (std::size_t i = 0; i < result.n_components(); ++i)
    if (result.scales.at(i) == 1) blob_flux += static_cast<double>(result.coeffs.at(i)) * result.gains.at(i);
  EXPECT_LT(blob_flux, 0.0);
  const auto [lo, hi] = std::minmax_element(residual.begin(), residual.end());
  EXPECT_GT(*lo, -0.25f);
  EXPECT_LT(*hi, 0.25f);
}

// One bright source in a quiet field. The robust rms leaves the source out, so cleaning it does not move the rms; that
// must not count as a stall, or the only scale is retired with most of the source still in the residual.
TEST_F(DdmscScales, SourceThatDoesNotMoveTheRmsIsCleanedToTheEnd)
{
  std::vector<float> plane(kNpix, 0.0f);
  std::mt19937 rng(1);
  fdtest::add_normal_noise(rng, plane, 0.01f);
  add_gaussian(plane, 10.0, kSigmaPsf);

  auto cfg = base_params();
  cfg.flux_threshold = 0.1f;
  cfg.scale_stall_threshold = 1e-2f;
  const auto [result, residual] = clean(plane, {0.0f}, {1.0f}, cfg);

  EXPECT_EQ(result.status, common::convergence_status::converged) << common::to_string(result.status);
  EXPECT_LE(result.final_flux, cfg.flux_threshold);
}
