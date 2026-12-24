#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fast_deconv/algorithm/ddmsc.hpp>
#include <fast_deconv/common/convergence.hpp>
#include <fast_deconv/core/memory_types.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "helpers/backend_test.hpp"
#include "helpers/host_oracles.hpp"

// Full DDMSC runs with the power-law components of params::signed_log.

namespace common = fast_deconv::common;
namespace core = fast_deconv::core;
namespace ddmsc = fast_deconv::algorithm::ddmsc;
namespace fdtest = fast_deconv::test;

using fdtest::flat;

namespace {

constexpr int kN = 128;
constexpr int kNpix = kN * kN;
constexpr double kSigmaPsf = 2.0;
constexpr double kSigmaBlob = 8.0;
const std::vector<double> kNu = {0.88, 0.96, 1.04, 1.12};  // nu / nu0
const std::vector<double> kBeam = {1.0, 0.9, 0.8, 0.7};    // sqrt(jones_norm)
const int kFreq = static_cast<int>(kNu.size());

// A point source, optionally with an extended one beside it, each a power law seen through the beam.
struct problem {
  std::vector<float> dirty = std::vector<float>(static_cast<std::size_t>(kFreq) * kNpix, 0.0f);
  std::vector<float> psfs = dirty;
  std::vector<float> jones, xdes;
  std::vector<float> weights = std::vector<float>(kFreq, 1.0f / static_cast<float>(kFreq));
  std::unique_ptr<bool[]> mask = std::make_unique<bool[]>(kNpix);
  std::vector<float> sigmas = {0.0f, static_cast<float>(kSigmaBlob)};
  std::vector<float> bias = {1.0f, 1.5f};
  std::vector<int> map = std::vector<int>(kNpix, 0);

  problem()
  {
    for (int f = 0; f < kFreq; ++f) {
      add_gaussian(psfs, f, kN / 2, kN / 2, 1.0, kSigmaPsf);
      jones.insert(jones.end(), kNpix, static_cast<float>(kBeam.at(f) * kBeam.at(f)));
      xdes.push_back(1.0f);
      xdes.push_back(static_cast<float>(std::log(kNu.at(f))));
    }
  }

  static void add_gaussian(std::vector<float>& cube, int f, int row, int col, double amplitude, double sigma)
  {
    for (int r = 0; r < kN; ++r)
      for (int c = 0; c < kN; ++c) {
        const double d2 = (r - row) * static_cast<double>(r - row) + (c - col) * static_cast<double>(c - col);
        cube.at(f * kNpix + flat(r, c, kN)) += static_cast<float>(amplitude * std::exp(-d2 / (2.0 * sigma * sigma)));
      }
  }

  // peak is the intrinsic peak brightness at nu0.
  void add_source(int row, int col, double peak, double alpha, double sigma)
  {
    for (int f = 0; f < kFreq; ++f)
      add_gaussian(dirty, f, row, col, peak * std::pow(kNu.at(f), alpha) * kBeam.at(f), sigma);
  }

  // A session on this problem, or on another design matrix with @p n_order columns.
  std::unique_ptr<ddmsc::Ddmsc> make_session(const std::vector<float>& design, int n_order = 2) const
  {
    const auto n_scales = static_cast<std::int64_t>(sigmas.size());
    auto session = std::make_unique<ddmsc::Ddmsc>(
        core::host_span4d<const float>(psfs.data(), 1, kFreq, kN, kN),
        core::host_span2d<const float>(design.data(), kFreq, n_order),
        core::host_span2d<const bool>(mask.get(), kN, kN),
        core::host_span1d<const float>(sigmas.data(), n_scales), core::host_span1d<const float>(bias.data(), n_scales),
        core::host_span2d<const int>(map.data(), kN, kN), kN, kN);
    session->cfg.max_iteration = 5000;
    session->cfg.max_clean_iteration = 50;
    session->cfg.peak_factor = 0.85f;
    session->cfg.scale_stall_threshold = 0.0f;
    session->cfg.flux_threshold = 0.05f;
    session->cfg.signed_log = true;
    return session;
  }

  ddmsc::ddmsc_result run(ddmsc::Ddmsc& session)
  {
    return session.run(core::host_span3d<float>(dirty.data(), kFreq, kN, kN),
                       core::host_span3d<const float>(jones.data(), kFreq, kN, kN),
                       core::host_span1d<const float>(weights.data(), kFreq));
  }
};

// Total flux at nu0 of the components in one half of the image, and their flux-weighted spectral index.
struct total {
  double flux = 0.0;
  double alpha = 0.0;
};
total sum_components(const ddmsc::ddmsc_result& result, bool left)
{
  total t;
  for (std::size_t i = 0; i < result.n_components(); ++i) {
    if ((result.peak_coords.at(i).second < kN / 2) != left) continue;
    const double flux = static_cast<double>(result.coeffs.at(2 * i)) * result.gains.at(i);
    t.flux += flux;
    t.alpha += flux * result.coeffs.at(2 * i + 1);
  }
  t.alpha /= t.flux;
  return t;
}

}  // namespace

class DdmscSignedLog : public fdtest::BackendTest {};

// The components are intrinsic, so both sources must come back with their own flux and index, whatever the beam.
TEST_F(DdmscSignedLog, RecoversFluxAndIndex)
{
  problem p;
  p.add_source(64, 30, 10.0, -1.1, kSigmaPsf);  // point source: flux 10
  // Unit-peak PSF of sigma 2 on a sigma-8 Gaussian of flux S: peak S * 4 / 68, width sqrt(68).
  p.add_source(64, 96, 60.0 * 4.0 / 68.0, -0.4, std::sqrt(68.0));
  const auto session = p.make_session(p.xdes);
  const auto result = p.run(*session);

  EXPECT_EQ(result.status, common::convergence_status::converged) << common::to_string(result.status);
  const total point = sum_components(result, /*left=*/true);
  const total blob = sum_components(result, /*left=*/false);
  EXPECT_NEAR(point.flux, 10.0, 0.5);
  EXPECT_NEAR(point.alpha, -1.1, 0.03);
  EXPECT_NEAR(blob.flux, 60.0, 6.0);
  EXPECT_NEAR(blob.alpha, -0.4, 0.05);
}

// The noise map sets the arcsinh scale even when it does not weigh the scale selection (strength 0): where it is as
// high as the source, the index is pulled to the prior.
TEST_F(DdmscSignedLog, NoiseMapReachesTheFit)
{
  const auto first_alpha = [](float noise) {
    problem p;
    p.add_source(64, 30, 1.0, -2.5, kSigmaPsf);
    const auto session = p.make_session(p.xdes);
    session->cfg.max_iteration = 1;
    std::vector<float> map(kNpix / 4, 1e-4f);
    for (int r = 28; r < 36; ++r)
      for (int c = 11; c < 19; ++c) map.at(r * (kN / 2) + c) = noise;
    session->set_local_rms(core::host_span2d<const float>(map.data(), kN / 2, kN / 2), 2, 1e-4f, /*strength=*/0.0f);
    return p.run(*session).coeffs.at(1);
  };
  EXPECT_NEAR(first_alpha(1e-4f), -2.5, 0.05);
  EXPECT_GT(first_alpha(1.0f), -1.5);
}

TEST_F(DdmscSignedLog, RejectsAnotherDesignMatrixOrScale)
{
  problem p;
  p.add_source(64, 30, 1.0, -0.7, kSigmaPsf);
  const auto zero_scale = p.make_session(p.xdes);
  zero_scale->cfg.signed_log_scale = 0.0f;
  EXPECT_THROW(p.run(*zero_scale), std::invalid_argument);

  const std::vector<float> constant(kFreq, 1.0f);
  EXPECT_THROW(p.run(*p.make_session(constant, 1)), std::invalid_argument);
}
