#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fast_deconv/algorithm/ddmsc.hpp>
#include <fast_deconv/common/convergence.hpp>
#include <fast_deconv/core/memory_types.hpp>
#include <memory>
#include <optional>
#include <vector>

#include "helpers/backend_test.hpp"
#include "helpers/host_oracles.hpp"

// Full DDMSC runs with the WSCMS2-style local-noise features: the LocalRMS selection weight and the S/N floor mask.

namespace common = fast_deconv::common;
namespace core = fast_deconv::core;
namespace ddmsc = fast_deconv::algorithm::ddmsc;
namespace fdtest = fast_deconv::test;

using fdtest::flat;

namespace {

constexpr int kN = 128;
constexpr int kNpix = kN * kN;
constexpr int kFreq = 2;
constexpr double kSigmaPsf = 2.0;

constexpr int kArow = 40, kAcol = 40;  // loud source, in a noisy patch
constexpr int kBrow = 90, kBcol = 90;  // fainter source, in quiet sky
constexpr float kAflux = 10.0f;
constexpr float kBflux = 6.0f;
constexpr double kBextSigma = 8.0;  // B as an extended blob, for the two-scale problem

void add_gaussian(std::vector<float>& plane, int row, int col, double amplitude, double sigma)
{
  for (int r = 0; r < kN; ++r)
    for (int c = 0; c < kN; ++c) {
      const double d2 = (r - row) * static_cast<double>(r - row) + (c - col) * static_cast<double>(c - col);
      plane.at(flat(r, c, kN)) += static_cast<float>(amplitude * std::exp(-d2 / (2.0 * sigma * sigma)));
    }
}

void add_point_source(std::vector<float>& plane, int row, int col, double amplitude)
{
  add_gaussian(plane, row, col, amplitude, kSigmaPsf);
}

// Inputs for one session over the two-source sky; dirty is consumed by run().
// extended: B is a sigma-8 blob and the session gets a second scale (sigma 8, bias 1.5).
struct problem {
  std::vector<float> dirty;
  std::vector<float> psfs;
  std::vector<float> xdes = std::vector<float>(kFreq, 1.0f);
  std::vector<float> jones = std::vector<float>(static_cast<std::size_t>(kFreq) * kNpix, 1.0f);
  std::vector<float> weights = std::vector<float>(kFreq, 1.0f / kFreq);
  std::unique_ptr<bool[]> mask = std::make_unique<bool[]>(kNpix);
  std::vector<float> sigmas = {0.0f};
  std::vector<float> bias = {1.0f};
  std::vector<int> map = std::vector<int>(kNpix, 0);

  explicit problem(bool extended = false)
  {
    std::vector<float> plane(kNpix, 0.0f);
    add_point_source(plane, kArow, kAcol, kAflux);
    if (extended) {
      add_gaussian(plane, kBrow, kBcol, kBflux, kBextSigma);
      sigmas = {0.0f, static_cast<float>(kBextSigma)};
      bias = {1.0f, 1.5f};
    } else {
      add_point_source(plane, kBrow, kBcol, kBflux);
    }
    std::vector<float> psf(kNpix, 0.0f);
    add_point_source(psf, kN / 2, kN / 2, 1.0);
    for (int f = 0; f < kFreq; ++f) {
      dirty.insert(dirty.end(), plane.begin(), plane.end());
      psfs.insert(psfs.end(), psf.begin(), psf.end());
    }
  }

  ddmsc::Ddmsc make_session() const
  {
    return ddmsc::Ddmsc(core::host_span4d<const float>(psfs.data(), 1, kFreq, kN, kN),
                         core::host_span2d<const float>(xdes.data(), kFreq, 1),
                         core::host_span2d<const bool>(mask.get(), kN, kN),
                         core::host_span1d<const float>(sigmas.data(), static_cast<std::int64_t>(sigmas.size())),
                         core::host_span1d<const float>(bias.data(), static_cast<std::int64_t>(bias.size())),
                         core::host_span2d<const int>(map.data(), kN, kN), kN, kN);
  }

  static void configure(ddmsc::Ddmsc& session)
  {
    session.cfg = {
        .max_iteration = 2000,
        .divergence_factor = 10.0f,
        .flux_threshold = 1.0f,
        .stop_rms_factor = 0.0f,
        .stop_peak_factor = 0.0f,
        .stop_cycle_factor = 0.0f,
        .stop_sidelobe_level = 0.0f,
        .clean_negative = false,
        .peak_factor = 0.15f,
        .gamma = 0.1f,
        .max_clean_iteration = 50,
        .scale_stall_threshold = 0.0f,
        .enable_auto_mask = false,
        .force_enable_auto_mask = false,
        .auto_mask_peak_threshold = std::nullopt,
        .auto_mask_rms_threshold = std::nullopt,
    };
  }

  ddmsc::ddmsc_result run(ddmsc::Ddmsc& session)
  {
    return session.run(core::host_span3d<float>(dirty.data(), kFreq, kN, kN),
                       core::host_span3d<const float>(jones.data(), kFreq, kN, kN),
                       core::host_span1d<const float>(weights.data(), kFreq));
  }
};

template <class Coord>
bool near(const Coord& p, int row, int col)
{
  const auto [r, c] = p;
  return std::abs(r - row) <= 3 && std::abs(c - col) <= 3;
}

}  // namespace

class DdmscLocalRms : public fdtest::BackendTest {};

// Like WSCMS2, the weight only ranks the per-scale candidates, so this needs two scales. A is a point source (peak
// 10), B a sigma-8 blob (peak 6). Scale 0 finds A (score 10); scale 1 (sigma 8, unit-sum kernel) finds B with peak
// 6 * 64 / 128 = 3, score 1.5 * 3 = 4.5. Unweighted, A wins; with A in a patch 8x noisier than the median its score
// drops to 10 / 8^0.8 ~ 1.9 and B wins.
TEST_F(DdmscLocalRms, NoisyPeakLosesTheSelection)
{
  constexpr int kDec = 8;
  constexpr int kMapN = kN / kDec;
  std::vector<float> noise(static_cast<std::size_t>(kMapN) * kMapN, 1.0f);
  noise.at(flat(kArow / kDec, kAcol / kDec, kMapN)) = 8.0f;

  {
    problem pb(true);
    ddmsc::Ddmsc session = pb.make_session();
    problem::configure(session);
    session.cfg.max_iteration = 1;
    session.cfg.max_clean_iteration = 1;
    const auto result = pb.run(session);
    ASSERT_GT(result.n_components(), 0u);
    EXPECT_TRUE(near(result.peak_coords.front(), kArow, kAcol)) << "unweighted run must start on the loudest source";
  }
  {
    problem pb(true);
    ddmsc::Ddmsc session = pb.make_session();
    problem::configure(session);
    session.cfg.max_iteration = 1;
    session.cfg.max_clean_iteration = 1;
    session.set_local_rms(core::host_span2d<const float>(noise.data(), kMapN, kMapN), kDec, 1.0f, 0.8f);
    const auto result = pb.run(session);
    ASSERT_GT(result.n_components(), 0u);
    EXPECT_TRUE(near(result.peak_coords.front(), kBrow, kBcol)) << "weighted run must start on the quiet source";

    // Clearing the weight restores the plain ranking.
    problem pb2(true);
    session.clear_local_rms();
    const auto again = pb2.run(session);
    ASSERT_GT(again.n_components(), 0u);
    EXPECT_TRUE(near(again.peak_coords.front(), kArow, kAcol));
  }
}

// A region hidden by the S/N mask gets no component, stays uncleaned and does not hold the run above the stop flux.
TEST_F(DdmscLocalRms, SnrMaskHidesASource)
{
  problem pb;
  ddmsc::Ddmsc session = pb.make_session();
  problem::configure(session);
  const auto snr = std::make_unique<bool[]>(kNpix);
  for (int r = kBrow - 10; r <= kBrow + 10; ++r)
    for (int c = kBcol - 10; c <= kBcol + 10; ++c) snr[flat(r, c, kN)] = true;
  session.set_snr_mask(core::host_span2d<const bool>(snr.get(), kN, kN));

  const auto result = pb.run(session);
  EXPECT_EQ(result.status, common::convergence_status::converged) << common::to_string(result.status);
  ASSERT_GT(result.n_components(), 0u);
  for (const auto& p : result.peak_coords) EXPECT_FALSE(near(p, kBrow, kBcol)) << "component inside the S/N mask";
  EXPECT_NEAR(pb.dirty.at(flat(kBrow, kBcol, kN)), kBflux, 1e-3f) << "B must stay uncleaned";
}

// Everything below the floor: the run returns at once with no component, instead of throwing.
TEST_F(DdmscLocalRms, FullSnrMaskStopsBelowFloor)
{
  problem pb;
  ddmsc::Ddmsc session = pb.make_session();
  problem::configure(session);
  const auto snr = std::make_unique<bool[]>(kNpix);
  for (int i = 0; i < kNpix; ++i) snr[i] = true;
  session.set_snr_mask(core::host_span2d<const bool>(snr.get(), kN, kN));

  ddmsc::ddmsc_result result{0};
  ASSERT_NO_THROW(result = pb.run(session));
  EXPECT_EQ(result.status, common::convergence_status::below_snr_floor) << common::to_string(result.status);
  EXPECT_EQ(result.n_components(), 0u);

  // Clearing the mask lets the next run clean again.
  problem pb2;
  session.clear_snr_mask();
  const auto again = pb2.run(session);
  EXPECT_GT(again.n_components(), 0u);
}
