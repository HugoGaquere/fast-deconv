#pragma once
#include <cstdint>
#include <fast_deconv/core/exec_ctx.hpp>
#include <fast_deconv/core/memory_types.hpp>
#include <fast_deconv/linalg/fft.hpp>
#include <fast_deconv/linalg/gaussian_convolution.hpp>
#include <fast_deconv/matrix/argmax.hpp>
#include <limits>
#include <vector>

namespace fast_deconv::common {

/// Selected scale, its residual plane and that plane's peak.
struct scale_result {
  int scale = 0;                        ///< index of the selected scale
  core::cont2d<float> scaled_residual;  ///< residual convolved with the selected scale
  matrix::peak peak;                    ///< peak value and flat index within scaled_residual
  matrix::peak_criterion criterion;     ///< how scaled_residual was ranked; mask points into the caller's mask
};

/**
 * @brief Local-noise down-weighting of the scale ranking (WSCMS2 LocalRMS).
 *
 * A candidate peak at pixel (r, c) has its biased score divided by min(ratio, cap)^strength, where
 * ratio = noise(r / decimation, c / decimation) / median. Only ratios above 1 (noisier than the median) weigh;
 * quiet pixels are never boosted. The noise map is per pixel, not per scale, so it only changes which candidate
 * wins: the clean loop, its argmax, gains and stop flux stay unweighted. A null @p noise turns it off.
 */
struct local_rms_weight {
  core::host_span2d<const float> noise{};  ///< decimated noise map, host; null = off
  std::int64_t decimation = 1;             ///< image pixels per noise-map pixel, per axis
  float median = 0.F;                      ///< reference noise; ratio = noise / median
  float strength = 0.8F;                   ///< exponent on the capped ratio
  float cap = 8.F;                         ///< ratio cap

  bool active() const { return noise.data_handle() != nullptr && median > 0.F && strength > 0.F; }

  /// Noise at pixel (@p row, @p col) of the full image, 0 without a map.
  float noise_at(std::int64_t row, std::int64_t col) const;

  /// Divisor (>= 1) for a candidate at flat index @p index of an image @p ncol wide.
  float divisor(std::int64_t index, std::int64_t ncol) const;
};

/**
 * @brief Pick the scale whose convolved residual has the highest biased peak.
 *
 * Each non-retired scale s is ranked by bias[s] * peak_s, where peak_s is the masked peak of @p dirty convolved
 * with Gaussian(sigmas[s]), ranked by matrix::peak_criterion. Scale 0 is taken as the identity, whatever
 * sigmas[0]: @p dirty is searched directly. Strictly greater wins, so the lowest scale takes a tie and a NaN peak
 * never wins. @p mask is (n_scales, nrow, ncol) with one plane per scale, (1, nrow, ncol) shared by every scale, or a
 * null data handle for no mask. Syncs @p ctx.
 *
 * @param[in] ctx       Execution context; scratch is allocated on it.
 * @param[in] conv_ctx  Convolution context for one (nrow, ncol) image, batch 1, wrap-free for @p sigmas.
 * @param[in] dirty     Mean residual, device, (nrow, ncol).
 * @param[in] sigmas    Gaussian sigma per scale, (n_scales,).
 * @param[in] bias      Weight on each scale's peak, host, (n_scales,).
 * @param[in] retired   Indices of the scales to skip.
 * @param[in] mask      Device, true = masked, see above. Must outlive the returned criterion.
 * @param[in] absolute  Rank by |x| instead of x.
 * @param[in] weight    Optional local-noise down-weighting of each scale's peak, see local_rms_weight.
 * @return The selected scale, its convolved residual, that plane's peak and the criterion it was ranked by.
 * @throws std::invalid_argument If every scale is retired.
 */
scale_result select_best_scale(const core::exec_ctx& ctx, const linalg::gaussian_convolution_ctx& conv_ctx,
                               core::span2d<const float> dirty, const std::vector<float>& sigmas,
                               core::host_span1d<const float> bias, const std::vector<int>& retired,
                               core::span3d<const bool> mask, bool absolute, const local_rms_weight& weight = {});

/// select_best_scale() with one (nrow, ncol) @p mask shared by every scale.
inline scale_result select_best_scale(const core::exec_ctx& ctx, const linalg::gaussian_convolution_ctx& conv_ctx,
                                      core::span2d<const float> dirty, const std::vector<float>& sigmas,
                                      core::host_span1d<const float> bias, const std::vector<int>& retired,
                                      core::span2d<const bool> mask, bool absolute,
                                      const local_rms_weight& weight = {})
{
  return select_best_scale(ctx, conv_ctx, dirty, sigmas, bias, retired,
                           core::span3d<const bool>(mask.data_handle(), 1, mask.extent(0), mask.extent(1)), absolute, weight);
}

}  // namespace fast_deconv::common
