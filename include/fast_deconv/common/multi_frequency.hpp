#pragma once

#include <fast_deconv/core/exec_ctx.hpp>
#include <fast_deconv/core/index.hpp>

namespace fast_deconv::common {

/**
 * @brief Fit the spectral model of the component at @p peak_coords and its per-channel flux.
 *
 * With SAX[f, o] = sqrt(jones_norm[f, peak]) * xdes[f, o] and y[f] = residual[f, peak], brought to the band-weighted
 * mean @p target:
 *   - n_freq > n_order: weighted least squares (weights_freq), corrected so the band-weighted mean of the fitted
 *     per-channel flux equals that of y;
 *   - n_freq <= n_order: the minimum-norm exact fit, theta = SAX^T (SAX SAX^T)^-1 y.
 * Solved in double; common/detail/spectral_fit.hpp explains the step to @p target and derives both branches. A singular
 * system leaves NaN in both outputs.
 *
 * Runs on @p ctx; on the CUDA backend it is enqueued, not synced.
 *
 * @param[in]  ctx                  Execution context.
 * @param[in]  residual             Residual cube, device, (n_freq, nrow, ncol); read at @p peak_coords only.
 * @param[in]  jones_norm           Jones normalization, device, (n_freq, nrow, ncol); read at @p peak_coords only.
 * @param[in]  weights_freq         Per-channel weights, device, (n_freq,).
 * @param[in]  xdes                 Spectral design matrix, device, (n_freq, n_order), n_order <= 8.
 * @param[in]  peak_coords          Pixel to fit.
 * @param[in]  target               Band-weighted mean flux of the component, so the signed peak the minor cycle picked.
 *                                  Differs from the pixel's own mean when the peak is that of a smoothed residual.
 * @param[out] compact_coeffs_out   Intrinsic coefficients theta, device, (n_order,).
 * @param[out] coeffs_per_chan_out  Fitted apparent flux per channel, SAX theta, device, (n_freq,).
 * @throws std::invalid_argument If n_order exceeds 8.
 */
void fit_coefficients(const core::exec_ctx& ctx, core::span3d<const float> residual,
                      core::span3d<const float> jones_norm, core::span1d<const float> weights_freq,
                      core::span2d<const float> xdes, core::index2d peak_coords, float target,
                      core::span1d<float> compact_coeffs_out, core::span1d<float> coeffs_per_chan_out);

/// Settings of fit_signed_log(), the same for every component of a run.
struct signed_log_settings {
  float scale = 1e-3f;       ///< arcsinh scale: linear fit below, log-log above; intrinsic flux, > 0
  float alpha0 = -0.7f;      ///< mean of the prior on the spectral index
  float alpha_sigma = 4.0f;  ///< standard deviation of that prior
};

/**
 * @brief Fit a power law to the component at @p peak_coords, and its per-channel flux (WSCMS2 SignedLogBasis).
 *
 * The spectral index comes from a straight line through asinh(flux / 2s) against ln(nu/nu0), which works for faint and
 * negative pixels as well; s is the larger of the configured scale and @p rms. The flux is set so that the
 * band-weighted mean of the component equals @p target. A pixel whose bands have mixed signs, or the sign opposite to
 * @p target, gives a flat spectrum. Derived in common/detail/spectral_fit.hpp.
 *
 * Runs on @p ctx; on the CUDA backend it is enqueued, not synced.
 *
 * @param[in]  ctx                  Execution context.
 * @param[in]  residual             Residual cube, device, (n_freq, nrow, ncol); read at @p peak_coords only.
 * @param[in]  jones_norm           Jones normalization, device, (n_freq, nrow, ncol); read at @p peak_coords only.
 * @param[in]  weights_freq         Per-channel weights, device, (n_freq,).
 * @param[in]  xdes                 Log design matrix [1, ln(nu/nu0)], device, (n_freq, 2).
 * @param[in]  peak_coords          Pixel to fit.
 * @param[in]  target               Band-weighted mean flux of the component, see fit_coefficients().
 * @param[in]  rms                  Local noise rms at @p peak_coords, apparent flux; 0 = unknown.
 * @param[in]  settings             Scale and prior.
 * @param[out] compact_coeffs_out   Intrinsic flux at nu0 and spectral index, device, (2,).
 * @param[out] coeffs_per_chan_out  Apparent flux per channel, device, (n_freq,).
 * @throws std::invalid_argument If @p xdes does not have two columns.
 */
void fit_signed_log(const core::exec_ctx& ctx, core::span3d<const float> residual,
                    core::span3d<const float> jones_norm, core::span1d<const float> weights_freq,
                    core::span2d<const float> xdes, core::index2d peak_coords, float target, float rms,
                    const signed_log_settings& settings, core::span1d<float> compact_coeffs_out,
                    core::span1d<float> coeffs_per_chan_out);

}  // namespace fast_deconv::common