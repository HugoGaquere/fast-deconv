#pragma once

#include <cstdint>
#include <fast_deconv/core/exec_ctx.hpp>

namespace fast_deconv::matrix {

/// Pixels sampled (evenly spread, deterministic) for the robust rms. Images with fewer pixels use all of them.
inline constexpr std::int64_t kRobustRmsSamples = 10000;

/// Result returned to the host after a fused max reduction + robust noise estimate.
struct stats_result {
  float max;  ///< masked max (with optional abs); -inf if every pixel is masked
  /// Robust rms, over all pixels (mask not applied): standard deviation of a deterministic sample of up to
  /// kRobustRmsSamples pixels after clipping |x - median| > 3 * 1.4826 * MAD. Falls back to the plain standard
  /// deviation of all pixels when the MAD is zero (e.g. empty images).
  float rms;
};

/**
 * @brief Max and robust rms of @p data, on host. Syncs @p ctx.
 *
 * The max comes from one fused reduction on the backend; the rms is a MAD-clipped standard deviation of a
 * small deterministic sample copied to the host (same estimator as DDFacet WSCMS2's robust rms).
 *
 * @param[in] ctx      Execution context.
 * @param[in] data     Image.
 * @param[in] mask     Same shape as @p data, true = excluded from the max (the rms ignores it).
 * @param[in] use_abs  Take the max of |x| instead of x.
 */
stats_result max_and_rms(const core::exec_ctx& ctx, core::span2d<const float> data, core::span2d<const bool> mask,
                         bool use_abs);

}  // namespace fast_deconv::matrix
