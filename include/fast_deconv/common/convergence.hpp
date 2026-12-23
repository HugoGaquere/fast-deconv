#pragma once
#include <cstddef>
#include <deque>
#include <string_view>
#include <utility>
#include <vector>

namespace fast_deconv::common {

enum class convergence_status {
  running,             // in flight; never a final value
  converged,           // peak flux at or below the stop flux
  diverged,            // too many divergent iterations, or a non-finite flux or standard deviation
  max_iterations,      // minor-iteration budget spent
  all_scales_stalled,  // every scale retired by the stall tracker
  no_components,       // the last scale selection found nothing to subtract
  below_snr_floor,     // every pixel is masked by the local S/N floor; nothing left to clean
};

/// Lower-case name of @p status, as logged.
std::string_view to_string(convergence_status status);

/**
 * @brief Per-scale stall strikes, from the progress of each outer iteration.
 *
 * An iteration makes progress when the peak flux, the rms or the peak of the scale it cleaned with drops by more than
 * stall_threshold below its mean over the last few iterations. Without progress the scale takes a strike, with progress
 * it loses one; past max_stall_count strikes it is stalled.
 *
 * The rms alone does not show a stall: one iteration hardly moves it in a large field. Neither does the peak flux:
 * cleaning extended emission leaves it to a point source elsewhere.
 */
class scale_stall_tracker {
 public:
  /**
   * @param[in] n_scales         Number of scales tracked.
   * @param[in] max_stall_count  Strikes a scale may take before it counts as stalled.
   * @param[in] stall_threshold  Relative drop that counts as progress; 0 turns the strikes off.
   */
  scale_stall_tracker(int n_scales, int max_stall_count, float stall_threshold)
      : scales_stall_count_(n_scales, 0),
        scale_peaks_(n_scales),
        max_stall_count_(max_stall_count),
        stall_threshold_(stall_threshold) {};

  /**
   * @brief Judge one outer iteration that cleaned with @p scale.
   *
   * @param[in] flux        Peak flux after the iteration.
   * @param[in] rms         Rms after the iteration.
   * @param[in] scale_peak  Peak of the residual at @p scale when the iteration selected it.
   */
  void update(int scale, float flux, float rms, float scale_peak);
  /// True once every scale is stalled.
  bool all_stalled() const;
  /// True once @p scale has more than max_stall_count strikes.
  bool is_stall(int scale) const;
  /// Sets the peak flux and rms the first update() compares against.
  void init(float flux, float rms);
  /// Indices of the stalled scales, ascending.
  std::vector<int> get_all_stalled() const;

 private:
  static constexpr std::size_t kWindow = 5;
  using window = std::deque<float>;  // the last kWindow values

  bool dropped_(const window& last, float value) const;
  static void push_(window& last, float value);

  std::vector<int> scales_stall_count_;
  std::vector<window> scale_peaks_;
  window fluxes_;
  window rmses_;
  int max_stall_count_ = 0;
  float stall_threshold_ = 0.0f;
};

/**
 * @brief Stop decision for the outer loop: convergence, divergence, iteration budget and scale stalls.
 *
 * When several reasons hold at once, status() reports the strongest: a non-finite value, then diverged,
 * converged, no_components, all_scales_stalled and max_iterations.
 */
class convergence {
 public:
  /**
   * @param[in] max_iter            Minor-iteration budget across all outer iterations.
   * @param[in] min_flux            Stop flux: converged once the peak flux is at or below it.
   * @param[in] max_divergent_iter  Divergent iterations tolerated, counted cumulatively; one more is diverged.
   * @param[in] divergence_factor   Divergent when |flux| exceeds this times the previous or the initial |flux|.
   * @param[in] stalls              Stall tracker, updated by every track().
   */
  convergence(int max_iter, float min_flux, int max_divergent_iter, float divergence_factor, scale_stall_tracker stalls)
      : stalls_(std::move(stalls)),
        max_iterations_(max_iter),
        min_flux_threshold_(min_flux),
        max_divergent_iter_(max_divergent_iter),
        divergence_factor_(divergence_factor)
  {
    flux_history_.reserve(max_iter);
    rms_history_.reserve(max_iter);
  };

  /// True once status() is anything but running.
  bool should_stop() const;
  /// Minor iterations consumed so far.
  int iteration() const;
  convergence_status status() const;
  /// See scale_stall_tracker::is_stall().
  bool is_stall(int scale) const;
  /// See scale_stall_tracker::get_all_stalled().
  std::vector<int> get_all_stalled() const;

  /// Seeds the initial flux and standard deviation; must be called once before any track().
  void init(float flux, float rms);

  /**
   * @brief Record one outer iteration and update status().
   *
   * @param[in] flux            Peak flux of the mean residual after the iteration.
   * @param[in] rms             Standard deviation of the mean residual after the iteration.
   * @param[in] subminor_count  Minor iterations the iteration ran; 0 means no component was found.
   * @param[in] selected_scale  Scale the iteration cleaned with; takes the stall update.
   * @param[in] scale_peak      Peak of the residual at that scale when the iteration selected it.
   */
  void track(float flux, float rms, int subminor_count, int selected_scale, float scale_peak);

 private:
  convergence_status status_{convergence_status::running};
  scale_stall_tracker stalls_;
  std::vector<float> flux_history_;
  std::vector<float> rms_history_;
  float divergence_factor_ = 0.0f;
  int iteration_ = 0;
  int count_divergent_iter_ = 0;

  int max_iterations_ = 0;
  int max_divergent_iter_ = 0;
  float min_flux_threshold_ = 0.0f;

  void update_status_(bool no_components);
};

}  // namespace fast_deconv::common
