#include <gtest/gtest.h>

#include <cmath>
#include <fast_deconv/common/multi_frequency.hpp>
#include <fast_deconv/core/memory_types.hpp>
#include <optional>
#include <utility>
#include <vector>

#include "helpers/backend_test.hpp"
#include "helpers/host_oracles.hpp"

namespace core = fast_deconv::core;
namespace common = fast_deconv::common;
namespace fdtest = fast_deconv::test;

using fdtest::flat;

namespace {

constexpr int kNrow = 5;
constexpr int kNcol = 7;
constexpr int kNpix = kNrow * kNcol;
constexpr int kOrder = 2;

// Host double-precision replica of fit_coefficients, for any order.
//   SAX[f, o]  = xdes[f, o] * sqrt(jn[f])
//   A[f, o]    = SAX[f, o] * sqrt(w[f])
//   compact    = inv(A^T A) @ A^T @ (sqrt(w) * y)
//   per_chan   = SAX @ compact
// then the band-weighted-mean constraint w . per_chan == w . y is imposed:
//   z = inv(G) @ c  with c = SAX^T w,  lambda = (w.y - w.per_chan) / (c . z)
//   compact += lambda * z,  per_chan += lambda * SAX @ z
// The constraint is what makes the minor cycle's bookkeeping exact: the mean
// residual at the peak must drop by exactly gain * peak (see PreservesBandMean).
struct fit_oracle {
  std::vector<double> compact;
  std::vector<double> per_chan;
};

// Gauss-Jordan solve of g @ out = rhs for a small symmetric positive-definite g.
std::vector<double> solve_spd(std::vector<double> g, std::vector<double> rhs, int n)
{
  for (int col = 0; col < n; ++col) {
    int piv = col;
    for (int r = col + 1; r < n; ++r)
      if (std::abs(g.at(r * n + col)) > std::abs(g.at(piv * n + col))) piv = r;
    for (int c = 0; c < n; ++c) std::swap(g.at(col * n + c), g.at(piv * n + c));
    std::swap(rhs.at(col), rhs.at(piv));

    const double d = g.at(col * n + col);
    for (int c = 0; c < n; ++c) g.at(col * n + c) /= d;
    rhs.at(col) /= d;

    for (int r = 0; r < n; ++r) {
      if (r == col) continue;
      const double factor = g.at(r * n + col);
      for (int c = 0; c < n; ++c) g.at(r * n + c) -= factor * g.at(col * n + c);
      rhs.at(r) -= factor * rhs.at(col);
    }
  }
  return rhs;
}

fit_oracle host_fit(const std::vector<double>& xdes, const std::vector<double>& jn_at_peak,
                    const std::vector<double>& w, const std::vector<double>& y_at_peak, int n_order)
{
  const int n_freq = static_cast<int>(w.size());

  std::vector<double> sax(n_freq * n_order);
  for (int f = 0; f < n_freq; ++f)
    for (int o = 0; o < n_order; ++o) sax.at(f * n_order + o) = xdes.at(f * n_order + o) * std::sqrt(jn_at_peak.at(f));

  // G = SAX^T W SAX, aty = SAX^T W y, c = SAX^T w
  std::vector<double> g(n_order * n_order, 0.0);
  std::vector<double> aty(n_order, 0.0);
  std::vector<double> c(n_order, 0.0);
  for (int f = 0; f < n_freq; ++f) {
    for (int i = 0; i < n_order; ++i) {
      const double swi = sax.at(f * n_order + i) * w.at(f);
      for (int j = 0; j < n_order; ++j) g.at(i * n_order + j) += swi * sax.at(f * n_order + j);
      aty.at(i) += swi * y_at_peak.at(f);
      c.at(i) += swi;
    }
  }

  fit_oracle out;
  out.compact = solve_spd(g, aty, n_order);
  const std::vector<double> z = solve_spd(g, c, n_order);

  auto eval = [&](const std::vector<double>& coeffs) {
    std::vector<double> per_chan(n_freq, 0.0);
    for (int f = 0; f < n_freq; ++f)
      for (int o = 0; o < n_order; ++o) per_chan.at(f) += sax.at(f * n_order + o) * coeffs.at(o);
    return per_chan;
  };
  auto wdot = [&](const std::vector<double>& v) {
    double acc = 0.0;
    for (int f = 0; f < n_freq; ++f) acc += w.at(f) * v.at(f);
    return acc;
  };

  const std::vector<double> u = eval(z);
  const double denom = wdot(u);
  out.per_chan = eval(out.compact);
  const double lambda = (wdot(y_at_peak) - wdot(out.per_chan)) / denom;
  for (int o = 0; o < n_order; ++o) out.compact.at(o) += lambda * z.at(o);
  for (int f = 0; f < n_freq; ++f) out.per_chan.at(f) += lambda * u.at(f);
  return out;
}

// Host double-precision minimum-norm fit, for n_order >= n_freq. There are fewer bands
// than coefficients, so SAX theta = y has infinitely many solutions and the Gram matrix
// SAX^T W SAX is singular. Take the smallest solution instead:
//   H = SAX SAX^T (n_freq x n_freq),  theta = SAX^T H^-1 y
// The weights cancel exactly in this branch, so they are not an argument.
std::vector<double> host_fit_min_norm(const std::vector<double>& xdes, const std::vector<double>& jn_at_peak,
                                      const std::vector<double>& y_at_peak, int n_order)
{
  const int n_freq = static_cast<int>(jn_at_peak.size());

  std::vector<double> sax(n_freq * n_order);
  for (int f = 0; f < n_freq; ++f)
    for (int o = 0; o < n_order; ++o) sax.at(f * n_order + o) = xdes.at(f * n_order + o) * std::sqrt(jn_at_peak.at(f));

  std::vector<double> h(n_freq * n_freq, 0.0);
  for (int a = 0; a < n_freq; ++a)
    for (int b = 0; b < n_freq; ++b)
      for (int o = 0; o < n_order; ++o) h.at(a * n_freq + b) += sax.at(a * n_order + o) * sax.at(b * n_order + o);

  const std::vector<double> u = solve_spd(h, y_at_peak, n_freq);
  std::vector<double> theta(n_order, 0.0);
  for (int o = 0; o < n_order; ++o)
    for (int f = 0; f < n_freq; ++f) theta.at(o) += sax.at(f * n_order + o) * u.at(f);
  return theta;
}

// ---- Scene construction. Every test below plants per-band values @p y at one
// pixel of an otherwise-@p background image and pairs them with a design matrix.

struct scene {
  std::vector<double> xdes_d;  // [n_freq, n_order], double copy for the oracles
  std::vector<float> xdes;
  std::vector<float> dirty;  // [n_freq, kNpix]
};

// Design columns {1, log_nu}: the 2-term log-polynomial model.
std::vector<double> log_design(const std::vector<double>& log_nu)
{
  std::vector<double> xdes;
  for (const double l : log_nu) {
    xdes.push_back(1.0);
    xdes.push_back(l);
  }
  return xdes;
}

// Design columns (nu/nu0)^o, o = 0..n_order-1: the power-series model.
std::vector<double> power_design(const std::vector<double>& nu, double nu0, int n_order)
{
  std::vector<double> xdes;
  for (const double f : nu)
    for (int o = 0; o < n_order; ++o) xdes.push_back(std::pow(f / nu0, o));
  return xdes;
}

scene make_scene(std::vector<double> xdes_d, const std::vector<double>& y, core::index2d peak, float background = 0.0f)
{
  const int n_freq = static_cast<int>(y.size());
  scene sc;
  sc.xdes_d = std::move(xdes_d);
  sc.xdes.assign(sc.xdes_d.begin(), sc.xdes_d.end());
  sc.dirty.assign(static_cast<std::size_t>(n_freq) * kNpix, background);
  for (int f = 0; f < n_freq; ++f)
    sc.dirty.at(f * kNpix + flat(core::narrow<int>(peak.row), core::narrow<int>(peak.col), kNcol)) =
        static_cast<float>(y.at(f));
  return sc;
}

std::vector<float> to_float(const std::vector<double>& v) { return {v.begin(), v.end()}; }

template <typename T>
double band_weighted_mean(const std::vector<double>& w, const std::vector<T>& v)
{
  double acc = 0.0;
  for (std::size_t f = 0; f < w.size(); ++f) acc += w.at(f) * v.at(f);
  return acc;
}

}  // namespace

class FitCoefficients : public fdtest::BackendTest {
 protected:
  // Upload the scene and run fit_coefficients at @p peak. jones_norm is
  // constant per channel (value jn[f] at every pixel). Without a @p target the
  // component carries the pixel's own band-weighted mean, as at scale 0.
  std::pair<std::vector<float>, std::vector<float>> run(const std::vector<float>& xdes, const std::vector<float>& jn,
                                                        const std::vector<float>& weights,
                                                        const std::vector<float>& dirty, core::index2d peak,
                                                        int n_order = kOrder,
                                                        std::optional<double> target = std::nullopt)
  {
    const int n_freq = static_cast<int>(weights.size());

    std::vector<float> jn_image(n_freq * kNpix);
    for (int f = 0; f < n_freq; ++f)
      for (int i = 0; i < kNpix; ++i) jn_image.at(f * kNpix + i) = jn.at(f);

    std::vector<float> compact(n_order), per_chan(n_freq);

    const auto sr = res().make_ctx();
    const auto d_dirty = sr.stage(core::host_span3d<const float>(dirty.data(), n_freq, kNrow, kNcol));
    const auto d_jn = sr.stage(core::host_span3d<const float>(jn_image.data(), n_freq, kNrow, kNcol));
    const auto d_w = sr.stage(core::host_span1d<const float>(weights.data(), n_freq));
    const auto d_xdes = sr.stage(core::host_span2d<const float>(xdes.data(), n_freq, n_order));
    auto d_compact = sr.stage(core::host_span1d<float>(compact.data(), n_order));
    auto d_per_chan = sr.stage(core::host_span1d<float>(per_chan.data(), n_freq));

    if (!target) {
      const int pixel = flat(core::narrow<int>(peak.row), core::narrow<int>(peak.col), kNcol);
      target = 0.0;
      for (int f = 0; f < n_freq; ++f) *target += static_cast<double>(weights.at(f)) * dirty.at(f * kNpix + pixel);
    }
    common::fit_coefficients(sr, d_dirty, d_jn, d_w, d_xdes, peak, static_cast<float>(*target), d_compact, d_per_chan);
    sr.unstage(d_compact, compact.data());
    sr.unstage(d_per_chan, per_chan.data());
    sr.wait();

    return {compact, per_chan};
  }

  // Same relative tolerance everywhere: the device solve runs in double.
  void expect_matches(const std::vector<float>& got, const std::vector<double>& expected, const char* what)
  {
    for (std::size_t i = 0; i < expected.size(); ++i)
      EXPECT_NEAR(got.at(i), expected.at(i), 1e-3 * std::abs(expected.at(i)) + 1e-4) << what << " " << i;
  }
};

// With unit jones/weights and dirty[f, peak] = xdes[f, :] @ alpha, the data lie
// exactly on the model: compact must recover alpha and per_chan must reproduce
// the peak values. Checked against the truth, not the oracle.
TEST_F(FitCoefficients, RecoversExactCoefficientsWithUnitWeights)
{
  const std::vector<double> log_nu = {0.0, 0.1, 0.2, 0.3};
  const std::vector<double> alpha = {2.5, -1.2};
  std::vector<double> y;
  for (const double l : log_nu) y.push_back(alpha.at(0) + l * alpha.at(1));

  const auto sc = make_scene(log_design(log_nu), y, {2, 3});
  const int n_freq = static_cast<int>(y.size());
  const auto [compact, per_chan] =
      run(sc.xdes, std::vector<float>(n_freq, 1.0f), std::vector<float>(n_freq, 1.0f), sc.dirty, {2, 3});

  expect_matches(compact, alpha, "order");
  expect_matches(per_chan, y, "freq");
}

TEST_F(FitCoefficients, WeightedJonesFitMatchesHostLeastSquares)
{
  const std::vector<double> log_nu = {0.0, 0.1, 0.2, 0.3};
  const std::vector<double> jn = {1.0, 1.2, 0.9, 1.1};
  const std::vector<double> w = {0.5, 1.0, 0.75, 1.25};
  const std::vector<double> y = {3.1, 2.7, 2.9, 2.4};  // deliberately not an exact model fit

  const core::index2d peak{4, 6};  // bottom-right corner pixel
  const auto sc = make_scene(log_design(log_nu), y, peak, /*background=*/0.1f);
  const auto [compact, per_chan] = run(sc.xdes, to_float(jn), to_float(w), sc.dirty, peak);
  const auto expected = host_fit(sc.xdes_d, jn, w, y, kOrder);

  expect_matches(compact, expected.compact, "order");
  expect_matches(per_chan, expected.per_chan, "freq");
}

// The minor cycle subtracts gain * per_chan from the residual cube and books the
// mean-residual drop as gain * peak. Those agree only if the fitted model
// reproduces the band-weighted mean at the peak, so pin that invariant directly.
// Steep jones norms make the unconstrained fit violate it without bound: these
// are the real per-band values at pixel (411,434) of the DDMSC test field, where
// the beam spans 6450x across the 5 bands and the run diverged.
TEST_F(FitCoefficients, PreservesBandWeightedMeanAtSteepJones)
{
  constexpr int kFitOrder = 3;
  const std::vector<double> nu = {1090.0, 1285.0, 1480.0, 1675.0, 1870.0};
  const std::vector<double> jn = {6.0591e-02, 1.4545e-02, 1.7321e-03, 6.0919e-05, 9.3927e-06};
  const std::vector<double> w = {0.2, 0.2, 0.2, 0.2, 0.2};
  const std::vector<double> y = {0.02, -0.015, 0.01, -0.005, 0.002};

  const core::index2d peak{1, 2};
  const auto sc = make_scene(power_design(nu, /*nu0=*/1480.0, kFitOrder), y, peak);
  const auto [compact, per_chan] = run(sc.xdes, to_float(jn), to_float(w), sc.dirty, peak, kFitOrder);
  const auto expected = host_fit(sc.xdes_d, jn, w, y, kFitOrder);

  EXPECT_NEAR(band_weighted_mean(w, per_chan), band_weighted_mean(w, y), 1e-6)
      << "band-weighted mean not preserved: CLEAN bookkeeping would be wrong";

  // Same tolerance as the well-conditioned cases: cond(G) ~ 3e5 here, which the
  // device solve absorbs because it runs in double.
  expect_matches(compact, expected.compact, "order");
  expect_matches(per_chan, expected.per_chan, "freq");
}

// Fewer bands than coefficients: SAX is 2x4, so SAX^T W SAX is 4x4 of rank 2 and the
// least-squares branch would invert a singular matrix. The fit must take the
// minimum-norm route instead. These are the real numbers from the LOFAR bigms run
// (2 bands, NumFreqBasisFuncs=4) whose model diverged: band centres 131.932/155.370
// MHz against nu0 = 143.650818 MHz, and the values one component actually subtracted.
TEST_F(FitCoefficients, MinimumNormFitWhenFewerBandsThanOrder)
{
  constexpr int kFitOrder = 4;
  const std::vector<double> nu = {131.932e6, 155.370e6};
  const std::vector<double> jn = {0.9, 0.8};
  const std::vector<double> w = {0.5, 0.5};
  const std::vector<double> y = {0.0193, -0.0989};

  const core::index2d peak{2, 4};
  const auto sc = make_scene(power_design(nu, /*nu0=*/143.650818e6, kFitOrder), y, peak);
  const auto [compact, per_chan] = run(sc.xdes, to_float(jn), to_float(w), sc.dirty, peak, kFitOrder);
  const auto expected = host_fit_min_norm(sc.xdes_d, jn, y, kFitOrder);

  // With at least as many coefficients as bands the fit interpolates every band, so the
  // band-weighted mean is preserved automatically and the constraint must not be applied.
  for (std::size_t f = 0; f < y.size(); ++f)
    EXPECT_NEAR(per_chan.at(f), y.at(f), 1e-6) << "band " << f << " not reproduced exactly";
  expect_matches(compact, expected, "order");

  // Guards the regression directly: inverting the singular Gram matrix reproduced the
  // bands just as exactly but returned coefficients of order 1e3 (the run's worst
  // component was [-1358, 1781, 553, -960]), which then blew up at the degrid
  // frequencies. The minimum-norm coefficients for this data are of order 0.1.
  double norm_sq = 0.0;
  for (int o = 0; o < kFitOrder; ++o) norm_sq += compact.at(o) * compact.at(o);
  EXPECT_LT(std::sqrt(norm_sq), 1.0) << "coefficients are not minimum-norm: the null-space component is unbounded";
}

// At a larger scale the picked value is that of the smoothed residual, not of the pixel. The tests below plant one
// pixel and ask for a component with another band-weighted mean. The first column of log_design is constant, so a
// flat-spectrum flux only moves the first coefficient.
class FitCoefficientsTarget : public FitCoefficients {
 protected:
  const std::vector<double> log_nu_ = {0.0, 0.1, 0.2, 0.3};
  const std::vector<double> jn_ = {1.0, 0.8, 0.6, 0.5};
  const std::vector<double> w_ = {0.2, 0.3, 0.3, 0.2};
  const std::vector<double> y_ = {3.1, 2.7, 2.9, 2.4};  // deliberately not an exact model fit
  const core::index2d peak_{3, 1};
  const scene sc_ = make_scene(log_design(log_nu_), y_, peak_);
  const double pixel_ = band_weighted_mean(w_, y_);
  const fit_oracle fit_ = host_fit(sc_.xdes_d, jn_, w_, y_, kOrder);

  std::pair<std::vector<float>, std::vector<float>> run_target(double target)
  {
    return run(sc_.xdes, to_float(jn_), to_float(w_), sc_.dirty, peak_, kOrder, target);
  }

  // First coefficient of a flat-spectrum source with band-weighted apparent flux @p flux.
  double flat_coeff(double flux) const
  {
    double beam = 0.0;
    for (std::size_t f = 0; f < w_.size(); ++f) beam += w_.at(f) * std::sqrt(jn_.at(f));
    return flux / beam;
  }
};

// The invariant the minor cycle relies on, in both branches of the fit and for either sign.
TEST_F(FitCoefficientsTarget, ComponentAlwaysCarriesTheTarget)
{
  for (const double target : {0.2 * pixel_, pixel_, 3.0 * pixel_, -0.5 * pixel_, -4.0 * pixel_})
    EXPECT_NEAR(band_weighted_mean(w_, run_target(target).second), target, 1e-5) << "target " << target;

  constexpr int kFitOrder = 4;  // 2 bands: the minimum-norm branch
  const std::vector<double> jn = {0.9, 0.8};
  const std::vector<double> w = {0.4, 0.6};
  const auto sc = make_scene(power_design({0.92, 1.08}, /*nu0=*/1.0, kFitOrder), {0.5, 0.3}, peak_);
  for (const double target : {0.1, 0.38, 1.5, -0.7}) {
    const auto [compact, per_chan] = run(sc.xdes, to_float(jn), to_float(w), sc.dirty, peak_, kFitOrder, target);
    EXPECT_NEAR(band_weighted_mean(w, per_chan), target, 1e-6) << "minimum-norm fit, target " << target;
  }
}

// A pixel brighter than the smoothed peak (a compact source cleaned at a large scale) gives its own spectrum, scaled
// down. Taking the difference off as a flat spectrum instead would steepen the component by pixel / target.
TEST_F(FitCoefficientsTarget, BrighterPixelKeepsItsSpectrum)
{
  const auto [compact, per_chan] = run_target(0.2 * pixel_);
  expect_matches(compact, {0.2 * fit_.compact.at(0), 0.2 * fit_.compact.at(1)}, "order");
}

// A fainter pixel keeps its spectrum too and the rest of the peak is flat: scaling it up would multiply its noise.
TEST_F(FitCoefficientsTarget, FainterPixelGetsTheRestFlat)
{
  const auto [compact, per_chan] = run_target(5.0 * pixel_);
  expect_matches(compact, {fit_.compact.at(0) + flat_coeff(4.0 * pixel_), fit_.compact.at(1)}, "order");
}

// A pixel of the other sign says nothing about the source under the smoothed peak: purely flat component.
TEST_F(FitCoefficientsTarget, OppositeSignGivesAFlatComponent)
{
  const auto [compact, per_chan] = run_target(-0.5 * pixel_);
  expect_matches(compact, {flat_coeff(-0.5 * pixel_), 0.0}, "order");
}

// The signed-log fit on one pixel. Expected values are those of DDFacet for the same numbers: ClassFrequencyMachine
// FitPoly with SignedLogBasis, then the renormalization to the picked peak in WSCMS2's do_minor_loop.
class FitSignedLog : public fdtest::BackendTest {
 protected:
  const std::vector<double> nu_ = {126e6, 138e6, 150e6, 162e6};
  const double nu0_ = 143.65e6;
  const std::vector<double> w_ = {0.26, 0.20, 0.26, 0.28};
  const std::vector<double> beam_jn_ = {0.9, 0.7, 0.55, 0.4};
  const core::index2d peak_{3, 1};

  std::vector<double> log_nu() const
  {
    std::vector<double> x;
    for (const double nu : nu_) x.push_back(std::log(nu / nu0_));
    return x;
  }

  // Apparent band fluxes of flux * (nu/nu0)^alpha.
  std::vector<double> power_law(double flux, double alpha, const std::vector<double>& jn) const
  {
    std::vector<double> y;
    for (std::size_t f = 0; f < nu_.size(); ++f)
      y.push_back(flux * std::pow(nu_.at(f) / nu0_, alpha) * std::sqrt(jn.at(f)));
    return y;
  }

  // {flux, alpha} and the per-channel flux for band fluxes @p y. The target defaults to their weighted mean.
  std::pair<std::vector<float>, std::vector<float>> run(const std::vector<double>& y, const std::vector<double>& jn,
                                                        std::optional<double> target = std::nullopt, double rms = 0.0)
  {
    const int n_freq = static_cast<int>(y.size());
    const auto sc = make_scene(log_design(log_nu()), y, peak_, /*background=*/0.1f);
    std::vector<float> jn_image;
    for (const double v : jn) jn_image.insert(jn_image.end(), kNpix, static_cast<float>(v));
    const std::vector<float> weights = to_float(w_);
    std::vector<float> compact(2), per_chan(n_freq);

    const auto sr = res().make_ctx();
    const auto d_dirty = sr.stage(core::host_span3d<const float>(sc.dirty.data(), n_freq, kNrow, kNcol));
    const auto d_jn = sr.stage(core::host_span3d<const float>(jn_image.data(), n_freq, kNrow, kNcol));
    const auto d_w = sr.stage(core::host_span1d<const float>(weights.data(), n_freq));
    const auto d_xdes = sr.stage(core::host_span2d<const float>(sc.xdes.data(), n_freq, 2));
    auto d_compact = sr.stage(core::host_span1d<float>(compact.data(), 2));
    auto d_per_chan = sr.stage(core::host_span1d<float>(per_chan.data(), n_freq));
    common::fit_signed_log(sr, d_dirty, d_jn, d_w, d_xdes, peak_,
                           static_cast<float>(target.value_or(band_weighted_mean(w_, y))), static_cast<float>(rms), {},
                           d_compact, d_per_chan);
    sr.unstage(d_compact, compact.data());
    sr.unstage(d_per_chan, per_chan.data());
    sr.wait();
    return {compact, per_chan};
  }

  static void expect_component(const std::vector<float>& got, double flux, double alpha)
  {
    EXPECT_NEAR(got.at(0), flux, 1e-5 * std::abs(flux));
    EXPECT_NEAR(got.at(1), alpha, 1e-4);
  }
};

TEST_F(FitSignedLog, MatchesDDFacet)
{
  const std::vector<double> bright = {0.0310, 0.0262, 0.0204, 0.0161};
  const std::vector<double> faint = {0.0009, 0.0011, 0.0004, 0.0005};
  const std::vector<double> negative = {-0.0040, -0.0031, -0.0033, -0.0012};
  const std::vector<double> positive = {0.0040, 0.0031, 0.0033, 0.0012};

  expect_component(run(bright, beam_jn_).first, 0.0289847, -1.017988);
  // Below the arcsinh scale the prior (-0.7) takes over.
  expect_component(run(faint, beam_jn_).first, 0.0008797278, -0.773428);
  // A high local noise raises the scale, so the same bright pixel leans on the prior too.
  expect_component(run(bright, beam_jn_, std::nullopt, /*rms=*/0.01).first, 0.02908844, -0.8452515);
  expect_component(run(negative, beam_jn_, std::nullopt, /*rms=*/4e-4).first, -0.003572051, -1.109212);
  // The peak of a smoothed residual, 3x the pixel: same spectrum, 3x the flux.
  expect_component(run(positive, beam_jn_, 3.0 * band_weighted_mean(w_, positive), /*rms=*/4e-4).first, 0.01071615,
                   -1.109212);
}

TEST_F(FitSignedLog, RecoversABrightPowerLaw)
{
  for (const double flux : {5.0, -5.0})
    for (const double alpha : {-1.6, -0.7, 0.4}) {
      const auto y = power_law(flux, alpha, beam_jn_);
      const auto [compact, per_chan] = run(y, beam_jn_);
      EXPECT_NEAR(compact.at(0), flux, 1e-3 * std::abs(flux));
      EXPECT_NEAR(compact.at(1), alpha, 1e-3);
      for (std::size_t f = 0; f < y.size(); ++f) EXPECT_NEAR(per_chan.at(f), y.at(f), 1e-3 * std::abs(flux));
    }
}

// What the minor cycle relies on: the cube and the mean residual drop by the same amount.
TEST_F(FitSignedLog, ComponentAlwaysCarriesTheTarget)
{
  const std::vector<double> pixel = {0.0040, 0.0031, 0.0033, 0.0012};
  const std::vector<double> mixed = {0.0040, -0.0031, 0.0033, -0.0012};
  for (const auto& y : {pixel, mixed})
    for (const double target : {2e-4, 3e-3, 0.05, -2e-4, -0.05})
      EXPECT_NEAR(band_weighted_mean(w_, run(y, beam_jn_, target).second), target, 1e-6 * std::abs(target))
          << "target " << target;
}

// Bands of both signs, or a pixel of the other sign than the peak: no spectrum to go by, so a flat one.
TEST_F(FitSignedLog, UnusablePixelGivesAFlatSpectrum)
{
  double mean_beam = 0.0;
  for (std::size_t f = 0; f < w_.size(); ++f) mean_beam += w_.at(f) * std::sqrt(beam_jn_.at(f));

  expect_component(run({0.0040, -0.0031, 0.0033, -0.0012}, beam_jn_, 0.002).first, 0.002 / mean_beam, 0.0);
  expect_component(run({0.0040, 0.0031, 0.0033, 0.0012}, beam_jn_, -0.002).first, -0.002 / mean_beam, 0.0);
}

// A band the beam has suppressed holds only noise, and dividing by the beam blows it up. It must not reach the fit.
TEST_F(FitSignedLog, BandWithoutBeamIsIgnored)
{
  const std::vector<double> jn = {0.9, 0.7, 0.55, 1e-8};
  auto y = power_law(5.0, -1.2, jn);
  y.at(3) = -0.3;
  const auto [compact, per_chan] = run(y, jn, band_weighted_mean(w_, power_law(5.0, -1.2, jn)));
  EXPECT_NEAR(compact.at(0), 5.0, 5e-3);
  EXPECT_NEAR(compact.at(1), -1.2, 2e-3);
  EXPECT_LT(std::abs(per_chan.at(3)), 1e-3);
}
