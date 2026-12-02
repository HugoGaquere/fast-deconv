#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <fast_deconv/core/dims.hpp>
#include <fast_deconv/core/host_memory_types.hpp>
#include <fast_deconv/core/index.hpp>
#include <memory>
#include <random>
#include <utility>
#include <vector>

namespace fast_deconv::bench {

inline constexpr std::uint32_t kDefaultSeed = 42u;

inline std::vector<float> default_scale_sigmas() { return {0.0f, 2.0f, 5.0f, 10.0f}; }
inline std::vector<float> default_scale_bias() { return {1.0f, 0.85f, 0.7f, 0.55f}; }

namespace rng {

inline constexpr double kTwoPi = 6.283185307179586476925286766559;
inline constexpr double kInv2Pow32 = 1.0 / 4294967296.0;

inline float uniform01(std::mt19937& gen) { return static_cast<float>(static_cast<double>(gen()) * kInv2Pow32); }

inline float uniform(std::mt19937& gen, float lo, float hi) { return lo + (hi - lo) * uniform01(gen); }

inline float normal01(std::mt19937& gen)
{
  const double u1 = (static_cast<double>(gen()) + 1.0) * kInv2Pow32;
  const double u2 = static_cast<double>(gen()) * kInv2Pow32;
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2));
}

}  // namespace rng

/// Allocates a row-major owning host container backed by std::unique_ptr<T[]> (works for bool too).
template <typename T, std::integral... Exts>
  requires(sizeof...(Exts) > 0)
core::host_mdcontainer<T, sizeof...(Exts)> make_host_cont(Exts... exts)
{
  const core::dims<sizeof...(Exts)> d(core::narrow<std::int64_t>(exts)...);
  std::int64_t n = 1;
  for (std::size_t i = 0; i < sizeof...(Exts); ++i) n *= d.extent(i);
  auto storage = std::make_unique<T[]>(core::narrow<std::size_t>(n));
  T* ptr = storage.get();
  return core::host_mdcontainer<T, sizeof...(Exts)>(ptr, std::move(storage), d);
}

/// Deterministic 2D residual: Gaussian noise plus planted point and extended Gaussian sources.
inline core::host_cont2d<float> make_residual_2d(std::int64_t nrow, std::int64_t ncol,
                                                 std::uint32_t seed = kDefaultSeed)
{
  auto img = make_host_cont<float>(nrow, ncol);
  std::mt19937 gen(seed);

  float* data = img.data_handle();
  const std::int64_t n = nrow * ncol;
  for (std::int64_t i = 0; i < n; ++i) data[i] = 0.05f * rng::normal01(gen);

  // Plant a modest set of synthetic point and extended sources inside the interior.
  const std::int64_t margin_r = std::max<std::int64_t>(1, nrow / 8);
  const std::int64_t margin_c = std::max<std::int64_t>(1, ncol / 8);
  for (int s = 0; s < 16; ++s) {
    const std::int64_t sr = margin_r + static_cast<std::int64_t>(rng::uniform01(gen) * (nrow - 2 * margin_r));
    const std::int64_t sc = margin_c + static_cast<std::int64_t>(rng::uniform01(gen) * (ncol - 2 * margin_c));
    const float amp = rng::uniform(gen, 1.0f, 5.0f);
    const float sigma = (s % 4 == 0) ? 0.0f : (1.5f * static_cast<float>(s % 4));
    if (sigma == 0.0f) {
      img(sr, sc) += amp;
    } else {
      const std::int64_t rad = std::min<std::int64_t>(static_cast<std::int64_t>(std::ceil(3.0f * sigma)), 20);
      const float inv_2s2 = 0.5f / (sigma * sigma);
      const std::int64_t r0 = std::max<std::int64_t>(0, sr - rad);
      const std::int64_t r1 = std::min(nrow - 1, sr + rad);
      const std::int64_t c0 = std::max<std::int64_t>(0, sc - rad);
      const std::int64_t c1 = std::min(ncol - 1, sc + rad);
      for (std::int64_t r = r0; r <= r1; ++r) {
        const float dr = static_cast<float>(r - sr);
        for (std::int64_t c = c0; c <= c1; ++c) {
          const float dc = static_cast<float>(c - sc);
          img(r, c) += amp * std::exp(-(dr * dr + dc * dc) * inv_2s2);
        }
      }
    }
  }
  return img;
}

/// Deterministic 3D residual cube (n_freq, nrow, ncol) with per-source spectral slopes.
inline core::host_cont3d<float> make_residual_cube(std::int64_t n_freq, std::int64_t nrow, std::int64_t ncol,
                                                   std::uint32_t seed = kDefaultSeed)
{
  auto cube = make_host_cont<float>(n_freq, nrow, ncol);
  const auto base = make_residual_2d(nrow, ncol, seed);
  std::mt19937 gen(seed + 1u);

  for (std::int64_t f = 0; f < n_freq; ++f) {
    const float nu = (n_freq > 1) ? (0.85f + 0.30f * static_cast<float>(f) / static_cast<float>(n_freq - 1)) : 1.0f;
    const float spec = std::pow(nu, -0.7f);
    for (std::int64_t r = 0; r < nrow; ++r) {
      for (std::int64_t c = 0; c < ncol; ++c) {
        cube(f, r, c) = spec * base(r, c) + 0.01f * rng::normal01(gen);
      }
    }
  }
  return cube;
}

/// Synthetic normalized 2D PSF centered at (psf_h / 2, psf_w / 2) with main lobe and damped sidelobes.
inline core::host_cont2d<float> make_psf_2d(std::int64_t psf_h, std::int64_t psf_w, float sigma_main = 2.5f)
{
  auto psf = make_host_cont<float>(psf_h, psf_w);
  const std::int64_t cr = psf_h / 2;
  const std::int64_t cc = psf_w / 2;
  const float inv_2s2 = 0.5f / (sigma_main * sigma_main);
  const float inv_2w2 = 0.5f / ((6.0f * sigma_main) * (6.0f * sigma_main));

  for (std::int64_t r = 0; r < psf_h; ++r) {
    const float dr = static_cast<float>(r - cr);
    for (std::int64_t c = 0; c < psf_w; ++c) {
      const float dc = static_cast<float>(c - cc);
      const float r2 = dr * dr + dc * dc;
      const float rad = std::sqrt(r2);
      const float main_lobe = std::exp(-r2 * inv_2s2);
      const float sidelobe = 0.08f * std::cos(rad * 0.6f) * std::exp(-r2 * inv_2w2);
      psf(r, c) = main_lobe + sidelobe;
    }
  }
  const float peak = psf(cr, cc);
  if (peak > 0.0f) {
    const float inv_peak = 1.0f / peak;
    float* ptr = psf.data_handle();
    for (std::int64_t i = 0; i < psf_h * psf_w; ++i) ptr[i] *= inv_peak;
  }
  return psf;
}

/// Per-frequency 3D PSF cube (n_freq, psf_h, psf_w) with frequency-scaled beam widths.
inline core::host_cont3d<float> make_psf_cube(std::int64_t n_freq, std::int64_t psf_h, std::int64_t psf_w,
                                              float base_sigma = 2.5f)
{
  auto cube = make_host_cont<float>(n_freq, psf_h, psf_w);
  for (std::int64_t f = 0; f < n_freq; ++f) {
    const float scale = (n_freq > 1) ? (1.15f - 0.30f * static_cast<float>(f) / static_cast<float>(n_freq - 1)) : 1.0f;
    const auto plane = make_psf_2d(psf_h, psf_w, base_sigma * scale);
    std::copy_n(plane.data_handle(), psf_h * psf_w, cube.data_handle() + f * psf_h * psf_w);
  }
  return cube;
}

/// Multi-facet 4D PSF tensor (n_facets, n_freq, psf_h, psf_w).
inline core::host_cont4d<float> make_psf_facets(std::int64_t n_facets, std::int64_t n_freq, std::int64_t psf_h,
                                                std::int64_t psf_w, float base_sigma = 2.5f)
{
  auto psfs = make_host_cont<float>(n_facets, n_freq, psf_h, psf_w);
  const std::int64_t facet_elems = n_freq * psf_h * psf_w;
  for (std::int64_t fac = 0; fac < n_facets; ++fac) {
    const float sigma = base_sigma * (1.0f + 0.05f * static_cast<float>(fac));
    const auto cube = make_psf_cube(n_freq, psf_h, psf_w, sigma);
    std::copy_n(cube.data_handle(), facet_elems, psfs.data_handle() + fac * facet_elems);
  }
  return psfs;
}

/// Uniform band weights summing to 1.0.
inline core::host_cont1d<float> make_weights_freq(std::int64_t n_freq)
{
  auto w = make_host_cont<float>(n_freq);
  const float val = 1.0f / static_cast<float>(n_freq);
  std::fill_n(w.data_handle(), n_freq, val);
  return w;
}

/// Vandermonde spectral basis (n_freq, n_order) evaluated at linearly spaced nu/nu0 in [0.85, 1.15].
inline core::host_cont2d<float> make_xdes(std::int64_t n_freq, std::int64_t n_order)
{
  auto xdes = make_host_cont<float>(n_freq, n_order);
  for (std::int64_t f = 0; f < n_freq; ++f) {
    const float nu = (n_freq > 1) ? (0.85f + 0.30f * static_cast<float>(f) / static_cast<float>(n_freq - 1)) : 1.0f;
    float p = 1.0f;
    for (std::int64_t o = 0; o < n_order; ++o) {
      xdes(f, o) = p;
      p *= nu;
    }
  }
  return xdes;
}

/// Smooth near-unity Jones normalization cube (n_freq, nrow, ncol).
inline core::host_cont3d<float> make_jones_norm(std::int64_t n_freq, std::int64_t nrow, std::int64_t ncol)
{
  auto jones = make_host_cont<float>(n_freq, nrow, ncol);
  std::fill_n(jones.data_handle(), n_freq * nrow * ncol, 1.0f);
  return jones;
}

/// Realistic external mask (true = masked out): masked outer border plus random islands.
inline core::host_cont2d<bool> make_mask_2d(std::int64_t nrow, std::int64_t ncol, float masked_fraction = 0.1f,
                                            std::uint32_t seed = kDefaultSeed)
{
  auto mask = make_host_cont<bool>(nrow, ncol);
  std::mt19937 gen(seed);
  const std::int64_t border_r = nrow / 32;
  const std::int64_t border_c = ncol / 32;
  for (std::int64_t r = 0; r < nrow; ++r) {
    const bool r_border = (r < border_r) || (r >= nrow - border_r);
    for (std::int64_t c = 0; c < ncol; ++c) {
      const bool c_border = (c < border_c) || (c >= ncol - border_c);
      mask(r, c) = r_border || c_border || (rng::uniform01(gen) < masked_fraction);
    }
  }
  return mask;
}

/// Sparse binary seed image (nrow, ncol) with @p n_points set pixels (for morphology dilation).
inline core::host_cont2d<bool> make_sparse_mask_2d(std::int64_t nrow, std::int64_t ncol, int n_points = 128,
                                                   std::uint32_t seed = kDefaultSeed)
{
  auto mask = make_host_cont<bool>(nrow, ncol);
  std::fill_n(mask.data_handle(), nrow * ncol, false);
  std::mt19937 gen(seed);
  for (int i = 0; i < n_points; ++i) {
    const auto r = static_cast<std::int64_t>(rng::uniform01(gen) * static_cast<float>(nrow));
    const auto c = static_cast<std::int64_t>(rng::uniform01(gen) * static_cast<float>(ncol));
    mask(std::min(r, nrow - 1), std::min(c, ncol - 1)) = true;
  }
  return mask;
}

/// Circular disk structuring element inside a (se_size, se_size) plane (mimics a PSF FWHM mask).
inline core::host_cont2d<bool> make_structuring_element(std::int64_t se_size)
{
  auto se = make_host_cont<bool>(se_size, se_size);
  const float center = 0.5f * static_cast<float>(se_size - 1);
  const float rad2 = (0.5f * static_cast<float>(se_size)) * (0.5f * static_cast<float>(se_size));
  for (std::int64_t r = 0; r < se_size; ++r) {
    const float dr = static_cast<float>(r) - center;
    for (std::int64_t c = 0; c < se_size; ++c) {
      const float dc = static_cast<float>(c) - center;
      se(r, c) = (dr * dr + dc * dc) <= rad2;
    }
  }
  return se;
}

/// Per-scale boolean mask cube (n_scales, nrow, ncol) for combine_scale_masks.
inline core::host_cont3d<bool> make_scale_masks(std::int64_t n_scales, std::int64_t nrow, std::int64_t ncol,
                                                std::uint32_t seed = kDefaultSeed)
{
  auto masks = make_host_cont<bool>(n_scales, nrow, ncol);
  const std::int64_t plane = nrow * ncol;
  for (std::int64_t s = 0; s < n_scales; ++s) {
    const auto m = make_mask_2d(nrow, ncol, 0.25f, seed + static_cast<std::uint32_t>(s));
    std::copy_n(m.data_handle(), plane, masks.data_handle() + s * plane);
  }
  return masks;
}

/// Spatial facet map partitioning (nrow, ncol) into a grid of @p n_facets facets.
inline core::host_cont2d<int> make_map_pixel_facet(std::int64_t nrow, std::int64_t ncol, int n_facets = 1)
{
  auto map = make_host_cont<int>(nrow, ncol);
  const int grid = std::max(1, static_cast<int>(std::round(std::sqrt(static_cast<double>(n_facets)))));
  for (std::int64_t r = 0; r < nrow; ++r) {
    const int gr = std::min(grid - 1, static_cast<int>(r * grid / nrow));
    for (std::int64_t c = 0; c < ncol; ++c) {
      const int gc = std::min(grid - 1, static_cast<int>(c * grid / ncol));
      map(r, c) = std::min(n_facets - 1, gr * grid + gc);
    }
  }
  return map;
}

struct component_history {
  std::vector<core::index2d> coords;
  std::vector<int> scales;
};

/// Synthetic component history spread across scales for build_auto_mask benchmarks.
inline component_history make_component_history(std::int64_t nrow, std::int64_t ncol, int n_scales,
                                                int n_components = 200, std::uint32_t seed = kDefaultSeed)
{
  component_history hist;
  hist.coords.reserve(static_cast<std::size_t>(n_components));
  hist.scales.reserve(static_cast<std::size_t>(n_components));
  std::mt19937 gen(seed);
  for (int i = 0; i < n_components; ++i) {
    const auto r = static_cast<std::int64_t>(rng::uniform01(gen) * static_cast<float>(nrow));
    const auto c = static_cast<std::int64_t>(rng::uniform01(gen) * static_cast<float>(ncol));
    hist.coords.push_back({std::min(r, nrow - 1), std::min(c, ncol - 1)});
    hist.scales.push_back(i % n_scales);
  }
  return hist;
}

}  // namespace fast_deconv::bench
