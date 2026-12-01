#pragma once

#include <cstddef>
#include <emu/detail/mdspan_types.hpp>
#include <emu/mdcontainer.hpp>
#include <emu/mdspan.hpp>
#include <fast_deconv/core/dims.hpp>
#include <fast_deconv/core/macro.hpp>
#include <type_traits>

namespace fast_deconv::core {

/// Distinct mdspan accessor tagging HIP device pointers so host_span* and span* stay incompatible types.
template <typename ElementType>
struct hip_device_accessor {
  using offset_policy = hip_device_accessor;
  using element_type = ElementType;
  using reference = ElementType&;
  using data_handle_type = ElementType*;

  constexpr hip_device_accessor() noexcept = default;

  template <typename OtherElementType>
    requires std::is_convertible_v<OtherElementType (*)[], element_type (*)[]>
  FD_HOST_DEVICE constexpr hip_device_accessor(hip_device_accessor<OtherElementType>) noexcept
  {
  }

  FD_HOST_DEVICE constexpr data_handle_type offset(data_handle_type p, std::size_t i) const noexcept { return p + i; }

  FD_HOST_DEVICE constexpr reference access(data_handle_type p, std::size_t i) const noexcept { return p[i]; }
};

// Non-owning device views
template <typename T, std::size_t N>
using device_mdspan = emu::mdspan<T, dims<N>, emu::layout_right, hip_device_accessor<T>>;

template <typename T>
using device_span1d = device_mdspan<T, 1>;
template <typename T>
using device_span2d = device_mdspan<T, 2>;
template <typename T>
using device_span3d = device_mdspan<T, 3>;
template <typename T>
using device_span4d = device_mdspan<T, 4>;

// Owning device containers (RAII, refcounted via emu::capsule)
template <typename T, std::size_t N>
using device_mdcontainer = emu::mdcontainer<T, dims<N>, emu::layout_right, hip_device_accessor<T>>;

template <typename T>
using device_cont1d = device_mdcontainer<T, 1>;
template <typename T>
using device_cont2d = device_mdcontainer<T, 2>;
template <typename T>
using device_cont3d = device_mdcontainer<T, 3>;
template <typename T>
using device_cont4d = device_mdcontainer<T, 4>;

// Backend-resident memory for this build: device memory.
template <typename T, std::size_t N>
using mdspan = device_mdspan<T, N>;
template <typename T, std::size_t N>
using mdcontainer = device_mdcontainer<T, N>;

template <typename T>
using span1d = device_span1d<T>;
template <typename T>
using span2d = device_span2d<T>;
template <typename T>
using span3d = device_span3d<T>;
template <typename T>
using span4d = device_span4d<T>;

template <typename T>
using cont1d = device_cont1d<T>;
template <typename T>
using cont2d = device_cont2d<T>;
template <typename T>
using cont3d = device_cont3d<T>;
template <typename T>
using cont4d = device_cont4d<T>;

}  // namespace fast_deconv::core
