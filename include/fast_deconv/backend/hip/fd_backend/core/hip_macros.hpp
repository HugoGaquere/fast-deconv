#pragma once

#include <hip/hip_runtime_api.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace fast_deconv::detail {

inline void check_hip(hipError_t err, const char* func, const char* file, int line)
{
  if (err != hipSuccess)
    throw std::runtime_error(std::string("HIP error at ") + file + ":" + std::to_string(line) + ": " +
                             hipGetErrorString(err) + " (" + func + ")");
}

inline void report_hip(hipError_t err, const char* func, const char* file, int line) noexcept
{
  if (err != hipSuccess)
    std::cerr << "HIP error at " << file << ":" << line << ": " << hipGetErrorString(err) << " (" << func << ")"
              << std::endl;
}

}  // namespace fast_deconv::detail

/// Throws std::runtime_error naming the call and its site when @p val is not hipSuccess.
#define CHECK_HIP(val) ::fast_deconv::detail::check_hip((val), #val, __FILE__, __LINE__)

/// CHECK_HIP for destructors and noexcept paths: a throw there would terminate, so the error is only reported.
#define REPORT_HIP(val) ::fast_deconv::detail::report_hip((val), #val, __FILE__, __LINE__)
