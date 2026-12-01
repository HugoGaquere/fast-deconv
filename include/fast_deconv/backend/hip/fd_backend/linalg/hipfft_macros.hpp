#pragma once

#include <hipfft/hipfft.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace fast_deconv::detail {

inline void check_hipfft(hipfftResult status, const char* func, const char* file, int line)
{
  if (status != HIPFFT_SUCCESS)
    throw std::runtime_error(std::string("hipFFT error at ") + file + ":" + std::to_string(line) + ": code " +
                             std::to_string(static_cast<int>(status)) + " (" + func + ")");
}

inline void report_hipfft(hipfftResult status, const char* func, const char* file, int line) noexcept
{
  if (status != HIPFFT_SUCCESS)
    std::cerr << "hipFFT error at " << file << ":" << line << ": code " << static_cast<int>(status) << " (" << func
              << ")" << std::endl;
}

}  // namespace fast_deconv::detail

/// Throws std::runtime_error naming the call and its site when @p val is not HIPFFT_SUCCESS.
#define HIPFFT_CALL(val) ::fast_deconv::detail::check_hipfft((val), #val, __FILE__, __LINE__)

/// HIPFFT_CALL for destructors: a throw there would terminate, so the error is only reported.
#define REPORT_HIPFFT(val) ::fast_deconv::detail::report_hipfft((val), #val, __FILE__, __LINE__)
