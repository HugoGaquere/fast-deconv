#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <fd_backend/core/hip_macros.hpp>

namespace fast_deconv::core {

/**
 * @brief Owns the device and its memory pool.
 *
 * One per device; hands its pool to every exec_ctx created from it.
 */
class exec_resources_impl {
 public:
  explicit exec_resources_impl(std::uint8_t device) : device(device), memory_pool(make_memory_pool(device)) {}

  exec_resources_impl(const exec_resources_impl&) = delete;
  exec_resources_impl& operator=(const exec_resources_impl&) = delete;
  exec_resources_impl(exec_resources_impl&&) = delete;
  exec_resources_impl& operator=(exec_resources_impl&&) = delete;

  ~exec_resources_impl() { REPORT_HIP(hipMemPoolDestroy(memory_pool)); }

  /// Bytes currently allocated by user code (live working set).
  std::uint64_t pool_used_bytes() const
  {
    std::uint64_t v = 0;
    CHECK_HIP(hipMemPoolGetAttribute(memory_pool, hipMemPoolAttrUsedMemCurrent, &v));
    return v;
  }

  /// Bytes the pool holds from the driver: live working set plus idle, reusable blocks.
  std::uint64_t pool_reserved_bytes() const
  {
    std::uint64_t v = 0;
    CHECK_HIP(hipMemPoolGetAttribute(memory_pool, hipMemPoolAttrReservedMemCurrent, &v));
    return v;
  }

  /// Highest pool_used_bytes() since the pool was created.
  std::uint64_t pool_peak_used_bytes() const
  {
    std::uint64_t v = 0;
    CHECK_HIP(hipMemPoolGetAttribute(memory_pool, hipMemPoolAttrUsedMemHigh, &v));
    return v;
  }

  /// Returns every idle block to the driver; frees still pending on a stream are not idle yet.
  void trim() const { CHECK_HIP(hipMemPoolTrimTo(memory_pool, 0)); }

  std::uint8_t device{};
  hipMemPool_t memory_pool{};

 private:
  static hipMemPool_t make_memory_pool(std::uint8_t device)
  {
    hipMemPoolProps pool_props{};
    pool_props.allocType = hipMemAllocationTypePinned;    // non-migratable device memory
    pool_props.handleTypes = hipMemHandleTypeNone;        // no inter-process sharing
    pool_props.location.type = hipMemLocationTypeDevice;  // memory lives on the GPU
    pool_props.location.id = device;                      // GPU to allocate on
    hipMemPool_t pool{};
    CHECK_HIP(hipMemPoolCreate(&pool, &pool_props));

    // Never release freed blocks back to the driver except on trim(): they stay in the pool for reuse.
    std::uint64_t threshold = UINT64_MAX;
    CHECK_HIP(hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &threshold));
    return pool;
  }
};

/**
 * @brief The HIP exec_ctx: a stream, and stream-ordered allocation from the owning pool.
 *
 * Members are public because the kernel launches in the .hip files need the stream.
 */
class exec_ctx_impl {
 public:
  /// Backend memory lives on the device, so stage() must really copy.
  static constexpr bool host_resident = false;

  explicit exec_ctx_impl(const exec_resources_impl& res) : device(res.device), memory_pool(res.memory_pool)
  {
    CHECK_HIP(hipSetDevice(device));
    CHECK_HIP(hipStreamCreateWithFlags(&hip_stream, hipStreamDefault));
  }

  exec_ctx_impl(const exec_ctx_impl&) = delete;
  exec_ctx_impl& operator=(const exec_ctx_impl&) = delete;
  exec_ctx_impl(exec_ctx_impl&&) = delete;
  exec_ctx_impl& operator=(exec_ctx_impl&&) = delete;

  ~exec_ctx_impl()
  {
    REPORT_HIP(hipStreamSynchronize(hip_stream));
    REPORT_HIP(hipStreamDestroy(hip_stream));
  }

  void* alloc_bytes(std::uint64_t num_bytes) const
  {
    void* ptr = nullptr;
    CHECK_HIP(hipMallocFromPoolAsync(&ptr, num_bytes, memory_pool, hip_stream));
    return ptr;
  }

  void free_bytes(void* ptr) const noexcept
  {
    if (ptr != nullptr) REPORT_HIP(hipFreeAsync(ptr, hip_stream));
  }

  // hipMemcpyDefault: unified addressing infers the direction from the pointers.
  void copy_bytes(void* dst, const void* src, std::uint64_t num_bytes) const
  {
    CHECK_HIP(hipMemcpyAsync(dst, src, num_bytes, hipMemcpyDefault, hip_stream));
  }

  void zero_bytes(void* dst, std::uint64_t num_bytes) const
  {
    CHECK_HIP(hipMemsetAsync(dst, 0, num_bytes, hip_stream));
  }

  void wait() const { CHECK_HIP(hipStreamSynchronize(hip_stream)); }

  hipStream_t hip_stream{};
  std::uint8_t device{};
  hipMemPool_t memory_pool{};
};

}  // namespace fast_deconv::core
