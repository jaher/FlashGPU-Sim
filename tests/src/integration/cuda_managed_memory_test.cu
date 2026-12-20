// Managed (unified) memory tests: cudaMallocManaged host/device coherence,
// back-to-back kernels, cudaMemPrefetchAsync, cudaMemAdvise,
// cudaMemRangeGetAttribute(s), cudaPointerGetAttributes.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace {
__global__ void managed_add(int *data, int n, int delta) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) data[i] += delta;
}

// CUDA 13 replaced the int-device forms of cudaMemPrefetchAsync and
// cudaMemAdvise with cudaMemLocation forms; spell both through
// helpers so the test builds against either toolkit.
cudaError_t mem_prefetch(const void *ptr, size_t count, int device,
                         cudaStream_t stream) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
  cudaMemLocation location{};
  if (device == cudaCpuDeviceId) {
    location.type = cudaMemLocationTypeHost;
    location.id = 0;
  } else {
    location.type = cudaMemLocationTypeDevice;
    location.id = device;
  }
  return cudaMemPrefetchAsync(ptr, count, location, 0, stream);
#else
  return cudaMemPrefetchAsync(ptr, count, device, stream);
#endif
}

cudaError_t mem_advise(const void *ptr, size_t count,
                       cudaMemoryAdvise advice, int device) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
  cudaMemLocation location{};
  if (device == cudaCpuDeviceId) {
    location.type = cudaMemLocationTypeHost;
    location.id = 0;
  } else {
    location.type = cudaMemLocationTypeDevice;
    location.id = device;
  }
  return cudaMemAdvise(ptr, count, advice, location);
#else
  return cudaMemAdvise(ptr, count, advice, device);
#endif
}
}  // namespace

TEST(CudaManagedMemoryTest, HostWriteKernelReadBack) {
  constexpr int N = 128;
  int *data = nullptr;
  ASSERT_EQ(cudaMallocManaged(&data, N * sizeof(int)), cudaSuccess);
  ASSERT_NE(data, nullptr);
  for (int i = 0; i < N; i++) data[i] = i;

  managed_add<<<1, N>>>(data, N, 1000);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int i = 0; i < N; i++) EXPECT_EQ(data[i], i + 1000);

  // Host writes after synchronization are visible to the next kernel.
  data[0] = 7;
  managed_add<<<1, N>>>(data, N, 1);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(data[0], 8);
  EXPECT_EQ(data[1], 1002);

  ASSERT_EQ(cudaFree(data), cudaSuccess);
}

TEST(CudaManagedMemoryTest, BackToBackKernelsSeeUpdates) {
  constexpr int N = 64;
  int *data = nullptr;
  ASSERT_EQ(cudaMallocManaged(&data, N * sizeof(int), cudaMemAttachHost),
            cudaSuccess);
  for (int i = 0; i < N; i++) data[i] = 0;
  // No synchronization between launches: the second kernel must observe the
  // first kernel's writes, not the stale host copy.
  managed_add<<<1, N>>>(data, N, 5);
  managed_add<<<1, N>>>(data, N, 7);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int i = 0; i < N; i++) EXPECT_EQ(data[i], 12);
  ASSERT_EQ(cudaFree(data), cudaSuccess);
}

TEST(CudaManagedMemoryTest, PrefetchAdviseAndAttributes) {
  constexpr int N = 32;
  int *data = nullptr;
  ASSERT_EQ(cudaMallocManaged(&data, N * sizeof(int)), cudaSuccess);
  for (int i = 0; i < N; i++) data[i] = i * 2;

  ASSERT_EQ(mem_advise(data, N * sizeof(int), cudaMemAdviseSetReadMostly, 0),
            cudaSuccess);
  ASSERT_EQ(mem_advise(data, N * sizeof(int),
                          cudaMemAdviseSetPreferredLocation, 0),
            cudaSuccess);
  ASSERT_EQ(mem_advise(data, N * sizeof(int), cudaMemAdviseSetAccessedBy,
                          cudaCpuDeviceId),
            cudaSuccess);

  int read_mostly = 0;
  ASSERT_EQ(cudaMemRangeGetAttribute(&read_mostly, sizeof(int),
                                     cudaMemRangeAttributeReadMostly, data,
                                     N * sizeof(int)),
            cudaSuccess);
  EXPECT_EQ(read_mostly, 1);
  int preferred = -99;
  ASSERT_EQ(cudaMemRangeGetAttribute(&preferred, sizeof(int),
                                     cudaMemRangeAttributePreferredLocation,
                                     data, N * sizeof(int)),
            cudaSuccess);
  EXPECT_EQ(preferred, 0);

  ASSERT_EQ(mem_prefetch(data, N * sizeof(int), 0, nullptr),
            cudaSuccess);
  int last_prefetch = -99;
  ASSERT_EQ(cudaMemRangeGetAttribute(&last_prefetch, sizeof(int),
                                     cudaMemRangeAttributeLastPrefetchLocation,
                                     data, N * sizeof(int)),
            cudaSuccess);
  EXPECT_EQ(last_prefetch, 0);

  managed_add<<<1, N>>>(data, N, 1);
  ASSERT_EQ(mem_prefetch(data, N * sizeof(int), cudaCpuDeviceId,
                                nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int i = 0; i < N; i++) EXPECT_EQ(data[i], i * 2 + 1);

  cudaPointerAttributes attr{};
  ASSERT_EQ(cudaPointerGetAttributes(&attr, data), cudaSuccess);
  EXPECT_EQ(attr.type, cudaMemoryTypeManaged);
  EXPECT_EQ(attr.devicePointer, static_cast<void *>(data));
  EXPECT_EQ(attr.hostPointer, static_cast<void *>(data));

  ASSERT_EQ(cudaFree(data), cudaSuccess);
}

TEST(CudaManagedMemoryTest, InvalidArguments) {
  int *data = nullptr;
  EXPECT_EQ(cudaMallocManaged(nullptr, 16), cudaErrorInvalidValue);
  EXPECT_EQ(cudaMallocManaged(reinterpret_cast<void **>(&data), 16, 0x8000),
            cudaErrorInvalidValue);
  int stack_value = 0;
  EXPECT_EQ(mem_prefetch(&stack_value, sizeof(int), 0, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(mem_advise(&stack_value, sizeof(int),
                          cudaMemAdviseSetReadMostly, 0),
            cudaErrorInvalidValue);
  ASSERT_EQ(cudaMallocManaged(&data, 64), cudaSuccess);
  EXPECT_EQ(mem_prefetch(data, 64, -5, nullptr),
            cudaErrorInvalidDevice);
  EXPECT_EQ(mem_advise(data, 4096, cudaMemAdviseSetReadMostly, 0),
            cudaErrorInvalidValue);
  ASSERT_EQ(cudaFree(data), cudaSuccess);
}
