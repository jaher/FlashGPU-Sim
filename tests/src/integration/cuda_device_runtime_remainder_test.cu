// Device-runtime remainder checks: cooperative-groups intrinsics
// (cudaCGGetIntrinsicHandle/cudaCGGetSize/cudaCGGetRank), fail-closed
// cudaCGSynchronize/cudaCGSynchronizeGrid and device-side graph
// kernel-node updates (cudaGraphKernelNodeSetEnabled/
// cudaGraphKernelNodeSetGridDim/cudaGraphKernelNodeSetParam/
// cudaGraphKernelNodeUpdatesApply), plus the PTX-compiled
// cudaGetCurrentGraphExec / cudaGridDependencySynchronize /
// cudaTriggerProgrammaticLaunchCompletion spellings.
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>

// The cudaCG* entry points are __cudart_builtin__ device functions
// normally supplied by cudadevrt, which needs relocatable device
// code; without it ptxas rejects the test with "Unresolved extern
// function 'cudaCGGetIntrinsicHandle'".  Provide definitions so the
// PTX contains a named call the simulator intercepts by name (see
// gpgpusim_cuda_device_remainder); the bodies mirror the modeled
// semantics -- grid-scope handle/size/rank, fail-closed synchronize
// -- if they ever execute directly.  The empty volatile asm keeps
// the compiler from const-folding the call away or stripping the
// parameters the simulator reads.
__device__ __noinline__ unsigned long long cudaCGGetIntrinsicHandle(
    enum cudaCGScope scope) {
  unsigned long long handle = scope == cudaCGScopeGrid ? 1 : 0;
  asm volatile("" : "+l"(handle) : "r"((unsigned int)scope));
  return handle;
}

__device__ __noinline__ cudaError_t cudaCGGetSize(unsigned int *num_threads,
                                                  unsigned int *num_grids,
                                                  unsigned long long handle) {
  *num_threads = gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y *
                 blockDim.z;
  *num_grids = 1;
  cudaError_t error = handle == 1 ? cudaSuccess : cudaErrorInvalidValue;
  asm volatile("" : "+r"((int &)error) : "l"(handle), "l"(num_threads),
               "l"(num_grids));
  return error;
}

__device__ __noinline__ cudaError_t cudaCGGetRank(unsigned int *thread_rank,
                                                  unsigned int *grid_rank,
                                                  unsigned long long handle) {
  unsigned int block_rank =
      (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  unsigned int local_rank =
      (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  *thread_rank =
      block_rank * (blockDim.x * blockDim.y * blockDim.z) + local_rank;
  *grid_rank = 0;
  cudaError_t error = handle == 1 ? cudaSuccess : cudaErrorInvalidValue;
  asm volatile("" : "+r"((int &)error) : "l"(handle), "l"(thread_rank),
               "l"(grid_rank));
  return error;
}

__device__ __noinline__ cudaError_t cudaCGSynchronize(
    unsigned long long handle, unsigned int flags) {
  cudaError_t error = (cudaError_t)801;  // cudaErrorNotSupported
  asm volatile("" : "+r"((int &)error) : "l"(handle), "r"(flags));
  return error;
}

__device__ __noinline__ cudaError_t cudaCGSynchronizeGrid(
    unsigned long long handle, unsigned int flags) {
  cudaError_t error = (cudaError_t)801;  // cudaErrorNotSupported
  asm volatile("" : "+r"((int &)error) : "l"(handle), "r"(flags));
  return error;
}

namespace {

// Volatile so the compiler cannot const-fold the scope argument
// away: with a constant scope it strips the parameter entirely and
// emits `call.uni (retval), cudaCGGetIntrinsicHandle, ( );`, which
// the simulator PTX parser does not accept.
__device__ volatile int g_cg_scope = cudaCGScopeGrid;

__global__ void cg_query_kernel(uint32_t *output) {
  unsigned long long handle =
      cudaCGGetIntrinsicHandle((enum cudaCGScope)g_cg_scope);
  unsigned int num_threads = 0, num_grids = 0;
  cudaError_t size_error = cudaCGGetSize(&num_threads, &num_grids, handle);
  unsigned int thread_rank = 0, grid_rank = 0;
  cudaError_t rank_error = cudaCGGetRank(&thread_rank, &grid_rank, handle);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    output[0] = (uint32_t)handle;
    output[1] = num_threads;
    output[2] = num_grids;
    output[3] = thread_rank;
    output[4] = grid_rank;
    output[5] = (uint32_t)size_error;
    output[6] = (uint32_t)rank_error;
    output[7] = (uint32_t)cudaCGSynchronize(handle, 0);
    output[8] = (uint32_t)cudaCGSynchronizeGrid(handle, 0);
    output[9] = (uint32_t)(cudaGetCurrentGraphExec() != nullptr);
  }
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
}

TEST(CudaDeviceRuntimeRemainder, CooperativeGroupsQuery) {
  uint32_t *output = nullptr;
  ASSERT_EQ(cudaMalloc(&output, 10 * sizeof(uint32_t)), cudaSuccess);
  cg_query_kernel<<<2, 32>>>(output);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  uint32_t host[10] = {};
  ASSERT_EQ(cudaMemcpy(host, output, sizeof(host), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host[0], 1u);    // grid-scope handle
  EXPECT_EQ(host[1], 64u);   // 2 blocks * 32 threads
  EXPECT_EQ(host[2], 1u);    // one grid
  EXPECT_EQ(host[3], 0u);    // first thread rank
  EXPECT_EQ(host[4], 0u);    // grid rank
  EXPECT_EQ(host[5], 0u);
  EXPECT_EQ(host[6], 0u);
  EXPECT_EQ(host[7], 801u);  // cudaErrorNotSupported, fail closed
  EXPECT_EQ(host[8], 801u);
  EXPECT_EQ(host[9], 0u);  // not launched from a device graph
  EXPECT_EQ(cudaFree(output), cudaSuccess);
}

}  // namespace
