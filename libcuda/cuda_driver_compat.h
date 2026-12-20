// Driver-API types newer than the vendored libcuda/cuda_api.h (which
// predates them and shares its include guard with <cuda.h>, so the
// system driver header cannot be included after it).  These are the
// public ABI shapes from the CUDA 12/13 driver header: opaque handles
// are pointers, and the structs aliased to their runtime counterparts
// are field-identical to them.  Guarded so a future vendored header
// that provides them wins.
#ifndef FLASH_CUDA_DRIVER_COMPAT_H
#define FLASH_CUDA_DRIVER_COMPAT_H

#if !defined(CUDA_VERSION) || (CUDA_VERSION < 11020)
typedef struct CUmemPoolHandle_st *CUmemoryPool;
typedef struct cudaMemPoolPtrExportData CUmemPoolPtrExportData;
#endif
#if !defined(CUDA_VERSION) || (CUDA_VERSION < 11010)
typedef struct cudaArraySparseProperties CUDA_ARRAY_SPARSE_PROPERTIES;
typedef struct cudaArrayMemoryRequirements CUDA_ARRAY_MEMORY_REQUIREMENTS;
typedef struct CUarrayMapInfo_st CUarrayMapInfo;
#endif
#if !defined(CUDA_VERSION) || (CUDA_VERSION < 12000)
typedef struct CUmemDecompressParams_st CUmemDecompressParams;
typedef struct cudaMemcpyAttributes CUmemcpyAttributes;
typedef struct cudaMemcpy3DBatchOp CUDA_MEMCPY3D_BATCH_OP;
#endif
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 13000)
// cudaAtomicOperation arrived with the CUDA 13 runtime header; the
// entry points taking it only read the values as integers.
enum cudaAtomicOperation : int;
#endif
typedef enum cudaAtomicOperation CUatomicOperation;
#if !defined(CUDA_VERSION) || (CUDA_VERSION < 11040)
typedef enum CUexecAffinityType_enum {
  CU_EXEC_AFFINITY_TYPE_SM_COUNT = 0,
  CU_EXEC_AFFINITY_TYPE_MAX = 0x7fffffff
} CUexecAffinityType;
typedef struct CUexecAffinitySmCount_st {
  unsigned int val;
} CUexecAffinitySmCount;
typedef struct CUexecAffinityParam_st {
  CUexecAffinityType type;
  union {
    CUexecAffinitySmCount smCount;
  } param;
} CUexecAffinityParam;
#endif
#if !defined(CUDA_VERSION) || (CUDA_VERSION < 12050)
typedef struct CUasyncCallbackEntry_st *CUasyncCallbackHandle;
struct CUasyncNotificationInfo_st;
typedef void (*CUasyncCallback)(struct CUasyncNotificationInfo_st *info,
                                void *userData,
                                CUasyncCallbackHandle callback);
#endif

// Runtime entry points called from the .inc translation-unit fragments
// before their definitions later in cuda_runtime_api.cc (the runtime
// header itself is intentionally not included there).
extern "C" {
cudaError_t cudaGetSymbolAddress(void **devPtr, const char *symbol);
cudaError_t cudaGetSymbolSize(size_t *size, const char *symbol);
}

#endif  // FLASH_CUDA_DRIVER_COMPAT_H
