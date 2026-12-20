// This file created from cuda_runtime_api.h distributed with CUDA 1.1
// Changes Copyright 2009,  Tor M. Aamodt, Ali Bakhoda and George L. Yuan
// University of British Columbia

/*
 * cuda_runtime_api.cc
 *
 * Copyright © 2009 by Tor M. Aamodt, Wilson W. L. Fung, Ali Bakhoda,
 * George L. Yuan and the University of British Columbia, Vancouver,
 * BC V6T 1Z4, All Rights Reserved.
 *
 * THIS IS A LEGAL DOCUMENT BY DOWNLOADING GPGPU-SIM, YOU ARE AGREEING TO THESE
 * TERMS AND CONDITIONS.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNERS OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 * NOTE: The files libcuda/cuda_runtime_api.c and src/cuda-sim/cuda-math.h
 * are derived from the CUDA Toolset available from http://www.nvidia.com/cuda
 * (property of NVIDIA).  The files benchmarks/BlackScholes/ and
 * benchmarks/template/ are derived from the CUDA SDK available from
 * http://www.nvidia.com/cuda (also property of NVIDIA).  The files from
 * src/intersim/ are derived from Booksim (a simulator provided with the
 * textbook "Principles and Practices of Interconnection Networks" available
 * from http://cva.stanford.edu/books/ppin/). As such, those files are bound by
 * the corresponding legal terms and conditions set forth separately (original
 * copyright notices are left in files from these sources and where we have
 * modified a file our copyright notice appears before the original copyright
 * notice).
 *
 * Using this version of GPGPU-Sim requires a complete installation of CUDA
 * which is distributed seperately by NVIDIA under separate terms and
 * conditions.  To use this version of GPGPU-Sim with OpenCL requires a
 * recent version of NVIDIA's drivers which support OpenCL.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the University of British Columbia nor the names of
 * its contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * 4. This version of GPGPU-SIM is distributed freely for non-commercial use
 * only.
 *
 * 5. No nonprofit user may place any restrictions on the use of this software,
 * including as modified by the user, by any other authorized user.
 *
 * 6. GPGPU-SIM was developed primarily by Tor M. Aamodt, Wilson W. L. Fung,
 * Ali Bakhoda, George L. Yuan, at the University of British Columbia,
 * Vancouver, BC V6T 1Z4
 */

/*
 * Copyright 1993-2007 NVIDIA Corporation.  All rights reserved.
 *
 * NOTICE TO USER:
 *
 * This source code is subject to NVIDIA ownership rights under U.S. and
 * international Copyright laws.  Users and possessors of this source code
 * are hereby granted a nonexclusive, royalty-free license to use this code
 * in individual and commercial software.
 *
 * NVIDIA MAKES NO REPRESENTATION ABOUT THE SUITABILITY OF THIS SOURCE
 * CODE FOR ANY PURPOSE.  IT IS PROVIDED "AS IS" WITHOUT EXPRESS OR
 * IMPLIED WARRANTY OF ANY KIND.  NVIDIA DISCLAIMS ALL WARRANTIES WITH
 * REGARD TO THIS SOURCE CODE, INCLUDING ALL IMPLIED WARRANTIES OF
 * MERCHANTABILITY, NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY SPECIAL, INDIRECT, INCIDENTAL,
 * OR CONSEQUENTIAL DAMAGES, OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
 * OF USE, DATA OR PROFITS,  WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
 * OR OTHER TORTIOUS ACTION,  ARISING OUT OF OR IN CONNECTION WITH THE USE
 * OR PERFORMANCE OF THIS SOURCE CODE.
 *
 * U.S. Government End Users.   This source code is a "commercial item" as
 * that term is defined at  48 C.F.R. 2.101 (OCT 1995), consisting  of
 * "commercial computer  software"  and "commercial computer software
 * documentation" as such terms are  used in 48 C.F.R. 12.212 (SEPT 1995)
 * and is provided to the U.S. Government only as a commercial end item.
 * Consistent with 48 C.F.R.12.212 and 48 C.F.R. 227.7202-1 through
 * 227.7202-4 (JUNE 1995), all U.S. Government End Users acquire the
 * source code with only those rights set forth herein.
 *
 * Any use of this source code in individual and commercial software must
 * include, in the user documentation and internal comments to the code,
 * the above Disclaimer and U.S. Government End Users Notice.
 */

#include <mutex>
#include <assert.h>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include "ptx_image_select.h"
#include <elf.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <vector>
#ifdef OPENGL_SUPPORT
#define GL_GLEXT_PROTOTYPES
#ifdef __APPLE__
#include <GLUT/glut.h>  // Apple's version of GLUT is here
#else
#include <GL/gl.h>
#endif
#endif

#define __CUDA_RUNTIME_API_H__
// clang-format off
#include "host_defines.h"
#include "builtin_types.h"
#include "driver_types.h"
#include "cuda_api.h"
#include "cuda_driver_compat.h"
#if defined(__has_include)
#if __has_include("cudaProfiler.h")
#include "cudaProfiler.h"
#else
typedef enum CUoutput_mode_enum {
  CU_OUT_KEY_VALUE_PAIR = 0x00,
  CU_OUT_CSV = 0x01
} CUoutput_mode;
#endif
#else
#include "cudaProfiler.h"
#endif
// clang-format on
#if (CUDART_VERSION < 8000)
#include "__cudaFatFormat.h"
#endif
#include "../src/abstract_hardware_model.h"
#include "../src/cuda-sim/cuda-sim.h"
#include "../src/cuda-sim/ptx_ir.h"
#include "../src/cuda-sim/ptx_loader.h"
#include "../src/cuda-sim/ptx_parser.h"
#include "../src/gpgpu-sim/flash/tma_packed_layout.h"
#include "../src/gpgpu-sim/flash/tensormap.h"
#include "../src/gpgpu-sim/flash/sass/runtime/runtime_adapter.h"
#include "../src/gpgpu-sim/gpu-sim.h"
#include "../src/gpgpusim_entrypoint.h"
#include "../src/stream_manager.h"
#include "../src/trace.h"
#include "checkpoint_state.h"
#include "cuda_api_object.h"
#include "gpgpu_context.h"


#include <pthread.h>
#include <cstdlib>
#include <algorithm>
#include <ctime>
#include <set>
#include <type_traits>
#include <dlfcn.h>
#include <semaphore.h>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

// SST cycle
extern bool SST_Cycle();

/*DEVICE_BUILTIN*/
struct cudaArray {
  void *devPtr;
  int devPtr32;
  struct cudaChannelFormatDesc desc;
  int width;
  int height;
  int size;  // in bytes
  unsigned dimensions;
  int depth;
  unsigned flags;
  size_t pitch;
  unsigned num_levels;
  struct cudaArray **levels;
};

#if !defined(__dv)
#if defined(__cplusplus)
#define __dv(v) = v
#else /* __cplusplus */
#define __dv(v)
#endif /* __cplusplus */
#endif /* !__dv */

cudaError_t g_last_cudaError = cudaSuccess;

// Barrier address for the next cooperative launch, consumed by
// cudaLaunchInternal. cooperative_groups::grid_group::sync reads it from
// %envreg1/%envreg2 and traps when it is zero.
static unsigned long long g_pending_coop_barrier = 0;
extern "C" void erase_stream_attributes(cudaStream_t stream);
extern "C" cudaError_t alloc_coop_barrier();

// CUDA process checkpoint state for this (simulator) process.  See
// checkpoint_state.h for the transition table and model.
static flash_gpgpu_sim::checkpoint_process_state g_checkpoint_state;

static bool checkpoint_accepts_new_work() {
  return g_checkpoint_state.accepts_new_work();
}

void register_ptx_function(const char *name, function_info *impl) {
  // no longer need this
}

#if defined __APPLE__
#define __my_func__ __PRETTY_FUNCTION__
#else
#if defined __cplusplus ? __GNUC_PREREQ(2, 6) : __GNUC_PREREQ(2, 4)
#define __my_func__ __PRETTY_FUNCTION__
#else
#if defined __STDC_VERSION__ && __STDC_VERSION__ >= 199901L
#define __my_func__ __func__
#else
#define __my_func__ ((__const char *)0)
#endif
#endif
#endif

struct _cuda_device_id *gpgpu_context::GPGPUSim_Init() {
  _cuda_device_id *the_device = the_gpgpusim->the_cude_device;
  if (!the_device) {
    gpgpu_sim *the_gpu = gpgpu_ptx_sim_init_perf();

    cudaDeviceProp *prop = (cudaDeviceProp *)calloc(sizeof(cudaDeviceProp), 1);
    const gpgpu_sim_config &config = the_gpu->get_config();
    const char *device_name = config.device_name();
    snprintf(prop->name, sizeof(prop->name), "%s",
             (device_name && device_name[0]) ? device_name
                                             : g_gpgpusim_version_string);
    prop->major = the_gpu->compute_capability_major();
    prop->minor = the_gpu->compute_capability_minor();
    // Nominal product capacity from the config (e.g. 80 GiB H100 SXM);
    // legacy configs without the knob keep the historical 2 GiB.
    prop->totalGlobalMem = config.device_total_global_mem_bytes()
                               ? (size_t)config.device_total_global_mem_bytes()
                               : (size_t)0x80000000 /* 2 GiB */;
    prop->l2CacheSize = (int)config.device_l2_cache_size_bytes();
#if (CUDART_VERSION < 13000)
    prop->memoryClockRate = the_gpu->device_memory_clock_khz();
    prop->memoryBusWidth = (int)config.device_memory_bus_width_bits();
#endif
#if (CUDART_VERSION >= 11000)
    prop->maxBlocksPerMultiProcessor = the_gpu->max_blocks_per_sm();
#endif
    prop->memPitch = 0;
    if (prop->major >= 2) {
      prop->maxThreadsPerBlock = 1024;
      prop->maxThreadsDim[0] = 1024;
      prop->maxThreadsDim[1] = 1024;
    } else {
      prop->maxThreadsPerBlock = 512;
      prop->maxThreadsDim[0] = 512;
      prop->maxThreadsDim[1] = 512;
    }

    prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 0x40000000;
    prop->maxGridSize[1] = 0x40000000;
    prop->maxGridSize[2] = 0x40000000;
    prop->totalConstMem = 65536;  // 64 KiB constant memory (all CC >= 2.0)
    prop->textureAlignment = 0;
    //        * TODO: Update the .config and xml files of all GPU config files
    //        with new value of sharedMemPerBlock and regsPerBlock
    prop->sharedMemPerBlock = the_gpu->shared_mem_per_block();
#if (CUDART_VERSION > 5050)
    prop->regsPerMultiprocessor = the_gpu->num_registers_per_core();
    prop->sharedMemPerMultiprocessor = the_gpu->shared_mem_size();
#endif
#if (CUDART_VERSION >= 9000)
    prop->sharedMemPerBlockOptin = the_gpu->shared_mem_per_block_optin();
#endif
    prop->sharedMemPerBlock = the_gpu->shared_mem_per_block();
    prop->regsPerBlock = the_gpu->num_registers_per_block();
    prop->warpSize = the_gpu->wrp_size();
#if (CUDART_VERSION < 13000)
    // clockRate is the product boost clock, not the modeled core clock
    // (e.g. H100 SXM reports 1980 MHz while timing runs at 1500 MHz).
    prop->clockRate = the_gpu->device_boost_clock_khz();
#endif
#if (CUDART_VERSION >= 2010)
    prop->multiProcessorCount = the_gpu->get_config().num_shader();
#endif
#if (CUDART_VERSION >= 4000)
    prop->maxThreadsPerMultiProcessor = the_gpu->threads_per_core();
#endif
#if (CUDART_VERSION >= 11000)
    prop->maxBlocksPerMultiProcessor = the_gpu->max_cta_per_core();
#endif
    the_gpu->set_prop(prop);
    the_gpgpusim->the_cude_device = new _cuda_device_id(the_gpu);
    the_device = the_gpgpusim->the_cude_device;
  }
  start_sim_thread(1);
  return the_device;
}

CUctx_st *GPGPUSim_Context(gpgpu_context *ctx) {
  // static CUctx_st *the_context = NULL;
  CUctx_st *the_context = ctx->the_gpgpusim->the_context;
  if (the_context == NULL) {
    _cuda_device_id *the_gpu = ctx->GPGPUSim_Init();
    ctx->the_gpgpusim->the_context = new CUctx_st(the_gpu);
    the_context = ctx->the_gpgpusim->the_context;
  }
  return the_context;
}

gpgpu_context *GPGPU_Context() {
  static gpgpu_context *gpgpu_ctx = NULL;
  if (gpgpu_ctx == NULL) {
    gpgpu_ctx = new gpgpu_context();
  }
  return gpgpu_ctx;
}

void ptxinfo_data::ptxinfo_addinfo() {
  CUctx_st *context = GPGPUSim_Context(gpgpu_ctx);
  if (!get_ptxinfo_kname()) {
    /* This info is not per kernel (since CUDA 5.0 some info (e.g. gmem, and
     * cmem) is added at the beginning for the whole binary ) */
    print_ptxinfo();
    context->add_ptxinfo(get_ptxinfo());
    clear_ptxinfo();
    return;
  }
  if (!strcmp("__cuda_dummy_entry__", get_ptxinfo_kname())) {
    // this string produced by ptxas for empty ptx files (e.g., bandwidth test)
    clear_ptxinfo();
    return;
  }
  print_ptxinfo();
  context->add_ptxinfo(get_ptxinfo_kname(), get_ptxinfo());
  clear_ptxinfo();
}

extern "C" void flash_logs_append(int level, const char *message);

void cuda_not_implemented(const char *func, unsigned line) {
  {
    char log_message[512];
    snprintf(log_message, sizeof(log_message),
             "CUDA API function \"%s()\" has not been implemented yet "
             "[%s around line %u]",
             func, __FILE__, line);
    flash_logs_append(0, log_message);
  }
  fflush(stdout);
  fflush(stderr);
  printf(
      "\n\nGPGPU-Sim PTX: Execution error: CUDA API function \"%s()\" has not "
      "been implemented yet.\n"
      "                 [$GPGPUSIM_ROOT/libcuda/%s around line %u]\n\n\n",
      func, __FILE__, line);
  fflush(stdout);
  abort();
}

void announce_call(const char *func) {
  printf("\n\nGPGPU-Sim PTX: CUDA API function \"%s\" has been called.\n",
         func);
  fflush(stdout);
}

#define gpgpusim_ptx_error(msg, ...) \
  gpgpusim_ptx_error_impl(__func__, __FILE__, __LINE__, msg, ##__VA_ARGS__)
#define gpgpusim_ptx_assert(cond, msg, ...)                           \
  gpgpusim_ptx_assert_impl((cond), __func__, __FILE__, __LINE__, msg, \
                           ##__VA_ARGS__)

void gpgpusim_ptx_error_impl(const char *func, const char *file, unsigned line,
                             const char *msg, ...) {
  va_list ap;
  char buf[1024];
  va_start(ap, msg);
  vsnprintf(buf, 1024, msg, ap);
  va_end(ap);

  printf("GPGPU-Sim CUDA API: %s\n", buf);
  printf("                    [%s:%u : %s]\n", file, line, func);
  abort();
}

void gpgpusim_ptx_assert_impl(int test_value, const char *func,
                              const char *file, unsigned line, const char *msg,
                              ...) {
  va_list ap;
  char buf[1024];
  va_start(ap, msg);
  vsnprintf(buf, 1024, msg, ap);
  va_end(ap);

  if (test_value == 0) gpgpusim_ptx_error_impl(func, file, line, msg);
}

typedef std::map<unsigned, CUevent_st *> event_tracker_t;

int CUevent_st::m_next_event_uid;
event_tracker_t g_timer_events;

extern "C" __host__ cudaError_t CUDARTAPI cudaMemcpy3D(
    const struct cudaMemcpy3DParms *p);

#include "cuda_graph.inc"

// ---------------------------------------------------------------------------
// CUDA IPC and stream memory attachment.
//
// The simulator keeps all device state (functional memory, events, streams)
// inside one host process, so an IPC handle can only be opened by the process
// that exported it. Handles therefore carry the exporting pid and a random
// per-process nonce: opening a handle in another process (including a forked
// child, whose simulator state is a diverging copy) fails closed with an
// explicit error instead of aliasing an unrelated simulated address. Within
// the exporting process an opened memory handle aliases the original
// allocation in the single simulated address space, and an opened event
// handle shares the exported event's completion state. Corrupt, stale
// (freed/destroyed), and wrong-kind handles are rejected by magic, checksum,
// and registry checks; no path fabricates a pointer or event.
// ---------------------------------------------------------------------------
namespace {

enum class IpcStatus { kOk, kInvalidValue, kInvalidHandle, kForeignProcess };

constexpr uint32_t kIpcHandleVersion = 1;
constexpr uint32_t kIpcKindMem = 1;
constexpr uint32_t kIpcKindEvent = 2;
// CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS / cudaIpcMemLazyEnablePeerAccess. The
// simulator has one device, so peer access is trivially satisfied; any other
// flag bit is rejected rather than ignored.
constexpr unsigned kIpcMemLazyEnablePeerAccess = 0x1;
// CU_MEM_ATTACH_* / cudaMemAttach*.
constexpr unsigned kMemAttachGlobal = 0x1;
constexpr unsigned kMemAttachHost = 0x2;
constexpr unsigned kMemAttachSingle = 0x4;

// Exactly fills the 64-byte opaque CUDA IPC handle.
struct IpcHandlePayload {
  char magic[8];
  uint32_t version;
  uint32_t kind;
  uint64_t pid;
  uint64_t nonce;
  uint64_t id;    // allocation id (mem) or event uid (event)
  uint64_t base;  // allocation base (mem); 0 for events
  uint64_t size;  // allocation size (mem); 0 for events
  uint64_t checksum;
};
static_assert(sizeof(IpcHandlePayload) == 64,
              "IPC payload must fill the 64-byte CUDA IPC handle");

uint64_t ipc_process_nonce() {
  static const uint64_t nonce = [] {
    uint64_t value = 0;
    std::random_device random;
    value = (static_cast<uint64_t>(random()) << 32) | random();
    value ^= static_cast<uint64_t>(getpid()) * 0x9e3779b97f4a7c15ull;
    value ^= static_cast<uint64_t>(time(nullptr)) << 17;
    value ^= reinterpret_cast<uintptr_t>(&value);
    return value != 0 ? value : 0x9e3779b97f4a7c15ull;
  }();
  return nonce;
}

uint64_t ipc_checksum(const IpcHandlePayload &payload) {
  const unsigned char *bytes =
      reinterpret_cast<const unsigned char *>(&payload);
  const size_t covered = offsetof(IpcHandlePayload, checksum);
  uint64_t hash = 1469598103934665603ull;  // FNV-1a offset basis
  for (size_t i = 0; i < covered; i++) {
    hash ^= bytes[i];
    hash *= 1099511628211ull;  // FNV prime
  }
  return hash;
}

void ipc_encode_handle(uint32_t kind, uint64_t id, uint64_t base,
                       uint64_t size, void *handle_out) {
  IpcHandlePayload payload{};
  memcpy(payload.magic, "FGPUIPC1", sizeof(payload.magic));
  payload.version = kIpcHandleVersion;
  payload.kind = kind;
  payload.pid = static_cast<uint64_t>(getpid());
  payload.nonce = ipc_process_nonce();
  payload.id = id;
  payload.base = base;
  payload.size = size;
  payload.checksum = ipc_checksum(payload);
  memcpy(handle_out, &payload, sizeof(payload));
}

IpcStatus ipc_decode_handle(const void *handle, uint32_t expected_kind,
                            IpcHandlePayload *payload_out) {
  if (handle == nullptr || payload_out == nullptr)
    return IpcStatus::kInvalidValue;
  IpcHandlePayload payload;
  memcpy(&payload, handle, sizeof(payload));
  if (memcmp(payload.magic, "FGPUIPC1", sizeof(payload.magic)) != 0 ||
      payload.version != kIpcHandleVersion || payload.kind != expected_kind ||
      payload.checksum != ipc_checksum(payload))
    return IpcStatus::kInvalidHandle;
  if (payload.pid != static_cast<uint64_t>(getpid()) ||
      payload.nonce != ipc_process_nonce())
    return IpcStatus::kForeignProcess;
  *payload_out = payload;
  return IpcStatus::kOk;
}

cudaError_t ipc_runtime_error(IpcStatus status) {
  switch (status) {
    case IpcStatus::kOk:
      return cudaSuccess;
    case IpcStatus::kInvalidValue:
      return cudaErrorInvalidValue;
    case IpcStatus::kInvalidHandle:
      return cudaErrorInvalidResourceHandle;
    case IpcStatus::kForeignProcess:
      // Cross-process simulator state is not shared; say so explicitly.
      return cudaErrorNotSupported;
  }
  return cudaErrorUnknown;
}

CUresult ipc_driver_error(IpcStatus status) {
  switch (status) {
    case IpcStatus::kOk:
      return CUDA_SUCCESS;
    case IpcStatus::kInvalidValue:
      return CUDA_ERROR_INVALID_VALUE;
    case IpcStatus::kInvalidHandle:
      return CUDA_ERROR_INVALID_HANDLE;
    case IpcStatus::kForeignProcess:
      return CUDA_ERROR_MAP_FAILED;
  }
  return CUDA_ERROR_UNKNOWN;
}

// --- Allocation registry ----------------------------------------------------
// Tracks cudaMalloc/cuMemAlloc (and pitch) allocations so IPC export can
// distinguish a live allocation base from an interior, host, freed, or
// fabricated pointer, and so stream attachment can reject device-only
// memory. The bump allocator never reuses addresses, but each registration
// still gets a fresh id so a handle minted for an earlier allocation at the
// same address cannot open a later one.
struct AllocationRecord {
  uint64_t id = 0;
  size_t size = 0;
  bool managed = false;
  bool live = false;
  unsigned ipc_opens = 0;
};

std::mutex g_ipc_mutex;
std::map<uintptr_t, AllocationRecord> g_allocations;
uint64_t g_next_allocation_id = 0;
std::set<CUstream_st *> g_registered_streams;

struct AttachRecord {
  size_t length = 0;
  unsigned flags = 0;
  unsigned stream_uid = 0;
};
std::map<uintptr_t, AttachRecord> g_attachments;

void register_allocation(void *ptr, size_t size, bool managed = false) {
  if (ptr == nullptr) return;
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  AllocationRecord record;
  record.id = ++g_next_allocation_id;
  record.size = size;
  record.managed = managed;
  record.live = true;
  g_allocations[reinterpret_cast<uintptr_t>(ptr)] = record;
}

// Caller must hold g_ipc_mutex. Finds the allocation containing ptr, if any.
bool find_allocation_locked(uintptr_t ptr, uintptr_t *base_out,
                            AllocationRecord **record_out) {
  auto it = g_allocations.upper_bound(ptr);
  if (it == g_allocations.begin()) return false;
  --it;
  if (ptr - it->first >= it->second.size && ptr != it->first) return false;
  // A zero-size allocation contains only its base, which export rejects.
  if (base_out != nullptr) *base_out = it->first;
  if (record_out != nullptr) *record_out = &it->second;
  return true;
}

enum class FreeStatus { kFreed, kUntracked, kAlreadyFreed, kIpcMappingOpen };

FreeStatus free_allocation(void *ptr) {
  if (ptr == nullptr) return FreeStatus::kUntracked;
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  auto it = g_allocations.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == g_allocations.end()) return FreeStatus::kUntracked;
  if (!it->second.live) return FreeStatus::kAlreadyFreed;
  if (it->second.ipc_opens > 0) return FreeStatus::kIpcMappingOpen;
  it->second.live = false;
  g_attachments.erase(reinterpret_cast<uintptr_t>(ptr));
  return FreeStatus::kFreed;
}

// Live tracked allocation containing ptr (device or managed), if any.
bool allocation_range(const void *ptr, uintptr_t *base_out, size_t *size_out) {
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  uintptr_t base = 0;
  AllocationRecord *record = nullptr;
  if (!find_allocation_locked(reinterpret_cast<uintptr_t>(ptr), &base,
                              &record) ||
      !record->live)
    return false;
  if (base_out != nullptr) *base_out = base;
  if (size_out != nullptr) *size_out = record->size;
  return true;
}

IpcStatus ipc_export_mem(void *ptr, void *handle_out) {
  if (handle_out == nullptr || ptr == nullptr)
    return IpcStatus::kInvalidValue;
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  auto it = g_allocations.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == g_allocations.end() || !it->second.live ||
      it->second.managed || it->second.size == 0)
    return IpcStatus::kInvalidHandle;
  ipc_encode_handle(kIpcKindMem, it->second.id,
                    reinterpret_cast<uintptr_t>(ptr), it->second.size,
                    handle_out);
  return IpcStatus::kOk;
}

IpcStatus ipc_open_mem(const void *handle, unsigned flags, void **ptr_out) {
  if (ptr_out == nullptr) return IpcStatus::kInvalidValue;
  *ptr_out = nullptr;
  if ((flags & ~kIpcMemLazyEnablePeerAccess) != 0)
    return IpcStatus::kInvalidValue;
  IpcHandlePayload payload;
  const IpcStatus status = ipc_decode_handle(handle, kIpcKindMem, &payload);
  if (status != IpcStatus::kOk) return status;
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  auto it = g_allocations.find(static_cast<uintptr_t>(payload.base));
  if (it == g_allocations.end() || !it->second.live ||
      it->second.id != payload.id || it->second.size != payload.size)
    return IpcStatus::kInvalidHandle;
  it->second.ipc_opens++;
  // Single simulated address space: the mapping aliases the allocation.
  *ptr_out = reinterpret_cast<void *>(static_cast<uintptr_t>(payload.base));
  return IpcStatus::kOk;
}

IpcStatus ipc_close_mem(void *ptr) {
  if (ptr == nullptr) return IpcStatus::kInvalidValue;
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  auto it = g_allocations.find(reinterpret_cast<uintptr_t>(ptr));
  if (it == g_allocations.end() || it->second.ipc_opens == 0)
    return IpcStatus::kInvalidHandle;
  it->second.ipc_opens--;
  return IpcStatus::kOk;
}

// --- Events -----------------------------------------------------------------
// Pointer-identity lookup: never dereference a caller-supplied event or
// stream pointer before proving this process created it.
CUevent_st *find_event_by_pointer(const void *event) {
  if (event == nullptr) return nullptr;
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  for (const auto &entry : g_timer_events) {
    if (static_cast<const void *>(entry.second) == event) return entry.second;
  }
  return nullptr;
}

IpcStatus create_tracked_event(unsigned flags, CUevent_st **event_out) {
  if (event_out == nullptr) return IpcStatus::kInvalidValue;
  *event_out = nullptr;
  constexpr unsigned kKnown = CUevent_st::kBlockingSync |
                              CUevent_st::kDisableTiming |
                              CUevent_st::kInterprocess;
  if ((flags & ~kKnown) != 0) return IpcStatus::kInvalidValue;
  if ((flags & CUevent_st::kInterprocess) != 0 &&
      (flags & CUevent_st::kDisableTiming) == 0)
    return IpcStatus::kInvalidValue;
  CUevent_st *event = new CUevent_st(flags);
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  g_timer_events[event->get_uid()] = event;
  *event_out = event;
  return IpcStatus::kOk;
}

bool destroy_tracked_event(const void *event) {
  CUevent_st *found = find_event_by_pointer(event);
  if (found == nullptr) return false;
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  g_timer_events.erase(found->get_uid());
  // The object is intentionally not deleted: queued stream operations may
  // still reference it. Erasing it from the tracker is what makes later
  // IPC export/open and double-destroy fail closed.
  return true;
}

IpcStatus ipc_export_event(const void *event, void *handle_out) {
  if (handle_out == nullptr || event == nullptr)
    return IpcStatus::kInvalidValue;
  CUevent_st *found = find_event_by_pointer(event);
  if (found == nullptr || !found->interprocess() || !found->disable_timing())
    return IpcStatus::kInvalidHandle;
  ipc_encode_handle(kIpcKindEvent, static_cast<uint64_t>(found->get_uid()), 0,
                    0, handle_out);
  return IpcStatus::kOk;
}

IpcStatus ipc_open_event(const void *handle, CUevent_st **event_out) {
  if (event_out == nullptr) return IpcStatus::kInvalidValue;
  *event_out = nullptr;
  IpcHandlePayload payload;
  const IpcStatus status = ipc_decode_handle(handle, kIpcKindEvent, &payload);
  if (status != IpcStatus::kOk) return status;
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  auto it = g_timer_events.find(static_cast<unsigned>(payload.id));
  if (it == g_timer_events.end() || !it->second->interprocess())
    return IpcStatus::kInvalidHandle;
  // Imported events behave like locally created disable-timing events and
  // share completion state with the exported event.
  CUevent_st *imported =
      new CUevent_st(it->second, CUevent_st::kDisableTiming);
  g_timer_events[imported->get_uid()] = imported;
  *event_out = imported;
  return IpcStatus::kOk;
}

// --- Streams and attachment -------------------------------------------------
void register_stream(CUstream_st *stream) {
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  g_registered_streams.insert(stream);
}

bool stream_is_registered(CUstream_st *stream) {
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  return g_registered_streams.count(stream) != 0;
}

void unregister_stream(CUstream_st *stream) {
  std::lock_guard<std::mutex> lock(g_ipc_mutex);
  g_registered_streams.erase(stream);
  // Destroying a stream drops its single-stream associations; the memory
  // reverts to its default (global) visibility.
  const unsigned uid = stream->get_uid();
  for (auto it = g_attachments.begin(); it != g_attachments.end();) {
    if (it->second.flags == kMemAttachSingle && it->second.stream_uid == uid)
      it = g_attachments.erase(it);
    else
      ++it;
  }
}

// Validates an attach request and enqueues it in stream order. Valid targets
// are managed allocations and host-accessible pageable regions; tracked
// device-only allocations, freed allocations, unknown flags, and streams
// this process did not create are rejected.
IpcStatus enqueue_attach_mem(void *stream, void *ptr, size_t length,
                             unsigned flags) {
  if (ptr == nullptr) return IpcStatus::kInvalidValue;
  if (flags != kMemAttachGlobal && flags != kMemAttachHost &&
      flags != kMemAttachSingle)
    return IpcStatus::kInvalidValue;

  CUstream_st *stream_ptr = static_cast<CUstream_st *>(stream);
  const uintptr_t stream_value = reinterpret_cast<uintptr_t>(stream);
  // NULL, cudaStreamLegacy (0x1), and cudaStreamPerThread (0x2) all denote
  // a default stream here; the simulator has no per-thread default stream.
  const bool default_stream = stream_value <= 2;
  // Attachment may be the first CUDA call; the stream manager and pinned
  // registry only exist after device initialization.
  GPGPUSim_Context(GPGPU_Context());
  if (GPGPU_Context()->api->pinned_memory_size.count(ptr) != 0)
    return IpcStatus::kInvalidValue;
  unsigned stream_uid = 0;
  size_t effective_length = length;
  {
    std::lock_guard<std::mutex> lock(g_ipc_mutex);
    if (!default_stream) {
      if (g_registered_streams.count(stream_ptr) == 0)
        return IpcStatus::kInvalidValue;
      stream_uid = stream_ptr->get_uid();
    }
    uintptr_t base = 0;
    AllocationRecord *record = nullptr;
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    if (find_allocation_locked(address, &base, &record)) {
      if (!record->live || !record->managed)
        return IpcStatus::kInvalidValue;
      const size_t remaining = record->size - (address - base);
      effective_length = length == 0 ? remaining : length;
      if (effective_length > remaining) return IpcStatus::kInvalidValue;
    } else {
      // Host-accessible pageable region: an explicit, non-wrapping length
      // is required because there is no allocation to take it from. An
      // address inside the simulated device heap that is not a registered
      // managed allocation is device memory (or fabricated), not pageable
      // host memory, and pinned host allocations are not pageable either.
      if (length == 0 || address + length < address)
        return IpcStatus::kInvalidValue;
      if (address >= GLOBAL_HEAP_START &&
          address < GLOBAL_HEAP_START + 0x80000000ull)
        return IpcStatus::kInvalidValue;
    }
  }

  const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
  const size_t attach_length = effective_length;
  stream_operation op(default_stream ? nullptr : stream_ptr,
                      [address, attach_length, flags, stream_uid] {
                        std::lock_guard<std::mutex> lock(g_ipc_mutex);
                        AttachRecord record;
                        record.length = attach_length;
                        record.flags = flags;
                        record.stream_uid = stream_uid;
                        g_attachments[address] = record;
                      });
  GPGPU_Context()->the_gpgpusim->g_stream_manager->push(op);
  return IpcStatus::kOk;
}

}  // namespace

extern int cuobjdump_lex_init(yyscan_t *scanner);
extern void cuobjdump_set_in(FILE *_in_str, yyscan_t yyscanner);
extern int cuobjdump_parse(yyscan_t scanner, struct cuobjdump_parser *parser,
                           std::list<cuobjdumpSection *> &cuobjdumpSectionList);
extern int cuobjdump_lex_destroy(yyscan_t scanner);

enum cuobjdumpSectionType { PTXSECTION = 0, ELFSECTION };

// sectiontype: 0 for ptx, 1 for elf
void addCuobjdumpSection(int sectiontype,
                         std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  if (sectiontype)
    cuobjdumpSectionList.push_front(new cuobjdumpELFSection());
  else
    cuobjdumpSectionList.push_front(new cuobjdumpPTXSection());
  printf("## Adding new section %s\n", sectiontype ? "ELF" : "PTX");
}

void setCuobjdumparch(const char *arch,
                      std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  unsigned archnum;
  sscanf(arch, "sm_%u", &archnum);
  assert(archnum && "cannot have sm_0");
  printf("Adding arch: %s\n", arch);
  cuobjdumpSectionList.front()->setArch(archnum);
}

void setCuobjdumpidentifier(
    const char *identifier,
    std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  printf("Adding identifier: %s\n", identifier);
  cuobjdumpSectionList.front()->setIdentifier(identifier);
}

void setCuobjdumpptxfilename(
    const char *filename, std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  printf("Adding ptx filename: %s\n", filename);
  cuobjdumpSection *x = cuobjdumpSectionList.front();
  if (dynamic_cast<cuobjdumpPTXSection *>(x) == NULL) {
    assert(0 &&
           "You shouldn't be trying to add a ptxfilename to an elf section");
  }
  (dynamic_cast<cuobjdumpPTXSection *>(x))->setPTXfilename(filename);
}

void setCuobjdumpelffilename(
    const char *filename, std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  if (dynamic_cast<cuobjdumpELFSection *>(cuobjdumpSectionList.front()) ==
      NULL) {
    assert(0 &&
           "You shouldn't be trying to add a elffilename to an ptx section");
  }
  (dynamic_cast<cuobjdumpELFSection *>(cuobjdumpSectionList.front()))
      ->setELFfilename(filename);
}

void setCuobjdumpsassfilename(
    const char *filename, std::list<cuobjdumpSection *> &cuobjdumpSectionList) {
  if (dynamic_cast<cuobjdumpELFSection *>(cuobjdumpSectionList.front()) ==
      NULL) {
    assert(0 &&
           "You shouldn't be trying to add a sassfilename to an ptx section");
  }
  (dynamic_cast<cuobjdumpELFSection *>(cuobjdumpSectionList.front()))
      ->setSASSfilename(filename);
}

//! Return the executable file of the process containing the PTX/SASS code
//!
//! This Function returns the executable file ran by the process.  This
//! executable is supposed to contain the PTX/SASS code.  It provides workaround
//! for processes running on valgrind by dereferencing /proc/<pid>/exe within
//! the GPGPU-Sim process before calling cuobjdump to extract PTX/SASS.  This is
//! needed because valgrind uses x86 emulation to detect memory leak.  Other
//! processes (e.g. cuobjdump) reading /proc/<pid>/exe will see the emulator
//! executable instead of the application binary.
//!
// In SST need the string to pass the binary information
// as we cannot get it from /proc/self/exe
std::string get_app_binary(const char *fn) {
  printf("self exe links to: %s\n", fn);
  return fn;
}

std::string get_app_binary() {
  char self_exe_path[1025];
#ifdef __APPLE__
  uint32_t size = sizeof(self_exe_path);
  if (_NSGetExecutablePath(self_exe_path, &size) != 0) {
    printf("GPGPU-Sim ** ERROR: _NSGetExecutablePath input buffer too small\n");
    exit(1);
  }
#else
  std::stringstream exec_link;
  exec_link << "/proc/self/exe";

  // ssize_t path_length = readlink(exec_link.str().c_str(), self_exe_path, 1024);
  ssize_t path_length = readlink("/proc/self/exe", self_exe_path, 1024);
  assert(path_length != -1);
  self_exe_path[path_length] = '\0';
#endif

  printf("self exe links to: %s\n", self_exe_path);
  return self_exe_path;
}

// above func gives abs path whereas this give just the name of application.
char *get_app_binary_name(std::string abs_path) {
  char *self_exe_path = NULL;
#ifdef __APPLE__
  // TODO: get apple device and check the result.
  printf("WARNING: not tested for Apple-mac devices \n");
  abort();
#else
  char *buf = strdup(abs_path.c_str());
  char *token = strtok(buf, "/");
  while (token != NULL) {
    self_exe_path = token;
    token = strtok(NULL, "/");
  }
#endif
  self_exe_path = strtok(self_exe_path, ".");
  printf("self exe links to: %s\n", self_exe_path);
  return self_exe_path;
}

static int get_app_cuda_version_internal(std::string app_binary) {
  int app_cuda_version = 0;
  char fname[1024];
  snprintf(fname, 1024, "_app_cuda_version_XXXXXX");
  int fd = mkstemp(fname);
  close(fd);
  // Weili: Add way to extract CUDA version information from Balar Vanadis
  // binary (stored as a const string)
  // Try ldd first, then fall back to readelf for cases where ldd doesn't
  // display libcudart (e.g., gpgpu-sim's libcudart.so has no versioned SONAME)
  std::string app_cuda_version_command =
      "{ ldd " + app_binary +
      " | grep libcudart.so | sed  's/.*libcudart.so.\\(.*\\) =>.*/\\1/'; "
      "readelf -d " +
      app_binary +
      " 2>/dev/null | grep 'libcudart.so\\.' | sed "
      "'s/.*libcudart.so\\.\\([0-9][0-9.]*\\)\\].*/\\1/'; "
      "strings " +
      app_binary +
      " | grep libcudart_vanadis.a | sed  "
      "'s/.*libcudart_vanadis.a.\\(.*\\)/\\1/'; } | grep -E '^[0-9]+' | "
      "head -1 > " +
      fname;
  int res = system(app_cuda_version_command.c_str());
  if (res == -1) {
    printf("Error - Cannot detect the app's CUDA version. Command: %s\n",
           app_cuda_version_command.c_str());
    exit(1);
  }
  FILE *cmd = fopen(fname, "r");
  char buf[256];
  while (fgets(buf, sizeof(buf), cmd) != 0) {
    std::cout << buf;
    app_cuda_version = atoi(buf);
  }
  fclose(cmd);
  if (app_cuda_version == 0) {
    printf("Error - Cannot detect the app's CUDA version. Command: %s\n",
           app_cuda_version_command.c_str());
    exit(1);
  }
  return app_cuda_version;
}

static int get_app_cuda_version(const char *fn) {
  // Use for other simulator integration
  std::string app_binary = get_app_binary(fn);
  return get_app_cuda_version_internal(app_binary);
}

static int get_app_cuda_version() {
  std::string app_binary = get_app_binary();
  return get_app_cuda_version_internal(app_binary);
}

//! Keep track of the association between filename and cubin handle
void cuda_runtime_api::cuobjdumpRegisterFatBinary(unsigned int handle,
                                                  const char *filename,
                                                  CUctx_st *context) {
  fatbinmap[handle] = filename;
}

/*******************************************************************************
 * Add internal cuda runtime API call to accept gpgpu_context *
 *******************************************************************************/
cudaError_t cudaSetDeviceInternal(int device, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // set the active device to run cuda
  if (device <= ctx->GPGPUSim_Init()->num_devices()) {
    ctx->api->g_active_device = device;
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
}

cudaError_t cudaGetDeviceInternal(int *device,
                                  gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *device = ctx->api->g_active_device;
  return g_last_cudaError = cudaSuccess;
}

namespace {
size_t *runtime_limit_store() {
  static size_t store[16] = {0, 1024 * 1024, 0, 0, 0, 128, 0, 0,
                             0, 0,          0, 0, 0, 0,   0, 0};
  return store;
}
bool *runtime_limit_set() {
  static bool set[16] = {};
  return set;
}
}  // namespace

__host__ cudaError_t CUDARTAPI cudaDeviceGetLimitInternal(
    size_t *pValue, cudaLimit limit, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pValue) return g_last_cudaError = cudaErrorInvalidValue;
  if ((int)limit < 0 || (int)limit >= 16)
    return g_last_cudaError = cudaErrorInvalidValue;
  if (runtime_limit_set()[(int)limit]) {
    *pValue = runtime_limit_store()[(int)limit];
    return g_last_cudaError = cudaSuccess;
  }
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  const struct cudaDeviceProp *prop = dev->get_prop();
  const gpgpu_sim_config &config = dev->get_gpgpu()->get_config();
  switch (limit) {
    case 0:  // cudaLimitStackSize
      *pValue = config.stack_limit();
      break;
    case 2:  // cudaLimitMallocHeapSize
      *pValue = config.heap_limit();
      break;
    case 3:  // cudaLimitDevRuntimeSyncDepth
      *pValue = config.sync_depth_limit();
      break;
    case 4:  // cudaLimitDevRuntimePendingLaunchCount
      *pValue = config.pending_launch_count_limit();
      break;
    case 1:  // cudaLimitPrintfFifoSize
    case 5:  // cudaLimitMaxL2FetchGranularity
      *pValue = runtime_limit_store()[(int)limit];
      break;
    case 6:  // cudaLimitPersistingL2CacheSize
    case 8:  // cudaLimitCIGEnabled (query only)
    case 9:  // cudaLimitCIGShmemFallbackEnabled
      *pValue = 0;
      break;
    case 7:  // cudaLimitShmemSize (query only)
      *pValue = prop->sharedMemPerBlock;
      break;
    default:
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

// Helper function to allocate unique fatbin/module handles
static unsigned get_next_fat_bin_handle() {
  static unsigned next_fat_bin_handle = 1;
  unsigned handle = next_fat_bin_handle;
  next_fat_bin_handle++;
  return handle;
}

static bool file_exists(const std::string &path) {
  std::ifstream file(path.c_str());
  return file.good();
}

static std::string sidecar_ptx_for_module(const char *module_path) {
  std::string path(module_path);
  const std::string cubin_suffix = ".cubin";
  if (path.length() <= cubin_suffix.length()) return "";
  if (path.compare(path.length() - cubin_suffix.length(), cubin_suffix.length(),
                   cubin_suffix) != 0) {
    return "";
  }
  std::string ptx_path =
      path.substr(0, path.length() - cubin_suffix.length()) + ".ptx";
  return file_exists(ptx_path) ? ptx_path : "";
}

static std::string ptx_target_from_file(const std::string &ptx_path) {
  std::ifstream file(ptx_path.c_str());
  std::string line;
  while (std::getline(file, line)) {
    size_t target_pos = line.find(".target");
    if (target_pos == std::string::npos) continue;
    size_t sm_pos = line.find("sm_", target_pos);
    if (sm_pos == std::string::npos) continue;
    size_t end = line.find_first_of(", \t\r\n", sm_pos);
    return line.substr(sm_pos, end == std::string::npos ? std::string::npos
                                                        : end - sm_pos);
  }
  return "";
}

static std::string get_cuda_library_ptx_path() {
  const char *ptx_path = getenv("GPGPUSIM_CUDA_LIBRARY_PTX");
  if (ptx_path != NULL && strlen(ptx_path) != 0) return std::string(ptx_path);

  ptx_path = getenv("PTX_SIM_KERNELFILE");
  if (ptx_path != NULL && strlen(ptx_path) != 0) return std::string(ptx_path);

  return std::string();
}

static CUresult load_module_from_ptx_file(CUmodule *module,
                                          const std::string &ptx_path,
                                          const char *caller) {
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) {
    printf("ERROR: No active GPGPU context\n");
    return CUDA_ERROR_INVALID_HANDLE;
  }

  if (ptx_path.empty() || !file_exists(ptx_path)) {
    printf("GPGPU-Sim PTX: ERROR: %s sidecar PTX not found: %s\n", caller,
           ptx_path.c_str());
    return CUDA_ERROR_INVALID_VALUE;
  }

  CUctx_st *context = GPGPUSim_Context(ctx);
  unsigned module_handle = get_next_fat_bin_handle();
  printf("GPGPU-Sim PTX: %s loading module handle %u using PTX sidecar %s\n",
         caller, module_handle, ptx_path.c_str());

  symbol_table *symtab =
      ctx->gpgpu_ptx_sim_load_ptx_from_filename(ptx_path.c_str());
  context->add_binary(symtab, module_handle);
  ctx->api->fatbinmap[module_handle] = ptx_path;
  ctx->api->fatbin_registered[module_handle] = true;
  ctx->api->name_symtab[ptx_path] = symtab;

  std::string arch = ptx_target_from_file(ptx_path);
  if (arch.empty()) {
    unsigned forced_capability =
        context->get_device()->get_gpgpu()->get_config().get_forced_max_capability();
    if (forced_capability == 0) forced_capability = 20;
    arch = "sm_" + std::to_string(forced_capability);
  }
  ctx->gpgpu_ptx_info_load_from_filename(ptx_path.c_str(), arch.c_str());

  ctx->api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                                context->get_device()->get_gpgpu());
  ctx->api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                           context->get_device()->get_gpgpu());

  *module = (CUmodule)(unsigned long long)module_handle;
  return CUDA_SUCCESS;
}

static CUresult load_module_from_cuda_library_ptx(CUmodule *module,
                                                  const char *caller) {
  const std::string ptx_path = get_cuda_library_ptx_path();
  if (ptx_path.empty()) {
    printf(
        "GPGPU-Sim PTX: ERROR: %s needs GPGPUSIM_CUDA_LIBRARY_PTX or "
        "PTX_SIM_KERNELFILE to point at the PTX sidecar for an in-memory CUDA "
        "library\n",
        caller);
    return CUDA_ERROR_INVALID_VALUE;
  }
  return load_module_from_ptx_file(module, ptx_path, caller);
}

// Internal implementation for cudaRegisterFatBiaryInternal
void **cudaRegisterFatBiaryInternal_impl(
    void *fatCubin, gpgpu_context *gpgpu_ctx, std::string &app_binary_path,
    int app_cuda_version,
    std::function<void(gpgpu_context *)> ctx_cuobjdumpInit_func) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#if (CUDART_VERSION < 2010)
  printf(
      "GPGPU-Sim PTX: ERROR ** this version of GPGPU-Sim requires CUDA 2.1 or "
      "higher\n");
  exit(1);
#endif
  CUctx_st *context = GPGPUSim_Context(ctx);
  if (context->get_device()->get_gpgpu()->get_config().use_cuobjdump()) {
    // The following workaround has only been verified on 64-bit systems.
    if (sizeof(void *) == 4)
      printf(
          "GPGPU-Sim PTX: FatBin file name extraction has not been tested on "
          "32-bit system.\n");

    // This code will get the CUDA version the app was compiled with.
    // We need this to determine how to handle the parsing of the binary.
    // Making this a runtime variable based on the app, enables GPGPU-Sim
    // compiled with a newer version of CUDA to run apps compiled with older
    // versions of CUDA. This is especially useful for PTXPLUS execution.
    // Skip cuda version check for pytorch application
    size_t pos = app_binary_path.find("python");
    if (pos == std::string::npos) {
      // Not pytorch app : checking cuda version
      if (app_cuda_version != CUDART_VERSION / 1000) {
        printf(
            "GPGPU-Sim PTX: warning -- app CUDA major version %d differs from "
            "simulator CUDA major version %d; continuing with compatibility "
            "shim\n",
            app_cuda_version, CUDART_VERSION / 1000);
      }
    }

    // int app_cuda_version = get_app_cuda_version();
    // assert( app_cuda_version == CUDART_VERSION / 1000  && "The app must be
    // compiled with same major version as the simulator." );
    const char *filename;
#if CUDART_VERSION < 6000
    // FatBin handle from the .fatbin.c file (one of the intermediate files
    // generated by NVCC)
    typedef struct {
      int m;
      int v;
      const unsigned long long *d;
      char *f;
    } __fatDeviceText __attribute__((aligned(8)));
    __fatDeviceText *fatDeviceText = (__fatDeviceText *)fatCubin;

    // Extract the source code file name that generate the given FatBin.
    // - Obtains the pointer to the actual fatbin structure from the FatBin
    // handle (fatCubin).
    // - An integer inside the fatbin structure contains the relative offset to
    // the source code file name.
    // - This offset differs among different CUDA and GCC versions.
    char *pfatbin = (char *)fatDeviceText->d;
    int offset = *((int *)(pfatbin + 48));
    filename = (pfatbin + 16 + offset);
#else
    filename = "default";
#endif

    // The extracted file name is associated with a fat_cubin_handle passed
    // into cudaLaunch().  Inside cudaLaunch(), the associated file name is
    // used to find the PTX/SASS section from cuobjdump, which contains the
    // PTX/SASS code for the launched kernel function.
    // This allows us to work around the fact that cuobjdump only outputs the
    // file name associated with each section.
    unsigned long long fat_cubin_handle = get_next_fat_bin_handle();
    printf(
        "GPGPU-Sim PTX: __cudaRegisterFatBinary, fat_cubin_handle = %llu, "
        "filename=%s\n",
        fat_cubin_handle, filename);
    /*!
     * This function extracts all data from all files in first call
     * then for next calls, only returns the appropriate number
     */
    assert(fat_cubin_handle >= 1);
    const bool sass_functional =
        flash_gpgpu_sim::sass::runtime_functional_requested();
    if (fat_cubin_handle == 1 && !sass_functional) ctx_cuobjdumpInit_func(ctx);
    ctx->api->cuobjdumpRegisterFatBinary(fat_cubin_handle, filename, context);
    if (sass_functional)
      printf(
          "FlashGPU-Sim SASS: deferred fatbin %llu to the configured "
          "static manifest; PTX was not parsed.\n",
          fat_cubin_handle);

    return (void **)fat_cubin_handle;
  }
#if (CUDART_VERSION < 8000)
  else {
    static unsigned source_num = 1;
    unsigned long long fat_cubin_handle = next_fat_bin_handle++;
    __cudaFatCudaBinary *info = (__cudaFatCudaBinary *)fatCubin;
    assert(info->version >= 3);
    unsigned num_ptx_versions = 0;
    unsigned max_capability = 0;
    unsigned selected_capability = 0;
    bool found = false;
    unsigned forced_max_capability = context->get_device()
                                         ->get_gpgpu()
                                         ->get_config()
                                         .get_forced_max_capability();
    if (!info->ptx) {
      printf(
          "ERROR: Cannot find ptx code in cubin file\n"
          "\tIf you are using CUDA 4.0 or higher, please enable "
          "-gpgpu_ptx_use_cuobjdump or downgrade to CUDA 3.1\n");
      exit(1);
    }
    while (info->ptx[num_ptx_versions].gpuProfileName != NULL) {
      unsigned capability = 0;
      sscanf(info->ptx[num_ptx_versions].gpuProfileName, "compute_%u",
             &capability);
      printf(
          "GPGPU-Sim PTX: __cudaRegisterFatBinary found PTX versions for "
          "'%s', ",
          info->ident);
      printf("capability = %s\n", info->ptx[num_ptx_versions].gpuProfileName);
      if (forced_max_capability) {
        if (capability > max_capability &&
            capability <= forced_max_capability) {
          found = true;
          max_capability = capability;
          selected_capability = num_ptx_versions;
        }
      } else {
        if (capability > max_capability) {
          found = true;
          max_capability = capability;
          selected_capability = num_ptx_versions;
        }
      }
      num_ptx_versions++;
    }
    if (found) {
      printf("GPGPU-Sim PTX: Loading PTX for %s, capability = %s\n",
             info->ident, info->ptx[selected_capability].gpuProfileName);
      symbol_table *symtab;
      const char *ptx = info->ptx[selected_capability].ptx;
      if (context->get_device()
              ->get_gpgpu()
              ->get_config()
              .convert_to_ptxplus()) {
        printf(
            "GPGPU-Sim PTX: ERROR ** PTXPlus is only supported through "
            "cuobjdump\n"
            "\tEither enable cuobjdump or disable PTXPlus in your "
            "configuration file\n");
        exit(1);
      } else {
        symtab = ctx->gpgpu_ptx_sim_load_ptx_from_string(ptx, source_num);
        context->add_binary(symtab, fat_cubin_handle);
        ctx->gpgpu_ptxinfo_load_from_string(ptx, source_num, max_capability,
                                            context->no_of_ptx);
      }
      source_num++;
      ctx->api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                                    context->get_device()->get_gpgpu());
      ctx->api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                               context->get_device()->get_gpgpu());
    } else {
      printf(
          "GPGPU-Sim PTX: warning -- did not find an appropriate PTX in "
          "cubin\n");
    }
    return (void **)fat_cubin_handle;
  }
#else
  else {
    printf("ERROR **  __cudaRegisterFatBinary() needs to be updated\n");
    abort();
  }
#endif
}

void **cudaRegisterFatBinaryInternal(const char *fn, void *fatCubin,
                                     gpgpu_context *gpgpu_ctx) {
  std::string app_binary_path = get_app_binary(fn);
  int app_cuda_version = get_app_cuda_version(fn);
  auto ctx_cuobjdumpInit = [=](gpgpu_context *ctx) {
    ctx->api->cuobjdumpInit(fn);
  };
  return cudaRegisterFatBiaryInternal_impl(fatCubin, gpgpu_ctx, app_binary_path,
                                           app_cuda_version, ctx_cuobjdumpInit);
}

void **cudaRegisterFatBinaryInternal(void *fatCubin,
                                     gpgpu_context *gpgpu_ctx = NULL) {
  std::string app_binary_path = get_app_binary();
  int app_cuda_version = get_app_cuda_version();
  auto ctx_cuobjdumpInit = [](gpgpu_context *ctx) {
    ctx->api->cuobjdumpInit();
  };
  return cudaRegisterFatBiaryInternal_impl(fatCubin, gpgpu_ctx, app_binary_path,
                                           app_cuda_version, ctx_cuobjdumpInit);
}

void cudaRegisterFunctionInternal(void **fatCubinHandle, const char *hostFun,
                                  char *deviceFun, const char *deviceName,
                                  int thread_limit, uint3 *tid, uint3 *bid,
                                  dim3 *bDim, dim3 *gDim,
                                  gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  unsigned fat_cubin_handle = (unsigned)(unsigned long long)fatCubinHandle;
  printf(
      "GPGPU-Sim PTX: __cudaRegisterFunction %s : hostFun 0x%p, "
      "fat_cubin_handle = %u\n",
      deviceFun, hostFun, fat_cubin_handle);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    flash_gpgpu_sim::sass::bind_runtime_device(
        fat_cubin_handle, context->get_device()->get_gpgpu());
    context->register_sass_function(fat_cubin_handle, hostFun, deviceFun);
    return;
  }
  if (context->get_device()->get_gpgpu()->get_config().use_cuobjdump())
    ctx->cuobjdumpParseBinary(fat_cubin_handle);
  context->register_function(fat_cubin_handle, hostFun, deviceFun);
}

void cudaRegisterVarInternal(
    void **fatCubinHandle,
    char *hostVar,           // pointer to...something
    char *deviceAddress,     // name of variable
    const char *deviceName,  // name of variable (same as above)
    int ext, int size, int constant, int global,
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // printf(
  //     "GPGPU-Sim PTX: __cudaRegisterVar: hostVar = %p; deviceAddress = %s; "
  //     "deviceName = %s\n",
  //     hostVar, deviceAddress, deviceName);
  // printf(
  //     "GPGPU-Sim PTX: __cudaRegisterVar: Registering const memory space of %d "
  //     "bytes\n",
  //     size);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    if (constant || global || ext || size <= 0 || deviceName == nullptr)
      cuda_not_implemented(__my_func__, __LINE__);
    flash_gpgpu_sim::sass::register_runtime_device_global(
        (unsigned)(unsigned long long)fatCubinHandle, hostVar, deviceName, size,
        GPGPUSim_Context(ctx)->get_device()->get_gpgpu());
    return;
  }
  if (GPGPUSim_Context(ctx)
          ->get_device()
          ->get_gpgpu()
          ->get_config()
          .use_cuobjdump())
    ctx->cuobjdumpParseBinary((unsigned)(unsigned long long)fatCubinHandle);
  fflush(stdout);
  if (constant && !global && !ext) {
    ctx->func_sim->gpgpu_ptx_sim_register_const_variable(hostVar, deviceName,
                                                         size);
  } else if (!constant && !global && !ext) {
    ctx->func_sim->gpgpu_ptx_sim_register_global_variable(hostVar, deviceName,
                                                          size);
  } else
    cuda_not_implemented(__my_func__, __LINE__);
}

// The legacy default stream (0, cudaStreamLegacy) and the per-thread
// default stream (cudaStreamPerThread) are sentinel values, not
// CUstream_st objects.  Map them to NULL, which the stream manager
// services as stream zero, so they are never dereferenced as streams.
static struct CUstream_st *gpgpusim_stream(cudaStream_t stream) {
  if ((size_t)(void *)stream <= 2) return NULL;
  return (struct CUstream_st *)stream;
}

cudaError_t cudaConfigureCallInternal(dim3 gridDim, dim3 blockDim,
                                      size_t sharedMem, cudaStream_t stream,
                                      gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
    printf(
        "GPGPU-Sim PTX: cudaConfigureCall gridDim=(%u,%u,%u) "
        "blockDim=(%u,%u,%u) sharedMem=%zu stream=0x%p\n",
        gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z,
        sharedMem, stream);
  }
  struct CUstream_st *s = gpgpusim_stream(stream);
  ctx->api->g_cuda_launch_stack.push_back(
      kernel_config(gridDim, blockDim, sharedMem, s));
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaGetDeviceCountInternal(int *count, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  *count = dev->num_devices();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetDevicePropertiesInternal(
    struct cudaDeviceProp *prop, int device, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  if (device <= dev->num_devices()) {
    *prop = *dev->get_prop();
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
}

__host__ cudaError_t CUDARTAPI
cudaChooseDeviceInternal(int *device, const struct cudaDeviceProp *prop,
                         gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  *device = dev->get_id();
  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaSetupArgumentInternal(const void *arg, size_t size,
                                      size_t offset,
                                      gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  gpgpusim_ptx_assert(!ctx->api->g_cuda_launch_stack.empty(),
                      "empty launch stack");
  kernel_config &config = ctx->api->g_cuda_launch_stack.back();
  config.set_arg(arg, size, offset);
  printf(
      "GPGPU-Sim PTX: Setting up arguments for %zu bytes starting at "
      "0x%llx..\n",
      size, (unsigned long long)arg);

  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaLaunchInternal(const char *hostFun,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  char *mode = getenv("PTX_SIM_MODE_FUNC");
  if (mode) sscanf(mode, "%u", &(ctx->func_sim->g_ptx_sim_mode));
  const bool sass_functional =
      flash_gpgpu_sim::sass::runtime_functional_requested();
  const bool sass_timing =
      flash_gpgpu_sim::sass::runtime_timing_requested();
  if (sass_functional)
    ctx->func_sim->g_ptx_sim_mode = sass_timing ? 0 : 1;
  gpgpusim_ptx_assert(!ctx->api->g_cuda_launch_stack.empty(),
                      "empty launch stack");
  kernel_config config = ctx->api->g_cuda_launch_stack.back();
  {
    dim3 gridDim = config.grid_dim();
    dim3 blockDim = config.block_dim();
    if (gridDim.x * gridDim.y * gridDim.z == 0 ||
        blockDim.x * blockDim.y * blockDim.z == 0) {
      // can't launch
      printf("can't launch a empty kernel\n");
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaErrorInvalidConfiguration;
    }
  }
  if (!checkpoint_accepts_new_work()) {
    // Locked/checkpointed: reject new work, consuming the launch frame
    // exactly once like the invalid-configuration paths above.
    printf(
        "GPGPU-Sim PTX: ERROR ** kernel launch rejected while the process "
        "is checkpoint-locked/checkpointed\n");
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaErrorNotSupported;
  }
  struct CUstream_st *stream = config.get_stream();

  function_info *entry = sass_functional ? NULL : context->get_kernel(hostFun);
  const std::string launch_kernel_name =
      sass_functional ? context->get_sass_kernel_name(hostFun)
                      : entry->get_name();
  const unsigned launch_fatbin_handle =
      sass_functional ? context->get_sass_fatbin_handle(hostFun) : 0;
  const struct gpgpu_ptx_sim_info *kernel_info =
      entry != NULL ? entry->get_kernel_info() : NULL;
  unsigned static_smem = kernel_info ? kernel_info->smem : 0;
  flash_gpgpu_sim::sass::runtime_kernel_resources sass_resources;
  if (sass_functional) {
    sass_resources = flash_gpgpu_sim::sass::load_runtime_kernel_resources(
        flash_gpgpu_sim::sass::runtime_sassir_path(
            launch_kernel_name, launch_fatbin_handle),
        launch_kernel_name);
    static_smem = sass_resources.static_shared;
  }
  size_t dynamic_smem = config.shared_mem();
  gpgpu_sim *device_gpu = context->get_device()->get_gpgpu();
  bool opted_in = device_gpu->has_kernel_max_dynamic_smem(launch_kernel_name);
  unsigned dynamic_limit = 0;
  unsigned total_limit = 0;
  if (opted_in) {
    dynamic_limit = device_gpu->get_kernel_max_dynamic_smem(launch_kernel_name);
    total_limit = device_gpu->shared_mem_per_block_optin();
  } else {
    total_limit = device_gpu->shared_mem_per_block();
    dynamic_limit =
        static_smem < total_limit ? total_limit - static_smem : 0;
  }
  unsigned long long total_smem =
      static_cast<unsigned long long>(static_smem) + dynamic_smem;
  if (dynamic_smem > dynamic_limit || total_smem > total_limit) {
    printf("GPGPU-Sim PTX: kernel launch dynamic shared memory invalid for "
           "'%s': static=%u, dynamic=%zu, max_dynamic=%u, max_total=%u%s\n",
           launch_kernel_name.c_str(), static_smem, dynamic_smem, dynamic_limit,
           total_limit, opted_in ? " (opt-in)" : " (default)");
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaErrorInvalidConfiguration;
  }

  printf("\nGPGPU-Sim PTX: cudaLaunch for 0x%p (mode=%s) on stream %u\n",
         hostFun,
         sass_timing ? "execution-driven SASS timing simulation"
         : sass_functional                 ? "strict SASS functional simulation"
         : (ctx->func_sim->g_ptx_sim_mode) ? "functional simulation"
                                         : "performance simulation",
         stream ? stream->get_uid() : 0);

  // Resolve Thread Block Cluster dimensions:
  // 1) Explicit launch attribute (cudaLaunchKernelEx) on kernel_config
  // 2) Else required dims from function_info (PTX .reqnctapercluster /
  //    cudaFuncSetAttribute RequiredCluster*)
  function_info *entry_for_cluster =
      sass_functional ? nullptr : context->get_kernel(hostFun);
  bool cluster_launch = config.is_cluster_launch();
  dim3 cluster_dim = config.cluster_dim();
  if (!cluster_launch && entry_for_cluster &&
      entry_for_cluster->has_explicit_cluster()) {
    cluster_launch = true;
    cluster_dim = entry_for_cluster->get_req_cluster_dim();
  }
  if (entry_for_cluster && entry_for_cluster->cluster_dim_must_be_set() &&
      !cluster_launch) {
    printf(
        "GPGPU-Sim PTX: ERROR ** cluster dimension must be set for kernel "
        "0x%p (cudaFuncAttributeClusterDimMustBeSet)\n",
        hostFun);
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaErrorInvalidClusterSize;
  }
  if (cluster_launch) {
    if (cluster_dim.x == 0 || cluster_dim.y == 0 || cluster_dim.z == 0) {
      printf(
          "GPGPU-Sim PTX: ERROR ** invalid clusterDim=(%u,%u,%u) for 0x%p\n",
          cluster_dim.x, cluster_dim.y, cluster_dim.z, hostFun);
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaErrorInvalidClusterSize;
    }
    dim3 gd = config.grid_dim();
    if ((gd.x % cluster_dim.x) != 0 || (gd.y % cluster_dim.y) != 0 ||
        (gd.z % cluster_dim.z) != 0) {
      printf(
          "GPGPU-Sim PTX: ERROR ** gridDim=(%u,%u,%u) not a multiple of "
          "clusterDim=(%u,%u,%u)\n",
          gd.x, gd.y, gd.z, cluster_dim.x, cluster_dim.y, cluster_dim.z);
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaErrorInvalidClusterSize;
    }
    // A GPC's SM count is physical capacity, not the architectural CTA
    // cluster limit. TMA rank masks cover at most 16 CTAs; sizes above the
    // portable limit of 8 require an explicit opt-in.
    gpgpu_sim *gpu_for_check =
        context->get_device()->get_gpgpu();
    unsigned n_cores = 1;
    if (gpu_for_check) {
      n_cores = gpu_for_check->getShaderCoreConfig()
                    ->n_simt_cores_per_cluster;
      if (n_cores == 0) n_cores = 1;
    }
    const unsigned architecture_limit =
        entry_for_cluster && entry_for_cluster->nonportable_cluster_size_allowed()
            ? 16 : 8;
    const unsigned limit = std::min(n_cores, architecture_limit);
    if (config.has_preferred_cluster_dim()) {
      dim3 pref = config.preferred_cluster_dim();
      auto multiple = [](unsigned p, unsigned r) {
        return p > 0 && r > 0 && (p % r) == 0;
      };
      if (!multiple(pref.x, cluster_dim.x) ||
          !multiple(pref.y, cluster_dim.y) ||
          !multiple(pref.z, cluster_dim.z) || (gd.x % pref.x) != 0 ||
          (gd.y % pref.y) != 0 || (gd.z % pref.z) != 0) {
        printf(
            "GPGPU-Sim PTX: ERROR ** preferred clusterDim=(%u,%u,%u) must "
            "be a positive multiple of clusterDim=(%u,%u,%u) dividing "
            "gridDim=(%u,%u,%u)\n",
            pref.x, pref.y, pref.z, cluster_dim.x, cluster_dim.y,
            cluster_dim.z, gd.x, gd.y, gd.z);
        ctx->api->g_cuda_launch_stack.pop_back();
        return g_last_cudaError = cudaErrorInvalidClusterSize;
      }
      // Best effort: use preferred when it fits this device/architecture,
      // otherwise fall back to the regular cluster dimension.
      const unsigned long long pref_prod =
          (unsigned long long)pref.x * pref.y * pref.z;
      if (pref.x <= limit && pref.y <= limit && pref.z <= limit &&
          pref_prod <= limit)
        cluster_dim = pref;
    }
    // Bound each dimension before multiplying: three unsigned dimensions
    // can otherwise wrap to a small value and bypass the cluster limit.
    if (cluster_dim.x > limit || cluster_dim.y > limit ||
        cluster_dim.z > limit ||
        cluster_dim.x * cluster_dim.y * cluster_dim.z > limit) {
      printf(
          "GPGPU-Sim PTX: ERROR ** cluster dimensions (%u,%u,%u) exceed "
          "supported limit %u (config capacity %u)\n",
          cluster_dim.x, cluster_dim.y, cluster_dim.z, limit, n_cores);
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaErrorInvalidClusterSize;
    }
  }

  {
    // Stream capture: record the launch as a kernel node instead of
    // enqueueing it.  Argument bytes are deep-copied from the packed
    // launch configuration, so repeated graph launches are independent
    // of the caller's argument storage.
    CaptureSession *capture_session = nullptr;
    cudaError_t capture_error =
        capture_gate((cudaStream_t)stream, "kernel launch", &capture_session);
    if (capture_error != cudaSuccess) {
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = capture_error;
    }
    if (capture_session) {
      std::lock_guard<std::mutex> guard(registry().lock);
      Node *node = add_node_locked(capture_session->graph,
                                   cudaGraphNodeTypeKernel, {});
      node->func = hostFun;
      node->grid_dim = config.grid_dim();
      node->block_dim = config.block_dim();
      node->shared_mem = (unsigned)config.shared_mem();
      node->has_cluster = cluster_launch;
      node->cluster_dim = cluster_dim;
      node->cluster_sched_policy = config.cluster_sched_policy();
      // kernel_config::set_arg push_fronts, so get_args() is in reverse
      // parameter order; store node args in parameter order (matching
      // explicit kernel nodes), or replay's cudaSetupArgument sequence
      // would reverse them a second time and bind values to the wrong
      // parameters.
      const gpgpu_ptx_sim_arg_list_t captured_args = config.get_args();
      for (auto it = captured_args.rbegin(); it != captured_args.rend();
           ++it) {
        KernelArg copied;
        copied.offset = it->m_offset;
        copied.bytes.resize(it->m_nbytes);
        if (it->m_nbytes)
          memcpy(copied.bytes.data(), it->m_start, it->m_nbytes);
        node->args.push_back(std::move(copied));
      }
      node->rebuild_arg_ptrs();
      capture_advance_locked(capture_session, (cudaStream_t)stream, node);
      ctx->api->g_cuda_launch_stack.pop_back();
      return g_last_cudaError = cudaSuccess;
    }
  }

  kernel_info_t *grid = NULL;
  if (sass_functional) {
    grid = new kernel_info_t(config.grid_dim(), config.block_dim(),
                             launch_kernel_name, ctx,
                             stream ? stream->get_uid() : 0,
                             launch_fatbin_handle);
    grid->set_resource_usage({
        sass_resources.registers, sass_resources.static_shared,
        sass_resources.local_memory, sass_resources.stack_size});
    const gpgpu_ptx_sim_arg_list_t arguments = config.get_args();
    for (const gpgpu_ptx_sim_arg &argument : arguments)
      grid->get_param_memory()->write(argument.m_offset, argument.m_nbytes,
                                      argument.m_start, NULL, NULL);
  } else {
    grid = ctx->api->gpgpu_cuda_ptx_sim_init_grid(
        hostFun, config.get_args(), config.grid_dim(), config.block_dim(),
        context, stream ? stream->get_uid() : 0);
  }

  if (g_pending_coop_barrier) {
    grid->set_coop_barrier_addr(g_pending_coop_barrier);
    g_pending_coop_barrier = 0;
  }

  grid->set_cluster_sched_policy(
      config.cluster_sched_policy() >= 0
          ? config.cluster_sched_policy()
          : (entry_for_cluster
                 ? entry_for_cluster->get_cluster_sched_policy()
                 : 0));
  if (cluster_launch) {
    grid->set_cluster_launch(cluster_dim);
    printf(
        "GPGPU-Sim PTX: Thread Block Cluster launch clusterDim=(%u,%u,%u) "
        "ctas_per_cluster=%u\n",
        cluster_dim.x, cluster_dim.y, cluster_dim.z,
        grid->get_ctas_per_cluster());
  }

  // Handle dynamic shared memory for extern shared symbols and record the
  // per-launch dynamic shared memory size on the kernel grid object
  size_t shared_mem_size = config.shared_mem();
  grid->set_dynamic_smem((unsigned)shared_mem_size);
  if (shared_mem_size > 0 && !sass_functional) {
    function_info *func_info = grid->entry();
    func_info->alloc_dyn_shared_mem(shared_mem_size);
  }

  // do dynamic PDOM analysis for performance simulation scenario
  std::string kname = grid->name();
  if (sass_functional) {
    printf("FlashGPU-Sim SASS: skipping PTX PDOM analysis for '%s'.\n",
           kname.c_str());
  } else if (grid->entry()->is_pdom_set()) {
    printf("GPGPU-Sim PTX: PDOM analysis already done for %s \n",
           kname.c_str());
  } else {
    printf("GPGPU-Sim PTX: finding reconvergence points for \'%s\'...\n",
           kname.c_str());
    grid->entry()->do_pdom();
    grid->entry()->set_pdom();
  }
  dim3 gridDim = config.grid_dim();
  dim3 blockDim = config.block_dim();

  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  checkpoint *g_checkpoint;
  g_checkpoint = new checkpoint();
  class memory_space *global_mem;
  global_mem = gpu->get_global_memory();

  if (gpu->resume_option == 1 && (grid->get_uid() == gpu->resume_kernel)) {
    char f1name[2048];
    snprintf(f1name, 2048, "checkpoint_files/global_mem_%d.txt",
             grid->get_uid());

    g_checkpoint->load_global_mem(global_mem, f1name);
    for (unsigned i = 0; i < gpu->resume_CTA; i++) grid->increment_cta_id();
  }
  if (gpu->resume_option == 1 && (grid->get_uid() < gpu->resume_kernel)) {
    char f1name[2048];
    snprintf(f1name, 2048, "checkpoint_files/global_mem_%d.txt",
             grid->get_uid());

    g_checkpoint->load_global_mem(global_mem, f1name);
    printf("Skipping kernel %d as resuming from kernel %d\n", grid->get_uid(),
           gpu->resume_kernel);
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaSuccess;
  }
  if (gpu->checkpoint_option == 1 &&
      (grid->get_uid() > (unsigned)gpu->checkpoint_kernel)) {
    printf("Skipping kernel %d as checkpoint from kernel %d\n", grid->get_uid(),
           gpu->checkpoint_kernel);
    ctx->api->g_cuda_launch_stack.pop_back();
    return g_last_cudaError = cudaSuccess;
  }
  printf(
      "GPGPU-Sim PTX: pushing kernel \'%s\' to stream %u, gridDim= (%u,%u,%u) "
      "blockDim = (%u,%u,%u) \n",
      kname.c_str(), stream ? stream->get_uid() : 0, gridDim.x, gridDim.y,
      gridDim.z, blockDim.x, blockDim.y, blockDim.z);
  printf("GPGPU-Sim PTX: runtime launch kernel mangled='%s'\n",
         kname.c_str());
  stream_operation op(grid, ctx->func_sim->g_ptx_sim_mode, stream);
  ctx->the_gpgpusim->g_stream_manager->push(op);
  ctx->api->g_cuda_launch_stack.pop_back();
  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaMallocInternal(void **devPtr, size_t size,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  {
    cudaError_t capture_error = capture_unsafe_gate("cudaMalloc");
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  *devPtr = context->get_device()->get_gpgpu()->gpu_malloc(size);
  if (*devPtr) {
    ctx->api->g_mallocPtr_Size[(unsigned long long)*devPtr] = size;
    register_allocation(*devPtr, size);
  }
  if (g_debug_execution >= 3) {
    printf("GPGPU-Sim PTX: cudaMallocing %zu bytes starting at 0x%llx..\n",
           size, (unsigned long long)*devPtr);
  }
  if (*devPtr) {
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

cudaError_t cudaMallocHostInternal(void **ptr, size_t size,
                                   gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *ptr = malloc(size);
  if (*ptr) {
    // track pinned memory size allocated in the host so that same amount of
    // memory is also allocated in GPU.
    ctx->api->pinned_memory_size[*ptr] = size;
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

// SST malloc done by vanadis, we just need to record the memory addr
cudaError_t CUDARTAPI cudaMallocHostSSTInternal(
    void *addr, size_t size, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // track pinned memory size allocated in the host so that same amount of
  // memory is also allocated in GPU.
  ctx->api->pinned_memory_size[addr] = size;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaMallocPitchInternal(void **devPtr, size_t *pitch, size_t width,
                        size_t height, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  {
    cudaError_t capture_error = capture_unsafe_gate("cudaMallocPitch");
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  }
  unsigned malloc_width_inbytes = width;
  printf("GPGPU-Sim PTX: cudaMallocPitch (width = %d)\n", malloc_width_inbytes);
  CUctx_st *context = GPGPUSim_Context(ctx);
  *devPtr = context->get_device()->get_gpgpu()->gpu_malloc(
      malloc_width_inbytes * height);
  pitch[0] = malloc_width_inbytes;
  if (*devPtr)
    register_allocation(*devPtr, malloc_width_inbytes * height);
  if (*devPtr) {
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

cudaError_t cudaHostGetDevicePointerInternal(void **pDevice, void *pHost,
                                             unsigned int flags,
                                             gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // only cpu memory allocation happens in cudaHostAlloc. Linking with device
  // pointer to pinned memory happens here.
  // TODO: once kernel is executed, the contents in global pointer of GPU must
  // be copied back to CPU host pointer!
  flags = 0;
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  std::map<void *, size_t>::const_iterator i =
      ctx->api->pinned_memory_size.find(pHost);
  assert(i != ctx->api->pinned_memory_size.end());
  size_t size = i->second;
  *pDevice = gpu->gpu_malloc(size);
  if (g_debug_execution >= 3) {
    printf("GPGPU-Sim PTX: cudaMallocing %zu bytes starting at 0x%llx..\n",
           size, (unsigned long long)*pDevice);
    ctx->api->g_mallocPtr_Size[(unsigned long long)*pDevice] = size;
  }
  if (*pDevice) {
    ctx->api->pinned_memory[pHost] = pDevice;
    // Copy contents in cpu to gpu
    gpu->memcpy_to_gpu((size_t)*pDevice, pHost, size);
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

__host__ cudaError_t CUDARTAPI cudaMallocArrayInternal(
    struct cudaArray **array, const struct cudaChannelFormatDesc *desc,
    size_t width, size_t height __dv(1), gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  unsigned size =
      width * height * ((desc->x + desc->y + desc->z + desc->w) / 8);
  CUctx_st *context = GPGPUSim_Context(ctx);
  (*array) = (struct cudaArray *)calloc(1, sizeof(struct cudaArray));
  (*array)->desc = *desc;
  (*array)->width = width;
  (*array)->height = height;
  (*array)->depth = 1;
  (*array)->num_levels = 1;
  (*array)->size = size;
  (*array)->dimensions = height > 1 ? 2 : 1;
  // Keep the full device address in devPtr: the heap base does not fit
  // in 32 bits, so deriving devPtr from the truncated devPtr32 would
  // alias the first array to address 0 (and report allocation failure).
  ((*array)->devPtr) =
      context->get_device()->get_gpgpu()->gpu_mallocarray(size);
  ((*array)->devPtr32) = (int)(long long)((*array)->devPtr);
  printf("GPGPU-Sim PTX: cudaMallocArray: devPtr32 = %d\n",
         ((*array)->devPtr32));
  if (((*array)->devPtr)) {
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }
}

namespace {
// Classify a cudaMemcpyDefault peer against the simulator address map:
// heap allocations in [GLOBAL_HEAP_START, dev_malloc watermark) and
// registered __constant__/__device__ variables. A bare address threshold
// cannot work: ASLR host pointers sit above the heap, while non-PIE host
// pointers sit below the static-symbol region.
bool is_device_pointer(gpgpu_context *ctx, const void *ptr) {
  if (!ptr) return false;
  const unsigned long long addr = (unsigned long long)(size_t)ptr;
  gpgpu_t *gpu = GPGPUSim_Context(ctx)->get_device()->get_gpgpu();
  if (addr >= GLOBAL_HEAP_START && addr < gpu->get_dev_malloc())
    return true;
  if (flash_gpgpu_sim::sass::runtime_functional_requested())
    return flash_gpgpu_sim::sass::runtime_device_global_contains(addr);
  return ctx->func_sim->gpgpu_ptx_sim_is_symbol_address(addr, gpu);
}

// cudaStreamLegacy and cudaStreamPerThread are sentinel values, not
// CUstream_st objects; both name the default stream here.
cudaStream_t normalize_legacy_stream(cudaStream_t stream) {
  if (stream == cudaStreamLegacy || stream == cudaStreamPerThread)
    return 0;
  return stream;
}
}  // namespace

// ---------------------------------------------------------------------------
// Texture/surface objects and CUDA arrays.
//
// Objects are registered in the gpgpu_t registry and handed to the
// application (and kernels) as opaque 64-bit handles; PTX tex/suld
// resolve the handle back to the backing cudaArray.  Linear and
// pitch2D resources synthesize an array view over the caller's device
// allocation so one addressing path serves every resource type.
// ---------------------------------------------------------------------------
namespace {

gpgpu_t *ts_gpu() {
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  return context->get_device()->get_gpgpu();
}

int ts_texel_bytes(const struct cudaChannelFormatDesc &d) {
  int bytes = (d.x + d.y + d.z + d.w) / 8;
  return bytes > 0 ? bytes : 4;
}

struct cudaArray *ts_alloc_array(const struct cudaChannelFormatDesc *desc,
                                 size_t width, size_t height, size_t depth,
                                 unsigned flags) {
  struct cudaArray *array =
      (struct cudaArray *)calloc(1, sizeof(struct cudaArray));
  array->desc = *desc;
  array->width = (int)width;
  array->height = (int)height;
  array->depth = depth ? (int)depth : 1;
  array->dimensions = depth > 1 ? 3 : (height > 1 ? 2 : 1);
  array->flags = flags;
  array->num_levels = 1;
  size_t size = width * (height ? height : 1) * (depth ? depth : 1) *
                ts_texel_bytes(*desc);
  array->size = (int)size;
  array->devPtr = ts_gpu()->gpu_mallocarray(size);
  array->devPtr32 = (int)(long long)array->devPtr;
  return array;
}

cudaError_t ts_object_from_resource(const struct cudaResourceDesc *res,
                                    const struct cudaTextureDesc *tex,
                                    const struct cudaResourceViewDesc *view,
                                    bool is_surface, tex_surf_object *obj) {
  if (!res) return cudaErrorInvalidValue;
  obj->is_surface = is_surface;
  obj->resource_type = (int)res->resType;
  switch (res->resType) {
    case cudaResourceTypeArray:
      if (!res->res.array.array) return cudaErrorInvalidValue;
      obj->array = res->res.array.array;
      break;
    case cudaResourceTypeMipmappedArray:
      if (!res->res.mipmap.mipmap) return cudaErrorInvalidValue;
      obj->array = (const struct cudaArray *)res->res.mipmap.mipmap;
      break;
    case cudaResourceTypeLinear:
    case cudaResourceTypePitch2D: {
      if (is_surface) return cudaErrorInvalidValue;
      struct cudaArray *array =
          (struct cudaArray *)calloc(1, sizeof(struct cudaArray));
      if (res->resType == cudaResourceTypeLinear) {
        if (!res->res.linear.devPtr) return cudaErrorInvalidValue;
        array->desc = res->res.linear.desc;
        array->width =
            (int)(res->res.linear.sizeInBytes / ts_texel_bytes(array->desc));
        array->height = 1;
        array->size = (int)res->res.linear.sizeInBytes;
        array->devPtr = res->res.linear.devPtr;
        obj->resource_dev_ptr = res->res.linear.devPtr;
        obj->resource_size = res->res.linear.sizeInBytes;
      } else {
        if (!res->res.pitch2D.devPtr) return cudaErrorInvalidValue;
        array->desc = res->res.pitch2D.desc;
        array->width = (int)res->res.pitch2D.width;
        array->height = (int)res->res.pitch2D.height;
        array->pitch = res->res.pitch2D.pitchInBytes;
        array->size = (int)(res->res.pitch2D.pitchInBytes *
                            res->res.pitch2D.height);
        array->devPtr = res->res.pitch2D.devPtr;
        obj->resource_dev_ptr = res->res.pitch2D.devPtr;
        obj->resource_pitch = res->res.pitch2D.pitchInBytes;
      }
      array->depth = 1;
      array->dimensions = array->height > 1 ? 2 : 1;
      array->num_levels = 1;
      array->devPtr32 = (int)(long long)array->devPtr;
      obj->array = array;
      obj->owns_array = true;
      break;
    }
    default:
      return cudaErrorInvalidValue;
  }
  if (tex) {
    obj->address_mode[0] = (int)tex->addressMode[0];
    obj->address_mode[1] = (int)tex->addressMode[1];
    obj->address_mode[2] = (int)tex->addressMode[2];
    obj->filter_mode = (int)tex->filterMode;
    obj->read_mode = (int)tex->readMode;
    obj->sRGB = tex->sRGB;
    for (int i = 0; i < 4; i++) obj->border_color[i] = tex->borderColor[i];
    obj->normalized_coords = tex->normalizedCoords;
    obj->max_anisotropy = tex->maxAnisotropy;
    obj->mipmap_filter_mode = (int)tex->mipmapFilterMode;
    obj->mipmap_level_bias = tex->mipmapLevelBias;
    obj->min_mipmap_level_clamp = tex->minMipmapLevelClamp;
    obj->max_mipmap_level_clamp = tex->maxMipmapLevelClamp;
    obj->seamless_cubemap = tex->seamlessCubemap;
  }
  if (view) {
    obj->view_format = (int)view->format;
    obj->view_width = view->width;
    obj->view_height = view->height;
    obj->view_depth = view->depth;
    obj->first_mipmap_level = view->firstMipmapLevel;
    obj->last_mipmap_level = view->lastMipmapLevel;
    obj->first_layer = view->firstLayer;
    obj->last_layer = view->lastLayer;
  }
  return cudaSuccess;
}

void ts_resource_desc(const tex_surf_object *obj,
                      struct cudaResourceDesc *res) {
  memset(res, 0, sizeof(*res));
  res->resType = (enum cudaResourceType)obj->resource_type;
  switch (res->resType) {
    case cudaResourceTypeArray:
      res->res.array.array = (cudaArray_t)obj->array;
      break;
    case cudaResourceTypeMipmappedArray:
      res->res.mipmap.mipmap = (cudaMipmappedArray_t)obj->array;
      break;
    case cudaResourceTypeLinear:
      res->res.linear.devPtr = obj->resource_dev_ptr;
      res->res.linear.desc = obj->array->desc;
      res->res.linear.sizeInBytes = obj->resource_size;
      break;
    case cudaResourceTypePitch2D:
      res->res.pitch2D.devPtr = obj->resource_dev_ptr;
      res->res.pitch2D.desc = obj->array->desc;
      res->res.pitch2D.width = obj->array->width;
      res->res.pitch2D.height = obj->array->height;
      res->res.pitch2D.pitchInBytes = obj->resource_pitch;
      break;
  }
}

}  // namespace

// The texture/surface runtime entry points below sit outside the
// extern "C" block further down, so each carries its own extern "C";
// without it they export C++-mangled names and applications fail to
// resolve them against the simulator's libcudart.
extern "C" __host__ cudaError_t CUDARTAPI cudaCreateTextureObject(
    cudaTextureObject_t *pTexObject, const struct cudaResourceDesc *pResDesc,
    const struct cudaTextureDesc *pTexDesc,
    const struct cudaResourceViewDesc *pResViewDesc) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pTexObject || !pTexDesc) return g_last_cudaError = cudaErrorInvalidValue;
  tex_surf_object obj;
  cudaError_t err =
      ts_object_from_resource(pResDesc, pTexDesc, pResViewDesc, false, &obj);
  if (err != cudaSuccess) return g_last_cudaError = err;
  *pTexObject = ts_gpu()->create_tex_surf_object(obj);
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI
cudaDestroyTextureObject(cudaTextureObject_t texObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return g_last_cudaError =
             ts_gpu()->destroy_tex_surf_object(texObject, false)
                 ? cudaSuccess
                 : cudaErrorInvalidValue;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaGetTextureObjectResourceDesc(
    struct cudaResourceDesc *pResDesc, cudaTextureObject_t texObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const tex_surf_object *obj = ts_gpu()->lookup_tex_surf_object(texObject);
  if (!obj || obj->is_surface || !pResDesc)
    return g_last_cudaError = cudaErrorInvalidValue;
  ts_resource_desc(obj, pResDesc);
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaGetTextureObjectTextureDesc(
    struct cudaTextureDesc *pTexDesc, cudaTextureObject_t texObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const tex_surf_object *obj = ts_gpu()->lookup_tex_surf_object(texObject);
  if (!obj || obj->is_surface || !pTexDesc)
    return g_last_cudaError = cudaErrorInvalidValue;
  memset(pTexDesc, 0, sizeof(*pTexDesc));
  for (int i = 0; i < 3; i++)
    pTexDesc->addressMode[i] =
        (enum cudaTextureAddressMode)obj->address_mode[i];
  pTexDesc->filterMode = (enum cudaTextureFilterMode)obj->filter_mode;
  pTexDesc->readMode = (enum cudaTextureReadMode)obj->read_mode;
  pTexDesc->sRGB = obj->sRGB;
  for (int i = 0; i < 4; i++) pTexDesc->borderColor[i] = obj->border_color[i];
  pTexDesc->normalizedCoords = obj->normalized_coords;
  pTexDesc->maxAnisotropy = obj->max_anisotropy;
  pTexDesc->mipmapFilterMode =
      (enum cudaTextureFilterMode)obj->mipmap_filter_mode;
  pTexDesc->mipmapLevelBias = obj->mipmap_level_bias;
  pTexDesc->minMipmapLevelClamp = obj->min_mipmap_level_clamp;
  pTexDesc->maxMipmapLevelClamp = obj->max_mipmap_level_clamp;
  pTexDesc->seamlessCubemap = obj->seamless_cubemap;
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaGetTextureObjectResourceViewDesc(
    struct cudaResourceViewDesc *pResViewDesc,
    cudaTextureObject_t texObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const tex_surf_object *obj = ts_gpu()->lookup_tex_surf_object(texObject);
  if (!obj || obj->is_surface || !pResViewDesc)
    return g_last_cudaError = cudaErrorInvalidValue;
  memset(pResViewDesc, 0, sizeof(*pResViewDesc));
  pResViewDesc->format = (enum cudaResourceViewFormat)obj->view_format;
  pResViewDesc->width = obj->view_width;
  pResViewDesc->height = obj->view_height;
  pResViewDesc->depth = obj->view_depth;
  pResViewDesc->firstMipmapLevel = obj->first_mipmap_level;
  pResViewDesc->lastMipmapLevel = obj->last_mipmap_level;
  pResViewDesc->firstLayer = obj->first_layer;
  pResViewDesc->lastLayer = obj->last_layer;
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaCreateSurfaceObject(
    cudaSurfaceObject_t *pSurfObject,
    const struct cudaResourceDesc *pResDesc) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pSurfObject) return g_last_cudaError = cudaErrorInvalidValue;
  tex_surf_object obj;
  cudaError_t err = ts_object_from_resource(pResDesc, NULL, NULL, true, &obj);
  if (err != cudaSuccess) return g_last_cudaError = err;
  *pSurfObject = ts_gpu()->create_tex_surf_object(obj);
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI
cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return g_last_cudaError =
             ts_gpu()->destroy_tex_surf_object(surfObject, true)
                 ? cudaSuccess
                 : cudaErrorInvalidValue;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaGetSurfaceObjectResourceDesc(
    struct cudaResourceDesc *pResDesc, cudaSurfaceObject_t surfObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const tex_surf_object *obj = ts_gpu()->lookup_tex_surf_object(surfObject);
  if (!obj || !obj->is_surface || !pResDesc)
    return g_last_cudaError = cudaErrorInvalidValue;
  ts_resource_desc(obj, pResDesc);
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaMalloc3DArray(
    cudaArray_t *array, const struct cudaChannelFormatDesc *desc,
    struct cudaExtent extent, unsigned int flags) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!array || !desc) return g_last_cudaError = cudaErrorInvalidValue;
  *array = ts_alloc_array(desc, extent.width, extent.height, extent.depth,
                          flags);
  return g_last_cudaError =
             (*array)->devPtr ? cudaSuccess : cudaErrorMemoryAllocation;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaMallocMipmappedArray(
    cudaMipmappedArray_t *mipmappedArray,
    const struct cudaChannelFormatDesc *desc, struct cudaExtent extent,
    unsigned int numLevels, unsigned int flags) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!mipmappedArray || !desc || numLevels == 0)
    return g_last_cudaError = cudaErrorInvalidValue;
  struct cudaArray *top =
      (struct cudaArray *)calloc(1, sizeof(struct cudaArray));
  top->desc = *desc;
  top->width = (int)extent.width;
  top->height = (int)extent.height;
  top->depth = extent.depth ? (int)extent.depth : 1;
  top->dimensions = extent.depth > 1 ? 3 : (extent.height > 1 ? 2 : 1);
  top->flags = flags;
  top->num_levels = numLevels;
  top->levels =
      (struct cudaArray **)calloc(numLevels, sizeof(struct cudaArray *));
  size_t w = extent.width, h = extent.height, d = extent.depth;
  for (unsigned level = 0; level < numLevels; level++) {
    top->levels[level] = ts_alloc_array(desc, w, h, d, flags);
    if (w > 1) w /= 2;
    if (h > 1) h /= 2;
    // Depth only shrinks for true 3D arrays; layered/cubemap depth
    // is a layer count and stays constant across levels.
    if (d > 1 && !(flags & (cudaArrayLayered | cudaArrayCubemap))) d /= 2;
  }
  top->devPtr = top->levels[0]->devPtr;
  top->devPtr32 = top->levels[0]->devPtr32;
  top->size = top->levels[0]->size;
  *mipmappedArray = (cudaMipmappedArray_t)top;
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaGetMipmappedArrayLevel(
    cudaArray_t *levelArray, cudaMipmappedArray_const_t mipmappedArray,
    unsigned int level) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const struct cudaArray *top = (const struct cudaArray *)mipmappedArray;
  if (!levelArray || !top || !top->levels || level >= top->num_levels)
    return g_last_cudaError = cudaErrorInvalidValue;
  *levelArray = top->levels[level];
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI
cudaFreeMipmappedArray(cudaMipmappedArray_t mipmappedArray) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  struct cudaArray *top = (struct cudaArray *)mipmappedArray;
  if (!top) return g_last_cudaError = cudaErrorInvalidValue;
  if (top->levels) {
    for (unsigned level = 0; level < top->num_levels; level++)
      free(top->levels[level]);
    free(top->levels);
  }
  free(top);
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaArrayGetInfo(
    struct cudaChannelFormatDesc *desc, struct cudaExtent *extent,
    unsigned int *flags, cudaArray_const_t array) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!array) return g_last_cudaError = cudaErrorInvalidValue;
  if (desc) *desc = array->desc;
  if (extent) {
    extent->width = array->width;
    extent->height = array->height;
    extent->depth = array->depth;
  }
  if (flags) *flags = array->flags;
  return g_last_cudaError = cudaSuccess;
}

namespace {

// Row-wise copy between a CUDA array and linear memory (or another
// array), honoring byte x-offsets, row offsets and pitches.
cudaError_t ts_array_copy(void *dst, size_t dpitch, const void *src,
                          size_t spitch, size_t width_bytes, size_t height,
                          enum cudaMemcpyKind kind, bool dst_is_array,
                          bool src_is_array) {
  gpgpu_t *gpu = ts_gpu();
  for (size_t row = 0; row < height; row++) {
    const char *s = (const char *)src + row * spitch;
    char *d = (char *)dst + row * dpitch;
    switch (kind) {
      case cudaMemcpyHostToDevice:
        gpu->memcpy_to_gpu((size_t)d, s, width_bytes);
        break;
      case cudaMemcpyDeviceToHost:
        gpu->memcpy_from_gpu(d, (size_t)s, width_bytes);
        break;
      case cudaMemcpyDeviceToDevice:
        gpu->memcpy_gpu_to_gpu((size_t)d, (size_t)s, width_bytes);
        break;
      case cudaMemcpyDefault:
        if (dst_is_array && !src_is_array)
          gpu->memcpy_to_gpu((size_t)d, s, width_bytes);
        else if (src_is_array && !dst_is_array)
          gpu->memcpy_from_gpu(d, (size_t)s, width_bytes);
        else
          gpu->memcpy_gpu_to_gpu((size_t)d, (size_t)s, width_bytes);
        break;
      default:
        return cudaErrorInvalidValue;
    }
  }
  return cudaSuccess;
}

size_t ts_array_pitch(const struct cudaArray *array) {
  return array->pitch ? array->pitch
                      : (size_t)array->width * ts_texel_bytes(array->desc);
}

char *ts_array_ptr(const struct cudaArray *array, size_t w_offset_bytes,
                   size_t h_offset) {
  return (char *)array->devPtr + h_offset * ts_array_pitch(array) +
         w_offset_bytes;
}

}  // namespace

extern "C" __host__ cudaError_t CUDARTAPI cudaMemcpy3D(
    const struct cudaMemcpy3DParms *p) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  cudaError_t capture_error = capture_unsafe_gate("cudaMemcpy3D");
  if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  if (!p) return g_last_cudaError = cudaErrorInvalidValue;
  if (!p->srcArray && !p->dstArray) {
    // Pitched-pointer copies keep the stream-ordered async path.
    cudaError_t err = cudaMemcpy3DAsync(p, 0);
    if (err != cudaSuccess) return err;
    GPGPU_Context()->synchronize();
    return g_last_cudaError = cudaSuccess;
  }
  // Resolve source/destination base pointers and pitches; array
  // operands use the array pitch, pitched pointers their own.
  const char *src_base;
  char *dst_base;
  size_t spitch, dpitch;
  bool src_is_array = p->srcArray != NULL;
  bool dst_is_array = p->dstArray != NULL;
  if (src_is_array) {
    const struct cudaArray *a = (const struct cudaArray *)p->srcArray;
    spitch = ts_array_pitch(a);
    src_base = (const char *)a->devPtr + p->srcPos.z * spitch * a->height +
               p->srcPos.y * spitch + p->srcPos.x;
  } else {
    spitch = p->srcPtr.pitch;
    src_base = (const char *)p->srcPtr.ptr + p->srcPos.z * spitch *
                                                 p->srcPtr.ysize +
               p->srcPos.y * spitch + p->srcPos.x;
  }
  if (dst_is_array) {
    const struct cudaArray *a = (const struct cudaArray *)p->dstArray;
    dpitch = ts_array_pitch(a);
    dst_base = (char *)a->devPtr + p->dstPos.z * dpitch * a->height +
               p->dstPos.y * dpitch + p->dstPos.x;
  } else {
    dpitch = p->dstPtr.pitch;
    dst_base = (char *)p->dstPtr.ptr + p->dstPos.z * dpitch *
                                           p->dstPtr.ysize +
               p->dstPos.y * dpitch + p->dstPos.x;
  }
  size_t src_slice = spitch * (src_is_array
                                   ? ((const struct cudaArray *)p->srcArray)
                                         ->height
                                   : p->srcPtr.ysize);
  size_t dst_slice = dpitch * (dst_is_array
                                   ? ((const struct cudaArray *)p->dstArray)
                                         ->height
                                   : p->dstPtr.ysize);
  for (size_t z = 0; z < p->extent.depth; z++) {
    cudaError_t err = ts_array_copy(dst_base + z * dst_slice, dpitch,
                                    src_base + z * src_slice, spitch,
                                    p->extent.width, p->extent.height,
                                    p->kind, dst_is_array, src_is_array);
    if (err != cudaSuccess) return g_last_cudaError = err;
  }
  return g_last_cudaError = cudaSuccess;
}

// Legacy surface references.  The surfaceReference type was removed
// from the runtime headers, so these take the reference as an opaque
// pointer; the registry keys bindings by that pointer and by name.
extern "C" void __cudaRegisterSurface(void **fatCubinHandle,
                                      const void *hostVar,
                                      const void **deviceAddress,
                                      const char *deviceName, int dim,
                                      int ext) {
  (void)fatCubinHandle;
  (void)deviceAddress;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  std::string devStr(deviceName);
  if (devStr.size() > 2 && devStr[0] == ':' && devStr[1] == ':')
    devStr = devStr.substr(2);
  ts_gpu()->gpgpu_ptx_sim_bindNameToSurface(devStr.c_str(), hostVar, dim, ext);
}

extern "C" __host__ cudaError_t CUDARTAPI cudaBindSurfaceToArray(
    const struct surfaceReference *surfref, const struct cudaArray *array,
    const struct cudaChannelFormatDesc *desc) {
  (void)desc;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!surfref || !array) return g_last_cudaError = cudaErrorInvalidValue;
  ts_gpu()->gpgpu_ptx_sim_bindSurfaceToArray(surfref, array);
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t CUDARTAPI cudaGetSurfaceReference(
    const struct surfaceReference **surfref, const char *symbol) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!surfref || !symbol) return g_last_cudaError = cudaErrorInvalidValue;
  const void *ref = ts_gpu()->find_surface_ref(symbol);
  if (!ref) return g_last_cudaError = cudaErrorInvalidSymbol;
  *surfref = (const struct surfaceReference *)ref;
  return g_last_cudaError = cudaSuccess;
}


// Driver-API texture/surface objects and references, backed by the
// same registry as the runtime API.
namespace {

cudaChannelFormatDesc ts_desc_from_cu_format(CUarray_format format,
                                             unsigned channels) {
  cudaChannelFormatDesc desc;
  int bits = 8;
  desc.f = cudaChannelFormatKindUnsigned;
  switch (format) {
    case CU_AD_FORMAT_UNSIGNED_INT8: bits = 8; break;
    case CU_AD_FORMAT_UNSIGNED_INT16: bits = 16; break;
    case CU_AD_FORMAT_UNSIGNED_INT32: bits = 32; break;
    case CU_AD_FORMAT_SIGNED_INT8:
      bits = 8; desc.f = cudaChannelFormatKindSigned; break;
    case CU_AD_FORMAT_SIGNED_INT16:
      bits = 16; desc.f = cudaChannelFormatKindSigned; break;
    case CU_AD_FORMAT_SIGNED_INT32:
      bits = 32; desc.f = cudaChannelFormatKindSigned; break;
    case CU_AD_FORMAT_HALF:
      bits = 16; desc.f = cudaChannelFormatKindFloat; break;
    case CU_AD_FORMAT_FLOAT:
      bits = 32; desc.f = cudaChannelFormatKindFloat; break;
    default: bits = 8; break;
  }
  desc.x = bits;
  desc.y = channels > 1 ? bits : 0;
  desc.z = channels > 2 ? bits : 0;
  desc.w = channels > 3 ? bits : 0;
  return desc;
}

CUarray_format ts_cu_format_from_desc(const cudaChannelFormatDesc &desc,
                                      int *channels) {
  *channels = (desc.x ? 1 : 0) + (desc.y ? 1 : 0) + (desc.z ? 1 : 0) +
              (desc.w ? 1 : 0);
  if (desc.f == cudaChannelFormatKindFloat)
    return desc.x == 16 ? CU_AD_FORMAT_HALF : CU_AD_FORMAT_FLOAT;
  if (desc.f == cudaChannelFormatKindSigned)
    return desc.x == 8 ? CU_AD_FORMAT_SIGNED_INT8
           : desc.x == 16 ? CU_AD_FORMAT_SIGNED_INT16
                          : CU_AD_FORMAT_SIGNED_INT32;
  return desc.x == 8 ? CU_AD_FORMAT_UNSIGNED_INT8
         : desc.x == 16 ? CU_AD_FORMAT_UNSIGNED_INT16
                        : CU_AD_FORMAT_UNSIGNED_INT32;
}

cudaError_t ts_object_from_cu_resource(const CUDA_RESOURCE_DESC *res,
                                       const CUDA_TEXTURE_DESC *tex,
                                       const CUDA_RESOURCE_VIEW_DESC *view,
                                       bool is_surface,
                                       tex_surf_object *obj) {
  if (!res) return cudaErrorInvalidValue;
  struct cudaResourceDesc r;
  memset(&r, 0, sizeof(r));
  r.resType = (enum cudaResourceType)res->resType;
  switch (res->resType) {
    case CU_RESOURCE_TYPE_ARRAY:
      r.res.array.array = (cudaArray_t)res->res.array.hArray;
      break;
    case CU_RESOURCE_TYPE_MIPMAPPED_ARRAY:
      r.res.mipmap.mipmap =
          (cudaMipmappedArray_t)res->res.mipmap.hMipmappedArray;
      break;
    case CU_RESOURCE_TYPE_LINEAR:
      r.res.linear.devPtr = (void *)(size_t)res->res.linear.devPtr;
      r.res.linear.desc = ts_desc_from_cu_format(res->res.linear.format,
                                                 res->res.linear.numChannels);
      r.res.linear.sizeInBytes = res->res.linear.sizeInBytes;
      break;
    case CU_RESOURCE_TYPE_PITCH2D:
      r.res.pitch2D.devPtr = (void *)(size_t)res->res.pitch2D.devPtr;
      r.res.pitch2D.desc = ts_desc_from_cu_format(
          res->res.pitch2D.format, res->res.pitch2D.numChannels);
      r.res.pitch2D.width = res->res.pitch2D.width;
      r.res.pitch2D.height = res->res.pitch2D.height;
      r.res.pitch2D.pitchInBytes = res->res.pitch2D.pitchInBytes;
      break;
    default:
      return cudaErrorInvalidValue;
  }
  struct cudaTextureDesc t;
  memset(&t, 0, sizeof(t));
  if (tex) {
    for (int i = 0; i < 3; i++)
      t.addressMode[i] = (enum cudaTextureAddressMode)tex->addressMode[i];
    t.filterMode = (enum cudaTextureFilterMode)tex->filterMode;
    // Driver flags: CU_TRSF_READ_AS_INTEGER / NORMALIZED / SRGB.
    t.readMode = (tex->flags & CU_TRSF_READ_AS_INTEGER)
                     ? cudaReadModeElementType
                     : cudaReadModeNormalizedFloat;
    t.normalizedCoords = (tex->flags & CU_TRSF_NORMALIZED_COORDINATES) ? 1 : 0;
    t.sRGB = (tex->flags & CU_TRSF_SRGB) ? 1 : 0;
    t.maxAnisotropy = tex->maxAnisotropy;
    t.mipmapFilterMode = (enum cudaTextureFilterMode)tex->mipmapFilterMode;
    t.mipmapLevelBias = tex->mipmapLevelBias;
    t.minMipmapLevelClamp = tex->minMipmapLevelClamp;
    t.maxMipmapLevelClamp = tex->maxMipmapLevelClamp;
    for (int i = 0; i < 4; i++) t.borderColor[i] = tex->borderColor[i];
  }
  struct cudaResourceViewDesc v;
  memset(&v, 0, sizeof(v));
  if (view) {
    v.format = (enum cudaResourceViewFormat)view->format;
    v.width = view->width;
    v.height = view->height;
    v.depth = view->depth;
    v.firstMipmapLevel = view->firstMipmapLevel;
    v.lastMipmapLevel = view->lastMipmapLevel;
    v.firstLayer = view->firstLayer;
    v.lastLayer = view->lastLayer;
  }
  return ts_object_from_resource(&r, tex ? &t : NULL, view ? &v : NULL,
                                 is_surface, obj);
}

void ts_cu_resource_desc(const tex_surf_object *obj, CUDA_RESOURCE_DESC *res) {
  memset(res, 0, sizeof(*res));
  res->resType = (CUresourcetype)obj->resource_type;
  int channels = 0;
  switch (res->resType) {
    case CU_RESOURCE_TYPE_ARRAY:
      res->res.array.hArray = (CUarray)obj->array;
      break;
    case CU_RESOURCE_TYPE_MIPMAPPED_ARRAY:
      res->res.mipmap.hMipmappedArray = (CUmipmappedArray)obj->array;
      break;
    case CU_RESOURCE_TYPE_LINEAR:
      res->res.linear.devPtr = (CUdeviceptr)(size_t)obj->resource_dev_ptr;
      res->res.linear.format =
          ts_cu_format_from_desc(obj->array->desc, &channels);
      res->res.linear.numChannels = channels;
      res->res.linear.sizeInBytes = obj->resource_size;
      break;
    case CU_RESOURCE_TYPE_PITCH2D:
      res->res.pitch2D.devPtr = (CUdeviceptr)(size_t)obj->resource_dev_ptr;
      res->res.pitch2D.format =
          ts_cu_format_from_desc(obj->array->desc, &channels);
      res->res.pitch2D.numChannels = channels;
      res->res.pitch2D.width = obj->array->width;
      res->res.pitch2D.height = obj->array->height;
      res->res.pitch2D.pitchInBytes = obj->resource_pitch;
      break;
    default:
      break;
  }
}

// Driver texture/surface reference state, keyed by the opaque ref
// pointer.  Named refs (cuModuleGetTexRef/SurfRef) also publish
// their binding into the named registry so PTX tex/suld by name
// resolve to the driver-bound array.
struct ts_driver_ref {
  tex_surf_object obj;
  std::string name;
  unsigned flags = 0;
};
std::map<const void *, ts_driver_ref> &ts_driver_refs() {
  static std::map<const void *, ts_driver_ref> refs;
  return refs;
}
ts_driver_ref *ts_ref_state(const void *ref, bool is_surface) {
  std::map<const void *, ts_driver_ref>::iterator it =
      ts_driver_refs().find(ref);
  if (it == ts_driver_refs().end()) {
    ts_driver_ref &state = ts_driver_refs()[ref];
    state.obj.is_surface = is_surface;
    return &state;
  }
  return &it->second;
}
void ts_ref_publish(ts_driver_ref *state) {
  if (!state->name.empty() && state->obj.array)
    ts_gpu()->set_named_tex_surf_object(state->name, state->obj);
}

}  // namespace

CUresult CUDAAPI cuTexObjectCreate(CUtexObject *pTexObject,
                                   const CUDA_RESOURCE_DESC *pResDesc,
                                   const CUDA_TEXTURE_DESC *pTexDesc,
                                   const CUDA_RESOURCE_VIEW_DESC *pResViewDesc) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pTexObject || !pTexDesc) return CUDA_ERROR_INVALID_VALUE;
  tex_surf_object obj;
  if (ts_object_from_cu_resource(pResDesc, pTexDesc, pResViewDesc, false,
                                 &obj) != cudaSuccess)
    return CUDA_ERROR_INVALID_VALUE;
  *pTexObject = ts_gpu()->create_tex_surf_object(obj);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectDestroy(CUtexObject texObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return ts_gpu()->destroy_tex_surf_object(texObject, false)
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc,
                                            CUtexObject texObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const tex_surf_object *obj = ts_gpu()->lookup_tex_surf_object(texObject);
  if (!obj || obj->is_surface || !pResDesc) return CUDA_ERROR_INVALID_VALUE;
  ts_cu_resource_desc(obj, pResDesc);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC *pTexDesc,
                                           CUtexObject texObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const tex_surf_object *obj = ts_gpu()->lookup_tex_surf_object(texObject);
  if (!obj || obj->is_surface || !pTexDesc) return CUDA_ERROR_INVALID_VALUE;
  memset(pTexDesc, 0, sizeof(*pTexDesc));
  for (int i = 0; i < 3; i++)
    pTexDesc->addressMode[i] = (CUaddress_mode)obj->address_mode[i];
  pTexDesc->filterMode = (CUfilter_mode)obj->filter_mode;
  pTexDesc->flags = (obj->read_mode == cudaReadModeElementType
                         ? CU_TRSF_READ_AS_INTEGER
                         : 0) |
                    (obj->normalized_coords
                         ? CU_TRSF_NORMALIZED_COORDINATES
                         : 0) |
                    (obj->sRGB ? CU_TRSF_SRGB : 0);
  pTexDesc->maxAnisotropy = obj->max_anisotropy;
  pTexDesc->mipmapFilterMode = (CUfilter_mode)obj->mipmap_filter_mode;
  pTexDesc->mipmapLevelBias = obj->mipmap_level_bias;
  pTexDesc->minMipmapLevelClamp = obj->min_mipmap_level_clamp;
  pTexDesc->maxMipmapLevelClamp = obj->max_mipmap_level_clamp;
  for (int i = 0; i < 4; i++) pTexDesc->borderColor[i] = obj->border_color[i];
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexObjectGetResourceViewDesc(
    CUDA_RESOURCE_VIEW_DESC *pResViewDesc, CUtexObject texObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const tex_surf_object *obj = ts_gpu()->lookup_tex_surf_object(texObject);
  if (!obj || obj->is_surface || !pResViewDesc)
    return CUDA_ERROR_INVALID_VALUE;
  memset(pResViewDesc, 0, sizeof(*pResViewDesc));
  pResViewDesc->format = (CUresourceViewFormat)obj->view_format;
  pResViewDesc->width = obj->view_width;
  pResViewDesc->height = obj->view_height;
  pResViewDesc->depth = obj->view_depth;
  pResViewDesc->firstMipmapLevel = obj->first_mipmap_level;
  pResViewDesc->lastMipmapLevel = obj->last_mipmap_level;
  pResViewDesc->firstLayer = obj->first_layer;
  pResViewDesc->lastLayer = obj->last_layer;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSurfObjectCreate(CUsurfObject *pSurfObject,
                                    const CUDA_RESOURCE_DESC *pResDesc) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pSurfObject) return CUDA_ERROR_INVALID_VALUE;
  tex_surf_object obj;
  if (ts_object_from_cu_resource(pResDesc, NULL, NULL, true, &obj) !=
      cudaSuccess)
    return CUDA_ERROR_INVALID_VALUE;
  *pSurfObject = ts_gpu()->create_tex_surf_object(obj);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSurfObjectDestroy(CUsurfObject surfObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return ts_gpu()->destroy_tex_surf_object(surfObject, true)
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuSurfObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc,
                                             CUsurfObject surfObject) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  const tex_surf_object *obj = ts_gpu()->lookup_tex_surf_object(surfObject);
  if (!obj || !obj->is_surface || !pResDesc) return CUDA_ERROR_INVALID_VALUE;
  ts_cu_resource_desc(obj, pResDesc);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetTexRef(CUtexref *pTexRef, CUmodule hmod,
                                   const char *name) {
  (void)hmod;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pTexRef || !name) return CUDA_ERROR_INVALID_VALUE;
  void *ref = calloc(1, 8);
  ts_driver_ref *state = ts_ref_state(ref, false);
  state->name = name;
  const tex_surf_object *named = ts_gpu()->get_named_tex_surf_object(name);
  if (named) state->obj = *named;
  *pTexRef = (CUtexref)ref;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetSurfRef(CUsurfref *pSurfRef, CUmodule hmod,
                                    const char *name) {
  (void)hmod;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pSurfRef || !name) return CUDA_ERROR_INVALID_VALUE;
  void *ref = calloc(1, 8);
  ts_driver_ref *state = ts_ref_state(ref, true);
  state->name = name;
  ts_gpu()->gpgpu_ptx_sim_bindNameToSurface(name, ref, 0, 0);
  const tex_surf_object *named = ts_gpu()->get_named_tex_surf_object(name);
  if (named && named->array) state->obj = *named;
  *pSurfRef = (CUsurfref)ref;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefCreate(CUtexref *pTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pTexRef) return CUDA_ERROR_INVALID_VALUE;
  void *ref = calloc(1, 8);
  ts_ref_state(ref, false);
  *pTexRef = (CUtexref)ref;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefDestroy(CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  ts_driver_refs().erase(hTexRef);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetArray(CUtexref hTexRef, CUarray hArray,
                                  unsigned int Flags) {
  (void)Flags;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef || !hArray) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->obj.array = (const struct cudaArray *)hArray;
  state->obj.resource_type = cudaResourceTypeArray;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetArray(CUarray *phArray, CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!phArray || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *phArray = (CUarray)ts_ref_state(hTexRef, false)->obj.array;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMipmappedArray(
    CUtexref hTexRef, CUmipmappedArray hMipmappedArray, unsigned int Flags) {
  (void)Flags;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef || !hMipmappedArray) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->obj.array = (const struct cudaArray *)hMipmappedArray;
  state->obj.resource_type = cudaResourceTypeMipmappedArray;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMipmappedArray(
    CUmipmappedArray *phMipmappedArray, CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!phMipmappedArray || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *phMipmappedArray =
      (CUmipmappedArray)ts_ref_state(hTexRef, false)->obj.array;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetAddress(size_t *ByteOffset, CUtexref hTexRef,
                                    CUdeviceptr dptr, size_t bytes) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  struct cudaResourceDesc res;
  memset(&res, 0, sizeof(res));
  res.resType = cudaResourceTypeLinear;
  res.res.linear.devPtr = (void *)(size_t)dptr;
  res.res.linear.desc = state->obj.array ? state->obj.array->desc
                                         : cudaChannelFormatDesc{32, 0, 0, 0,
                                                                 cudaChannelFormatKindUnsigned};
  res.res.linear.sizeInBytes = bytes;
  tex_surf_object obj = state->obj;
  if (ts_object_from_resource(&res, NULL, NULL, false, &obj) != cudaSuccess)
    return CUDA_ERROR_INVALID_VALUE;
  state->obj = obj;
  ts_ref_publish(state);
  if (ByteOffset) *ByteOffset = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetAddress2D(CUtexref hTexRef,
                                      const CUDA_ARRAY_DESCRIPTOR *desc,
                                      CUdeviceptr dptr, size_t Pitch) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef || !desc) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  struct cudaResourceDesc res;
  memset(&res, 0, sizeof(res));
  res.resType = cudaResourceTypePitch2D;
  res.res.pitch2D.devPtr = (void *)(size_t)dptr;
  res.res.pitch2D.desc =
      ts_desc_from_cu_format(desc->Format, desc->NumChannels);
  res.res.pitch2D.width = desc->Width;
  res.res.pitch2D.height = desc->Height;
  res.res.pitch2D.pitchInBytes = Pitch;
  tex_surf_object obj = state->obj;
  if (ts_object_from_resource(&res, NULL, NULL, false, &obj) != cudaSuccess)
    return CUDA_ERROR_INVALID_VALUE;
  state->obj = obj;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetAddress(CUdeviceptr *pdptr, CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pdptr || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  const tex_surf_object &obj = ts_ref_state(hTexRef, false)->obj;
  *pdptr = obj.array ? (CUdeviceptr)(size_t)obj.array->devPtr : 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetFormat(CUtexref hTexRef, CUarray_format fmt,
                                   int NumPackedComponents) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  // Recorded as a view format override is not possible for arbitrary
  // formats; store on a synthesized array when one exists.
  if (state->obj.array && state->obj.owns_array) {
    const_cast<struct cudaArray *>(state->obj.array)->desc =
        ts_desc_from_cu_format(fmt, NumPackedComponents);
  }
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetFormat(CUarray_format *pFormat,
                                   int *pNumChannels, CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  const tex_surf_object &obj = ts_ref_state(hTexRef, false)->obj;
  int channels = 1;
  CUarray_format format = CU_AD_FORMAT_UNSIGNED_INT32;
  if (obj.array) format = ts_cu_format_from_desc(obj.array->desc, &channels);
  if (pFormat) *pFormat = format;
  if (pNumChannels) *pNumChannels = channels;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetAddressMode(CUtexref hTexRef, int dim,
                                        CUaddress_mode am) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef || dim < 0 || dim > 2) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->obj.address_mode[dim] = (int)am;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetAddressMode(CUaddress_mode *pam, CUtexref hTexRef,
                                        int dim) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pam || !hTexRef || dim < 0 || dim > 2) return CUDA_ERROR_INVALID_VALUE;
  *pam = (CUaddress_mode)ts_ref_state(hTexRef, false)->obj.address_mode[dim];
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetFilterMode(CUtexref hTexRef, CUfilter_mode fm) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->obj.filter_mode = (int)fm;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetFilterMode(CUfilter_mode *pfm, CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pfm || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pfm = (CUfilter_mode)ts_ref_state(hTexRef, false)->obj.filter_mode;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMipmapFilterMode(CUtexref hTexRef,
                                             CUfilter_mode fm) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->obj.mipmap_filter_mode = (int)fm;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMipmapFilterMode(CUfilter_mode *pfm,
                                             CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pfm || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pfm = (CUfilter_mode)ts_ref_state(hTexRef, false)->obj.mipmap_filter_mode;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMipmapLevelBias(CUtexref hTexRef, float bias) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->obj.mipmap_level_bias = bias;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMipmapLevelBias(float *pbias, CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pbias || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pbias = ts_ref_state(hTexRef, false)->obj.mipmap_level_bias;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMipmapLevelClamp(CUtexref hTexRef,
                                             float minMipmapLevelClamp,
                                             float maxMipmapLevelClamp) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->obj.min_mipmap_level_clamp = minMipmapLevelClamp;
  state->obj.max_mipmap_level_clamp = maxMipmapLevelClamp;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMipmapLevelClamp(float *pminMipmapLevelClamp,
                                             float *pmaxMipmapLevelClamp,
                                             CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  const tex_surf_object &obj = ts_ref_state(hTexRef, false)->obj;
  if (pminMipmapLevelClamp) *pminMipmapLevelClamp = obj.min_mipmap_level_clamp;
  if (pmaxMipmapLevelClamp) *pmaxMipmapLevelClamp = obj.max_mipmap_level_clamp;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetMaxAnisotropy(CUtexref hTexRef,
                                          unsigned int maxAniso) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->obj.max_anisotropy = maxAniso;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetMaxAnisotropy(int *pmaxAniso, CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pmaxAniso || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pmaxAniso = (int)ts_ref_state(hTexRef, false)->obj.max_anisotropy;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetBorderColor(CUtexref hTexRef,
                                        float *pBorderColor) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef || !pBorderColor) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  for (int i = 0; i < 4; i++) state->obj.border_color[i] = pBorderColor[i];
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetBorderColor(float *pBorderColor,
                                        CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pBorderColor || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  const tex_surf_object &obj = ts_ref_state(hTexRef, false)->obj;
  for (int i = 0; i < 4; i++) pBorderColor[i] = obj.border_color[i];
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefSetFlags(CUtexref hTexRef, unsigned int Flags) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hTexRef, false);
  state->flags = Flags;
  state->obj.read_mode =
      (Flags & CU_TRSF_READ_AS_INTEGER) ? cudaReadModeElementType
                                        : cudaReadModeNormalizedFloat;
  state->obj.normalized_coords =
      (Flags & CU_TRSF_NORMALIZED_COORDINATES) ? 1 : 0;
  state->obj.sRGB = (Flags & CU_TRSF_SRGB) ? 1 : 0;
  ts_ref_publish(state);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuTexRefGetFlags(unsigned int *pFlags, CUtexref hTexRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pFlags || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pFlags = ts_ref_state(hTexRef, false)->flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSurfRefSetArray(CUsurfref hSurfRef, CUarray hArray,
                                   unsigned int Flags) {
  (void)Flags;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!hSurfRef || !hArray) return CUDA_ERROR_INVALID_VALUE;
  ts_driver_ref *state = ts_ref_state(hSurfRef, true);
  state->obj.array = (const struct cudaArray *)hArray;
  state->obj.resource_type = cudaResourceTypeArray;
  ts_ref_publish(state);
  // Also bind through the named surface registry when named.
  if (!state->name.empty())
    ts_gpu()->gpgpu_ptx_sim_bindSurfaceToArray(hSurfRef,
                                              (const struct cudaArray *)hArray);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSurfRefGetArray(CUarray *phArray, CUsurfref hSurfRef) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!phArray || !hSurfRef) return CUDA_ERROR_INVALID_VALUE;
  *phArray = (CUarray)ts_ref_state(hSurfRef, true)->obj.array;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArrayCreate(CUarray *pHandle,
                               const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pHandle || !pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
  cudaChannelFormatDesc desc = ts_desc_from_cu_format(
      pAllocateArray->Format, pAllocateArray->NumChannels);
  *pHandle = (CUarray)ts_alloc_array(&desc, pAllocateArray->Width,
                                     pAllocateArray->Height, 1, 0);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor,
                                      CUarray hArray) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pArrayDescriptor || !hArray) return CUDA_ERROR_INVALID_VALUE;
  const struct cudaArray *array = (const struct cudaArray *)hArray;
  int channels = 0;
  pArrayDescriptor->Width = array->width;
  pArrayDescriptor->Height = array->height;
  pArrayDescriptor->Format = ts_cu_format_from_desc(array->desc, &channels);
  pArrayDescriptor->NumChannels = channels;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArrayDestroy(CUarray hArray) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  free((void *)hArray);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArray3DCreate(
    CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pHandle || !pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
  cudaChannelFormatDesc desc = ts_desc_from_cu_format(
      pAllocateArray->Format, pAllocateArray->NumChannels);
  *pHandle = (CUarray)ts_alloc_array(&desc, pAllocateArray->Width,
                                     pAllocateArray->Height,
                                     pAllocateArray->Depth,
                                     pAllocateArray->Flags);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuArray3DGetDescriptor(
    CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pArrayDescriptor || !hArray) return CUDA_ERROR_INVALID_VALUE;
  const struct cudaArray *array = (const struct cudaArray *)hArray;
  int channels = 0;
  pArrayDescriptor->Width = array->width;
  pArrayDescriptor->Height = array->height;
  pArrayDescriptor->Depth = array->depth;
  pArrayDescriptor->Format = ts_cu_format_from_desc(array->desc, &channels);
  pArrayDescriptor->NumChannels = channels;
  pArrayDescriptor->Flags = array->flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMipmappedArrayCreate(
    CUmipmappedArray *pHandle,
    const CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc,
    unsigned int numMipmapLevels) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pHandle || !pMipmappedArrayDesc) return CUDA_ERROR_INVALID_VALUE;
  cudaChannelFormatDesc desc = ts_desc_from_cu_format(
      pMipmappedArrayDesc->Format, pMipmappedArrayDesc->NumChannels);
  struct cudaExtent extent = {pMipmappedArrayDesc->Width,
                              pMipmappedArrayDesc->Height,
                              pMipmappedArrayDesc->Depth};
  cudaMipmappedArray_t mipmap = NULL;
  cudaError_t err = cudaMallocMipmappedArray(
      &mipmap, &desc, extent, numMipmapLevels, pMipmappedArrayDesc->Flags);
  if (err != cudaSuccess) return CUDA_ERROR_INVALID_VALUE;
  *pHandle = (CUmipmappedArray)mipmap;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMipmappedArrayGetLevel(CUarray *pLevelArray,
                                          CUmipmappedArray hMipmappedArray,
                                          unsigned int level) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  cudaArray_t array = NULL;
  if (cudaGetMipmappedArrayLevel(&array,
                                 (cudaMipmappedArray_t)hMipmappedArray,
                                 level) != cudaSuccess)
    return CUDA_ERROR_INVALID_VALUE;
  *pLevelArray = (CUarray)array;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return cudaFreeMipmappedArray((cudaMipmappedArray_t)hMipmappedArray) ==
                 cudaSuccess
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}

namespace {
CUresult ts_cu_memcpy_array(void *dst, const void *src, size_t bytes,
                            enum cudaMemcpyKind kind, bool dst_is_array,
                            bool src_is_array) {
  return ts_array_copy(dst, bytes, src, bytes, bytes, 1, kind, dst_is_array,
                       src_is_array) == cudaSuccess
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}
}  // namespace

CUresult CUDAAPI cuMemcpyHtoA(CUarray dstArray, size_t dstOffset,
                              const void *srcHost, size_t ByteCount) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return ts_cu_memcpy_array(
      (char *)((struct cudaArray *)dstArray)->devPtr + dstOffset, srcHost,
      ByteCount, cudaMemcpyHostToDevice, true, false);
}
CUresult CUDAAPI cuMemcpyAtoH(void *dstHost, CUarray srcArray,
                              size_t srcOffset, size_t ByteCount) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return ts_cu_memcpy_array(
      dstHost, (char *)((struct cudaArray *)srcArray)->devPtr + srcOffset,
      ByteCount, cudaMemcpyDeviceToHost, false, true);
}
CUresult CUDAAPI cuMemcpyDtoA(CUarray dstArray, size_t dstOffset,
                              CUdeviceptr srcDevice, size_t ByteCount) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return ts_cu_memcpy_array(
      (char *)((struct cudaArray *)dstArray)->devPtr + dstOffset,
      (const void *)(size_t)srcDevice, ByteCount, cudaMemcpyDeviceToDevice,
      true, false);
}
CUresult CUDAAPI cuMemcpyAtoD(CUdeviceptr dstDevice, CUarray srcArray,
                              size_t srcOffset, size_t ByteCount) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return ts_cu_memcpy_array(
      (void *)(size_t)dstDevice,
      (char *)((struct cudaArray *)srcArray)->devPtr + srcOffset, ByteCount,
      cudaMemcpyDeviceToDevice, false, true);
}
CUresult CUDAAPI cuMemcpyAtoA(CUarray dstArray, size_t dstOffset,
                              CUarray srcArray, size_t srcOffset,
                              size_t ByteCount) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return ts_cu_memcpy_array(
      (char *)((struct cudaArray *)dstArray)->devPtr + dstOffset,
      (char *)((struct cudaArray *)srcArray)->devPtr + srcOffset, ByteCount,
      cudaMemcpyDeviceToDevice, true, true);
}
CUresult CUDAAPI cuMemcpyHtoAAsync(CUarray dstArray, size_t dstOffset,
                                   const void *srcHost, size_t ByteCount,
                                   CUstream hStream) {
  (void)hStream;
  return cuMemcpyHtoA(dstArray, dstOffset, srcHost, ByteCount);
}
CUresult CUDAAPI cuMemcpyAtoHAsync(void *dstHost, CUarray srcArray,
                                   size_t srcOffset, size_t ByteCount,
                                   CUstream hStream) {
  (void)hStream;
  return cuMemcpyAtoH(dstHost, srcArray, srcOffset, ByteCount);
}

__host__ cudaError_t CUDARTAPI
cudaMemcpyInternal(void *dst, const void *src, size_t count,
                   enum cudaMemcpyKind kind, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // CUctx_st *context = GPGPUSim_Context();
  // gpgpu_t *gpu = context->get_device()->get_gpgpu();
  {
    cudaError_t capture_error = capture_unsafe_gate("cudaMemcpy");
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  }
  if (g_debug_execution >= 3)
    printf("GPGPU-Sim PTX: cudaMemcpy(): devPtr = %p\n", dst);
  if (kind == cudaMemcpyHostToDevice)
    ctx->the_gpgpusim->g_stream_manager->push(
        stream_operation(src, (size_t)dst, count, 0));
  else if (kind == cudaMemcpyDeviceToHost)
    ctx->the_gpgpusim->g_stream_manager->push(
        stream_operation((size_t)src, dst, count, 0));
  else if (kind == cudaMemcpyDeviceToDevice)
    ctx->the_gpgpusim->g_stream_manager->push(
        stream_operation((size_t)src, (size_t)dst, count, 0));
  else if (kind == cudaMemcpyDefault) {
    if (is_device_pointer(ctx, src)) {
      if (is_device_pointer(ctx, dst))
        ctx->the_gpgpusim->g_stream_manager->push(stream_operation(
            (size_t)src, (size_t)dst, count, 0));  // device to device
      else
        ctx->the_gpgpusim->g_stream_manager->push(
            stream_operation((size_t)src, dst, count, 0));  // device to host
    } else {
      if (is_device_pointer(ctx, dst))
        ctx->the_gpgpusim->g_stream_manager->push(
            stream_operation(src, (size_t)dst, count, 0));
      else {
        printf(
            "GPGPU-Sim PTX: cudaMemcpy - ERROR : unsupported transfer: host to "
            "host\n");
        abort();
      }
    }
  } else {
    printf("GPGPU-Sim PTX: cudaMemcpy - ERROR : unsupported cudaMemcpyKind\n");
    abort();
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToArrayInternal(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t count, enum cudaMemcpyKind kind, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  size_t size = count;
  printf("GPGPU-Sim PTX: cudaMemcpyToArray\n");
  char *dst_ptr = ts_array_ptr(dst, wOffset, hOffset);
  if (kind == cudaMemcpyHostToDevice)
    gpu->memcpy_to_gpu((size_t)dst_ptr, src, size);
  else if (kind == cudaMemcpyDeviceToHost)
    gpu->memcpy_from_gpu(dst_ptr, (size_t)src, size);
  else if (kind == cudaMemcpyDeviceToDevice)
    gpu->memcpy_gpu_to_gpu((size_t)dst_ptr, (size_t)src, size);
  else {
    printf(
        "GPGPU-Sim PTX: cudaMemcpyToArray - ERROR : unsupported "
        "cudaMemcpyKind\n");
    abort();
  }
  dst->devPtr32 = (unsigned)(size_t)(dst->devPtr);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DInternal(
    void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
    size_t height, enum cudaMemcpyKind kind, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  if (width > dpitch || width > spitch)
    return g_last_cudaError = cudaErrorInvalidValue;
  for (size_t row = 0; row < height; row++) {
    char *d = (char *)dst + row * dpitch;
    const char *src_row = (const char *)src + row * spitch;
    if (kind == cudaMemcpyHostToDevice)
      gpu->memcpy_to_gpu((size_t)d, src_row, width);
    else if (kind == cudaMemcpyDeviceToHost)
      gpu->memcpy_from_gpu(d, (size_t)src_row, width);
    else if (kind == cudaMemcpyDeviceToDevice)
      gpu->memcpy_gpu_to_gpu((size_t)d, (size_t)src_row, width);
    else if (kind == cudaMemcpyHostToHost)
      memcpy(d, src_row, width);
    else
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DToArrayInternal(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind,
    gpgpu_context *gpgpu_ctx = NULL) {
  (void)gpgpu_ctx;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return g_last_cudaError = ts_array_copy(
             ts_array_ptr(dst, wOffset, hOffset), ts_array_pitch(dst), src,
             spitch, width, height, kind, true, false);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyAsyncInternal(
    void *dst, const void *src, size_t count, enum cudaMemcpyKind kind,
    cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL);

namespace {
// Resolve a symbol for a copy, validating bounds upfront so an unknown
// symbol or an out-of-range offset/count returns an error instead of
// aborting on the GPU thread or overwriting adjacent symbols. On success
// *address holds the symbol base (SASS mode only; PTX copies resolve the
// symbol again when the stream operation executes).
cudaError_t resolve_symbol_for_copy(gpgpu_context *ctx, const char *symbol,
                                    size_t count, size_t offset,
                                    uint64_t *address) {
  size_t symbol_size = 0;
  bool found;
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    found = flash_gpgpu_sim::sass::runtime_device_global_query(
        symbol, address, &symbol_size);
  } else {
    unsigned long long ptx_address = 0;
    found = ctx->func_sim->gpgpu_ptx_sim_symbol_address_size(
        symbol, GPGPUSim_Context(ctx)->get_device()->get_gpgpu(),
        &ptx_address, &symbol_size);
    *address = ptx_address;
  }
  if (!found) return cudaErrorInvalidSymbol;
  if (offset > symbol_size || count > symbol_size - offset)
    return cudaErrorInvalidValue;
  return cudaSuccess;
}
}  // namespace

__host__ cudaError_t CUDARTAPI cudaMemcpyToSymbolInternal(
    const char *symbol, const void *src, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyHostToDevice),
    cudaStream_t stream = 0, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!symbol) return g_last_cudaError = cudaErrorInvalidSymbol;
  if (!src && count) return g_last_cudaError = cudaErrorInvalidValue;
  if (kind == cudaMemcpyDefault)
    kind = is_device_pointer(ctx, src) ? cudaMemcpyDeviceToDevice
                                       : cudaMemcpyHostToDevice;
  if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDeviceToDevice)
    return g_last_cudaError = cudaErrorInvalidMemcpyDirection;
  uint64_t address = 0;
  const cudaError_t resolved =
      resolve_symbol_for_copy(ctx, symbol, count, offset, &address);
  if (resolved != cudaSuccess) return g_last_cudaError = resolved;
  if (count == 0) return g_last_cudaError = cudaSuccess;
  stream = normalize_legacy_stream(stream);
  {
    // Captured symbol copies become plain memcpy nodes to the resolved
    // symbol address (as the SASS path below already copies); without
    // this they would execute immediately underneath a capture.
    CaptureSession *capture_session = nullptr;
    cudaError_t capture_error =
        capture_gate(stream, "cudaMemcpyToSymbolAsync", &capture_session);
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
    if (capture_session) {
      std::lock_guard<std::mutex> guard(registry().lock);
      Node *node = add_node_locked(capture_session->graph,
                                   cudaGraphNodeTypeMemcpy, {});
      make_memcpy_1d(node, reinterpret_cast<void *>(address + offset), src,
                     count, kind);
      capture_advance_locked(capture_session, stream, node);
      return g_last_cudaError = cudaSuccess;
    }
  }
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    return cudaMemcpyAsyncInternal(
        reinterpret_cast<void *>(address + offset), src, count, kind, stream,
        ctx);
  }
  printf("GPGPU-Sim PTX: cudaMemcpyToSymbol: symbol = %p\n", symbol);
  GPGPUSim_Context(ctx);
  ctx->the_gpgpusim->g_stream_manager->push(stream_operation(
      src, symbol, count, offset, (struct CUstream_st *)stream,
      kind == cudaMemcpyDeviceToDevice));
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromSymbolInternal(
    void *dst, const char *symbol, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToHost),
    cudaStream_t stream = 0, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!symbol) return g_last_cudaError = cudaErrorInvalidSymbol;
  if (!dst && count) return g_last_cudaError = cudaErrorInvalidValue;
  if (kind == cudaMemcpyDefault)
    kind = is_device_pointer(ctx, dst) ? cudaMemcpyDeviceToDevice
                                       : cudaMemcpyDeviceToHost;
  if (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice)
    return g_last_cudaError = cudaErrorInvalidMemcpyDirection;
  uint64_t address = 0;
  const cudaError_t resolved =
      resolve_symbol_for_copy(ctx, symbol, count, offset, &address);
  if (resolved != cudaSuccess) return g_last_cudaError = resolved;
  if (count == 0) return g_last_cudaError = cudaSuccess;
  stream = normalize_legacy_stream(stream);
  {
    CaptureSession *capture_session = nullptr;
    cudaError_t capture_error =
        capture_gate(stream, "cudaMemcpyFromSymbolAsync", &capture_session);
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
    if (capture_session) {
      std::lock_guard<std::mutex> guard(registry().lock);
      Node *node = add_node_locked(capture_session->graph,
                                   cudaGraphNodeTypeMemcpy, {});
      make_memcpy_1d(node, dst,
                     reinterpret_cast<const void *>(address + offset), count,
                     kind);
      capture_advance_locked(capture_session, stream, node);
      return g_last_cudaError = cudaSuccess;
    }
  }
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    return cudaMemcpyAsyncInternal(
        dst, reinterpret_cast<const void *>(address + offset), count, kind,
        stream, ctx);
  }
  printf("GPGPU-Sim PTX: cudaMemcpyFromSymbol: symbol = %p\n", symbol);
  GPGPUSim_Context(ctx);
  ctx->the_gpgpusim->g_stream_manager->push(stream_operation(
      symbol, dst, count, offset, (struct CUstream_st *)stream,
      kind == cudaMemcpyDeviceToDevice));
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpyAsyncInternal(
    void *dst, const void *src, size_t count, enum cudaMemcpyKind kind,
    cudaStream_t stream, gpgpu_context *gpgpu_ctx) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  stream = normalize_legacy_stream(stream);
  if (kind == cudaMemcpyDefault) {
    // Resolve against the simulator address map (not a bare threshold:
    // ASLR host pointers sit above the heap) before capture, so a captured
    // node carries the concrete direction and host-to-host fails here
    // instead of being misclassified at graph launch.
    const bool src_device = is_device_pointer(ctx, src);
    const bool dst_device = is_device_pointer(ctx, dst);
    if (src_device && dst_device)
      kind = cudaMemcpyDeviceToDevice;
    else if (src_device)
      kind = cudaMemcpyDeviceToHost;
    else if (dst_device)
      kind = cudaMemcpyHostToDevice;
    else
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  {
    CaptureSession *capture_session = nullptr;
    cudaError_t capture_error =
        capture_gate(stream, "cudaMemcpyAsync", &capture_session);
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
    if (capture_session) {
      if (kind != cudaMemcpyHostToDevice &&
          kind != cudaMemcpyDeviceToHost &&
          kind != cudaMemcpyDeviceToDevice) {
        std::lock_guard<std::mutex> guard(registry().lock);
        invalidate_locked(capture_session, "unsupported cudaMemcpyAsync kind");
        return fail(kNotSupported,
                    "captured cudaMemcpyAsync kind is not supported");
      }
      std::lock_guard<std::mutex> guard(registry().lock);
      Node *node = add_node_locked(capture_session->graph,
                                   cudaGraphNodeTypeMemcpy, {});
      make_memcpy_1d(node, dst, src, count, kind);
      capture_advance_locked(capture_session, stream, node);
      return g_last_cudaError = cudaSuccess;
    }
  }
  struct CUstream_st *s = gpgpusim_stream(stream);
  // Initialize before touching g_stream_manager: it is NULL until the
  // first GPGPUSim_Context call.
  GPGPUSim_Context(ctx);
  switch (kind) {
    case cudaMemcpyHostToDevice:
      ctx->the_gpgpusim->g_stream_manager->push(
          stream_operation(src, (size_t)dst, count, s));
      break;
    case cudaMemcpyDeviceToHost:
      ctx->the_gpgpusim->g_stream_manager->push(
          stream_operation((size_t)src, dst, count, s));
      break;
    case cudaMemcpyDeviceToDevice:
      ctx->the_gpgpusim->g_stream_manager->push(
          stream_operation((size_t)src, (size_t)dst, count, s));
      break;
    case cudaMemcpyDefault: {
      cudaMemcpyKind resolved = resolve_kind(kind, dst, src);
      return cudaMemcpyAsyncInternal(dst, src, count, resolved, stream, ctx);
    }
    default:
      return g_last_cudaError = cudaErrorInvalidMemcpyDirection;
  }
  return g_last_cudaError = cudaSuccess;
}

#if (CUDART_VERSION >= 8000)
cudaError_t CUDARTAPI
cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlagsInternal(
    int *numBlocks, const char *hostFunc, int blockSize, size_t dynamicSMemSize,
    unsigned int flags, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  printf(
      "GPGPU-Sim PTX: cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags "
      "%p\n",
      hostFunc);
  CUctx_st *context = GPGPUSim_Context(ctx);
  function_info *entry = context->get_kernel(hostFunc);
  printf(
      "Calculate Maxium Active Block with function ptr=%p, blockSize=%d, "
      "SMemSize=%lu\n",
      hostFunc, blockSize, dynamicSMemSize);
  if (flags == cudaOccupancyDefault) {
    // create kernel_info based on entry
    dim3 gridDim(context->get_device()->get_gpgpu()->max_cta_per_core() *
                 context->get_device()->get_gpgpu()->get_config().num_shader());
    dim3 blockDim(blockSize);
    // because this fuction is only checking for resource requirements, we do
    // not care which stream this kernel runs at, just picked -1
    kernel_info_t result(gridDim, blockDim, entry, -1);
    result.set_dynamic_smem((unsigned)dynamicSMemSize);
    // Apply the kernel's cache/carveout configuration (including any
    // max-dynamic-shared-memory opt-in) before measuring occupancy, as
    // a launch would; otherwise the query measures against whatever
    // shared-memory carveout a previous kernel left configured.
    if (entry)
      context->get_device()->get_gpgpu()->set_cache_config(entry->get_name());
    // if(entry == NULL){
    //	*numBlocks = 1;
    //	return g_last_cudaError = cudaErrorUnknown;
    //}
    *numBlocks = context->get_device()->get_gpgpu()->get_max_cta(result);
    printf("Maximum size is %d with gridDim %d and blockDim %d\n", *numBlocks,
           gridDim.x, blockDim.x);
    return g_last_cudaError = cudaSuccess;
  } else {
    cuda_not_implemented(__my_func__, __LINE__);
    return g_last_cudaError = cudaErrorUnknown;
  }
}

#endif

__host__ cudaError_t CUDARTAPI cudaMemsetInternal(
    void *mem, int c, size_t count, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  {
    cudaError_t capture_error = capture_unsafe_gate("cudaMemset");
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  }
  GPGPUSim_Context(ctx);
  // Queue on stream zero like cudaMemcpyInternal: pushing a stream-zero
  // operation waits for previously issued work, so the memset cannot be
  // applied ahead of a kernel still queued on a non-default stream.
  ctx->the_gpgpusim->g_stream_manager->push(
      stream_operation((size_t)mem, c, count, NULL));
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaMemsetAsyncInternal(void *mem, int c, size_t count, cudaStream_t stream = 0,
                        gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  stream = normalize_legacy_stream(stream);
  CaptureSession *capture_session = nullptr;
  cudaError_t capture_error =
      capture_gate(stream, "cudaMemsetAsync", &capture_session);
  if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  if (capture_session) {
    std::lock_guard<std::mutex> guard(registry().lock);
    Node *node =
        add_node_locked(capture_session->graph, cudaGraphNodeTypeMemset, {});
    node->memset_params.dst = mem;
    node->memset_params.pitch = count;
    node->memset_params.value = (unsigned int)(c & 0xff);
    node->memset_params.elementSize = 1;
    node->memset_params.width = count;
    node->memset_params.height = 1;
    capture_advance_locked(capture_session, stream, node);
    return g_last_cudaError = cudaSuccess;
  }
  GPGPUSim_Context(ctx);
  // Stream-ordered: enqueue behind prior work on the stream instead of
  // writing device memory immediately from the host thread.
  stream_operation op((size_t)mem, c, 1, count, gpgpusim_stream(stream),
                      true);
  ctx->the_gpgpusim->g_stream_manager->push(op);
  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaGLMapBufferObjectInternal(void **devPtr, GLuint bufferObj,
                                          gpgpu_context *gpgpu_ctx = NULL) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#ifdef OPENGL_SUPPORT
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  GLint buffer_size = 0;
  CUctx_st *context = GPGPUSim_Context(ctx);

  glbmap_entry_t *p = ctx->api->g_glbmap;
  while (p && p->m_bufferObj != bufferObj) p = p->m_next;
  if (p == NULL) {
    glBindBuffer(GL_ARRAY_BUFFER, bufferObj);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &buffer_size);
    assert(buffer_size != 0);
    *devPtr = context->get_device()->get_gpgpu()->gpu_malloc(buffer_size);

    // create entry and insert to front of list
    glbmap_entry_t *n = (glbmap_entry_t *)calloc(1, sizeof(glbmap_entry_t));
    n->m_next = ctx->api->g_glbmap;
    ctx->api->g_glbmap = n;

    // initialize entry
    n->m_bufferObj = bufferObj;
    n->m_devPtr = *devPtr;
    n->m_size = buffer_size;

    p = n;
  } else {
    buffer_size = p->m_size;
    *devPtr = p->m_devPtr;
  }

  if (*devPtr) {
    char *data = (char *)calloc(p->m_size, 1);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, buffer_size, data);
    memcpy_to_gpu((size_t)*devPtr, data, buffer_size);
    free(data);
    printf(
        "GPGPU-Sim PTX: cudaGLMapBufferObject %zu bytes starting at 0x%llx..\n",
        (size_t)buffer_size, (unsigned long long)*devPtr);
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorMemoryAllocation;
  }

  return g_last_cudaError = cudaSuccess;
#else
  fflush(stdout);
  fflush(stderr);
  printf(
      "GPGPU-Sim PTX: GPGPU-Sim support for OpenGL integration disabled -- "
      "exiting\n");
  fflush(stdout);
  exit(50);
#endif
}

#if CUDART_VERSION >= 6050
CUresult cuLinkAddFileInternal(CUlinkState state, CUjitInputType type,
                               const char *path, unsigned int numOptions,
                               CUjit_option *options, void **optionValues,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  static bool addedFile = false;
  if (addedFile) {
    printf(
        "GPGPU-Sim PTX: ERROR: cuLinkAddFile does not support multiple "
        "files\n");
    abort();
  }

  // blocking
  assert(type == CU_JIT_INPUT_PTX);
  CUctx_st *context = GPGPUSim_Context(ctx);
  char *file = getenv("PTX_JIT_PATH");
  if (file == NULL) {
    printf("GPGPU-Sim PTX: ERROR: PTX_JIT_PATH has not been set\n");
    abort();
  }
  strcat(file, "/");
  strcat(file, path);
  symbol_table *symtab = ctx->gpgpu_ptx_sim_load_ptx_from_filename(file);
  std::string fname(path);
  ctx->api->name_symtab[fname] = symtab;
  context->add_binary(symtab, 1);
  ctx->api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                                context->get_device()->get_gpgpu());
  ctx->api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                           context->get_device()->get_gpgpu());
  addedFile = true;
  return CUDA_SUCCESS;
}
#endif

#if (CUDART_VERSION >= 2010)

cudaError_t cudaHostAllocInternal(void **pHost, size_t bytes,
                                  unsigned int flags,
                                  gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *pHost = malloc(bytes);
  // need to track the size allocated so that cudaHostGetDevicePointer() can
  // function properly.
  // TODO: vary this function behavior based on flags value (following nvidia
  // documentation)
  ctx->api->pinned_memory_size[*pHost] = bytes;
  if (*pHost)
    return g_last_cudaError = cudaSuccess;
  else
    return g_last_cudaError = cudaErrorMemoryAllocation;
}

#endif

size_t getMaxThreadsPerBlock(struct cudaFuncAttributes *attr,
                             gpgpu_context *ctx) {
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  struct cudaDeviceProp prop;

  prop = *dev->get_prop();

  size_t max = prop.maxThreadsPerBlock;

  if (attr->numRegs && (size_t)(prop.regsPerBlock / attr->numRegs) < max)
    max = prop.regsPerBlock / attr->numRegs;

  if (attr->sharedSizeBytes &&
      (prop.sharedMemPerBlock / attr->sharedSizeBytes) < max)
    max = prop.sharedMemPerBlock / attr->sharedSizeBytes;

  return max;
}

cudaError_t CUDARTAPI cudaFuncGetAttributesInternal(
    struct cudaFuncAttributes *attr, const char *hostFun,
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  if (flash_gpgpu_sim::sass::runtime_functional_requested() &&
      context->has_sass_function(hostFun)) {
    const std::string kernel_name = context->get_sass_kernel_name(hostFun);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle(hostFun);
    const flash_gpgpu_sim::sass::runtime_kernel_resources resources =
        flash_gpgpu_sim::sass::load_runtime_kernel_resources(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                         fatbin_handle),
            kernel_name);

    // In strict SASS mode PTX is intentionally not parsed, so there is no
    // function_info to query.  The official decoder cache carries the
    // corresponding ELF resource metadata needed by runtime launch helpers.
    struct cudaFuncAttributes sass_attr = {};
    sass_attr.sharedSizeBytes = resources.static_shared;
    sass_attr.localSizeBytes = resources.local_memory;
    sass_attr.numRegs = resources.registers;
    *attr = sass_attr;
    attr->maxThreadsPerBlock = getMaxThreadsPerBlock(attr, ctx);
#if CUDART_VERSION >= 3000
    const struct cudaDeviceProp *prop = ctx->GPGPUSim_Init()->get_prop();
    attr->binaryVersion = prop->major * 10 + prop->minor;
    // This execution path consumes native code rather than a PTX target.
    attr->ptxVersion = 0;
#endif
    return g_last_cudaError = cudaSuccess;
  }
  function_info *entry = context->get_kernel(hostFun);
  if (entry) {
    const struct gpgpu_ptx_sim_info *kinfo = entry->get_kernel_info();
    attr->sharedSizeBytes = kinfo->smem;
    attr->constSizeBytes = kinfo->cmem;
    attr->localSizeBytes = kinfo->lmem;
    attr->numRegs = kinfo->regs;
    if (kinfo->maxthreads > 0)
      attr->maxThreadsPerBlock = kinfo->maxthreads;
    else
      attr->maxThreadsPerBlock = getMaxThreadsPerBlock(attr, ctx);
#if CUDART_VERSION >= 3000
    attr->ptxVersion = kinfo->ptx_version;
    attr->binaryVersion = kinfo->sm_target;
#endif
  }
  return g_last_cudaError = cudaSuccess;
}

#if (CUDART_VERSION > 5000)
__host__ cudaError_t CUDARTAPI
cudaDeviceGetAttributeInternal(int *value, enum cudaDeviceAttr attr, int device,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  const struct cudaDeviceProp *prop;
  _cuda_device_id *dev = ctx->GPGPUSim_Init();

  if (device <= dev->num_devices()) {
    prop = dev->get_prop();
    switch ((int)attr) {
      case 1:
        *value = prop->maxThreadsPerBlock;
        break;
      case 2:
        *value = prop->maxThreadsDim[0];
        break;
      case 3:
        *value = prop->maxThreadsDim[1];
        break;
      case 4:
        *value = prop->maxThreadsDim[2];
        break;
      case 5:
        *value = prop->maxGridSize[0];
        break;
      case 6:
        *value = prop->maxGridSize[1];
        break;
      case 7:
        *value = prop->maxGridSize[2];
        break;
      case 8:
        *value = prop->sharedMemPerBlock;
        break;
      case 9:
        *value = prop->totalConstMem;
        break;
      case 10:
        *value = prop->warpSize;
        break;
      case 11:
        *value = 16;  // dummy value
        break;
      case 12:
        *value = prop->regsPerBlock;
        break;
      case 13:  // cudaDevAttrClockRate (boost, kHz)
        *value = dev->get_gpgpu()->device_boost_clock_khz();
        printf("GPGPU-Sim: cudaDevAttrClockRate returning %d kHz (%.0f MHz)\n",
               *value, *value / 1000.0);
        break;
      case 14:
        *value = prop->textureAlignment;
        break;
      case 15:
        *value = 0;
        break;
      case 16:
        *value = prop->multiProcessorCount;
        break;
      case 17:
      case 18:
      case 19:
        *value = 0;
        break;
      case 21:
      case 22:
      case 23:
      case 24:
      case 25:
      case 26:
      case 27:
      case 28:
      case 42:
      case 45:
      case 46:
      case 47:
      case 48:
      case 49:
      case 52:
      case 53:
      case 55:
      case 56:
      case 57:
      case 58:
      case 59:
      case 60:
      case 61:
      case 62:
      case 63:
      case 64:
      case 66:
      case 67:
      case 69:
      case 70:
      case 71:
      case 73:
      case 74:
      case 77:
        *value = 1000;  // dummy value
        break;
      case 29:
      case 43:
      case 54:
      case 65:
      case 68:
      case 72:
        *value = 10;  // dummy value
        break;
      case 30:
      case 51:
        *value = 128;  // dummy value
        break;
      case 31:
        *value = 1;
        break;
      case 32:
        *value = 0;
        break;
      case 33:
      case 50:
        *value = 0;  // dummy value
        break;
      case 34:
        *value = 0;
        break;
      case 35:
        *value = 0;
        break;
      case 36:  // cudaDevAttrMemoryClockRate (kHz)
        *value = dev->get_gpgpu()->device_memory_clock_khz();
        break;
      case 37:  // cudaDevAttrGlobalMemoryBusWidth (bits)
        *value =
            (int)dev->get_gpgpu()->get_config().device_memory_bus_width_bits();
        break;
      case 38:  // cudaDevAttrL2CacheSize (bytes)
        *value = prop->l2CacheSize;
        break;
      case 39:
        *value = dev->get_gpgpu()->threads_per_core();
        break;
      case 40:
        *value = 0;
        break;
      case 41:
        *value = 0;
        break;
      case 75:  // cudaDevAttrComputeCapabilityMajor
        *value = prop->major;
        break;
      case 76:  // cudaDevAttrComputeCapabilityMinor
        *value = prop->minor;
        break;
      case 78:
        *value = 0;  // TODO: as of now, we dont support stream priorities.
        break;
      case 79:
        *value = 0;
        break;
      case 80:
        *value = 0;
        break;
#if (CUDART_VERSION > 5050)
      case 81:
        *value = prop->sharedMemPerMultiprocessor;
        break;
      case 82:
        *value = prop->regsPerMultiprocessor;
        break;
#endif
      case 83:
      case 84:
      case 85:
      case 86:
        *value = 0;
        break;
      case 87:
        *value = 4;  // dummy value
        break;
      case 88:
      case 89:
        *value = 0;
        break;
      case 90:  // cudaDevAttrComputePreemptionSupported
        *value = 0;
        break;
      case 91:  // cudaDevAttrCanUseHostPointerForRegisteredMem
        *value = 0;
        break;
      case 92:  // cudaDevAttrReserved92
      case 93:  // cudaDevAttrReserved93
      case 94:  // cudaDevAttrReserved94
        *value = 0;
        break;
      case 95:  // cudaDevAttrCooperativeLaunch
        *value = 1;  // Support cooperative kernels
        break;
      case 96:  // cudaDevAttrCooperativeMultiDeviceLaunch (deprecated)
        *value = 0;
        break;
      case 97:  // cudaDevAttrMaxSharedMemoryPerBlockOptin
        *value = dev->get_gpgpu()->shared_mem_per_block_optin();
        break;
      case 98:  // cudaDevAttrCanFlushRemoteWrites
        *value = 0;
        break;
      case 99:  // cudaDevAttrHostRegisterSupported
        *value = 1;
        break;
      case 100:  // cudaDevAttrPageableMemoryAccessUsesHostPageTables
        *value = 0;
        break;
      case 101:  // cudaDevAttrDirectManagedMemAccessFromHost
        *value = 1;
        break;
      case 102:  // Unassigned
      case 103:  // Unassigned
      case 104:  // Unassigned
      case 105:  // Unassigned
        *value = 0;
        break;
      case 106:  // cudaDevAttrMaxBlocksPerMultiprocessor
        *value = dev->get_gpgpu()->max_blocks_per_sm();
        break;
      case 107:  // Unassigned
        *value = 0;
        break;
      case 108:  // cudaDevAttrMaxPersistingL2CacheSize
        *value = prop->l2CacheSize;  // Use L2 cache size from device properties
        break;
      case 109:  // cudaDevAttrMaxAccessPolicyWindowSize
        *value = 0;
        break;
      case 110:  // Unassigned
        *value = 0;
        break;
      case 111:  // cudaDevAttrReservedSharedMemoryPerBlock
        *value = 0;
        break;
      case 112:  // cudaDevAttrSparseCudaArraySupported
        *value = 0;
        break;
      case 113:  // cudaDevAttrHostRegisterReadOnlySupported
        *value = 0;
        break;
      case 114:  // cudaDevAttrTimelineSemaphoreInteropSupported
        *value = 0;
        break;
      case 115:  // cudaDevAttrMemoryPoolsSupported
        *value = 0;
        break;
      case 116:  // cudaDevAttrGPUDirectRDMASupported
        *value = 0;
        break;
      case 117:  // cudaDevAttrGPUDirectRDMAFlushWritesOptions
        *value = 0;
        break;
      case 118:  // cudaDevAttrGPUDirectRDMAWritesOrdering
        *value = 0;
        break;
      case 119:  // cudaDevAttrMemoryPoolSupportedHandleTypes
        *value = 0;
        break;
      case 120:  // cudaDevAttrClusterLaunch
        *value = 1;  // Support cluster launch for SM 9.0+
        break;
      case 121:  // cudaDevAttrDeferredMappingCudaArraySupported
        *value = 0;
        break;
      case 122:  // cudaDevAttrReserved122
      case 123:  // cudaDevAttrReserved123
      case 124:  // cudaDevAttrReserved124
        *value = 0;
        break;
      case 125:  // cudaDevAttrIpcEventSupport
        *value = 0;
        break;
      case 126:  // cudaDevAttrMemSyncDomainCount
        *value = 0;
        break;
      case 127:  // cudaDevAttrReserved127
      case 128:  // cudaDevAttrReserved128
      case 129:  // cudaDevAttrReserved129
        *value = 0;
        break;
      case 130:  // cudaDevAttrNumaConfig
        *value = 0;
        break;
      case 131:  // cudaDevAttrNumaId
        *value = 0;
        break;
      case 132:  // cudaDevAttrReserved132
        *value = 0;
        break;
      case 133:  // cudaDevAttrMpsEnabled
        *value = 0;
        break;
      case 134:  // cudaDevAttrHostNumaId
        *value = 0;
        break;
      default:
        printf("ERROR: Attribute number %d unimplemented \n", attr);
        abort();
    }
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
}
#endif

__host__ cudaError_t CUDARTAPI cudaBindTextureInternal(
    size_t *offset, const struct textureReference *texref, const void *devPtr,
    const struct cudaChannelFormatDesc *desc, size_t size __dv(UINT_MAX),
    gpgpu_context *gpgpu_ctx = NULL) {
#if (CUDART_VERSION <= 1200)
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  printf(
      "GPGPU-Sim PTX: in cudaBindTexture: sizeof(struct textureReference) = "
      "%zu\n",
      sizeof(struct textureReference));
  struct cudaArray *array;
  array = (struct cudaArray *)malloc(sizeof(struct cudaArray));
  array->desc = *desc;
  array->size = size;
  array->width = size;
  array->height = 1;
  array->dimensions = 1;
  array->devPtr = (void *)devPtr;
  array->devPtr32 = (int)(long long)devPtr;
  offset = 0;
  printf("GPGPU-Sim PTX:   size = %zu\n", size);
  printf("GPGPU-Sim PTX:   texref = %p, array = %p\n", texref, array);
  printf("GPGPU-Sim PTX:   devPtr32 = %x\n", array->devPtr32);
  printf("GPGPU-Sim PTX:   Name corresponding to textureReference: %s\n",
         gpu->gpgpu_ptx_sim_findNamefromTexture(texref));
  printf("GPGPU-Sim PTX:   ChannelFormatDesc: x=%d, y=%d, z=%d, w=%d\n",
         desc->x, desc->y, desc->z, desc->w);
  printf("GPGPU-Sim PTX:   Texture Normalized? = %d\n", texref->normalized);
  gpu->gpgpu_ptx_sim_bindTextureToArray(texref, array);
  devPtr = (void *)(long long)array->devPtr32;
  printf("GPGPU-Sim PTX: devPtr = %p\n", devPtr);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaBindTextureToArrayInternal(
    const struct textureReference *texref, const struct cudaArray *array,
    const struct cudaChannelFormatDesc *desc, gpgpu_context *gpgpu_ctx = NULL) {
#if (CUDART_VERSION <= 1200)
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  printf("GPGPU-Sim PTX: in cudaBindTextureToArray: %p %p\n", texref, array);
  printf("GPGPU-Sim PTX:   devPtr32 = %x\n", array->devPtr32);
  printf("GPGPU-Sim PTX:   Name corresponding to textureReference: %s\n",
         gpu->gpgpu_ptx_sim_findNamefromTexture(texref));
  printf("GPGPU-Sim PTX:   Texture Normalized? = %d\n", texref->normalized);
  gpu->gpgpu_ptx_sim_bindTextureToArray(texref, array);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaUnbindTextureInternal(
    const struct textureReference *texref, gpgpu_context *gpgpu_ctx = NULL) {
#if (CUDART_VERSION <= 1200)
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  printf(
      "GPGPU-Sim PTX: in cudaUnbindTexture: sizeof(struct textureReference) = "
      "%zu\n",
      sizeof(struct textureReference));
  printf("GPGPU-Sim PTX:   Name corresponding to textureReference: %s\n",
         gpu->gpgpu_ptx_sim_findNamefromTexture(texref));

  gpu->gpgpu_ptx_sim_unbindTexture(texref);
#endif
  return g_last_cudaError = cudaSuccess;
}

// ---------------------------------------------------------------------------
// Managed (unified) memory: cudaMallocManaged, cudaMemPrefetchAsync,
// cudaMemAdvise, cudaMemRangeGetAttribute(s).
//
// Model: the allocation is a host buffer whose address is also the device
// address. Functional global memory is a sparse page map, so kernel accesses
// to that address land in simulator memory at the same numeric address.
// Coherence is explicit, matching the documented synchronization contract:
// host contents are copied into simulator memory before a kernel launch
// (only while the host copy is authoritative), and simulator contents are
// copied back at device/stream synchronization and on prefetch to the CPU.
// Between a launch and the next synchronization the device copy is
// authoritative, so back-to-back kernels see each other's updates and a
// second launch does not clobber them with the stale host copy. Host access
// while a kernel is in flight is outside the CUDA contract and is not
// modeled. Advise/preferred-location state is recorded and reported through
// cudaMemRangeGetAttribute; it does not change placement in a one-device
// simulator.
// ---------------------------------------------------------------------------
namespace {
struct ManagedAllocation {
  void *host_ptr = nullptr;
  size_t size = 0;
  unsigned int flags = 0;
  bool host_authoritative = true;
  bool read_mostly = false;
  int preferred_location = -2;  // -2 unset, -1 CPU, >=0 device
  int last_prefetch_location = -2;
  std::set<int> accessed_by;
};
std::map<void *, ManagedAllocation *> &managed_registry() {
  static std::map<void *, ManagedAllocation *> registry;
  return registry;
}
ManagedAllocation *managed_lookup(const void *ptr, size_t *offset_out) {
  if (!ptr) return nullptr;
  uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  for (auto &kv : managed_registry()) {
    uintptr_t base = reinterpret_cast<uintptr_t>(kv.first);
    if (addr >= base && addr < base + kv.second->size) {
      if (offset_out) *offset_out = addr - base;
      return kv.second;
    }
  }
  return nullptr;
}
gpgpu_t *managed_gpu(gpgpu_context *ctx) {
  return GPGPUSim_Context(ctx)->get_device()->get_gpgpu();
}
void managed_sync_to_device(gpgpu_context *ctx) {
  if (managed_registry().empty()) return;
  gpgpu_t *gpu = managed_gpu(ctx);
  for (auto &kv : managed_registry()) {
    ManagedAllocation *alloc = kv.second;
    if (!alloc->host_authoritative) continue;
    gpu->memcpy_to_gpu(reinterpret_cast<size_t>(alloc->host_ptr),
                       alloc->host_ptr, alloc->size);
    alloc->host_authoritative = false;
  }
}
void managed_sync_to_host(gpgpu_context *ctx) {
  if (managed_registry().empty()) return;
  gpgpu_t *gpu = managed_gpu(ctx);
  for (auto &kv : managed_registry()) {
    ManagedAllocation *alloc = kv.second;
    if (alloc->host_authoritative) continue;
    gpu->memcpy_from_gpu(alloc->host_ptr,
                         reinterpret_cast<size_t>(alloc->host_ptr),
                         alloc->size);
    alloc->host_authoritative = true;
  }
}
bool managed_free_if_managed(void *ptr) {
  auto it = managed_registry().find(ptr);
  if (it == managed_registry().end()) return false;
  ManagedAllocation *alloc = it->second;
  managed_registry().erase(it);
  free(alloc->host_ptr);
  delete alloc;
  return true;
}
}  // namespace

extern "C" {

__host__ cudaError_t CUDARTAPI cudaMallocManaged(void **devPtr, size_t size,
                                                 unsigned int flags) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!devPtr) return g_last_cudaError = cudaErrorInvalidValue;
  if (flags != cudaMemAttachGlobal && flags != cudaMemAttachHost)
    return g_last_cudaError = cudaErrorInvalidValue;
  if (size == 0) {
    *devPtr = nullptr;
    return g_last_cudaError = cudaSuccess;
  }
  void *host_ptr = nullptr;
  if (posix_memalign(&host_ptr, 256, size) != 0 || !host_ptr)
    return g_last_cudaError = cudaErrorMemoryAllocation;
  memset(host_ptr, 0, size);
  ManagedAllocation *alloc = new ManagedAllocation();
  alloc->host_ptr = host_ptr;
  alloc->size = size;
  alloc->flags = flags;
  managed_registry()[host_ptr] = alloc;
  register_allocation(host_ptr, size, /*managed=*/true);
  *devPtr = host_ptr;
  return g_last_cudaError = cudaSuccess;
}

// CUDA 13 replaced the int-device forms of cudaMemPrefetchAsync and
// cudaMemAdvise with cudaMemLocation forms (plus a flags word for
// prefetch); the symbol names did not change, so the exported
// signature must match the toolkit the caller was compiled against.
// Both spellings funnel into these device-ordinal implementations.
static cudaError_t managed_mem_prefetch_async(const void *devPtr,
                                              size_t count, int dstDevice,
                                              cudaStream_t stream) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  (void)stream;
  ManagedAllocation *alloc = managed_lookup(devPtr, nullptr);
  if (!alloc) return g_last_cudaError = cudaErrorInvalidValue;
  if (count > alloc->size) return g_last_cudaError = cudaErrorInvalidValue;
  if (dstDevice < -1) return g_last_cudaError = cudaErrorInvalidDevice;
  gpgpu_context *ctx = GPGPU_Context();
  if (dstDevice == cudaCpuDeviceId) {
    // The stream-ordered copy back must observe completed kernels.
    ctx->synchronize();
    managed_sync_to_host(ctx);
  } else if (alloc->host_authoritative) {
    // Copy in now, but keep the host copy authoritative until a kernel
    // launch so host writes between prefetch and launch are not lost.
    gpgpu_t *gpu = managed_gpu(ctx);
    gpu->memcpy_to_gpu(reinterpret_cast<size_t>(alloc->host_ptr),
                       alloc->host_ptr, alloc->size);
  }
  alloc->last_prefetch_location = dstDevice;
  return g_last_cudaError = cudaSuccess;
}

static cudaError_t managed_mem_advise(const void *devPtr, size_t count,
                                      enum cudaMemoryAdvise advice,
                                      int device) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  ManagedAllocation *alloc = managed_lookup(devPtr, nullptr);
  if (!alloc) return g_last_cudaError = cudaErrorInvalidValue;
  if (count > alloc->size) return g_last_cudaError = cudaErrorInvalidValue;
  if (device < -1) return g_last_cudaError = cudaErrorInvalidDevice;
  switch (advice) {
    case cudaMemAdviseSetReadMostly:
      alloc->read_mostly = true;
      break;
    case cudaMemAdviseUnsetReadMostly:
      alloc->read_mostly = false;
      break;
    case cudaMemAdviseSetPreferredLocation:
      alloc->preferred_location = device;
      break;
    case cudaMemAdviseUnsetPreferredLocation:
      alloc->preferred_location = -2;
      break;
    case cudaMemAdviseSetAccessedBy:
      alloc->accessed_by.insert(device);
      break;
    case cudaMemAdviseUnsetAccessedBy:
      alloc->accessed_by.erase(device);
      break;
    default:
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
static bool managed_location_device(struct cudaMemLocation location,
                                    int *device) {
  switch (location.type) {
    case cudaMemLocationTypeDevice:
      *device = location.id;
      return true;
    case cudaMemLocationTypeHost:
    case cudaMemLocationTypeHostNuma:
    case cudaMemLocationTypeHostNumaCurrent:
      *device = cudaCpuDeviceId;
      return true;
    default:
      return false;
  }
}

__host__ cudaError_t CUDARTAPI cudaMemPrefetchAsync(
    const void *devPtr, size_t count, struct cudaMemLocation location,
    unsigned int flags, cudaStream_t stream) {
  if (flags != 0) return g_last_cudaError = cudaErrorInvalidValue;
  int device = 0;
  if (!managed_location_device(location, &device))
    return g_last_cudaError = cudaErrorInvalidValue;
  return managed_mem_prefetch_async(devPtr, count, device, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemAdvise(const void *devPtr, size_t count,
                                             enum cudaMemoryAdvise advice,
                                             struct cudaMemLocation location) {
  int device = 0;
  if (!managed_location_device(location, &device))
    return g_last_cudaError = cudaErrorInvalidValue;
  return managed_mem_advise(devPtr, count, advice, device);
}
#else
__host__ cudaError_t CUDARTAPI cudaMemPrefetchAsync(const void *devPtr,
                                                    size_t count,
                                                    int dstDevice,
                                                    cudaStream_t stream) {
  return managed_mem_prefetch_async(devPtr, count, dstDevice, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemAdvise(const void *devPtr, size_t count,
                                             enum cudaMemoryAdvise advice,
                                             int device) {
  return managed_mem_advise(devPtr, count, advice, device);
}
#endif

__host__ cudaError_t CUDARTAPI
cudaMemRangeGetAttribute(void *data, size_t dataSize,
                         enum cudaMemRangeAttribute attribute,
                         const void *devPtr, size_t count) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!data) return g_last_cudaError = cudaErrorInvalidValue;
  ManagedAllocation *alloc = managed_lookup(devPtr, nullptr);
  if (!alloc) return g_last_cudaError = cudaErrorInvalidValue;
  if (count > alloc->size) return g_last_cudaError = cudaErrorInvalidValue;
  int value;
  switch (attribute) {
    case cudaMemRangeAttributeReadMostly:
      value = alloc->read_mostly ? 1 : 0;
      break;
    case cudaMemRangeAttributePreferredLocation:
      value = alloc->preferred_location == -2 ? cudaCpuDeviceId
                                              : alloc->preferred_location;
      break;
    case cudaMemRangeAttributeAccessedBy: {
      // data is an array of device ids; report the recorded set.
      if (dataSize < sizeof(int)) return g_last_cudaError = cudaErrorInvalidValue;
      size_t capacity = dataSize / sizeof(int);
      size_t i = 0;
      for (int dev : alloc->accessed_by) {
        if (i >= capacity) break;
        static_cast<int *>(data)[i++] = dev;
      }
      for (; i < capacity; i++) static_cast<int *>(data)[i] = -2;
      return g_last_cudaError = cudaSuccess;
    }
    case cudaMemRangeAttributeLastPrefetchLocation:
      value = alloc->last_prefetch_location == -2
                  ? cudaCpuDeviceId
                  : alloc->last_prefetch_location;
      break;
    case cudaMemRangeAttributePreferredLocationType:
      value = alloc->preferred_location >= 0 ? 1 : 0;
      break;
    case cudaMemRangeAttributePreferredLocationId:
      value = alloc->preferred_location >= 0 ? alloc->preferred_location : 0;
      break;
    case cudaMemRangeAttributeLastPrefetchLocationType:
      value = alloc->last_prefetch_location >= 0 ? 1 : 0;
      break;
    case cudaMemRangeAttributeLastPrefetchLocationId:
      value = alloc->last_prefetch_location >= 0
                  ? alloc->last_prefetch_location
                  : 0;
      break;
    default:
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  if (dataSize < sizeof(int)) return g_last_cudaError = cudaErrorInvalidValue;
  *static_cast<int *>(data) = value;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemRangeGetAttributes(
    void **data, size_t *dataSizes, enum cudaMemRangeAttribute *attributes,
    size_t numAttributes, const void *devPtr, size_t count) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!data || !dataSizes || !attributes)
    return g_last_cudaError = cudaErrorInvalidValue;
  for (size_t i = 0; i < numAttributes; i++) {
    cudaError_t err = cudaMemRangeGetAttribute(data[i], dataSizes[i],
                                               attributes[i], devPtr, count);
    if (err != cudaSuccess) return err;
  }
  return g_last_cudaError = cudaSuccess;
}

}  // extern "C"

__host__ cudaError_t CUDARTAPI cudaLaunchKernelInternal(
    const char *hostFun, dim3 gridDim, dim3 blockDim, const void **args,
    size_t sharedMem, cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }

  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
    // Get the actual shared memory size from the kernel configuration
    // instead of using the potentially garbage sharedMem parameter
    if (!ctx->api->g_cuda_launch_stack.empty()) {
      kernel_config config = ctx->api->g_cuda_launch_stack.back();
      printf("shared mem size = %zu\n", config.shared_mem());
    } else {
      printf("shared mem size = %zu (no config available)\n", sharedMem);
    }
  }
  managed_sync_to_device(ctx);
  CUctx_st *context = GPGPUSim_Context(ctx);
#if CUDART_VERSION < 10000
  cudaConfigureCallInternal(gridDim, blockDim, sharedMem, stream, ctx);
#else
  // Compiler-generated launches pre-push a configuration; direct calls to
  // cudaLaunchKernel do not. Both paths must have a frame before arguments
  // are packed, and cudaLaunchInternal consumes that frame exactly once.
  if (ctx->api->g_cuda_launch_stack.empty())
    cudaConfigureCallInternal(gridDim, blockDim, sharedMem, stream, ctx);
#endif
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const std::string kernel_name = context->get_sass_kernel_name(hostFun);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle(hostFun);
    const flash_gpgpu_sim::sass::runtime_kernel_abi abi =
        flash_gpgpu_sim::sass::load_runtime_kernel_abi(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                         fatbin_handle),
            kernel_name);
    for (const flash_gpgpu_sim::sass::runtime_kernel_parameter &parameter :
         abi.parameters)
      cudaSetupArgumentInternal(args[parameter.ordinal], parameter.size,
                                parameter.offset, ctx);
  } else {
    function_info *entry = context->get_kernel(hostFun);
    for (unsigned i = 0; i < entry->num_args(); i++) {
      std::pair<size_t, unsigned> p = entry->get_param_config(i);
      cudaSetupArgumentInternal(args[i], p.first, p.second);
    }
  }

  return cudaLaunchInternal(hostFun, ctx);
}

__host__ cudaError_t CUDARTAPI cudaStreamCreateInternal(
    cudaStream_t *stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: cudaStreamCreate\n");
  // Stream creation may be the first CUDA call (common in graph-capture
  // code); the stream manager only exists after device initialization.
  GPGPUSim_Context(ctx);
#if (CUDART_VERSION >= 3000)
  *stream = new struct CUstream_st();
  register_stream(*stream);
  ctx->the_gpgpusim->g_stream_manager->add_stream(*stream);
#else
  *stream = 0;
  printf(
      "GPGPU-Sim PTX: WARNING: Asynchronous kernel execution not supported "
      "(%s)\n",
      __my_func__);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamDestroyInternal(
    cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#if (CUDART_VERSION >= 3000)
  if (!gpgpusim_stream(stream))
    return g_last_cudaError = cudaErrorInvalidResourceHandle;
  if (!stream_is_registered(stream))
    return g_last_cudaError = cudaErrorInvalidValue;
  // per-stream synchronization required for application using external
  // libraries without explicit synchronization in the code to avoid the
  // stream_manager from spinning forever to destroy non-empty streams without
  // making any forward progress.
  stream->synchronize();
  erase_stream_attributes(stream);
  unregister_stream(stream);
  ctx->the_gpgpusim->g_stream_manager->destroy_stream(stream);
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamSynchronizeInternal(
    cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  {
    cudaError_t capture_error = capture_unsafe_gate("cudaStreamSynchronize");
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  }
#if (CUDART_VERSION >= 3000)
  GPGPUSim_Context(ctx);
  if (struct CUstream_st *s = gpgpusim_stream(stream)) {
    if (!stream_is_registered(s))
      return g_last_cudaError = cudaErrorInvalidValue;
    s->synchronize();
  } else {
    ctx->synchronize();
  }
  managed_sync_to_host(ctx);
#else
  printf(
      "GPGPU-Sim PTX: WARNING: Asynchronous kernel execution not supported "
      "(%s)\n",
      __my_func__);
#endif
  return g_last_cudaError = cudaSuccess;
}

void __cudaRegisterTextureInternal(
    void **fatCubinHandle, const struct textureReference *hostVar,
    const void **deviceAddress, const char *deviceName, int dim, int norm,
    int ext,
    gpgpu_context *gpgpu_ctx =
        NULL)  // passes in a newly created textureReference
{
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  std::string devStr(deviceName);
#if (CUDART_VERSION > 4020)
  if (devStr.size() > 2 && devStr.data()[0] == ':' && devStr.data()[1] == ':')
    devStr = devStr.replace(0, 2, "");
#endif
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  printf("GPGPU-Sim PTX: in __cudaRegisterTexture:\n");
  gpu->gpgpu_ptx_sim_bindNameToTexture(devStr.data(), hostVar, dim, norm, ext);
  printf("GPGPU-Sim PTX:   int dim = %d\n", dim);
  printf("GPGPU-Sim PTX:   int norm = %d\n", norm);
  printf("GPGPU-Sim PTX:   int ext = %d\n", ext);
  printf(
      "GPGPU-Sim PTX:   Execution warning: Not finished implementing \"%s\"\n",
      __my_func__);
}

cudaError_t cudaGLUnmapBufferObjectInternal(GLuint bufferObj,
                                            gpgpu_context *gpgpu_ctx = NULL) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#ifdef OPENGL_SUPPORT
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  CUctx_st *ctx = GPGPUSim_Context(ctx);
  glbmap_entry_t *p = ctx->api->g_glbmap;
  while (p && p->m_bufferObj != bufferObj) p = p->m_next;
  if (p == NULL) return g_last_cudaError = cudaErrorUnknown;

  char *data = (char *)calloc(p->m_size, 1);
  memcpy_from_gpu(data, (size_t)p->m_devPtr, p->m_size);
  glBufferSubData(GL_ARRAY_BUFFER, 0, p->m_size, data);
  free(data);

  return g_last_cudaError = cudaSuccess;
#else
  fflush(stdout);
  fflush(stderr);
  printf("GPGPU-Sim PTX: support for OpenGL integration disabled -- exiting\n");
  fflush(stdout);
  exit(50);
#endif
}

#if CUDART_VERSION >= 3000

__host__ cudaError_t CUDARTAPI
cudaFuncSetCacheConfigInternal(const char *func, enum cudaFuncCache cacheConfig,
                               gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(ctx);
  context->get_device()->get_gpgpu()->set_cache_config(
      context->get_kernel(func)->get_name(), (FuncCache)cacheConfig);
  return g_last_cudaError = cudaSuccess;
}

#endif

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuLaunchKernelInternal(
    CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
    void **kernelParams, void **extra, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (extra != NULL) {
    printf(
        "GPGPU-Sim CUDA DRIVER API: ERROR: Currently do not support void** "
        "extra.\n");
    abort();
  }
  managed_sync_to_device(ctx);
  const char *hostFun = (const char *)f;
  CUctx_st *context = GPGPUSim_Context(ctx);
  cudaConfigureCallInternal(dim3(gridDimX, gridDimY, gridDimZ),
                            dim3(blockDimX, blockDimY, blockDimZ),
                            sharedMemBytes, (cudaStream_t)hStream, ctx);
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const std::string kernel_name = context->get_sass_kernel_name(hostFun);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle(hostFun);
    const flash_gpgpu_sim::sass::runtime_kernel_abi abi =
        flash_gpgpu_sim::sass::load_runtime_kernel_abi(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                         fatbin_handle),
            kernel_name);
    for (const flash_gpgpu_sim::sass::runtime_kernel_parameter &parameter :
         abi.parameters)
      cudaSetupArgumentInternal(kernelParams[parameter.ordinal],
                                parameter.size, parameter.offset, ctx);
  } else {
    function_info *entry = context->get_kernel(hostFun);
    for (unsigned i = 0; i < entry->num_args(); i++) {
      std::pair<size_t, unsigned> p = entry->get_param_config(i);
      cudaSetupArgumentInternal(kernelParams[i], p.first, p.second, ctx);
    }
  }
  cudaError_t launch_result = cudaLaunchInternal(hostFun, ctx);
  if (launch_result == cudaSuccess) return CUDA_SUCCESS;
  if (launch_result == cudaErrorNotSupported)
    return static_cast<CUresult>(801);  // CUDA_ERROR_NOT_SUPPORTED
  return CUDA_ERROR_INVALID_VALUE;
}
#endif /* CUDART_VERSION >= 4000 */

CUevent_st *get_event(cudaEvent_t event) {
#if CUDART_VERSION >= 3000
  return find_event_by_pointer(event);
#else
  event_tracker_t::iterator e = g_timer_events.find(event);
  if (e == g_timer_events.end()) return NULL;
  return e->second;
#endif
}

__host__ cudaError_t CUDARTAPI cudaEventRecordInternal(
    cudaEvent_t event, cudaStream_t stream, gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *e = get_event(event);
  if (!e) return g_last_cudaError = cudaErrorInvalidResourceHandle;
  stream = normalize_legacy_stream(stream);
  {
    CaptureSession *capture_session = nullptr;
    cudaError_t capture_error =
        capture_gate(stream, "cudaEventRecord", &capture_session);
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
    if (capture_session) {
      std::lock_guard<std::mutex> guard(registry().lock);
      Node *node = add_node_locked(capture_session->graph,
                                   cudaGraphNodeTypeEventRecord, {});
      node->event = event;
      capture_advance_locked(capture_session, stream, node);
      capture_session->event_nodes[event] = node;
      return g_last_cudaError = cudaSuccess;
    }
  }
  struct CUstream_st *s = gpgpusim_stream(stream);
  if (s && !stream_is_registered(s))
    return g_last_cudaError = cudaErrorInvalidValue;
  GPGPUSim_Context(ctx);
  stream_operation op(e, s);
  e->issue();
  ctx->the_gpgpusim->g_stream_manager->push(op);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamWaitEventInternal(
    cudaStream_t stream, cudaEvent_t event, unsigned int flags,
    gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // reference:
  // https://www.cs.cmu.edu/afs/cs/academic/class/15668-s11/www/cuda-doc/html/group__CUDART__STREAM_gfe68d207dc965685d92d3f03d77b0876.html
  if (flags != 0) return g_last_cudaError = cudaErrorInvalidValue;
  if (reinterpret_cast<uintptr_t>(stream) > 2 &&
      !stream_is_registered(stream))
    return g_last_cudaError = cudaErrorInvalidValue;
  CUevent_st *e = get_event(event);
  if (!e) {
    printf(
        "GPGPU-Sim API: Error at cudaStreamWaitEvent. Event is not created "
        ".\n");
    return g_last_cudaError = cudaErrorInvalidResourceHandle;
  } else if (e->num_issued() == 0 && t_replay_depth > 0) {
    printf(
        "GPGPU-Sim API: Warning: cudaEventRecord has not been called on event "
        "before calling cudaStreamWaitEvent.\nNothin    g to be done.\n");
    return g_last_cudaError = cudaSuccess;
  }
  stream = normalize_legacy_stream(stream);
  if (t_replay_depth == 0) {
    std::lock_guard<std::mutex> guard(registry().lock);
    // Fork: waiting on an event recorded inside a capture joins this
    // stream to that capture.  Join: the origin stream waiting on an
    // event recorded on a joined stream merges that stream back.
    CaptureSession *event_session = nullptr;
    Node *event_node = nullptr;
    for (CaptureSession *active : registry().sessions) {
      auto it = active->event_nodes.find(event);
      if (it != active->event_nodes.end()) {
        event_session = active;
        event_node = it->second;
        break;
      }
    }
    CaptureSession *stream_session =
        stream ? session_for_locked(stream) : nullptr;
    if (event_session && !stream) {
      // The legacy default stream cannot join a capture; waiting on it
      // is an implicit synchronization against the captured work.
      invalidate_locked(event_session,
                        "cudaStreamWaitEvent on the legacy default stream "
                        "for an event recorded in a capture");
      return fail(kCaptureImplicit,
                  "legacy default stream cannot wait on an event recorded "
                  "in a capture");
    }
    if (event_session && stream && !stream_session) {
      if (event_session->invalidated)
        return g_last_cudaError = kCaptureInvalidated;
      CaptureSession::StreamState &state = event_session->streams[stream];
      state.frontier = {event_node};
      state.joined = true;
      registry().captures[stream] = event_session;
      return g_last_cudaError = cudaSuccess;
    }
    if (stream_session) {
      if (stream_session->invalidated)
        return g_last_cudaError = kCaptureInvalidated;
      if (event_session == stream_session) {
        // Dependency on a node already in this graph.
        CaptureSession::StreamState &state =
            stream_session->streams[stream];
        if (std::find(state.pending.begin(), state.pending.end(),
                      event_node) == state.pending.end())
          state.pending.push_back(event_node);
        // If the event was recorded on a joined stream and this is the
        // origin, that stream has now joined back.
        if (stream == stream_session->origin) {
          for (auto it = stream_session->streams.begin();
               it != stream_session->streams.end();) {
            if (it->first != stream && it->second.joined &&
                !it->second.frontier.empty() &&
                it->second.frontier.back() == event_node) {
              registry().captures.erase(it->first);
              it = stream_session->streams.erase(it);
            } else {
              ++it;
            }
          }
        }
        return g_last_cudaError = cudaSuccess;
      }
      if (event_session) {
        invalidate_locked(stream_session,
                          "cudaStreamWaitEvent on an event from another "
                          "capture");
        return fail(kCaptureMerge,
                    "cannot wait on an event recorded in a different "
                    "capture sequence");
      }
      // Event recorded outside the capture: an external wait node.
      Node *node = add_node_locked(stream_session->graph,
                                   cudaGraphNodeTypeWaitEvent, {});
      node->event = event;
      capture_advance_locked(stream_session, stream, node);
      return g_last_cudaError = cudaSuccess;
    }
    if (!event_session) {
      // Waiting on a non-capturing stream while a capture is in progress
      // is work on that stream: same isolation rule as capture_gate
      // (mirrored here because the registry lock is already held).
      for (CaptureSession *active : registry().sessions) {
        if (active->mode == cudaStreamCaptureModeRelaxed) continue;
        if (t_capture_mode == cudaStreamCaptureModeRelaxed) continue;
        if (active->mode == cudaStreamCaptureModeThreadLocal &&
            active->owner != std::this_thread::get_id())
          continue;
        if (t_capture_mode == cudaStreamCaptureModeThreadLocal &&
            active->owner != std::this_thread::get_id())
          continue;
        invalidate_locked(active, "cudaStreamWaitEvent");
        return fail(kCaptureIsolation,
                    "work submitted to a non-capturing stream during "
                    "stream capture; use cudaStreamCaptureModeRelaxed or "
                    "join the stream to the capture with an event");
      }
    }
  }
  GPGPUSim_Context(ctx);
  if (!gpgpusim_stream(stream)) {
    ctx->the_gpgpusim->g_stream_manager->pushCudaStreamWaitEventToAllStreams(
        e, flags);
  } else {
    struct CUstream_st *s = gpgpusim_stream(stream);
    stream_operation op(s, e, flags);
    ctx->the_gpgpusim->g_stream_manager->push(op);
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaThreadExitInternal(gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  ctx->exit_simulation();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI
cudaThreadSynchronizeInternal(gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Called on host side
  ctx->synchronize();
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI
cudaDeviceSynchronizeInternal(gpgpu_context *gpgpu_ctx = NULL) {
  gpgpu_context *ctx;
  if (gpgpu_ctx) {
    ctx = gpgpu_ctx;
  } else {
    ctx = GPGPU_Context();
  }
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  {
    cudaError_t capture_error = capture_unsafe_gate("cudaDeviceSynchronize");
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  }
  // Blocks until the device has completed all preceding requested tasks
  ctx->synchronize();
  managed_sync_to_host(ctx);
  return g_last_cudaError = cudaSuccess;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

/*******************************************************************************
 *                                                                              *
 *   SST Specific functions, used by Balar *
 *                                                                              *
 *******************************************************************************/

/**
 * @brief Custom function to get CUDA function parameter size and offset
 *        from PTX parsing result
 *
 * @param hostFun
 * @param index
 * @return std::tuple<cudaError_t, size_t, unsigned>
 */
std::tuple<cudaError_t, size_t, unsigned> SST_cudaGetParamConfig(
    uint64_t hostFun, unsigned index) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  function_info *entry = context->get_kernel((char *)hostFun);
  cudaError_t result = cudaSuccess;
  size_t size = 0;
  unsigned alignment = 0;
  if (index >= entry->num_args()) {
    result = cudaErrorAssert;
  } else {
    std::pair<size_t, unsigned> p = entry->get_param_config(index);
    size = p.first;
    alignment = p.second;
  }
  return std::tuple<cudaError_t, size_t, unsigned>(result, size, alignment);
}

extern "C" {
void SST_receive_mem_reply(unsigned core_id, void *mem_req) {
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  static_cast<sst_gpgpu_sim *>(context->get_device()->get_gpgpu())
      ->SST_receive_mem_reply(core_id, mem_req);
}

bool SST_gpu_core_cycle() { return SST_Cycle(); }

void SST_gpgpusim_numcores_equal_check(unsigned sst_numcores) {
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  static_cast<sst_gpgpu_sim *>(context->get_device()->get_gpgpu())
      ->SST_gpgpusim_numcores_equal_check(sst_numcores);
}

uint64_t cudaMallocSST(void **devPtr, size_t size) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  void *test_malloc;
  test_malloc = (void *)malloc(size);
  void **test_malloc2 = &test_malloc;
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  *test_malloc2 = context->get_device()->get_gpgpu()->gpu_malloc(size);
  printf("GPGPU-Sim PTX: cudaMallocing %zu bytes starting at 0x%llx..\n", size,
         (unsigned long long)*test_malloc2);
  if (g_debug_execution >= 3)
    printf("GPGPU-Sim PTX: cudaMallocing %zu bytes starting at 0x%llx..\n",
           size, (unsigned long long)*test_malloc2);
  return (uint64_t)*test_malloc2;
}

__host__ cudaError_t CUDARTAPI cudaMallocHostSST(void *addr, size_t size) {
  return cudaMallocHostSSTInternal(addr, size);
}

cudaError_t cudaPeekAtLastError(void) { return g_last_cudaError; }

__host__ cudaError_t CUDARTAPI cudaMalloc(void **devPtr, size_t size) {
  return cudaMallocInternal(devPtr, size);
}

__host__ cudaError_t CUDARTAPI cudaMallocHost(void **ptr, size_t size) {
  return cudaMallocHostInternal(ptr, size);
}
__host__ cudaError_t CUDARTAPI cudaMallocPitch(void **devPtr, size_t *pitch,
                                               size_t width, size_t height) {
  return cudaMallocPitchInternal(devPtr, pitch, width, height);
}

__host__ cudaError_t CUDARTAPI cudaMallocArray(
    struct cudaArray **array, const struct cudaChannelFormatDesc *desc,
    size_t width, size_t height __dv(0), unsigned int flags __dv(0)) {
  cudaError_t err = cudaMallocArrayInternal(array, desc, width,
                                            height ? height : 1);
  if (err == cudaSuccess && *array) (*array)->flags = flags;
  return err;
}

__host__ cudaError_t CUDARTAPI cudaFree(void *devPtr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  {
    cudaError_t capture_error = capture_unsafe_gate("cudaFree");
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  }
  // The bump allocator does not reclaim address space, but freeing a tracked
  // allocation retires it: stale IPC handles stop opening, a second free is
  // an error, and freeing while an imported IPC mapping is open is rejected
  // (undefined behavior in CUDA) instead of silently invalidating the
  // mapping. Untracked pointers keep the historical no-op behavior. Managed
  // allocations are tracked too; their host buffer is released only on a
  // successful free.
  switch (free_allocation(devPtr)) {
    case FreeStatus::kFreed:
    case FreeStatus::kUntracked:
      managed_free_if_managed(devPtr);
      return g_last_cudaError = cudaSuccess;
    case FreeStatus::kAlreadyFreed:
    case FreeStatus::kIpcMappingOpen:
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaErrorUnknown;
}
__host__ cudaError_t CUDARTAPI cudaFreeHost(void *ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  free(ptr);  // this will crash the system if called twice
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaFreeArray(struct cudaArray *array) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // TODO...  manage g_global_mem space?
  return g_last_cudaError = cudaSuccess;
};

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaMemcpy(void *dst, const void *src,
                                          size_t count,
                                          enum cudaMemcpyKind kind) {
  return cudaMemcpyInternal(dst, src, count, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToArray(struct cudaArray *dst,
                                                 size_t wOffset, size_t hOffset,
                                                 const void *src, size_t count,
                                                 enum cudaMemcpyKind kind) {
  return cudaMemcpyToArrayInternal(dst, wOffset, hOffset, src, count, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromArray(void *dst,
                                                   const struct cudaArray *src,
                                                   size_t wOffset,
                                                   size_t hOffset, size_t count,
                                                   enum cudaMemcpyKind kind) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return g_last_cudaError =
             ts_array_copy(dst, count, ts_array_ptr(src, wOffset, hOffset),
                           count, count, 1, kind, false, true);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyArrayToArray(
    struct cudaArray *dst, size_t wOffsetDst, size_t hOffsetDst,
    const struct cudaArray *src, size_t wOffsetSrc, size_t hOffsetSrc,
    size_t count, enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToDevice)) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return g_last_cudaError = ts_array_copy(
             ts_array_ptr(dst, wOffsetDst, hOffsetDst), count,
             ts_array_ptr(src, wOffsetSrc, hOffsetSrc), count, count, 1,
             kind, true, true);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2D(void *dst, size_t dpitch,
                                            const void *src, size_t spitch,
                                            size_t width, size_t height,
                                            enum cudaMemcpyKind kind) {
  return cudaMemcpy2DInternal(dst, dpitch, src, spitch, width, height, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DToArray(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind) {
  return cudaMemcpy2DToArrayInternal(dst, wOffset, hOffset, src, spitch, width,
                                     height, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DFromArray(
    void *dst, size_t dpitch, const struct cudaArray *src, size_t wOffset,
    size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return g_last_cudaError =
             ts_array_copy(dst, dpitch, ts_array_ptr(src, wOffset, hOffset),
                           ts_array_pitch(src), width, height, kind, false,
                           true);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DArrayToArray(
    struct cudaArray *dst, size_t wOffsetDst, size_t hOffsetDst,
    const struct cudaArray *src, size_t wOffsetSrc, size_t hOffsetSrc,
    size_t width, size_t height,
    enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToDevice)) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  return g_last_cudaError = ts_array_copy(
             ts_array_ptr(dst, wOffsetDst, hOffsetDst), ts_array_pitch(dst),
             ts_array_ptr(src, wOffsetSrc, hOffsetSrc), ts_array_pitch(src),
             width, height, kind, true, true);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToSymbol(
    const char *symbol, const void *src, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyHostToDevice)) {
  return cudaMemcpyToSymbolInternal(symbol, src, count, offset, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromSymbol(
    void *dst, const char *symbol, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToHost)) {
  return cudaMemcpyFromSymbolInternal(dst, symbol, count, offset, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToSymbolAsync(
    const char *symbol, const void *src, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyHostToDevice),
    cudaStream_t stream __dv(0)) {
  return cudaMemcpyToSymbolInternal(symbol, src, count, offset, kind, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromSymbolAsync(
    void *dst, const char *symbol, size_t count, size_t offset __dv(0),
    enum cudaMemcpyKind kind __dv(cudaMemcpyDeviceToHost),
    cudaStream_t stream __dv(0)) {
  return cudaMemcpyFromSymbolInternal(dst, symbol, count, offset, kind, stream);
}

// Entry points redirected to by --default-stream per-thread compilation.
__host__ cudaError_t CUDARTAPI cudaMemcpyToSymbol_ptds(
    const char *symbol, const void *src, size_t count, size_t offset,
    enum cudaMemcpyKind kind) {
  return cudaMemcpyToSymbolInternal(symbol, src, count, offset, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromSymbol_ptds(
    void *dst, const char *symbol, size_t count, size_t offset,
    enum cudaMemcpyKind kind) {
  return cudaMemcpyFromSymbolInternal(dst, symbol, count, offset, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToSymbolAsync_ptsz(
    const char *symbol, const void *src, size_t count, size_t offset,
    enum cudaMemcpyKind kind, cudaStream_t stream) {
  return cudaMemcpyToSymbolInternal(symbol, src, count, offset, kind, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromSymbolAsync_ptsz(
    void *dst, const char *symbol, size_t count, size_t offset,
    enum cudaMemcpyKind kind, cudaStream_t stream) {
  return cudaMemcpyFromSymbolInternal(dst, symbol, count, offset, kind, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemGetInfo(size_t *free, size_t *total) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Total is the configured product capacity. Free is not tracked against
  // live allocations yet, so report total as an upper bound.
  const struct cudaDeviceProp *prop =
      GPGPU_Context()->GPGPUSim_Init()->get_prop();
  *total = prop->totalGlobalMem;
  *free = prop->totalGlobalMem;

  return g_last_cudaError = cudaSuccess;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaMemcpyAsync(void *dst, const void *src,
                                               size_t count,
                                               enum cudaMemcpyKind kind,
                                               cudaStream_t stream) {
  return cudaMemcpyAsyncInternal(dst, src, count, kind, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyToArrayAsync(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  (void)stream;
  return cudaMemcpyToArray(dst, wOffset, hOffset, src, count, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyFromArrayAsync(
    void *dst, const struct cudaArray *src, size_t wOffset, size_t hOffset,
    size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
  (void)stream;
  return cudaMemcpyFromArray(dst, src, wOffset, hOffset, count, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DAsync(void *dst, size_t dpitch,
                                                 const void *src, size_t spitch,
                                                 size_t width, size_t height,
                                                 enum cudaMemcpyKind kind,
                                                 cudaStream_t stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  for (size_t row = 0; row < height; row++) {
    cudaError_t error = cudaMemcpyAsyncInternal(
        (char *)dst + row * dpitch, (const char *)src + row * spitch, width,
        kind, stream);
    if (error != cudaSuccess) return error;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DToArrayAsync(
    struct cudaArray *dst, size_t wOffset, size_t hOffset, const void *src,
    size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind,
    cudaStream_t stream) {
  (void)stream;
  return cudaMemcpy2DToArray(dst, wOffset, hOffset, src, spitch, width,
                              height, kind);
}

__host__ cudaError_t CUDARTAPI cudaMemcpy2DFromArrayAsync(
    void *dst, size_t dpitch, const struct cudaArray *src, size_t wOffset,
    size_t hOffset, size_t width, size_t height, enum cudaMemcpyKind kind,
    cudaStream_t stream) {
  (void)stream;
  return cudaMemcpy2DFromArray(dst, dpitch, src, wOffset, hOffset, width,
                                height, kind);
}

#if (CUDART_VERSION >= 8000)
cudaError_t CUDARTAPI cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, const char *hostFunc, int blockSize, size_t dynamicSMemSize,
    unsigned int flags) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlagsInternal(
      numBlocks, hostFunc, blockSize, dynamicSMemSize, flags);
}

#endif

#if CUDART_VERSION >= 11040
__host__ cudaError_t CUDARTAPI cudaOccupancyMaxActiveClusters(
    int *numClusters, const void *func, const cudaLaunchConfig_t *config) {
  (void)func;
  (void)config;
  if (!numClusters) return g_last_cudaError = cudaErrorInvalidValue;
  *numClusters = 1;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaOccupancyMaxPotentialClusterSize(
    int *clusterSize, const void *func, const cudaLaunchConfig_t *config) {
  (void)config;
  if (!clusterSize) return g_last_cudaError = cudaErrorInvalidValue;
  // Native cluster support is not implemented. SASS-only registrations have
  // no PTX function_info, and get_kernel() would abort rather than return null.
  if (flash_gpgpu_sim::sass::runtime_functional_requested())
    return g_last_cudaError = cudaErrorNotSupported;
  gpgpu_context *ctx = GPGPU_Context();
  _cuda_device_id *dev = ctx->GPGPUSim_Init();
  unsigned sms_per_gpc = 16;
  if (dev->get_gpgpu() && dev->get_gpgpu()->getShaderCoreConfig())
    sms_per_gpc =
        dev->get_gpgpu()->getShaderCoreConfig()->n_simt_cores_per_cluster;
  function_info *entry = GPGPUSim_Context(ctx)->get_kernel((const char *)func);
  unsigned limit = entry && entry->nonportable_cluster_size_allowed() ? 16 : 8;
  *clusterSize = (int)std::min(sms_per_gpc, limit);
  return g_last_cudaError = cudaSuccess;
}
#endif

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaMemset(void *mem, int c, size_t count) {
  return cudaMemsetInternal(mem, c, count);
}

__host__ cudaError_t CUDARTAPI cudaMemsetAsync(void *mem, int c, size_t count,
                                               cudaStream_t stream = 0) {
  return cudaMemsetAsyncInternal(mem, c, count, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemset2D(void *mem, size_t pitch, int c,
                                            size_t width, size_t height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (width == 0 || height == 0) {
    return g_last_cudaError = cudaSuccess;
  }
  if (mem == NULL || pitch < width) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  // The simulator executes synchronously, so a pitched memset is a
  // sequence of row memsets; bytes in [width, pitch) of each row are
  // left untouched, as the API requires.
  for (size_t row = 0; row < height; row++) {
    cudaError_t error =
        cudaMemsetInternal((char *)mem + row * pitch, c, width);
    if (error != cudaSuccess) {
      return error;
    }
  }
  return g_last_cudaError = cudaSuccess;
}


/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

namespace {
static cudaError_t cudaGetSymbolAddressSizeInternal(void **devPtr, size_t *size,
                                             const char *symbol) {
  if (!symbol) return g_last_cudaError = cudaErrorInvalidSymbol;
  if (!devPtr && !size)
    return g_last_cudaError = cudaErrorInvalidValue;
  uint64_t address = 0;
  size_t symbol_size = 0;
  bool found;
  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    found = flash_gpgpu_sim::sass::runtime_device_global_query(
        symbol, &address, &symbol_size);
  } else {
    gpgpu_context *ctx = GPGPU_Context();
    unsigned long long ptx_address = 0;
    found = ctx->func_sim->gpgpu_ptx_sim_symbol_address_size(
        symbol, GPGPUSim_Context(ctx)->get_device()->get_gpgpu(),
        &ptx_address, &symbol_size);
    address = ptx_address;
  }
  if (!found) return g_last_cudaError = cudaErrorInvalidSymbol;
  if (devPtr) *devPtr = reinterpret_cast<void *>(address);
  if (size) *size = symbol_size;
  return g_last_cudaError = cudaSuccess;
}
}  // namespace

__host__ cudaError_t CUDARTAPI cudaGetSymbolAddress(void **devPtr,
                                                    const char *symbol) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!devPtr) return g_last_cudaError = cudaErrorInvalidValue;
  return cudaGetSymbolAddressSizeInternal(devPtr, NULL, symbol);
}

__host__ cudaError_t CUDARTAPI cudaGetSymbolSize(size_t *size,
                                                 const char *symbol) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!size) return g_last_cudaError = cudaErrorInvalidValue;
  return cudaGetSymbolAddressSizeInternal(NULL, size, symbol);
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/
__host__ cudaError_t CUDARTAPI cudaGetDeviceCount(int *count) {
  return cudaGetDeviceCountInternal(count);
}

__host__ cudaError_t CUDARTAPI
cudaGetDeviceProperties(struct cudaDeviceProp *prop, int device) {
  return cudaGetDevicePropertiesInternal(prop, device);
}

#if (CUDART_VERSION > 5000)
__host__ cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value,
                                                      enum cudaDeviceAttr attr,
                                                      int device) {
  return cudaDeviceGetAttributeInternal(value, attr, device);
}
#endif

__host__ cudaError_t CUDARTAPI
cudaChooseDevice(int *device, const struct cudaDeviceProp *prop) {
  return cudaChooseDeviceInternal(device, prop);
}

__host__ cudaError_t CUDARTAPI cudaSetDevice(int device) {
  return cudaSetDeviceInternal(device);
}

__host__ cudaError_t CUDARTAPI cudaGetDevice(int *device) {
  return cudaGetDeviceInternal(device);
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetLimit(size_t *pValue,
                                                  cudaLimit limit) {
  return cudaDeviceGetLimitInternal(pValue, limit);
}

__host__ cudaError_t CUDARTAPI cudaStreamGetPriority(cudaStream_t hStream,
                                                     int *priority) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)hStream;
  if (!priority) return g_last_cudaError = cudaErrorInvalidValue;
  *priority = 0;  // streams are created at default priority
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetPCIBusId(char *pciBusId, int len,
                                                     int device) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pciBusId || len <= 0) return g_last_cudaError = cudaErrorInvalidValue;
  if (device != 0) return g_last_cudaError = cudaErrorInvalidDevice;
  snprintf(pciBusId, len, "0000:00:00.0");
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaIpcGetMemHandle(cudaIpcMemHandle_t *handle,
                                                   void *devPtr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError =
             ipc_runtime_error(ipc_export_mem(devPtr, handle));
}

__host__ cudaError_t cudaIpcOpenMemHandle(void **devPtr,
                                          cudaIpcMemHandle_t handle,
                                          unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError =
             ipc_runtime_error(ipc_open_mem(&handle, flags, devPtr));
}

__host__ cudaError_t CUDARTAPI cudaIpcCloseMemHandle(void *devPtr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError = ipc_runtime_error(ipc_close_mem(devPtr));
}

__host__ cudaError_t CUDARTAPI
cudaIpcGetEventHandle(cudaIpcEventHandle_t *handle, cudaEvent_t event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError =
             ipc_runtime_error(ipc_export_event(event, handle));
}

__host__ cudaError_t CUDARTAPI
cudaIpcOpenEventHandle(cudaEvent_t *event, cudaIpcEventHandle_t handle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (event == nullptr) return g_last_cudaError = cudaErrorInvalidValue;
  CUevent_st *imported = nullptr;
  const IpcStatus status = ipc_open_event(&handle, &imported);
  *event = imported;
  return g_last_cudaError = ipc_runtime_error(status);
}


/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaBindTexture(
    size_t *offset, const struct textureReference *texref, const void *devPtr,
    const struct cudaChannelFormatDesc *desc, size_t size __dv(UINT_MAX)) {
  return cudaBindTextureInternal(offset, texref, devPtr, desc,
                                 size __dv(UINT_MAX));
}

__host__ cudaError_t CUDARTAPI cudaBindTextureToArray(
    const struct textureReference *texref, const struct cudaArray *array,
    const struct cudaChannelFormatDesc *desc) {
  return cudaBindTextureToArrayInternal(texref, array, desc);
}

__host__ cudaError_t CUDARTAPI
cudaUnbindTexture(const struct textureReference *texref) {
  return cudaUnbindTextureInternal(texref);
}

__host__ cudaError_t CUDARTAPI cudaGetTextureAlignmentOffset(
    size_t *offset, const struct textureReference *texref) {
  (void)texref;
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!offset) return g_last_cudaError = cudaErrorInvalidValue;
  *offset = 0;  // array allocations are always texture-aligned here
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetTextureReference(
    const struct textureReference **texref, const char *symbol) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!texref || !symbol) return g_last_cudaError = cudaErrorInvalidValue;
  const void *ref = ts_gpu()->find_texture_ref(symbol);
  if (!ref) return g_last_cudaError = cudaErrorInvalidSymbol;
  *texref = (const struct textureReference *)ref;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetChannelDesc(
    struct cudaChannelFormatDesc *desc, const struct cudaArray *array) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *desc = array->desc;
  return g_last_cudaError = cudaSuccess;
}

__host__ struct cudaChannelFormatDesc CUDARTAPI cudaCreateChannelDesc(
    int x, int y, int z, int w, enum cudaChannelFormatKind f) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  struct cudaChannelFormatDesc dummy;
  dummy.x = x;
  dummy.y = y;
  dummy.z = z;
  dummy.w = w;
  dummy.f = f;
  return dummy;
}

__host__ cudaError_t CUDARTAPI cudaGetLastError(void) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaError_t error = g_last_cudaError;
  g_last_cudaError = cudaSuccess;
  return error;
}

__host__ const char *cudaGetErrorName(cudaError_t error) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Names match the cudaError_t enumerators in driver_types.h.  The
  // numeric cases keep this working with vendored headers that
  // predate some enumerators.
  switch ((int)error) {
    case 0: return "cudaSuccess";
    case 1: return "cudaErrorInvalidValue";
    case 2: return "cudaErrorMemoryAllocation";
    case 3: return "cudaErrorInitializationError";
    case 4: return "cudaErrorCudartUnloading";
    case 5: return "cudaErrorProfilerDisabled";
    case 6: return "cudaErrorProfilerNotInitialized";
    case 7: return "cudaErrorProfilerAlreadyStarted";
    case 8: return "cudaErrorProfilerAlreadyStopped";
    case 9: return "cudaErrorInvalidConfiguration";
    case 12: return "cudaErrorInvalidPitchValue";
    case 13: return "cudaErrorInvalidSymbol";
    case 16: return "cudaErrorInvalidHostPointer";
    case 17: return "cudaErrorInvalidDevicePointer";
    case 18: return "cudaErrorInvalidTexture";
    case 19: return "cudaErrorInvalidTextureBinding";
    case 20: return "cudaErrorInvalidChannelDescriptor";
    case 21: return "cudaErrorInvalidMemcpyDirection";
    case 22: return "cudaErrorAddressOfConstant";
    case 23: return "cudaErrorTextureFetchFailed";
    case 24: return "cudaErrorTextureNotBound";
    case 25: return "cudaErrorSynchronizationError";
    case 26: return "cudaErrorInvalidFilterSetting";
    case 27: return "cudaErrorInvalidNormSetting";
    case 28: return "cudaErrorMixedDeviceExecution";
    case 31: return "cudaErrorNotYetImplemented";
    case 32: return "cudaErrorMemoryValueTooLarge";
    case 34: return "cudaErrorStubLibrary";
    case 35: return "cudaErrorInsufficientDriver";
    case 36: return "cudaErrorCallRequiresNewerDriver";
    case 37: return "cudaErrorInvalidSurface";
    case 43: return "cudaErrorDuplicateVariableName";
    case 44: return "cudaErrorDuplicateTextureName";
    case 45: return "cudaErrorDuplicateSurfaceName";
    case 46: return "cudaErrorDevicesUnavailable";
    case 49: return "cudaErrorIncompatibleDriverContext";
    case 52: return "cudaErrorMissingConfiguration";
    case 53: return "cudaErrorPriorLaunchFailure";
    case 65: return "cudaErrorLaunchMaxDepthExceeded";
    case 66: return "cudaErrorLaunchFileScopedTex";
    case 67: return "cudaErrorLaunchFileScopedSurf";
    case 68: return "cudaErrorSyncDepthExceeded";
    case 69: return "cudaErrorLaunchPendingCountExceeded";
    case 98: return "cudaErrorInvalidDeviceFunction";
    case 100: return "cudaErrorNoDevice";
    case 101: return "cudaErrorInvalidDevice";
    case 102: return "cudaErrorDeviceNotLicensed";
    case 103: return "cudaErrorSoftwareValidityNotEstablished";
    case 127: return "cudaErrorStartupFailure";
    case 200: return "cudaErrorInvalidKernelImage";
    case 201: return "cudaErrorDeviceUninitialized";
    case 205: return "cudaErrorMapBufferObjectFailed";
    case 206: return "cudaErrorUnmapBufferObjectFailed";
    case 207: return "cudaErrorArrayIsMapped";
    case 208: return "cudaErrorAlreadyMapped";
    case 209: return "cudaErrorNoKernelImageForDevice";
    case 210: return "cudaErrorAlreadyAcquired";
    case 211: return "cudaErrorNotMapped";
    case 212: return "cudaErrorNotMappedAsArray";
    case 213: return "cudaErrorNotMappedAsPointer";
    case 214: return "cudaErrorECCUncorrectable";
    case 215: return "cudaErrorUnsupportedLimit";
    case 216: return "cudaErrorDeviceAlreadyInUse";
    case 217: return "cudaErrorPeerAccessUnsupported";
    case 218: return "cudaErrorInvalidPtx";
    case 219: return "cudaErrorInvalidGraphicsContext";
    case 220: return "cudaErrorNvlinkUncorrectable";
    case 221: return "cudaErrorJitCompilerNotFound";
    case 222: return "cudaErrorUnsupportedPtxVersion";
    case 223: return "cudaErrorJitCompilationDisabled";
    case 224: return "cudaErrorUnsupportedExecAffinity";
    case 225: return "cudaErrorUnsupportedDevSideSync";
    case 226: return "cudaErrorContained";
    case 300: return "cudaErrorInvalidSource";
    case 301: return "cudaErrorFileNotFound";
    case 302: return "cudaErrorSharedObjectSymbolNotFound";
    case 303: return "cudaErrorSharedObjectInitFailed";
    case 304: return "cudaErrorOperatingSystem";
    case 400: return "cudaErrorInvalidResourceHandle";
    case 401: return "cudaErrorIllegalState";
    case 402: return "cudaErrorLossyQuery";
    case 500: return "cudaErrorSymbolNotFound";
    case 600: return "cudaErrorNotReady";
    case 700: return "cudaErrorIllegalAddress";
    case 701: return "cudaErrorLaunchOutOfResources";
    case 702: return "cudaErrorLaunchTimeout";
    case 703: return "cudaErrorLaunchIncompatibleTexturing";
    case 704: return "cudaErrorPeerAccessAlreadyEnabled";
    case 705: return "cudaErrorPeerAccessNotEnabled";
    case 708: return "cudaErrorSetOnActiveProcess";
    case 709: return "cudaErrorContextIsDestroyed";
    case 710: return "cudaErrorAssert";
    case 711: return "cudaErrorTooManyPeers";
    case 712: return "cudaErrorHostMemoryAlreadyRegistered";
    case 713: return "cudaErrorHostMemoryNotRegistered";
    case 714: return "cudaErrorHardwareStackError";
    case 715: return "cudaErrorIllegalInstruction";
    case 716: return "cudaErrorMisalignedAddress";
    case 717: return "cudaErrorInvalidAddressSpace";
    case 718: return "cudaErrorInvalidPc";
    case 719: return "cudaErrorLaunchFailure";
    case 720: return "cudaErrorCooperativeLaunchTooLarge";
    case 721: return "cudaErrorTensorMemoryLeak";
    case 800: return "cudaErrorNotPermitted";
    case 801: return "cudaErrorNotSupported";
    case 802: return "cudaErrorSystemNotReady";
    case 803: return "cudaErrorSystemDriverMismatch";
    case 804: return "cudaErrorCompatNotSupportedOnDevice";
    case 805: return "cudaErrorMpsConnectionFailed";
    case 806: return "cudaErrorMpsRpcFailure";
    case 807: return "cudaErrorMpsServerNotReady";
    case 808: return "cudaErrorMpsMaxClientsReached";
    case 809: return "cudaErrorMpsMaxConnectionsReached";
    case 810: return "cudaErrorMpsClientTerminated";
    case 811: return "cudaErrorCdpNotSupported";
    case 812: return "cudaErrorCdpVersionMismatch";
    case 900: return "cudaErrorStreamCaptureUnsupported";
    case 901: return "cudaErrorStreamCaptureInvalidated";
    case 902: return "cudaErrorStreamCaptureMerge";
    case 903: return "cudaErrorStreamCaptureUnmatched";
    case 904: return "cudaErrorStreamCaptureUnjoined";
    case 905: return "cudaErrorStreamCaptureIsolation";
    case 906: return "cudaErrorStreamCaptureImplicit";
    case 907: return "cudaErrorCapturedEvent";
    case 908: return "cudaErrorStreamCaptureWrongThread";
    case 909: return "cudaErrorTimeout";
    case 910: return "cudaErrorGraphExecUpdateFailure";
    case 911: return "cudaErrorExternalDevice";
    case 912: return "cudaErrorInvalidClusterSize";
    case 913: return "cudaErrorFunctionNotLoaded";
    case 914: return "cudaErrorInvalidResourceType";
    case 915: return "cudaErrorInvalidResourceConfiguration";
    case 999: return "cudaErrorUnknown";
    case 10000: return "cudaErrorApiFailureBase";
    default:
      return "cudaErrorUnknown";
  }
}

__host__ const char *CUDARTAPI cudaGetErrorString(cudaError_t error) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (error == cudaSuccess) return "no error";
  // The string describes the argument, not the thread's last error.
  const char *name = cudaGetErrorName(error);
  char buf[1024];
  snprintf(buf, 1024, "%s (code = %d)", name, (int)error);
  return strdup(buf);
}


// SST specific cuda apis
__host__ cudaError_t CUDARTAPI cudaSetupArgumentSST(uint64_t arg,
                                                    uint8_t value[200],
                                                    size_t size,
                                                    size_t offset) {
  void *local_value;
  local_value = (void *)malloc(size);

  if (arg) {
    memcpy(local_value, (void *)&arg, size);
  } else {
    memcpy(local_value, value, size);
  }
  return cudaSetupArgumentInternal(local_value, size, offset);
}

__host__ cudaError_t CUDARTAPI cudaSetupArgument(const void *arg, size_t size,
                                                 size_t offset) {
  return cudaSetupArgumentInternal(arg, size, offset);
}

// SST specific cuda apis
__host__ cudaError_t CUDARTAPI cudaLaunchSST(uint64_t hostFun) {
  return cudaLaunchInternal((char *)hostFun);
}

__host__ cudaError_t CUDARTAPI cudaLaunch(const char *hostFun) {
  return cudaLaunchInternal(hostFun);
}

__host__ cudaError_t CUDARTAPI cudaLaunchKernel(const char *hostFun,
                                                dim3 gridDim, dim3 blockDim,
                                                const void **args,
                                                size_t sharedMem,
                                                cudaStream_t stream) {
  return cudaLaunchKernelInternal(hostFun, gridDim, blockDim, args, sharedMem,
                                  stream);
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/


// Cooperative launch: the simulator co-schedules CTAs through the normal
// launch path. Grid-wide synchronization (cooperative_groups grid.sync)
// uses a zero-initialized sense-reversing barrier in global memory whose
// address the kernel reads from %envreg1/%envreg2, as on hardware.
// Residency limits of a real cooperative launch are not enforced.
cudaError_t alloc_coop_barrier() {
  // One 8-byte barrier per cooperative launch. It is intentionally not
  // freed: kernel completion has no teardown hook here, and reusing a
  // barrier across launches would race with a still-running grid.
  void *barrier = NULL;
  cudaError_t err = cudaMallocInternal(&barrier, 8);
  if (err != cudaSuccess) return err;
  err = cudaMemsetInternal(barrier, 0, 8);
  if (err != cudaSuccess) return err;
  g_pending_coop_barrier = (unsigned long long)barrier;
  return cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaLaunchCooperativeKernel(
    const void *func, dim3 gridDim, dim3 blockDim, void **args,
    size_t sharedMem, cudaStream_t stream) {
  cudaError_t err = alloc_coop_barrier();
  if (err != cudaSuccess) return err;
  err = cudaLaunchKernelInternal((const char *)func, gridDim, blockDim,
                                 (const void **)args, sharedMem, stream);
  g_pending_coop_barrier = 0;  // consumed, or stale after an error return
  return err;
}

__host__ cudaError_t CUDARTAPI cudaLaunchCooperativeKernel_ptsz(
    const void *func, dim3 gridDim, dim3 blockDim, void **args,
    size_t sharedMem, cudaStream_t stream) {
  return cudaLaunchCooperativeKernel(func, gridDim, blockDim, args, sharedMem,
                                     stream);
}

// Stream attributes (e.g. the L2 access-policy window) are recorded and
// read back; they do not change scheduling in the simulator.
namespace {
std::map<std::pair<cudaStream_t, int>, cudaStreamAttrValue> &
stream_attributes() {
  static std::map<std::pair<cudaStream_t, int>, cudaStreamAttrValue> attrs;
  return attrs;
}
std::mutex &stream_attributes_mutex() {
  static std::mutex mutex;
  return mutex;
}
cudaStream_t normalize_stream(cudaStream_t stream) {
  return stream == cudaStreamLegacy ? nullptr : stream;
}
}  // namespace

void erase_stream_attributes(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(stream_attributes_mutex());
  auto &attrs = stream_attributes();
  for (auto it = attrs.begin(); it != attrs.end();) {
    if (it->first.first == normalize_stream(stream))
      it = attrs.erase(it);
    else
      ++it;
  }
}

__host__ cudaError_t CUDARTAPI cudaStreamSetAttribute(
    cudaStream_t hStream, cudaStreamAttrID attr,
    const cudaStreamAttrValue *value) {
  if (!value) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(stream_attributes_mutex());
  stream_attributes()[std::make_pair(normalize_stream(hStream),
                                     (int)attr)] = *value;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamSetAttribute_ptsz(
    cudaStream_t hStream, cudaStreamAttrID attr,
    const cudaStreamAttrValue *value) {
  return cudaStreamSetAttribute(hStream, attr, value);
}

__host__ cudaError_t CUDARTAPI cudaStreamGetAttribute(
    cudaStream_t hStream, cudaStreamAttrID attr,
    cudaStreamAttrValue *value_out) {
  if (!value_out) return g_last_cudaError = cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(stream_attributes_mutex());
  auto it = stream_attributes().find(
      std::make_pair(normalize_stream(hStream), (int)attr));
  if (it == stream_attributes().end()) {
    memset(value_out, 0, sizeof(*value_out));
  } else {
    *value_out = it->second;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamGetAttribute_ptsz(
    cudaStream_t hStream, cudaStreamAttrID attr,
    cudaStreamAttrValue *value_out) {
  return cudaStreamGetAttribute(hStream, attr, value_out);
}

__host__ cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t *stream) {
  return cudaStreamCreateInternal(stream);
}

// TODO: introduce priorities
__host__ cudaError_t CUDARTAPI cudaStreamCreateWithPriority(
    cudaStream_t *stream, unsigned int flags, int priority) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaStreamCreate(stream);
}

__host__ cudaError_t CUDARTAPI
cudaDeviceGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaSuccess;
}

__host__ __device__ cudaError_t CUDARTAPI
cudaStreamCreateWithFlags(cudaStream_t *stream, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaStreamCreate(stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream) {
  return cudaStreamDestroyInternal(stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamAttachMemAsync(cudaStream_t stream,
                                                        void *devPtr,
                                                        size_t length,
                                                        unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  {
    cudaError_t capture_error =
        capture_unsafe_gate("cudaStreamAttachMemAsync");
    if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  }
  return g_last_cudaError = ipc_runtime_error(
             enqueue_attach_mem(stream, devPtr, length, flags));
}

__host__ cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  return cudaStreamSynchronizeInternal(stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
#if (CUDART_VERSION >= 3000)
  gpgpu_context *ctx = GPGPU_Context();
  GPGPUSim_Context(ctx);
  if (struct CUstream_st *s = gpgpusim_stream(stream)) {
    if (!stream_is_registered(s))
      return g_last_cudaError = cudaErrorInvalidValue;
    return g_last_cudaError = s->empty() ? cudaSuccess : cudaErrorNotReady;
  }
  return g_last_cudaError =
             ctx->the_gpgpusim->g_stream_manager->empty_protected()
                 ? cudaSuccess
                 : cudaErrorNotReady;
#else
  printf(
      "GPGPU-Sim PTX: WARNING: Asynchronous kernel execution not supported "
      "(%s)\n",
      __my_func__);
  return g_last_cudaError = cudaSuccess;  // it is always success because all
                                          // cuda calls are synchronous
#endif
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t *event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (event == nullptr) return g_last_cudaError = cudaErrorInvalidValue;
  CUevent_st *e = nullptr;
  const IpcStatus status = create_tracked_event(0, &e);
  if (status != IpcStatus::kOk) {
#if CUDART_VERSION >= 3000
    *event = nullptr;
#endif
    return g_last_cudaError = ipc_runtime_error(status);
  }
#if CUDART_VERSION >= 3000
  *event = e;
#else
  *event = e->get_uid();
#endif
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event,
                                               cudaStream_t stream) {
  return cudaEventRecordInternal(event, stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream,
                                                   cudaEvent_t event,
                                                   unsigned int flags) {
  return cudaStreamWaitEventInternal(stream, event, flags);
}

// Per-thread default stream variants emitted for binaries compiled with
// --default-stream per-thread.  The sentinel stream they may carry is
// normalized to stream zero by gpgpusim_stream at the entry points above.
__host__ cudaError_t CUDARTAPI cudaStreamSynchronize_ptsz(
    cudaStream_t stream) {
  return cudaStreamSynchronize(stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamQuery_ptsz(cudaStream_t stream) {
  return cudaStreamQuery(stream);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyAsync_ptsz(
    void *dst, const void *src, size_t count, enum cudaMemcpyKind kind,
    cudaStream_t stream) {
  return cudaMemcpyAsync(dst, src, count, kind, stream);
}

__host__ cudaError_t CUDARTAPI cudaMemsetAsync_ptsz(void *mem, int c,
                                                    size_t count,
                                                    cudaStream_t stream) {
  return cudaMemsetAsync(mem, c, count, stream);
}

__host__ cudaError_t CUDARTAPI cudaEventRecord_ptsz(cudaEvent_t event,
                                                    cudaStream_t stream) {
  return cudaEventRecord(event, stream);
}

__host__ cudaError_t CUDARTAPI cudaStreamWaitEvent_ptsz(cudaStream_t stream,
                                                        cudaEvent_t event,
                                                        unsigned int flags) {
  return cudaStreamWaitEvent(stream, event, flags);
}

__host__ cudaError_t CUDARTAPI cudaLaunchKernel_ptsz(
    const char *hostFun, dim3 gridDim, dim3 blockDim, const void **args,
    size_t sharedMem, cudaStream_t stream) {
  return cudaLaunchKernel(hostFun, gridDim, blockDim, args, sharedMem,
                          stream);
}

__host__ cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *e = get_event(event);
  if (e == NULL) {
    return g_last_cudaError = cudaErrorInvalidValue;
  } else if (e->done()) {
    return g_last_cudaError = cudaSuccess;
  } else {
    return g_last_cudaError = cudaErrorNotReady;
  }
}

__host__ cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *e = get_event(event);
  if (e == nullptr) return g_last_cudaError = cudaErrorInvalidValue;
  printf("GPGPU-Sim API: cudaEventSynchronize ** waiting for event\n");
  fflush(stdout);
  while (!e->done()) usleep(100);
  printf("GPGPU-Sim API: cudaEventSynchronize ** event detected\n");
  fflush(stdout);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!destroy_tracked_event(event))
    return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaEventElapsedTime(float *ms,
                                                    cudaEvent_t start,
                                                    cudaEvent_t end) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (ms == nullptr || start == nullptr || end == nullptr)
    return g_last_cudaError = cudaErrorInvalidValue;
  CUevent_st *s = get_event(start);
  CUevent_st *e = get_event(end);
  if (s == NULL || e == NULL) return g_last_cudaError = cudaErrorUnknown;
  if (s->disable_timing() || e->disable_timing())
    return g_last_cudaError = cudaErrorInvalidValue;
  if (!s->done() || !e->done())
    return g_last_cudaError = cudaErrorNotReady;
  // CUDA event time follows the device timeline, not simulator host runtime.
  // shader_clock() is kHz, so cycles / kHz yields milliseconds.
  *ms = (e->sim_cycle() - s->sim_cycle()) /
        GPGPU_Context()->the_gpgpusim->g_the_gpu->shader_clock();
  return g_last_cudaError = cudaSuccess;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

__host__ cudaError_t CUDARTAPI cudaThreadExit(void) {
  return cudaThreadExitInternal();
}

__host__ cudaError_t CUDARTAPI cudaThreadSynchronize(void) {
  return cudaThreadSynchronizeInternal();
}

__host__ cudaError_t CUDARTAPI cudaThreadSynchronizeSST(void) {
  // For SST, perform a one-time check and let SST_Cycle()
  // do the polling test and invoke callback to SST
  // to signal ThreadSynchonize done
  gpgpu_context *ctx = GPGPU_Context();
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  // Called on host side
  bool thread_sync_done = ctx->synchronize_check();
  g_last_cudaError = cudaSuccess;
  if (thread_sync_done) {
    // We are already done, so no need to poll for sync done
    ctx->requested_synchronize = false;
    return cudaSuccess;
  } else {
    return cudaErrorNotReady;
  }
}

int CUDARTAPI __cudaSynchronizeThreads(void **, void *) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaThreadExit();
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

#if (CUDART_VERSION >= 3010)
int dummy0() {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return 0;
}

int dummy1() {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return 2 << 20;
}

typedef int (*ExportedFunction)();

static ExportedFunction exportTable[3] = {&dummy0, &dummy0, &dummy0};

__host__ cudaError_t CUDARTAPI cudaGetExportTable(
    const void **ppExportTable, const cudaUUID_t *pExportTableId) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("cudaGetExportTable: UUID = ");
  for (int s = 0; s < 16; s++) {
    printf("%#2x ", (unsigned char)(pExportTableId->bytes[s]));
  }
  *ppExportTable = &exportTable;

  printf("\n");
  return g_last_cudaError = cudaSuccess;
}

#endif

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/

// #include "../../cuobjdump_to_ptxplus/cuobjdump_parser.h"

// extracts all ptx files from binary and dumps into
// prog_name.unique_no.sm_<>.ptx files
void cuda_runtime_api::extract_ptx_files_using_cuobjdump_internal(
    CUctx_st *context, std::string &app_binary) {
  char command[2048];
  char *pytorch_bin = getenv("PYTORCH_BIN");

  char ptx_list_file_name[1024];
  snprintf(ptx_list_file_name, 1024, "_cuobjdump_list_ptx_XXXXXX");
  int fd2 = mkstemp(ptx_list_file_name);
  close(fd2);

  if (pytorch_bin != NULL && strlen(pytorch_bin) != 0) {
    app_binary = std::string(pytorch_bin);
  }
  app_binary_path = app_binary;

  // only want file names
  snprintf(command, sizeof(command),
           "$CUDA_INSTALL_PATH/bin/cuobjdump -lptx %s  | cut -d \":\" -f 2 | "
           "awk '{$1=$1}1' > %s",
           app_binary.c_str(), ptx_list_file_name);
  if (GPTRACE(PTX_IR)) {
    char cwd_buf[4096];
    [[maybe_unused]] const char *cwd =
        getcwd(cwd_buf, sizeof(cwd_buf)) ? cwd_buf : "<getcwd failed>";
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: extract cwd=%s app_binary=%s list_file=%s\n", cwd,
                 app_binary.c_str(), ptx_list_file_name);
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: extract command=%s\n", command);
  }
  if (system(command) != 0) {
    printf("WARNING: Failed to execute cuobjdump to get list of ptx files \n");
    exit(0);
  }
  if (!gpgpu_ctx->device_runtime->g_cdp_enabled) {
    // based on the list above, dump ptx files individually. Format of dumped
    // ptx file is prog_name.unique_no.sm_<>.ptx

    std::ifstream infile(ptx_list_file_name);
    std::string line;
    while (std::getline(infile, line)) {
      // int pos = line.find(std::string(get_app_binary_name(app_binary)));
      const char *ptx_file = line.c_str();
      printf("Extracting specific PTX file named %s \n", ptx_file);
      snprintf(command, 1000, "$CUDA_INSTALL_PATH/bin/cuobjdump -xptx %s %s",
               ptx_file, app_binary.c_str());
      if (system(command) != 0) {
        printf("ERROR: command: %s failed \n", command);
        exit(0);
      }
      context->no_of_ptx++;
    }
  }

  if (!context->no_of_ptx) {
    printf(
        "WARNING: Number of ptx in the executable file are 0. One of the "
        "reasons might be\n");
    printf("\t1. CDP is enabled\n");
    printf("\t2. When using PyTorch, PYTORCH_BIN is not set correctly\n");
  }

  std::ifstream infile(ptx_list_file_name);
  std::string line;
  while (std::getline(infile, line)) {
    // int pos = line.find(std::string(get_app_binary_name(app_binary)));
    size_t pos1 = line.find("sm_");
    size_t pos2 = line.find_last_of(".");
    if (pos1 == std::string::npos && pos2 == std::string::npos) {
      printf("ERROR: PTX list is not in correct format");
      exit(0);
    }
    std::string vstr = line.substr(pos1 + 3, pos2 - pos1 - 3);
    // Extract base version number and suffix
    unsigned version = 0;
    size_t i = 0;
    while (i < vstr.length() && isdigit(vstr[i])) {
      version = version * 10 + (vstr[i] - '0');
      i++;
    }
    if (version_filename.find(version) == version_filename.end()) {
      version_filename[version] = std::set<std::string>();
    }
    version_filename[version].insert(line);
  }
}

void cuda_runtime_api::extract_ptx_files_using_cuobjdump(CUctx_st *context,
                                                         const char *fn) {
  std::string app_binary = get_app_binary(fn);
  this->extract_ptx_files_using_cuobjdump_internal(context, app_binary);
}

void cuda_runtime_api::extract_ptx_files_using_cuobjdump(CUctx_st *context) {
  std::string app_binary = get_app_binary();
  this->extract_ptx_files_using_cuobjdump_internal(context, app_binary);
}

//! Call cuobjdump to extract everything (-elf -sass -ptx)
/*!
 *	This Function extract the whole PTX (for all the files) using cuobjdump
 *	to _cuobjdump_complete_output_XXXXXX then runs a parser to chop it up
 *with each binary in its own file It is also responsible for extracting the
 *libraries linked to the binary if the option is enabled
 * */
void cuda_runtime_api::extract_code_using_cuobjdump_internal(
    CUctx_st *context, std::string &app_binary,
    std::function<void(CUctx_st *)> ctx_extract_ptx_func) {
  // prevent the dumping by cuobjdump everytime we execute the code!
  const char *override_cuobjdump = getenv("CUOBJDUMP_SIM_FILE");
  char command[1000];
  // Running cuobjdump using dynamic link to current process
  snprintf(command, 1000, "md5sum %s ", app_binary.c_str());
  printf("Running md5sum using \"%s\"\n", command);
  if (system(command)) {
    std::cout << "Failed to execute: " << command << std::endl;
    exit(1);
  }
  // Running cuobjdump using dynamic link to current process
  // Needs the option '-all' to extract PTX from CDP-enabled binary

  // dump ptx for all individial ptx files into sepearte files which is later
  // used by ptxas.
  int result = 0;
#if (CUDART_VERSION >= 6000)
  ctx_extract_ptx_func(context);
  return;
#endif
  // TODO: redundant to dump twice. how can it be prevented?
  // dump only for specific arch
  char fname[1024];
  if ((override_cuobjdump == NULL) || (strlen(override_cuobjdump) == 0)) {
    snprintf(fname, 1024, "_cuobjdump_complete_output_XXXXXX");
    int fd = mkstemp(fname);
    close(fd);
    if (!gpgpu_ctx->device_runtime->g_cdp_enabled)
      snprintf(command, 1000,
               "$CUDA_INSTALL_PATH/bin/cuobjdump -ptx -elf -sass %s > %s",
               app_binary.c_str(), fname);
    else
      snprintf(command, 1000,
               "$CUDA_INSTALL_PATH/bin/cuobjdump -ptx -elf -sass -all %s > %s",
               app_binary.c_str(), fname);
    bool parse_output = true;
    result = system(command);
    if (result) {
      if (context->get_device()
              ->get_gpgpu()
              ->get_config()
              .experimental_lib_support() &&
          (result == 65280)) {
        // Some CUDA application may exclusively use kernels provided by CUDA
        // libraries (e.g. CUBLAS).  Skipping cuobjdump extraction from the
        // executable for this case.
        // 65280 is the return code from cuobjdump denoting the specific error
        // (tested on CUDA 4.0/4.1/4.2)
        printf("WARNING: Failed to execute: %s\n", command);
        printf("         Executable binary does not contain any GPU kernel.\n");
        parse_output = false;
      } else {
        printf("ERROR: Failed to execute: %s\n", command);
        exit(1);
      }
    }

    if (parse_output) {
      printf("Parsing file %s\n", fname);
      FILE *cuobjdump_in;
      cuobjdump_in = fopen(fname, "r");

      struct cuobjdump_parser parser;
      parser.elfserial = 1;
      parser.ptxserial = 1;
      cuobjdump_lex_init(&(parser.scanner));
      cuobjdump_set_in(cuobjdump_in, (parser.scanner));
      cuobjdump_parse(parser.scanner, &parser, cuobjdumpSectionList);
      cuobjdump_lex_destroy(parser.scanner);
      fclose(cuobjdump_in);
      printf("Done parsing!!!\n");
    } else {
      printf("Parsing skipped for %s\n", fname);
    }

    if (context->get_device()
            ->get_gpgpu()
            ->get_config()
            .experimental_lib_support()) {
      // Experimental library support
      // Currently only for cufft

      std::stringstream cmd;
      cmd << "ldd " << app_binary
          << " | grep $CUDA_INSTALL_PATH | awk \'{print $3}\' > _tempfile_.txt";
      int result = system(cmd.str().c_str());
      if (result) {
        std::cout << "Failed to execute: " << cmd.str() << std::endl;
        exit(1);
      }
      std::ifstream libsf;
      libsf.open("_tempfile_.txt");
      if (!libsf.is_open()) {
        std::cout << "Failed to open: _tempfile_.txt" << std::endl;
        exit(1);
      }

      // Save the original section list
      std::list<cuobjdumpSection *> tmpsl = cuobjdumpSectionList;
      cuobjdumpSectionList.clear();

      std::string line;
      std::getline(libsf, line);
      std::cout << "DOING: " << line << std::endl;
      int cnt = 1;
      while (libsf.good()) {
        std::stringstream libcodfn;
        libcodfn << "_cuobjdump_complete_lib_" << cnt << "_";
        cmd.str("");  // resetting
        cmd << "$CUDA_INSTALL_PATH/bin/cuobjdump -ptx -elf -sass ";
        cmd << line;
        cmd << " > ";
        cmd << libcodfn.str();
        std::cout << "Running cuobjdump on " << line << std::endl;
        std::cout << "Using command: " << cmd.str() << std::endl;
        result = system(cmd.str().c_str());
        if (result) {
          printf("ERROR: Failed to execute: %s\n", command);
          exit(1);
        }
        std::cout << "Done" << std::endl;

        std::cout << "Trying to parse " << libcodfn.str() << std::endl;
        FILE *cuobjdump_in;
        cuobjdump_in = fopen(libcodfn.str().c_str(), "r");
        struct cuobjdump_parser parser;
        parser.elfserial = 1;
        parser.ptxserial = 1;
        cuobjdump_lex_init(&(parser.scanner));
        cuobjdump_set_in(cuobjdump_in, (parser.scanner));
        cuobjdump_parse(parser.scanner, &parser, cuobjdumpSectionList);
        cuobjdump_lex_destroy(parser.scanner);
        fclose(cuobjdump_in);
        std::getline(libsf, line);
      }
      libSectionList = cuobjdumpSectionList;

      // Restore the original section list
      cuobjdumpSectionList = tmpsl;
    }
  } else {
    printf(
        "GPGPU-Sim PTX: overriding cuobjdump with '%s' (CUOBJDUMP_SIM_FILE is "
        "set)\n",
        override_cuobjdump);
    snprintf(fname, 1024, "%s", override_cuobjdump);
  }
}

void cuda_runtime_api::extract_code_using_cuobjdump(const char *fn) {
  CUctx_st *context = GPGPUSim_Context(gpgpu_ctx);
  std::string app_binary = get_app_binary(fn);
  auto ctx_extract_ptx_func = [=](CUctx_st *context) {
    extract_ptx_files_using_cuobjdump(context, fn);
  };
  extract_code_using_cuobjdump_internal(context, app_binary,
                                        ctx_extract_ptx_func);
}

void cuda_runtime_api::extract_code_using_cuobjdump() {
  CUctx_st *context = GPGPUSim_Context(gpgpu_ctx);
  std::string app_binary = get_app_binary();
  auto ctx_extract_ptx_func = [=](CUctx_st *context) {
    extract_ptx_files_using_cuobjdump(context);
  };
  extract_code_using_cuobjdump_internal(context, app_binary,
                                        ctx_extract_ptx_func);
}

//! Read file into char*
// TODO: convert this to C++ streams, will be way cleaner
char *readfile(const std::string filename) {
  assert(filename != "");
  FILE *fp = fopen(filename.c_str(), "r");
  if (!fp) {
    std::cout << "ERROR: Could not open file %s for reading\n"
              << filename << std::endl;
    assert(0);
  }
  // finding size of the file
  int filesize = 0;
  fseek(fp, 0, SEEK_END);

  filesize = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  // allocate and copy the entire ptx
  char *ret = (char *)malloc((filesize + 1) * sizeof(char));
  int num = fread(ret, 1, filesize, fp);
  if (num == 0) {
    std::cout << "ERROR: Could not read data from file %s\n"
              << filename << std::endl;
    assert(0);
  }
  ret[filesize] = '\0';
  fclose(fp);
  return ret;
}

//! Function that helps debugging
void printSectionList(std::list<cuobjdumpSection *> sl) {
  std::list<cuobjdumpSection *>::iterator iter;
  for (iter = sl.begin(); iter != sl.end(); iter++) {
    (*iter)->print();
  }
}

//! Remove unecessary sm versions from the section list
std::list<cuobjdumpSection *> cuda_runtime_api::pruneSectionList(
    CUctx_st *context) {
  unsigned forced_max_capability = context->get_device()
                                       ->get_gpgpu()
                                       ->get_config()
                                       .get_forced_max_capability();

  // For ptxplus, force the max capability to 19 if it's higher or
  // unspecified(0)
  if (context->get_device()->get_gpgpu()->get_config().convert_to_ptxplus()) {
    if ((forced_max_capability == 0) || (forced_max_capability >= 20)) {
      printf(
          "GPGPU-Sim: WARNING: Capability >= 20 are not supported in "
          "PTXPlus\n\tSetting forced_max_capability to 19\n");
      forced_max_capability = 19;
    }
  }

  std::list<cuobjdumpSection *> prunedList;

  // Find the highest capability (that is lower than the forced maximum) for
  // each cubin file and set it in cuobjdumpSectionMap. Do this only for ptx
  // sections
  std::map<std::string, unsigned> cuobjdumpSectionMap;
  unsigned min_ptx_capability_found = 0;
  for (std::list<cuobjdumpSection *>::iterator iter =
           cuobjdumpSectionList.begin();
       iter != cuobjdumpSectionList.end(); iter++) {
    unsigned capability = (*iter)->getArch();
    if (dynamic_cast<cuobjdumpPTXSection *>(*iter) != NULL) {
      if (capability < min_ptx_capability_found ||
          min_ptx_capability_found == 0)
        min_ptx_capability_found = capability;
      if (capability <= forced_max_capability || forced_max_capability == 0) {
        if ((cuobjdumpSectionMap.find((*iter)->getIdentifier()) ==
             cuobjdumpSectionMap.end()) ||
            (cuobjdumpSectionMap[(*iter)->getIdentifier()] < capability))
          cuobjdumpSectionMap[(*iter)->getIdentifier()] = capability;
      }
    }
  }

  // Throw away the sections with the lower capabilites and push those with the
  // highest in the pruned list
  for (std::list<cuobjdumpSection *>::iterator iter =
           cuobjdumpSectionList.begin();
       iter != cuobjdumpSectionList.end(); iter++) {
    unsigned capability = (*iter)->getArch();
    if (capability == cuobjdumpSectionMap[(*iter)->getIdentifier()]) {
      prunedList.push_back(*iter);
    } else {
      delete *iter;
    }
  }
  if (prunedList.empty()) {
    printf(
        "Error: No PTX sections found with sm capability that is lower than "
        "current forced maximum capability \n minimum ptx capability found = "
        "%u, maximum forced ptx capability = %u \n User might want to change "
        "either the forced maximum capability from gpgpusim configuration or "
        "update the compilation to generate the required PTX version\n",
        min_ptx_capability_found, forced_max_capability);
    abort();
  }
  return prunedList;
}

//! Merge all PTX sections that have a specific identifier into one file
std::list<cuobjdumpSection *> cuda_runtime_api::mergeMatchingSections(
    std::string identifier) {
  const char *ptxcode = "";
  std::list<cuobjdumpSection *>::iterator old_iter;
  cuobjdumpPTXSection *old_ptxsection = NULL;
  cuobjdumpPTXSection *ptxsection;
  std::list<cuobjdumpSection *> mergedList;

  for (std::list<cuobjdumpSection *>::iterator iter =
           cuobjdumpSectionList.begin();
       iter != cuobjdumpSectionList.end(); iter++) {
    if ((ptxsection = dynamic_cast<cuobjdumpPTXSection *>(*iter)) != NULL &&
        strcmp(ptxsection->getIdentifier().c_str(), identifier.c_str()) == 0) {
      // Read and remove the last PTX section
      if (old_ptxsection != NULL) {
        ptxcode = readfile(old_ptxsection->getPTXfilename());
        // remove ptx file?
        delete *old_iter;
      }

      // Append all the PTX from the last PTX section into the current PTX
      // section Add 50 to ptxcode to ignore the information regarding
      // version/target/address_size
      if (strlen(ptxcode) >= 50) {
        FILE *ptxfile = fopen((ptxsection->getPTXfilename()).c_str(), "a");
        fprintf(ptxfile, "%s", ptxcode + 50);
        fclose(ptxfile);
      }

      old_iter = iter;
      old_ptxsection = ptxsection;
    }
    // Store all non-PTX sections and PTX sections with non-matching identifiers
    else {
      mergedList.push_back(*iter);
    }
  }

  // Store the final PTX section
  mergedList.push_back(*old_iter);

  return mergedList;
}

//! Merge any PTX sections with matching identifiers
std::list<cuobjdumpSection *> cuda_runtime_api::mergeSections() {
  std::vector<std::string> identifier;
  cuobjdumpPTXSection *ptxsection;

  // Add all identifiers present in PTX sections to a vector
  for (std::list<cuobjdumpSection *>::iterator iter =
           cuobjdumpSectionList.begin();
       iter != cuobjdumpSectionList.end(); iter++) {
    if ((ptxsection = dynamic_cast<cuobjdumpPTXSection *>(*iter)) != NULL) {
      std::string current_id = ptxsection->getIdentifier();

      // If we haven't yet seen a given identifier, add it to the vector
      if (std::find(identifier.begin(), identifier.end(), current_id) ==
          identifier.end()) {
        identifier.push_back(current_id);
      }
    }
  }

  // Call mergeMatchingSections on all identifiers in the vector
  for (std::vector<std::string>::iterator iter = identifier.begin();
       iter != identifier.end(); iter++) {
    cuobjdumpSectionList = mergeMatchingSections(*iter);
  }

  return cuobjdumpSectionList;
}

//! Within the section list, find the ELF section corresponding to a given
//! identifier
cuobjdumpELFSection *findELFSectionInList(
    std::list<cuobjdumpSection *> sectionlist, const std::string identifier) {
  std::list<cuobjdumpSection *>::iterator iter;
  for (iter = sectionlist.begin(); iter != sectionlist.end(); iter++) {
    cuobjdumpELFSection *elfsection;
    if ((elfsection = dynamic_cast<cuobjdumpELFSection *>(*iter)) != NULL) {
      if (elfsection->getIdentifier() == identifier) return elfsection;
    }
  }
  return NULL;
}

//! Find an ELF section in all the known lists
cuobjdumpELFSection *cuda_runtime_api::findELFSection(
    const std::string identifier) {
  cuobjdumpELFSection *sec =
      findELFSectionInList(cuobjdumpSectionList, identifier);
  if (sec != NULL) return sec;
  sec = findELFSectionInList(libSectionList, identifier);
  if (sec != NULL) return sec;
  std::cout << "Could not find " << identifier << std::endl;
  assert(0 && "Could not find the required ELF section");
  return NULL;
}

//! Within the section list, find the PTX section corresponding to a given
//! identifier
cuobjdumpPTXSection *cuda_runtime_api::findPTXSectionInList(
    std::list<cuobjdumpSection *> &sectionlist, const std::string identifier) {
  std::list<cuobjdumpSection *>::iterator iter;
  for (iter = sectionlist.begin(); iter != sectionlist.end(); iter++) {
    cuobjdumpPTXSection *ptxsection;
    if ((ptxsection = dynamic_cast<cuobjdumpPTXSection *>(*iter)) != NULL) {
      if (ptxsection->getIdentifier() == identifier)
        return ptxsection;
      else {
        if (gpgpu_ctx->device_runtime->g_cdp_enabled) {
          printf(
              "Warning: __cudaRegisterFatBinary needs %s, but find PTX section "
              "with %s\n",
              identifier.c_str(), ptxsection->getIdentifier().c_str());
          return ptxsection;
        }
      }
    }
  }
  return NULL;
}

//! Find an PTX section in all the known lists
cuobjdumpPTXSection *cuda_runtime_api::findPTXSection(
    const std::string identifier) {
  cuobjdumpPTXSection *sec =
      findPTXSectionInList(cuobjdumpSectionList, identifier);
  if (sec != NULL) return sec;
  sec = findPTXSectionInList(libSectionList, identifier);
  if (sec != NULL) return sec;
  std::cout << "Could not find " << identifier << std::endl;
  assert(0 && "Could not find the required PTX section");
  return NULL;
}

//! Extract the code using cuobjdump and remove unnecessary sections
void cuda_runtime_api::cuobjdumpInit_internal(
    std::function<void()> ctx_extract_code_func) {
  CUctx_st *context = GPGPUSim_Context(gpgpu_ctx);
  ctx_extract_code_func();  // extract all the output of cuobjdump to
                            // _cuobjdump_*.*
  const char *pre_load = getenv("CUOBJDUMP_SIM_FILE");
  if (pre_load == NULL || strlen(pre_load) == 0) {
    cuobjdumpSectionList = pruneSectionList(context);
    cuobjdumpSectionList = mergeSections();
  }
}

void cuda_runtime_api::cuobjdumpInit(const char *fn) {
  auto ctx_extract_code_func = [=]() { extract_code_using_cuobjdump(fn); };
  cuobjdumpInit_internal(ctx_extract_code_func);
}

void cuda_runtime_api::cuobjdumpInit() {
  auto ctx_extract_code_func = [=]() { extract_code_using_cuobjdump(); };
  cuobjdumpInit_internal(ctx_extract_code_func);
}

//! Either submit PTX for simulation or convert SASS to PTXPlus and submit it
void gpgpu_context::cuobjdumpParseBinary(unsigned int handle) {
  CUctx_st *context = GPGPUSim_Context(this);
  if (api->fatbin_registered[handle]) return;
  api->fatbin_registered[handle] = true;
  std::string fname = api->fatbinmap[handle];

  if (api->name_symtab.find(fname) != api->name_symtab.end()) {
    symbol_table *symtab = api->name_symtab[fname];
    context->add_binary(symtab, handle);
    return;
  }
  symbol_table *symtab = NULL;

#if (CUDART_VERSION >= 6000)
  // Build selected_files based on forced_max_capability and suffix rules
  std::vector<std::string> selected_files;
  unsigned forced_max_capability = context->get_device()
                                       ->get_gpgpu()
                                       ->get_config()
                                       .get_forced_max_capability();
  std::vector<std::string> version_files;
  if (!api->version_filename.empty()) {
    // pick selected_version: largest version <= forced_max_capability (or
    // largest available)
    unsigned selected_version = 0;
    if (forced_max_capability != 0) {
      for (auto rit = api->version_filename.rbegin();
           rit != api->version_filename.rend(); ++rit) {
        if (rit->first <= forced_max_capability) {
          selected_version = rit->first;
          break;
        }
      }
      if (selected_version == 0)
        selected_version = api->version_filename.rbegin()->first;
    } else {
      selected_version = api->version_filename.rbegin()->first;
    }

    version_files.assign(api->version_filename[selected_version].begin(),
                         api->version_filename[selected_version].end());
  }
  selected_files = drop_base_ptx_when_suffix_present(version_files);
  {
    std::set<std::string> kept(selected_files.begin(), selected_files.end());
    for (const auto &name : version_files) {
      if (!kept.count(name))
        printf("GPGPU-Sim PTX: Skipping %s (suffix version available)\n",
               name.c_str());
    }
  }

  // Parse the selected files (if any)
  const char *selected_ptx_override = getenv("GPGPUSIM_SELECTED_PTX_OVERRIDE");
  const bool use_selected_ptx_override =
      selected_ptx_override != NULL && strlen(selected_ptx_override) != 0;
  if (GPTRACE(PTX_IR)) {
    char cwd_buf[4096];
    [[maybe_unused]] const char *cwd =
        getcwd(cwd_buf, sizeof(cwd_buf)) ? cwd_buf : "<getcwd failed>";
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: selected-file path cwd=%s fname=%s handle=%u\n",
                 cwd, fname.c_str(), handle);
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: env GPGPUSIM_SELECTED_PTX_OVERRIDE=%s\n",
                 selected_ptx_override ? selected_ptx_override : "<unset>");
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: env PTX_SIM_USE_PTX_FILE=%s\n",
                 getenv("PTX_SIM_USE_PTX_FILE") ? getenv("PTX_SIM_USE_PTX_FILE")
                                                : "<unset>");
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: env PTX_SIM_KERNELFILE=%s\n",
                 getenv("PTX_SIM_KERNELFILE") ? getenv("PTX_SIM_KERNELFILE")
                                              : "<unset>");
    GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                 "PTX load: selected_files=%zu override_enabled=%d\n",
                 selected_files.size(), use_selected_ptx_override ? 1 : 0);
    for (size_t i = 0; i < selected_files.size(); ++i) {
      GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                   "PTX load: selected_files[%zu]=%s\n", i,
                   selected_files[i].c_str());
    }
  }

  for (auto &ptx_filename : selected_files) {
    const char *parse_filename =
        use_selected_ptx_override ? selected_ptx_override : ptx_filename.c_str();
    if (use_selected_ptx_override) {
      printf("GPGPU-Sim PTX: overriding selected PTX %s with %s\n",
             ptx_filename.c_str(), selected_ptx_override);
    }
    if (GPTRACE(PTX_IR)) {
      GPPRINTF_GPU(context->get_device()->get_gpgpu(), PTX_IR,
                   "PTX load: parse selected=%s parse_filename=%s\n",
                   ptx_filename.c_str(), parse_filename);
    }
    printf("GPGPU-Sim PTX: Parsing %s\n", parse_filename);
    symtab = gpgpu_ptx_sim_load_ptx_from_filename(parse_filename);
  }
  api->name_symtab[fname] = symtab;
  context->add_binary(symtab, handle);
  api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                           context->get_device()->get_gpgpu());
  api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                      context->get_device()->get_gpgpu());
  // Load PTXInfo only for the selected files (if any)
  for (auto &ptx_filename : selected_files) {
    // Extract full architecture string (e.g., "sm_120a" from "kernel.2.sm_120a.ptx")
    std::string arch_str = "";
    size_t sm_pos = ptx_filename.rfind("sm_");
    if (sm_pos != std::string::npos) {
      size_t dot_pos = ptx_filename.find('.', sm_pos);
      arch_str = ptx_filename.substr(sm_pos, dot_pos - sm_pos);
    }
    const char *ptxinfo_filename = use_selected_ptx_override
                                       ? selected_ptx_override
                                       : ptx_filename.c_str();
    if (GPTRACE(PTX_IR)) {
      GPPRINTF_GPU(
          context->get_device()->get_gpgpu(), PTX_IR,
          "PTX load: ptxinfo selected=%s ptxinfo_filename=%s arch=%s\n",
          ptx_filename.c_str(), ptxinfo_filename, arch_str.c_str());
    }
    printf("GPGPU-Sim PTX: Loading PTXInfo from %s\n", ptxinfo_filename);
    gpgpu_ptx_info_load_from_filename(ptxinfo_filename, arch_str.c_str());
  }
  return;
#endif

  unsigned max_capability = 0;
  for (std::list<cuobjdumpSection *>::iterator iter =
           api->cuobjdumpSectionList.begin();
       iter != api->cuobjdumpSectionList.end(); iter++) {
    unsigned capability = (*iter)->getArch();
    if (capability > max_capability) max_capability = capability;
  }
  if (max_capability > 20)
    printf("WARNING: No guarantee that PTX will be parsed for SM version %u\n",
           max_capability);
  if (max_capability == 0)
    max_capability = context->get_device()
                         ->get_gpgpu()
                         ->get_config()
                         .get_forced_max_capability();

  cuobjdumpPTXSection *ptx = NULL;
  const char *pre_load = getenv("CUOBJDUMP_SIM_FILE");
  if (pre_load == NULL || strlen(pre_load) == 0)
    ptx = api->findPTXSection(fname);
  char *ptxcode;
  const char *override_ptx_name = getenv("PTX_SIM_KERNELFILE");
  if (override_ptx_name == NULL or getenv("PTX_SIM_USE_PTX_FILE") == NULL or
      strlen(getenv("PTX_SIM_USE_PTX_FILE")) == 0) {
    ptxcode = readfile(ptx->getPTXfilename());
  } else {
    printf(
        "GPGPU-Sim PTX: overriding embedded ptx with '%s' "
        "(PTX_SIM_USE_PTX_FILE is set)\n",
        override_ptx_name);
    ptxcode = readfile(override_ptx_name);
  }
  if (context->get_device()->get_gpgpu()->get_config().convert_to_ptxplus()) {
    cuobjdumpELFSection *elfsection = api->findELFSection(ptx->getIdentifier());
    assert(elfsection != NULL);
    char *ptxplus_str = ptxinfo->gpgpu_ptx_sim_convert_ptx_and_sass_to_ptxplus(
        ptx->getPTXfilename(), elfsection->getELFfilename(),
        elfsection->getSASSfilename());
    symtab = gpgpu_ptx_sim_load_ptx_from_string(ptxplus_str, handle);
    printf("Adding %s with cubin handle %u\n", ptx->getPTXfilename().c_str(),
           handle);
    context->add_binary(symtab, handle);
    gpgpu_ptxinfo_load_from_string(ptxcode, handle, max_capability,
                                   context->no_of_ptx);
    delete[] ptxplus_str;
  } else {
    symtab = gpgpu_ptx_sim_load_ptx_from_string(ptxcode, handle);
    context->add_binary(symtab, handle);
    gpgpu_ptxinfo_load_from_string(ptxcode, handle, max_capability,
                                   context->no_of_ptx);
  }
  api->load_static_globals(symtab, STATIC_ALLOC_LIMIT,
                           context->get_device()->get_gpgpu());
  api->load_constants(symtab, STATIC_ALLOC_LIMIT,
                      context->get_device()->get_gpgpu());
  api->name_symtab[fname] = symtab;

  // TODO: Remove temporarily files as per configurations
}
}

extern "C" {

void **CUDARTAPI __cudaRegisterFatBinarySST(const char *fn) {
  return cudaRegisterFatBinaryInternal(fn, NULL, NULL);
}

void **CUDARTAPI __cudaRegisterFatBinary(void *fatCubin) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return cudaRegisterFatBinaryInternal(fatCubin);
}

void CUDARTAPI __cudaRegisterFatBinaryEnd(void **fatCubinHandle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
}

unsigned CUDARTAPI __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim,
                                               size_t sharedMem = 0,
                                               struct CUstream_st *stream = 0) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaConfigureCallInternal(gridDim, blockDim, sharedMem, stream);
  return 0;
}

cudaError_t CUDARTAPI __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim,
                                                 size_t *sharedMem,
                                                 void *stream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  gpgpu_context *ctx = GPGPU_Context();
  gpgpusim_ptx_assert(!ctx->api->g_cuda_launch_stack.empty(),
                      "empty launch stack");
  kernel_config &config = ctx->api->g_cuda_launch_stack.back();
  if (gridDim) {
    *gridDim = config.grid_dim();
  }
  if (blockDim) {
    *blockDim = config.block_dim();
  }
  if (sharedMem) {
    *sharedMem = config.shared_mem();
  }
  if (stream) {
    *reinterpret_cast<cudaStream_t *>(stream) = config.get_stream();
  }
  return g_last_cudaError = cudaSuccess;
}

void CUDARTAPI __cudaRegisterFunctionSST(unsigned fatCubinHandle,
                                         uint64_t hostFun,
                                         char deviceFun[512]) {
  cudaRegisterFunctionInternal((void **)(uintptr_t)fatCubinHandle,
                               (const char *)(uintptr_t)hostFun,
                               (char *)deviceFun, NULL, 0, NULL, NULL, NULL,
                               NULL);
}

void CUDARTAPI __cudaRegisterFunction(void **fatCubinHandle,
                                      const char *hostFun, char *deviceFun,
                                      const char *deviceName, int thread_limit,
                                      uint3 *tid, uint3 *bid, dim3 *bDim,
                                      dim3 *gDim) {
  cudaRegisterFunctionInternal(fatCubinHandle, hostFun, deviceFun, deviceName,
                               thread_limit, tid, bid, bDim, gDim);
}

cudaError_t CUDARTAPI __cudaGetKernel(cudaKernel_t *kernelPtr,
                                      const void *entryFuncAddr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *kernelPtr = reinterpret_cast<cudaKernel_t>(const_cast<void *>(entryFuncAddr));
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI __cudaLaunchKernel(cudaKernel_t kernel, dim3 gridDim,
                                         dim3 blockDim, void **args,
                                         size_t sharedMem,
                                         cudaStream_t stream) {
  return cudaLaunchKernelInternal(
      reinterpret_cast<const char *>(kernel), gridDim, blockDim,
      const_cast<const void **>(args), sharedMem, stream);
}

cudaError_t CUDARTAPI __cudaLaunchKernel_ptsz(cudaKernel_t kernel,
                                              dim3 gridDim, dim3 blockDim,
                                              void **args, size_t sharedMem,
                                              cudaStream_t stream) {
  return __cudaLaunchKernel(kernel, gridDim, blockDim, args, sharedMem, stream);
}

extern void __cudaRegisterVar(
    void **fatCubinHandle,
    char *hostVar,           // pointer to...something
    char *deviceAddress,     // name of variable
    const char *deviceName,  // name of variable (same as above)
    int ext, int size, int constant, int global) {
  cudaRegisterVarInternal(fatCubinHandle, hostVar, deviceAddress, deviceName,
                          ext, size, constant, global);
}

__host__ cudaError_t CUDARTAPI cudaConfigureCall(dim3 gridDim, dim3 blockDim,
                                                 size_t sharedMem,
                                                 cudaStream_t stream) {
  return cudaConfigureCallInternal(gridDim, blockDim, sharedMem, stream);
}

void __cudaUnregisterFatBinary(void **fatCubinHandle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
}

cudaError_t cudaDeviceReset(void) {
  // Should reset the simulated GPU
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void) {
  return cudaDeviceSynchronizeInternal();
}

void __cudaRegisterShared(void **fatCubinHandle, void **devicePtr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // we don't do anything here
  printf("GPGPU-Sim PTX: __cudaRegisterShared\n");
}

void CUDARTAPI __cudaRegisterSharedVar(void **fatCubinHandle, void **devicePtr,
                                       size_t size, size_t alignment,
                                       int storage) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // we don't do anything here
  printf("GPGPU-Sim PTX: __cudaRegisterSharedVar\n");
}

void __cudaRegisterTexture(
    void **fatCubinHandle, const struct textureReference *hostVar,
    const void **deviceAddress, const char *deviceName, int dim, int norm,
    int ext)  // passes in a newly created textureReference
{
  __cudaRegisterTextureInternal(fatCubinHandle, hostVar, deviceAddress,
                                deviceName, dim, norm, ext);
}

char __cudaInitModule(void **fatCubinHandle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

cudaError_t cudaGLRegisterBufferObject(GLuint bufferObj) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: Execution warning: ignoring call to \"%s\"\n",
         __my_func__);
  return g_last_cudaError = cudaSuccess;
}

cudaError_t cudaGLMapBufferObject(void **devPtr, GLuint bufferObj) {
  return cudaGLMapBufferObjectInternal(devPtr, bufferObj);
}

cudaError_t cudaGLUnmapBufferObject(GLuint bufferObj) {
  return cudaGLUnmapBufferObjectInternal(bufferObj);
}

cudaError_t cudaGLUnregisterBufferObject(GLuint bufferObj) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: Execution warning: ignoring call to \"%s\"\n",
         __my_func__);
  return g_last_cudaError = cudaSuccess;
}

#if (CUDART_VERSION >= 2010)

cudaError_t CUDARTAPI cudaHostAlloc(void **pHost, size_t bytes,
                                    unsigned int flags) {
  return cudaHostAllocInternal(pHost, bytes, flags);
}

cudaError_t CUDARTAPI cudaHostGetDevicePointer(void **pDevice, void *pHost,
                                               unsigned int flags) {
  return cudaHostGetDevicePointerInternal(pDevice, pHost, flags);
}

__host__ cudaError_t CUDARTAPI
cudaPointerGetAttributes(cudaPointerAttributes *attributes, const void *ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!attributes || !ptr) return g_last_cudaError = cudaErrorInvalidValue;
  memset(attributes, 0, sizeof(*attributes));
  if (managed_lookup(ptr, nullptr)) {
    attributes->type = cudaMemoryTypeManaged;
    attributes->device = 0;
    attributes->devicePointer = const_cast<void *>(ptr);
    attributes->hostPointer = const_cast<void *>(ptr);
    return g_last_cudaError = cudaSuccess;
  }
  bool is_device = false;
  {
    gpgpu_context *ctx = GPGPU_Context();
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    for (const auto &kv : ctx->api->g_mallocPtr_Size) {
      if (addr >= kv.first && addr < kv.first + kv.second) {
        is_device = true;
        break;
      }
    }
  }
  if (is_device) {
    attributes->type = cudaMemoryTypeDevice;
    attributes->device = 0;
    attributes->devicePointer = const_cast<void *>(ptr);
    attributes->hostPointer = nullptr;
    return g_last_cudaError = cudaSuccess;
  }
  attributes->type = cudaMemoryTypeUnregistered;
  attributes->device = 0;
  attributes->devicePointer = nullptr;
  attributes->hostPointer = const_cast<void *>(ptr);
  return g_last_cudaError = cudaSuccess;
}

namespace {
// Peer access between distinct simulated devices is not modelled:
// the simulator presents the configured device chain, and direct
// peer mappings between its members do not exist.  Queries therefore
// report "cannot access" for every valid distinct pair, and enabling
// peer access fails with cudaErrorPeerAccessUnsupported instead of
// silently pretending a mapping was created.
bool flash_valid_device(int device) {
  int count = 0;
  if (cudaGetDeviceCountInternal(&count) != cudaSuccess) return false;
  return device >= 0 && device < count;
}
std::set<int> &flash_valid_devices() {
  static std::set<int> devices;
  return devices;
}
}  // namespace

__host__ cudaError_t CUDARTAPI cudaDeviceCanAccessPeer(int *canAccessPeer,
                                                       int device,
                                                       int peerDevice) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (canAccessPeer == NULL) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  if (!flash_valid_device(device) || !flash_valid_device(peerDevice)) {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
  *canAccessPeer = 0;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceEnablePeerAccess(int peerDevice,
                                                          unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (flags != 0) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  if (!flash_valid_device(peerDevice)) {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
  int current = 0;
  cudaGetDeviceInternal(&current);
  if (peerDevice == current) {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
  return g_last_cudaError = cudaErrorPeerAccessUnsupported;
}

__host__ cudaError_t CUDARTAPI cudaDeviceDisablePeerAccess(int peerDevice) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!flash_valid_device(peerDevice)) {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
  int current = 0;
  cudaGetDeviceInternal(&current);
  if (peerDevice == current) {
    return g_last_cudaError = cudaErrorInvalidDevice;
  }
  // Peer access can never have been enabled (see above).
  return g_last_cudaError = cudaErrorPeerAccessNotEnabled;
}

cudaError_t CUDARTAPI cudaSetValidDevices(int *device_arr, int len) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (device_arr == NULL || len <= 0) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  for (int i = 0; i < len; i++) {
    if (!flash_valid_device(device_arr[i])) {
      return g_last_cudaError = cudaErrorInvalidDevice;
    }
  }
  flash_valid_devices().clear();
  for (int i = 0; i < len; i++) {
    flash_valid_devices().insert(device_arr[i]);
  }
  // If the active device is not in the valid set, the runtime picks
  // the first valid device; mirror that.
  int current = 0;
  cudaGetDeviceInternal(&current);
  if (flash_valid_devices().count(current) == 0) {
    return cudaSetDeviceInternal(device_arr[0]);
  }
  return g_last_cudaError = cudaSuccess;
}


cudaError_t CUDARTAPI cudaSetDeviceFlags(int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // This flag is implicitly always on (unless you are using the driver API). It
  // is safe for GPGPU-Sim to just ignore it.
  if (cudaDeviceMapHost == flags) {
    return g_last_cudaError = cudaSuccess;
  } else {
    cuda_not_implemented(__my_func__, __LINE__);
    return g_last_cudaError = cudaErrorUnknown;
  }
}

cudaError_t CUDARTAPI cudaFuncGetAttributes(struct cudaFuncAttributes *attr,
                                            const char *hostFun) {
  return cudaFuncGetAttributesInternal(attr, hostFun);
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t *event, int flags) {
  if (event == nullptr) return g_last_cudaError = cudaErrorInvalidValue;
  CUevent_st *e = nullptr;
  // Record the full flag set: IPC export requires interprocess +
  // disable-timing, which the old blocking-only boolean discarded.
  const IpcStatus status =
      create_tracked_event(static_cast<unsigned>(flags), &e);
  if (status != IpcStatus::kOk) {
#if CUDART_VERSION >= 3000
    *event = nullptr;
#endif
    return g_last_cudaError = ipc_runtime_error(status);
  }
#if CUDART_VERSION >= 3000
  *event = e;
#else
  *event = e->get_uid();
#endif
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaDriverGetVersion(int *driverVersion) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *driverVersion = CUDART_VERSION;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaRuntimeGetVersion(int *runtimeVersion) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *runtimeVersion = CUDART_VERSION;
  return g_last_cudaError = cudaSuccess;
}

#if CUDART_VERSION >= 3000
__host__ cudaError_t CUDARTAPI
cudaFuncSetCacheConfig(const char *func, enum cudaFuncCache cacheConfig) {
  return cudaFuncSetCacheConfigInternal(func, cacheConfig);
}

// Jin: hack for cdp
__host__ cudaError_t CUDARTAPI cudaDeviceSetLimit(enum cudaLimit limit,
                                                  size_t value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if ((int)limit < 0 || (int)limit >= 16)
    return g_last_cudaError = cudaErrorInvalidValue;
  if ((int)limit == 7 || (int)limit == 8)
    return g_last_cudaError = cudaErrorInvalidValue;
  if ((int)limit == 5 && value > 128)
    return g_last_cudaError = cudaErrorInvalidValue;
  runtime_limit_store()[(int)limit] = value;
  runtime_limit_set()[(int)limit] = true;
  return g_last_cudaError = cudaSuccess;
}

// #if CUDART_VERSION >= 9000
//__host__  cudaError_t cudaFuncSetAttribute ( const void* func, enum
//  cudaFuncAttribute attr, int value ) {

// ignore this Attribute for now, and the default is that carveout =
// cudaSharedmemCarveoutDefault;   //  (-1)
//	return g_last_cudaError = cudaSuccess;
//}

#endif

#endif

static bool max_dynamic_shared_memory_fits(
    CUctx_st *context, unsigned static_smem, unsigned requested_dynamic,
    unsigned *static_smem_out, unsigned *max_per_block_optin) {
  *static_smem_out = static_smem;
  *max_per_block_optin =
      context->get_device()->get_gpgpu()->shared_mem_per_block_optin();
  // The device limit includes static storage. Subtract only after checking
  // the static allocation to avoid overflow or unsigned underflow.
  return static_smem <= *max_per_block_optin &&
         requested_dynamic <= *max_per_block_optin - static_smem;
}

#if CUDART_VERSION >= 9000
/**
 * \brief Set attributes for a given function
 *
 * This function sets the attributes of a function specified via \p entry.
 * The parameter \p entry must be a pointer to a function that executes
 * on the device. The parameter specified by \p entry must be declared as a \p
 * __global__ function. The enumeration defined by \p attr is set to the value
 * defined by \p value If the specified function does not exist, then
 * ::cudaErrorInvalidDeviceFunction is returned. If the specified attribute
 * cannot be written, or if the value is incorrect, then ::cudaErrorInvalidValue
 * is returned.
 *
 * Valid values for \p attr are:
 * ::cuFuncAttrMaxDynamicSharedMem - Maximum size of dynamic shared memory per
 * block
 * ::cudaFuncAttributePreferredSharedMemoryCarveout - Preferred shared memory-L1
 * cache split ratio
 *
 * \param entry - Function to get attributes of
 * \param attr  - Attribute to set
 * \param value - Value to set
 *
 * \return
 * ::cudaSuccess,
 * ::cudaErrorInitializationError,
 * ::cudaErrorInvalidDeviceFunction,
 * ::cudaErrorInvalidValue
 * \notefnerr
 *
 * \ref ::cudaLaunchKernel(const T *func, dim3 gridDim, dim3 blockDim, void
 * **args, size_t sharedMem, cudaStream_t stream) "cudaLaunchKernel (C++ API)",
 * \ref ::cudaFuncSetCacheConfig(T*, enum cudaFuncCache) "cudaFuncSetCacheConfig
 * (C++ API)", \ref ::cudaFuncGetAttributes(struct cudaFuncAttributes*, const
 * void*) "cudaFuncGetAttributes (C API)",
 * ::cudaSetDoubleForDevice,
 * ::cudaSetDoubleForHost,
 * \ref ::cudaSetupArgument(T, size_t) "cudaSetupArgument (C++ API)"
 */
cudaError_t CUDARTAPI cudaFuncSetAttribute(const void *func,
                                           enum cudaFuncAttribute attr,
                                           int value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  const bool sass_functional =
      flash_gpgpu_sim::sass::runtime_functional_requested();
  function_info *entry =
      sass_functional ? NULL : context->get_kernel((const char *)func);
  std::string kernel_name;
  unsigned kernel_static_smem = 0;
  if (sass_functional) {
    if (!context->has_sass_function((const char *)func))
      return g_last_cudaError = cudaErrorInvalidDeviceFunction;
    kernel_name = context->get_sass_kernel_name((const char *)func);
    const unsigned fatbin_handle =
        context->get_sass_fatbin_handle((const char *)func);
    kernel_static_smem =
        flash_gpgpu_sim::sass::load_runtime_kernel_resources(
            flash_gpgpu_sim::sass::runtime_sassir_path(kernel_name,
                                                         fatbin_handle),
            kernel_name)
            .static_shared;
  } else {
    kernel_name = entry->get_name();
    const struct gpgpu_ptx_sim_info *kinfo = entry->get_kernel_info();
    kernel_static_smem = kinfo ? kinfo->smem : 0;
  }

  if (attr == cudaFuncAttributeMaxDynamicSharedMemorySize) {
    if (!sass_functional && !entry)
      return g_last_cudaError = cudaErrorInvalidDeviceFunction;
    if (value < 0) return g_last_cudaError = cudaErrorInvalidValue;
    unsigned static_smem;
    unsigned max_per_block_optin;
    if (!max_dynamic_shared_memory_fits(
            context, kernel_static_smem, (unsigned)value, &static_smem,
            &max_per_block_optin)) {
      printf("GPGPU-Sim PTX: cudaFuncSetAttribute "
             "MaxDynamicSharedMemorySize invalid for '%s': static=%u, "
             "dynamic=%u, max_per_block_optin=%u\n",
             kernel_name.c_str(), static_smem, (unsigned)value,
             max_per_block_optin);
      return g_last_cudaError = cudaErrorInvalidValue;
    }
    context->get_device()->get_gpgpu()->set_kernel_max_dynamic_smem(
        kernel_name, (unsigned)value, static_smem);
    printf("GPGPU-Sim PTX: cudaFuncSetAttribute "
           "MaxDynamicSharedMemorySize for '%s' = %u bytes\n",
           kernel_name.c_str(), (unsigned)value);
    return g_last_cudaError = cudaSuccess;
  }

  if (attr == cudaFuncAttributePreferredSharedMemoryCarveout) {
    if (!sass_functional && !entry)
      return g_last_cudaError = cudaErrorInvalidDeviceFunction;
    if (value != cudaSharedmemCarveoutDefault &&
        (value < 0 || value > 100)) {
      return g_last_cudaError = cudaErrorInvalidValue;
    }
    context->get_device()->get_gpgpu()->set_kernel_preferred_shared_carveout(
        kernel_name, value);
    printf("GPGPU-Sim PTX: cudaFuncSetAttribute "
           "PreferredSharedMemoryCarveout for '%s' = %d\n",
           kernel_name.c_str(), value);
    return g_last_cudaError = cudaSuccess;
  }

  if (!entry) {
    printf(
        "GPGPU-Sim PTX: cudaFuncSetAttribute: no kernel for %p (attr=%d "
        "value=%d); ignoring\n",
        func, (int)attr, value);
    return g_last_cudaError = cudaSuccess;
  }

  switch (attr) {
#if CUDART_VERSION >= 11040
    case cudaFuncAttributeRequiredClusterWidth: {
      dim3 d = entry->get_req_cluster_dim();
      d.x = (unsigned)value;
      if (d.y == 0) d.y = 1;
      if (d.z == 0) d.z = 1;
      entry->set_req_cluster_dim(d.x, d.y, d.z);
      break;
    }
    case cudaFuncAttributeRequiredClusterHeight: {
      dim3 d = entry->get_req_cluster_dim();
      if (d.x == 0) d.x = 1;
      d.y = (unsigned)value;
      if (d.z == 0) d.z = 1;
      entry->set_req_cluster_dim(d.x, d.y, d.z);
      break;
    }
    case cudaFuncAttributeRequiredClusterDepth: {
      dim3 d = entry->get_req_cluster_dim();
      if (d.x == 0) d.x = 1;
      if (d.y == 0) d.y = 1;
      d.z = (unsigned)value;
      entry->set_req_cluster_dim(d.x, d.y, d.z);
      break;
    }
    case cudaFuncAttributeClusterDimMustBeSet:
      entry->set_cluster_dim_must_be_set(value != 0);
      break;
    case cudaFuncAttributeNonPortableClusterSizeAllowed:
      entry->set_nonportable_cluster_size_allowed(value != 0);
      break;
    case cudaFuncAttributeClusterSchedulingPolicyPreference:
      if (value < 0 || value > 2)
        return g_last_cudaError = cudaErrorInvalidValue;
      entry->set_cluster_sched_policy(value);
      break;
#endif
    default:
      printf(
          "GPGPU-Sim PTX: Execution warning: ignoring call to \"%s ( "
          "func=%p, attr=%d, value=%d )\"\n",
          __my_func__, func, attr, value);
      break;
  }
  return g_last_cudaError = cudaSuccess;
}
#endif

cudaError_t CUDARTAPI cudaLibraryLoadData(
    cudaLibrary_t *library, const void *code, cudaJitOption *jitOptions,
    void **jitOptionsValues, unsigned int numJitOptions,
    cudaLibraryOption *libraryOptions, void **libraryOptionValues,
    unsigned int numLibraryOptions) {
  (void)code;
  (void)jitOptions;
  (void)jitOptionsValues;
  (void)numJitOptions;
  (void)libraryOptions;
  (void)libraryOptionValues;
  (void)numLibraryOptions;
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (library == NULL) return g_last_cudaError = cudaErrorInvalidValue;

  CUmodule module = NULL;
  CUresult result = load_module_from_cuda_library_ptx(&module, __my_func__);
  if (result != CUDA_SUCCESS) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }

  *library = (cudaLibrary_t)module;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryUnload(cudaLibrary_t library) {
  (void)library;
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaLibraryGetKernel(cudaKernel_t *pKernel,
                                           cudaLibrary_t library,
                                           const char *name) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (pKernel == NULL || library == NULL || name == NULL) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }

  CUfunction function = NULL;
  CUresult result = cuModuleGetFunction(&function, (CUmodule)library, name);
  if (result != CUDA_SUCCESS) return g_last_cudaError = cudaErrorInvalidValue;

  *pKernel = (cudaKernel_t)function;
  return g_last_cudaError = cudaSuccess;
}

cudaError_t CUDARTAPI cudaKernelSetAttributeForDevice(
    cudaKernel_t kernel, enum cudaFuncAttribute attr, int value, int device) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)device;
  return cudaFuncSetAttribute((const void *)kernel, attr, value);
}

extern "C" cudaError_t CUDARTAPI _cudaLibraryLoadData(
    cudaLibrary_t *library, const void *code, cudaJitOption *jitOptions,
    void **jitOptionsValues, unsigned int numJitOptions,
    cudaLibraryOption *libraryOptions, void **libraryOptionValues,
    unsigned int numLibraryOptions) {
  return cudaLibraryLoadData(library, code, jitOptions, jitOptionsValues,
                             numJitOptions, libraryOptions, libraryOptionValues,
                             numLibraryOptions);
}

extern "C" cudaError_t CUDARTAPI _cudaLibraryUnload(cudaLibrary_t library) {
  return cudaLibraryUnload(library);
}

extern "C" cudaError_t CUDARTAPI _cudaLibraryGetKernel(
    cudaKernel_t *pKernel, cudaLibrary_t library, const char *name) {
  return cudaLibraryGetKernel(pKernel, library, name);
}

extern "C" cudaError_t CUDARTAPI _cudaFuncSetAttribute(
    const void *func, enum cudaFuncAttribute attr, int value) {
  return cudaFuncSetAttribute(func, attr, value);
}

extern "C" cudaError_t CUDARTAPI _cudaKernelSetAttributeForDevice(
    cudaKernel_t kernel, enum cudaFuncAttribute attr, int value, int device) {
  return cudaKernelSetAttributeForDevice(kernel, attr, value, device);
}

extern "C" cudaError_t CUDARTAPI _cudaGetDevice(int *device) {
  return cudaGetDevice(device);
}

extern "C" cudaError_t CUDARTAPI _cudaGetDeviceCount(int *count) {
  return cudaGetDeviceCount(count);
}

extern "C" cudaError_t CUDARTAPI _cudaDeviceGetAttribute(
    int *value, enum cudaDeviceAttr attr, int device) {
  return cudaDeviceGetAttribute(value, attr, device);
}

extern "C" cudaError_t CUDARTAPI _cudaSetDevice(int device) {
  return cudaSetDevice(device);
}

cudaError_t CUDARTAPI cudaGLSetGLDevice(int device) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: Execution warning: ignoring call to \"%s\"\n",
         __my_func__);
  return g_last_cudaError = cudaErrorUnknown;
}

typedef void *HGPUNV;

cudaError_t CUDARTAPI cudaWGLGetDevice(int *device, HGPUNV hGpu) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
  return g_last_cudaError = cudaErrorUnknown;
}

void CUDARTAPI __cudaMutexOperation(int lock) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
}

void CUDARTAPI __cudaTextureFetch(const void *tex, void *index, int integer,
                                  void *val) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
}
}

namespace cuda_math {

void CUDARTAPI __cudaMutexOperation(int lock) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
}

void CUDARTAPI __cudaTextureFetch(const void *tex, void *index, int integer,
                                  void *val) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cuda_not_implemented(__my_func__, __LINE__);
}

int CUDARTAPI __cudaSynchronizeThreads(void **, void *) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // TODO This function should syncronize if we support Asyn kernel calls
  return g_last_cudaError = cudaSuccess;
}

}  // namespace cuda_math

////////

/// static functions

int cuda_runtime_api::load_static_globals(symbol_table *symtab,
                                          addr_t min_gaddr, gpgpu_t *gpu) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: loading globals with explicit initializers... \n");
  fflush(stdout);
  int ng_bytes = 0;
  symbol_table::iterator g = symtab->global_iterator_begin();

  for (; g != symtab->global_iterator_end(); g++) {
    symbol *global = *g;
    if (global->has_initializer()) {
      printf("GPGPU-Sim PTX:     initializing '%s' ... ",
             global->name().c_str());
      addr_t addr = global->get_address();
      const type_info *type = global->type();
      type_info_key ti = type->get_key();
      size_t size;
      int t;
      ti.type_decode(size, t);
      int nbytes = size / 8;
      int offset = 0;
      std::list<operand_info> init_list = global->get_initializer();
      for (std::list<operand_info>::iterator i = init_list.begin();
           i != init_list.end(); i++) {
        operand_info op = *i;
        ptx_reg_t value = op.get_literal_value();
        assert((addr + offset + nbytes) <
               min_gaddr);  // min_gaddr is start of "heap" for cudaMalloc
        gpu->get_global_memory()->write(addr + offset, nbytes, &value, NULL,
                                        NULL);  // assuming little endian here
        offset += nbytes;
        ng_bytes += nbytes;
      }
      printf(" wrote %u bytes\n", offset);
    }
  }
  printf("GPGPU-Sim PTX: finished loading globals (%u bytes total).\n",
         ng_bytes);
  fflush(stdout);
  return ng_bytes;
}

int cuda_runtime_api::load_constants(symbol_table *symtab, addr_t min_gaddr,
                                     gpgpu_t *gpu) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("GPGPU-Sim PTX: loading constants with explicit initializers... ");
  fflush(stdout);
  int nc_bytes = 0;
  symbol_table::iterator g = symtab->const_iterator_begin();

  for (; g != symtab->const_iterator_end(); g++) {
    symbol *constant = *g;
    if (constant->is_const() && constant->has_initializer()) {
      // get the constant element data size
      int basic_type;
      size_t num_bits;
      constant->type()->get_key().type_decode(num_bits, basic_type);

      std::list<operand_info> init_list = constant->get_initializer();
      int nbytes_written = 0;
      for (std::list<operand_info>::iterator i = init_list.begin();
           i != init_list.end(); i++) {
        operand_info op = *i;
        ptx_reg_t value = op.get_literal_value();
        int nbytes = num_bits / 8;
        switch (op.get_type()) {
          case int_t:
            assert(nbytes >= 1);
            break;
          case float_op_t:
            assert(nbytes == 4);
            break;
          case double_op_t:
            assert(nbytes >= 4);
            break;  // account for double DEMOTING
          default:
            abort();
        }
        unsigned addr = constant->get_address() + nbytes_written;
        assert(addr + nbytes < min_gaddr);

        gpu->get_global_memory()->write(
            addr, nbytes, &value, NULL,
            NULL);  // assume little endian (so u8 is the first byte in u32)
        nc_bytes += nbytes;
        nbytes_written += nbytes;
      }
    }
  }
  printf(" done.\n");
  fflush(stdout);
  return nc_bytes;
}

kernel_info_t *cuda_runtime_api::gpgpu_cuda_ptx_sim_init_grid(
    const char *hostFun, gpgpu_ptx_sim_arg_list_t args, struct dim3 gridDim,
    struct dim3 blockDim, CUctx_st *context, unsigned long long streamID) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  function_info *entry = context->get_kernel(hostFun);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  /*
  Passing a snapshot of the GPU's current texture mapping to the kernel's info
  as kernels should use texture bindings present at the time of their launch.
  */
  kernel_info_t *result =
      new kernel_info_t(gridDim, blockDim, entry, gpu->getNameArrayMapping(),
                        gpu->getNameInfoMapping(), streamID);
  if (entry == NULL) {
    printf(
        "GPGPU-Sim PTX: ERROR launching kernel -- no PTX implementation found "
        "for %p\n",
        hostFun);
    abort();
  }
  unsigned argcount = args.size();
  unsigned argn = 1;
  for (gpgpu_ptx_sim_arg_list_t::iterator a = args.begin(); a != args.end();
       a++) {
    entry->add_param_data(argcount - argn, &(*a));
    argn++;
  }

  entry->finalize(result->get_param_memory());
  gpgpu_ctx->func_sim->g_ptx_kernel_count++;
  fflush(stdout);

  if (g_debug_execution >= 4) {
    entry->ptx_jit_config(g_mallocPtr_Size, result->get_param_memory(),
                          (gpgpu_t *)context->get_device()->get_gpgpu(),
                          gridDim, blockDim);
  }

  return result;
}

/*******************************************************************************
 *                                                                              *
 *                                                                              *
 *                                                                              *
 *******************************************************************************/
//***extra api for pytorch***


// Driver helpers below are C++.
// ---- Driver-API state for contexts, VM, multicast, external memory and
// green contexts.  The simulator has one device; everything below models
// the documented driver semantics on top of it (see vm_memory.h for the
// address-space model).  Objects are intentionally leaked on destroy:
// other simulator structures may still hold pointers, and process lifetime
// bounds the leak.
#include <condition_variable>
#include <fcntl.h>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <vector>
#include "../src/cuda-sim/vm_memory.h"

struct CUgreenCtx_st {
  CUdevice device = 0;
  unsigned sm_count = 0;
  unsigned flags = 0;
  CUcontext context = nullptr;      // CUctx_st backing this green context
  CUstream default_stream = nullptr;
  bool destroyed = false;
};
struct CUdevResourceDesc_st {
  unsigned sm_count = 0;
};
struct CUextMemory_st {
  std::shared_ptr<flash_vm::Backing> backing;
  size_t size = 0;
  int fd = -1;  // owned dup of the imported fd, closed on destroy
  std::vector<std::pair<uint64_t, size_t>> buffers;  // mapped VA ranges
  bool destroyed = false;
};
struct CUextSemaphore_st {
  int fd = -1;             // owned dup; -1 for in-process semaphores
  uint64_t value = 0;      // timeline value (fence semantics)
  bool destroyed = false;
  std::mutex mutex;
  std::condition_variable cv;
};

namespace flash_drv {

constexpr size_t kGranularityMin = 64 * 1024;
constexpr size_t kGranularityRec = 2 * 1024 * 1024;

struct HandleEntry {
  std::shared_ptr<flash_vm::Backing> backing;        // cuMemCreate
  std::shared_ptr<flash_vm::MulticastState> mc;      // cuMulticastCreate
  CUmemAllocationProp prop{};
  size_t size = 0;
  unsigned refcount = 1;
  unsigned long long handle_types = 0;  // exportable types requested
};

struct CtxInfo {
  unsigned flags = 0;
  CUgreenCtx green = nullptr;
  bool primary = false;
  bool destroyed = false;
};
struct StreamInfo {
  unsigned flags = 0;
  int priority = 0;
  CUgreenCtx green = nullptr;
  bool destroyed = false;
};

struct State {
  std::mutex mutex;
  std::unordered_map<CUcontext, CtxInfo> contexts;
  std::unordered_map<CUstream, StreamInfo> streams;
  std::set<CUevent> events;
  std::unordered_map<uint64_t, size_t> allocations;  // cuMemAlloc ptr->size
  std::unordered_map<void *, size_t> host_allocations;
  std::unordered_map<uint64_t, std::shared_ptr<HandleEntry>> handles;
  uint64_t next_handle = 1;
  unsigned primary_refcount = 0;
  unsigned primary_flags = 0;
  bool initialized = false;
};
State &state() {
  static State s;
  return s;
}

inline CUctx_st *primary_context() {
  return GPGPUSim_Context(GPGPU_Context());
}
inline void ensure_init() {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!state().initialized) {
    state().initialized = true;
    state().contexts[primary_context()].primary = true;
  }
}
inline std::vector<CUcontext> &ctx_stack() {
  static thread_local std::vector<CUcontext> stack;
  return stack;
}
inline CUcontext current_context() {
  ensure_init();
  auto &s = ctx_stack();
  return s.empty() ? primary_context() : s.back();
}
inline bool valid_context(CUcontext ctx) {
  if (!ctx) return false;
  ensure_init();
  std::lock_guard<std::mutex> lock(state().mutex);
  auto it = state().contexts.find(ctx);
  if (it != state().contexts.end()) return !it->second.destroyed;
  return ctx == primary_context();
}
inline unsigned sm_count() {
  ensure_init();
  auto *dev = primary_context()->get_device();
  const cudaDeviceProp *prop = dev->get_prop();
  if (prop && prop->multiProcessorCount > 0)
    return (unsigned)prop->multiProcessorCount;
  return dev->num_shader();
}
inline CUresult check_vm(uint64_t va, size_t size, bool write) {
  int r = flash_vm::check_access(va, size, write);
  if (r == 0) return CUDA_SUCCESS;
  return CUDA_ERROR_INVALID_VALUE;
}
inline void push_op(stream_operation op) {
  GPGPU_Context()->the_gpgpusim->g_stream_manager->push(op);
}
inline CUresult memcpy_h2d(uint64_t dst, const void *src, size_t n,
                           CUstream stream, bool sync) {
  if (n && !src) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = check_vm(dst, n, true);
  if (r != CUDA_SUCCESS) return r;
  ensure_init();
  push_op(stream_operation(src, (size_t)dst, n, stream));
  if (sync) GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}
inline CUresult memcpy_d2h(void *dst, uint64_t src, size_t n, CUstream stream,
                           bool sync) {
  if (n && !dst) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = check_vm(src, n, false);
  if (r != CUDA_SUCCESS) return r;
  ensure_init();
  push_op(stream_operation((size_t)src, dst, n, stream));
  if (sync) GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}
inline CUresult memcpy_d2d(uint64_t dst, uint64_t src, size_t n,
                           CUstream stream, bool sync) {
  CUresult r = check_vm(src, n, false);
  if (r != CUDA_SUCCESS) return r;
  r = check_vm(dst, n, true);
  if (r != CUDA_SUCCESS) return r;
  ensure_init();
  push_op(stream_operation((size_t)src, (size_t)dst, n, stream));
  if (sync) GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}
inline CUresult memset_d(uint64_t dst, const void *pattern, size_t elem,
                         size_t count, CUstream stream, bool sync) {
  size_t n = elem * count;
  CUresult r = check_vm(dst, n, true);
  if (r != CUDA_SUCCESS) return r;
  ensure_init();
  // The stream op references host memory; keep the pattern buffer alive
  // until the copy has executed by synchronizing even for async calls
  // when the buffer is large, and leak small ones into a pool otherwise.
  static std::mutex pool_mutex;
  static std::vector<std::shared_ptr<std::vector<uint8_t>>> pool;
  auto buf = std::make_shared<std::vector<uint8_t>>(n);
  for (size_t i = 0; i < count; i++)
    std::memcpy(buf->data() + i * elem, pattern, elem);
  {
    std::lock_guard<std::mutex> lock(pool_mutex);
    pool.push_back(buf);
    if (pool.size() > 64) pool.erase(pool.begin(), pool.begin() + 32);
  }
  push_op(stream_operation(buf->data(), (size_t)dst, n, stream));
  if (sync) GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}
inline CUstream make_stream(unsigned flags, int priority, CUgreenCtx green) {
  ensure_init();
  CUstream s = new CUstream_st();
  register_stream(s);
  GPGPU_Context()->the_gpgpusim->g_stream_manager->add_stream(s);
  std::lock_guard<std::mutex> lock(state().mutex);
  state().streams[s] = StreamInfo{flags, priority, green, false};
  return s;
}
inline std::shared_ptr<HandleEntry> lookup_handle(uint64_t h) {
  std::lock_guard<std::mutex> lock(state().mutex);
  auto it = state().handles.find(h);
  return it == state().handles.end() ? nullptr : it->second;
}
inline uint64_t register_handle(std::shared_ptr<HandleEntry> e) {
  std::lock_guard<std::mutex> lock(state().mutex);
  uint64_t h = state().next_handle++;
  state().handles[h] = std::move(e);
  return h;
}
inline bool valid_location(const CUmemLocation &loc, bool allow_host) {
  switch (loc.type) {
    case CU_MEM_LOCATION_TYPE_DEVICE:
      return loc.id == 0;
    case CU_MEM_LOCATION_TYPE_HOST:
    case CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT:
      return allow_host;
    case CU_MEM_LOCATION_TYPE_HOST_NUMA:
      return allow_host && loc.id >= 0;
    default:
      return false;
  }
}

}  // namespace flash_drv


CUresult CUDAAPI cuGetErrorString(CUresult error, const char **pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
    case CUDA_SUCCESS: *pStr = "no error"; break;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "invalid argument"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "out of memory"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *pStr = "initialization error"; break;
    case CUDA_ERROR_INVALID_DEVICE: *pStr = "invalid device ordinal"; break;
    case CUDA_ERROR_INVALID_CONTEXT: *pStr = "invalid device context"; break;
    case CUDA_ERROR_INVALID_HANDLE: *pStr = "invalid resource handle"; break;
    case CUDA_ERROR_NOT_READY: *pStr = "resource not ready"; break;
    case CUDA_ERROR_ILLEGAL_ADDRESS: *pStr = "an illegal memory access was encountered"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *pStr = "operation not supported"; break;
    default: *pStr = "unknown error"; break;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetErrorName(CUresult error, const char **pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
    case CUDA_SUCCESS: *pStr = "CUDA_SUCCESS"; break;
    case CUDA_ERROR_INVALID_VALUE: *pStr = "CUDA_ERROR_INVALID_VALUE"; break;
    case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "CUDA_ERROR_OUT_OF_MEMORY"; break;
    case CUDA_ERROR_NOT_INITIALIZED: *pStr = "CUDA_ERROR_NOT_INITIALIZED"; break;
    case CUDA_ERROR_INVALID_DEVICE: *pStr = "CUDA_ERROR_INVALID_DEVICE"; break;
    case CUDA_ERROR_INVALID_CONTEXT: *pStr = "CUDA_ERROR_INVALID_CONTEXT"; break;
    case CUDA_ERROR_INVALID_HANDLE: *pStr = "CUDA_ERROR_INVALID_HANDLE"; break;
    case CUDA_ERROR_NOT_READY: *pStr = "CUDA_ERROR_NOT_READY"; break;
    case CUDA_ERROR_ILLEGAL_ADDRESS: *pStr = "CUDA_ERROR_ILLEGAL_ADDRESS"; break;
    case CUDA_ERROR_NOT_SUPPORTED: *pStr = "CUDA_ERROR_NOT_SUPPORTED"; break;
    default: *pStr = "CUDA_ERROR_UNKNOWN"; break;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuInit(unsigned int Flags) {
  if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  return CUDA_SUCCESS;
}


namespace {
// Driver CUtensorMapSwizzle numbering differs from the internal
// encoding for the atomicity sub-modes (driver 4/5/6, internal 5/6/7;
// internal 4 is 96B, which the driver API cannot encode).
bool map_driver_swizzle(CUtensorMapSwizzle swizzle, uint32_t &internal) {
  switch (swizzle) {
  case CU_TENSOR_MAP_SWIZZLE_NONE:
    internal = TMA_SWIZZLE_NONE;
    return true;
  case CU_TENSOR_MAP_SWIZZLE_32B:
    internal = TMA_SWIZZLE_32B;
    return true;
  case CU_TENSOR_MAP_SWIZZLE_64B:
    internal = TMA_SWIZZLE_64B;
    return true;
  case CU_TENSOR_MAP_SWIZZLE_128B:
    internal = TMA_SWIZZLE_128B;
    return true;
  case CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B:
    internal = TMA_SWIZZLE_128B_ATOM_32B;
    return true;
  case CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B:
    internal = TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B;
    return true;
  case CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B:
    internal = TMA_SWIZZLE_128B_ATOM_64B;
    return true;
  default:
    return false;
  }
}

bool map_driver_dtype(CUtensorMapDataType type, uint32_t &internal) {
  switch (type) {
  case CU_TENSOR_MAP_DATA_TYPE_UINT8:
    internal = TMA_DTYPE_U8;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_UINT16:
    internal = TMA_DTYPE_U16;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_UINT32:
    internal = TMA_DTYPE_U32;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_INT32:
    internal = TMA_DTYPE_S32;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_UINT64:
    internal = TMA_DTYPE_U64;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_INT64:
    internal = TMA_DTYPE_S64;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_FLOAT16:
    internal = TMA_DTYPE_F16;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_FLOAT32:
    internal = TMA_DTYPE_F32;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_FLOAT64:
    internal = TMA_DTYPE_F64;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_BFLOAT16:
    internal = TMA_DTYPE_BF16;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ:
    internal = TMA_DTYPE_F32_FTZ;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32:
    internal = TMA_DTYPE_TF32;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ:
    internal = TMA_DTYPE_TF32_FTZ;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B:
    internal = TMA_DTYPE_B4X16;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B:
    internal = TMA_DTYPE_B4X16_P64;
    return true;
  case CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B:
    internal = TMA_DTYPE_B6X16;
    return true;
  default:
    return false;
  }
}

// Shared encode-time validation through the same descriptor gate the
// transfer path uses, so an accepted descriptor is executable and a
// rejected one fails here with the precise reason on stderr.
CUresult validate_encoded_descriptor(const tensormap_descriptor_t &desc,
                                     flash_gpgpu_sim::tma_load_mode mode,
                                     const char *api) {
  const int32_t coords[5] = {0, 0, 0, 0, 0};
  const std::string error = flash_gpgpu_sim::tma_validate_descriptor(
      desc, mode, /*is_load=*/true, /*is_reduce=*/false, coords);
  if (!error.empty()) {
    printf("WARNING: %s: %s\n", api, error.c_str());
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}
} // namespace

// CUDA checkpoint driver APIs.  Argument blocks are taken as void* so the
// symbols exist regardless of toolkit version; their 64-byte layouts are
// validated word by word (see checkpoint_state.h).  Only the calling
// process can be checkpointed: device memory lives in this process's
// simulator structures, so checkpoint/restore are quiesce + state
// transitions and memory contents are preserved exactly.  Custom storage,
// GPU remapping, another process, and nonzero reserved words fail closed.
namespace {
constexpr CUresult kCheckpointNotSupported =
    static_cast<CUresult>(801);  // CUDA_ERROR_NOT_SUPPORTED

CUresult checkpoint_check_pid(int pid) {
  if (pid <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (pid != static_cast<int>(getpid())) return kCheckpointNotSupported;
  return CUDA_SUCCESS;
}

const uint64_t *checkpoint_words(const void *args) {
  return static_cast<const uint64_t *>(args);
}

CUresult checkpoint_apply(int pid,
                          flash_gpgpu_sim::checkpoint_transition transition) {
  CUresult result = checkpoint_check_pid(pid);
  if (result != CUDA_SUCCESS) return result;
  if (transition == flash_gpgpu_sim::checkpoint_transition::checkpoint) {
    // Quiesce submitted work before the state change; a failed sync leaves
    // the process locked, not checkpointed.
    if (g_checkpoint_state.state() !=
        flash_gpgpu_sim::checkpoint_state::locked) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    cudaError_t sync = cudaDeviceSynchronizeInternal();
    if (sync != cudaSuccess) return CUDA_ERROR_UNKNOWN;
  }
  if (!g_checkpoint_state.apply(transition)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}
}  // namespace

extern "C" CUresult CUDAAPI cuCheckpointProcessLock(int pid, void *args) {
  if (args != nullptr) {
    // timeoutMs (low word) is accepted; reserved0 and reserved1 must be 0.
    if ((checkpoint_words(args)[0] >> 32) != 0 ||
        !flash_gpgpu_sim::checkpoint_args_reserved_zero(args, 1, 8)) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  return checkpoint_apply(pid, flash_gpgpu_sim::checkpoint_transition::lock);
}

extern "C" CUresult CUDAAPI cuCheckpointProcessCheckpoint(int pid,
                                                          void *args) {
  if (args != nullptr) {
    if (checkpoint_words(args)[0] != 0) {
      return kCheckpointNotSupported;  // customStorageInfo_out
    }
    if (!flash_gpgpu_sim::checkpoint_args_reserved_zero(args, 1, 8)) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  return checkpoint_apply(
      pid, flash_gpgpu_sim::checkpoint_transition::checkpoint);
}

extern "C" CUresult CUDAAPI cuCheckpointProcessRestore(int pid, void *args) {
  if (args != nullptr) {
    const uint64_t *words = checkpoint_words(args);
    if (words[0] != 0 || (words[1] & 0xffffffffULL) != 0 ||
        words[2] != 0) {
      // GPU remapping (gpuPairs/gpuPairsCount) and custom storage.
      return kCheckpointNotSupported;
    }
    if ((words[1] >> 32) != 0 ||
        !flash_gpgpu_sim::checkpoint_args_reserved_zero(args, 3, 8)) {
      return CUDA_ERROR_INVALID_VALUE;
    }
  }
  return checkpoint_apply(pid,
                          flash_gpgpu_sim::checkpoint_transition::restore);
}

extern "C" CUresult CUDAAPI cuCheckpointProcessUnlock(int pid, void *args) {
  if (!flash_gpgpu_sim::checkpoint_args_reserved_zero(args, 0, 8)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return checkpoint_apply(pid,
                          flash_gpgpu_sim::checkpoint_transition::unlock);
}

extern "C" CUresult CUDAAPI cuCheckpointProcessGetState(int pid,
                                                        int *state) {
  if (state == nullptr) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = checkpoint_check_pid(pid);
  if (result != CUDA_SUCCESS) return result;
  *state = static_cast<int>(g_checkpoint_state.state());
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuCheckpointProcessGetRestoreThreadId(int pid,
                                                                  int *tid) {
  if (tid == nullptr) return CUDA_ERROR_INVALID_VALUE;
  CUresult result = checkpoint_check_pid(pid);
  if (result != CUDA_SUCCESS) return result;
  *tid = static_cast<int>(syscall(SYS_gettid));
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuCheckpointOperationComplete(void *handle) {
  (void)handle;
  // Custom-storage operations are never issued (see above), so there is
  // never a valid handle to complete.
  return kCheckpointNotSupported;
}

extern "C" CUresult CUDAAPI cuTensorMapEncodeTiled(
    CUtensorMap *tensorMap, CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank, void *globalAddress,
    const cuuint64_t *globalDim, const cuuint64_t *globalStrides,
    const cuuint32_t *boxDim, const cuuint32_t *elementStrides,
    CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {

  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  // Validation follows the CUDA driver API contract for
  // cuTensorMapEncodeTiled.  Enum arguments are range-checked as
  // unsigned so negative values cannot slip past the upper bounds.
  if (!tensorMap || !globalAddress || !globalDim || !globalStrides ||
      !boxDim || !elementStrides)
    return CUDA_ERROR_INVALID_VALUE;
  if (reinterpret_cast<uint64_t>(tensorMap) % 64 != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (tensorRank < 1 || tensorRank > 5)
    return CUDA_ERROR_INVALID_VALUE;
  if (static_cast<unsigned>(interleave) > CU_TENSOR_MAP_INTERLEAVE_32B ||
      static_cast<unsigned>(swizzle) >
          CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B ||
      static_cast<unsigned>(l2Promotion) >
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B ||
      static_cast<unsigned>(oobFill) >
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA)
    return CUDA_ERROR_INVALID_VALUE;
  if (interleave != CU_TENSOR_MAP_INTERLEAVE_NONE && tensorRank < 3)
    return CUDA_ERROR_INVALID_VALUE;
  if (interleave == CU_TENSOR_MAP_INTERLEAVE_32B &&
      swizzle != CU_TENSOR_MAP_SWIZZLE_32B)
    return CUDA_ERROR_INVALID_VALUE;

  // 32-byte interleave tightens address and stride alignment to 32.
  const uint64_t alignment =
      interleave == CU_TENSOR_MAP_INTERLEAVE_32B ? 32 : 16;
  if (reinterpret_cast<uint64_t>(globalAddress) % alignment != 0)
    return CUDA_ERROR_INVALID_VALUE;

  for (cuuint32_t i = 0; i < tensorRank; i++) {
    // The internal descriptor stores dimensions in 32 bits; a global
    // dimension of exactly 2^32 (legal in the opaque hardware encoding)
    // cannot be represented and is rejected rather than truncated.
    if (globalDim[i] == 0 || globalDim[i] > 0xffffffffull)
      return CUDA_ERROR_INVALID_VALUE;
    if (boxDim[i] == 0 || boxDim[i] > 256)
      return CUDA_ERROR_INVALID_VALUE;
    if (elementStrides[i] == 0 || elementStrides[i] > 8)
      return CUDA_ERROR_INVALID_VALUE;
  }
  for (cuuint32_t i = 0; i < tensorRank - 1; i++) {
    if (globalStrides[i] % alignment != 0)
      return CUDA_ERROR_INVALID_VALUE;
    if (globalStrides[i] >= (1ULL << 40))
      return CUDA_ERROR_INVALID_VALUE;
  }

  uint32_t internal_swizzle = 0;
  if (!map_driver_swizzle(swizzle, internal_swizzle))
    return CUDA_ERROR_INVALID_VALUE;

  tensormap_descriptor_t desc;
  memset(&desc, 0, sizeof(desc));

  desc.fields.globalAddress = reinterpret_cast<uint64_t>(globalAddress);
  desc.fields.tensorRank = tensorRank - 1;  // API: 1-based -> internal: 0-based
  uint32_t internal_dtype = 0;
  if (!map_driver_dtype(tensorDataType, internal_dtype)) {
    printf("WARNING: cuTensorMapEncodeTiled: unsupported tensorDataType %d\n",
           (int)tensorDataType);
    return CUDA_ERROR_INVALID_VALUE;
  }
  desc.fields.tensorDataType = internal_dtype;

  for (cuuint32_t i = 0; i < tensorRank; i++) {
    desc.fields.globalDim[i] = static_cast<uint32_t>(globalDim[i]);
    desc.fields.boxDim[i] = boxDim[i];
    // elementStrides[0] is ignored without an interleaved layout.
    desc.fields.elementStrides[i] =
        i == 0 && interleave == CU_TENSOR_MAP_INTERLEAVE_NONE
            ? 1
            : elementStrides[i];
  }
  for (cuuint32_t i = 0; i + 1 < tensorRank; i++) {
    desc.fields.globalStrides[i] = globalStrides[i];
  }

  desc.fields.interleave = static_cast<uint32_t>(interleave);
  desc.fields.swizzle = internal_swizzle;
  desc.fields.oobFill = static_cast<uint32_t>(oobFill);

  const CUresult valid = validate_encoded_descriptor(
      desc, flash_gpgpu_sim::tma_load_mode::kTile, "cuTensorMapEncodeTiled");
  if (valid != CUDA_SUCCESS)
    return valid;

  memcpy(tensorMap, &desc, sizeof(desc));
  return CUDA_SUCCESS;
}

namespace {

// Shared im2col descriptor construction for cuTensorMapEncodeIm2col and
// cuTensorMapEncodeIm2colWide.  lower/upper hold the pixel-box corners per
// spatial dimension index (1=W, 2=H, 3=D); dimensions beyond the rank are
// ignored.  The internal descriptor layout is documented in tensormap.h.
CUresult encode_im2col_descriptor(
    CUtensorMap *tensorMap, CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank, void *globalAddress, const cuuint64_t *globalDim,
    const cuuint64_t *globalStrides, const int32_t lower[4],
    const int32_t upper[4], cuuint32_t channelsPerPixel,
    cuuint32_t pixelsPerColumn, const cuuint32_t *elementStrides,
    CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill,
    const char *api) {
  if (!tensorMap || !globalAddress || !globalDim || !globalStrides ||
      !elementStrides)
    return CUDA_ERROR_INVALID_VALUE;
  if (tensorRank < 3 || tensorRank > 5)
    return CUDA_ERROR_INVALID_VALUE;
  if (reinterpret_cast<uint64_t>(globalAddress) % 16 != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (channelsPerPixel == 0 || channelsPerPixel > 256)
    return CUDA_ERROR_INVALID_VALUE;
  if (pixelsPerColumn == 0 || pixelsPerColumn > 1024)
    return CUDA_ERROR_INVALID_VALUE;
  // Enum arguments are range-checked as unsigned so negative values
  // cannot slip past the upper bounds.  Im2col swizzle stops at the
  // 128B/32B-atomicity sub-mode (driver contract).
  if (static_cast<unsigned>(swizzle) >
          CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B ||
      static_cast<unsigned>(interleave) > CU_TENSOR_MAP_INTERLEAVE_32B ||
      static_cast<unsigned>(l2Promotion) >
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B ||
      static_cast<unsigned>(oobFill) >
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA)
    return CUDA_ERROR_INVALID_VALUE;
  uint32_t internal_swizzle = 0;
  if (!map_driver_swizzle(swizzle, internal_swizzle))
    return CUDA_ERROR_INVALID_VALUE;

  // Corner offset ranges narrow with rank (driver API contract).
  const int32_t corner_limit =
      tensorRank == 3 ? 32768 : (tensorRank == 4 ? 128 : 16);
  for (cuuint32_t i = 0; i < tensorRank; i++) {
    if (globalDim[i] == 0 || globalDim[i] > 0xffffffffull)
      return CUDA_ERROR_INVALID_VALUE;
    if (elementStrides[i] == 0 || elementStrides[i] > 8)
      return CUDA_ERROR_INVALID_VALUE;
  }
  for (cuuint32_t i = 0; i < tensorRank - 1; i++) {
    if (globalStrides[i] % 16 != 0 || globalStrides[i] >= (1ULL << 40))
      return CUDA_ERROR_INVALID_VALUE;
  }
  for (cuuint32_t d = 1; d + 1 < tensorRank; d++) {
    if (lower[d] < -corner_limit || lower[d] >= corner_limit ||
        upper[d] < -corner_limit || upper[d] >= corner_limit)
      return CUDA_ERROR_INVALID_VALUE;
    // The bounding box must have non-zero extent in every spatial dim.
    if (static_cast<int64_t>(globalDim[d]) + upper[d] - lower[d] <= 0)
      return CUDA_ERROR_INVALID_VALUE;
  }

  tensormap_descriptor_t desc;
  memset(&desc, 0, sizeof(desc));
  desc.fields.globalAddress = reinterpret_cast<uint64_t>(globalAddress);
  desc.fields.tensorRank = tensorRank - 1;

  uint32_t internal_dtype = 0;
  if (!map_driver_dtype(tensorDataType, internal_dtype)) {
    printf("WARNING: %s: unsupported tensorDataType %d\n", api,
           (int)tensorDataType);
    return CUDA_ERROR_INVALID_VALUE;
  }
  desc.fields.tensorDataType = internal_dtype;

  for (cuuint32_t i = 0; i < tensorRank; i++) {
    desc.fields.globalDim[i] = static_cast<uint32_t>(globalDim[i]);
    desc.fields.elementStrides[i] = elementStrides[i];
  }
  for (cuuint32_t i = 0; i < tensorRank - 1; i++)
    desc.fields.globalStrides[i] = globalStrides[i];

  desc.fields.boxDim[0] = channelsPerPixel;
  desc.fields.boxDim[1] = pixelsPerColumn;
  for (cuuint32_t d = 1; d + 1 < tensorRank; d++)
    desc.fields.boxDim[d + 1] =
        tensormap_descriptor_t::pack_im2col_corners(lower[d], upper[d]);

  desc.fields.interleave = static_cast<uint32_t>(interleave);
  desc.fields.swizzle = internal_swizzle;
  desc.fields.oobFill = static_cast<uint32_t>(oobFill);

  // Same descriptor gate the transfer path uses (im2col mode; the wide
  // modes share this encoding and are gated again at transfer time).
  const CUresult valid = validate_encoded_descriptor(
      desc, flash_gpgpu_sim::tma_load_mode::kIm2col, api);
  if (valid != CUDA_SUCCESS)
    return valid;

  memcpy(tensorMap, &desc, sizeof(desc));
  return CUDA_SUCCESS;
}

} // namespace

extern "C" CUresult CUDAAPI cuTensorMapEncodeIm2col(
    CUtensorMap *tensorMap, CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank, void *globalAddress, const cuuint64_t *globalDim,
    const cuuint64_t *globalStrides, const int *pixelBoxLowerCorner,
    const int *pixelBoxUpperCorner, cuuint32_t channelsPerPixel,
    cuuint32_t pixelsPerColumn, const cuuint32_t *elementStrides,
    CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pixelBoxLowerCorner || !pixelBoxUpperCorner)
    return CUDA_ERROR_INVALID_VALUE;
  if (tensorRank < 3 || tensorRank > 5)
    return CUDA_ERROR_INVALID_VALUE;
  // Corner arrays are ordered {D, H, W} truncated to the rank: rank 3
  // carries {W}, rank 4 {H, W}, rank 5 {D, H, W}.  Spatial dimension
  // d (1=W, 2=H, 3=D) sits at array index tensorRank-d-2.
  int32_t lower[4] = {0, 0, 0, 0};
  int32_t upper[4] = {0, 0, 0, 0};
  for (cuuint32_t d = 1; d + 1 < tensorRank; d++) {
    lower[d] = pixelBoxLowerCorner[tensorRank - d - 2];
    upper[d] = pixelBoxUpperCorner[tensorRank - d - 2];
  }
  return encode_im2col_descriptor(
      tensorMap, tensorDataType, tensorRank, globalAddress, globalDim,
      globalStrides, lower, upper, channelsPerPixel, pixelsPerColumn,
      elementStrides, interleave, swizzle, l2Promotion, oobFill,
      "cuTensorMapEncodeIm2col");
}

extern "C" CUresult CUDAAPI cuTensorMapEncodeIm2colWide(
    CUtensorMap *tensorMap, CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank, void *globalAddress, const cuuint64_t *globalDim,
    const cuuint64_t *globalStrides, int pixelBoxLowerCornerWidth,
    int pixelBoxUpperCornerWidth, cuuint32_t channelsPerPixel,
    cuuint32_t pixelsPerColumn, const cuuint32_t *elementStrides,
    CUtensorMapInterleave interleave, CUtensorMapIm2ColWideMode mode,
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (mode != CU_TENSOR_MAP_IM2COL_WIDE_MODE_W &&
      mode != CU_TENSOR_MAP_IM2COL_WIDE_MODE_W128)
    return CUDA_ERROR_INVALID_VALUE;
  // Wide descriptors traverse W only; H/D corners are zero.  The wide
  // mode itself is selected by the instruction (.im2col::w vs
  // .im2col::w::128), so the descriptor encoding is shared.
  int32_t lower[4] = {0, pixelBoxLowerCornerWidth, 0, 0};
  int32_t upper[4] = {0, pixelBoxUpperCornerWidth, 0, 0};
  return encode_im2col_descriptor(
      tensorMap, tensorDataType, tensorRank, globalAddress, globalDim,
      globalStrides, lower, upper, channelsPerPixel, pixelsPerColumn,
      elementStrides, interleave, swizzle, l2Promotion, oobFill,
      "cuTensorMapEncodeIm2colWide");
}

CUresult CUDAAPI cuDriverGetVersion(int *driverVersion) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaError_t e = cudaDriverGetVersion(driverVersion);
  assert(e == cudaSuccess);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGet(CUdevice *device, int ordinal) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  if (ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  *device = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetCount(int *count) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaError_t e = cudaGetDeviceCount(count);
  assert(e == cudaSuccess);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetName(char *name, int len, CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  const struct cudaDeviceProp *prop =
      GPGPU_Context()->GPGPUSim_Init()->get_prop();
  snprintf(name, len, "%s", prop->name);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuDeviceTotalMem(size_t *bytes, CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  *bytes = GPGPU_Context()->GPGPUSim_Init()->get_prop()->totalGlobalMem;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */
#if (CUDART_VERSION > 5000)
CUresult CUDAAPI cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib,
                                      CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  switch ((int)attrib) {
    case 102:  // VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
    case 103:  // HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED
    case 132:  // MULTICAST_SUPPORTED
      *pi = 1;
      return CUDA_SUCCESS;
    case 104: case 105:  // Win32 handle types
    case 107:            // GENERIC_COMPRESSION_SUPPORTED
    case 110:            // GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED
    case 128:            // HANDLE_TYPE_FABRIC_SUPPORTED
      *pi = 0;
      return CUDA_SUCCESS;
    case 119:  // MEMPOOL_SUPPORTED_HANDLE_TYPES (posix fd)
      *pi = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
      return CUDA_SUCCESS;
    case 126:  // MEM_SYNC_DOMAIN_COUNT
      *pi = 1;
      return CUDA_SUCCESS;
    default:
      break;
  }
  cudaError_t e = cudaDeviceGetAttribute(pi, (cudaDeviceAttr)attrib, dev);
  return e == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
#endif
namespace {
// State for driver-API queries that have no simulator config knob: limits
// set through cuCtxSetLimit/cudaDeviceSetLimit, context cache/shared-memory
// preferences, per-function cache/shared-memory preferences, profiler
// start/stop, and unloaded module handles.  Values are stored and read back
// exactly; they do not change the timing model.
struct DriverApiState {
  size_t limits[16];
  bool limit_set[16] = {};
  CUfunc_cache cache_config = CU_FUNC_CACHE_PREFER_NONE;
  CUsharedconfig shared_mem_config = CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE;
  std::map<CUfunction, CUfunc_cache> func_cache;
  std::map<CUfunction, CUsharedconfig> func_shared;
  std::map<CUfunction, int> func_block_shape[3];
  std::map<CUfunction, unsigned int> func_shared_size;
  bool profiler_running = false;
  std::set<unsigned> unloaded_modules;
  DriverApiState() {
    for (size_t &v : limits) v = 0;
    limits[1] = 1024 * 1024;  // printf FIFO default
    limits[5] = 128;          // max L2 fetch granularity default
  }
};
DriverApiState &driver_api_state() {
  static DriverApiState state;
  return state;
}
const struct cudaDeviceProp *driver_device_prop() {
  return GPGPU_Context()->GPGPUSim_Init()->get_prop();
}
bool driver_valid_device(CUdevice dev) { return dev == 0; }
}  // namespace

CUresult CUDAAPI cuDeviceGetProperties(CUdevprop *prop, CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
  const struct cudaDeviceProp *p = driver_device_prop();
  prop->maxThreadsPerBlock = p->maxThreadsPerBlock;
  for (int i = 0; i < 3; i++) {
    prop->maxThreadsDim[i] = p->maxThreadsDim[i];
    prop->maxGridSize[i] = p->maxGridSize[i];
  }
  prop->sharedMemPerBlock = (int)p->sharedMemPerBlock;
  prop->totalConstantMemory = (int)p->totalConstMem;
  prop->SIMDWidth = p->warpSize;
  prop->memPitch = (int)p->memPitch;
  prop->regsPerBlock = p->regsPerBlock;
#if (CUDART_VERSION < 13000)
  prop->clockRate = p->clockRate;
#endif
  prop->textureAlign = (int)p->textureAlignment;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceComputeCapability(int *major, int *minor,
                                           CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!major || !minor) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
  const struct cudaDeviceProp *p = driver_device_prop();
  *major = p->major;
  *minor = p->minor;
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 7000

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().primary_refcount++;
  *pctx = flash_drv::primary_context();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRelease(CUdevice dev) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  if (flash_drv::state().primary_refcount > 0)
    flash_drv::state().primary_refcount--;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().primary_flags = flags;
  flash_drv::state().contexts[flash_drv::primary_context()].flags = flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags,
                                            int *active) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  if (flags) *flags = flash_drv::state().primary_flags;
  if (active) *active = flash_drv::state().primary_refcount > 0 ? 1 : 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxReset(CUdevice dev) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  GPGPU_Context()->synchronize();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().primary_refcount = 0;
  return CUDA_SUCCESS;
}

// Versioned entry points the CUDA headers redirect to.
extern "C" CUresult CUDAAPI cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
  return cuDevicePrimaryCtxRelease(dev);
}
extern "C" CUresult CUDAAPI cuDevicePrimaryCtxReset_v2(CUdevice dev) {
  return cuDevicePrimaryCtxReset(dev);
}
extern "C" CUresult CUDAAPI cuDevicePrimaryCtxSetFlags_v2(CUdevice dev,
                                                          unsigned int flags) {
  return cuDevicePrimaryCtxSetFlags(dev, flags);
}

#endif /* CUDART_VERSION >= 7000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuCtxCreate(CUcontext *pctx, unsigned int flags,
                             CUdevice dev) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  flash_drv::ensure_init();
  CUcontext ctx = new CUctx_st(flash_drv::primary_context()->get_device());
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().contexts[ctx].flags = flags;
  }
  flash_drv::ctx_stack().push_back(ctx);
  *pctx = ctx;
  return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI cuCtxCreate_v3(CUcontext *pctx, void *paramsArray,
                                           int numParams, unsigned int flags,
                                           CUdevice dev) {
  (void)paramsArray;
  (void)numParams;
  return cuCtxCreate(pctx, flags, dev);
}

extern "C" CUresult CUDAAPI cuCtxCreate_v4(CUcontext *pctx,
                                           void *ctxCreateParams,
                                           unsigned int flags, CUdevice dev) {
  (void)ctxCreateParams;
  return cuCtxCreate(pctx, flags, dev);
}
#endif /* CUDART_VERSION >= 3020 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuCtxDestroy(CUcontext ctx) {
  if (!flash_drv::valid_context(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
  if (ctx == flash_drv::primary_context())
    return CUDA_ERROR_INVALID_CONTEXT;  // primary ctx: use Release/Reset
  auto &stack = flash_drv::ctx_stack();
  stack.erase(std::remove(stack.begin(), stack.end(), ctx), stack.end());
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().contexts.find(ctx);
  if (it != flash_drv::state().contexts.end()) it->second.destroyed = true;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuCtxPushCurrent(CUcontext ctx) {
  if (!flash_drv::valid_context(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
  flash_drv::ctx_stack().push_back(ctx);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxPopCurrent(CUcontext *pctx) {
  auto &stack = flash_drv::ctx_stack();
  if (stack.empty()) return CUDA_ERROR_INVALID_CONTEXT;
  if (pctx) *pctx = stack.back();
  stack.pop_back();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCurrent(CUcontext ctx) {
  auto &stack = flash_drv::ctx_stack();
  if (!ctx) { stack.clear(); return CUDA_SUCCESS; }
  if (!flash_drv::valid_context(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
  stack.assign(1, ctx);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetCurrent(CUcontext *pctx) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  auto &stack = flash_drv::ctx_stack();
  *pctx = stack.empty() ? nullptr : stack.back();
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

CUresult CUDAAPI cuCtxGetDevice(CUdevice *device) {
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  *device = 0;
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 7000
CUresult CUDAAPI cuCtxGetFlags(unsigned int *flags) {
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  CUcontext ctx = flash_drv::current_context();
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().contexts.find(ctx);
  *flags = it == flash_drv::state().contexts.end() ? 0 : it->second.flags;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 7000 */

CUresult CUDAAPI cuCtxSynchronize(void) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // The driver API has the same device-wide synchronization semantics as the
  // runtime API here.  Generated Triton launchers use cuLaunchKernel followed
  // by cuCtxSynchronize, so returning immediately can let the host tear down
  // a still-running timing simulation.
  GPGPU_Context()->synchronize();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetLimit(CUlimit limit, size_t value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if ((int)limit < 0 || (int)limit >= 16) return CUDA_ERROR_INVALID_VALUE;
  // Query-only limits (shared-memory size / CIG state) cannot be set.
  if ((int)limit == 7 || (int)limit == 8) return CUDA_ERROR_INVALID_VALUE;
  if ((int)limit == 5 && value > 128) return CUDA_ERROR_INVALID_VALUE;
  driver_api_state().limits[(int)limit] = value;
  driver_api_state().limit_set[(int)limit] = true;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetLimit(size_t *pvalue, CUlimit limit) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pvalue) return CUDA_ERROR_INVALID_VALUE;
  if ((int)limit < 0 || (int)limit >= 16) return CUDA_ERROR_INVALID_VALUE;
  DriverApiState &st = driver_api_state();
  if (st.limit_set[(int)limit]) {
    *pvalue = st.limits[(int)limit];
    return CUDA_SUCCESS;
  }
  switch ((int)limit) {
    case 0:  // stack size
    case 2:  // malloc heap size
    case 3:  // dev runtime sync depth
    case 4: {  // dev runtime pending launch count
      cudaError_t e = cudaDeviceGetLimitInternal(pvalue, (cudaLimit)limit);
      return e == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
    }
    case 7:  // shared memory size available to kernels
      *pvalue = driver_device_prop()->sharedMemPerBlock;
      return CUDA_SUCCESS;
    case 8:  // CIG enabled
    case 9:  // CIG shared-memory fallback enabled
      *pvalue = 0;
      return CUDA_SUCCESS;
    case 6:  // persisting L2 cache size: none reserved by default
      *pvalue = 0;
      return CUDA_SUCCESS;
    default:
      *pvalue = st.limits[(int)limit];
      return CUDA_SUCCESS;
  }
}

CUresult CUDAAPI cuCtxGetCacheConfig(CUfunc_cache *pconfig) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pconfig) return CUDA_ERROR_INVALID_VALUE;
  *pconfig = driver_api_state().cache_config;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetCacheConfig(CUfunc_cache config) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if ((int)config < 0 || (int)config > 3) return CUDA_ERROR_INVALID_VALUE;
  driver_api_state().cache_config = config;
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 4020
CUresult CUDAAPI cuCtxGetSharedMemConfig(CUsharedconfig *pConfig) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pConfig) return CUDA_ERROR_INVALID_VALUE;
  *pConfig = driver_api_state().shared_mem_config;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxSetSharedMemConfig(CUsharedconfig config) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if ((int)config < 0 || (int)config > 2) return CUDA_ERROR_INVALID_VALUE;
  driver_api_state().shared_mem_config = config;
  return CUDA_SUCCESS;
}
#endif

CUresult CUDAAPI cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) {
  if (!version) return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_context(ctx)) return CUDA_ERROR_INVALID_CONTEXT;
  *version = 12080;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetStreamPriorityRange(int *leastPriority,
                                            int *greatestPriority) {
  if (leastPriority) *leastPriority = 0;
  if (greatestPriority) *greatestPriority = -1;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxAttach(CUcontext *pctx, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)flags;
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  // Deprecated attach: increments the primary context reference count and
  // returns it; the simulator has the one primary context.
  *pctx = (CUcontext)GPGPUSim_Context(GPGPU_Context());
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxDetach(CUcontext ctx) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!ctx) return CUDA_ERROR_INVALID_CONTEXT;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleLoad(CUmodule *module, const char *fname) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("cuModuleLoad: fname=%s\n", fname);

  // Get the current context
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) {
    printf("ERROR: No active GPGPU context\n");
    return CUDA_ERROR_INVALID_HANDLE;
  }

  CUctx_st *context = GPGPUSim_Context(ctx);

  // Allocate a unique module handle using the same mechanism as
  // cudaRegisterFatBinary
  unsigned module_handle = get_next_fat_bin_handle();
  printf("cuModuleLoad: Allocated module handle %u\n", module_handle);

  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    flash_gpgpu_sim::sass::bind_runtime_device(
        module_handle, context->get_device()->get_gpgpu());
    flash_gpgpu_sim::sass::register_runtime_binary(module_handle, fname);
    context->register_sass_module(module_handle, fname);
    *module = (CUmodule)(unsigned long long)module_handle;
    printf("FlashGPU-Sim SASS: registered Driver API module %u from %s "
           "without parsing PTX.\n",
           module_handle, fname);
    return CUDA_SUCCESS;
  }

  const std::string sidecar_ptx = sidecar_ptx_for_module(fname);
  if (!sidecar_ptx.empty()) {
    return load_module_from_ptx_file(module, sidecar_ptx, __my_func__);
  }

  // 1. INIT: Extract code using cuobjdump on first load (handle == 1)
  if (module_handle == 1) {
    printf("cuModuleLoad: Initializing cuobjdump (first load)\n");
    ctx->api->cuobjdumpInit();
  }

  // 2. REGISTER: Map handle → fname in fatbinmap
  ctx->api->cuobjdumpRegisterFatBinary(module_handle, fname, context);

  ctx->api->extract_code_using_cuobjdump(fname);

  // 3. PARSE: Load PTX code into context's symbol table
  ctx->cuobjdumpParseBinary(module_handle);
  printf("cuModuleLoad: Parsed binary for module handle %u\n", module_handle);

  // Return the module handle as CUmodule
  *module = (CUmodule)(unsigned long long)module_handle;

  printf("cuModuleLoad: Successfully loaded module with handle %u\n",
         module_handle);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleLoadData(CUmodule *module, const void *image) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)image;
  return load_module_from_cuda_library_ptx(module, __my_func__);
}

CUresult CUDAAPI cuModuleLoadDataEx(CUmodule *module, const void *image,
                                    unsigned int numOptions,
                                    CUjit_option *options,
                                    void **optionValues) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)image;
  (void)numOptions;
  (void)options;
  (void)optionValues;
  return load_module_from_cuda_library_ptx(module, __my_func__);
}

CUresult CUDAAPI cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!module || !fatCubin) return CUDA_ERROR_INVALID_VALUE;
  // Same in-memory image path as cuModuleLoadData: the PTX sidecar named by
  // the environment is the module image the simulator can execute.
  return load_module_from_cuda_library_ptx(module, __my_func__);
}

CUresult CUDAAPI cuModuleUnload(CUmodule hmod) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hmod) return CUDA_ERROR_INVALID_HANDLE;
  unsigned handle = (unsigned)(unsigned long long)hmod;
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  if (!context->get_symbol_table(handle) &&
      !driver_api_state().unloaded_modules.count(handle))
    return CUDA_ERROR_INVALID_HANDLE;
  if (!driver_api_state().unloaded_modules.insert(handle).second)
    return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod,
                                     const char *name) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("cuModuleGetFunction: hmod=%p, name=%s\n", hmod, name);

  // Get the current context
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) {
    printf("ERROR: No active GPGPU context\n");
    return CUDA_ERROR_INVALID_HANDLE;
  }

  CUctx_st *context = GPGPUSim_Context(ctx);

  // Convert module handle to unsigned
  unsigned module_handle = (unsigned)(unsigned long long)hmod;

  if (flash_gpgpu_sim::sass::runtime_functional_requested()) {
    const char *hostFunc =
        context->register_sass_driver_function(module_handle, name);
    if (hostFunc == NULL) {
      printf("ERROR: SASS module handle %u not found\n", module_handle);
      return CUDA_ERROR_INVALID_HANDLE;
    }
    *hfunc = (CUfunction)hostFunc;
    printf("FlashGPU-Sim SASS: registered Driver API kernel '%s' at %p\n",
           name, hostFunc);
    return CUDA_SUCCESS;
  }

  // Look up the symbol table for this module using the public accessor
  symbol_table *symtab = context->get_symbol_table(module_handle);
  if (symtab == NULL) {
    printf("ERROR: Module handle %u not found\n", module_handle);
    return CUDA_ERROR_INVALID_HANDLE;
  }

  // Look up the kernel function by name in the symbol table
  symbol *sym = symtab->lookup(name);
  if (sym == NULL) {
    printf("ERROR: Kernel '%s' not found in module\n", name);
    return CUDA_ERROR_INVALID_HANDLE;
  }

  // Get the function_info from the symbol
  function_info *deviceFunc = sym->get_pc();
  if (deviceFunc == NULL) {
    printf("ERROR: Function info for '%s' is NULL\n", name);
    return CUDA_ERROR_INVALID_HANDLE;
  }

  // Driver modules may contain identically named kernels. Use a distinct
  // opaque handle for every lookup instead of using function_info as the key;
  // the latter aliases when the PTX parser reuses a named function object.
  const char *hostFunc = new char[1];
  context->register_hostFun_function(hostFunc, deviceFunc);

  *hfunc = (CUfunction)hostFunc;

  printf("cuModuleGetFunction: Found kernel '%s' at %p\n", name, hostFunc);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes,
                                   CUmodule hmod, const char *name) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hmod || !name) return CUDA_ERROR_INVALID_VALUE;
  unsigned handle = (unsigned)(unsigned long long)hmod;
  if (driver_api_state().unloaded_modules.count(handle))
    return CUDA_ERROR_INVALID_HANDLE;
  CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
  symbol_table *symtab = context->get_symbol_table(handle);
  if (!symtab) return CUDA_ERROR_INVALID_HANDLE;
  symbol *sym = symtab->lookup(name);
  if (!sym || sym->get_pc() || !sym->has_valid_address())
    return CUDA_ERROR_NOT_FOUND;
  if (dptr) *dptr = (CUdeviceptr)sym->get_address();
  if (bytes) *bytes = sym->get_size_in_bytes();
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */



// ---------------------------------------------------------------------------
// Driver library/kernel APIs (cuLibrary*, cuKernel*).
//
// A CUlibrary wraps the CUmodule produced by the existing module loaders
// (cuModuleLoad for files, the PTX-sidecar loader for in-memory images, the
// same path cudaLibraryLoadData uses). A CUkernel wraps the CUfunction from
// cuModuleGetFunction plus its owning library, so cuKernelGetFunction /
// cuKernelGetLibrary and attribute setters resolve without guessing.
// Handles are registry-owned and intentionally leaked on unload (other
// simulator structures may hold the underlying function); unload only
// invalidates the library and its kernels, mirroring the driver contract
// that kernels from an unloaded library are no longer usable.
// ---------------------------------------------------------------------------
namespace {
struct CuLibraryState {
  CUmodule module = nullptr;
  bool unloaded = false;
  std::map<std::string, CUkernel> kernels_by_name;
  // Entry-point names belonging to this library. The simulator symbol
  // table is global across modules, so enumeration cannot read it back
  // per module; names are captured at load time instead.
  std::vector<std::string> entry_names;
};
struct CuKernelState {
  CUfunction function = nullptr;
  CUlibrary library = nullptr;
  std::string name;
};
std::map<CUlibrary, CuLibraryState *> &cu_library_registry() {
  static std::map<CUlibrary, CuLibraryState *> registry;
  return registry;
}
std::map<CUkernel, CuKernelState *> &cu_kernel_registry() {
  static std::map<CUkernel, CuKernelState *> registry;
  return registry;
}
CuLibraryState *cu_library_state(CUlibrary library) {
  auto it = cu_library_registry().find(library);
  return it == cu_library_registry().end() ? nullptr : it->second;
}
CuKernelState *cu_kernel_state(CUkernel kernel) {
  auto it = cu_kernel_registry().find(kernel);
  return it == cu_kernel_registry().end() ? nullptr : it->second;
}
bool cu_kernel_usable(CUkernel kernel, CuKernelState **out) {
  CuKernelState *state = cu_kernel_state(kernel);
  if (!state) return false;
  CuLibraryState *lib = cu_library_state(state->library);
  if (!lib || lib->unloaded) return false;
  if (out) *out = state;
  return true;
}
CUresult cu_library_validate_options(CUjit_option *jitOptions,
                                     void **jitOptionsValues,
                                     unsigned int numJitOptions,
                                     CUlibraryOption *libraryOptions,
                                     void **libraryOptionValues,
                                     unsigned int numLibraryOptions,
                                     bool from_file) {
  if (numJitOptions > 0 && (!jitOptions || !jitOptionsValues))
    return CUDA_ERROR_INVALID_VALUE;
  if (numLibraryOptions > 0 && (!libraryOptions || !libraryOptionValues))
    return CUDA_ERROR_INVALID_VALUE;
  for (unsigned int i = 0; i < numLibraryOptions; i++) {
    switch (libraryOptions[i]) {
      case CU_LIBRARY_HOST_UNIVERSAL_FUNCTION_AND_DATA_TABLE:
        // Accepted; the simulator does not populate host tables.
        break;
      case CU_LIBRARY_BINARY_IS_PRESERVED:
        if (from_file) return CUDA_ERROR_INVALID_VALUE;
        break;
      default:
        return CUDA_ERROR_INVALID_VALUE;
    }
  }
  return CUDA_SUCCESS;
}
std::vector<std::string> cu_library_entry_names_from_ptx_text(
    const std::string &text) {
  std::vector<std::string> names;
  size_t pos = 0;
  while ((pos = text.find(".entry", pos)) != std::string::npos) {
    size_t i = pos + 6;
    if (i < text.size() &&
        (std::isalnum((unsigned char)text[i]) || text[i] == '_')) {
      pos = i;
      continue;
    }
    while (i < text.size() && std::isspace((unsigned char)text[i])) i++;
    size_t start = i;
    while (i < text.size() &&
           (std::isalnum((unsigned char)text[i]) || text[i] == '_' ||
            text[i] == '$'))
      i++;
    if (i > start) names.push_back(text.substr(start, i - start));
    pos = i;
  }
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  return names;
}
std::vector<std::string> cu_library_entry_names_from_ptx_file(
    const std::string &path) {
  std::ifstream in(path.c_str());
  if (!in) return {};
  std::string text((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  return cu_library_entry_names_from_ptx_text(text);
}
std::set<std::string> cu_library_global_entry_names() {
  std::set<std::string> names;
  gpgpu_context *ctx = GPGPU_Context();
  if (ctx && ctx->g_global_allfiles_symbol_table) {
    for (const std::string &name :
         ctx->g_global_allfiles_symbol_table->entry_function_names())
      names.insert(name);
  }
  return names;
}
CUresult cu_library_register(CUlibrary *library, CUmodule module,
                             std::vector<std::string> entry_names,
                             const std::set<std::string> &before) {
  if (entry_names.empty()) {
    // Binary image with no readable PTX: entries added by this load.
    for (const std::string &name : cu_library_global_entry_names()) {
      if (!before.count(name)) entry_names.push_back(name);
    }
  }
  CuLibraryState *state = new CuLibraryState();
  state->module = module;
  state->entry_names = entry_names;
  CUlibrary handle = reinterpret_cast<CUlibrary>(state);
  cu_library_registry()[handle] = state;
  *library = handle;
  return CUDA_SUCCESS;
}
}  // namespace

CUresult CUDAAPI cuLibraryLoadData(CUlibrary *library, const void *code,
                                   CUjit_option *jitOptions,
                                   void **jitOptionsValues,
                                   unsigned int numJitOptions,
                                   CUlibraryOption *libraryOptions,
                                   void **libraryOptionValues,
                                   unsigned int numLibraryOptions) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!library || !code) return CUDA_ERROR_INVALID_VALUE;
  CUresult opt = cu_library_validate_options(
      jitOptions, jitOptionsValues, numJitOptions, libraryOptions,
      libraryOptionValues, numLibraryOptions, /*from_file=*/false);
  if (opt != CUDA_SUCCESS) return opt;
  std::set<std::string> before = cu_library_global_entry_names();
  CUmodule module = nullptr;
  CUresult result = cuModuleLoadData(&module, code);
  if (result != CUDA_SUCCESS) return result;
  std::vector<std::string> names;
  const char *text = static_cast<const char *>(code);
  if (text[0] == '.' || text[0] == '/' || text[0] == '\n')
    names = cu_library_entry_names_from_ptx_text(text);
  return cu_library_register(library, module, names, before);
}

CUresult CUDAAPI cuLibraryLoadFromFile(CUlibrary *library,
                                       const char *fileName,
                                       CUjit_option *jitOptions,
                                       void **jitOptionsValues,
                                       unsigned int numJitOptions,
                                       CUlibraryOption *libraryOptions,
                                       void **libraryOptionValues,
                                       unsigned int numLibraryOptions) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!library || !fileName) return CUDA_ERROR_INVALID_VALUE;
  CUresult opt = cu_library_validate_options(
      jitOptions, jitOptionsValues, numJitOptions, libraryOptions,
      libraryOptionValues, numLibraryOptions, /*from_file=*/true);
  if (opt != CUDA_SUCCESS) return opt;
  std::set<std::string> before = cu_library_global_entry_names();
  CUmodule module = nullptr;
  CUresult result = cuModuleLoad(&module, fileName);
  if (result != CUDA_SUCCESS) return result;
  std::vector<std::string> names =
      cu_library_entry_names_from_ptx_file(fileName);
  if (names.empty()) {
    std::string sidecar = sidecar_ptx_for_module(fileName);
    if (!sidecar.empty())
      names = cu_library_entry_names_from_ptx_file(sidecar);
  }
  return cu_library_register(library, module, names, before);
}

CUresult CUDAAPI cuLibraryUnload(CUlibrary library) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  CuLibraryState *state = cu_library_state(library);
  if (!state || state->unloaded) return CUDA_ERROR_INVALID_HANDLE;
  state->unloaded = true;
  return cuModuleUnload(state->module);
}

CUresult CUDAAPI cuLibraryGetKernel(CUkernel *pKernel, CUlibrary library,
                                    const char *name) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pKernel || !name) return CUDA_ERROR_INVALID_VALUE;
  CuLibraryState *state = cu_library_state(library);
  if (!state || state->unloaded) return CUDA_ERROR_INVALID_HANDLE;
  auto cached = state->kernels_by_name.find(name);
  if (cached != state->kernels_by_name.end()) {
    *pKernel = cached->second;
    return CUDA_SUCCESS;
  }
  CUfunction function = nullptr;
  CUresult result = cuModuleGetFunction(&function, state->module, name);
  if (result != CUDA_SUCCESS) return result;
  CuKernelState *kernel = new CuKernelState();
  kernel->function = function;
  kernel->library = library;
  kernel->name = name;
  CUkernel handle = reinterpret_cast<CUkernel>(kernel);
  cu_kernel_registry()[handle] = kernel;
  state->kernels_by_name[name] = handle;
  *pKernel = handle;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryGetKernelCount(unsigned int *count, CUlibrary lib) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  CuLibraryState *state = cu_library_state(lib);
  if (!state || state->unloaded) return CUDA_ERROR_INVALID_HANDLE;
  *count = (unsigned int)state->entry_names.size();
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryEnumerateKernels(CUkernel *kernels,
                                           unsigned int numKernels,
                                           CUlibrary lib) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (numKernels > 0 && !kernels) return CUDA_ERROR_INVALID_VALUE;
  CuLibraryState *state = cu_library_state(lib);
  if (!state || state->unloaded) return CUDA_ERROR_INVALID_HANDLE;
  const std::vector<std::string> &names = state->entry_names;
  unsigned int n = std::min<unsigned int>(numKernels, names.size());
  for (unsigned int i = 0; i < n; i++) {
    CUresult result = cuLibraryGetKernel(&kernels[i], lib, names[i].c_str());
    if (result != CUDA_SUCCESS) return result;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryGetModule(CUmodule *pMod, CUlibrary library) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pMod) return CUDA_ERROR_INVALID_VALUE;
  CuLibraryState *state = cu_library_state(library);
  if (!state || state->unloaded) return CUDA_ERROR_INVALID_HANDLE;
  *pMod = state->module;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLibraryGetGlobal(CUdeviceptr *dptr, size_t *bytes,
                                    CUlibrary library, const char *name) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  CuLibraryState *state = cu_library_state(library);
  if (!state || state->unloaded) return CUDA_ERROR_INVALID_HANDLE;
  return cuModuleGetGlobal(dptr, bytes, state->module, name);
}

CUresult CUDAAPI cuKernelGetFunction(CUfunction *pFunc, CUkernel kernel) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pFunc) return CUDA_ERROR_INVALID_VALUE;
  CuKernelState *state = nullptr;
  if (!cu_kernel_usable(kernel, &state)) return CUDA_ERROR_INVALID_HANDLE;
  *pFunc = state->function;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelGetLibrary(CUlibrary *pLib, CUkernel kernel) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!pLib) return CUDA_ERROR_INVALID_VALUE;
  CuKernelState *state = nullptr;
  if (!cu_kernel_usable(kernel, &state)) return CUDA_ERROR_INVALID_HANDLE;
  *pLib = state->library;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelSetAttribute(CUfunction_attribute attrib, int val,
                                      CUkernel kernel, CUdevice dev) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  (void)dev;
  CuKernelState *state = nullptr;
  if (!cu_kernel_usable(kernel, &state)) return CUDA_ERROR_INVALID_HANDLE;
  return cuFuncSetAttribute(state->function, attrib, val);
}

CUresult CUDAAPI cuKernelSetCacheConfig(CUkernel kernel, CUfunc_cache config,
                                        CUdevice dev) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  (void)dev;
  CuKernelState *state = nullptr;
  if (!cu_kernel_usable(kernel, &state)) return CUDA_ERROR_INVALID_HANDLE;
  return cuFuncSetCacheConfig(state->function, config);
}

CUresult CUDAAPI cuKernelGetName(const char **name, CUkernel hfunc) {
  if (g_debug_execution >= 3) announce_call(__my_func__);
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  CuKernelState *state = nullptr;
  if (!cu_kernel_usable(hfunc, &state)) return CUDA_ERROR_INVALID_HANDLE;
  *name = state->name.c_str();
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 6050


namespace {
// Registry for host-memory registration, pointer attributes, managed-memory
// advice/prefetch locations, legacy launch parameters and link states.
// These driver entry points previously returned success without recording
// or reporting anything; the state below makes queries read back what was
// set and makes invalid handles/values fail closed.
struct DriverStreamState {
  struct HostReg { size_t size; unsigned flags; };
  std::map<void *, HostReg> host_regs;
  std::map<unsigned long long, bool> sync_memops;
  struct Advice { bool read_mostly = false; int preferred = -2;
                  int accessed_by = -2; int last_prefetch = -2; };
  std::map<unsigned long long, Advice> advice;
  struct Legacy {
    std::vector<unsigned char> params;
    unsigned block_x = 1, block_y = 1, block_z = 1;
    unsigned shared = 0;
  };
  std::map<void *, Legacy> legacy;
  struct Link {
    std::vector<char> data;
    std::string name;
    bool completed = false;
  };
  std::set<Link *> links;
};
DriverStreamState &driver_stream_state() {
  static DriverStreamState state;
  return state;
}
bool driver_is_device_ptr(unsigned long long addr, unsigned long long *base,
                          size_t *size) {
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx || !ctx->api) return false;
  for (const auto &kv : ctx->api->g_mallocPtr_Size) {
    if (addr >= kv.first && addr < kv.first + kv.second) {
      if (base) *base = kv.first;
      if (size) *size = kv.second;
      return true;
    }
  }
  return false;
}
bool driver_is_host_reg(void *ptr, size_t *size) {
  for (const auto &kv : driver_stream_state().host_regs) {
    unsigned long long base = (unsigned long long)kv.first;
    unsigned long long addr = (unsigned long long)ptr;
    if (addr >= base && addr < base + kv.second.size) {
      if (size) *size = kv.second.size;
      return true;
    }
  }
  gpgpu_context *ctx = GPGPU_Context();
  if (ctx && ctx->api) {
    for (const auto &kv : ctx->api->pinned_memory_size) {
      unsigned long long base = (unsigned long long)kv.first;
      unsigned long long addr = (unsigned long long)ptr;
      if (addr >= base && addr < base + kv.second) {
        if (size) *size = kv.second;
        return true;
      }
    }
  }
  return false;
}
CUresult driver_pointer_attribute(void *data, CUpointer_attribute attribute,
                                  CUdeviceptr ptr) {
  if (!data || !ptr) return CUDA_ERROR_INVALID_VALUE;
  unsigned long long base = 0;
  size_t alloc_size = 0;
  bool is_device = driver_is_device_ptr(ptr, &base, &alloc_size);
  bool is_host = driver_is_host_reg((void *)(size_t)ptr, nullptr);
  switch ((int)attribute) {
    case CU_POINTER_ATTRIBUTE_CONTEXT: {
      gpgpu_context *ctx = GPGPU_Context();
      *(CUcontext *)data = GPGPUSim_Context(ctx);
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_MEMORY_TYPE:
      *(CUmemorytype *)data = is_device ? CU_MEMORYTYPE_DEVICE
                              : is_host ? CU_MEMORYTYPE_HOST
                                        : CU_MEMORYTYPE_HOST;
      return CUDA_SUCCESS;
    case CU_POINTER_ATTRIBUTE_DEVICE_POINTER:
      *(CUdeviceptr *)data = is_device ? ptr : 0;
      return CUDA_SUCCESS;
    case CU_POINTER_ATTRIBUTE_HOST_POINTER:
      *(void **)data = is_device ? nullptr : (void *)(size_t)ptr;
      return CUDA_SUCCESS;
    case CU_POINTER_ATTRIBUTE_P2P_TOKENS: {
      unsigned long long *tokens = (unsigned long long *)data;
      tokens[0] = 0;
      tokens[1] = 0;
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: {
      auto it = driver_stream_state().sync_memops.find(
          is_device ? base : (unsigned long long)ptr);
      *(int *)data = (it != driver_stream_state().sync_memops.end() &&
                      it->second)
                         ? 1
                         : 0;
      return CUDA_SUCCESS;
    }
    case CU_POINTER_ATTRIBUTE_BUFFER_ID:
      *(unsigned long long *)data = is_device ? base : (unsigned long long)ptr;
      return CUDA_SUCCESS;
    case CU_POINTER_ATTRIBUTE_IS_MANAGED:
      *(int *)data = 0;
      return CUDA_SUCCESS;
    case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL:
      *(int *)data = 0;
      return CUDA_SUCCESS;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}
bool driver_read_device(unsigned long long addr, void *dst, size_t bytes) {
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) return false;
  CUctx_st *context = GPGPUSim_Context(ctx);
  context->get_device()->get_gpgpu()->memcpy_from_gpu(dst, (size_t)addr,
                                                      bytes);
  return true;
}
bool driver_write_device(unsigned long long addr, const void *src,
                         size_t bytes) {
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) return false;
  CUctx_st *context = GPGPUSim_Context(ctx);
  context->get_device()->get_gpgpu()->memcpy_to_gpu((size_t)addr, src, bytes);
  return true;
}
template <typename T>
bool driver_wait_value(unsigned long long addr, T value, unsigned flags) {
  unsigned mode = flags & 0x3u;
  if (flags & ~0x3u & ~(1u << 30)) return false;
  for (;;) {
    T current = 0;
    if (!driver_read_device(addr, &current, sizeof(T))) return false;
    bool done = false;
    switch (mode) {
      case CU_STREAM_WAIT_VALUE_GEQ:
        done = (typename std::make_signed<T>::type)(current - value) >= 0;
        break;
      case CU_STREAM_WAIT_VALUE_EQ: done = current == value; break;
      case CU_STREAM_WAIT_VALUE_AND: done = (current & value) != 0; break;
      case CU_STREAM_WAIT_VALUE_NOR: done = ~(current | value) != 0; break;
    }
    if (done) return true;
    // Another stream or the host must change the value; yield and re-read.
    struct timespec ts = {0, 1000000};
    nanosleep(&ts, nullptr);
  }
}
}  // namespace

CUresult CUDAAPI cuLinkCreate(unsigned int numOptions, CUjit_option *options,
                              void **optionValues, CUlinkState *stateOut) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)numOptions; (void)options; (void)optionValues;
  if (!stateOut) return CUDA_ERROR_INVALID_VALUE;
  auto *link = new DriverStreamState::Link();
  driver_stream_state().links.insert(link);
  *stateOut = (CUlinkState)link;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLinkAddData(CUlinkState state, CUjitInputType type,
                               void *data, size_t size, const char *name,
                               unsigned int numOptions, CUjit_option *options,
                               void **optionValues) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)numOptions; (void)options; (void)optionValues;
  auto *link = (DriverStreamState::Link *)state;
  if (!link || !driver_stream_state().links.count(link))
    return CUDA_ERROR_INVALID_HANDLE;
  if (type != CU_JIT_INPUT_PTX) return CUDA_ERROR_INVALID_VALUE;
  if (!data || size == 0) return CUDA_ERROR_INVALID_VALUE;
  link->data.assign((char *)data, (char *)data + size);
  link->name = name ? name : "";
  link->completed = false;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLinkAddFile(CUlinkState state, CUjitInputType type,
                               const char *path, unsigned int numOptions,
                               CUjit_option *options, void **optionValues) {
  return cuLinkAddFileInternal(state, type, path, numOptions, options,
                               optionValues);
}
#endif

#if CUDART_VERSION >= 5050

CUresult CUDAAPI cuLinkComplete(CUlinkState state, void **cubinOut,
                                size_t *sizeOut) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  auto *link = (DriverStreamState::Link *)state;
  if (!link || !driver_stream_state().links.count(link))
    return CUDA_ERROR_INVALID_HANDLE;
  if (!cubinOut || !sizeOut) return CUDA_ERROR_INVALID_VALUE;
  if (link->data.empty()) return CUDA_ERROR_INVALID_VALUE;
  // The linked image is the PTX supplied through cuLinkAddData; loading it
  // goes through the module path (cuModuleLoadData / cuModuleLoadFatBinary).
  *cubinOut = link->data.data();
  *sizeOut = link->data.size();
  link->completed = true;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLinkDestroy(CUlinkState state) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  auto *link = (DriverStreamState::Link *)state;
  if (!link || !driver_stream_state().links.count(link))
    return CUDA_ERROR_INVALID_HANDLE;
  driver_stream_state().links.erase(link);
  delete link;
  return CUDA_SUCCESS;
}

#endif /* CUDART_VERSION >= 5050 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemGetInfo(size_t *free, size_t *total) {
  flash_drv::ensure_init();
  const cudaDeviceProp *prop =
      flash_drv::primary_context()->get_device()->get_prop();
  size_t tot = prop ? prop->totalGlobalMem : (size_t)0x80000000;
  size_t used = 0;
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    for (auto &kv : flash_drv::state().allocations) used += kv.second;
  }
  if (total) *total = tot;
  if (free) *free = used < tot ? tot - used : 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  *dptr = 0;
  if (bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  void *p = flash_drv::primary_context()->get_device()->get_gpgpu()->gpu_malloc(bytesize);
  if (!p) return CUDA_ERROR_OUT_OF_MEMORY;
  *dptr = (CUdeviceptr)p;
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().allocations[*dptr] = bytesize;
  }
  register_allocation(p, bytesize);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAllocPitch(CUdeviceptr *dptr, size_t *pPitch,
                                 size_t WidthInBytes, size_t Height,
                                 unsigned int ElementSizeBytes) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!dptr || !pPitch) return CUDA_ERROR_INVALID_VALUE;
  *dptr = 0;
  *pPitch = 0;
  if (WidthInBytes == 0 || Height == 0 || ElementSizeBytes == 0)
    return CUDA_ERROR_INVALID_VALUE;
  size_t pitch = (WidthInBytes + 255) & ~(size_t)255;
  CUresult r = cuMemAlloc(dptr, pitch * Height);
  if (r == CUDA_SUCCESS) *pPitch = pitch;
  return r;
}

CUresult CUDAAPI cuMemFree(CUdeviceptr dptr) {
  if (dptr == 0) return CUDA_SUCCESS;
  // External-memory buffers are freed with cuMemFree per the driver API.
  if (flash_vm::overlaps_reservation(dptr, 1)) {
    size_t size = 0;
    {
      std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
      auto it = flash_drv::state().allocations.find(dptr);
      if (it != flash_drv::state().allocations.end()) {
        size = it->second;
        flash_drv::state().allocations.erase(it);
      }
    }
    if (size) {
      flash_vm::unmap(dptr, size);
      flash_vm::release_reservation(dptr, size);
      return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
  }
  switch (free_allocation(reinterpret_cast<void *>(dptr))) {
    case FreeStatus::kFreed: {
      {
        std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
        flash_drv::state().allocations.erase(dptr);
      }
      managed_free_if_managed(reinterpret_cast<void *>(dptr));
      return CUDA_SUCCESS;
    }
    case FreeStatus::kAlreadyFreed:
    case FreeStatus::kIpcMappingOpen:
      return CUDA_ERROR_INVALID_VALUE;
    case FreeStatus::kUntracked: {
      std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
      auto it = flash_drv::state().allocations.find(dptr);
      if (it == flash_drv::state().allocations.end())
        return CUDA_ERROR_INVALID_VALUE;
      flash_drv::state().allocations.erase(it);
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_UNKNOWN;
}

CUresult CUDAAPI cuMemGetAddressRange(CUdeviceptr *pbase, size_t *psize,
                                      CUdeviceptr dptr) {
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    for (auto &kv : flash_drv::state().allocations) {
      if (dptr >= kv.first && dptr < kv.first + kv.second) {
        if (pbase) *pbase = kv.first;
        if (psize) *psize = kv.second;
        return CUDA_SUCCESS;
      }
    }
  }
  uintptr_t base = 0;
  size_t size = 0;
  if (allocation_range(reinterpret_cast<void *>(dptr), &base, &size)) {
    if (pbase) *pbase = base;
    if (psize) *psize = size;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemAllocHost(void **pp, size_t bytesize) {
  if (!pp || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  *pp = malloc(bytesize);
  if (!*pp) return CUDA_ERROR_OUT_OF_MEMORY;
  flash_drv::ensure_init();
  GPGPU_Context()->api->pinned_memory_size[*pp] = bytesize;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().host_allocations[*pp] = bytesize;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuMemFreeHost(void *p) {
  if (!p) return CUDA_SUCCESS;
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().host_allocations.erase(p);
  }
  free(p);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemHostAlloc(void **pp, size_t bytesize,
                                unsigned int Flags) {
  (void)Flags;
  return cuMemAllocHost(pp, bytesize);
}

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemHostGetDevicePointer(CUdeviceptr *pdptr, void *p,
                                           unsigned int Flags) {
  if (!pdptr || !p) return CUDA_ERROR_INVALID_VALUE;
  (void)Flags;
  // Unified addressing in the simulator: host pointer is the device pointer
  // for pinned allocations registered through cuMemHostAlloc.
  *pdptr = (CUdeviceptr)p;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuMemHostGetFlags(unsigned int *pFlags, void *p) {
  if (!pFlags || !p) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  if (!flash_drv::state().host_allocations.count(p))
    return CUDA_ERROR_INVALID_VALUE;
  *pFlags = 0;
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 6000

CUresult CUDAAPI cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize,
                                   unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  *dptr = 0;
  if (bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  if (flags != CU_MEM_ATTACH_GLOBAL && flags != CU_MEM_ATTACH_HOST)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  void *ptr = nullptr;
  // Driver API calls do not overwrite the runtime API last error.
  cudaError_t saved_error = g_last_cudaError;
  cudaError_t result = cudaMallocManaged(&ptr, bytesize, flags);
  g_last_cudaError = saved_error;
  if (result == cudaErrorInvalidValue) return CUDA_ERROR_INVALID_VALUE;
  if (result != cudaSuccess) return CUDA_ERROR_OUT_OF_MEMORY;
  *dptr = reinterpret_cast<CUdeviceptr>(ptr);
  return CUDA_SUCCESS;
}

#endif /* CUDART_VERSION >= 6000 */

#if CUDART_VERSION >= 4010

CUresult CUDAAPI cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!dev || !pciBusId) return CUDA_ERROR_INVALID_VALUE;
  // The single simulated device reports bus id 0000:00:00.0; accept that
  // spelling with or without the domain, reject anything else.
  std::string id(pciBusId);
  if (id != "0000:00:00.0" && id != "00:00.0")
    return CUDA_ERROR_INVALID_DEVICE;
  *dev = 0;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pciBusId || len <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_valid_device(dev)) return CUDA_ERROR_INVALID_DEVICE;
  snprintf(pciBusId, len, "0000:00:00.0");
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuIpcGetEventHandle(CUipcEventHandle *pHandle, CUevent event) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return ipc_driver_error(ipc_export_event(event, pHandle));
}

CUresult CUDAAPI cuIpcOpenEventHandle(CUevent *phEvent,
                                      CUipcEventHandle handle) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (phEvent == nullptr) return CUDA_ERROR_INVALID_VALUE;
  CUevent_st *imported = nullptr;
  const IpcStatus status = ipc_open_event(&handle, &imported);
  *phEvent = imported;
  if (status == IpcStatus::kOk) {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().events.insert(imported);
  }
  return ipc_driver_error(status);
}

CUresult CUDAAPI cuIpcGetMemHandle(CUipcMemHandle *pHandle, CUdeviceptr dptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return ipc_driver_error(
      ipc_export_mem(reinterpret_cast<void *>(dptr), pHandle));
}

CUresult CUDAAPI cuIpcOpenMemHandle(CUdeviceptr *pdptr, CUipcMemHandle handle,
                                    unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (pdptr == nullptr) return CUDA_ERROR_INVALID_VALUE;
  void *ptr = nullptr;
  const IpcStatus status = ipc_open_mem(&handle, Flags, &ptr);
  *pdptr = reinterpret_cast<CUdeviceptr>(ptr);
  return ipc_driver_error(status);
}

// CUDA 11.1+ headers rename cuIpcOpenMemHandle to the _v2 entry point.
extern "C" CUresult CUDAAPI cuIpcOpenMemHandle_v2(CUdeviceptr *pdptr,
                                       CUipcMemHandle handle,
                                       unsigned int Flags) {
  return cuIpcOpenMemHandle(pdptr, handle, Flags);
}

CUresult CUDAAPI cuIpcCloseMemHandle(CUdeviceptr dptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return ipc_driver_error(ipc_close_mem(reinterpret_cast<void *>(dptr)));
}

#endif /* CUDART_VERSION >= 4010 */

#if CUDART_VERSION >= 6050
CUresult CUDAAPI cuMemHostRegister(void *p, size_t bytesize,
                                   unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!p || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  auto &regs = driver_stream_state().host_regs;
  if (regs.count(p)) return CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;
  regs[p] = {bytesize, Flags};
  return CUDA_SUCCESS;
}
extern "C" __host__ cudaError_t CUDARTAPI cudaHostRegister(void *ptr, size_t size,
                                      unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUresult r = cuMemHostRegister(ptr, size, flags);
  return g_last_cudaError =
             r == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

extern "C" __host__ cudaError_t cudaProfilerStart() {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // No external profiler is attached; start/stop are recorded so paired
  // calls behave, and simulation statistics are unaffected.
  driver_api_state().profiler_running = true;
  return g_last_cudaError = cudaSuccess;
}

extern "C" __host__ cudaError_t cudaProfilerStop() {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  driver_api_state().profiler_running = false;
  return g_last_cudaError = cudaSuccess;
}

#endif
#if CUDART_VERSION >= 4000

CUresult CUDAAPI cuMemHostUnregister(void *p) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  auto &regs = driver_stream_state().host_regs;
  auto it = regs.find(p);
  if (it == regs.end()) return CUDA_ERROR_INVALID_VALUE;
  regs.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
  return flash_drv::memcpy_d2d(dst, src, ByteCount, nullptr, true);
}

CUresult CUDAAPI cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                              CUdeviceptr srcDevice, CUcontext srcContext,
                              size_t ByteCount) {
  if (!flash_drv::valid_context(dstContext) ||
      !flash_drv::valid_context(srcContext))
    return CUDA_ERROR_INVALID_CONTEXT;
  return flash_drv::memcpy_d2d(dstDevice, srcDevice, ByteCount, nullptr, true);
}

#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost,
                              size_t ByteCount) {
  return flash_drv::memcpy_h2d(dstDevice, srcHost, ByteCount, nullptr, true);
}

CUresult CUDAAPI cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice,
                              size_t ByteCount) {
  return flash_drv::memcpy_d2h(dstHost, srcDevice, ByteCount, nullptr, true);
}

CUresult CUDAAPI cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                              size_t ByteCount) {
  return flash_drv::memcpy_d2d(dstDevice, srcDevice, ByteCount, nullptr, true);
}







namespace {
// Resolve one side of a driver 2D/3D copy to a linear base + pitch.
// Array sides use the array backing allocation; pitch is the array row
// pitch when recorded, else width*element size.
bool driver_copy_side(CUmemorytype type, const void *host, CUdeviceptr device,
                      CUarray array, size_t pitch, size_t *base,
                      size_t *pitch_out, bool *is_device) {
  switch ((int)type) {
    case CU_MEMORYTYPE_HOST:
      if (!host) return false;
      *base = (size_t)host;
      *pitch_out = pitch;
      *is_device = false;
      return true;
    case CU_MEMORYTYPE_DEVICE:
    case CU_MEMORYTYPE_UNIFIED:
      if (!device) return false;
      *base = (size_t)device;
      *pitch_out = pitch;
      *is_device = true;
      return true;
    case CU_MEMORYTYPE_ARRAY: {
      if (!array) return false;
      const struct cudaArray *a = (const struct cudaArray *)array;
      if (!a->devPtr) return false;
      *base = (size_t)a->devPtr;
      size_t elem = (a->desc.w + a->desc.x + a->desc.y + a->desc.z) / 8;
      *pitch_out = pitch ? pitch : (size_t)a->width * elem;
      *is_device = true;
      return true;
    }
    default:
      return false;
  }
}

CUresult driver_memcpy_2d(size_t dst_base, size_t dst_pitch, bool dst_dev,
                          size_t src_base, size_t src_pitch, bool src_dev,
                          size_t width, size_t height) {
  if (width == 0 || height == 0) return CUDA_SUCCESS;
  if (dst_pitch < width || src_pitch < width)
    return CUDA_ERROR_INVALID_VALUE;
  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  gpgpu_t *gpu = context->get_device()->get_gpgpu();
  for (size_t row = 0; row < height; row++) {
    size_t d = dst_base + row * dst_pitch;
    size_t src = src_base + row * src_pitch;
    if (dst_dev && !src_dev)
      gpu->memcpy_to_gpu(d, (const void *)src, width);
    else if (!dst_dev && src_dev)
      gpu->memcpy_from_gpu((void *)d, src, width);
    else if (dst_dev && src_dev)
      gpu->memcpy_gpu_to_gpu(d, src, width);
    else
      memcpy((void *)d, (const void *)src, width);
  }
  return CUDA_SUCCESS;
}

CUresult driver_memcpy2d_params(const CUDA_MEMCPY2D *pCopy) {
  if (!pCopy) return CUDA_ERROR_INVALID_VALUE;
  size_t src_base = 0, dst_base = 0, src_pitch = 0, dst_pitch = 0;
  bool src_dev = false, dst_dev = false;
  if (!driver_copy_side(pCopy->srcMemoryType, pCopy->srcHost,
                        pCopy->srcDevice, pCopy->srcArray, pCopy->srcPitch,
                        &src_base, &src_pitch, &src_dev) ||
      !driver_copy_side(pCopy->dstMemoryType, pCopy->dstHost,
                        pCopy->dstDevice, pCopy->dstArray, pCopy->dstPitch,
                        &dst_base, &dst_pitch, &dst_dev))
    return CUDA_ERROR_INVALID_VALUE;
  if (pCopy->srcPitch == 0 && pCopy->srcMemoryType != CU_MEMORYTYPE_ARRAY)
    src_pitch = pCopy->WidthInBytes;
  if (pCopy->dstPitch == 0 && pCopy->dstMemoryType != CU_MEMORYTYPE_ARRAY)
    dst_pitch = pCopy->WidthInBytes;
  src_base += pCopy->srcY * src_pitch + pCopy->srcXInBytes;
  dst_base += pCopy->dstY * dst_pitch + pCopy->dstXInBytes;
  return driver_memcpy_2d(dst_base, dst_pitch, dst_dev, src_base, src_pitch,
                          src_dev, pCopy->WidthInBytes, pCopy->Height);
}

template <typename Params>
CUresult driver_memcpy3d_params(const Params *pCopy) {
  if (!pCopy) return CUDA_ERROR_INVALID_VALUE;
  size_t src_base = 0, dst_base = 0, src_pitch = 0, dst_pitch = 0;
  bool src_dev = false, dst_dev = false;
  if (!driver_copy_side(pCopy->srcMemoryType, pCopy->srcHost,
                        pCopy->srcDevice, pCopy->srcArray, pCopy->srcPitch,
                        &src_base, &src_pitch, &src_dev) ||
      !driver_copy_side(pCopy->dstMemoryType, pCopy->dstHost,
                        pCopy->dstDevice, pCopy->dstArray, pCopy->dstPitch,
                        &dst_base, &dst_pitch, &dst_dev))
    return CUDA_ERROR_INVALID_VALUE;
  if (src_pitch == 0) src_pitch = pCopy->WidthInBytes;
  if (dst_pitch == 0) dst_pitch = pCopy->WidthInBytes;
  size_t src_height = pCopy->srcHeight ? pCopy->srcHeight : pCopy->Height;
  size_t dst_height = pCopy->dstHeight ? pCopy->dstHeight : pCopy->Height;
  for (size_t z = 0; z < pCopy->Depth; z++) {
    size_t src = src_base + (pCopy->srcZ + z) * src_pitch * src_height +
                 pCopy->srcY * src_pitch + pCopy->srcXInBytes;
    size_t dst = dst_base + (pCopy->dstZ + z) * dst_pitch * dst_height +
                 pCopy->dstY * dst_pitch + pCopy->dstXInBytes;
    CUresult r = driver_memcpy_2d(dst, dst_pitch, dst_dev, src, src_pitch,
                                  src_dev, pCopy->WidthInBytes, pCopy->Height);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}
}  // namespace

CUresult CUDAAPI cuMemcpy2D(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_memcpy2d_params(pCopy);
}

CUresult CUDAAPI cuMemcpy2DUnaligned(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_memcpy2d_params(pCopy);
}

CUresult CUDAAPI cuMemcpy3D(const CUDA_MEMCPY3D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_memcpy3d_params(pCopy);
}
#endif /* CUDART_VERSION >= 3020 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Single simulated device/context: a peer copy is a local 3D copy.
  return driver_memcpy3d_params(pCopy);
}

CUresult CUDAAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src,
                               size_t ByteCount, CUstream hStream) {
  return flash_drv::memcpy_d2d(dst, src, ByteCount, hStream, false);
}

CUresult CUDAAPI cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                                   CUdeviceptr srcDevice, CUcontext srcContext,
                                   size_t ByteCount, CUstream hStream) {
  if (!flash_drv::valid_context(dstContext) ||
      !flash_drv::valid_context(srcContext))
    return CUDA_ERROR_INVALID_CONTEXT;
  return flash_drv::memcpy_d2d(dstDevice, srcDevice, ByteCount, hStream, false);
}
#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void *srcHost,
                                   size_t ByteCount, CUstream hStream) {
  return flash_drv::memcpy_h2d(dstDevice, srcHost, ByteCount, hStream, false);
}

CUresult CUDAAPI cuMemcpyDtoHAsync(void *dstHost, CUdeviceptr srcDevice,
                                   size_t ByteCount, CUstream hStream) {
  return flash_drv::memcpy_d2h(dstHost, srcDevice, ByteCount, hStream, false);
}

CUresult CUDAAPI cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                                   size_t ByteCount, CUstream hStream) {
  return flash_drv::memcpy_d2d(dstDevice, srcDevice, ByteCount, hStream, false);
}



CUresult CUDAAPI cuMemcpy2DAsync(const CUDA_MEMCPY2D *pCopy, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)hStream;
  return driver_memcpy2d_params(pCopy);
}

CUresult CUDAAPI cuMemcpy3DAsync(const CUDA_MEMCPY3D *pCopy, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)hStream;
  return driver_memcpy3d_params(pCopy);
}
#endif /* CUDART_VERSION >= 3020 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *pCopy,
                                     CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)hStream;
  return driver_memcpy3d_params(pCopy);
}
#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
  return flash_drv::memset_d(dstDevice, &uc, 1, N, nullptr, true);
}

CUresult CUDAAPI cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) {
  return flash_drv::memset_d(dstDevice, &us, 2, N, nullptr, true);
}

CUresult CUDAAPI cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
  return flash_drv::memset_d(dstDevice, &ui, 4, N, nullptr, true);
}

CUresult CUDAAPI cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc,
                      size_t Width, size_t Height) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &uc, 1,
                                     Width, nullptr, row + 1 == Height);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD2D16(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us,
                      size_t Width, size_t Height) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &us, 2,
                                     Width, nullptr, row + 1 == Height);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD2D32(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui,
                      size_t Width, size_t Height) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &ui, 4,
                                     Width, nullptr, row + 1 == Height);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N,
                           CUstream hStream) {
  return flash_drv::memset_d(dstDevice, &uc, 1, N, hStream, false);
}

CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N,
                           CUstream hStream) {
  return flash_drv::memset_d(dstDevice, &us, 2, N, hStream, false);
}

CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N,
                           CUstream hStream) {
  return flash_drv::memset_d(dstDevice, &ui, 4, N, hStream, false);
}

CUresult CUDAAPI cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc,
                           size_t Width, size_t Height, CUstream hStream) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &uc, 1,
                                     Width, hStream, false);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us,
                           size_t Width, size_t Height, CUstream hStream) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &us, 2,
                                     Width, hStream, false);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui,
                           size_t Width, size_t Height, CUstream hStream) {
  for (size_t row = 0; row < Height; row++) {
    CUresult r = flash_drv::memset_d(dstDevice + row * dstPitch, &ui, 4,
                                     Width, hStream, false);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}


#endif /* CUDART_VERSION >= 3020 */


#if CUDART_VERSION >= 3020

#endif /* CUDART_VERSION >= 3020 */

#if CUDART_VERSION >= 5000
#endif /* CUDART_VERSION >= 5000 */

/** @} */ /* END CUDA_MEM */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuPointerGetAttribute(void *data,
                                       CUpointer_attribute attribute,
                                       CUdeviceptr ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_pointer_attribute(data, attribute, ptr);
}
#endif /* CUDART_VERSION >= 4000 */

#if CUDART_VERSION >= 8000

// CUDA 13 replaced the CUdevice forms of cuMemPrefetchAsync and
// cuMemAdvise with CUmemLocation forms under the same symbol names
// (the _v2 spellings keep the location form on every toolkit, and
// cuMemPrefetchAsync_ptsz keeps the CUdevice form).  Export the
// signature matching the toolkit, funneling into these internals.
static CUresult driver_mem_prefetch_async(CUdeviceptr devPtr, size_t count,
                                          CUdevice dstDevice,
                                          CUstream hStream) {
  (void)hStream;
  if (!devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
  if (dstDevice != 0 && dstDevice != -1) return CUDA_ERROR_INVALID_DEVICE;
  driver_stream_state().advice[(unsigned long long)devPtr].last_prefetch =
      dstDevice;
  return CUDA_SUCCESS;
}

static CUresult driver_mem_advise(CUdeviceptr devPtr, size_t count,
                                  CUmem_advise advice, CUdevice device) {
  if (!devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
  if (device != 0 && device != -1) return CUDA_ERROR_INVALID_DEVICE;
  auto &a = driver_stream_state().advice[(unsigned long long)devPtr];
  switch ((int)advice) {
    case CU_MEM_ADVISE_SET_READ_MOSTLY: a.read_mostly = true; break;
    case CU_MEM_ADVISE_UNSET_READ_MOSTLY: a.read_mostly = false; break;
    case CU_MEM_ADVISE_SET_PREFERRED_LOCATION: a.preferred = device; break;
    case CU_MEM_ADVISE_UNSET_PREFERRED_LOCATION: a.preferred = -2; break;
    case CU_MEM_ADVISE_SET_ACCESSED_BY: a.accessed_by = device; break;
    case CU_MEM_ADVISE_UNSET_ACCESSED_BY: a.accessed_by = -2; break;
    default: return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRangeGetAttribute(void *data, size_t dataSize,
                                        CUmem_range_attribute attribute,
                                        CUdeviceptr devPtr, size_t count) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!data || !devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
  auto it = driver_stream_state().advice.find((unsigned long long)devPtr);
  DriverStreamState::Advice a =
      it == driver_stream_state().advice.end()
          ? DriverStreamState::Advice()
          : it->second;
  switch ((int)attribute) {
    case CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY:
      if (dataSize < sizeof(int)) return CUDA_ERROR_INVALID_VALUE;
      *(int *)data = a.read_mostly ? 1 : 0;
      return CUDA_SUCCESS;
    case CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION:
      if (dataSize < sizeof(int)) return CUDA_ERROR_INVALID_VALUE;
      *(int *)data = a.preferred;
      return CUDA_SUCCESS;
    case CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY:
      if (dataSize < sizeof(int)) return CUDA_ERROR_INVALID_VALUE;
      *(int *)data = a.accessed_by;
      return CUDA_SUCCESS;
    case CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION:
      if (dataSize < sizeof(int)) return CUDA_ERROR_INVALID_VALUE;
      *(int *)data = a.last_prefetch;
      return CUDA_SUCCESS;
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
}

CUresult CUDAAPI cuMemRangeGetAttributes(void **data, size_t *dataSizes,
                                         CUmem_range_attribute *attributes,
                                         size_t numAttributes,
                                         CUdeviceptr devPtr, size_t count) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!data || !dataSizes || !attributes)
    return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < numAttributes; i++) {
    CUresult r = cuMemRangeGetAttribute(data[i], dataSizes[i], attributes[i],
                                        devPtr, count);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 8000 */

#if CUDART_VERSION >= 6000
CUresult CUDAAPI cuPointerSetAttribute(const void *value,
                                       CUpointer_attribute attribute,
                                       CUdeviceptr ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!value || !ptr) return CUDA_ERROR_INVALID_VALUE;
  if ((int)attribute != CU_POINTER_ATTRIBUTE_SYNC_MEMOPS)
    return CUDA_ERROR_INVALID_VALUE;
  unsigned long long base = 0;
  unsigned long long key =
      driver_is_device_ptr(ptr, &base, nullptr) ? base
                                                : (unsigned long long)ptr;
  driver_stream_state().sync_memops[key] = *(const int *)value != 0;
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 6000 */

#if CUDART_VERSION >= 7000
CUresult CUDAAPI cuPointerGetAttributes(unsigned int numAttributes,
                                        CUpointer_attribute *attributes,
                                        void **data, CUdeviceptr ptr) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!attributes || !data) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned i = 0; i < numAttributes; i++) {
    CUresult r = driver_pointer_attribute(data[i], attributes[i], ptr);
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 7000 */

/** @} */ /* END CUDA_UNIFIED */

CUresult CUDAAPI cuStreamCreate(CUstream *phStream, unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!phStream) return CUDA_ERROR_INVALID_VALUE;
  *phStream = nullptr;
  if (Flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  *phStream = flash_drv::make_stream(Flags, 0, nullptr);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamCreateWithPriority(CUstream *phStream,
                                            unsigned int flags, int priority) {
  if (!phStream) return CUDA_ERROR_INVALID_VALUE;
  if (flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  *phStream = flash_drv::make_stream(flags, priority, nullptr);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetPriority(CUstream hStream, int *priority) {
  if (!priority) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().streams.find(hStream);
  *priority = it == flash_drv::state().streams.end() ? 0 : it->second.priority;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetFlags(CUstream hStream, unsigned int *flags) {
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().streams.find(hStream);
  *flags = it == flash_drv::state().streams.end() ? 0 : it->second.flags;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamWaitEvent(CUstream hStream, CUevent hEvent,
                                   unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (find_event_by_pointer(hEvent) == nullptr)
    return CUDA_ERROR_INVALID_HANDLE;
  if (reinterpret_cast<uintptr_t>(hStream) > 2 &&
      !stream_is_registered(hStream))
    return CUDA_ERROR_INVALID_HANDLE;
  flash_drv::ensure_init();
  cudaError_t saved_error = g_last_cudaError;
  CUresult result = cudaStreamWaitEventInternal(hStream, hEvent, Flags) ==
                            cudaSuccess
                        ? CUDA_SUCCESS
                        : CUDA_ERROR_INVALID_VALUE;
  g_last_cudaError = saved_error;
  return result;
}

CUresult CUDAAPI cuStreamAddCallback(CUstream hStream,
                                     CUstreamCallback callback, void *userData,
                                     unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!callback || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  // The callback must observe completion of prior stream work.  The
  // simulator executes stream work through its stream manager; draining it
  // here gives the callback exactly that ordering.
  gpgpu_context *ctx = GPGPU_Context();
  if (ctx) ctx->synchronize();
  callback(hStream, CUDA_SUCCESS, userData);
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 6000

CUresult CUDAAPI cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr,
                                        size_t length, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return ipc_driver_error(enqueue_attach_mem(
      hStream, reinterpret_cast<void *>(dptr), length, flags));
}

#endif /* CUDART_VERSION >= 6000 */

CUresult CUDAAPI cuStreamQuery(CUstream hStream) {
  flash_drv::ensure_init();
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Driver API calls do not overwrite the runtime API last error.
  // A null/legacy stream maps to stream zero inside cudaStreamQuery.
  cudaError_t saved_error = g_last_cudaError;
  cudaError_t query = cudaStreamQuery((cudaStream_t)hStream);
  g_last_cudaError = saved_error;
  if (query == cudaSuccess) return CUDA_SUCCESS;
  if (query == cudaErrorNotReady) return CUDA_ERROR_NOT_READY;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuStreamSynchronize(CUstream hStream) {
  flash_drv::ensure_init();
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Same per-stream synchronization as the runtime API: returning before
  // the queued kernel and copies complete lets the host read stale data.
  // Driver API calls do not overwrite the runtime API last error.
  cudaError_t saved_error = g_last_cudaError;
  cudaError_t sync = cudaStreamSynchronizeInternal((cudaStream_t)hStream);
  g_last_cudaError = saved_error;
  if (sync == cudaSuccess) return CUDA_SUCCESS;
  if (sync == cudaErrorInvalidValue) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_ERROR_UNKNOWN;
}

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuStreamDestroy(CUstream hStream) {
  if (!hStream) return CUDA_ERROR_INVALID_VALUE;
  if (!stream_is_registered(hStream)) return CUDA_ERROR_INVALID_HANDLE;
  flash_drv::ensure_init();
  hStream->synchronize();
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    auto it = flash_drv::state().streams.find(hStream);
    if (it != flash_drv::state().streams.end()) it->second.destroyed = true;
  }
  unregister_stream(hStream);
  erase_stream_attributes((cudaStream_t)hStream);
  GPGPU_Context()->the_gpgpusim->g_stream_manager->destroy_stream(hStream);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

/** @} */ /* END CUDA_STREAM */

CUresult CUDAAPI cuEventCreate(CUevent *phEvent, unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  CUevent_st *event = nullptr;
  const IpcStatus status = create_tracked_event(Flags, &event);
  *phEvent = event;
  if (status != IpcStatus::kOk) return ipc_driver_error(status);
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().events.insert(*phEvent);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (find_event_by_pointer(hEvent) == nullptr)
    return CUDA_ERROR_INVALID_HANDLE;
  if (reinterpret_cast<uintptr_t>(hStream) > 2 &&
      !stream_is_registered(hStream))
    return CUDA_ERROR_INVALID_HANDLE;
  flash_drv::ensure_init();
  cudaError_t saved_error = g_last_cudaError;
  CUresult result = cudaEventRecordInternal(hEvent, hStream) == cudaSuccess
                        ? CUDA_SUCCESS
                        : CUDA_ERROR_INVALID_VALUE;
  g_last_cudaError = saved_error;
  return result;
}

CUresult CUDAAPI cuEventQuery(CUevent hEvent) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *event = find_event_by_pointer(hEvent);
  if (event == nullptr) return CUDA_ERROR_INVALID_HANDLE;
  return event->done() ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

CUresult CUDAAPI cuEventSynchronize(CUevent hEvent) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  CUevent_st *event = find_event_by_pointer(hEvent);
  if (event == nullptr) return CUDA_ERROR_INVALID_HANDLE;
  flash_drv::ensure_init();
  GPGPU_Context()->synchronize();
  while (!event->done()) std::this_thread::yield();
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuEventDestroy(CUevent hEvent) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hEvent) return CUDA_ERROR_INVALID_VALUE;
  if (!destroy_tracked_event(hEvent)) return CUDA_ERROR_INVALID_HANDLE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  flash_drv::state().events.erase(hEvent);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION >= 4000 */

CUresult CUDAAPI cuEventElapsedTime(float *pMilliseconds, CUevent hStart,
                                    CUevent hEnd) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pMilliseconds) return CUDA_ERROR_INVALID_VALUE;
  CUevent_st *start = find_event_by_pointer(hStart);
  CUevent_st *end = find_event_by_pointer(hEnd);
  if (start == nullptr || end == nullptr) return CUDA_ERROR_INVALID_HANDLE;
  if (start->disable_timing() || end->disable_timing())
    return CUDA_ERROR_INVALID_VALUE;
  if (!start->done() || !end->done()) return CUDA_ERROR_NOT_READY;
  flash_drv::ensure_init();
  *pMilliseconds = (float)((end->sim_cycle() - start->sim_cycle()) /
      GPGPU_Context()->the_gpgpusim->g_the_gpu->shader_clock());
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 8000
CUresult CUDAAPI cuStreamWaitValue32(CUstream stream, CUdeviceptr addr,
                                     cuuint32_t value, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)stream;
  if (!addr || (addr & 3)) return CUDA_ERROR_INVALID_VALUE;
  return driver_wait_value<cuuint32_t>((unsigned long long)addr, value, flags)
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuStreamWriteValue32(CUstream stream, CUdeviceptr addr,
                                      cuuint32_t value, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)stream;
  if (!addr || (addr & 3)) return CUDA_ERROR_INVALID_VALUE;
  if (flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  return driver_write_device((unsigned long long)addr, &value, sizeof(value))
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuStreamBatchMemOp(CUstream stream, unsigned int count,
                                    CUstreamBatchMemOpParams *paramArray,
                                    unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)stream;
  if (count && !paramArray) return CUDA_ERROR_INVALID_VALUE;
  if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned i = 0; i < count; i++) {
    CUstreamBatchMemOpParams &op = paramArray[i];
    switch ((int)op.operation) {
      case CU_STREAM_MEM_OP_WAIT_VALUE_32:
        if (!op.waitValue.address || (op.waitValue.address & 3) ||
            !driver_wait_value<cuuint32_t>(
                (unsigned long long)op.waitValue.address, op.waitValue.value,
                op.waitValue.flags))
          return CUDA_ERROR_INVALID_VALUE;
        break;
      case CU_STREAM_MEM_OP_WRITE_VALUE_32:
        if (!op.writeValue.address || (op.writeValue.address & 3) ||
            (op.writeValue.flags & ~1u) ||
            !driver_write_device((unsigned long long)op.writeValue.address,
                                 &op.writeValue.value, sizeof(cuuint32_t)))
          return CUDA_ERROR_INVALID_VALUE;
        break;
      case CU_STREAM_MEM_OP_WAIT_VALUE_64:
        if (!op.waitValue.address || (op.waitValue.address & 7) ||
            !driver_wait_value<cuuint64_t>(
                (unsigned long long)op.waitValue.address, op.waitValue.value64,
                op.waitValue.flags))
          return CUDA_ERROR_INVALID_VALUE;
        break;
      case CU_STREAM_MEM_OP_WRITE_VALUE_64:
        if (!op.writeValue.address || (op.writeValue.address & 7) ||
            (op.writeValue.flags & ~1u) ||
            !driver_write_device((unsigned long long)op.writeValue.address,
                                 &op.writeValue.value64, sizeof(cuuint64_t)))
          return CUDA_ERROR_INVALID_VALUE;
        break;
      case CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES:
        break;
      default:
        return CUDA_ERROR_INVALID_VALUE;
    }
  }
  return CUDA_SUCCESS;
}

// Versioned and 64-bit forms exported for current CUDA headers, which map
// the unversioned names onto these symbols.
extern "C" CUresult CUDAAPI cuStreamWaitValue32_v2(CUstream stream,
                                                   CUdeviceptr addr,
                                                   cuuint32_t value,
                                                   unsigned int flags) {
  return cuStreamWaitValue32(stream, addr, value, flags);
}
extern "C" CUresult CUDAAPI cuStreamWriteValue32_v2(CUstream stream,
                                                    CUdeviceptr addr,
                                                    cuuint32_t value,
                                                    unsigned int flags) {
  return cuStreamWriteValue32(stream, addr, value, flags);
}
extern "C" CUresult CUDAAPI cuStreamWaitValue64(CUstream stream,
                                                CUdeviceptr addr,
                                                cuuint64_t value,
                                                unsigned int flags) {
  if (!addr || (addr & 7)) return CUDA_ERROR_INVALID_VALUE;
  return driver_wait_value<cuuint64_t>((unsigned long long)addr, value, flags)
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}
extern "C" CUresult CUDAAPI cuStreamWaitValue64_v2(CUstream stream,
                                                   CUdeviceptr addr,
                                                   cuuint64_t value,
                                                   unsigned int flags) {
  return cuStreamWaitValue64(stream, addr, value, flags);
}
extern "C" CUresult CUDAAPI cuStreamWriteValue64(CUstream stream,
                                                 CUdeviceptr addr,
                                                 cuuint64_t value,
                                                 unsigned int flags) {
  if (!addr || (addr & 7)) return CUDA_ERROR_INVALID_VALUE;
  if (flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  return driver_write_device((unsigned long long)addr, &value, sizeof(value))
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}
extern "C" CUresult CUDAAPI cuStreamWriteValue64_v2(CUstream stream,
                                                    CUdeviceptr addr,
                                                    cuuint64_t value,
                                                    unsigned int flags) {
  return cuStreamWriteValue64(stream, addr, value, flags);
}
extern "C" CUresult CUDAAPI cuStreamBatchMemOp_v2(
    CUstream stream, unsigned int count, CUstreamBatchMemOpParams *paramArray,
    unsigned int flags) {
  return cuStreamBatchMemOp(stream, count, paramArray, flags);
}
namespace {
struct DriverMemLocation { int type; int id; };
CUdevice driver_location_device(DriverMemLocation location, bool *ok) {
  *ok = true;
  switch (location.type) {
    case 1: return location.id;          // device ordinal
    case 2: case 3: case 4: return -1;   // host / host NUMA
    default: *ok = false; return -2;
  }
}
}  // namespace
extern "C" CUresult CUDAAPI cuMemAdvise_v2(CUdeviceptr devPtr, size_t count,
                                           CUmem_advise advice,
                                           DriverMemLocation location) {
  bool ok = false;
  CUdevice device = driver_location_device(location, &ok);
  if (!ok) return CUDA_ERROR_INVALID_VALUE;
  return driver_mem_advise(devPtr, count, advice, device);
}
extern "C" CUresult CUDAAPI cuMemPrefetchAsync_v2(CUdeviceptr devPtr,
                                                  size_t count,
                                                  DriverMemLocation location,
                                                  unsigned int flags,
                                                  CUstream hStream) {
  if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
  bool ok = false;
  CUdevice device = driver_location_device(location, &ok);
  if (!ok) return CUDA_ERROR_INVALID_VALUE;
  return driver_mem_prefetch_async(devPtr, count, device, hStream);
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
// The vendored cuda_api.h still declares the CUdevice forms, so the
// location forms are defined under internal names and exported
// under the public symbols with asm labels.
extern "C" CUresult CUDAAPI cuMemAdvise_location(CUdeviceptr devPtr,
                                                 size_t count,
                                                 CUmem_advise advice,
                                                 DriverMemLocation location)
    __asm__("cuMemAdvise");
extern "C" CUresult CUDAAPI cuMemAdvise_location(CUdeviceptr devPtr,
                                                 size_t count,
                                                 CUmem_advise advice,
                                                 DriverMemLocation location) {
  return cuMemAdvise_v2(devPtr, count, advice, location);
}
extern "C" CUresult CUDAAPI cuMemPrefetchAsync_location(
    CUdeviceptr devPtr, size_t count, DriverMemLocation location,
    unsigned int flags, CUstream hStream) __asm__("cuMemPrefetchAsync");
extern "C" CUresult CUDAAPI cuMemPrefetchAsync_location(
    CUdeviceptr devPtr, size_t count, DriverMemLocation location,
    unsigned int flags, CUstream hStream) {
  return cuMemPrefetchAsync_v2(devPtr, count, location, flags, hStream);
}
#else
extern "C" CUresult CUDAAPI cuMemAdvise(CUdeviceptr devPtr, size_t count,
                                        CUmem_advise advice,
                                        CUdevice device) {
  return driver_mem_advise(devPtr, count, advice, device);
}
extern "C" CUresult CUDAAPI cuMemPrefetchAsync(CUdeviceptr devPtr,
                                               size_t count,
                                               CUdevice dstDevice,
                                               CUstream hStream) {
  return driver_mem_prefetch_async(devPtr, count, dstDevice, hStream);
}
#endif

#endif /* CUDART_VERSION >= 8000 */


/** @} */ /* END CUDA_EVENT */

CUresult CUDAAPI cuFuncGetAttribute(int *pi, CUfunction_attribute attrib,
                                    CUfunction hfunc) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!pi || !hfunc) return CUDA_ERROR_INVALID_VALUE;
  struct cudaFuncAttributes attr = {};
  cudaError_t e =
      cudaFuncGetAttributesInternal(&attr, (const char *)hfunc);
  if (e != cudaSuccess) return CUDA_ERROR_INVALID_HANDLE;
  switch ((int)attrib) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
      *pi = attr.maxThreadsPerBlock; break;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
      *pi = (int)attr.sharedSizeBytes; break;
    case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
      *pi = (int)attr.constSizeBytes; break;
    case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
      *pi = (int)attr.localSizeBytes; break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS:
      *pi = attr.numRegs; break;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION:
      *pi = attr.ptxVersion; break;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION:
      *pi = attr.binaryVersion; break;
    case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA:
      *pi = driver_api_state().func_cache.count(hfunc) &&
                    driver_api_state().func_cache[hfunc] ==
                        CU_FUNC_CACHE_PREFER_L1
                ? 1
                : 0;
      break;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: {
      CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
      function_info *entry = context->get_kernel((const char *)hfunc);
      unsigned optin =
          context->get_device()->get_gpgpu()->shared_mem_per_block_optin();
      *pi = (int)(optin > attr.sharedSizeBytes
                      ? optin - attr.sharedSizeBytes
                      : 0);
      (void)entry;
      break;
    }
    case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
      *pi = -1;  // CU_SHAREDMEM_CARVEOUT_DEFAULT
      break;
    case 10:  // CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET
    case 14: {  // CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
      CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
      function_info *entry = context->get_kernel((const char *)hfunc);
      *pi = entry && ((int)attrib == 10
                          ? entry->cluster_dim_must_be_set()
                          : entry->nonportable_cluster_size_allowed())
                ? 1 : 0;
      break;
    }
    case 11:  // CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH
    case 12:  // CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT
    case 13: {  // CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH
      CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
      function_info *entry = context->get_kernel((const char *)hfunc);
      int v = 0;
      if (entry && entry->has_explicit_cluster()) {
        dim3 d = entry->get_req_cluster_dim();
        v = (int)attrib == 11
                ? (int)d.x
                : (int)attrib == 12
                      ? (int)d.y
                      : (int)d.z;
      }
      *pi = v;
      break;
    }
    case 15: {  // CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
      CUctx_st *context = GPGPUSim_Context(GPGPU_Context());
      function_info *entry = context->get_kernel((const char *)hfunc);
      *pi = entry ? entry->get_cluster_sched_policy() : 0;
      break;
    }
    default:
      return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuKernelGetAttribute(int *pi, CUfunction_attribute attrib,
                                      CUkernel kernel, CUdevice dev) {
  (void)dev;
  CuKernelState *state = nullptr;
  if (!cu_kernel_usable(kernel, &state)) return CUDA_ERROR_INVALID_HANDLE;
  return cuFuncGetAttribute(pi, attrib, state->function);
}

extern "C" CUresult CUDAAPI _cuKernelGetAttribute(
    int *pi, CUfunction_attribute attrib, CUkernel kernel, CUdevice dev) {
  return cuKernelGetAttribute(pi, attrib, kernel, dev);
}

CUresult CUDAAPI cuFuncSetAttribute(CUfunction hfunc,
                                    CUfunction_attribute attrib, int value) {

  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  const char *hostFun = reinterpret_cast<const char *>(hfunc);
  if (flash_gpgpu_sim::sass::runtime_functional_requested() &&
      context->has_sass_function(hostFun)) {
    const std::string kernel_name = context->get_sass_kernel_name(hostFun);
    if (attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
      if (value < 0) return CUDA_ERROR_INVALID_VALUE;
      const unsigned fatbin_handle =
          context->get_sass_fatbin_handle(hostFun);
      const unsigned kernel_static_smem =
          flash_gpgpu_sim::sass::load_runtime_kernel_resources(
              flash_gpgpu_sim::sass::runtime_sassir_path(
                  kernel_name, fatbin_handle),
              kernel_name)
              .static_shared;
      unsigned static_smem;
      unsigned max_per_block_optin;
      if (!max_dynamic_shared_memory_fits(
              context, kernel_static_smem, (unsigned)value, &static_smem,
              &max_per_block_optin)) {
        printf("FlashGPU-Sim SASS: cuFuncSetAttribute "
               "MAX_DYNAMIC_SHARED_SIZE_BYTES invalid for '%s': "
               "static=%u, dynamic=%u, max_per_block_optin=%u\n",
               kernel_name.c_str(), static_smem, (unsigned)value,
               max_per_block_optin);
        return CUDA_ERROR_INVALID_VALUE;
      }
      context->get_device()->get_gpgpu()->set_kernel_max_dynamic_smem(
          kernel_name, (unsigned)value, static_smem);
      return CUDA_SUCCESS;
    }

    if (attrib == CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) {
      if (value != CU_SHAREDMEM_CARVEOUT_DEFAULT &&
          (value < 0 || value > 100))
        return CUDA_ERROR_INVALID_VALUE;
      context->get_device()->get_gpgpu()->set_kernel_preferred_shared_carveout(
          kernel_name, value);
      return CUDA_SUCCESS;
    }

    return CUDA_SUCCESS;
  }

  function_info *entry = context->get_kernel(hostFun);
  if (entry == NULL) return CUDA_ERROR_INVALID_HANDLE;

  if (attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
    if (value < 0) return CUDA_ERROR_INVALID_VALUE;
    unsigned static_smem;
    unsigned max_per_block_optin;
    const struct gpgpu_ptx_sim_info *kinfo = entry->get_kernel_info();
    const unsigned kernel_static_smem = kinfo ? kinfo->smem : 0;
    if (!max_dynamic_shared_memory_fits(
            context, kernel_static_smem, (unsigned)value, &static_smem,
            &max_per_block_optin)) {
      printf("GPGPU-Sim PTX: cuFuncSetAttribute "
             "MAX_DYNAMIC_SHARED_SIZE_BYTES invalid for '%s': static=%u, "
             "dynamic=%u, max_per_block_optin=%u\n",
             entry->get_name().c_str(), static_smem, (unsigned)value,
             max_per_block_optin);
      return CUDA_ERROR_INVALID_VALUE;
    }
    context->get_device()->get_gpgpu()->set_kernel_max_dynamic_smem(
        entry->get_name(), (unsigned)value, static_smem);
    printf("GPGPU-Sim PTX: cuFuncSetAttribute "
           "MAX_DYNAMIC_SHARED_SIZE_BYTES for '%s' = %u bytes\n",
           entry->get_name().c_str(), (unsigned)value);
    return CUDA_SUCCESS;
  }

  if (attrib == CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) {
    if (value != CU_SHAREDMEM_CARVEOUT_DEFAULT &&
        (value < 0 || value > 100)) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    context->get_device()->get_gpgpu()->set_kernel_preferred_shared_carveout(
        entry->get_name(), value);
    printf("GPGPU-Sim PTX: cuFuncSetAttribute "
           "PREFERRED_SHARED_MEMORY_CARVEOUT for '%s' = %d\n",
           entry->get_name().c_str(), value);
    return CUDA_SUCCESS;
  }

  if ((int)attrib == 15) {  // CLUSTER_SCHEDULING_POLICY_PREFERENCE
    if (value < 0 || value > 2) return CUDA_ERROR_INVALID_VALUE;
    entry->set_cluster_sched_policy(value);
    return CUDA_SUCCESS;
  }
  if ((int)attrib == 10 || (int)attrib == 14 ||
      ((int)attrib >= 11 && (int)attrib <= 13)) {
    if ((int)attrib == 10) entry->set_cluster_dim_must_be_set(value != 0);
    else if ((int)attrib == 14)
      entry->set_nonportable_cluster_size_allowed(value != 0);
    else {
      if (value < 0) return CUDA_ERROR_INVALID_VALUE;
      dim3 d = entry->get_req_cluster_dim();
      if (d.x == 0) d.x = 1;
      if (d.y == 0) d.y = 1;
      if (d.z == 0) d.z = 1;
      if ((int)attrib == 11) d.x = (unsigned)value;
      if ((int)attrib == 12) d.y = (unsigned)value;
      if ((int)attrib == 13) d.z = (unsigned)value;
      entry->set_req_cluster_dim(d.x, d.y, d.z);
    }
    return CUDA_SUCCESS;
  }

  printf("GPGPU-Sim PTX: Execution warning: ignoring call to \"%s "
         "( func=%p, attrib=%d, value=%d )\"\n",
         __my_func__, hfunc, attrib, value);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncSetCacheConfig(CUfunction hfunc, CUfunc_cache config) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hfunc) return CUDA_ERROR_INVALID_HANDLE;
  if ((int)config < 0 || (int)config > 3) return CUDA_ERROR_INVALID_VALUE;
  driver_api_state().func_cache[hfunc] = config;
  return CUDA_SUCCESS;
}

#if CUDART_VERSION >= 4020
CUresult CUDAAPI cuFuncSetSharedMemConfig(CUfunction hfunc,
                                          CUsharedconfig config) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hfunc) return CUDA_ERROR_INVALID_HANDLE;
  if ((int)config < 0 || (int)config > 2) return CUDA_ERROR_INVALID_VALUE;
  driver_api_state().func_shared[hfunc] = config;
  return CUDA_SUCCESS;
}
#endif

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuLaunchKernel(CUfunction f, unsigned int gridDimX,
                                unsigned int gridDimY, unsigned int gridDimZ,
                                unsigned int blockDimX, unsigned int blockDimY,
                                unsigned int blockDimZ,
                                unsigned int sharedMemBytes, CUstream hStream,
                                void **kernelParams, void **extra) {
  return cuLaunchKernelInternal(f, gridDimX, gridDimY, gridDimZ, blockDimX,
                                blockDimY, blockDimZ, sharedMemBytes, hStream,
                                kernelParams, extra);
}
#endif /* CUDART_VERSION >= 4000 */

/** @} */ /* END CUDA_EXEC */

CUresult CUDAAPI cuFuncSetBlockShape(CUfunction hfunc, int x, int y, int z) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hfunc) return CUDA_ERROR_INVALID_HANDLE;
  if (x <= 0 || y <= 0 || z <= 0) return CUDA_ERROR_INVALID_VALUE;
  const struct cudaDeviceProp *p = driver_device_prop();
  if (x > p->maxThreadsDim[0] || y > p->maxThreadsDim[1] ||
      z > p->maxThreadsDim[2] ||
      (long long)x * y * z > p->maxThreadsPerBlock)
    return CUDA_ERROR_INVALID_VALUE;
  driver_api_state().func_block_shape[0][hfunc] = x;
  driver_api_state().func_block_shape[1][hfunc] = y;
  driver_api_state().func_block_shape[2][hfunc] = z;
  auto &legacy = driver_stream_state().legacy[(void *)hfunc];
  legacy.block_x = x;
  legacy.block_y = y;
  legacy.block_z = z;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncSetSharedSize(CUfunction hfunc, unsigned int bytes) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hfunc) return CUDA_ERROR_INVALID_HANDLE;
  if (bytes > driver_device_prop()->sharedMemPerBlock)
    return CUDA_ERROR_INVALID_VALUE;
  driver_api_state().func_shared_size[hfunc] = bytes;
  driver_stream_state().legacy[(void *)hfunc].shared = bytes;
  return CUDA_SUCCESS;
}

namespace {
CUresult driver_param_set(CUfunction hfunc, int offset, const void *ptr,
                          unsigned int numbytes) {
  if (!hfunc || offset < 0 || !ptr) return CUDA_ERROR_INVALID_VALUE;
  auto &params = driver_stream_state().legacy[(void *)hfunc].params;
  if (params.size() < (size_t)offset + numbytes)
    params.resize((size_t)offset + numbytes, 0);
  memcpy(params.data() + offset, ptr, numbytes);
  return CUDA_SUCCESS;
}
CUresult driver_legacy_launch(CUfunction f, int grid_width, int grid_height,
                              CUstream hStream) {
  if (!f || grid_width <= 0 || grid_height <= 0)
    return CUDA_ERROR_INVALID_VALUE;
  auto &legacy = driver_stream_state().legacy[(void *)f];
  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  function_info *entry = context->get_kernel((const char *)f);
  if (!entry) return CUDA_ERROR_INVALID_HANDLE;
  std::vector<void *> args;
  for (unsigned i = 0; i < entry->num_args(); i++) {
    std::pair<size_t, unsigned> cfg = entry->get_param_config(i);
    if (legacy.params.size() < cfg.second + cfg.first)
      legacy.params.resize(cfg.second + cfg.first, 0);
    args.push_back(legacy.params.data() + cfg.second);
  }
  return cuLaunchKernelInternal(f, grid_width, grid_height, 1, legacy.block_x,
                                legacy.block_y, legacy.block_z, legacy.shared,
                                hStream, args.data(), nullptr);
}
}  // namespace

CUresult CUDAAPI cuParamSetSize(CUfunction hfunc, unsigned int numbytes) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hfunc) return CUDA_ERROR_INVALID_VALUE;
  driver_stream_state().legacy[(void *)hfunc].params.assign(numbytes, 0);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuParamSeti(CUfunction hfunc, int offset, unsigned int value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_param_set(hfunc, offset, &value, sizeof(value));
}

CUresult CUDAAPI cuParamSetf(CUfunction hfunc, int offset, float value) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_param_set(hfunc, offset, &value, sizeof(value));
}

CUresult CUDAAPI cuParamSetv(CUfunction hfunc, int offset, void *ptr,
                             unsigned int numbytes) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_param_set(hfunc, offset, ptr, numbytes);
}

CUresult CUDAAPI cuLaunch(CUfunction f) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_legacy_launch(f, 1, 1, nullptr);
}

CUresult CUDAAPI cuLaunchGrid(CUfunction f, int grid_width, int grid_height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_legacy_launch(f, grid_width, grid_height, nullptr);
}

CUresult CUDAAPI cuLaunchGridAsync(CUfunction f, int grid_width,
                                   int grid_height, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_legacy_launch(f, grid_width, grid_height, hStream);
}

CUresult CUDAAPI cuParamSetTexRef(CUfunction hfunc, int texunit,
                                  CUtexref hTexRef) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!hfunc || texunit < 0 || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;
}
/** @} */ /* END CUDA_EXEC_DEPRECATED */

#if CUDART_VERSION >= 6050


namespace {
CUresult driver_occupancy_blocks(int *numBlocks, CUfunction func,
                                 int blockSize, size_t dynamicSMemSize,
                                 unsigned int flags) {
  if (!numBlocks || !func) return CUDA_ERROR_INVALID_VALUE;
  if (blockSize <= 0) return CUDA_ERROR_INVALID_VALUE;
  cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlagsInternal(
      numBlocks, (const char *)func, blockSize, dynamicSMemSize, flags);
  return e == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
}  // namespace
CUresult CUDAAPI cuOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_occupancy_blocks(numBlocks, func, blockSize, dynamicSMemSize,
                                 cudaOccupancyDefault);
}

CUresult CUDAAPI cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize,
    unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  return driver_occupancy_blocks(numBlocks, func, blockSize, dynamicSMemSize,
                                 flags);
}

CUresult CUDAAPI cuOccupancyMaxPotentialBlockSize(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize,
    int blockSizeLimit) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!minGridSize || !blockSize || !func) return CUDA_ERROR_INVALID_VALUE;
  int limit = blockSizeLimit > 0 ? blockSizeLimit
                                 : driver_device_prop()->maxThreadsPerBlock;
  int best_block = 0, best_blocks = -1;
  // Largest block size (multiple of warp size) with maximal active blocks;
  // dynamic shared memory comes from the callback when supplied.
  for (int bs = 32; bs <= limit; bs += 32) {
    size_t dyn = blockSizeToDynamicSMemSize
                     ? blockSizeToDynamicSMemSize(bs)
                     : dynamicSMemSize;
    int blocks = 0;
    if (driver_occupancy_blocks(&blocks, func, bs, dyn, cudaOccupancyDefault) !=
        CUDA_SUCCESS)
      continue;
    if (blocks > 0 && blocks * bs >= best_blocks * (best_block ? best_block : 1)) {
      if (blocks * bs > best_blocks * (best_block ? best_block : 1) ||
          bs > best_block) {
        best_blocks = blocks;
        best_block = bs;
      }
    }
  }
  if (best_block == 0) return CUDA_ERROR_INVALID_VALUE;
  *blockSize = best_block;
  *minGridSize = best_blocks * driver_device_prop()->multiProcessorCount;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuOccupancyMaxPotentialBlockSizeWithFlags(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize,
    int blockSizeLimit, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!minGridSize || !blockSize || !func) return CUDA_ERROR_INVALID_VALUE;
  int limit = blockSizeLimit > 0 ? blockSizeLimit
                                 : driver_device_prop()->maxThreadsPerBlock;
  int best_block = 0, best_blocks = -1;
  // Largest block size (multiple of warp size) with maximal active blocks;
  // dynamic shared memory comes from the callback when supplied.
  for (int bs = 32; bs <= limit; bs += 32) {
    size_t dyn = blockSizeToDynamicSMemSize
                     ? blockSizeToDynamicSMemSize(bs)
                     : dynamicSMemSize;
    int blocks = 0;
    if (driver_occupancy_blocks(&blocks, func, bs, dyn, flags) !=
        CUDA_SUCCESS)
      continue;
    if (blocks > 0 && blocks * bs >= best_blocks * (best_block ? best_block : 1)) {
      if (blocks * bs > best_blocks * (best_block ? best_block : 1) ||
          bs > best_block) {
        best_blocks = blocks;
        best_block = bs;
      }
    }
  }
  if (best_block == 0) return CUDA_ERROR_INVALID_VALUE;
  *blockSize = best_block;
  *minGridSize = best_blocks * driver_device_prop()->multiProcessorCount;
  return CUDA_SUCCESS;
}

/** @} */ /* END CUDA_OCCUPANCY */
#endif    /* CUDART_VERSION >= 6050 */



#if CUDART_VERSION >= 3020

#endif /* CUDART_VERSION >= 3020 */










#if CUDART_VERSION >= 3020
#endif /* CUDART_VERSION >= 3020 */
















/** @} */ /* END CUDA_SURFREF */

#if CUDART_VERSION >= 5000





/** @} */ /* END CUDA_TEXOBJECT */




#endif /* CUDART_VERSION >= 5000 */

#if CUDART_VERSION >= 4000
CUresult CUDAAPI cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev,
                                       CUdevice peerDev) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!canAccessPeer) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_valid_device(dev) || !driver_valid_device(peerDev))
    return CUDA_ERROR_INVALID_DEVICE;
  *canAccessPeer = 0;  // one simulated device: no peer
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDeviceGetP2PAttribute(int *value,
                                         CUdevice_P2PAttribute attrib,
                                         CUdevice srcDevice,
                                         CUdevice dstDevice) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_valid_device(srcDevice) || !driver_valid_device(dstDevice))
    return CUDA_ERROR_INVALID_DEVICE;
  if ((int)attrib < 1 || (int)attrib > 5) return CUDA_ERROR_INVALID_VALUE;
  *value = 0;  // no peer link on the single simulated device
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxEnablePeerAccess(CUcontext peerContext,
                                       unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)Flags;
  if (!peerContext) return CUDA_ERROR_INVALID_CONTEXT;
  // The only context is the primary one; enabling peer access to itself is
  // already in effect, any other context does not exist here.
  if (peerContext != (CUcontext)GPGPUSim_Context(GPGPU_Context()))
    return CUDA_ERROR_INVALID_CONTEXT;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxDisablePeerAccess(CUcontext peerContext) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!peerContext) return CUDA_ERROR_INVALID_CONTEXT;
  if (peerContext != (CUcontext)GPGPUSim_Context(GPGPU_Context()))
    return CUDA_ERROR_INVALID_CONTEXT;
  return CUDA_SUCCESS;
}

/** @} */ /* END CUDA_PEER_ACCESS */
#endif    /* CUDART_VERSION >= 4000 */

CUresult CUDAAPI cuGraphicsUnregisterResource(CUgraphicsResource resource) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)resource;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsSubResourceGetMappedArray(
    CUarray *pArray, CUgraphicsResource resource, unsigned int arrayIndex,
    unsigned int mipLevel) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)resource; (void)arrayIndex; (void)mipLevel;
  if (!pArray) return CUDA_ERROR_INVALID_VALUE;
  *pArray = nullptr;
  return CUDA_ERROR_INVALID_HANDLE;
}

#if CUDART_VERSION >= 5000

CUresult CUDAAPI cuGraphicsResourceGetMappedMipmappedArray(
    CUmipmappedArray *pMipmappedArray, CUgraphicsResource resource) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)resource;
  if (!pMipmappedArray) return CUDA_ERROR_INVALID_VALUE;
  *pMipmappedArray = nullptr;
  return CUDA_ERROR_INVALID_HANDLE;
}

#endif /* CUDART_VERSION >= 5000 */

#if CUDART_VERSION >= 3020
CUresult CUDAAPI cuGraphicsResourceGetMappedPointer(
    CUdeviceptr *pDevPtr, size_t *pSize, CUgraphicsResource resource) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)resource;
  if (!pDevPtr || !pSize) return CUDA_ERROR_INVALID_VALUE;
  *pDevPtr = 0;
  *pSize = 0;
  return CUDA_ERROR_INVALID_HANDLE;
}
#endif /* CUDART_VERSION >= 3020 */

CUresult CUDAAPI cuGraphicsResourceSetMapFlags(CUgraphicsResource resource,
                                               unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)resource;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsMapResources(unsigned int count,
                                        CUgraphicsResource *resources,
                                        CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)hStream;
  if (count == 0) return CUDA_SUCCESS;
  if (!resources) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_INVALID_HANDLE;
}

CUresult CUDAAPI cuGraphicsUnmapResources(unsigned int count,
                                        CUgraphicsResource *resources,
                                        CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)hStream;
  if (count == 0) return CUDA_SUCCESS;
  if (!resources) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_INVALID_HANDLE;
}

/** @} */ /* END CUDA_GRAPHICS */

CUresult CUDAAPI cuGetExportTable(const void **ppExportTable,
                                  const CUuuid *pExportTableId) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  cudaError_t e = cudaGetExportTable(ppExportTable, pExportTableId);
  assert(e == cudaSuccess);
  return CUDA_SUCCESS;
}

#if defined(CUDART_VERSION_INTERNAL) || \
    (CUDART_VERSION >= 4000 && CUDART_VERSION < 6050)
CUresult CUDAAPI cuMemHostRegister(void *p, size_t bytesize,
                                   unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* defined(CUDART_VERSION_INTERNAL) || (CUDART_VERSION >= 4000 && \
          CUDART_VERSION < 6050) */

#if defined(CUDART_VERSION_INTERNAL) || \
    (CUDART_VERSION >= 5050 && CUDART_VERSION < 6050)
CUresult CUDAAPI cuLinkCreate(unsigned int numOptions, CUjit_option *options,
                              void **optionValues, CUlinkState *stateOut) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuLinkAddData(CUlinkState state, CUjitInputType type,
                               void *data, size_t size, const char *name,
                               unsigned int numOptions, CUjit_option *options,
                               void **optionValues) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuLinkAddFile(CUlinkState state, CUjitInputType type,
                               const char *path, unsigned int numOptions,
                               CUjit_option *options, void **optionValues) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION_INTERNAL || (CUDART_VERSION >= 5050 && CUDART_VERSION \
          < 6050) */

#if defined(CUDART_VERSION_INTERNAL) || \
    (CUDART_VERSION >= 3020 && CUDART_VERSION < 4010)
CUresult CUDAAPI cuTexRefSetAddress2D_v2(CUtexref hTexRef,
                                         const CUDA_ARRAY_DESCRIPTOR *desc,
                                         CUdeviceptr dptr, size_t Pitch) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION_INTERNAL || (CUDART_VERSION >= 3020 && CUDART_VERSION \
          < 4010) */

#if defined(CUDART_VERSION_INTERNAL) || CUDART_VERSION < 4000
CUresult CUDAAPI cuCtxDestroy(CUcontext ctx) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxPopCurrent(CUcontext *pctx) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxPushCurrent(CUcontext ctx) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamDestroy(CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventDestroy(CUevent hEvent) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif /* CUDART_VERSION_INTERNAL || CUDART_VERSION < 4000 */

#if defined(CUDART_VERSION_INTERNAL)
CUresult CUDAAPI cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost,
                                 size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice,
                                 size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                                 size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoA_v2(CUarray dstArray, size_t dstOffset,
                                 CUdeviceptr srcDevice, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoD_v2(CUdeviceptr dstDevice, CUarray srcArray,
                                 size_t srcOffset, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoA_v2(CUarray dstArray, size_t dstOffset,
                                 const void *srcHost, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoH_v2(void *dstHost, CUarray srcArray,
                                 size_t srcOffset, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoA_v2(CUarray dstArray, size_t dstOffset,
                                 CUarray srcArray, size_t srcOffset,
                                 size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoAAsync_v2(CUarray dstArray, size_t dstOffset,
                                      const void *srcHost, size_t ByteCount,
                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAtoHAsync_v2(void *dstHost, CUarray srcArray,
                                      size_t srcOffset, size_t ByteCount,
                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy2D_v2(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy3D_v2(const CUDA_MEMCPY3D *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice,
                                      const void *srcHost, size_t ByteCount,
                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice,
                                      size_t ByteCount, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice,
                                      CUdeviceptr srcDevice, size_t ByteCount,
                                      CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *pCopy,
                                    CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *pCopy,
                                    CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc,
                               size_t N) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us,
                                size_t N) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui,
                                size_t N) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D8_v2(CUdeviceptr dstDevice, size_t dstPitch,
                                 unsigned char uc, size_t Width,
                                 size_t Height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D16_v2(CUdeviceptr dstDevice, size_t dstPitch,
                                  unsigned short us, size_t Width,
                                  size_t Height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D32_v2(CUdeviceptr dstDevice, size_t dstPitch,
                                  unsigned int ui, size_t Width,
                                  size_t Height) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src,
                               size_t ByteCount, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                              CUdeviceptr srcDevice, CUcontext srcContext,
                              size_t ByteCount) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                                   CUdeviceptr srcDevice, CUcontext srcContext,
                                   size_t ByteCount, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER *pCopy) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *pCopy,
                                     CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc,
                                 size_t N, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us,
                                  size_t N, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui,
                                  size_t N, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch,
                                   unsigned char uc, size_t Width,
                                   size_t Height, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch,
                                    unsigned short us, size_t Width,
                                    size_t Height, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch,
                                    unsigned int ui, size_t Width,
                                    size_t Height, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetPriority(CUstream hStream, int *priority) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamGetFlags(CUstream hStream, unsigned int *flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWaitEvent(CUstream hStream, CUevent hEvent,
                                   unsigned int Flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamAddCallback(CUstream hStream,
                                     CUstreamCallback callback, void *userData,
                                     unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr,
                                        size_t length, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamQuery(CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Driver API calls do not overwrite the runtime API last error.
  cudaError_t saved_error = g_last_cudaError;
  CUresult result = cudaStreamQuery((cudaStream_t)hStream) == cudaSuccess
                        ? CUDA_SUCCESS
                        : CUDA_ERROR_NOT_READY;
  g_last_cudaError = saved_error;
  return result;
}
CUresult CUDAAPI cuStreamSynchronize(CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Same per-stream synchronization as the runtime API: returning before
  // the queued kernel and copies complete lets the host read stale data.
  // Driver API calls do not overwrite the runtime API last error.
  cudaError_t saved_error = g_last_cudaError;
  CUresult result =
      cudaStreamSynchronizeInternal((cudaStream_t)hStream) == cudaSuccess
          ? CUDA_SUCCESS
          : CUDA_ERROR_UNKNOWN;
  g_last_cudaError = saved_error;
  return result;
}
CUresult CUDAAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuLaunchKernel(CUfunction f, unsigned int gridDimX,
                                unsigned int gridDimY, unsigned int gridDimZ,
                                unsigned int blockDimX, unsigned int blockDimY,
                                unsigned int blockDimZ,
                                unsigned int sharedMemBytes, CUstream hStream,
                                void **kernelParams, void **extra) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphicsMapResources(unsigned int count,
                                        CUgraphicsResource *resources,
                                        CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphicsUnmapResources(unsigned int count,
                                          CUgraphicsResource *resources,
                                          CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count,
                                    CUdevice dstDevice, CUstream hStream) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWriteValue32(CUstream stream, CUdeviceptr addr,
                                      cuuint32_t value, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWaitValue32(CUstream stream, CUdeviceptr addr,
                                     cuuint32_t value, unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamBatchMemOp(CUstream stream, unsigned int count,
                                    CUstreamBatchMemOpParams *paramArray,
                                    unsigned int flags) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  printf("WARNING: this function has not been implemented yet %s\n", __my_func__);
  return CUDA_SUCCESS;
}
#endif

CUresult cuProfilerInitialize(const char *configFile, const char *outputFile,
                              CUoutput_mode outputMode) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  (void)configFile; (void)outputFile; (void)outputMode;
  return CUDA_SUCCESS;
}
CUresult cuProfilerStart(void) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  driver_api_state().profiler_running = true;
  return CUDA_SUCCESS;
}
CUresult cuProfilerStop(void) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  driver_api_state().profiler_running = false;
  return CUDA_SUCCESS;
}

//_ptds

extern "C" CUresult CUDAAPI cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src,
                                          size_t ByteCount) {
  return cuMemcpy(dst, src, ByteCount);
}

extern "C" CUresult CUDAAPI cuMemcpyPeer_ptds(CUdeviceptr dstDevice,
                                              CUcontext dstContext,
                                              CUdeviceptr srcDevice,
                                              CUcontext srcContext,
                                              size_t ByteCount) {
  return cuMemcpyPeer(dstDevice, dstContext, srcDevice, srcContext, ByteCount);
}

extern "C" CUresult CUDAAPI cuMemcpyHtoD_v2_ptds(CUdeviceptr dstDevice,
                                                 const void *srcHost,
                                                 size_t ByteCount) {
  return cuMemcpyHtoD(dstDevice, srcHost, ByteCount);
}
extern "C" CUresult CUDAAPI cuMemcpyDtoH_v2_ptds(void *dstHost,
                                                 CUdeviceptr srcDevice,
                                                 size_t ByteCount) {
  return cuMemcpyDtoH(dstHost, srcDevice, ByteCount);
}
extern "C" CUresult CUDAAPI cuMemcpyDtoD_v2_ptds(CUdeviceptr dstDevice,
                                                 CUdeviceptr srcDevice,
                                                 size_t ByteCount) {
  return cuMemcpyDtoD(dstDevice, srcDevice, ByteCount);
}
extern "C" CUresult CUDAAPI
cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D *pCopy) {
  return cuMemcpy2DUnaligned(pCopy);
}
extern "C" CUresult CUDAAPI cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D *pCopy) {
  return cuMemcpy3D(pCopy);
}
extern "C" CUresult CUDAAPI
cuMemcpy3DPeer_ptds(const CUDA_MEMCPY3D_PEER *pCopy) {
  return cuMemcpy3DPeer(pCopy);
}
extern "C" CUresult CUDAAPI cuMemsetD8_v2_ptds(CUdeviceptr dstDevice,
                                               unsigned char uc,
                                               unsigned int N) {
  return cuMemsetD8(dstDevice, uc, N);
}
extern "C" CUresult CUDAAPI cuMemsetD16_v2_ptds(CUdeviceptr dstDevice,
                                                unsigned short us,
                                                unsigned int N) {
  return cuMemsetD16(dstDevice, us, N);
}
extern "C" CUresult CUDAAPI cuMemsetD32_v2_ptds(CUdeviceptr dstDevice,
                                                unsigned int ui,
                                                unsigned int N) {
  return cuMemsetD32(dstDevice, ui, N);
}
extern "C" CUresult CUDAAPI cuMemsetD2D8_v2_ptds(CUdeviceptr dstDevice,
                                                 unsigned int dstPitch,
                                                 unsigned char uc,
                                                 unsigned int Width,
                                                 unsigned int Height) {
  return cuMemsetD2D8(dstDevice, dstPitch, uc, Width, Height);
}
extern "C" CUresult CUDAAPI cuMemsetD2D16_v2_ptds(CUdeviceptr dstDevice,
                                                  unsigned int dstPitch,
                                                  unsigned short us,
                                                  unsigned int Width,
                                                  unsigned int Height) {
  return cuMemsetD2D16(dstDevice, dstPitch, us, Width, Height);
}
extern "C" CUresult CUDAAPI cuMemsetD2D32_v2_ptds(CUdeviceptr dstDevice,
                                                  unsigned int dstPitch,
                                                  unsigned int ui,
                                                  unsigned int Width,
                                                  unsigned int Height) {
  return cuMemsetD2D32(dstDevice, dstPitch, ui, Width, Height);
}

//_ptsz
extern "C" CUresult CUDAAPI
cuMemcpy3DPeer_ptsz(const CUDA_MEMCPY3D_PEER *pCopy) {
  return cuMemcpy3DPeer(pCopy);
}

extern "C" CUresult CUDAAPI cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src,
                                               size_t ByteCount,
                                               CUstream hStream) {
  return cuMemcpyAsync(dst, src, ByteCount, hStream);
}

extern "C" CUresult CUDAAPI cuMemcpyPeerAsync_ptsz(
    CUdeviceptr dstDevice, CUcontext dstContext, CUdeviceptr srcDevice,
    CUcontext srcContext, size_t ByteCount, CUstream hStream) {
  return cuMemcpyPeerAsync(dstDevice, dstContext, srcDevice, srcContext, ByteCount, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpyHtoAAsync_v2_ptsz(CUarray dstArray,
                                                      size_t dstOffset,
                                                      const void *srcHost,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  (void)hStream;
  if (!dstArray || !srcHost) return CUDA_ERROR_INVALID_VALUE;
  const struct cudaArray *a = (const struct cudaArray *)dstArray;
  if (!a->devPtr) return CUDA_ERROR_INVALID_VALUE;
  return driver_memcpy_2d((size_t)a->devPtr + dstOffset, ByteCount, true,
                          (size_t)srcHost, ByteCount, false, ByteCount, 1);
}
extern "C" CUresult CUDAAPI cuMemcpyAtoHAsync_v2_ptsz(void *dstHost,
                                                      CUarray srcArray,
                                                      size_t srcOffset,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  (void)hStream;
  if (!dstHost || !srcArray) return CUDA_ERROR_INVALID_VALUE;
  const struct cudaArray *a = (const struct cudaArray *)srcArray;
  if (!a->devPtr) return CUDA_ERROR_INVALID_VALUE;
  return driver_memcpy_2d((size_t)dstHost, ByteCount, false,
                          (size_t)a->devPtr + srcOffset, ByteCount, true,
                          ByteCount, 1);
}
extern "C" CUresult CUDAAPI cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr dstDevice,
                                                      const void *srcHost,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  return cuMemcpyHtoDAsync(dstDevice, srcHost, ByteCount, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpyDtoHAsync_v2_ptsz(void *dstHost,
                                                      CUdeviceptr srcDevice,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  return cuMemcpyDtoHAsync(dstHost, srcDevice, ByteCount, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dstDevice,
                                                      CUdeviceptr srcDevice,
                                                      size_t ByteCount,
                                                      CUstream hStream) {
  return cuMemcpyDtoDAsync(dstDevice, srcDevice, ByteCount, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D *pCopy,
                                                    CUstream hStream) {
  return cuMemcpy2DAsync(pCopy, hStream);
}
extern "C" CUresult CUDAAPI cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D *pCopy,
                                                    CUstream hStream) {
  return cuMemcpy3DAsync(pCopy, hStream);
}
extern "C" CUresult CUDAAPI
cuMemcpy3DPeerAsync_ptsz(const CUDA_MEMCPY3D_PEER *pCopy, CUstream hStream) {
  return cuMemcpy3DPeerAsync(pCopy, hStream);
}

extern "C" CUresult CUDAAPI cuMemsetD8Async_ptsz(CUdeviceptr dstDevice,
                                                 unsigned char uc, size_t N,
                                                 CUstream hStream) {
  return cuMemsetD8Async(dstDevice, uc, N, hStream);
}
extern "C" CUresult CUDAAPI cuMemsetD2D8Async_ptsz(CUdeviceptr dstDevice,
                                                   size_t dstPitch,
                                                   unsigned char uc,
                                                   size_t Width, size_t Height,
                                                   CUstream hStream) {
  return cuMemsetD2D8Async(dstDevice, dstPitch, uc, Width, Height, hStream);
}
extern "C" CUresult CUDAAPI cuLaunchKernel_ptsz(
    CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
    void **kernelParams, void **extra) {
  return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
                        blockDimZ, sharedMemBytes, hStream, kernelParams,
                        extra);
}
extern "C" CUresult CUDAAPI cuEventRecord_ptsz(CUevent hEvent,
                                               CUstream hStream) {
  return cuEventRecord(hEvent, hStream);
}
extern "C" CUresult CUDAAPI cuStreamWriteValue32_ptsz(CUstream stream,
                                                      CUdeviceptr addr,
                                                      cuuint32_t value,
                                                      unsigned int flags) {
  return cuStreamWriteValue32(stream, addr, value, flags);
}
extern "C" CUresult CUDAAPI cuStreamWaitValue32_ptsz(CUstream stream,
                                                     CUdeviceptr addr,
                                                     cuuint32_t value,
                                                     unsigned int flags) {
  return cuStreamWaitValue32(stream, addr, value, flags);
}
extern "C" CUresult CUDAAPI cuStreamBatchMemOp_ptsz(
    CUstream stream, unsigned int count, CUstreamBatchMemOpParams *paramArray,
    unsigned int flags) {
  return cuStreamBatchMemOp(stream, count, paramArray, flags);
}
extern "C" CUresult CUDAAPI cuStreamGetPriority_ptsz(CUstream hStream,
                                                     int *priority) {
  return cuStreamGetPriority(hStream, priority);
}
extern "C" CUresult CUDAAPI cuStreamGetFlags_ptsz(CUstream hStream,
                                                  unsigned int *flags) {
  return cuStreamGetFlags(hStream, flags);
}

extern "C" CUresult CUDAAPI cuStreamWaitEvent_ptsz(CUstream hStream,
                                                   CUevent hEvent,
                                                   unsigned int Flags) {
  return cuStreamWaitEvent(hStream, hEvent, Flags);
}

extern "C" CUresult CUDAAPI cuStreamAddCallback_ptsz(CUstream hStream,
                                                     CUstreamCallback callback,
                                                     void *userData,
                                                     unsigned int flags) {
  return cuStreamAddCallback(hStream, callback, userData, flags);
}

extern "C" CUresult CUDAAPI cuStreamSynchronize_ptsz(CUstream hStream) {
  return cuStreamSynchronize(hStream);
}

extern "C" CUresult CUDAAPI cuStreamQuery_ptsz(CUstream hStream) {
  return cuStreamQuery(hStream);
}
extern "C" CUresult CUDAAPI cuStreamAttachMemAsync_ptsz(CUstream hStream,
                                                        CUdeviceptr dptr,
                                                        size_t length,
                                                        unsigned int flags) {
  return cuStreamAttachMemAsync(hStream, dptr, length, flags);
}

extern "C" CUresult CUDAAPI cuGraphicsMapResources_ptsz(
    unsigned int count, CUgraphicsResource *resources, CUstream hStream) {
  return cuGraphicsMapResources(count, resources, hStream);
}

extern "C" CUresult CUDAAPI cuGraphicsUnmapResources_ptsz(
    unsigned int count, CUgraphicsResource *resources, CUstream hStream) {
  return cuGraphicsUnmapResources(count, resources, hStream);
}

extern "C" CUresult CUDAAPI cuMemPrefetchAsync_ptsz(CUdeviceptr devPtr,
                                                    size_t count,
                                                    CUdevice dstDevice,
                                                    CUstream hStream) {
#if CUDART_VERSION >= 8000
  return driver_mem_prefetch_async(devPtr, count, dstDevice, hStream);
#else
  return cuMemPrefetchAsync(devPtr, count, dstDevice, hStream);
#endif
}

namespace {
// cudaErrorNotSupported (801) postdates the vendored headers; spell it
// numerically.  (Capture error codes live with the graph machinery in
// cuda_graph.inc.)
const cudaError_t kErrorNotSupported = (cudaError_t)801;

struct mem_pool_state {
  unsigned long long release_threshold = ~0ULL;
  int reuse_follow_event_dependencies = 1;
  int reuse_allow_opportunistic = 1;
  int reuse_allow_internal_dependencies = 1;
  unsigned long long reserved_current = 0;
  unsigned long long reserved_high = 0;
  unsigned long long used_current = 0;
  unsigned long long used_high = 0;
};
mem_pool_state &default_mem_pool() {
  static mem_pool_state pool;
  return pool;
}
std::map<int, mem_pool_state *> &device_mem_pools() {
  static std::map<int, mem_pool_state *> pools;
  return pools;
}
enum cudaFuncCache &device_cache_config() {
  static enum cudaFuncCache config = cudaFuncCachePreferNone;
  return config;
}
enum cudaSharedMemConfig &device_shared_mem_config() {
  static enum cudaSharedMemConfig config = cudaSharedMemBankSizeDefault;
  return config;
}
}  // namespace

extern "C" {

#define cuda_error_not_impl \
  if (g_debug_execution >= 3) { \
    announce_call(__my_func__); \
  } \
  /* stderr, not buffered stdout: abort() discards unflushed stdout, which \
     made these stubs fail silently (rc=134 with no message). */ \
  fprintf(stderr, "ERROR: %s is not implemented yet.\n", __my_func__); \
  fflush(stderr); \
  fflush(stdout); \
  abort(); \
  return cudaSuccess;

__host__ cudaError_t CUDARTAPI cudaDeviceGetDefaultMemPool(cudaMemPool_t *memPool, int device) {
  (void)device;
  if (!memPool) return g_last_cudaError = cudaErrorInvalidValue;
  *memPool = (cudaMemPool_t)&default_mem_pool();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolGetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void *value ) {
  if (!memPool || !value) return g_last_cudaError = cudaErrorInvalidValue;
  mem_pool_state *pool = (mem_pool_state *)memPool;
  switch (attr) {
    case cudaMemPoolReuseFollowEventDependencies:
      *(int *)value = pool->reuse_follow_event_dependencies; break;
    case cudaMemPoolReuseAllowOpportunistic:
      *(int *)value = pool->reuse_allow_opportunistic; break;
    case cudaMemPoolReuseAllowInternalDependencies:
      *(int *)value = pool->reuse_allow_internal_dependencies; break;
    case cudaMemPoolAttrReleaseThreshold:
      *(unsigned long long *)value = pool->release_threshold; break;
    case cudaMemPoolAttrReservedMemCurrent:
      *(unsigned long long *)value = pool->reserved_current; break;
    case cudaMemPoolAttrReservedMemHigh:
      *(unsigned long long *)value = pool->reserved_high; break;
    case cudaMemPoolAttrUsedMemCurrent:
      *(unsigned long long *)value = pool->used_current; break;
    case cudaMemPoolAttrUsedMemHigh:
      *(unsigned long long *)value = pool->used_high; break;
    default:
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolSetAttribute(cudaMemPool_t memPool, enum cudaMemPoolAttr attr, void *value ) {
  if (!memPool || !value) return g_last_cudaError = cudaErrorInvalidValue;
  mem_pool_state *pool = (mem_pool_state *)memPool;
  switch (attr) {
    case cudaMemPoolReuseFollowEventDependencies:
      pool->reuse_follow_event_dependencies = *(int *)value; break;
    case cudaMemPoolReuseAllowOpportunistic:
      pool->reuse_allow_opportunistic = *(int *)value; break;
    case cudaMemPoolReuseAllowInternalDependencies:
      pool->reuse_allow_internal_dependencies = *(int *)value; break;
    case cudaMemPoolAttrReleaseThreshold:
      pool->release_threshold = *(unsigned long long *)value; break;
    case cudaMemPoolAttrReservedMemHigh:
      pool->reserved_high = *(unsigned long long *)value; break;
    case cudaMemPoolAttrUsedMemHigh:
      pool->used_high = *(unsigned long long *)value; break;
    default:
      return g_last_cudaError = cudaErrorInvalidValue;
  }
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolSetAccess(cudaMemPool_t memPool, const struct cudaMemAccessDesc *descList, size_t count) {
  (void)descList; (void)count;
  if (!memPool) return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolTrimTo(cudaMemPool_t memPool, size_t minBytesToKeep) {
  (void)minBytesToKeep;
  if (!memPool) return g_last_cudaError = cudaErrorInvalidValue;
  return g_last_cudaError = cudaSuccess;
}

// Stream-ordered allocation (CUDA 11.2+). The simulator's device allocator
// is a bump allocator whose allocations are never reused (cudaFree is a
// no-op), so an allocation is valid immediately and stays valid for every
// stream: stream ordering is trivially satisfied without modeling the
// memory pool. Reuse-after-free timing effects of a real pool are not
// modeled, matching cudaMalloc/cudaFree. During stream capture this
// fails closed via cudaMallocInternal's capture-unsafe gate (graph
// memory-alloc nodes are not modeled), rather than allocating
// immediately underneath the capture.
__host__ cudaError_t CUDARTAPI cudaMallocAsync(void **devPtr, size_t size,
                                               cudaStream_t hStream) {
  (void)hStream;
  if (devPtr == NULL) {
    if (g_debug_execution >= 3) {
      announce_call(__my_func__);
    }
    return g_last_cudaError = cudaErrorInvalidValue;
  }
  if (size == 0) {
    if (g_debug_execution >= 3) {
      announce_call(__my_func__);
    }
    *devPtr = NULL;
    return g_last_cudaError = cudaSuccess;
  }
  return cudaMallocInternal(devPtr, size);
}

// Per-thread default stream variants (nvcc --default-stream per-thread
// remaps the plain names to these via __CUDART_API_PTSZ).
__host__ cudaError_t CUDARTAPI cudaMallocAsync_ptsz(void **devPtr, size_t size,
                                                    cudaStream_t hStream) {
  return cudaMallocAsync(devPtr, size, hStream);
}

__host__ cudaError_t CUDARTAPI cudaMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice, size_t count, cudaStream_t stream __dv(0)) {
  if (dstDevice != srcDevice)
    return fail(kNotSupported,
                "cudaMemcpyPeerAsync across devices is not supported "
                "(single simulated device)");
  return cudaMemcpyAsyncInternal(dst, src, count, cudaMemcpyDeviceToDevice,
                                 stream);
}

__host__ cudaError_t CUDARTAPI cudaFreeAsync(void *devPtr,
                                             cudaStream_t hStream) {
  (void)hStream;
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  // Like cudaFree: the allocation is never reused, so there is nothing to
  // release and no stream ordering to enforce. Freeing NULL is a no-op.
  (void)devPtr;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaFreeAsync_ptsz(void *devPtr,
                                                  cudaStream_t hStream) {
  return cudaFreeAsync(devPtr, hStream);
}

__host__ __cudart_builtin__ cudaError_t CUDARTAPI cudaGetDeviceProperties_v2(struct cudaDeviceProp *prop, int device) {
  return cudaGetDevicePropertiesInternal(prop, device);
}

// ---------------------------------------------------------------------------
// Driver entry points that were missing entirely (no symbol exported):
// device identity, context id/flags/event helpers, function/module
// introspection, occupancy cluster queries, stream attributes, cooperative
// and host-function launch, memory pools and stream-ordered allocation,
// tensor-map address replacement, and cuGetProcAddress.  Types newer than
// the vendored header are spelled with ABI-compatible local definitions.
namespace {
struct DriverSymbolState {
  unsigned ctx_flags = 0;
  std::map<void *, std::map<int, unsigned long long>> stream_attrs;
  std::map<void *, unsigned long long> stream_ids;
  unsigned long long next_stream_id = 1;
  struct Pool {
    unsigned long long reserved[8] = {};
    std::map<int, unsigned long long> attrs;
    std::set<void *> allocations;
  };
  std::set<Pool *> pools;
  Pool *default_pool = nullptr;
  Pool *current_pool = nullptr;
};
DriverSymbolState &driver_symbol_state() {
  static DriverSymbolState state;
  return state;
}
DriverSymbolState::Pool *driver_default_pool() {
  auto &state = driver_symbol_state();
  if (!state.default_pool) {
    state.default_pool = new DriverSymbolState::Pool();
    state.pools.insert(state.default_pool);
    state.current_pool = state.default_pool;
  }
  return state.default_pool;
}
bool driver_valid_pool(void *pool) {
  return pool && driver_symbol_state().pools.count(
                     (DriverSymbolState::Pool *)pool);
}
function_info *driver_function_entry(CUfunction func) {
  if (!func) return nullptr;
  gpgpu_context *ctx = GPGPU_Context();
  if (!ctx) return nullptr;
  CUctx_st *context = GPGPUSim_Context(ctx);
  return context->get_kernel((const char *)func);
}
}  // namespace

extern "C" CUresult CUDAAPI cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
  if (!uuid) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  // Deterministic simulator device UUID.
  static const unsigned char kUuid[16] = {0x47, 0x50, 0x47, 0x50, 0x55, 0x2d,
                                          0x53, 0x69, 0x6d, 0x2d, 0x44, 0x65,
                                          0x76, 0x69, 0x63, 0x65};
  memcpy(uuid->bytes, kUuid, 16);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuDeviceGetUuid_v2(CUuuid *uuid, CUdevice dev) {
  return cuDeviceGetUuid(uuid, dev);
}
extern "C" CUresult CUDAAPI cuDeviceGetLuid(char *luid,
                                            unsigned int *deviceNodeMask,
                                            CUdevice dev) {
  if (!luid || !deviceNodeMask) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  memset(luid, 0, 8);
  memcpy(luid, "GPGPUSim", 8);
  *deviceNodeMask = 1;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuCtxGetId(CUcontext ctx,
                                       unsigned long long *ctxId) {
  if (!ctxId) return CUDA_ERROR_INVALID_VALUE;
  gpgpu_context *gctx = GPGPU_Context();
  if (!ctx || ctx != GPGPUSim_Context(gctx))
    return CUDA_ERROR_INVALID_CONTEXT;
  *ctxId = 1;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuCtxSetFlags(unsigned int flags) {
  driver_symbol_state().ctx_flags = flags;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuCtxRecordEvent(CUcontext hCtx, CUevent hEvent) {
  if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
  gpgpu_context *gctx = GPGPU_Context();
  if (!hCtx || hCtx != GPGPUSim_Context(gctx))
    return CUDA_ERROR_INVALID_CONTEXT;
  return cuEventRecord(hEvent, nullptr);
}
extern "C" CUresult CUDAAPI cuCtxWaitEvent(CUcontext hCtx, CUevent hEvent) {
  if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
  gpgpu_context *gctx = GPGPU_Context();
  if (!hCtx || hCtx != GPGPUSim_Context(gctx))
    return CUDA_ERROR_INVALID_CONTEXT;
  return cuEventSynchronize(hEvent);
}
extern "C" CUresult CUDAAPI cuCtxResetPersistingL2Cache(void) {
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuEventRecordWithFlags(CUevent hEvent,
                                                   CUstream hStream,
                                                   unsigned int flags) {
  if (flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  return cuEventRecord(hEvent, hStream);
}
extern "C" CUresult CUDAAPI cuEventElapsedTime_v2(float *pMilliseconds,
                                                  CUevent hStart,
                                                  CUevent hEnd) {
  return cuEventElapsedTime(pMilliseconds, hStart, hEnd);
}
extern "C" CUresult CUDAAPI cuFuncGetName(const char **name,
                                          CUfunction hfunc) {
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  function_info *entry = driver_function_entry(hfunc);
  if (!entry) return CUDA_ERROR_INVALID_HANDLE;
  static thread_local std::string stored_name;
  stored_name = entry->get_name();
  *name = stored_name.c_str();
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuFuncGetParamInfo(CUfunction func,
                                               size_t paramIndex,
                                               size_t *paramOffset,
                                               size_t *paramSize) {
  if (!paramOffset || !paramSize) return CUDA_ERROR_INVALID_VALUE;
  function_info *entry = driver_function_entry(func);
  if (!entry) return CUDA_ERROR_INVALID_HANDLE;
  if (paramIndex >= entry->num_args()) return CUDA_ERROR_INVALID_VALUE;
  std::pair<size_t, unsigned> cfg = entry->get_param_config(paramIndex);
  *paramSize = cfg.first;
  *paramOffset = cfg.second;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuKernelGetParamInfo(CUkernel kernel,
                                                 size_t paramIndex,
                                                 size_t *paramOffset,
                                                 size_t *paramSize) {
  return cuFuncGetParamInfo((CUfunction)kernel, paramIndex, paramOffset,
                            paramSize);
}
extern "C" CUresult CUDAAPI cuFuncIsLoaded(int *state, CUfunction function) {
  if (!state) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_function_entry(function)) return CUDA_ERROR_INVALID_HANDLE;
  *state = 1;  // CU_FUNCTION_LOADING_STATE_LOADED
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuFuncLoad(CUfunction function) {
  if (!driver_function_entry(function)) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuFuncGetModule(CUmodule *hmod,
                                            CUfunction hfunc) {
  if (!hmod) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_function_entry(hfunc)) return CUDA_ERROR_INVALID_HANDLE;
  // Runtime-registered functions have no owning CUmodule handle.
  *hmod = nullptr;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuModuleGetFunctionCount(unsigned int *count,
                                                     CUmodule mod) {
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  symbol_table *symtab = context->get_symbol_table((unsigned)(size_t)mod);
  if (!symtab) return CUDA_ERROR_INVALID_HANDLE;
  *count = 0;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuModuleEnumerateFunctions(CUfunction *functions,
                                                       unsigned int numFunctions,
                                                       CUmodule mod) {
  if (numFunctions && !functions) return CUDA_ERROR_INVALID_VALUE;
  unsigned int count = 0;
  CUresult r = cuModuleGetFunctionCount(&count, mod);
  if (r != CUDA_SUCCESS) return r;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuModuleGetLoadingMode(int *mode) {
  if (!mode) return CUDA_ERROR_INVALID_VALUE;
  *mode = 1;  // CU_MODULE_LAZY_LOADING
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuOccupancyAvailableDynamicSMemPerBlock(
    size_t *dynamicSmemSize, CUfunction func, int numBlocks, int blockSize) {
  if (!dynamicSmemSize || numBlocks <= 0 || blockSize <= 0)
    return CUDA_ERROR_INVALID_VALUE;
  function_info *entry = driver_function_entry(func);
  if (!entry) return CUDA_ERROR_INVALID_HANDLE;
  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  size_t optin = context->get_device()->get_gpgpu()->shared_mem_per_block_optin();
  size_t per_block = optin / (size_t)numBlocks;
  struct cudaFuncAttributes attrs = {};
  size_t static_smem =
      cudaFuncGetAttributesInternal(&attrs, (const char *)func) == cudaSuccess
          ? attrs.sharedSizeBytes
          : 0;
  *dynamicSmemSize = per_block > static_smem ? per_block - static_smem : 0;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuOccupancyMaxActiveClusters(int *numClusters,
                                                         CUfunction func,
                                                         const void *config) {
  if (!numClusters || !config) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_function_entry(func)) return CUDA_ERROR_INVALID_HANDLE;
  *numClusters = 1;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuOccupancyMaxPotentialClusterSize(
    int *clusterSize, CUfunction func, const void *config) {
  if (!clusterSize || !config) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_function_entry(func)) return CUDA_ERROR_INVALID_HANDLE;
  *clusterSize = 1;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamGetCtx(CUstream hStream,
                                           CUcontext *pctx) {
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  (void)hStream;
  *pctx = GPGPUSim_Context(GPGPU_Context());
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamGetCtx_v2(CUstream hStream,
                                              CUcontext *pctx) {
  return cuStreamGetCtx(hStream, pctx);
}
extern "C" CUresult CUDAAPI cuStreamGetDevice(CUstream hStream,
                                              CUdevice *device) {
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  (void)hStream;
  *device = 0;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamGetId(CUstream hStream,
                                          unsigned long long *streamId) {
  if (!streamId) return CUDA_ERROR_INVALID_VALUE;
  auto &ids = driver_symbol_state().stream_ids;
  auto it = ids.find((void *)hStream);
  if (it == ids.end()) {
    unsigned long long id = driver_symbol_state().next_stream_id++;
    ids[(void *)hStream] = id;
    *streamId = id;
  } else {
    *streamId = it->second;
  }
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamGetAttribute(CUstream hStream, int attr,
                                                 void *value_out) {
  if (!value_out || attr < 1 || attr > 16) return CUDA_ERROR_INVALID_VALUE;
  auto &attrs = driver_symbol_state().stream_attrs[(void *)hStream];
  auto it = attrs.find(attr);
  unsigned long long value = it == attrs.end() ? 0 : it->second;
  memcpy(value_out, &value, sizeof(value));
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamSetAttribute(CUstream hStream, int attr,
                                                 const void *value_in) {
  if (!value_in || attr < 1 || attr > 16) return CUDA_ERROR_INVALID_VALUE;
  unsigned long long value = 0;
  memcpy(&value, value_in, sizeof(value));
  driver_symbol_state().stream_attrs[(void *)hStream][attr] = value;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuStreamCopyAttributes(CUstream dst,
                                                   CUstream src) {
  driver_symbol_state().stream_attrs[(void *)dst] =
      driver_symbol_state().stream_attrs[(void *)src];
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuLaunchCooperativeKernel(
    CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
    void **kernelParams) {
  if (f == NULL) return CUDA_ERROR_INVALID_HANDLE;
  return cuLaunchKernelInternal(f, gridDimX, gridDimY, gridDimZ, blockDimX,
                                blockDimY, blockDimZ, sharedMemBytes, hStream,
                                kernelParams, nullptr);
}
extern "C" CUresult CUDAAPI cuLaunchCooperativeKernelMultiDevice(
    CUDA_LAUNCH_PARAMS *launchParamsList, unsigned int numDevices,
    unsigned int flags) {
  // Single simulated device: a one-element list launches exactly like
  // cuLaunchCooperativeKernel; several devices fail closed rather
  // than launching on one and silently dropping the rest.
  if (launchParamsList == NULL || numDevices == 0 || flags != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (numDevices != 1) return CUDA_ERROR_NOT_SUPPORTED;
  const CUDA_LAUNCH_PARAMS &params = launchParamsList[0];
  if (params.function == NULL) return CUDA_ERROR_INVALID_HANDLE;
  return cuLaunchKernelInternal(params.function, params.gridDimX,
                                params.gridDimY, params.gridDimZ,
                                params.blockDimX, params.blockDimY,
                                params.blockDimZ, params.sharedMemBytes,
                                params.hStream, params.kernelParams, nullptr);
}
extern "C" CUresult CUDAAPI cuLaunchHostFunc(CUstream hStream, CUhostFn fn,
                                             void *userData) {
  if (!fn) return CUDA_ERROR_INVALID_VALUE;
  (void)hStream;
  gpgpu_context *ctx = GPGPU_Context();
  if (ctx) ctx->synchronize();
  fn(userData);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemPoolCreate(void **pool,
                                            const void *poolProps) {
  if (!pool || !poolProps) return CUDA_ERROR_INVALID_VALUE;
  auto *created = new DriverSymbolState::Pool();
  memcpy(created->reserved, poolProps,
         sizeof(created->reserved) < 64 ? sizeof(created->reserved) : 64);
  driver_symbol_state().pools.insert(created);
  *pool = created;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemPoolDestroy(void *pool) {
  if (!driver_valid_pool(pool)) return CUDA_ERROR_INVALID_HANDLE;
  auto *p = (DriverSymbolState::Pool *)pool;
  if (p == driver_symbol_state().default_pool)
    return CUDA_ERROR_INVALID_VALUE;
  driver_symbol_state().pools.erase(p);
  delete p;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuDeviceGetDefaultMemPool(void **pool_out,
                                                      CUdevice dev) {
  if (!pool_out) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  *pool_out = driver_default_pool();
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuDeviceGetMemPool(void **pool, CUdevice dev) {
  if (!pool) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  *pool = driver_symbol_state().current_pool
              ? (void *)driver_symbol_state().current_pool
              : (void *)driver_default_pool();
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuDeviceSetMemPool(CUdevice dev, void *pool) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  if (!driver_valid_pool(pool)) return CUDA_ERROR_INVALID_HANDLE;
  driver_symbol_state().current_pool = (DriverSymbolState::Pool *)pool;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemPoolSetAttribute(void *pool, int attr,
                                                  void *value) {
  if (!driver_valid_pool(pool) || !value)
    return CUDA_ERROR_INVALID_HANDLE;
  unsigned long long v = 0;
  memcpy(&v, value, sizeof(v));
  ((DriverSymbolState::Pool *)pool)->attrs[attr] = v;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemPoolGetAttribute(void *pool, int attr,
                                                  void *value) {
  if (!driver_valid_pool(pool) || !value)
    return CUDA_ERROR_INVALID_HANDLE;
  auto &attrs = ((DriverSymbolState::Pool *)pool)->attrs;
  auto it = attrs.find(attr);
  unsigned long long v = it == attrs.end() ? 0 : it->second;
  memcpy(value, &v, sizeof(v));
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemPoolSetAccess(void *pool,
                                               const void *desc_list,
                                               size_t count) {
  if (!driver_valid_pool(pool)) return CUDA_ERROR_INVALID_HANDLE;
  if (count && !desc_list) return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemPoolGetAccess(int *flags, void *pool,
                                               void *location) {
  if (!flags || !location) return CUDA_ERROR_INVALID_VALUE;
  if (!driver_valid_pool(pool)) return CUDA_ERROR_INVALID_HANDLE;
  *flags = 3;  // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemPoolTrimTo(void *pool, size_t minBytesToKeep) {
  (void)minBytesToKeep;
  if (!driver_valid_pool(pool)) return CUDA_ERROR_INVALID_HANDLE;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize,
                                            CUstream hStream) {
  if (!dptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
  (void)hStream;
  void *ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, bytesize);
  if (err != cudaSuccess) return CUDA_ERROR_OUT_OF_MEMORY;
  *dptr = (CUdeviceptr)ptr;
  driver_default_pool()->allocations.insert(ptr);
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuMemAllocFromPoolAsync(CUdeviceptr *dptr,
                                                    size_t bytesize,
                                                    void *pool,
                                                    CUstream hStream) {
  if (!driver_valid_pool(pool)) return CUDA_ERROR_INVALID_HANDLE;
  CUresult r = cuMemAllocAsync(dptr, bytesize, hStream);
  if (r == CUDA_SUCCESS)
    ((DriverSymbolState::Pool *)pool)->allocations.insert((void *)(size_t)*dptr);
  return r;
}
extern "C" CUresult CUDAAPI cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  (void)hStream;
  return cudaFree((void *)(size_t)dptr) == cudaSuccess
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_VALUE;
}
extern "C" CUresult CUDAAPI cuFreeAsync(CUdeviceptr dptr, CUstream hStream) {
  return cuMemFreeAsync(dptr, hStream);
}
extern "C" CUresult CUDAAPI cuTensorMapReplaceAddress(void *tensorMap,
                                                      void *globalAddress) {
  if (!tensorMap || !globalAddress) return CUDA_ERROR_INVALID_VALUE;
  // CUtensorMap layout: the global address is the first 64-bit field after
  // the 16-byte header in the tensormap encoding used by the simulator.
  memcpy((char *)tensorMap + 16, &globalAddress, sizeof(globalAddress));
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuFlushGPUDirectRDMAWrites(int target, int scope) {
  if (target != 0 || (scope != 100 && scope != 200))
    return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuDeviceGetTexture1DLinearMaxWidth(
    size_t *maxWidthInElements, int format, unsigned numChannels,
    CUdevice dev) {
  if (!maxWidthInElements || numChannels == 0 || numChannels > 4)
    return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  (void)format;
  *maxWidthInElements = 1u << 27;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuGetProcAddress(const char *symbol, void **pfn,
                                             int cudaVersion,
                                             unsigned long long flags,
                                             int *symbolStatus) {
  (void)flags;
  if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
  if (cudaVersion < 0) return CUDA_ERROR_INVALID_VALUE;
  void *addr = nullptr;
  if (strncmp(symbol, "cu", 2) == 0) {
    addr = dlsym(RTLD_DEFAULT, symbol);
    // Versioned/stream variants are the exported spellings for many names.
    const char *suffixes[] = {"_v2", "_ptsz", "_v2_ptsz", "_ptds",
                              "_v2_ptds"};
    for (const char *suffix : suffixes) {
      if (addr) break;
      std::string candidate = std::string(symbol) + suffix;
      addr = dlsym(RTLD_DEFAULT, candidate.c_str());
    }
  }
  *pfn = addr;
  if (symbolStatus) *symbolStatus = addr ? 0 : 1;
  return CUDA_SUCCESS;
}
extern "C" CUresult CUDAAPI cuGetProcAddress_v2(const char *symbol, void **pfn,
                                                int cudaVersion,
                                                unsigned long long flags,
                                                int *symbolStatus) {
  return cuGetProcAddress(symbol, pfn, cudaVersion, flags, symbolStatus);
}

__host__ cudaError_t CUDARTAPI cudaGetDriverEntryPoint(
    const char *symbol, void **funcPtr, unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus = NULL) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  (void)flags;
  if (!symbol || !funcPtr) {
    if (driverStatus) {
      *driverStatus = cudaDriverEntryPointSymbolNotFound;
    }
    return cudaErrorInvalidValue;
  }

  // Resolve any driver entry point the simulator exports.  Only cu*
  // symbols are driver entry points; anything else is not found.
  if (strncmp(symbol, "cu", 2) == 0) {
    void *addr = dlsym(RTLD_DEFAULT, symbol);
    const char *suffixes[] = {"_v2", "_ptsz", "_v2_ptsz", "_ptds",
                              "_v2_ptds"};
    for (const char *suffix : suffixes) {
      if (addr) break;
      std::string candidate = std::string(symbol) + suffix;
      addr = dlsym(RTLD_DEFAULT, candidate.c_str());
    }
    if (addr) {
      *funcPtr = addr;
      if (driverStatus) {
        *driverStatus = cudaDriverEntryPointSuccess;
      }
      return cudaSuccess;
    }
  }

  *funcPtr = NULL;
  if (driverStatus) {
    *driverStatus = cudaDriverEntryPointSymbolNotFound;
  }
  return cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
    const char *symbol, void **funcPtr, unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus = NULL) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }

  if (!symbol || !funcPtr) {
    if (driverStatus) {
      *driverStatus = cudaDriverEntryPointSymbolNotFound;
    }
    return cudaErrorInvalidValue;
  }

  if ((strcmp(symbol, "cuTensorMapEncodeTiled") == 0 ||
       strcmp(symbol, "cuTensorMapEncodeIm2col") == 0) &&
      cudaVersion < 12000) {
    *funcPtr = NULL;
    if (driverStatus) {
      *driverStatus = cudaDriverEntryPointVersionNotSufficent;
    }
    return cudaSuccess;
  }

  return cudaGetDriverEntryPoint(symbol, funcPtr, flags, driverStatus);
}

__host__ cudaError_t CUDARTAPI cudaHostUnregister(void *ptr) {
  CUresult r = cuMemHostUnregister(ptr);
  return g_last_cudaError =
             r == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

__host__ cudaError_t CUDARTAPI cudaLaunchKernelExC(
    const cudaLaunchConfig_t *config, const void *func, void **args) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (!config || !func) {
    return g_last_cudaError = cudaErrorInvalidValue;
  }

  gpgpu_context *ctx = GPGPU_Context();
  CUctx_st *context = GPGPUSim_Context(ctx);
  function_info *entry = context->get_kernel((const char *)func);
  if (!entry) {
    printf(
        "GPGPU-Sim PTX: ERROR cudaLaunchKernelExC -- no PTX implementation "
        "found for %p\n",
        func);
    return g_last_cudaError = cudaErrorInvalidDeviceFunction;
  }

  dim3 gridDim = config->gridDim;
  dim3 blockDim = config->blockDim;
  size_t sharedMem = config->dynamicSmemBytes;
  cudaStream_t stream = config->stream;

  // Parse launch attributes for cluster dimension (and ignore others with log).
  bool have_cluster_attr = false;
  dim3 cluster_dim(0, 0, 0);
  bool have_preferred_attr = false;
  dim3 preferred_dim(0, 0, 0);
  int launch_sched_policy = -1;
  for (unsigned i = 0; i < config->numAttrs; i++) {
    const cudaLaunchAttribute &attr = config->attrs[i];
    switch (attr.id) {
#if CUDART_VERSION >= 11040
      case cudaLaunchAttributeClusterDimension:
        have_cluster_attr = true;
        cluster_dim.x = attr.val.clusterDim.x;
        cluster_dim.y = attr.val.clusterDim.y;
        cluster_dim.z = attr.val.clusterDim.z;
        break;
      case cudaLaunchAttributeClusterSchedulingPolicyPreference:
        launch_sched_policy =
            (int)attr.val.clusterSchedulingPolicyPreference;
        if (launch_sched_policy < 0 || launch_sched_policy > 2)
          return g_last_cudaError = cudaErrorInvalidValue;
        break;
      case cudaLaunchAttributePreferredClusterDimension:
        have_preferred_attr = true;
        preferred_dim.x = attr.val.preferredClusterDim.x;
        preferred_dim.y = attr.val.preferredClusterDim.y;
        preferred_dim.z = attr.val.preferredClusterDim.z;
        break;
#endif
      case cudaLaunchAttributeCooperative:
        if (attr.val.cooperative) {
          cudaError_t err = alloc_coop_barrier();
          if (err != cudaSuccess) return err;
        }
        break;
      case cudaLaunchAttributeIgnore:
        break;
      default:
        // Accept other attrs without error (cooperative, priority, ...).
        break;
    }
  }

  // Fall back to required cluster dims on the function if no launch attr.
  if (!have_cluster_attr && entry->has_explicit_cluster()) {
    have_cluster_attr = true;
    cluster_dim = entry->get_req_cluster_dim();
  }

  // Push config (with optional cluster metadata) then set up args + launch.
  struct CUstream_st *s = gpgpusim_stream(stream);
  kernel_config kcfg(gridDim, blockDim, sharedMem, s);
  if (have_cluster_attr) {
    kcfg.set_cluster_dim(cluster_dim);
  }
  if (have_preferred_attr) kcfg.set_preferred_cluster_dim(preferred_dim);
  if (launch_sched_policy >= 0)
    kcfg.set_cluster_sched_policy(launch_sched_policy);
  ctx->api->g_cuda_launch_stack.push_back(kcfg);

  for (unsigned i = 0; i < entry->num_args(); i++) {
    std::pair<size_t, unsigned> p = entry->get_param_config(i);
    if (args && args[i]) {
      cudaSetupArgumentInternal(args[i], p.first, p.second, ctx);
    }
  }

  cudaError_t err = cudaLaunchInternal((const char *)func, ctx);
  g_pending_coop_barrier = 0;
  return err;
}

__host__ cudaError_t CUDARTAPI _cudaLaunchKernelEx(
    const cudaLaunchConfig_t *config, const void *func, void **args) {
  return cudaLaunchKernelExC(config, func, args);
}

#if CUDART_VERSION >= 11080
// Vendored cuda_api.h has no CUlaunchConfig; match CUDA 12 driver layout.
struct cu_launch_config_compat {
  unsigned int gridDimX, gridDimY, gridDimZ;
  unsigned int blockDimX, blockDimY, blockDimZ;
  unsigned int sharedMemBytes;
  CUstream hStream;
  cudaLaunchAttribute *attrs;
  unsigned int numAttrs;
};

CUresult CUDAAPI cuLaunchKernelEx(const cu_launch_config_compat *config,
                                  CUfunction f, void **kernelParams,
                                  void **extra) {
  if (g_debug_execution >= 3) {
    announce_call(__my_func__);
  }
  if (extra != NULL) {
    printf("GPGPU-Sim CUDA DRIVER API: ERROR: cuLaunchKernelEx extra not "
           "supported.\n");
    abort();
  }
  if (!config || !f) return CUDA_ERROR_INVALID_VALUE;
  cudaLaunchConfig_t rt{};
  rt.gridDim = dim3(config->gridDimX, config->gridDimY, config->gridDimZ);
  rt.blockDim = dim3(config->blockDimX, config->blockDimY, config->blockDimZ);
  rt.dynamicSmemBytes = config->sharedMemBytes;
  rt.stream = (cudaStream_t)config->hStream;
  rt.numAttrs = config->numAttrs;
  rt.attrs = config->attrs;
  cudaError_t e = cudaLaunchKernelExC(&rt, (const void *)f, kernelParams);
  return (e == cudaSuccess) ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED;
}

CUresult CUDAAPI cuLaunchKernelEx_ptsz(const cu_launch_config_compat *config,
                                       CUfunction f, void **kernelParams,
                                       void **extra) {
  return cuLaunchKernelEx(config, f, kernelParams, extra);
}
#endif

__host__ cudaError_t CUDARTAPI cudaMemPoolCreate(
    cudaMemPool_t *memPool, const struct cudaMemPoolProps *poolProps) {
  if (!memPool || !poolProps) return g_last_cudaError = cudaErrorInvalidValue;
  *memPool = (cudaMemPool_t) new mem_pool_state();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemPoolDestroy(cudaMemPool_t memPool) {
  if (!memPool || (mem_pool_state *)memPool == &default_mem_pool())
    return g_last_cudaError = cudaErrorInvalidValue;
  delete (mem_pool_state *)memPool;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceSetMemPool(int device,
                                                    cudaMemPool_t memPool) {
  if (!memPool) return g_last_cudaError = cudaErrorInvalidValue;
  device_mem_pools()[device] = (mem_pool_state *)memPool;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetMemPool(cudaMemPool_t *memPool,
                                                    int device) {
  if (!memPool) return g_last_cudaError = cudaErrorInvalidValue;
  auto it = device_mem_pools().find(device);
  *memPool = (cudaMemPool_t)(it == device_mem_pools().end()
                                 ? &default_mem_pool()
                                 : it->second);
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMallocFromPoolAsync(void **devPtr,
                                                       size_t size,
                                                       cudaMemPool_t memPool,
                                                       cudaStream_t stream) {
  (void)memPool;
  (void)stream;
  // Pool reuse/stream ordering is not modeled; a plain allocation has the
  // same functional contract for the caller (free with cudaFree).
  return cudaMallocInternal(devPtr, size);
}

__host__ cudaError_t CUDARTAPI cudaStreamGetFlags(cudaStream_t hStream,
                                                  unsigned int *flags) {
  (void)hStream;
  if (!flags) return g_last_cudaError = cudaErrorInvalidValue;
  *flags = 0;  // cudaStreamDefault
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamGetId(cudaStream_t hStream,
                                               unsigned long long *streamId) {
  if (!streamId) return g_last_cudaError = cudaErrorInvalidValue;
  struct CUstream_st *s = gpgpusim_stream(hStream);
  *streamId = s ? s->get_uid() : 0;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaStreamGetDevice(cudaStream_t hStream,
                                                   int *device) {
  (void)hStream;
  if (!device) return g_last_cudaError = cudaErrorInvalidValue;
  return cudaGetDeviceInternal(device);
}

__host__ cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event,
                                                        cudaStream_t stream,
                                                        unsigned int flags) {
  (void)flags;
  return cudaEventRecordInternal(event, stream);
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetCacheConfig(
    enum cudaFuncCache *pCacheConfig) {
  if (!pCacheConfig) return g_last_cudaError = cudaErrorInvalidValue;
  *pCacheConfig = device_cache_config();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceSetCacheConfig(
    enum cudaFuncCache cacheConfig) {
  device_cache_config() = cacheConfig;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceGetSharedMemConfig(
    enum cudaSharedMemConfig *pConfig) {
  if (!pConfig) return g_last_cudaError = cudaErrorInvalidValue;
  *pConfig = device_shared_mem_config();
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaDeviceSetSharedMemConfig(
    enum cudaSharedMemConfig config) {
  device_shared_mem_config() = config;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMalloc3D(struct cudaPitchedPtr *pitchedDevPtr,
                                            struct cudaExtent extent) {
  if (!pitchedDevPtr) return g_last_cudaError = cudaErrorInvalidValue;
  void *ptr = NULL;
  size_t pitch = 0;
  cudaError_t err = cudaMallocPitchInternal(&ptr, &pitch, extent.width,
                                            extent.height * extent.depth);
  if (err != cudaSuccess) return err;
  pitchedDevPtr->ptr = ptr;
  pitchedDevPtr->pitch = pitch;
  pitchedDevPtr->xsize = extent.width;
  pitchedDevPtr->ysize = extent.height;
  return g_last_cudaError = cudaSuccess;
}

__host__ cudaError_t CUDARTAPI cudaMemset3D(struct cudaPitchedPtr pitchedDevPtr,
                                            int value,
                                            struct cudaExtent extent) {
  cudaError_t capture_error = capture_unsafe_gate("cudaMemset3D");
  if (capture_error != cudaSuccess) return g_last_cudaError = capture_error;
  for (size_t z = 0; z < extent.depth; z++) {
    char *slice = (char *)pitchedDevPtr.ptr +
                  z * pitchedDevPtr.pitch * pitchedDevPtr.ysize;
    cudaError_t err = cudaMemset2DAsync(slice, pitchedDevPtr.pitch, value,
                                        extent.width, extent.height, 0);
    if (err != cudaSuccess) return err;
  }
  return g_last_cudaError = cudaSuccess;
}

#undef cuda_error_not_impl

}

#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
static int flash_memfd_create(const char *name, unsigned flags) {
#ifdef SYS_memfd_create
  return (int)syscall(SYS_memfd_create, name, flags);
#else
  (void)name; (void)flags;
  return -1;
#endif
}
#define memfd_create flash_memfd_create
#endif

// ---- Virtual memory management, multicast, external memory/semaphore,
// green contexts -----------------------------------------------------------
// Single-device simulator semantics:
//  * Physical allocations (cuMemCreate) are host-backed buffers; mapping
//    them at several VAs aliases the same bytes (vm_memory.cc), unmap /
//    remap preserves contents, access flags are enforced on host copies
//    (error) and kernel accesses (fault).
//  * Shareable handles: POSIX fd export creates a memfd holding a copy
//    that stays coherent via mmap (the backing is remapped onto the
//    memfd); import mmaps the fd.  Fabric/Win32 handles are not supported
//    (device attributes report them unsupported) and fail closed.
//  * Multicast: one simulated device, so the team is the set of bound
//    allocations.  cuMulticastAddDevice accepts device 0 (repeated adds
//    are accepted up to numDevices so multi-rank setup code runs);
//    binding several allocations at the same mcOffset models the team
//    members.  Stores to a mapped multicast VA broadcast to every bound
//    allocation; loads read the first; multimem PTX reduces across all.
//  * External memory: opaque-fd import mmaps the fd MAP_SHARED, so host
//    and kernel writes are mutually visible.  Win32/D3D12 fail closed.
//  * External semaphores: opaque-fd imports are timeline fences in
//    process; signal/wait honor the fence value, waits block the stream
//    by synchronizing first (documented ordering simplification).
//  * Green contexts: SM partitions are tracked exactly (split counts sum
//    to the device total); streams created in a green context run on the
//    simulated device, cuStreamGetGreenCtx reports the association.  The
//    timing model does not yet restrict CTA placement to the partition.
extern "C" {

CUresult CUDAAPI cuMemGetAllocationGranularity(
    size_t *granularity, const CUmemAllocationProp *prop,
    CUmemAllocationGranularity_flags option) {
  if (!granularity || !prop) return CUDA_ERROR_INVALID_VALUE;
  if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED)
    return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_location(prop->location, true))
    return CUDA_ERROR_INVALID_VALUE;
  if (option == CU_MEM_ALLOC_GRANULARITY_MINIMUM)
    *granularity = flash_drv::kGranularityMin;
  else if (option == CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
    *granularity = flash_drv::kGranularityRec;
  else
    return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr *ptr, size_t size,
                                     size_t alignment, CUdeviceptr addr,
                                     unsigned long long flags) {
  if (!ptr || size == 0 || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  if (alignment == 0) alignment = flash_drv::kGranularityMin;
  uint64_t va = flash_vm::reserve(addr, size, alignment);
  if (!va) return CUDA_ERROR_INVALID_VALUE;
  *ptr = va;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  if (!ptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
  return flash_vm::release_reservation(ptr, size) ? CUDA_SUCCESS
                                                  : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size,
                             const CUmemAllocationProp *prop,
                             unsigned long long flags) {
  if (!handle || !prop || size == 0) return CUDA_ERROR_INVALID_VALUE;
  if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED)
    return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_location(prop->location, true))
    return CUDA_ERROR_INVALID_VALUE;
  if (prop->requestedHandleTypes &
      ~(unsigned)CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return CUDA_ERROR_NOT_SUPPORTED;
  if (prop->allocFlags.compressionType != CU_MEM_ALLOCATION_COMP_NONE)
    return CUDA_ERROR_NOT_SUPPORTED;
  if (size % flash_drv::kGranularityMin != 0)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  auto e = std::make_shared<flash_drv::HandleEntry>();
  e->backing = flash_vm::make_backing(size);
  e->prop = *prop;
  e->size = size;
  e->handle_types = prop->requestedHandleTypes;
  *handle = flash_drv::register_handle(e);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle) {
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().handles.find(handle);
  if (it == flash_drv::state().handles.end()) return CUDA_ERROR_INVALID_HANDLE;
  if (--it->second->refcount == 0) flash_drv::state().handles.erase(it);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                          CUmemGenericAllocationHandle handle,
                          unsigned long long flags) {
  if (!ptr || size == 0 || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (ptr % flash_drv::kGranularityMin != 0 ||
      size % flash_drv::kGranularityMin != 0 ||
      offset % flash_drv::kGranularityMin != 0)
    return CUDA_ERROR_INVALID_VALUE;
  auto e = flash_drv::lookup_handle(handle);
  if (!e) return CUDA_ERROR_INVALID_HANDLE;
  bool ok;
  if (e->mc)
    ok = flash_vm::map_multicast(ptr, size, e->mc, offset,
                                 flash_vm::kAccessNone);
  else
    ok = flash_vm::map_backing(ptr, size, e->backing, offset,
                               flash_vm::kAccessNone);
  return ok ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemUnmap(CUdeviceptr ptr, size_t size) {
  if (!ptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
  return flash_vm::unmap(ptr, size) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemSetAccess(CUdeviceptr ptr, size_t size,
                                const CUmemAccessDesc *desc, size_t count) {
  if (!ptr || size == 0 || !desc || count == 0)
    return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < count; i++) {
    if (!flash_drv::valid_location(desc[i].location, true))
      return CUDA_ERROR_INVALID_VALUE;
    if (desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_NONE &&
        desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READ &&
        desc[i].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE)
      return CUDA_ERROR_INVALID_VALUE;
  }
  // One simulated device (+host): the strictest requested protection wins
  // only if every descriptor agrees; otherwise apply the device entry,
  // which is what kernel/host copies from this process observe.
  int access = -1;
  for (size_t i = 0; i < count; i++)
    if (desc[i].location.type == CU_MEM_LOCATION_TYPE_DEVICE)
      access = desc[i].flags;
  if (access < 0) access = desc[0].flags;
  return flash_vm::set_access(ptr, size, access) ? CUDA_SUCCESS
                                                 : CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemGetAccess(unsigned long long *flags,
                                const CUmemLocation *location,
                                CUdeviceptr ptr) {
  if (!flags || !location) return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_location(*location, true))
    return CUDA_ERROR_INVALID_VALUE;
  int access = flash_vm::get_access(ptr);
  if (access < 0) return CUDA_ERROR_INVALID_VALUE;
  *flags = (unsigned long long)access;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemExportToShareableHandle(
    void *shareableHandle, CUmemGenericAllocationHandle handle,
    CUmemAllocationHandleType handleType, unsigned long long flags) {
  if (!shareableHandle || flags != 0) return CUDA_ERROR_INVALID_VALUE;
  auto e = flash_drv::lookup_handle(handle);
  if (!e) return CUDA_ERROR_INVALID_HANDLE;
  if (!(e->handle_types & (unsigned long long)handleType))
    return CUDA_ERROR_INVALID_VALUE;
  if (handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return CUDA_ERROR_NOT_SUPPORTED;
  if (e->mc) return CUDA_ERROR_NOT_SUPPORTED;  // no fd form for a team
#ifdef __linux__
  int fd = memfd_create("flashgpu-vm", MFD_CLOEXEC);
  if (fd < 0) return CUDA_ERROR_OUT_OF_MEMORY;
  if (ftruncate(fd, (off_t)e->size) != 0) {
    close(fd);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  bool ok = false;
  auto shared = flash_vm::make_mmap_backing(fd, e->size, true, &ok);
  if (!ok) {
    close(fd);
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  {
    std::lock_guard<std::mutex> lock(e->backing->mutex);
    std::memcpy(shared->data, e->backing->data, e->size);
  }
  // Swap the allocation onto the shared mapping so the exporter, the
  // importer and every existing VA mapping stay coherent.  Existing
  // mappings hold the old Backing object; repoint its storage instead.
  {
    std::lock_guard<std::mutex> lock(e->backing->mutex);
    e->backing->data = shared->data;
    e->backing->owner = shared->owner;
  }
  *(int *)shareableHandle = fd;
  return CUDA_SUCCESS;
#else
  return CUDA_ERROR_NOT_SUPPORTED;
#endif
}

CUresult CUDAAPI cuMemImportFromShareableHandle(
    CUmemGenericAllocationHandle *handle, void *osHandle,
    CUmemAllocationHandleType shHandleType) {
  if (!handle || !osHandle) return CUDA_ERROR_INVALID_VALUE;
  if (shHandleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return CUDA_ERROR_NOT_SUPPORTED;
  int fd = *(int *)osHandle;
  struct stat st;
  if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0)
    return CUDA_ERROR_INVALID_HANDLE;
  bool ok = false;
  auto backing = flash_vm::make_mmap_backing(fd, (size_t)st.st_size, true, &ok);
  if (!ok) return CUDA_ERROR_INVALID_HANDLE;
  auto e = std::make_shared<flash_drv::HandleEntry>();
  e->backing = backing;
  e->size = (size_t)st.st_size;
  e->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  e->prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  e->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  e->prop.location.id = 0;
  e->handle_types = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  *handle = flash_drv::register_handle(e);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemGetAllocationPropertiesFromHandle(
    CUmemAllocationProp *prop, CUmemGenericAllocationHandle handle) {
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  auto e = flash_drv::lookup_handle(handle);
  if (!e) return CUDA_ERROR_INVALID_HANDLE;
  *prop = e->prop;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemRetainAllocationHandle(
    CUmemGenericAllocationHandle *handle, void *addr) {
  if (!handle || !addr) return CUDA_ERROR_INVALID_VALUE;
  std::shared_ptr<flash_vm::MulticastState> mc;
  auto backing = flash_vm::backing_at((uint64_t)addr, nullptr, &mc);
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  for (auto &kv : flash_drv::state().handles) {
    if ((backing && kv.second->backing == backing) ||
        (mc && kv.second->mc == mc)) {
      kv.second->refcount++;
      *handle = kv.first;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult CUDAAPI cuMemGetHandleForAddressRange(void *handle, CUdeviceptr dptr,
                                               size_t size,
                                               CUmemRangeHandleType handleType,
                                               unsigned long long flags) {
  (void)handle; (void)dptr; (void)size; (void)flags;
  if (handleType != CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)
    return CUDA_ERROR_INVALID_VALUE;
  return CUDA_ERROR_NOT_SUPPORTED;  // no dma-buf exporter in the simulator
}

// ---- Multicast ------------------------------------------------------------

CUresult CUDAAPI cuMulticastGetGranularity(
    size_t *granularity, const CUmulticastObjectProp *prop,
    CUmulticastGranularity_flags option) {
  if (!granularity || !prop) return CUDA_ERROR_INVALID_VALUE;
  if (option == CU_MULTICAST_GRANULARITY_MINIMUM)
    *granularity = flash_drv::kGranularityMin;
  else if (option == CU_MULTICAST_GRANULARITY_RECOMMENDED)
    *granularity = flash_drv::kGranularityRec;
  else
    return CUDA_ERROR_INVALID_VALUE;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMulticastCreate(CUmemGenericAllocationHandle *mcHandle,
                                   const CUmulticastObjectProp *prop) {
  if (!mcHandle || !prop) return CUDA_ERROR_INVALID_VALUE;
  if (prop->numDevices == 0 || prop->size == 0 || prop->flags != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (prop->size % flash_drv::kGranularityMin != 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (prop->handleTypes &
      ~(unsigned long long)CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    return CUDA_ERROR_NOT_SUPPORTED;
  flash_drv::ensure_init();
  auto e = std::make_shared<flash_drv::HandleEntry>();
  e->mc = std::make_shared<flash_vm::MulticastState>();
  e->mc->size = prop->size;
  e->mc->num_devices = prop->numDevices;
  e->size = prop->size;
  e->handle_types = prop->handleTypes;
  e->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  e->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  e->prop.location.id = 0;
  *mcHandle = flash_drv::register_handle(e);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMulticastAddDevice(CUmemGenericAllocationHandle mcHandle,
                                      CUdevice dev) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  auto e = flash_drv::lookup_handle(mcHandle);
  if (!e || !e->mc) return CUDA_ERROR_INVALID_HANDLE;
  std::lock_guard<std::mutex> lock(e->mc->mutex);
  if (e->mc->devices.size() >= e->mc->num_devices)
    return CUDA_ERROR_INVALID_VALUE;
  e->mc->devices.push_back(dev);
  return CUDA_SUCCESS;
}

static CUresult multicast_bind(CUmemGenericAllocationHandle mcHandle, int dev,
                        size_t mcOffset, std::shared_ptr<flash_vm::Backing> b,
                        size_t memOffset, size_t size,
                        unsigned long long flags) {
  if (flags != 0 || size == 0) return CUDA_ERROR_INVALID_VALUE;
  if (mcOffset % flash_drv::kGranularityMin != 0 ||
      size % flash_drv::kGranularityMin != 0 ||
      memOffset % flash_drv::kGranularityMin != 0)
    return CUDA_ERROR_INVALID_VALUE;
  auto e = flash_drv::lookup_handle(mcHandle);
  if (!e || !e->mc) return CUDA_ERROR_INVALID_HANDLE;
  if (!b || memOffset + size > b->size) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(e->mc->mutex);
  if (e->mc->devices.empty()) return CUDA_ERROR_INVALID_VALUE;
  if (mcOffset + size > e->mc->size) return CUDA_ERROR_INVALID_VALUE;
  flash_vm::MulticastBinding binding;
  binding.mc_offset = mcOffset;
  binding.size = size;
  binding.device = dev;
  binding.backing = std::move(b);
  binding.backing_offset = memOffset;
  e->mc->bindings.push_back(std::move(binding));
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMulticastBindMem(CUmemGenericAllocationHandle mcHandle,
                                    size_t mcOffset,
                                    CUmemGenericAllocationHandle memHandle,
                                    size_t memOffset, size_t size,
                                    unsigned long long flags) {
  auto mem = flash_drv::lookup_handle(memHandle);
  if (!mem || !mem->backing) return CUDA_ERROR_INVALID_HANDLE;
  return multicast_bind(mcHandle, 0, mcOffset, mem->backing, memOffset, size,
                        flags);
}

CUresult CUDAAPI cuMulticastBindMem_v2(CUmemGenericAllocationHandle mcHandle,
                                       CUdevice dev, size_t mcOffset,
                                       CUmemGenericAllocationHandle memHandle,
                                       size_t memOffset, size_t size,
                                       unsigned long long flags) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  return cuMulticastBindMem(mcHandle, mcOffset, memHandle, memOffset, size,
                            flags);
}

CUresult CUDAAPI cuMulticastBindAddr(CUmemGenericAllocationHandle mcHandle,
                                     size_t mcOffset, CUdeviceptr memptr,
                                     size_t size, unsigned long long flags) {
  auto backing = flash_vm::backing_at(memptr, nullptr, nullptr);
  size_t offset = 0;
  if (backing) flash_vm::backing_at(memptr, &offset, nullptr);
  if (!backing) {
    // Ordinary cuMemAlloc memory: snapshot it into a backing and alias
    // the VA onto it so multicast writes are visible at memptr.
    if (!flash_vm::reserve(memptr, size, flash_drv::kGranularityMin))
      return CUDA_ERROR_INVALID_VALUE;
    backing = flash_vm::make_backing(size);
    if (!flash_vm::map_backing(memptr, size, backing, 0,
                               flash_vm::kAccessReadWrite)) {
      flash_vm::release_reservation(memptr, size);
      return CUDA_ERROR_INVALID_VALUE;
    }
    offset = 0;
  }
  return multicast_bind(mcHandle, 0, mcOffset, backing, offset, size, flags);
}

CUresult CUDAAPI cuMulticastBindAddr_v2(CUmemGenericAllocationHandle mcHandle,
                                        CUdevice dev, size_t mcOffset,
                                        CUdeviceptr memptr, size_t size,
                                        unsigned long long flags) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  return cuMulticastBindAddr(mcHandle, mcOffset, memptr, size, flags);
}

CUresult CUDAAPI cuMulticastUnbind(CUmemGenericAllocationHandle mcHandle,
                                   CUdevice dev, size_t mcOffset, size_t size) {
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  auto e = flash_drv::lookup_handle(mcHandle);
  if (!e || !e->mc) return CUDA_ERROR_INVALID_HANDLE;
  std::lock_guard<std::mutex> lock(e->mc->mutex);
  auto &v = e->mc->bindings;
  auto it = std::find_if(v.begin(), v.end(), [&](const auto &b) {
    return b.mc_offset == mcOffset && b.size == size;
  });
  if (it == v.end()) return CUDA_ERROR_INVALID_VALUE;
  v.erase(it);
  return CUDA_SUCCESS;
}

// ---- External memory ------------------------------------------------------

CUresult CUDAAPI cuImportExternalMemory(
    CUexternalMemory *extMem_out,
    const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *memHandleDesc) {
  if (!extMem_out || !memHandleDesc) return CUDA_ERROR_INVALID_VALUE;
  if (memHandleDesc->flags & ~CUDA_EXTERNAL_MEMORY_DEDICATED)
    return CUDA_ERROR_INVALID_VALUE;
  if (memHandleDesc->type != CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD)
    return CUDA_ERROR_NOT_SUPPORTED;
  int fd = memHandleDesc->handle.fd;
  size_t size = (size_t)memHandleDesc->size;
  if (fd < 0 || size == 0) return CUDA_ERROR_INVALID_HANDLE;
  struct stat st;
  if (fstat(fd, &st) != 0) return CUDA_ERROR_INVALID_HANDLE;
  if (S_ISREG(st.st_mode) && (size_t)st.st_size < size)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  bool ok = false;
  auto backing = flash_vm::make_mmap_backing(fd, size, true, &ok);
  if (!ok) return CUDA_ERROR_INVALID_HANDLE;
  auto *ext = new CUextMemory_st();
  ext->backing = backing;
  ext->size = size;
  ext->fd = dup(fd);
  *extMem_out = ext;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuExternalMemoryGetMappedBuffer(
    CUdeviceptr *devPtr, CUexternalMemory extMem,
    const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *bufferDesc) {
  if (!devPtr || !extMem || extMem->destroyed || !bufferDesc)
    return CUDA_ERROR_INVALID_VALUE;
  if (bufferDesc->flags != 0) return CUDA_ERROR_INVALID_VALUE;
  size_t offset = (size_t)bufferDesc->offset;
  size_t size = (size_t)bufferDesc->size;
  if (size == 0 || offset + size > extMem->size)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  size_t rounded = (size + flash_drv::kGranularityMin - 1) &
                   ~(flash_drv::kGranularityMin - 1);
  uint64_t va = flash_vm::reserve(0, rounded, flash_drv::kGranularityMin);
  if (!va) return CUDA_ERROR_OUT_OF_MEMORY;
  if (!flash_vm::map_backing(va, rounded, extMem->backing, offset,
                             flash_vm::kAccessReadWrite)) {
    flash_vm::release_reservation(va, rounded);
    return CUDA_ERROR_INVALID_VALUE;
  }
  extMem->buffers.push_back({va, rounded});
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().allocations[va] = rounded;
  }
  *devPtr = va;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuExternalMemoryGetMappedMipmappedArray(
    CUmipmappedArray *mipmap, CUexternalMemory extMem,
    const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC *mipmapDesc) {
  if (!mipmap || !extMem || extMem->destroyed || !mipmapDesc)
    return CUDA_ERROR_INVALID_VALUE;
  if (mipmapDesc->numLevels == 0) return CUDA_ERROR_INVALID_VALUE;
  // The simulator's texture path does not sample mipmapped arrays; hand
  // back a descriptor-carrying handle whose level arrays alias the
  // imported backing so descriptor queries and destruction work.
  struct Mipmapped {
    CUDA_ARRAY3D_DESCRIPTOR desc;
    unsigned levels;
    CUexternalMemory ext;
    size_t offset;
  };
  auto *mm = new Mipmapped{mipmapDesc->arrayDesc, mipmapDesc->numLevels,
                           extMem, (size_t)mipmapDesc->offset};
  *mipmap = (CUmipmappedArray)mm;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDestroyExternalMemory(CUexternalMemory extMem) {
  if (!extMem || extMem->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  extMem->destroyed = true;
  for (auto &b : extMem->buffers) {
    flash_vm::unmap(b.first, b.second);
    flash_vm::release_reservation(b.first, b.second);
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().allocations.erase(b.first);
  }
  extMem->buffers.clear();
  if (extMem->fd >= 0) close(extMem->fd);
  extMem->fd = -1;
  return CUDA_SUCCESS;
}

// ---- External semaphores --------------------------------------------------

CUresult CUDAAPI cuImportExternalSemaphore(
    CUexternalSemaphore *extSem_out,
    const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *semHandleDesc) {
  if (!extSem_out || !semHandleDesc) return CUDA_ERROR_INVALID_VALUE;
  if (semHandleDesc->flags != 0) return CUDA_ERROR_INVALID_VALUE;
  if (semHandleDesc->type != CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD)
    return CUDA_ERROR_NOT_SUPPORTED;
  int fd = semHandleDesc->handle.fd;
  if (fd < 0 || fcntl(fd, F_GETFD) < 0) return CUDA_ERROR_INVALID_HANDLE;
  flash_drv::ensure_init();
  auto *sem = new CUextSemaphore_st();
  sem->fd = dup(fd);
  *extSem_out = sem;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuSignalExternalSemaphoresAsync(
    const CUexternalSemaphore *extSemArray,
    const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS *paramsArray,
    unsigned int numExtSems, CUstream stream) {
  if (!extSemArray || !paramsArray || numExtSems == 0)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  if (stream) stream->synchronize();
  GPGPU_Context()->synchronize();
  for (unsigned i = 0; i < numExtSems; i++) {
    CUexternalSemaphore sem = extSemArray[i];
    if (!sem || sem->destroyed) return CUDA_ERROR_INVALID_HANDLE;
    if (paramsArray[i].flags != 0) return CUDA_ERROR_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(sem->mutex);
    sem->value = std::max(sem->value,
                            (uint64_t)paramsArray[i].params.fence.value);
    sem->cv.notify_all();
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuWaitExternalSemaphoresAsync(
    const CUexternalSemaphore *extSemArray,
    const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS *paramsArray,
    unsigned int numExtSems, CUstream stream) {
  if (!extSemArray || !paramsArray || numExtSems == 0)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  (void)stream;
  for (unsigned i = 0; i < numExtSems; i++) {
    CUexternalSemaphore sem = extSemArray[i];
    if (!sem || sem->destroyed) return CUDA_ERROR_INVALID_HANDLE;
    if (paramsArray[i].flags != 0) return CUDA_ERROR_INVALID_VALUE;
    uint64_t want = paramsArray[i].params.fence.value;
    std::unique_lock<std::mutex> lock(sem->mutex);
    sem->cv.wait(lock, [&] { return sem->value >= want || sem->destroyed; });
    if (sem->destroyed && sem->value < want) return CUDA_ERROR_INVALID_HANDLE;
  }
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDestroyExternalSemaphore(CUexternalSemaphore extSem) {
  if (!extSem || extSem->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  {
    std::lock_guard<std::mutex> lock(extSem->mutex);
    extSem->destroyed = true;
  }
  extSem->cv.notify_all();
  if (extSem->fd >= 0) close(extSem->fd);
  extSem->fd = -1;
  return CUDA_SUCCESS;
}

// ---- Green contexts -------------------------------------------------------

static void fill_sm_resource(CUdevResource *resource, unsigned sm_count) {
  std::memset(resource, 0, sizeof(*resource));
  resource->type = CU_DEV_RESOURCE_TYPE_SM;
  resource->sm.smCount = sm_count;
}
CUresult CUDAAPI cuDeviceGetDevResource(CUdevice device,
                                        CUdevResource *resource,
                                        CUdevResourceType type) {
  if (!resource) return CUDA_ERROR_INVALID_VALUE;
  if (device != 0) return CUDA_ERROR_INVALID_DEVICE;
  if (type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_VALUE;
  fill_sm_resource(resource, flash_drv::sm_count());
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxGetDevResource(CUcontext hCtx, CUdevResource *resource,
                                     CUdevResourceType type) {
  if (!resource) return CUDA_ERROR_INVALID_VALUE;
  if (type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_VALUE;
  if (!flash_drv::valid_context(hCtx)) return CUDA_ERROR_INVALID_CONTEXT;
  unsigned count = flash_drv::sm_count();
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    auto it = flash_drv::state().contexts.find(hCtx);
    if (it != flash_drv::state().contexts.end() && it->second.green)
      count = it->second.green->sm_count;
  }
  fill_sm_resource(resource, count);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxGetDevResource(CUgreenCtx hCtx,
                                          CUdevResource *resource,
                                          CUdevResourceType type) {
  if (!resource) return CUDA_ERROR_INVALID_VALUE;
  if (type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_VALUE;
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  fill_sm_resource(resource, hCtx->sm_count);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevSmResourceSplitByCount(CUdevResource *result,
                                             unsigned int *nbGroups,
                                             const CUdevResource *input,
                                             CUdevResource *remaining,
                                             unsigned int flags,
                                             unsigned int minCount) {
  if (!nbGroups || !input) return CUDA_ERROR_INVALID_VALUE;
  if (input->type != CU_DEV_RESOURCE_TYPE_SM) return CUDA_ERROR_INVALID_VALUE;
  if (flags & ~(unsigned)(CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING |
                          CU_DEV_SM_RESOURCE_SPLIT_MAX_POTENTIAL_CLUSTER_SIZE))
    return CUDA_ERROR_INVALID_VALUE;
  unsigned total = input->sm.smCount;
  if (minCount == 0 || minCount > total) return CUDA_ERROR_INVALID_VALUE;
  unsigned groups = total / minCount;
  if (!result) {  // query mode
    *nbGroups = groups;
    return CUDA_SUCCESS;
  }
  if (*nbGroups == 0) return CUDA_ERROR_INVALID_VALUE;
  unsigned n = std::min(*nbGroups, groups);
  unsigned used = 0;
  for (unsigned i = 0; i < n; i++) {
    // Last group absorbs the remainder so counts sum to the input.
    unsigned count = (i + 1 == n) ? (total - used) : minCount;
    fill_sm_resource(&result[i], count);
    used += count;
  }
  *nbGroups = n;
  if (remaining) fill_sm_resource(remaining, total - used);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevResourceGenerateDesc(CUdevResourceDesc *phDesc,
                                           CUdevResource *resources,
                                           unsigned int nbResources) {
  if (!phDesc || !resources || nbResources == 0)
    return CUDA_ERROR_INVALID_VALUE;
  unsigned total = 0;
  for (unsigned i = 0; i < nbResources; i++) {
    if (resources[i].type != CU_DEV_RESOURCE_TYPE_SM)
      return CUDA_ERROR_INVALID_VALUE;
    total += resources[i].sm.smCount;
  }
  if (total == 0 || total > flash_drv::sm_count())
    return CUDA_ERROR_INVALID_VALUE;
  auto *desc = new CUdevResourceDesc_st();
  desc->sm_count = total;
  *phDesc = desc;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxCreate(CUgreenCtx *phCtx, CUdevResourceDesc desc,
                                  CUdevice dev, unsigned int flags) {
  if (!phCtx || !desc) return CUDA_ERROR_INVALID_VALUE;
  if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
  if (flags & ~(unsigned)CU_GREEN_CTX_DEFAULT_STREAM)
    return CUDA_ERROR_INVALID_VALUE;
  flash_drv::ensure_init();
  auto *green = new CUgreenCtx_st();
  green->device = dev;
  green->sm_count = desc->sm_count;
  green->flags = flags;
  green->context = new CUctx_st(flash_drv::primary_context()->get_device());
  {
    std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
    flash_drv::state().contexts[green->context].green = green;
    flash_drv::state().primary_refcount++;  // retained until destroy
  }
  if (flags & CU_GREEN_CTX_DEFAULT_STREAM)
    green->default_stream = flash_drv::make_stream(0, 0, green);
  *phCtx = green;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxDestroy(CUgreenCtx hCtx) {
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  hCtx->destroyed = true;
  auto &stack = flash_drv::ctx_stack();
  stack.erase(std::remove(stack.begin(), stack.end(), hCtx->context),
              stack.end());
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().contexts.find(hCtx->context);
  if (it != flash_drv::state().contexts.end()) it->second.destroyed = true;
  if (flash_drv::state().primary_refcount > 0)
    flash_drv::state().primary_refcount--;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuCtxFromGreenCtx(CUcontext *pContext, CUgreenCtx hCtx) {
  if (!pContext) return CUDA_ERROR_INVALID_VALUE;
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  *pContext = hCtx->context;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxStreamCreate(CUstream *phStream, CUgreenCtx greenCtx,
                                        unsigned int flags, int priority) {
  if (!phStream) return CUDA_ERROR_INVALID_VALUE;
  if (!greenCtx || greenCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  if (flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
  *phStream = flash_drv::make_stream(flags, priority, greenCtx);
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamGetGreenCtx(CUstream hStream, CUgreenCtx *phCtx) {
  if (!phCtx) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lock(flash_drv::state().mutex);
  auto it = flash_drv::state().streams.find(hStream);
  *phCtx = it == flash_drv::state().streams.end() ? nullptr : it->second.green;
  return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGreenCtxRecordEvent(CUgreenCtx hCtx, CUevent hEvent) {
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  return cuEventRecord(hEvent, hCtx->default_stream);
}

CUresult CUDAAPI cuGreenCtxWaitEvent(CUgreenCtx hCtx, CUevent hEvent) {
  if (!hCtx || hCtx->destroyed) return CUDA_ERROR_INVALID_HANDLE;
  return cuStreamWaitEvent(hCtx->default_stream, hEvent, 0);
}

}  // extern "C"
#include "cuda_device_exec_remainder.inc"
#include "cuda_memory_batch_remainder.inc"
#include "cuda_graph_stream_graphics_remainder.inc"
#include "cuda_logs.inc"
#include "cu_coredump.inc"
#include "cuda_array_sparse.inc"
#include "cuda_external.inc"
#include "cuda_mempool_remainder.inc"
