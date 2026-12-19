# CUDA IPC and stream memory attachment

Implemented entry points:

- Runtime: `cudaIpcGetMemHandle`, `cudaIpcOpenMemHandle`,
  `cudaIpcCloseMemHandle`, `cudaIpcGetEventHandle`,
  `cudaIpcOpenEventHandle`, `cudaStreamAttachMemAsync` (previously missing).
- Driver: `cuIpcGetMemHandle`, `cuIpcOpenMemHandle`, `cuIpcCloseMemHandle`,
  `cuIpcGetEventHandle`, `cuIpcOpenEventHandle`, `cuStreamAttachMemAsync`
  (including the `_ptsz` form), plus the allocation/event/stream glue they
  depend on (`cuMemAlloc`, `cuMemAllocPitch`, `cuMemFree`, `cuEventCreate`,
  `cuEventRecord`, `cuEventQuery`, `cuEventSynchronize`, `cuEventDestroy`,
  `cuEventElapsedTime`, `cuStreamCreate`, `cuStreamDestroy`,
  `cuStreamSynchronize`, `cuStreamQuery`, `cuStreamWaitEvent` and their
  `_ptsz` forms). The glue shares one allocation/event/stream registry
  across the runtime and driver APIs, so an allocation, event, or stream
  created through either API validates, attaches, and frees through the
  other; bogus, stale, and double-freed/destroyed handles fail closed
  instead of being dereferenced.

## Semantics

The simulator keeps all device state — functional memory, events, streams —
inside one host process. An IPC handle therefore carries the exporting pid
and a random per-process nonce, a kind tag, and a checksum over the 64-byte
opaque handle:

- Opening a handle in the exporting process works. A memory mapping aliases
  the original allocation in the single simulated address space and is
  reference-counted: each open needs its own close, and freeing the
  allocation while a mapping is open is rejected instead of silently
  invalidating the mapping. An imported event is a distinct handle that
  shares the exported event's completion state, so recording or waiting
  through either handle is observed through the other; destroying the
  imported handle leaves the exported event usable.
- Opening a handle in another process — including a forked child, whose
  simulator state is a diverging copy — fails closed
  (`cudaErrorNotSupported` / `CUDA_ERROR_MAP_FAILED`). Cross-process sharing
  would require shared functional-memory backing and coherence with the
  timing model, which does not exist; aliasing the same numeric address in
  another process would silently touch unrelated simulated memory.
- Corrupt, zeroed, wrong-kind, interior-pointer, host-pointer, and stale
  (freed allocation / destroyed event) handles are rejected. Exporting an
  event requires `cudaEventInterprocess | cudaEventDisableTiming`
  (`CU_EVENT_INTERPROCESS | CU_EVENT_DISABLE_TIMING`); elapsed-time queries
  on disable-timing events are errors. Unknown flag bits are rejected
  everywhere instead of ignored, and output parameters are nulled on
  failure.

`cudaStreamAttachMemAsync` / `cuStreamAttachMemAsync` validate the flag
(exactly one of global/host/single), the stream (a stream this process
created, or a default stream), and the target: managed allocations and
host-accessible pageable regions are attachable, tracked device-only
allocations and freed allocations are not, and a pageable region needs an
explicit non-wrapping length. The association change is enqueued as a
stream operation, so it is ordered against kernels and copies in the same
stream; destroying a stream drops its single-stream associations. There is
no page migration to model in a single-device functional memory, so the
association is recorded state rather than a data movement.

Managed allocation composes with the managed-memory implementation:
`cudaMallocManaged` / `cuMemAllocManaged` register the allocation as
managed, so stream attachment accepts it (a zero length attaches the whole
allocation), IPC export rejects it, and freeing it through either API
retires the registration so a second free and any later attach fail closed.
`cuMemAllocManaged` validates its flags (`CU_MEM_ATTACH_GLOBAL` or
`CU_MEM_ATTACH_HOST`) and nulls its output on failure.

Coverage: `tests/src/integration/cuda_ipc_stream_attach_test.cu` (runtime
and driver round trips, refcounted close, shared event state, stream-ordered
attach, and the fail-closed validation cases above), registered for sm90,
sm100, and sm120.
