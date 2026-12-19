# TCGen05 Support

This directory contains the functional and execution-driven TCGen05/TMEM
support for Blackwell PTX execution.

Current scope:

- `cta_group::1` and `cta_group::2` (CTA-pair) operation for
  `.kind::f16`/`.kind::tf32` MMA, CP and shift: both CTAs' Tensor
  Memory is touched; the pair halves of A (rows), B (columns),
  D (rows) and the sparsity metadata are gathered from / written to
  each CTA at the same descriptor/TMEM offsets. Alloc validates the
  CTA pair; dealloc/relinquish act on the issuing CTA (one warp per
  CTA issues them). The narrow and block-scaled kinds and the
  `.ws`/collector forms are `cta_group::1` only.
- Dense and sparse (`.sp`) `.kind::f16` MMA (f16/bf16 inputs, f16 or
  f32 accumulator, 2:4 sparsity) and `.kind::tf32` MMA (tf32 inputs,
  f32 accumulator, 1:2 sparsity), including the PTX datapath layouts
  A/B/C/D/F, sparsity-metadata TMEM layout and selector,
  disable-output-lane masks and scale-input-d.
- Warp-specialized (`.ws`) `.kind::f16` MMA and collector buffers
  (`::fill`/`::use`/`::lastuse`/`::discard`, A-stationary plain form
  and B-stationary `.ws` form), gathered linearized as that model was
  built and tested.
- Dense `.kind::f8f6f4` MMA (E4M3/E5M2/E3M2/E2M3/E2M1 inputs, mixed
  A/B formats, negate, f32 accumulator, K=32) and `.kind::i8` MMA
  (s8/u8 inputs, s32 accumulator, optional saturation, K=32).
- Dense block-scaled MMA: `.kind::mxf8f6f4` (UE8M0 scales,
  `.scale_vec::1X`/`.block32`, K=32), `.kind::mxf4` (E2M1, UE8M0,
  `.scale_vec::2X`/`.block32`, K=64) and `.kind::mxf4nvf4` (E2M1,
  UE4M3 scales with `.scale_vec::4X`/`.block16`, or UE8M0 with
  `.scale_vec::2X`/`.block32` or `.scale_vec::4X`/`.block16`, K=64).
  Scale factors are read from TMEM in the PTX scale-factor layout
  (32 lanes per subpartition, SFA_ID/SFB_ID byte sub-columns).
- Shared-memory operands are gathered through the matrix descriptor
  in the PTX canonical layouts (no-swizzle and 32B/64B/128B swizzle,
  LBO/SBO, K-major and MN-major for f16/tf32; K-major core-matrix
  layout for the narrow kinds). A descriptor with no swizzle and
  zero LBO/SBO selects the linearized gather the sparse/CTA-pair
  model was built and tested against; `.ws`/collector forms always
  gather linearized.
- TMEM allocation, deallocation, register load/store, and accumulator storage.
- `tcgen05.cp` for all data-movement shapes, including multicast
  (`.warpx2::02_13`, `.warpx2::01_23`, `.warpx4`, replicated across the
  128 TMEM lanes) and optional decompression (`.b8x16.b6x16_p32`,
  `.b8x16.b4x16_p64`: sub-byte elements widened into byte containers,
  padding ignored). Illegal shape/multicast/format combinations abort
  with the violated constraint named. The shared-memory source gather
  remains linearized, as for MMA operands.
- Parsing and validation for the TCGen05 instruction family; functional
  support is limited to the variants described here.
- A per-SM asynchronous timing unit with thread-stream MMA/CP/shift ordering,
  warp-stream LD/ST waits, commit-to-mbarrier completion, issue intervals,
  queue backpressure, and timing statistics.
- MMA service time derived from decoded `2*M*N*K` work (logical K for
  sparse; charged to the issuing SM only for `cta_group::2`). The B200
  config uses 8192 FLOP/SM-cycle, a one-cycle issue interval, and a 160-cycle
  completion tail. These combine a counter-informed service rate with an
  effective completion overhead; they do not establish timing accuracy for
  every TCGen05 variant. Narrow and block-scaled kinds reuse the same
  work-based service time; their relative throughput is not calibrated.

Model limits:

- MMA completion uses a fixed tail. The asynchronous queue depth is
  configurable; `0` leaves it unlimited, as in the B200 configuration.
- CP/shift timing uses configurable tables with provisional one-cycle
  defaults. LD/ST timing combines per-width tables with a register-file
  drain floor (`-gpgpu_tcgen05_ldst_rf_bytes_per_cycle`, 512 B/cycle in
  the B200 config), so x64/x128 register vectors occupy the register
  file proportionally longer and `tcgen05.wait::ld/st` drains on that
  completion. The rate is provisional, not measured.
- `tcgen05.mma` kind/M/N/K and `tcgen05.ld/st` shape/.num/register-vector
  combinations are validated against the PTX shape tables; illegal
  combinations abort with the violated constraint, and PTX-legal but
  unimplemented variants (below) abort as unsupported instead of
  executing as dense `kind::f16`.
- TMEM banking and contention are not modeled. LD/ST share the tensor-pipeline
  and register-file infrastructure; there is no independent TMEM byte-rate
  knob.

Unsupported execution variants (parsed where noted, then rejected
fail-closed with a named message rather than approximated):

- `.ashift`, sparse or `cta_group::2` narrow/block-scaled MMA, sparse
  or `cta_group::2` `.ws`/collector MMA, the mxf4 K=96 form, MN-major
  (transposed) narrow operands, narrow A operand in TMEM, and the
  128B-with-32B-atomicity shared swizzle mode for MMA operands.
- `.kind::ti16` and `tcgen05.ld.red` (sm_107-family / sm_101a+sm_103a
  only, not sm_100).
