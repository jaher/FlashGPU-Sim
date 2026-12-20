# TCGen05 Support

This directory contains the functional and execution-driven TCGen05/TMEM
support for Blackwell PTX execution.

Current scope:

- `cta_group::1` and `cta_group::2` (CTA-pair) operation for every
  plain MMA kind below, plus CP and shift: both CTAs' Tensor Memory
  is touched; the pair halves of A (rows), B (columns), D (rows),
  sparsity metadata, scale-A (rows) and scale-B (columns) are
  gathered from / written to each CTA at the same descriptor/TMEM
  offsets. Alloc validates the CTA pair; dealloc/relinquish act on
  the issuing CTA (one warp per CTA issues them). The `.ws`/collector
  forms are `cta_group::1` only.
- Dense and sparse (`.sp`) MMA for all sm_100 kinds, with the PTX
  datapath layouts A/B/C/D/F and Table 38 shapes (non-block:
  cta_group::1 M=64/128, N step 8; cta_group::2 M=128/256, N step 16;
  i8 cta_group::1 N in {8,16,24,32,48,...,256} and cta_group::2 N step
  32; block-scaled: cta_group::1 M=128, cta_group::2 dense M=128/256
  but sparse M=256 only, N steps 8/16):
  - `.kind::f16` (f16/bf16 inputs, f16 or f32 accumulator, 2:4
    sparsity, sparsity selector 0/1) and `.kind::tf32` (tf32 inputs,
    f32 accumulator, 1:2 sparsity, selector 0/1), including
    disable-output-lane masks and scale-input-d (PTX-legal only for
    these two kinds).
  - `.kind::f8f6f4` (E4M3/E5M2/E3M2/E2M3/E2M1 inputs, mixed A/B
    formats, negate, f16 or f32 accumulator, dense K=32 / sparse
    2:4 K=64) and `.kind::i8` (s8/u8 inputs, s32 accumulator,
    optional saturation, dense K=32 / sparse 2:4 K=64), including
    disable-output-lane masks. The sparsity selector must be zero
    for these kinds (all metadata columns are selected).
  - Block-scaled `.kind::mxf8f6f4` (UE8M0 scales,
    `.scale_vec::1X`/`.block32`, dense K=32 / sparse 2:4 K=64),
    `.kind::mxf4` (E2M1, UE8M0, `.scale_vec::2X`/`.block32`, dense
    K=64 / sparse 4:8-in-pairs K=128) and `.kind::mxf4nvf4` (E2M1,
    UE4M3 scales with `.scale_vec::4X`/`.block16`, or UE8M0 with
    `.scale_vec::2X`/`.block32` or `.scale_vec::4X`/`.block16`, dense
    K=64 / sparse K=128). The block-scaled form takes
    `[scale-A-tmem], [scale-B-tmem], enable-input-d` after idesc and
    has no disable-output-lane or scale-input-d operand. Scale
    factors are read from TMEM in the PTX scale-factor layout (32
    lanes per subpartition, SFA_ID/SFB_ID byte sub-columns); the
    scale-vector count does not double when sparse K doubles, so each
    scale covers twice as many logical K elements as in the dense
    form (`.block32`/`.block16` resolve against the dense K extent).
    Dense mxf4/mxf4nvf4 also execute at K=96 (idesc bit 31 set, bit 3
    clear), which exists only on sm_103a/sm_107a: it executes only
    when the simulated compute capability is 10.3/10.7 and is
    rejected with an explicit message on sm_100a (B200), never
    silently accepted; the K=96 encoding is dense-only (`cta_group::2`
    requires M=256). At K=96 `.block32` consumes 3 scale factors per
    row and `.block16` consumes 6; `.scale_vec::NX` qualifiers are
    gated to `sm_100a` and rejected on `sm_103a`, and `.kind::i8` is
    rejected on `sm_103a` (warp-level IMMA remains legal). An omitted
    scale-vectorsize qualifier defaults to `.block32` (3X at K=96).
    SFA_ID/SFB_ID legality: any ID for 1X/3X, 0 or 2 for 2X/6X, 0 for
    4X, including the column-group spill of the 3X/6X forms. Shared
    matrix descriptors also support `sm_103a` bit-52 absolute
    leading-dimension byte addressing (`swizzle_mode == 2`,
    `base_offset == 0`, K=48B two-chunk 128B swizzle), rejected on
    earlier compute capabilities.
- Sparsity metadata: 8 chunks/row for f16/tf32 in the
  selector-chosen TMEM column; 16 chunks/row for narrow/block-scaled
  kinds across two TMEM columns (selector assumed zero), with the
  same lane/bit pattern per column. Indices outside the PTX
  meaningful set fail closed.
- Warp-specialized (`.ws` / `.ws.sp`) weight-stationary MMA
  (`cta_group::1` only, kinds f16/tf32/f8f6f4/i8, M=32/64/128, dense
  N=64/128/256, sparse N=64/128; datapath layouts D/E/G with
  per-segment A tiles when A is in TMEM), collector buffers
  (`.collector::a::{fill,use,lastuse,discard}` non-.ws,
  `.collector::b0..b3::...` .ws; kind/shape/type checked on use),
  the nonzero zero-column-mask descriptor (submask generation,
  column shift into physical B columns, enable bit 0 = all-zero
  mask), and idesc bits 30-31 maximum B-reuse shift (0/8/16/32,
  rejected outside .ws). Collector B stores the logical B after the
  fill's shift/mask; a use must present the same shift/mask, and its
  column shift must not exceed the idesc maximum B-reuse shift.
- `.ashift` on the A-in-TMEM convolution forms (`mma`/`mma.sp`,
  kinds f16/tf32/f8f6f4/i8, M=128/256; illegal with
  `.collector::a::use`/`::fill`). PTX does not state the vacated
  first row's value or whether TMEM itself is modified, and no
  CUTLASS/hardware reference was found; the simulator assumption is
  that the effective A row 0 is zero, row i takes old row i-1, the
  last row of each CTA's TMEM is dropped (per-CTA boundary for
  M=256 / cta_group::2), and TMEM is not modified. Sparse .ashift
  shifts the packed A rows before metadata expansion (metadata of
  the destination row).
- Shared-memory operands are gathered through the matrix descriptor
  in the PTX canonical layouts (no-swizzle and 32B/64B/128B swizzle,
  LBO/SBO, K-major and MN-major for f16/tf32; K-major core-matrix
  layout for the narrow kinds). A descriptor with no swizzle and
  zero LBO/SBO selects the linearized gather the sparse/CTA-pair
  model was built and tested against. With a zero-column-mask
  shift, the B descriptor is assumed to describe the physical
  (shifted) columns.
- MN-major (transposed) narrow operands are supported for 8-bit
  formats only (`.kind::f8f6f4`/`.kind::mxf8f6f4` E4M3/E5M2 and
  `.kind::i8`, transpose A and/or B, same swizzle modes; 8-bit
  transpose B requires N=16..256 step 16 for cta_group::1, step 32
  for cta_group::2); sub-byte transpose and mxf4 transpose are
  illegal and rejected.
- The A operand may be a shared-memory descriptor or a TMEM address
  in every plain form (dense/sparse, block-scaled or not). A in TMEM
  is row-major on datapath lanes, K packed into 32-bit columns (f16
  2/word, tf32 1/word, narrow byte-container kinds 4/word, mxf4
  kinds 8 E2M1/word); transpose-A with A in TMEM is not a PTX form
  and is rejected.
- TMEM allocation, deallocation, register load/store, and accumulator
  storage.
- `tcgen05.cp` for all data-movement shapes, including multicast
  (`.warpx2::02_13`, `.warpx2::01_23`, `.warpx4`, replicated across
  the 128 TMEM lanes) and optional decompression (`.b8x16.b6x16_p32`,
  `.b8x16.b4x16_p64`: sub-byte elements widened into byte containers,
  padding ignored). Illegal shape/multicast/format combinations abort
  with the violated constraint named. The shared-memory source gather
  remains linearized, as for MMA operands.
- Parsing and validation for the TCGen05 instruction family; functional
  support is limited to the variants described here. Illegal shapes,
  reserved descriptor bits, selector violations and wrong operand
  forms abort with a named message rather than executing silently.
- A per-SM asynchronous timing unit with thread-stream MMA/CP/shift
  ordering, warp-stream LD/ST waits, commit-to-mbarrier completion,
  issue intervals, queue backpressure, and timing statistics.
- MMA service time derived from decoded `2*M*N*K` work (logical K for
  sparse; charged to the issuing SM only for `cta_group::2`). The
  B200 config uses 8192 FLOP/SM-cycle, a one-cycle issue interval, and
  a 160-cycle completion tail. These combine a counter-informed
  service rate with an effective completion overhead; they do not
  establish timing accuracy for every TCGen05 variant. Narrow and
  block-scaled kinds reuse the same work-based service time; their
  relative throughput is not calibrated.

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

- Collector buffers with block-scaled kinds, `.ws` block-scaled or
  `cta_group::2` forms (no PTX form / `cta_group::1` only),
  disable-output-lane masks in `.ws` forms, unnumbered
  `.collector::b::` (sm_107-family), the mxf4 K=128 form, UE5M3
  scale type, the 128-lane scale-factor layout, the
  leading-dimension absolute-address shared-descriptor mode, and
  the 128B-with-32B-atomicity shared swizzle mode for MMA operands.
  The .ws.sp sparsity-metadata TMEM layout is modeled
  segment-locally and the narrow/block-scaled sparse metadata
  chunks 8-15 in the next TMEM column; neither mapping is
  PTX-figure-verified.
- `.kind::ti16` (sm_107-family only).

`tcgen05.ld.red` (PTX 8.8, sm_103f/sm_103a) executes: `.32x32b` /
`.16x32bx2` shapes, `.x2` or more, `.min`/`.max` over `.f32`
(optional `.abs`/`.NaN`, signed-zero ordered) / `.u32` / `.s32`,
reducing across the loaded columns of each lane into the scalar
`redval` operand. On sm_100a/sm_100f it fails closed by name.
