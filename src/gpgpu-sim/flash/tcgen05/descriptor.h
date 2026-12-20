#ifndef FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
#define FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H

#include <cstdint>
#include <string>
#include <vector>

namespace flash_gpgpu_sim {

enum tcgen05_mma_type_field_t {
  TCGEN05_MMA_TYPE_FIELD_F16 = 0,
  TCGEN05_MMA_TYPE_FIELD_ONE = 1,
  TCGEN05_MMA_TYPE_FIELD_TF32 = 2,
};

// MMA kinds with a functional implementation.  The numeric values are
// local to the simulator; they do not encode any PTX/SASS field.
enum tcgen05_mma_kind_t {
  TCGEN05_MMA_KIND_F16 = 0,
  TCGEN05_MMA_KIND_F8F6F4 = 1,
  TCGEN05_MMA_KIND_I8 = 2,
  TCGEN05_MMA_KIND_MXF8F6F4 = 3,
  TCGEN05_MMA_KIND_MXF4 = 4,
  TCGEN05_MMA_KIND_MXF4NVF4 = 5,
  TCGEN05_MMA_KIND_TF32 = 6,
  TCGEN05_MMA_KIND_UNKNOWN = 7,
};

// atype/btype encodings for .kind::f8f6f4 and .kind::mxf8f6f4
// (PTX ISA, instruction descriptor tables for tcgen05.mma).
enum tcgen05_narrow_format_t {
  TCGEN05_NARROW_FORMAT_E4M3 = 0,
  TCGEN05_NARROW_FORMAT_E5M2 = 1,
  TCGEN05_NARROW_FORMAT_E2M3 = 3,
  TCGEN05_NARROW_FORMAT_E3M2 = 4,
  TCGEN05_NARROW_FORMAT_E2M1 = 5,
};

// atype/btype encoding for .kind::mxf4 / .kind::mxf4nvf4.  This is a
// different namespace from the f8f6f4 encoding above even though both
// name E2M1; keeping them separate prevents decoding a descriptor
// with the wrong kind.
enum tcgen05_mxf4_format_t {
  TCGEN05_MXF4_FORMAT_E2M1 = 1,
};

// atype/btype encodings for .kind::i8.
enum tcgen05_i8_format_t {
  TCGEN05_I8_FORMAT_U8 = 0,
  TCGEN05_I8_FORMAT_S8 = 1,
};

// Scale-factor type field (bit 23) for block-scaled kinds.
enum tcgen05_scale_format_t {
  TCGEN05_SCALE_FORMAT_UE4M3 = 0,
  TCGEN05_SCALE_FORMAT_UE8M0 = 1,
};

// The .scale_vectorsize qualifier as written in PTX.  This is not
// the same as the number of scale factors consumed per operand row:
// .block32/.block16 name the K extent covered by one scale factor,
// so at K=96 they consume 3 (block32) or 6 (block16) scale factors
// per row, while .scale_vec::2X/.scale_vec::4X always consume 2 or
// 4 and each scale factor then covers K/2 or K/4 elements (PTX ISA
// Table 68).  The decoder resolves a qualifier plus the descriptor
// K field into tcgen05_mma_descriptor_t::scale_vec.
enum tcgen05_scale_qualifier_t {
  TCGEN05_SCALE_QUALIFIER_VEC_1X = 0,
  TCGEN05_SCALE_QUALIFIER_VEC_2X = 1,
  TCGEN05_SCALE_QUALIFIER_VEC_4X = 2,
  TCGEN05_SCALE_QUALIFIER_BLOCK16 = 3,
  TCGEN05_SCALE_QUALIFIER_BLOCK32 = 4,
};

struct tcgen05_shared_descriptor_t {
  uint32_t start_address;
  uint32_t leading_dimension_byte_offset;
  uint32_t stride_dimension_byte_offset;
  uint8_t fixed_constant;
  uint8_t base_offset;
  bool leading_dimension_absolute;
  uint8_t swizzle_mode;
};

struct tcgen05_mma_descriptor_t {
  tcgen05_mma_kind_t kind = TCGEN05_MMA_KIND_F16;
  unsigned cta_group = 1;
  bool sparse = false;
  uint8_t sparsity_selector = 0;
  bool saturate = false;
  // D type field: 0 = f16 (kind::f16 only), 1 = f32, 2 = s32 (kind::i8).
  // Every decoder sets it from the idesc; the default is the common f32.
  uint8_t d_type = 1;
  uint8_t a_type = 0;
  uint8_t b_type = 0;
  bool negate_a = false;
  bool negate_b = false;
  bool transpose_a = false;
  bool transpose_b = false;
  // Block-scaled kinds only.  scale_vec is the effective number of
  // scale factors per operand row after resolving the qualifier
  // against K: 1, 2, 3, 4 or 6 (3 and 6 only from .block32/.block16
  // at K=96).  It stays 0 for non-block-scaled kinds.
  uint8_t a_scale_factor_id = 0;
  uint8_t b_scale_factor_id = 0;
  uint8_t scale_format = TCGEN05_SCALE_FORMAT_UE8M0;
  uint32_t scale_vec = 0;
  uint32_t m = 0;
  uint32_t n = 0;
  uint32_t k = 0;
  // .ws (weight-stationary) form and its idesc bits 30-31 maximum
  // B-reuse shift (0/8/16/32 columns; zero outside .ws).
  bool ws = false;
  uint32_t max_b_reuse_shift = 0;
};


enum tcgen05_ldst_shape_kind_t {
  TCGEN05_LDST_SHAPE_16X64B,
  TCGEN05_LDST_SHAPE_16X128B,
  TCGEN05_LDST_SHAPE_16X256B,
  TCGEN05_LDST_SHAPE_32X32B,
  TCGEN05_LDST_SHAPE_16X32BX2,
  TCGEN05_LDST_SHAPE_UNKNOWN
};

const char *tcgen05_mma_kind_name(tcgen05_mma_kind_t kind);
// Dense K for the kind (sparse doubles it); 0 for an unknown kind.
uint32_t tcgen05_mma_dense_k(tcgen05_mma_kind_t kind);
// nullptr when (kind, cta_group, sparse, M, N, K) is a PTX-legal dense or
// sparse tcgen05.mma shape; otherwise a
// static string naming the violated constraint. Legality is not the same
// as simulator support. This all-kinds overload (with K) is the handler's
// pre-dispatch check for the non-block kinds; the descriptor decoders
// additionally apply the 5-argument Table 38 overload below.  Sparse
// block-scaled cta_group::2 is M=256 only; dense mxf4 K=96 is the
// sm_103a/sm_107a form (the block decoder gates it on compute
// capability).
const char *tcgen05_mma_shape_error_with_k(tcgen05_mma_kind_t kind,
                                           unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n,
                                    uint32_t k);
// b32 registers per thread for a tcgen05.ld/st shape x .num combination,
// or 0 when the combination is not PTX-legal (vector would exceed the
// 128-register-per-thread limit).
unsigned tcgen05_ldst_registers_per_thread(tcgen05_ldst_shape_kind_t shape,
                                           unsigned num);
// nullptr when shape/.num/vector length agree; otherwise a static string
// naming the violated constraint.
const char *tcgen05_ldst_shape_error(tcgen05_ldst_shape_kind_t shape, unsigned num,
                                     unsigned vector_nelem);

tcgen05_shared_descriptor_t tcgen05_decode_shared_descriptor(uint64_t desc);

// Shared-memory byte address of matrix element (mn, k) described by desc,
// following the PTX ISA canonical layouts for tcgen05 shared-memory
// matrices. mn_major selects MN-major (transpose bit set) vs K-major.
// element_bytes is the operand element size (16 selects 128-bit elements,
// as used by tcgen05.cp). k is counted in elements.
uint32_t tcgen05_shared_matrix_address(const tcgen05_shared_descriptor_t &desc,
                                       uint32_t mn, uint32_t k, bool mn_major,
                                       uint32_t element_bytes);
// Decode a .kind::f8f6f4 or .kind::i8 instruction descriptor
// (PTX ISA Table 42 layout, shared with .kind::f16/.kind::tf32),
// dense or sparse (.sp, 2:4, logical K=64), cta_group::1 or ::2,
// and the .ws form (cta_group::1, M=32/64/128, N=64/128/256 dense
// or N=64/128 sparse).  The sparsity selector must be zero.
tcgen05_mma_descriptor_t
tcgen05_decode_narrow_mma_descriptor(uint32_t idesc, unsigned cta_group,
                                     tcgen05_mma_kind_t kind,
                                     bool sparse = false, bool ws = false,
                                     unsigned compute_capability = 100);

// Decode a block-scaled instruction descriptor (.kind::mxf8f6f4,
// .kind::mxf4 or .kind::mxf4nvf4; PTX ISA Tables 43/44), dense or
// sparse (.sp: mxf8f6f4 2:4 K=64, mxf4/mxf4nvf4 4:8-in-pairs
// K=128), cta_group::1 or ::2 (sparse ::2 is M=256 only).  The
// scale-vector count does not double when sparse K doubles: the
// qualifier is resolved against the dense K extent.  The qualifier is
// the .scale_vectorsize as written; the decoder validates it
// against the kind, scale type and the K field (dense K=64 or K=96
// for the mxf4 kinds, K=96 being the sm_103a/sm_107a form encoded
// by idesc bit 31 with bit 3 clear) and records the effective
// scale-factor count in the returned descriptor's scale_vec.
// compute_capability is major*10+minor of the simulated device
// (100 for B200/sm_100a, the default): the mxf4 K=96 form does not
// exist on sm_100a and is rejected there rather than silently
// executed; it executes only for 103 (sm_103a) or 107 (sm_107a).
tcgen05_mma_descriptor_t tcgen05_decode_block_scaled_mma_descriptor(
    uint32_t idesc, unsigned cta_group, tcgen05_mma_kind_t kind,
    tcgen05_scale_qualifier_t scale_qualifier,
    unsigned compute_capability = 100, bool sparse = false);

// Element width in bits for an f8f6f4/mxf8f6f4 format field.
uint32_t tcgen05_narrow_format_bits(uint8_t format);
bool tcgen05_narrow_format_supported(uint8_t format);

// Shared-memory byte address of one 16-byte chunk of a K-major narrow
// operand.  matrix_row is the M (A) or N (B) index, packed_k_byte is
// the byte offset along K of the chunk start (multiple of 16), and
// row_bytes is the packed K extent of one row in bytes, used only to
// derive default strides when the descriptor leaves them zero.
// Supported swizzle modes are none (0), 128B (2), 64B (4) and
// 32B (6); the 128B-with-32B-atomicity mode (1) is rejected: PTX
// reserves it for transposed 32-bit (tf32) operands, and transposed
// 8-bit operands must not use it.  The swizzle XOR is applied to
// the address within its repeat period (as in the wgmma model), so
// a start address that is not period-aligned swizzles the way the
// address-based hardware pattern does; the descriptor base-offset
// field is not consulted.  The leading-dimension absolute-address
// mode is rejected.
uint32_t tcgen05_shared_k_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t matrix_row,
    uint32_t packed_k_byte, uint32_t row_bytes);
// Decode the instruction descriptor shared by .kind::f16 and
// .kind::tf32 (PTX ISA Table 41 layout), dense or sparse (.sp),
// cta_group::1 or cta_group::2. Illegal shapes / reserved bits /
// unsupported type fields abort with a named message (fail-closed in
// release builds too, unlike a bare assert).
tcgen05_mma_descriptor_t tcgen05_decode_mma_descriptor(uint32_t idesc,
                                                       tcgen05_mma_kind_t kind,
                                                       unsigned cta_group,
                                                       bool sparse,
                                                       bool ws = false);

// Backwards-compatible dense/sparse f16 entry point.
tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group);
// .kind::bf16 is accepted as an alias for the documented .kind::f16 form
// with BF16 A/B input types in the instruction descriptor. Validate that
// pairing so the alias cannot silently reinterpret f16 inputs as bf16.
void tcgen05_validate_kind_bf16_descriptor(
    const tcgen05_mma_descriptor_t &desc);

// Returns "" when (kind, cta_group, sparse, m, n) is a PTX-legal
// shape for any kind (PTX ISA Table 38; .ws shapes when ws), else a
// description
// of the violated constraint. Pure; used by the descriptor decoders
// and by unit tests. See the 6-argument overload above.
std::string tcgen05_mma_shape_error(tcgen05_mma_kind_t kind, unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n,
                                    bool ws = false);

// ---- Zero-column-mask descriptor (.ws / .ws.sp only) ----
// Bits 0-31: start counts sc0..sc3 (8 bits each); bits 32-35: first
// spans fs0..fs3; bits 36-38 reserved; bit 39 enable; bits 40-47
// skip span; bits 48-55 use span; bits 56-61 column shift; bits
// 62-63 reserved.  When enable is 0 the generated mask is all-zero
// and the column shift is 0 regardless of the other fields (reserved
// bits are still validated).  mask has n entries; 1 means the B
// column is zeroed.  Submasks: M=128 one n-bit mask, M=64 two n/2
// masks, M=32 four n/4 masks.  A skip run is skip_span+1 one bits, a
// use run is use_span+1 zero bits; fs_i is the first span's value and
// sc_i the number of its LSBs already consumed.
struct tcgen05_zero_column_mask_t {
  bool enable = false;
  uint32_t column_shift = 0;
  std::vector<uint8_t> mask;
};
tcgen05_zero_column_mask_t
tcgen05_decode_zero_column_mask(uint64_t desc, uint32_t m, uint32_t n);

// ---- TMEM datapath layouts (PTX ISA "Data Path Layout Organization") ----
//
// Layout A: M=256 cta_group::2 (dense or sparse)
// Layout B: M=128 cta_group::2 dense
// Layout C: M=128 cta_group::2 sparse   (half datapath lanes)
// Layout D: M=128 cta_group::1 (dense or sparse)
// Layout E: M=64  .ws (N halves stacked across lane halves)
// Layout F: M=64  cta_group::1 (dense or sparse, half datapath lanes)
// Layout G: M=32  .ws (N quarters stacked across lane quarters)
enum tcgen05_layout_t {
  TCGEN05_LAYOUT_A = 0,
  TCGEN05_LAYOUT_B,
  TCGEN05_LAYOUT_C,
  TCGEN05_LAYOUT_D,
  TCGEN05_LAYOUT_E,
  TCGEN05_LAYOUT_F,
  TCGEN05_LAYOUT_G,
};

tcgen05_layout_t tcgen05_mma_layout(const tcgen05_mma_descriptor_t &desc);
// Rows of D (and of A / sparsity metadata) held by one CTA.
uint32_t tcgen05_rows_per_cta(const tcgen05_mma_descriptor_t &desc);
// True for the half-datapath layouts C and F, whose TMEM lane alignment
// (0 or 16) must agree across A, D and the sparsity metadata.
bool tcgen05_layout_half_datapath(tcgen05_layout_t layout);

struct tcgen05_tmem_cell_t {
  uint32_t lane;
  uint32_t column;
};

// TMEM cell holding D[m_local][n] in one CTA, relative to the d-tmem
// address (lane_alignment is the lane field of that address: 0, or 0/16
// for layouts C/F). m_local is the row within this CTA's half.
tcgen05_tmem_cell_t tcgen05_d_cell(tcgen05_layout_t layout, uint32_t n_dim,
                                   uint32_t lane_alignment, uint32_t m_local,
                                   uint32_t n);

// TMEM lane holding row m_local of A-in-TMEM / sparsity metadata,
// relative to that operand's tmem address lane field.
uint32_t tcgen05_a_tmem_lane(tcgen05_layout_t layout, uint32_t lane_alignment,
                             uint32_t m_local);

// Location of one 4-bit sparsity-metadata index: the TMEM cell
// (relative to the sp-meta address, column already includes the
// sparsity selector) and the bit offset of the index within that word.
// chunk is in [0,8) for f16/tf32 (2:4 chunks of 4 / 1:2 chunks of 2
// K elements, column selected by the sparsity selector) and in
// [0,16) for narrow/block-scaled kinds (16 chunks/row, selector
// assumed 0; chunks 8-15 use the next TMEM column with the same
// lane/bit pattern, all metadata columns selected). Derived from
// the PTX sparsity-metadata layout figures for M=64 and M=128/256.
struct tcgen05_sparse_meta_cell_t {
  uint32_t lane;
  uint32_t column;
  uint32_t bit_offset;
};
tcgen05_sparse_meta_cell_t
tcgen05_sparse_meta_cell(tcgen05_layout_t layout, uint32_t lane_alignment,
                         uint8_t selector, uint32_t m_local, uint32_t chunk);

// Decode one sparsity-metadata index into the K positions of the
// packed A elements of its chunk, in packed order.  tf32 (1:2):
// one position.  f16/f8f6f4/mxf8f6f4/i8 (2:4): two positions.
// mxf4/mxf4nvf4 (4:8 in 2-element pairs): four positions.  Values
// outside the PTX meaningful set abort (PTX leaves them undefined;
// the simulator fails closed instead of inventing a mapping).
uint32_t tcgen05_sparse_index_positions(tcgen05_mma_kind_t kind, uint32_t index,
                                        uint32_t *positions);

// Shared-memory byte address of one 16-byte chunk of an MN-major
// (transposed) narrow operand.  Only 8-bit element formats may be
// MN-major (f8f6f4/mxf8f6f4 E4M3/E5M2 and i8); sub-byte formats are
// K-major only and mxf4 kinds never transpose, both rejected at
// descriptor decode.  k_line is the K index, packed_mn_byte is the
// byte offset along M (A) or N (B) of the chunk start (multiple of
// 16), and mn_bytes is the M/N extent in bytes, used only to derive
// default strides when the descriptor leaves them zero.  Layout
// follows the PTX canonical MN-major layouts: a core matrix is
// 8 K lines of 16 bytes; with no swizzle LBO strides between
// 8-K-line groups and SBO between 16-element MN groups, while the
// 32B/64B/128B swizzle atoms span 32/64/128 MN elements by 8 K
// lines with LBO between MN atoms and SBO between 8-K-line groups.
uint32_t tcgen05_shared_mn_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t k_line,
    uint32_t packed_mn_byte, uint32_t mn_bytes);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_DESCRIPTOR_H
