#include "descriptor.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace flash_gpgpu_sim {

namespace {

constexpr uint32_t kTcgen05DescriptorMask = 0x3fff;

// Shape/descriptor violations must stay fatal in release builds too:
// an assert-only check silently executes an illegal shape under NDEBUG.
[[noreturn]] void tcgen05_descriptor_fatal(const char *message) {
  fprintf(stderr, "GPGPU-Sim PTX: ERROR ** %s\n", message);
  abort();
}

uint32_t decode_matrix_descriptor_field(uint64_t desc, unsigned shift) {
  return static_cast<uint32_t>(((desc >> shift) & kTcgen05DescriptorMask) << 4);
}

[[noreturn]] void fail(const char *message) {
  std::fprintf(stderr, "GPGPU-Sim ERROR: %s\n", message);
  std::abort();
}

// An 8-bit MN-major (transposed) B operand restricts N: 16..256 in
// steps of 16 for cta_group::1, steps of 32 for cta_group::2 (PTX
// transpose-B shape table).  Validated even though cta_group::2
// execution itself is unsupported, so an illegal shape is reported
// as such instead of as a generic cta_group rejection.
void validate_transpose_b_n(unsigned cta_group, uint32_t n, bool transpose_b,
                            bool b_is_8bit) {
  if (!transpose_b || !b_is_8bit)
    return;
  const uint32_t step = cta_group == 2 ? 32 : 16;
  assert(n >= 16 && n <= 256 && n % step == 0 &&
         "TCGen05 8-bit transpose B requires N=16..256, step 16 for "
         "cta_group::1 and step 32 for cta_group::2");
}

uint32_t swizzle_bytes_for_mode(uint8_t swizzle_mode) {
  switch (swizzle_mode) {
  case 2:
    return 128;
  case 4:
    return 64;
  case 6:
    return 32;
  default:
    assert(false && "TCGen05 shared descriptor swizzle mode is invalid");
    return 0;
  }
}

// Apply the 32B/64B/128B swizzle XOR to a byte offset from the
// descriptor start address.  The pattern repeats every
// 8*swizzle_bytes and XORs 16B-chunk index bits with the 8-line
// index bits; following the wgmma model it is evaluated on the
// address within its period, so a start address that is not
// period-aligned keeps its phase instead of assuming alignment.
uint32_t apply_swizzle(uint32_t start_address, uint32_t offset,
                       uint32_t swizzle_bytes) {
  const uint32_t period = 8 * swizzle_bytes;
  const uint32_t period_base = start_address & ~(period - 1);
  uint32_t period_offset = (start_address - period_base) + offset;
  const uint32_t chunk_bits =
      swizzle_bytes == 128 ? 3 : (swizzle_bytes == 64 ? 2 : 1);
  const uint32_t line = (period_offset / swizzle_bytes) % 8;
  const uint32_t xor_bits =
      swizzle_bytes == 128 ? line : (swizzle_bytes == 64 ? line >> 1
                                                          : line >> 2);
  const uint32_t chunk = (period_offset / 16) % (1u << chunk_bits);
  period_offset += ((chunk ^ xor_bits) - chunk) * 16;
  return period_base + period_offset;
}

} // namespace

tcgen05_shared_descriptor_t tcgen05_decode_shared_descriptor(uint64_t desc) {
  tcgen05_shared_descriptor_t decoded;
  decoded.start_address = decode_matrix_descriptor_field(desc, 0);
  decoded.leading_dimension_byte_offset =
      decode_matrix_descriptor_field(desc, 16);
  decoded.stride_dimension_byte_offset =
      decode_matrix_descriptor_field(desc, 32);
  decoded.fixed_constant = static_cast<uint8_t>((desc >> 46) & 0x7);
  decoded.base_offset = static_cast<uint8_t>((desc >> 49) & 0x7);
  decoded.leading_dimension_absolute = ((desc >> 52) & 0x1) != 0;
  decoded.swizzle_mode = static_cast<uint8_t>((desc >> 61) & 0x7);

  if (decoded.fixed_constant != 1)
    tcgen05_descriptor_fatal(
        "TCGen05 shared descriptor fixed bits must be 0b001");
  if (!(decoded.swizzle_mode == 0 || decoded.swizzle_mode == 1 ||
        decoded.swizzle_mode == 2 || decoded.swizzle_mode == 4 ||
        decoded.swizzle_mode == 6))
    tcgen05_descriptor_fatal(
        "TCGen05 shared descriptor swizzle mode is invalid");
  return decoded;
}

std::string tcgen05_mma_shape_error(tcgen05_mma_kind_t kind, unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n) {
  (void)kind; // f16 and tf32 share the Table 38 shape sets.
  (void)sparse;
  if (cta_group != 1 && cta_group != 2)
    return "tcgen05.mma cta_group must be ::1 or ::2";
  if (n < 8 || n > 256)
    return "tcgen05.mma N must be in [8, 256]";
  if (cta_group == 1) {
    if (m == 64) {
      if (n % 8 != 0)
        return "tcgen05.mma cta_group::1 M=64 requires N in steps of 8";
    } else if (m == 128) {
      if (n % 16 != 0)
        return "tcgen05.mma cta_group::1 M=128 requires N in steps of 16";
    } else {
      return "tcgen05.mma cta_group::1 (non-.ws) requires M=64 or M=128";
    }
  } else {
    if (m != 128 && m != 256)
      return "tcgen05.mma cta_group::2 requires M=128 or M=256";
    if (n % 32 != 0)
      return "tcgen05.mma cta_group::2 requires N in steps of 32";
  }
  return "";
}

tcgen05_mma_descriptor_t tcgen05_decode_mma_descriptor(uint32_t idesc,
                                                       tcgen05_mma_kind_t kind,
                                                       unsigned cta_group,
                                                       bool sparse) {
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.sparsity_selector = static_cast<uint8_t>(idesc & 0x3);
  decoded.sparse = ((idesc >> 2) & 0x1) != 0;
  decoded.d_type = static_cast<uint8_t>((idesc >> 4) & 0x3);
  decoded.a_type = static_cast<uint8_t>((idesc >> 7) & 0x7);
  decoded.b_type = static_cast<uint8_t>((idesc >> 10) & 0x7);
  decoded.negate_a = ((idesc >> 13) & 0x1) != 0;
  decoded.negate_b = ((idesc >> 14) & 0x1) != 0;
  decoded.transpose_a = ((idesc >> 15) & 0x1) != 0;
  decoded.transpose_b = ((idesc >> 16) & 0x1) != 0;
  decoded.n = ((idesc >> 17) & 0x3f) << 3;
  decoded.m = ((idesc >> 24) & 0x1f) << 4;
  const uint32_t dense_k = kind == TCGEN05_MMA_KIND_TF32 ? 8 : 16;
  decoded.k = decoded.sparse ? 2 * dense_k : dense_k;

  if (decoded.sparse != sparse)
    fail("tcgen05.mma instruction descriptor sparsity bit does not match "
         "the .sp qualifier");
  if (((idesc >> 3) & 0x1) != 0)
    fail("tcgen05.mma f16/tf32 saturate bit must be zero");
  if (((idesc >> 6) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 6 must be zero");
  if (((idesc >> 23) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 23 must be zero");
  if (((idesc >> 29) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 29 must be zero");
  if (((idesc >> 30) & 0x3) != 0)
    fail("tcgen05.mma maximum-shift field is only valid for .ws, which is "
         "not executed by this change");
  if (decoded.sparse && decoded.sparsity_selector > 1)
    fail("tcgen05.mma.sp f16/tf32 sparsity selector must be 0 or 1");

  if (kind == TCGEN05_MMA_KIND_F16) {
    if (decoded.d_type > 1)
      fail("tcgen05.mma kind::f16 D type must be f16 (0) or f32 (1)");
    if (decoded.a_type > 1 || decoded.b_type > 1)
      fail("tcgen05.mma kind::f16 A/B types must be f16 (0) or bf16 (1)");
  } else {
    if (decoded.d_type != 1)
      fail("tcgen05.mma kind::tf32 D type must be f32 (1)");
    if (decoded.a_type != TCGEN05_MMA_TYPE_FIELD_TF32 ||
        decoded.b_type != TCGEN05_MMA_TYPE_FIELD_TF32)
      fail("tcgen05.mma kind::tf32 A/B types must be tf32 (2)");
  }

  const std::string shape_error =
      tcgen05_mma_shape_error(kind, cta_group, sparse, decoded.m, decoded.n);
  if (!shape_error.empty()) {
    std::fprintf(stderr, "GPGPU-Sim ERROR: %s (M=%u N=%u)\n",
                 shape_error.c_str(), decoded.m, decoded.n);
    std::abort();
  }
  return decoded;
}

uint32_t tcgen05_shared_matrix_address(const tcgen05_shared_descriptor_t &desc,
                                       uint32_t mn, uint32_t k, bool mn_major,
                                       uint32_t element_bytes) {
  if (desc.leading_dimension_absolute) {
    std::fprintf(stderr,
                 "TCGen05 absolute leading-dimension mode (sm_103a K=48B) "
                 "is not implemented\n");
    std::abort();
  }
  assert(element_bytes == 1 || element_bytes == 2 || element_bytes == 4 ||
         element_bytes == 8 || element_bytes == 16);
  // Elements per 128-bit chunk; canonical layouts normalize to 128 bits.
  const uint32_t t = 16 / element_bytes;
  const uint32_t lbo = desc.leading_dimension_byte_offset;
  const uint32_t sbo = desc.stride_dimension_byte_offset;

  uint32_t offset = 0;
  uint32_t swizzle_bits = 0;
  switch (desc.swizzle_mode) {
  case 0: // No swizzling (interleaved core matrices).
    if (mn_major) {
      // ((T,1,m),(8,k)):((1,T,SBO),(1T,LBO)) in elements.
      offset = (mn % t) * element_bytes + (mn / t) * sbo + (k % 8) * 16 +
               (k / 8) * lbo;
    } else {
      // ((8,m),(T,2k)):((1T,SBO),(1,LBO)) in elements.
      offset = (mn % 8) * 16 + (mn / 8) * sbo + (k % t) * element_bytes +
               (k / t) * lbo;
    }
    break;
  case 1: { // 128B swizzling with 32B atomicity, MN-major only.
    assert(mn_major && "TCGen05 128B/32B-atomicity swizzle requires MN-major");
    assert(element_bytes == 4 &&
           "TCGen05 128B/32B-atomicity swizzle requires 32-bit elements");
    const uint32_t mn_bytes = mn * element_bytes;
    offset = (mn_bytes % 128) + (mn_bytes / 128) * lbo + (k % 4) * 128 +
             (k / 4) * sbo;
    const uint32_t address = desc.start_address + offset;
    // Swizzle<2,5,2>: bits [5:7) ^= phase bits [7:9), where the phase is
    // shifted by desc.base_offset so it is zero at the pattern start
    // (PTX ISA Table 50).
    const uint32_t phase = ((address >> 7) - desc.base_offset) & 0x3;
    return address ^ (phase << 5);
  }
  case 2:   // 128B swizzling.
  case 4:   // 64B swizzling.
  case 6: { // 32B swizzling.
    // Swizzle atom width in 16B chunks; LBO is unused for K-major.
    const uint32_t s = desc.swizzle_mode == 2   ? 8
                       : desc.swizzle_mode == 4 ? 4
                                                : 2;
    swizzle_bits = desc.swizzle_mode == 2 ? 3 : desc.swizzle_mode == 4 ? 2 : 1;
    if (mn_major) {
      // ((T,s,m),(8,k)):((1,T,LBO),(sT,SBO)) in elements.
      offset = (mn % t) * element_bytes + ((mn / t) % s) * 16 +
               (mn / (t * s)) * lbo + (k % 8) * (s * 16) + (k / 8) * sbo;
    } else {
      assert(k / t < s &&
             "TCGen05 K-major swizzled layout spans one swizzle atom in K");
      // ((8,m),(T,2)):((sT,SBO),(1,T)) in elements, k/t < s.
      offset = (mn % 8) * (s * 16) + (mn / 8) * sbo + (k % t) * element_bytes +
               (k / t) * 16;
    }
    break;
  }
  default:
    assert(false && "TCGen05 shared descriptor swizzle mode is invalid");
    return desc.start_address;
  }

  const uint32_t address = desc.start_address + offset;
  if (swizzle_bits == 0)
    return address;
  // Swizzle<B,4,3>: bits [4:4+B) ^= phase, where phase bits [7:7+B) are
  // shifted by desc.base_offset so the phase is zero at the pattern start
  // address (PTX ISA Table 50). This matches the PTX TMA swizzle model,
  // which swizzles relative to the tile base.
  const uint32_t phase =
      ((address >> 7) - desc.base_offset) & ((1u << swizzle_bits) - 1);
  return address ^ (phase << 4);
}

bool tcgen05_narrow_format_supported(uint8_t format) {
  return format == TCGEN05_NARROW_FORMAT_E4M3 ||
         format == TCGEN05_NARROW_FORMAT_E5M2 ||
         format == TCGEN05_NARROW_FORMAT_E2M3 ||
         format == TCGEN05_NARROW_FORMAT_E3M2 ||
         format == TCGEN05_NARROW_FORMAT_E2M1;
}

uint32_t tcgen05_narrow_format_bits(uint8_t format) {
  switch (format) {
  case TCGEN05_NARROW_FORMAT_E4M3:
  case TCGEN05_NARROW_FORMAT_E5M2:
    return 8;
  case TCGEN05_NARROW_FORMAT_E2M3:
  case TCGEN05_NARROW_FORMAT_E3M2:
    return 6;
  case TCGEN05_NARROW_FORMAT_E2M1:
    return 4;
  default:
    assert(false && "Unsupported TCGen05 narrow format field");
    return 0;
  }
}

tcgen05_mma_descriptor_t
tcgen05_decode_narrow_mma_descriptor(uint32_t idesc, unsigned cta_group,
                                     tcgen05_mma_kind_t kind) {
  assert(kind == TCGEN05_MMA_KIND_F8F6F4 || kind == TCGEN05_MMA_KIND_I8);
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.sparsity_selector = idesc & 0x3;
  decoded.sparse = ((idesc >> 2) & 0x1) != 0;
  decoded.saturate = ((idesc >> 3) & 0x1) != 0;
  decoded.d_type = static_cast<uint8_t>((idesc >> 4) & 0x3);
  decoded.a_type = static_cast<uint8_t>((idesc >> 7) & 0x7);
  decoded.b_type = static_cast<uint8_t>((idesc >> 10) & 0x7);
  decoded.negate_a = ((idesc >> 13) & 0x1) != 0;
  decoded.negate_b = ((idesc >> 14) & 0x1) != 0;
  decoded.transpose_a = ((idesc >> 15) & 0x1) != 0;
  decoded.transpose_b = ((idesc >> 16) & 0x1) != 0;
  decoded.n = ((idesc >> 17) & 0x3f) << 3;
  decoded.m = ((idesc >> 24) & 0x1f) << 4;
  decoded.k = 32;

  assert(!decoded.sparse && "Sparse TCGen05 narrow MMA is not supported");
  assert(decoded.sparsity_selector == 0 &&
         "TCGen05 narrow MMA sparsity selector must be zero when dense");
  assert(((idesc >> 6) & 0x1) == 0 &&
         "TCGen05 narrow MMA reserved bit 6 must be zero");
  assert(((idesc >> 23) & 0x1) == 0 &&
         "TCGen05 narrow MMA reserved bit 23 must be zero");
  assert(((idesc >> 29) & 0x1) == 0 &&
         "TCGen05 narrow MMA reserved bit 29 must be zero");
  assert(((idesc >> 30) & 0x3) == 0 &&
         "TCGen05 narrow MMA max-shift bits require .ws, unsupported");
  assert((decoded.m == 64 || decoded.m == 128) &&
         "TCGen05 narrow dense cta_group::1 supports M=64 or M=128");
  assert(decoded.n >= 8 && decoded.n <= 256 && decoded.n % 8 == 0 &&
         "TCGen05 narrow dense cta_group::1 supports N in steps of 8");
  if (kind == TCGEN05_MMA_KIND_F8F6F4) {
    assert(!decoded.saturate &&
           "TCGen05 f8f6f4 MMA saturate bit must be zero");
    assert(decoded.d_type == 1 &&
           "Only TCGen05 f8f6f4 MMA with f32 D is supported");
    assert(tcgen05_narrow_format_supported(decoded.a_type) &&
           "Unsupported TCGen05 f8f6f4 A format field");
    assert(tcgen05_narrow_format_supported(decoded.b_type) &&
           "Unsupported TCGen05 f8f6f4 B format field");
    // MN-major (transposed) operands exist only for 8-bit formats;
    // sub-byte E3M2/E2M3/E2M1 operands are K-major only.
    assert((!decoded.transpose_a ||
            tcgen05_narrow_format_bits(decoded.a_type) == 8) &&
           "TCGen05 f8f6f4 transpose A requires an 8-bit format; "
           "sub-byte operands are K-major only");
    assert((!decoded.transpose_b ||
            tcgen05_narrow_format_bits(decoded.b_type) == 8) &&
           "TCGen05 f8f6f4 transpose B requires an 8-bit format; "
           "sub-byte operands are K-major only");
    validate_transpose_b_n(cta_group, decoded.n, decoded.transpose_b,
                           tcgen05_narrow_format_bits(decoded.b_type) == 8);
  } else {
    // i8 N steps are 8 up to N=32 and 16 above that.
    assert((decoded.n <= 32 || decoded.n % 16 == 0) &&
           "TCGen05 i8 dense cta_group::1 N steps are 8 to 32, then 16");
    validate_transpose_b_n(cta_group, decoded.n, decoded.transpose_b, true);
    assert(decoded.d_type == 2 &&
           "Only TCGen05 i8 MMA with s32 D is supported");
    assert((decoded.a_type == TCGEN05_I8_FORMAT_U8 ||
            decoded.a_type == TCGEN05_I8_FORMAT_S8) &&
           "Unsupported TCGen05 i8 A format field");
    assert((decoded.b_type == TCGEN05_I8_FORMAT_U8 ||
            decoded.b_type == TCGEN05_I8_FORMAT_S8) &&
           "Unsupported TCGen05 i8 B format field");
    assert(!decoded.negate_a && !decoded.negate_b &&
           "TCGen05 i8 MMA does not support operand negation");
  }
  assert(cta_group == 1 && "Only TCGen05 cta_group::1 is supported");
  return decoded;
}

tcgen05_mma_descriptor_t tcgen05_decode_block_scaled_mma_descriptor(
    uint32_t idesc, unsigned cta_group, tcgen05_mma_kind_t kind,
    tcgen05_scale_qualifier_t scale_qualifier,
    unsigned compute_capability) {
  assert(kind == TCGEN05_MMA_KIND_MXF8F6F4 || kind == TCGEN05_MMA_KIND_MXF4 ||
         kind == TCGEN05_MMA_KIND_MXF4NVF4);
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.sparse = ((idesc >> 2) & 0x1) != 0;
  decoded.b_scale_factor_id = static_cast<uint8_t>((idesc >> 4) & 0x3);
  decoded.a_type = static_cast<uint8_t>((idesc >> 7) & 0x7);
  decoded.b_type = static_cast<uint8_t>((idesc >> 10) & 0x7);
  decoded.negate_a = ((idesc >> 13) & 0x1) != 0;
  decoded.negate_b = ((idesc >> 14) & 0x1) != 0;
  decoded.transpose_a = ((idesc >> 15) & 0x1) != 0;
  decoded.transpose_b = ((idesc >> 16) & 0x1) != 0;
  decoded.n = ((idesc >> 17) & 0x3f) << 3;
  decoded.scale_format = static_cast<uint8_t>((idesc >> 23) & 0x1);
  decoded.m = ((idesc >> 27) & 0x3) << 7;
  decoded.a_scale_factor_id = static_cast<uint8_t>((idesc >> 29) & 0x3);
  decoded.d_type = 1; // block-scaled kinds accumulate into f32 D

  assert(!decoded.sparse &&
         "Sparse TCGen05 block-scaled MMA is not supported");
  assert((idesc & 0x3) == 0 &&
         "TCGen05 block-scaled MMA reserved bits 0-1 must be zero");
  assert(((idesc >> 6) & 0x1) == 0 &&
         "TCGen05 block-scaled MMA reserved bit 6 must be zero");
  // Bits 24-26 carry the UE5M3 scale type and the 128-lane
  // scale-factor layout on later architectures; neither is modeled.
  assert(((idesc >> 24) & 0x7) == 0 &&
         "TCGen05 block-scaled MMA bits 24-26 (UE5M3 scale type / "
         "128-lane scale layout) are not supported");
  assert(decoded.m == 128 &&
         "TCGen05 block-scaled dense cta_group::1 supports M=128");
  assert(decoded.n >= 8 && decoded.n <= 256 && decoded.n % 8 == 0 &&
         "TCGen05 block-scaled dense cta_group::1 supports N in steps of 8");

  if (kind == TCGEN05_MMA_KIND_MXF8F6F4) {
    decoded.k = 32;
    assert(((idesc >> 31) & 0x1) == 0 &&
           "TCGen05 mxf8f6f4 MMA reserved bit 31 must be zero");
    assert(((idesc >> 3) & 0x1) == 0 &&
           "TCGen05 mxf8f6f4 MMA reserved bit 3 must be zero");
    assert(decoded.scale_format == TCGEN05_SCALE_FORMAT_UE8M0 &&
           "TCGen05 mxf8f6f4 scale type must be UE8M0");
    assert((scale_qualifier == TCGEN05_SCALE_QUALIFIER_VEC_1X ||
            scale_qualifier == TCGEN05_SCALE_QUALIFIER_BLOCK32) &&
           "TCGen05 mxf8f6f4 requires .scale_vec::1X (.block32)");
    decoded.scale_vec = 1;
    assert(tcgen05_narrow_format_supported(decoded.a_type) &&
           "Unsupported TCGen05 mxf8f6f4 A format field");
    assert(tcgen05_narrow_format_supported(decoded.b_type) &&
           "Unsupported TCGen05 mxf8f6f4 B format field");
    // MN-major only for 8-bit formats; sub-byte is K-major only.
    assert((!decoded.transpose_a ||
            tcgen05_narrow_format_bits(decoded.a_type) == 8) &&
           "TCGen05 mxf8f6f4 transpose A requires an 8-bit format; "
           "sub-byte operands are K-major only");
    assert((!decoded.transpose_b ||
            tcgen05_narrow_format_bits(decoded.b_type) == 8) &&
           "TCGen05 mxf8f6f4 transpose B requires an 8-bit format; "
           "sub-byte operands are K-major only");
    validate_transpose_b_n(cta_group, decoded.n, decoded.transpose_b,
                           tcgen05_narrow_format_bits(decoded.b_type) == 8);
  } else {
    // .kind::mxf4 / .kind::mxf4nvf4.  The K field is two bits:
    // bit 31 is the low bit and bit 3 the high bit.  0 = dense
    // K=64, 1 = dense K=96 (bit31=1, bit3=0), 2 = dense K=128
    // (sm_107f family, not modeled), 3 = reserved.  K=96 exists
    // only on sm_103a/sm_107a; on sm_100a (B200) it is rejected
    // explicitly instead of being executed as if B200 had it.
    const uint32_t k_field =
        ((idesc >> 31) & 0x1) | (((idesc >> 3) & 0x1) << 1);
    assert(k_field != 3 &&
           "TCGen05 mxf4 K field value 3 is reserved");
    assert(k_field != 2 &&
           "TCGen05 mxf4 K=128 form (sm_107f) is not supported");
    decoded.k = k_field == 1 ? 96 : 64;
    if (decoded.k == 96) {
      assert((compute_capability == 103 || compute_capability == 107) &&
             "TCGen05 mxf4 K=96 requires sm_103a/sm_107a; it is not "
             "available on sm_100a (B200)");
    }
    assert(decoded.a_type == TCGEN05_MXF4_FORMAT_E2M1 &&
           "TCGen05 mxf4 A format field must be E2M1");
    assert((decoded.b_type & 0x3) == TCGEN05_MXF4_FORMAT_E2M1 &&
           "TCGen05 mxf4 B format field must be E2M1");
    assert(((idesc >> 12) & 0x1) == 0 &&
           "TCGen05 mxf4 reserved bit 12 must be zero");
    assert(!decoded.transpose_a && !decoded.transpose_b &&
           "TCGen05 mxf4 operands are K-major only; transpose is "
           "illegal for .kind::mxf4/.kind::mxf4nvf4");

    // Resolve the qualifier against K (PTX Table 68): .scale_vec
    // counts scale factors per row at any K, while .block32/.block16
    // fix the K extent per scale factor, giving 3X/6X at K=96.
    switch (scale_qualifier) {
    case TCGEN05_SCALE_QUALIFIER_VEC_2X:
      decoded.scale_vec = 2;
      break;
    case TCGEN05_SCALE_QUALIFIER_VEC_4X:
      assert(kind == TCGEN05_MMA_KIND_MXF4NVF4 &&
             "TCGen05 .kind::mxf4 does not support .scale_vec::4X");
      decoded.scale_vec = 4;
      break;
    case TCGEN05_SCALE_QUALIFIER_BLOCK32:
      decoded.scale_vec = decoded.k / 32;
      break;
    case TCGEN05_SCALE_QUALIFIER_BLOCK16:
      assert(kind == TCGEN05_MMA_KIND_MXF4NVF4 &&
             "TCGen05 .kind::mxf4 does not support .block16");
      decoded.scale_vec = decoded.k / 16;
      break;
    default:
      assert(false &&
             "TCGen05 mxf4 kinds require .scale_vec::2X/.block32 "
             "(or .scale_vec::4X/.block16 for mxf4nvf4)");
      break;
    }
    if (kind == TCGEN05_MMA_KIND_MXF4) {
      assert(decoded.scale_format == TCGEN05_SCALE_FORMAT_UE8M0 &&
             "TCGen05 mxf4 scale type must be UE8M0");
    } else if (decoded.scale_format == TCGEN05_SCALE_FORMAT_UE4M3) {
      // NVFP4 UE4M3 scales exist only in the 16-element-block forms
      // (.block16, or .scale_vec::4X); UE8M0 allows every form.
      assert((scale_qualifier == TCGEN05_SCALE_QUALIFIER_BLOCK16 ||
              scale_qualifier == TCGEN05_SCALE_QUALIFIER_VEC_4X) &&
             "TCGen05 mxf4nvf4 UE4M3 scales require .block16 or "
             ".scale_vec::4X");
    }
  }

  // Scale-factor ID legality by effective scale_vec (PTX scale
  // layout figures): 1X and 3X take any ID 0-3 (3X spills past the
  // first TMEM word), 2X and 6X take 0 or 2, 4X takes 0.
  const uint32_t scale_vec = decoded.scale_vec;
  assert(scale_vec == 1 || scale_vec == 2 || scale_vec == 3 ||
         scale_vec == 4 || scale_vec == 6);
  if (scale_vec == 2 || scale_vec == 6) {
    assert((decoded.a_scale_factor_id % 2) == 0 &&
           (decoded.b_scale_factor_id % 2) == 0 &&
           "TCGen05 scale-factor IDs must be 0 or 2 for this "
           "scale_vec form");
  }
  if (scale_vec == 4) {
    assert(decoded.a_scale_factor_id == 0 &&
           decoded.b_scale_factor_id == 0 &&
           "TCGen05 .scale_vec::4X scale-factor IDs must be zero");
  }
  assert(cta_group == 1 && "Only TCGen05 cta_group::1 is supported");
  return decoded;
}

uint32_t tcgen05_shared_k_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t matrix_row,
    uint32_t packed_k_byte, uint32_t row_bytes) {
  assert(!desc.leading_dimension_absolute &&
         "TCGen05 MMA absolute leading-dimension mode is not implemented");
  assert((packed_k_byte % 16) == 0);
  assert(desc.swizzle_mode != 1 &&
         "TCGen05 128B-with-32B-atomicity swizzle is reserved for "
         "transposed tf32 operands and is not legal here");

  const uint32_t chunk = packed_k_byte / 16;
  if (desc.swizzle_mode == 0) {
    // Core-matrix layout: 8 rows x 16B cores.  LBO strides between
    // cores along K, SBO between 8-row groups.  A zero LBO/SBO field
    // selects the contiguous default for a row_bytes-wide tile.
    const uint32_t lbo = desc.leading_dimension_byte_offset != 0
                             ? desc.leading_dimension_byte_offset
                             : 8 * 16;
    const uint32_t sbo = desc.stride_dimension_byte_offset != 0
                             ? desc.stride_dimension_byte_offset
                             : 8 * row_bytes;
    return desc.start_address + (matrix_row / 8) * sbo + chunk * lbo +
           (matrix_row % 8) * 16;
  }

  const uint32_t swizzle_bytes = swizzle_bytes_for_mode(desc.swizzle_mode);
  // Swizzle atom: 8 rows x swizzle_bytes, row-major inside the atom.
  // SBO strides between 8-row atoms; chunks beyond one atom along K
  // advance by LBO (default: one atom).  The XOR is applied by
  // apply_swizzle on the resulting address.
  const uint32_t atom_bytes = 8 * swizzle_bytes;
  const uint32_t sbo = desc.stride_dimension_byte_offset != 0
                           ? desc.stride_dimension_byte_offset
                           : atom_bytes;
  const uint32_t lbo = desc.leading_dimension_byte_offset != 0
                           ? desc.leading_dimension_byte_offset
                           : atom_bytes;
  const uint32_t chunks_per_atom = swizzle_bytes / 16;
  const uint32_t atom_index = chunk / chunks_per_atom;
  const uint32_t chunk_in_atom = chunk % chunks_per_atom;
  const uint32_t offset = (matrix_row / 8) * sbo + atom_index * lbo +
                          (matrix_row % 8) * swizzle_bytes +
                          chunk_in_atom * 16;
  return apply_swizzle(desc.start_address, offset, swizzle_bytes);
}

uint32_t tcgen05_shared_mn_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t k_line,
    uint32_t packed_mn_byte, uint32_t mn_bytes) {
  assert(!desc.leading_dimension_absolute &&
         "TCGen05 MMA absolute leading-dimension mode is not implemented");
  assert((packed_mn_byte % 16) == 0);
  assert(desc.swizzle_mode != 1 &&
         "TCGen05 128B-with-32B-atomicity swizzle is reserved for "
         "transposed tf32 operands; transposed 8-bit operands must "
         "use no/32B/64B/128B swizzle");

  const uint32_t mn_chunk = packed_mn_byte / 16;
  if (desc.swizzle_mode == 0) {
    // Core-matrix layout transposed: a core is 8 K lines x 16 MN
    // bytes.  SBO strides between 16-element MN groups, LBO between
    // 8-K-line groups.  Zero fields select the contiguous defaults
    // (one core per MN group; all MN groups before the next K group).
    const uint32_t mn_groups = (mn_bytes + 15) / 16;
    const uint32_t sbo = desc.stride_dimension_byte_offset != 0
                             ? desc.stride_dimension_byte_offset
                             : 8 * 16;
    const uint32_t lbo = desc.leading_dimension_byte_offset != 0
                             ? desc.leading_dimension_byte_offset
                             : 8 * 16 * mn_groups;
    return desc.start_address + mn_chunk * sbo + (k_line / 8) * lbo +
           (k_line % 8) * 16;
  }

  const uint32_t swizzle_bytes = swizzle_bytes_for_mode(desc.swizzle_mode);
  // Swizzle atom: 8 K lines x swizzle_bytes of MN, K-line-major
  // inside the atom.  LBO strides between MN atoms, SBO between
  // 8-K-line groups (the roles swap versus no-swizzle, matching the
  // PTX canonical MN-major layouts and the wgmma model).  Zero
  // fields select contiguous defaults.
  const uint32_t atom_bytes = 8 * swizzle_bytes;
  const uint32_t mn_atoms = (mn_bytes + swizzle_bytes - 1) / swizzle_bytes;
  const uint32_t lbo = desc.leading_dimension_byte_offset != 0
                           ? desc.leading_dimension_byte_offset
                           : atom_bytes;
  const uint32_t sbo = desc.stride_dimension_byte_offset != 0
                           ? desc.stride_dimension_byte_offset
                           : atom_bytes * mn_atoms;
  const uint32_t chunks_per_atom = swizzle_bytes / 16;
  const uint32_t offset = (mn_chunk / chunks_per_atom) * lbo +
                          (k_line / 8) * sbo + (k_line % 8) * swizzle_bytes +
                          (mn_chunk % chunks_per_atom) * 16;
  return apply_swizzle(desc.start_address, offset, swizzle_bytes);
}

const char *tcgen05_mma_kind_name(tcgen05_mma_kind_t kind) {
  switch (kind) {
  case TCGEN05_MMA_KIND_F16:
    return "kind::f16";
  case TCGEN05_MMA_KIND_TF32:
    return "kind::tf32";
  case TCGEN05_MMA_KIND_I8:
    return "kind::i8";
  case TCGEN05_MMA_KIND_F8F6F4:
    return "kind::f8f6f4";
  case TCGEN05_MMA_KIND_MXF8F6F4:
    return "kind::mxf8f6f4";
  case TCGEN05_MMA_KIND_MXF4:
    return "kind::mxf4";
  case TCGEN05_MMA_KIND_MXF4NVF4:
    return "kind::mxf4nvf4";
  default:
    return "kind::<unknown>";
  }
}

uint32_t tcgen05_mma_dense_k(tcgen05_mma_kind_t kind) {
  switch (kind) {
  case TCGEN05_MMA_KIND_F16:
    return 16;
  case TCGEN05_MMA_KIND_TF32:
    return 8;
  case TCGEN05_MMA_KIND_I8:
  case TCGEN05_MMA_KIND_F8F6F4:
  case TCGEN05_MMA_KIND_MXF8F6F4:
    return 32;
  case TCGEN05_MMA_KIND_MXF4:
  case TCGEN05_MMA_KIND_MXF4NVF4:
    return 64;
  default:
    return 0;
  }
}

const char *tcgen05_mma_shape_error(tcgen05_mma_kind_t kind, unsigned cta_group,
                                    bool sparse, uint32_t m, uint32_t n,
                                    uint32_t k) {
  const uint32_t dense_k = tcgen05_mma_dense_k(kind);
  if (dense_k == 0)
    return "unknown .kind";
  if (cta_group != 1 && cta_group != 2)
    return "cta_group must be ::1 or ::2";
  const bool block_scaled = kind == TCGEN05_MMA_KIND_MXF8F6F4 ||
                            kind == TCGEN05_MMA_KIND_MXF4 ||
                            kind == TCGEN05_MMA_KIND_MXF4NVF4;
  if (block_scaled && sparse)
    return "block-scaled kinds have no sparse form";
  if (k != (sparse ? 2 * dense_k : dense_k))
    return "K does not match the .kind (sparse doubles the dense K)";
  // Block-scaled kinds start at M=128 even for cta_group::1; the other
  // kinds allow M=64 there. cta_group::2 spans M=128 or M=256.
  if (cta_group == 1) {
    if (block_scaled ? (m != 128) : (m != 64 && m != 128))
      return "M is not supported for this .kind with cta_group::1";
  } else if (m != 128 && m != 256) {
    return "M must be 128 or 256 with cta_group::2";
  }
  if (kind == TCGEN05_MMA_KIND_I8) {
    // cta_group::1: N in {8,16,24,32} then steps of 16; ::2: steps of 32.
    if (cta_group == 1) {
      if (n < 8 || n > 256 || n % 8 != 0 || (n > 32 && n % 16 != 0))
        return "N must be 8/16/24/32 or a multiple of 16 up to 256 "
               "for kind::i8 cta_group::1";
    } else if (n < 32 || n > 256 || n % 32 != 0) {
      return "N must be a multiple of 32 up to 256 for kind::i8 "
             "cta_group::2";
    }
    return nullptr;
  }
  if (cta_group == 1) {
    if (n < 8 || n > 256 || n % 8 != 0)
      return "N must be a multiple of 8 in [8,256] with cta_group::1";
  } else if (n < 16 || n > 256 || n % 16 != 0) {
    return "N must be a multiple of 16 in [16,256] with cta_group::2";
  }
  return nullptr;
}

unsigned tcgen05_ldst_registers_per_thread(tcgen05_ldst_shape_kind_t shape,
                                           unsigned num) {
  unsigned registers_per_num = 0;
  switch (shape) {
  case TCGEN05_LDST_SHAPE_16X64B:
  case TCGEN05_LDST_SHAPE_32X32B:
  case TCGEN05_LDST_SHAPE_16X32BX2:
    registers_per_num = 1;
    break;
  case TCGEN05_LDST_SHAPE_16X128B:
    registers_per_num = 2;
    break;
  case TCGEN05_LDST_SHAPE_16X256B:
    registers_per_num = 4;
    break;
  default:
    return 0;
  }
  if (num == 0 || num > 128 || (num & (num - 1)) != 0)
    return 0;
  const unsigned registers = registers_per_num * num;
  // PTX caps the vector at 128 b32 registers per thread, which is what
  // makes e.g. .16x256b.x64 and .16x128b.x128 illegal.
  return registers <= 128 ? registers : 0;
}

const char *tcgen05_ldst_shape_error(tcgen05_ldst_shape_kind_t shape, unsigned num,
                                     unsigned vector_nelem) {
  const unsigned registers = tcgen05_ldst_registers_per_thread(shape, num);
  if (registers == 0)
    return "shape/.num combination is not PTX-legal (the register "
           "vector would exceed 128 b32 registers per thread)";
  if (vector_nelem != registers)
    return "register vector length does not match the shape/.num "
           "combination";
  return nullptr;
}

tcgen05_mma_descriptor_t tcgen05_decode_f16_mma_descriptor(uint32_t idesc,
                                                           unsigned cta_group) {
  const bool sparse = ((idesc >> 2) & 0x1) != 0;
  return tcgen05_decode_mma_descriptor(idesc, TCGEN05_MMA_KIND_F16, cta_group,
                                       sparse);
}

tcgen05_layout_t tcgen05_mma_layout(const tcgen05_mma_descriptor_t &desc) {
  if (desc.cta_group == 2) {
    if (desc.m == 256)
      return TCGEN05_LAYOUT_A;
    return desc.sparse ? TCGEN05_LAYOUT_C : TCGEN05_LAYOUT_B;
  }
  return desc.m == 128 ? TCGEN05_LAYOUT_D : TCGEN05_LAYOUT_F;
}

uint32_t tcgen05_rows_per_cta(const tcgen05_mma_descriptor_t &desc) {
  return desc.cta_group == 2 ? desc.m / 2 : desc.m;
}

bool tcgen05_layout_half_datapath(tcgen05_layout_t layout) {
  return layout == TCGEN05_LAYOUT_C || layout == TCGEN05_LAYOUT_F;
}

tcgen05_tmem_cell_t tcgen05_d_cell(tcgen05_layout_t layout, uint32_t n_dim,
                                   uint32_t lane_alignment, uint32_t m_local,
                                   uint32_t n) {
  switch (layout) {
  case TCGEN05_LAYOUT_A: // 128 rows/CTA, all lanes, N columns
  case TCGEN05_LAYOUT_D: // 128 rows, all lanes, N columns
    return tcgen05_tmem_cell_t{m_local, n};
  case TCGEN05_LAYOUT_B: { // 64 rows/CTA, N/2 columns, N halves stacked
    const uint32_t half = n_dim / 2;
    return tcgen05_tmem_cell_t{m_local + 64 * (n / half), n % half};
  }
  case TCGEN05_LAYOUT_C: // 64 rows/CTA, half lanes, N columns
  case TCGEN05_LAYOUT_F: // 64 rows, half lanes, N columns
    return tcgen05_tmem_cell_t{
        32 * (m_local / 16) + (m_local % 16) + lane_alignment, n};
  }
  fail("tcgen05_d_cell: unknown layout");
}

uint32_t tcgen05_a_tmem_lane(tcgen05_layout_t layout, uint32_t lane_alignment,
                             uint32_t m_local) {
  if (tcgen05_layout_half_datapath(layout))
    return 32 * (m_local / 16) + (m_local % 16) + lane_alignment;
  return m_local;
}

tcgen05_sparse_meta_cell_t
tcgen05_sparse_meta_cell(tcgen05_layout_t layout, uint32_t lane_alignment,
                         uint8_t selector, uint32_t m_local, uint32_t chunk) {
  // Rows are grouped by 32-lane subpartition: 32 rows for the full
  // layouts (A/D), 16 rows for the half-datapath layouts (C/F), where
  // lane_alignment selects the used half of each subpartition.
  const uint32_t rows_per_subpartition =
      tcgen05_layout_half_datapath(layout) ? 16 : 32;
  const uint32_t subpartition = m_local / rows_per_subpartition;
  const uint32_t r = m_local % rows_per_subpartition;
  tcgen05_sparse_meta_cell_t cell;
  cell.lane = subpartition * 32 + lane_alignment + (r % 8) +
              (chunk >= 4 ? 8 : 0) + (r >= 16 ? 16 : 0);
  cell.column = selector;
  cell.bit_offset = ((r / 8) % 2) * 16 + (chunk % 4) * 4;
  return cell;
}

uint32_t tcgen05_sparse_index_positions(tcgen05_mma_kind_t kind, uint32_t index,
                                        uint32_t *positions) {
  if (kind == TCGEN05_MMA_KIND_TF32) {
    // 1:2 granularity; the only meaningful indices are 0b0100 (the
    // stored element is K position 0 of the pair) and 0b1110
    // (position 1).
    if (index == 0x4) {
      positions[0] = 0;
      return 1;
    }
    if (index == 0xe) {
      positions[0] = 1;
      return 1;
    }
    fail("tcgen05.mma.sp kind::tf32 sparsity metadata index is not one of "
         "the PTX meaningful values (0b0100, 0b1110)");
  }
  // f16 2:4 granularity. The PTX meaningful indices are
  // 0100 1000 1100 1001 1101 0110 1110, encoding the two stored
  // elements' positions in the 4-wide chunk as (index & 3) and
  // (index >> 2) & 3, in packed order.
  switch (index) {
  case 0x4:
  case 0x8:
  case 0xc:
  case 0x9:
  case 0xd:
  case 0x6:
  case 0xe:
    positions[0] = index & 0x3;
    positions[1] = (index >> 2) & 0x3;
    return 2;
  default:
    fail("tcgen05.mma.sp kind::f16 sparsity metadata index is not one of "
         "the PTX meaningful values");
  }
}

} // namespace flash_gpgpu_sim
