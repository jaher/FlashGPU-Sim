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
// transpose-B shape table).
void validate_transpose_b_n(unsigned cta_group, uint32_t n, bool transpose_b,
                            bool b_is_8bit) {
  if (!transpose_b || !b_is_8bit)
    return;
  const uint32_t step = cta_group == 2 ? 32 : 16;
  if (n < 16 || n > 256 || n % step != 0)
    fail("tcgen05.mma transpose B with an 8-bit B operand requires "
         "N=16..256 in steps of 16 (cta_group::1) or 32 "
         "(cta_group::2)");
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
                                    bool sparse, uint32_t m, uint32_t n,
                                    bool ws) {
  if (ws) {
    // .ws / .ws.sp (PTX ISA shape table): cta_group::1 only, kinds
    // f16/tf32/f8f6f4/i8 (no block-scaled .ws), M=32/64/128, dense
    // N=64/128/256, sparse N=64/128.
    if (kind == TCGEN05_MMA_KIND_MXF8F6F4 || kind == TCGEN05_MMA_KIND_MXF4 ||
        kind == TCGEN05_MMA_KIND_MXF4NVF4)
      return "tcgen05.mma.ws has no block-scaled form";
    if (cta_group != 1)
      return "tcgen05.mma.ws requires cta_group::1";
    if (m != 32 && m != 64 && m != 128)
      return "tcgen05.mma.ws requires M=32, M=64 or M=128";
    if (sparse) {
      if (n != 64 && n != 128)
        return "tcgen05.mma.ws.sp requires N=64 or N=128";
    } else if (n != 64 && n != 128 && n != 256) {
      return "tcgen05.mma.ws requires N=64, N=128 or N=256";
    }
    return "";
  }
  // PTX Table 38 shape sets.  Non-block kinds: cta_group::1 M=64/128
  // with N in steps of 8, cta_group::2 M=128/256 with N in steps of
  // 16 (i8 has its own small-N set, below).  Block-scaled kinds:
  // cta_group::1 M=128 only, cta_group::2 M=128/256 dense but
  // M=256 only sparse, N steps 8 (::1) / 16 (::2).
  if (cta_group != 1 && cta_group != 2)
    return "tcgen05.mma cta_group must be ::1 or ::2";
  if (n < 8 || n > 256)
    return "tcgen05.mma N must be in [8, 256]";
  const bool block_scaled = kind == TCGEN05_MMA_KIND_MXF8F6F4 ||
                            kind == TCGEN05_MMA_KIND_MXF4 ||
                            kind == TCGEN05_MMA_KIND_MXF4NVF4;
  if (block_scaled) {
    if (cta_group == 1) {
      if (m != 128)
        return "tcgen05.mma block-scaled cta_group::1 requires M=128";
      if (n % 8 != 0)
        return "tcgen05.mma block-scaled cta_group::1 requires N in "
               "steps of 8";
    } else {
      if (sparse && m != 256)
        return "tcgen05.mma.sp block-scaled cta_group::2 requires "
               "M=256";
      if (!sparse && m != 128 && m != 256)
        return "tcgen05.mma block-scaled cta_group::2 requires "
               "M=128 or M=256";
      if (n % 16 != 0)
        return "tcgen05.mma block-scaled cta_group::2 requires N in "
               "steps of 16";
    }
    return "";
  }
  if (cta_group == 1) {
    if (m != 64 && m != 128)
      return "tcgen05.mma cta_group::1 (non-.ws) requires M=64 or "
             "M=128";
    if (kind == TCGEN05_MMA_KIND_I8) {
      // PTX i8 cta_group::1 N set: {8,16,24,32,48,...,256}.
      if (!(n == 8 || n == 16 || n == 24 || (n >= 32 && n % 16 == 0)))
        return "tcgen05.mma kind::i8 cta_group::1 requires N in "
               "{8,16,24,32,48,...,256}";
    } else if (n % 8 != 0) {
      return "tcgen05.mma cta_group::1 requires N in steps of 8";
    }
  } else {
    if (m != 128 && m != 256)
      return "tcgen05.mma cta_group::2 requires M=128 or M=256";
    if (kind == TCGEN05_MMA_KIND_I8) {
      if (n % 32 != 0)
        return "tcgen05.mma kind::i8 cta_group::2 requires N in "
               "steps of 32";
    } else if (n % 16 != 0) {
      return "tcgen05.mma cta_group::2 requires N in steps of 16";
    }
  }
  return "";
}

tcgen05_zero_column_mask_t
tcgen05_decode_zero_column_mask(uint64_t desc, uint32_t m, uint32_t n) {
  if (((desc >> 36) & 0x7) != 0 || ((desc >> 62) & 0x3) != 0)
    fail("tcgen05.mma.ws zero-column-mask descriptor reserved bits "
         "36-38 and 62-63 must be zero");
  tcgen05_zero_column_mask_t result;
  result.mask.assign(n, 0);
  result.enable = ((desc >> 39) & 0x1) != 0;
  if (!result.enable)
    return result; // all-zero mask, zero shift, other fields ignored
  const uint32_t skip_span = static_cast<uint32_t>((desc >> 40) & 0xff);
  const uint32_t use_span = static_cast<uint32_t>((desc >> 48) & 0xff);
  result.column_shift = static_cast<uint32_t>((desc >> 56) & 0x3f);
  const uint32_t max_shift = m == 32 ? 16 : 32;
  if (result.column_shift > max_shift)
    fail("tcgen05.mma.ws zero-column-mask column shift exceeds the "
         "maximum for this M (16 for M=32, 32 otherwise)");
  const uint32_t submasks = m == 128 ? 1 : (m == 64 ? 2 : 4);
  if (m != 128 && m != 64 && m != 32)
    fail("tcgen05.mma.ws zero-column-mask requires M=32, M=64 or M=128");
  const uint32_t sub_n = n / submasks;
  for (uint32_t i = 0; i < submasks; ++i) {
    const uint32_t start_count =
        static_cast<uint32_t>((desc >> (8 * i)) & 0xff);
    uint32_t bit = static_cast<uint32_t>((desc >> (32 + i)) & 0x1);
    // First span is shortened by start_count already-consumed LSBs;
    // a start count covering the whole first span rolls into the
    // following spans.
    uint32_t remaining = (bit ? skip_span : use_span) + 1;
    uint32_t skip_ahead = start_count;
    while (skip_ahead >= remaining) {
      skip_ahead -= remaining;
      bit ^= 1;
      remaining = (bit ? skip_span : use_span) + 1;
    }
    remaining -= skip_ahead;
    for (uint32_t j = 0; j < sub_n; ++j) {
      result.mask[i * sub_n + j] = static_cast<uint8_t>(bit);
      if (--remaining == 0) {
        bit ^= 1;
        remaining = (bit ? skip_span : use_span) + 1;
      }
    }
  }
  return result;
}

namespace {
// idesc bits 30-31: maximum B-reuse shift for .ws, encoding
// 0/8/16/32 columns.  Nonzero outside .ws is illegal.
uint32_t decode_max_b_reuse_shift(uint32_t idesc, bool ws) {
  const uint32_t code = (idesc >> 30) & 0x3;
  if (!ws && code != 0)
    fail("tcgen05.mma maximum-shift field (idesc bits 30-31) is only "
         "valid for .ws");
  const uint32_t shifts[4] = {0, 8, 16, 32};
  return shifts[code];
}
} // namespace

tcgen05_mma_descriptor_t tcgen05_decode_mma_descriptor(uint32_t idesc,
                                                       tcgen05_mma_kind_t kind,
                                                       unsigned cta_group,
                                                       bool sparse, bool ws) {
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.ws = ws;
  decoded.max_b_reuse_shift = decode_max_b_reuse_shift(idesc, ws);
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
      tcgen05_mma_shape_error(kind, cta_group, sparse, decoded.m, decoded.n, ws);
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
                                     tcgen05_mma_kind_t kind, bool sparse,
                                     bool ws, unsigned compute_capability) {
  if (kind != TCGEN05_MMA_KIND_F8F6F4 && kind != TCGEN05_MMA_KIND_I8)
    fail("tcgen05_decode_narrow_mma_descriptor: kind must be f8f6f4 "
         "or i8");
  // .kind::i8 is legal only on sm_100a/sm_101a/sm_110a; it is removed
  // on sm_103a (Blackwell Ultra), sm_107a, and sm_120 (warp IMMA remains).
  if (kind == TCGEN05_MMA_KIND_I8 && compute_capability != 100 &&
      compute_capability != 101 && compute_capability != 110)
    fail("tcgen05.mma .kind::i8 is legal only on sm_100a/sm_101a/sm_110a "
         "and is not supported on sm_103a/sm_107a/sm_120 (fail-closed)");
  tcgen05_mma_descriptor_t decoded;
  decoded.kind = kind;
  decoded.cta_group = cta_group;
  decoded.ws = ws;
  decoded.max_b_reuse_shift = decode_max_b_reuse_shift(idesc, ws);
  decoded.sparsity_selector = static_cast<uint8_t>(idesc & 0x3);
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
  // Sparse A is packed Mx(K/2) with 2:4 granularity; logical K
  // doubles from 32 to 64.
  decoded.k = decoded.sparse ? 64 : 32;

  if (decoded.sparse != sparse)
    fail("tcgen05.mma instruction descriptor sparsity bit does not "
         "match the .sp qualifier");
  // The sparsity selector exists only for f16/tf32; for f8f6f4/i8 it
  // must be zero (all metadata columns are selected).
  if (decoded.sparsity_selector != 0)
    fail("tcgen05.mma kind::f8f6f4/i8 sparsity selector must be zero");
  if (((idesc >> 6) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 6 must be "
         "zero");
  if (((idesc >> 23) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 23 must be "
         "zero");
  if (((idesc >> 29) & 0x1) != 0)
    fail("tcgen05.mma instruction descriptor reserved bit 29 must be "
         "zero");
  const std::string shape_error = tcgen05_mma_shape_error(
      kind, cta_group, sparse, decoded.m, decoded.n, ws);
  if (!shape_error.empty()) {
    std::fprintf(stderr, "GPGPU-Sim ERROR: %s (M=%u N=%u)\n",
                 shape_error.c_str(), decoded.m, decoded.n);
    std::abort();
  }
  if (kind == TCGEN05_MMA_KIND_F8F6F4) {
    if (decoded.saturate)
      fail("tcgen05.mma kind::f8f6f4 saturate bit must be zero");
    if (decoded.d_type > 1)
      fail("tcgen05.mma kind::f8f6f4 D type must be f16 (0) or "
           "f32 (1)");
    if (!tcgen05_narrow_format_supported(decoded.a_type) ||
        !tcgen05_narrow_format_supported(decoded.b_type))
      fail("tcgen05.mma kind::f8f6f4 A/B format field is not a PTX "
           "E4M3/E5M2/E3M2/E2M3/E2M1 encoding");
    // MN-major (transposed) operands exist only for 8-bit formats;
    // sub-byte E3M2/E2M3/E2M1 operands are K-major only.
    if ((decoded.transpose_a &&
         tcgen05_narrow_format_bits(decoded.a_type) != 8) ||
        (decoded.transpose_b &&
         tcgen05_narrow_format_bits(decoded.b_type) != 8))
      fail("tcgen05.mma kind::f8f6f4 transpose requires an 8-bit "
           "format; sub-byte operands are K-major only");
    validate_transpose_b_n(cta_group, decoded.n, decoded.transpose_b,
                           tcgen05_narrow_format_bits(decoded.b_type) == 8);
  } else {
    validate_transpose_b_n(cta_group, decoded.n, decoded.transpose_b, true);
    if (decoded.d_type != 2)
      fail("tcgen05.mma kind::i8 D type must be s32 (2)");
    if ((decoded.a_type != TCGEN05_I8_FORMAT_U8 &&
         decoded.a_type != TCGEN05_I8_FORMAT_S8) ||
        (decoded.b_type != TCGEN05_I8_FORMAT_U8 &&
         decoded.b_type != TCGEN05_I8_FORMAT_S8))
      fail("tcgen05.mma kind::i8 A/B format field must be u8 (0) or "
           "s8 (1)");
    if (decoded.negate_a || decoded.negate_b)
      fail("tcgen05.mma kind::i8 does not support operand negation");
  }
  return decoded;
}

tcgen05_mma_descriptor_t tcgen05_decode_block_scaled_mma_descriptor(
    uint32_t idesc, unsigned cta_group, tcgen05_mma_kind_t kind,
    tcgen05_scale_qualifier_t scale_qualifier,
    unsigned compute_capability, bool sparse) {
  if (kind != TCGEN05_MMA_KIND_MXF8F6F4 &&
      kind != TCGEN05_MMA_KIND_MXF4 &&
      kind != TCGEN05_MMA_KIND_MXF4NVF4)
    fail("tcgen05_decode_block_scaled_mma_descriptor: kind must be "
         "mxf8f6f4, mxf4 or mxf4nvf4");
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

  if (decoded.sparse != sparse)
    fail("tcgen05.mma instruction descriptor sparsity bit does not "
         "match the .sp qualifier");
  // Block-scaled descriptors have no sparsity-selector field; bits
  // 0-1 are reserved and the selector is assumed zero (all metadata
  // columns selected).
  if ((idesc & 0x3) != 0)
    fail("tcgen05.mma block-scaled descriptor reserved bits 0-1 "
         "must be zero");
  if (((idesc >> 6) & 0x1) != 0)
    fail("tcgen05.mma block-scaled descriptor reserved bit 6 must "
         "be zero");
  // Bits 24-26 carry the UE5M3 scale type and the 128-lane
  // scale-factor layout on later architectures; neither is modeled.
  if (((idesc >> 24) & 0x7) != 0)
    fail("tcgen05.mma block-scaled descriptor bits 24-26 (UE5M3 "
         "scale type / 128-lane scale layout) are not supported");
  // .scale_vec::1X/2X/4X requires sm_100a; on sm_103a/sm_107a/sm_110a+
  // block-scaled forms must use .block16/.block32 (PTX 8.8 family split).
  if (compute_capability != 100 &&
      (scale_qualifier == TCGEN05_SCALE_QUALIFIER_VEC_1X ||
       scale_qualifier == TCGEN05_SCALE_QUALIFIER_VEC_2X ||
       scale_qualifier == TCGEN05_SCALE_QUALIFIER_VEC_4X))
    fail("tcgen05.mma .scale_vec::NX requires sm_100a; use "
         ".block16/.block32 on sm_103a/sm_107a/sm_110a+ (fail-closed)");
  const std::string shape_error =
      tcgen05_mma_shape_error(kind, cta_group, sparse, decoded.m,
                              decoded.n);
  if (!shape_error.empty()) {
    std::fprintf(stderr, "GPGPU-Sim ERROR: %s (M=%u N=%u)\n",
                 shape_error.c_str(), decoded.m, decoded.n);
    std::abort();
  }

  if (kind == TCGEN05_MMA_KIND_MXF8F6F4) {
    // 2:4 sparse: logical K doubles 32 -> 64; the scale-vector
    // count does not change, so one scale covers all 64 sparse K.
    decoded.k = decoded.sparse ? 64 : 32;
    if (((idesc >> 31) & 0x1) != 0)
      fail("tcgen05.mma kind::mxf8f6f4 descriptor reserved bit 31 "
           "must be zero");
    if (((idesc >> 3) & 0x1) != 0)
      fail("tcgen05.mma kind::mxf8f6f4 descriptor reserved bit 3 "
           "must be zero");
    if (decoded.scale_format != TCGEN05_SCALE_FORMAT_UE8M0)
      fail("tcgen05.mma kind::mxf8f6f4 scale type must be UE8M0");
    if (scale_qualifier != TCGEN05_SCALE_QUALIFIER_VEC_1X &&
        scale_qualifier != TCGEN05_SCALE_QUALIFIER_BLOCK32)
      fail("tcgen05.mma kind::mxf8f6f4 requires .scale_vec::1X "
           "(.block32)");
    decoded.scale_vec = 1;
    if (!tcgen05_narrow_format_supported(decoded.a_type) ||
        !tcgen05_narrow_format_supported(decoded.b_type))
      fail("tcgen05.mma kind::mxf8f6f4 A/B format field is not a "
           "PTX E4M3/E5M2/E3M2/E2M3/E2M1 encoding");
    // MN-major only for 8-bit formats; sub-byte is K-major only.
    if ((decoded.transpose_a &&
         tcgen05_narrow_format_bits(decoded.a_type) != 8) ||
        (decoded.transpose_b &&
         tcgen05_narrow_format_bits(decoded.b_type) != 8))
      fail("tcgen05.mma kind::mxf8f6f4 transpose requires an 8-bit "
           "format; sub-byte operands are K-major only");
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
    if (decoded.sparse) {
      // 4:8-in-pairs sparse: logical K doubles 64 -> 128.  The K=96
      // encoding is dense-only; in sparse form it is rejected
      // rather than silently truncated.
      if (k_field != 0)
        fail("tcgen05.mma kind::mxf4/mxf4nvf4 K=96 form (K field) "
             "is dense-only and not valid with .sp");
      decoded.k = 128;
    } else {
      if (k_field == 3)
        fail("tcgen05.mma kind::mxf4 K field value 3 is reserved");
      if (k_field == 2)
        fail("tcgen05.mma kind::mxf4 K=128 form (sm_107f) is not "
             "supported");
      decoded.k = k_field == 1 ? 96 : 64;
      // Dense K=96 with cta_group::2 is 256xNx96 only (PTX Table
      // 48); 128xNx96 is not a form.
      if (decoded.k == 96 && cta_group == 2 && decoded.m != 256)
        fail("tcgen05.mma kind::mxf4 K=96 with cta_group::2 "
             "requires M=256 (fail-closed)");
      if (decoded.k == 96 && compute_capability != 103 &&
          compute_capability != 107)
        fail("tcgen05.mma kind::mxf4 K=96 requires sm_103a/sm_107a; "
             "it is not available on sm_100a (B200)");
    }
    if (decoded.a_type != TCGEN05_MXF4_FORMAT_E2M1 ||
        (decoded.b_type & 0x3) != TCGEN05_MXF4_FORMAT_E2M1)
      fail("tcgen05.mma kind::mxf4/mxf4nvf4 A/B format field must "
           "be E2M1");
    if (((idesc >> 12) & 0x1) != 0)
      fail("tcgen05.mma kind::mxf4/mxf4nvf4 descriptor reserved "
           "bit 12 must be zero");
    if (decoded.transpose_a || decoded.transpose_b)
      fail("tcgen05.mma kind::mxf4/mxf4nvf4 operands are K-major "
           "only (no transpose)");

    // Resolve the qualifier against K (PTX Table 68): .scale_vec
    // counts scale factors per row at any K, while .block32/.block16
    // fix the K extent per scale factor, giving 3X/6X at dense
    // K=96.  Sparse K doubles but the scale-vector count does not,
    // so .block32/.block16 resolve against the dense K extent
    // (64 for mxf4 kinds) and each scale then covers twice as many
    // logical K elements.
    const uint32_t scale_k = decoded.sparse ? decoded.k / 2 : decoded.k;
    switch (scale_qualifier) {
    case TCGEN05_SCALE_QUALIFIER_VEC_2X:
      decoded.scale_vec = 2;
      break;
    case TCGEN05_SCALE_QUALIFIER_VEC_4X:
      if (kind != TCGEN05_MMA_KIND_MXF4NVF4)
        fail("tcgen05.mma kind::mxf4 does not support "
             ".scale_vec::4X");
      decoded.scale_vec = 4;
      break;
    case TCGEN05_SCALE_QUALIFIER_BLOCK32:
      decoded.scale_vec = scale_k / 32;
      break;
    case TCGEN05_SCALE_QUALIFIER_BLOCK16:
      if (kind != TCGEN05_MMA_KIND_MXF4NVF4)
        fail("tcgen05.mma kind::mxf4 does not support .block16");
      decoded.scale_vec = scale_k / 16;
      break;
    default:
      fail("tcgen05.mma mxf4 kinds require .scale_vec::2X/.block32 "
           "(or .scale_vec::4X/.block16 for mxf4nvf4)");
    }
    if (kind == TCGEN05_MMA_KIND_MXF4) {
      if (decoded.scale_format != TCGEN05_SCALE_FORMAT_UE8M0)
        fail("tcgen05.mma kind::mxf4 scale type must be UE8M0");
    } else if (decoded.scale_format == TCGEN05_SCALE_FORMAT_UE4M3) {
      // NVFP4 UE4M3 scales exist only in the 16-element-block forms
      // (.block16, or .scale_vec::4X); UE8M0 allows every form.
      if (scale_qualifier != TCGEN05_SCALE_QUALIFIER_BLOCK16 &&
          scale_qualifier != TCGEN05_SCALE_QUALIFIER_VEC_4X)
        fail("tcgen05.mma kind::mxf4nvf4 UE4M3 scales require "
             ".block16 or .scale_vec::4X");
    }
  }

  // Scale-factor ID legality by effective scale_vec (PTX scale
  // layout figures): 1X and 3X take any ID 0-3 (3X spills past the
  // first TMEM word), 2X and 6X take 0 or 2, 4X takes 0.
  const uint32_t scale_vec = decoded.scale_vec;
  if (scale_vec != 1 && scale_vec != 2 && scale_vec != 3 &&
      scale_vec != 4 && scale_vec != 6)
    fail("tcgen05.mma block-scaled scale_vec must be 1, 2, 3, 4 or 6");
  if ((scale_vec == 2 || scale_vec == 6) &&
      ((decoded.a_scale_factor_id % 2) != 0 ||
       (decoded.b_scale_factor_id % 2) != 0))
    fail("tcgen05.mma scale-factor IDs must be 0 or 2 for this "
         "scale_vec form");
  if (scale_vec == 4 &&
      (decoded.a_scale_factor_id != 0 ||
       decoded.b_scale_factor_id != 0))
    fail("tcgen05.mma .scale_vec::4X scale-factor IDs must be zero");
  if (decoded.a_scale_factor_id + scale_vec > 4 &&
      scale_vec != 3 && scale_vec != 6)
    fail("tcgen05.mma block-scaled scale-factor ID is out of range "
         "for scale_vec");
  if (decoded.b_scale_factor_id + scale_vec > 4 &&
      scale_vec != 3 && scale_vec != 6)
    fail("tcgen05.mma block-scaled scale-factor ID is out of range "
         "for scale_vec");
  return decoded;
}

uint32_t tcgen05_shared_k_major_chunk_address(
    const tcgen05_shared_descriptor_t &desc, uint32_t matrix_row,
    uint32_t packed_k_byte, uint32_t row_bytes) {
  assert((packed_k_byte % 16) == 0);
  if (desc.leading_dimension_absolute) {
    // PTX ISA 9.7.18.3.1.2 (sm_103a K=48B absolute leading-dimension mode):
    // splits 48B K-rows across two 128B-aligned swizzled chunks; chunk 0
    // starts at start_address (up to the 128B line end) and chunk 1 starts
    // at leading_dimension_byte_offset (absolute CTA SMEM address).
    if (desc.swizzle_mode != 2)
      fail("tcgen05 absolute leading-dimension mode requires 128B swizzle "
           "(16B atomicity, swizzle_mode=2)");
    if (desc.base_offset != 0)
      fail("tcgen05 absolute leading-dimension mode requires base_offset == 0");
    if (row_bytes != 48)
      fail("tcgen05 absolute leading-dimension mode is defined for K=48B "
           "(K=96 FP4) operands only");
    const uint32_t start_off = desc.start_address & 0x7fu;
    const uint32_t chunk0_bytes = 128u - start_off;
    const uint32_t sbo = desc.stride_dimension_byte_offset != 0
                             ? desc.stride_dimension_byte_offset
                             : 8u * 128u;
    if (packed_k_byte < chunk0_bytes) {
      const uint32_t base = desc.start_address & ~0x7fu;
      const uint32_t offset = (matrix_row / 8) * sbo +
                              (matrix_row % 8) * 128u + start_off +
                              packed_k_byte;
      return apply_swizzle(base, offset, 128u);
    }
    const uint32_t chunk1_addr = desc.leading_dimension_byte_offset;
    const uint32_t chunk1_off = chunk1_addr & 0x7fu;
    const uint32_t k_in_chunk1 = packed_k_byte - chunk0_bytes;
    if (chunk1_off + k_in_chunk1 >= 128u)
      fail("tcgen05 absolute leading-dimension mode chunk 1 overflows 128B "
           "boundary");
    const uint32_t base = chunk1_addr & ~0x7fu;
    const uint32_t offset = (matrix_row / 8) * sbo +
                            (matrix_row % 8) * 128u + chunk1_off +
                            k_in_chunk1;
    return apply_swizzle(base, offset, 128u);
  }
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

const char *tcgen05_mma_shape_error_with_k(tcgen05_mma_kind_t kind,
                                           unsigned cta_group,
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
  const bool mxf4_kind = kind == TCGEN05_MMA_KIND_MXF4 ||
                         kind == TCGEN05_MMA_KIND_MXF4NVF4;
  if (k != (sparse ? 2 * dense_k : dense_k) &&
      !(mxf4_kind && !sparse && k == 96))
    return "K does not match the .kind (sparse doubles the dense K; "
           "dense mxf4 K=96 is the sm_103a/sm_107a form)";
  if (block_scaled && sparse && cta_group == 2 && m != 256)
    return "sparse block-scaled cta_group::2 requires M=256";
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
  if (desc.ws) {
    if (desc.m == 128)
      return TCGEN05_LAYOUT_D;
    return desc.m == 64 ? TCGEN05_LAYOUT_E : TCGEN05_LAYOUT_G;
  }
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
  case TCGEN05_LAYOUT_E: { // .ws M=64: N halves stacked on lane halves
    const uint32_t half = n_dim / 2;
    return tcgen05_tmem_cell_t{m_local + 64 * (n / half), n % half};
  }
  case TCGEN05_LAYOUT_G: { // .ws M=32: N quarters on lane quarters
    const uint32_t quarter = n_dim / 4;
    return tcgen05_tmem_cell_t{m_local + 32 * (n / quarter), n % quarter};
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
  // One TMEM column holds eight 4-bit indices per row (chunks 0-7).
  // f16/tf32 (8 chunks/row) select that column with the sparsity
  // selector.  Narrow/block-scaled kinds have 16 chunks/row, no
  // selector (assumed 0, all columns selected), so chunks 8-15 use
  // the next TMEM column with the same lane/bit pattern.
  const uint32_t chunk_in_column = chunk % 8;
  cell.lane = subpartition * 32 + lane_alignment + (r % 8) +
              (chunk_in_column >= 4 ? 8 : 0) + (r >= 16 ? 16 : 0);
  cell.column = selector + chunk / 8;
  cell.bit_offset = ((r / 8) % 2) * 16 + (chunk_in_column % 4) * 4;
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
  // 2:4 granularity (f16, f8f6f4, mxf8f6f4, i8) and, for
  // mxf4/mxf4nvf4, 4:8 granularity in 2-element pairs: the same
  // seven PTX meaningful indices 0100 1000 1100 1001 1101 0110 1110
  // encode the two stored positions (2:4) or the two stored pair
  // positions (mxf4) as (index & 3) and (index >> 2) & 3, in packed
  // order.  For mxf4 each pair position p expands to K positions
  // 2p and 2p+1 of the 8-wide chunk.
  switch (index) {
  case 0x4:
  case 0x8:
  case 0xc:
  case 0x9:
  case 0xd:
  case 0x6:
  case 0xe: {
    const uint32_t first = index & 0x3;
    const uint32_t second = (index >> 2) & 0x3;
    if (kind == TCGEN05_MMA_KIND_MXF4 ||
        kind == TCGEN05_MMA_KIND_MXF4NVF4) {
      positions[0] = 2 * first;
      positions[1] = 2 * first + 1;
      positions[2] = 2 * second;
      positions[3] = 2 * second + 1;
      return 4;
    }
    positions[0] = first;
    positions[1] = second;
    return 2;
  }
  default:
    fail("tcgen05.mma.sp sparsity metadata index is not one of the "
         "PTX meaningful values");
  }
}

void tcgen05_validate_kind_bf16_descriptor(
    const tcgen05_mma_descriptor_t &desc) {
  assert(desc.a_type == TCGEN05_MMA_TYPE_FIELD_ONE &&
         desc.b_type == TCGEN05_MMA_TYPE_FIELD_ONE &&
         ".kind::bf16 requires BF16 A and B input types in idesc");
}

} // namespace flash_gpgpu_sim
