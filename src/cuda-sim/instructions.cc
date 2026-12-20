#include "../gpgpu-sim/flash/funnel_shift.h"
#include "../gpgpu-sim/flash/bit_scan.h"
#include "../gpgpu-sim/flash/fp32_fma.h"
// Copyright (c) 2009-2021, Tor M. Aamodt, Wilson W.L. Fung, Ali Bakhoda,
// Jimmy Kwa, George L. Yuan, Vijay Kandiah, Nikos Hardavellas,
// Mahmoud Khairy, Junrui Pan, Timothy G. Rogers
// The University of British Columbia, Northwestern University, Purdue
// University All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
// 3. Neither the names of The University of British Columbia, Northwestern
//    University nor the names of their contributors may be used to
//    endorse or promote products derived from this software without specific
//    prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "instructions.h"
#include "../gpgpu-sim/flash/mma/mma_trace.h"
#include "../gpgpu-sim/flash/mma/tensor_mma.h"
#include "cache_policy_atom.h"
#include "half.h"
#include "half.hpp"
#include "opcodes.h"
#include "ptx_ir.h"
#include "ptx_sim.h"
typedef void *yyscan_t;
class ptx_recognizer;
#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include "../abstract_hardware_model.h"
#include "../gpgpu-sim/gpu-sim.h"
#include "../gpgpu-sim/shader.h"
#include "../gpgpu-sim/flash/elect.h"
#include "../gpgpu-sim/flash/cluster_launch_control.h"
#include "../gpgpu-sim/flash/mbarrier.h"
#include "../gpgpu-sim/flash/fabric_endpoint.h"
#include "../gpgpu-sim/flash/ld_st_matrix.h"
#include "../gpgpu-sim/flash/tcgen05.h"
#include "../gpgpu-sim/flash/tma.h"
#include "../gpgpu-sim/flash/tb_cluster.h"

#include "../gpgpu-sim/flash/tb_cluster.h"
#include "../trace.h"
#include "cuda-math.h"
#include "cuda_device_printf.h"
#include "ptx.tab.h"
#include "ptx_loader.h"

// Jin: include device runtime for CDP
#include "cuda_device_runtime.h"

#include <stdarg.h>
#include "../../libcuda/gpgpu_context.h"

using half_float::half;

static void normalize_scoped_shared_space(memory_space_t &space,
                                          const ptx_instruction *pI) {
  // .shared::cta / .shared::cluster are address spaces and lex to distinct
  // SHARED_*_OPTION tokens. A bare .cta / .cluster is only a memory scope
  // (e.g. red.relaxed.cta on a generic global pointer) and must not turn
  // the access into shared memory.
  const auto &options = pI->get_options();
  if (std::find(options.begin(), options.end(), SHARED_CTA_OPTION) !=
          options.end() ||
      std::find(options.begin(), options.end(), SHARED_CLUSTER_OPTION) !=
          options.end())
    space = shared_space;
}

static bool ptx_has_option(const ptx_instruction *pI, int option) {
  const auto &options = pI->get_options();
  return std::find(options.begin(), options.end(), option) != options.end();
}

// Reject red/atom forms this simulator does not implement instead of
// crashing (vector operand with a NULL symbol) or silently mis-executing
// (red.cas/exch, red.async dropping its mbarrier operand, red.acquire).
static void reject_unsupported_atom_red(const ptx_instruction *pI,
                                        bool is_red) {
  const char *reason = NULL;
  const bool v2_f32_rmw =
      pI->get_vector() == V2_TYPE && pI->get_type() == F32_TYPE &&
      (pI->get_atomic() == ATOMIC_ADD || pI->get_atomic() == ATOMIC_MIN ||
       pI->get_atomic() == ATOMIC_MAX);
  if (pI->get_vector() != 0 && !v2_f32_rmw)
    reason = "vector form is not supported (only .v2.f32 add/min/max)";
  else if (is_red && ptx_has_option(pI, ASYNC_OPTION) &&
           !((ptx_has_option(pI, RELEASE_OPTION) &&
              (ptx_has_option(pI, GPU_OPTION) ||
               ptx_has_option(pI, SYS_OPTION)) &&
              pI->get_num_operands() == 2 &&
              pI->get_atomic() == ATOMIC_ADD &&
              (pI->get_type() == U32_TYPE || pI->get_type() == S32_TYPE ||
               pI->get_type() == U64_TYPE || pI->get_type() == S64_TYPE)) ||
             (ptx_has_option(pI, RELAXED_OPTION) &&
             ptx_has_option(pI, CLUSTER_OPTION) &&
             ptx_has_option(pI, SHARED_CLUSTER_OPTION) &&
             ptx_has_option(pI, TMA_MBAR_COMPLETE_BYTES) &&
             pI->get_num_operands() == 3 &&
             (pI->get_atomic() == ATOMIC_ADD ||
              pI->get_atomic() == ATOMIC_MIN ||
              pI->get_atomic() == ATOMIC_MAX ||
              pI->get_atomic() == ATOMIC_AND ||
              pI->get_atomic() == ATOMIC_OR ||
              pI->get_atomic() == ATOMIC_XOR ||
              pI->get_atomic() == ATOMIC_INC ||
              pI->get_atomic() == ATOMIC_DEC) &&
             (pI->get_type() == U32_TYPE || pI->get_type() == S32_TYPE ||
              pI->get_type() == B32_TYPE || pI->get_type() == U64_TYPE ||
              pI->get_type() == S64_TYPE || pI->get_type() == B64_TYPE))))
    reason =
        "red.async requires .relaxed.cluster.shared::cluster."
        "mbarrier::complete_tx::bytes with an integer operation/type and "
        "an mbarrier operand, or .release.{gpu,sys}.add.{u32,s32,u64,s64}";
  else if (is_red && ptx_has_option(pI, ACQUIRE_OPTION))
    reason = "red.acquire is not a valid PTX red ordering";
  else if (is_red && (pI->get_atomic() == ATOMIC_CAS ||
                      pI->get_atomic() == ATOMIC_EXCH ||
                      pI->get_atomic() == ATOMIC_POPC))
    reason = "red.cas/exch/popc are not valid PTX red operations";
  if (reason == NULL) return;
  fprintf(stderr, "GPGPU-Sim PTX: ERROR (%s:%u) %s: %s\n",
          pI->source_file(), pI->source_line(),
          is_red ? "red" : "atom", reason);
  fflush(stderr);
  fflush(stdout);
  abort();
}

static bool dsm_note_fabric(ptx_thread_info *thread, const ptx_instruction *pI,
                            flash_gpgpu_sim::dsm_op_kind kind, const void *bytes,
                            size_t nbytes,
                            bool fabric_performs_rmw = true) {
  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  if (!thread->m_dsm_remote || !flash_gpgpu_sim::dsm_fabric_enabled(core))
    return false;
  flash_gpgpu_sim::dsm_lane_op_t op;
  op.kind = kind;
  op.dst_local = thread->m_dsm_dst_cid;
  op.cta_slot = thread->m_dsm_dst_hw_cta;
  op.cta_gen = core->get_cluster()->dsm_cta_gen(op.dst_local, op.cta_slot);
  op.offset = thread->m_dsm_offset;
  op.bytes = (unsigned)nbytes;
  if (bytes && nbytes)
    op.data.assign((const uint8_t *)bytes, (const uint8_t *)bytes + nbytes);
  op.thread = thread;
  op.pI = pI;
  op.type = pI->get_type();
  const unsigned warp_size =
      core->get_config() ? core->get_config()->warp_size : 32;
  op.lane = warp_size ? thread->get_hw_tid() % warp_size : 0;
  op.fabric_performs_rmw = fabric_performs_rmw;
  core->dsm_note_lane_op(std::move(op));
  return true;
}

const char *g_opcode_string[NUM_OPCODES] = {
#define OP_DEF(OP, FUNC, STR, DST, CLASSIFICATION) STR,
#define OP_W_DEF(OP, FUNC, STR, DST, CLASSIFICATION) STR,
#include "opcodes.def"
#undef OP_DEF
#undef OP_W_DEF
};
// Using profiled information::check the TensorCoreMatrixArrangement.xls for
// details
unsigned thread_group_offset(int thread, unsigned wmma_type,
                             unsigned wmma_layout, unsigned type, int stride) {
  unsigned offset;
  unsigned load_a_row[8] = {0, 128, 0, 128, 64, 192, 64, 192};
  unsigned load_a_col[8] = {0, 8, 0, 8, 4, 12, 4, 12};
  unsigned load_b_row[8] = {0, 8, 0, 8, 4, 12, 4, 12};
  unsigned load_b_col[8] = {0, 128, 0, 128, 64, 192, 64, 192};
  unsigned load_c_float_row[8] = {0, 128, 8, 136, 64, 192, 72, 200};
  unsigned load_c_float_col[8] = {0, 8, 128, 136, 4, 12, 132, 140};
  unsigned load_c_half_row[8] = {0, 128, 8, 136, 64, 192, 72, 200};
  unsigned load_c_half_col[8] = {0, 8, 128, 136, 4, 12, 132, 140};
  unsigned thread_group = thread / 4;
  unsigned in_tg_index = thread % 4;

  switch (wmma_type) {
    case LOAD_A:
      if (wmma_layout == ROW)
        offset = load_a_row[thread_group] + 16 * in_tg_index;
      else
        offset = load_a_col[thread_group] + 16 * in_tg_index;
      break;

    case LOAD_B:
      if (wmma_layout == ROW)
        offset = load_b_row[thread_group] + 16 * in_tg_index;
      else
        offset = load_b_col[thread_group] + 16 * in_tg_index;
      break;

    case LOAD_C:
    case STORE_D:
      if (type == F16_TYPE) {
        if (wmma_layout == ROW)
          offset = load_c_half_row[thread_group] + 16 * in_tg_index;
        else
          offset = load_c_half_col[thread_group] + in_tg_index;
      } else {
        if (wmma_layout == ROW)
          offset = load_c_float_row[thread_group];
        else
          offset = load_c_float_col[thread_group];

        switch (in_tg_index) {
          case 0:
            break;
          case 1:
            if (wmma_layout == ROW)
              offset += 16;
            else
              offset += 1;
            break;
          case 2:
            if (wmma_layout == ROW)
              offset += 2;
            else
              offset += 32;
            break;
          case 3:
            if (wmma_layout == ROW)
              offset += 18;
            else
              offset += 33;
            break;
          default:
            abort();
        }
      }
      break;

    default:
      abort();
  }
  offset = (offset / 16) * stride + offset % 16;
  return offset;
}

int acc_float_offset(int index, int wmma_layout, int stride) {
  int c_row_offset[] = {0, 1, 32, 33, 4, 5, 36, 37};
  int c_col_offset[] = {0, 16, 2, 18, 64, 80, 66, 82};
  int offset;

  if (wmma_layout == ROW)
    offset = c_row_offset[index];
  else if (wmma_layout == COL)
    offset = c_col_offset[index];
  else {
    printf("wrong layout");
    abort();
  }
  offset = (offset / 16) * stride + offset % 16;
  return offset;
}

void inst_not_implemented(const ptx_instruction *pI);
void decode_space(memory_space_t &space, ptx_thread_info *thread,
                  const operand_info &op, memory_space *&mem, addr_t &addr);
ptx_reg_t srcOperandModifiers(ptx_reg_t opData, operand_info opInfo,
                              operand_info dstInfo, unsigned type,
                              ptx_thread_info *thread);

// .cc forms write the PTX condition-code carry; other forms leave it alone.
static void ptx_write_carry_if_cc(const ptx_instruction *pI,
                                  ptx_thread_info *thread, int carry) {
  if (ptx_has_option(pI, EXTP_OPTION)) thread->set_carry_flag(carry != 0);
}

void sign_extend(ptx_reg_t &data, unsigned src_size, const operand_info &dst);

static inline float f32_from_bits(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

static inline uint32_t bits_from_f32(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static inline uint16_t f16_bits_from_f32(float value, unsigned rounding_mode) {
  switch (rounding_mode) {
    case RZ_OPTION:
    case RZI_OPTION:
      return half_float::detail::float2half<std::round_toward_zero>(value);
    case RM_OPTION:
    case RMI_OPTION:
      return half_float::detail::float2half<std::round_toward_neg_infinity>(value);
    case RP_OPTION:
    case RPI_OPTION:
      return half_float::detail::float2half<std::round_toward_infinity>(value);
    case RN_OPTION:
    case RNI_OPTION:
    default:
      return half_float::detail::float2half<std::round_to_nearest>(value);
  }
}

static inline void set_fenv_rounding_mode(unsigned rounding_mode) {
  switch (rounding_mode) {
    case RN_OPTION:
    case RNI_OPTION:
      break;
    case RZ_OPTION:
    case RZI_OPTION:
      fesetround(FE_TOWARDZERO);
      break;
    case RM_OPTION:
    case RMI_OPTION:
      fesetround(FE_DOWNWARD);
      break;
    case RP_OPTION:
    case RPI_OPTION:
      fesetround(FE_UPWARD);
      break;
    default:
      assert(0);
      break;
  }
}

static inline float f32_from_f16_bits(uint16_t bits) {
  return half_float::detail::half2float<float>(bits);
}

// Packed half-precision arithmetic for add/sub/mul.f16x2: the two
// half-word lanes of each 32-bit operand are operated on in parallel
// (low half first). .ftz flushes subnormal inputs and results to
// sign-preserving zero; .sat clamps each lane to [0.0, 1.0] with NaN
// and -0.0 flushed to +0.0. Lane results are rounded to f16 with
// rounding_mode (.rn for these forms).
enum class f16x2_op { add, sub, mul };
static inline uint32_t f16x2_arith(uint32_t a, uint32_t b, f16x2_op op,
                                   bool ftz, bool sat,
                                   unsigned rounding_mode) {
  uint32_t result = 0;
  for (unsigned lane = 0; lane < 2; ++lane) {
    const uint16_t a_bits = static_cast<uint16_t>(a >> (16 * lane));
    const uint16_t b_bits = static_cast<uint16_t>(b >> (16 * lane));
    float x = f32_from_f16_bits(a_bits);
    float y = f32_from_f16_bits(b_bits);
    if (ftz) {
      // A subnormal f16 has a zero exponent and a nonzero mantissa.
      if ((a_bits & 0x7c00u) == 0 && (a_bits & 0x03ffu) != 0)
        x = std::copysign(0.0f, x);
      if ((b_bits & 0x7c00u) == 0 && (b_bits & 0x03ffu) != 0)
        y = std::copysign(0.0f, y);
    }
    float r = op == f16x2_op::mul ? x * y
              : op == f16x2_op::sub ? x - y
                                     : x + y;
    if (ftz) {
      // Flush tiny results before .sat/conversion. Hardware detects
      // tininess after rounding with an unbounded exponent, so under
      // .rn a result flushes iff |r| < 2^-14 - 2^-26 (the tie at
      // 2^-14 - 2^-26 rounds up to the smallest normal, 2^-14).
      // Checking the converted f16 bits instead would use the
      // bounded-exponent threshold 2^-14 - 2^-25 and keep results in
      // [2^-14 - 2^-25, 2^-14 - 2^-26) that hardware flushes.
      constexpr float kFtzThreshold = 1.0f / 16384.0f - 1.0f / 67108864.0f;
      if (std::fabs(r) < kFtzThreshold) r = std::copysign(0.0f, r);
    }
    if (sat) {
      if (std::isnan(r) || r <= 0.0f)
        r = 0.0f;
      else if (r > 1.0f)
        r = 1.0f;
    }
    uint16_t r_bits = f16_bits_from_f32(r, rounding_mode);
    if (ftz && (r_bits & 0x7c00u) == 0 && (r_bits & 0x03ffu) != 0)
      r_bits = static_cast<uint16_t>(r_bits & 0x8000u);
    result |= static_cast<uint32_t>(r_bits) << (16 * lane);
  }
  return result;
}

// Packed f16x2 helpers shared by fma/min/max/ex2. .ftz flushes
// subnormal f16 inputs (zero exponent, nonzero mantissa) and results
// that would round to a subnormal f16, to sign-preserving zero.
static inline float f16_lane_value(uint16_t bits, bool ftz) {
  float v = f32_from_f16_bits(bits);
  if (ftz && (bits & 0x7c00u) == 0 && (bits & 0x03ffu) != 0)
    v = std::copysign(0.0f, v);
  return v;
}

static inline uint16_t f16_lane_result(float v, bool ftz, bool sat, bool relu,
                                       unsigned rounding_mode) {
  if (sat) {
    // .sat clamps to [0, 1]; NaN and -0 flush to +0.
    if (std::isnan(v) || v <= 0.0f)
      v = 0.0f;
    else if (v > 1.0f)
      v = 1.0f;
  } else if (relu) {
    if (std::isnan(v)) return 0x7e00u;  // canonical NaN
    if (v < 0.0f) v = 0.0f;
  }
  uint16_t bits = f16_bits_from_f32(v, rounding_mode);
  if (ftz && (bits & 0x7c00u) == 0 && (bits & 0x03ffu) != 0)
    bits = static_cast<uint16_t>(bits & 0x8000u);
  return bits;
}

static inline uint32_t f16x2_pack(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// PTX min/max: the non-NaN operand wins, both NaN gives canonical NaN,
// and -0 orders below +0.
static inline uint16_t f16_minmax_lane(uint16_t a_bits, uint16_t b_bits,
                                       bool is_max) {
  const float a = f32_from_f16_bits(a_bits);
  const float b = f32_from_f16_bits(b_bits);
  if (std::isnan(a) && std::isnan(b)) return 0x7e00u;
  if (std::isnan(a)) return b_bits;
  if (std::isnan(b)) return a_bits;
  if (a == b) {  // only +0/-0 can differ here
    const bool a_neg = (a_bits & 0x8000u) != 0;
    return (is_max == a_neg) ? b_bits : a_bits;
  }
  return ((a > b) == is_max) ? a_bits : b_bits;
}

// Scalar bf16 arithmetic: operands carry the 16-bit bf16 pattern in the low
// half of the register.  Conversion to f32 is exact; conversion back rounds
// per rounding_mode (rn is round-to-nearest-even), canonicalises NaN to
// 0x7fc0, and preserves the sign of zero and infinity.
static inline float f32_from_bf16_bits(uint16_t bits) {
  return f32_from_bits(static_cast<uint32_t>(bits) << 16);
}
static inline uint16_t bf16_bits_from_f32(float value,
                                          unsigned rounding_mode) {
  if (std::isnan(value)) return 0x7fc0u;
  uint32_t bits = bits_from_f32(value);
  uint32_t hi = bits >> 16;
  uint32_t lo = bits & 0xffffu;
  if (lo == 0) return static_cast<uint16_t>(hi);
  bool negative = (bits >> 31) != 0;
  switch (rounding_mode) {
    case RZ_OPTION:
    case RZI_OPTION:
      break;  // truncate toward zero
    case RM_OPTION:
    case RMI_OPTION:
      if (negative) hi += 1;
      break;
    case RP_OPTION:
    case RPI_OPTION:
      if (!negative) hi += 1;
      break;
    case RN_OPTION:
    case RNI_OPTION:
    default:
      if (lo > 0x8000u || (lo == 0x8000u && (hi & 1u))) hi += 1;
      break;
  }
  return static_cast<uint16_t>(hi);
}
static inline uint16_t bf16_arith_result(float value, bool sat,
                                         unsigned rounding_mode) {
  if (sat) {
    if (std::isnan(value) || value <= 0.0f)
      value = 0.0f;
    else if (value > 1.0f)
      value = 1.0f;
  }
  return bf16_bits_from_f32(value, rounding_mode);
}


// Packed bf16x2 arithmetic: each 16-bit lane is converted exactly to
// f32, operated on independently, and rounded back to bf16.  The fused
// form keeps the product unrounded in f32 before the addend is applied;
// bf16 operands make that product exact in f32.
enum class bf16x2_op { add, sub, mul, fma };
static inline uint32_t bf16x2_arith(uint32_t a, uint32_t b, uint32_t c,
                                    bf16x2_op op, bool sat,
                                    unsigned rounding_mode) {
  uint32_t result = 0;
  for (unsigned lane = 0; lane < 2; ++lane) {
    const float x = f32_from_bf16_bits(
        static_cast<uint16_t>(a >> (16 * lane)));
    const float y = f32_from_bf16_bits(
        static_cast<uint16_t>(b >> (16 * lane)));
    const float z = f32_from_bf16_bits(
        static_cast<uint16_t>(c >> (16 * lane)));
    float r = 0.0f;
    switch (op) {
      case bf16x2_op::add: r = x + y; break;
      case bf16x2_op::sub: r = x - y; break;
      case bf16x2_op::mul: r = x * y; break;
      case bf16x2_op::fma: r = std::fma(x, y, z); break;
    }
    result |= static_cast<uint32_t>(
                  bf16_arith_result(r, sat, rounding_mode))
              << (16 * lane);
  }
  return result;
}

void ptx_thread_info::set_reg(const symbol *reg, const ptx_reg_t &value) {
  assert(reg != NULL);
  if (reg->name() == "_") return;
  assert(!m_regs.empty());

  const symbol *pack_low = NULL;
  const symbol *pack_high = NULL;
  if (m_func_info != NULL &&
      m_func_info->get_compiler_register_pack(reg, &pack_low, &pack_high)) {
    assert(pack_low != NULL && pack_high != NULL && pack_low != reg &&
           pack_high != reg);
    ptx_reg_t low_value;
    low_value.u64 = 0;
    low_value.u32 = static_cast<unsigned>(value.u64);
    ptx_reg_t high_value;
    high_value.u64 = 0;
    high_value.u32 = static_cast<unsigned>(value.u64 >> 32);
    set_reg(pack_low, low_value);
    set_reg(pack_high, high_value);
    m_last_set_operand_value = value;
    return;
  }

  const symbol *view_source = NULL;
  unsigned view_lane = 0;
  if (m_func_info != NULL &&
      m_func_info->get_compiler_register_view(reg, &view_source, &view_lane)) {
    assert(view_source != NULL && view_source != reg && view_lane < 2);
    if (view_source->get_size_in_bytes() <= 4) {
      set_reg(view_source, value);
    } else {
      ptx_reg_t combined = get_reg(view_source);
      const unsigned long long mask = 0xffffffffull << (32 * view_lane);
      combined.u64 = (combined.u64 & ~mask) |
                     ((static_cast<unsigned long long>(value.u32) <<
                       (32 * view_lane)) &
                      mask);
      set_reg(view_source, combined);
    }
    m_last_set_operand_value = value;
    return;
  }

  const symbol *mapped_reg = canonicalize_reg(reg);
  assert(mapped_reg->uid() > 0);
  // Arithmetic may compute an extra carry bit in the backing union. It is
  // not part of a narrow PTX register and must not leak into address reads.
  ptx_reg_t stored = value;
  const unsigned bytes = reg->get_size_in_bytes();
  if (bytes > 0 && bytes < 8)
    stored.u64 &= (1ULL << (8 * bytes)) - 1;
  m_regs.back()[mapped_reg] = stored;
  if (m_enable_debug_trace)
    m_debug_trace_regs_modified.back()[mapped_reg] = stored;
  m_last_set_operand_value = stored;
}

void ptx_thread_info::print_reg_thread(char *fname) {
  FILE *fp = fopen(fname, "w");
  assert(fp != NULL);

  int size = m_regs.size();

  if (size > 0) {
    reg_map_t reg = m_regs.back();

    reg_map_t::const_iterator it;
    for (it = reg.begin(); it != reg.end(); ++it) {
      const std::string &name = it->first->name();
      const std::string &dec = it->first->decl_location();
      unsigned size = it->first->get_size_in_bytes();
      fprintf(fp, "%s %llu %s %d\n", name.c_str(), it->second.u64, dec.c_str(),
              size);
    }
  }
  fclose(fp);
}

void ptx_thread_info::resume_reg_thread(char *fname, symbol_table *symtab) {
  FILE *fp2 = fopen(fname, "r");
  assert(fp2 != NULL);
  char line[200];
  while (fgets(line, sizeof line, fp2) != NULL) {
    symbol *reg;
    char *pch;
    pch = strtok(line, " ");
    char *name = pch;
    reg = symtab->lookup(name);
    ptx_reg_t data;
    pch = strtok(NULL, " ");
    data = atoi(pch);
    pch = strtok(NULL, " ");
    pch = strtok(NULL, " ");
    set_reg(reg, data);
  }
  fclose(fp2);
}

ptx_reg_t ptx_thread_info::get_reg(const symbol *reg) {
  static bool unfound_register_warned = false;
  assert(reg != NULL);
  assert(!m_regs.empty());

  const symbol *pack_low = NULL;
  const symbol *pack_high = NULL;
  if (m_func_info != NULL &&
      m_func_info->get_compiler_register_pack(reg, &pack_low, &pack_high)) {
    assert(pack_low != NULL && pack_high != NULL && pack_low != reg &&
           pack_high != reg);
    const ptx_reg_t low_value = get_reg(pack_low);
    const ptx_reg_t high_value = get_reg(pack_high);
    ptx_reg_t packed_value;
    packed_value.u64 = static_cast<unsigned long long>(low_value.u32) |
                       (static_cast<unsigned long long>(high_value.u32) << 32);
    if (m_enable_debug_trace)
      m_debug_trace_regs_read.back()[reg] = packed_value;
    return packed_value;
  }

  const symbol *view_source = NULL;
  unsigned view_lane = 0;
  if (m_func_info != NULL &&
      m_func_info->get_compiler_register_view(reg, &view_source, &view_lane)) {
    assert(view_source != NULL && view_source != reg && view_lane < 2);
    const ptx_reg_t source_value = get_reg(view_source);
    ptx_reg_t view_value;
    view_value.u64 = 0;
    view_value.u32 = view_source->get_size_in_bytes() <= 4
                         ? source_value.u32
                         : static_cast<unsigned>(source_value.u64 >>
                                                 (32 * view_lane));
    if (m_enable_debug_trace)
      m_debug_trace_regs_read.back()[reg] = view_value;
    return view_value;
  }

  const symbol *logical_reg = reg;
  const symbol *mapped_reg = canonicalize_reg(reg);
  reg_map_t::iterator regs_iter = m_regs.back().find(mapped_reg);
  if (regs_iter == m_regs.back().end()) {
    assert(logical_reg->type()->get_key().is_reg());
    const std::string &name = logical_reg->name();
    unsigned call_uid = m_callstack.back().m_call_uid;
    ptx_reg_t uninit_reg;
    uninit_reg.u32 = 0x0;
    set_reg(logical_reg,
            uninit_reg);  // give it a value since we are going to warn the
                          // user anyway
    std::string file_loc = get_location();
    if (!unfound_register_warned) {
      printf(
          "GPGPU-Sim PTX: WARNING (%s) ** reading undefined register \'%s\' "
          "(cuid:%u). Setting to 0X00000000. This is okay if you are "
          "simulating the native ISA"
          "\n",
          file_loc.c_str(), name.c_str(), call_uid);
      unfound_register_warned = true;
    }
    regs_iter = m_regs.back().find(mapped_reg);
  }
  if (m_enable_debug_trace)
    m_debug_trace_regs_read.back()[mapped_reg] = regs_iter->second;
  return regs_iter->second;
}

ptx_reg_t ptx_thread_info::get_operand_value(const operand_info &op,
                                             operand_info dstInfo,
                                             unsigned opType,
                                             ptx_thread_info *thread,
                                             int derefFlag) {
  ptx_reg_t result, tmp;

  if (op.get_double_operand_type() == 0) {
    if (((opType != BB128_TYPE) && (opType != BB64_TYPE) &&
         (opType != FF64_TYPE)) ||
        (op.get_addr_space() != undefined_space)) {
      if (op.is_reg()) {
        result = get_reg(op.get_symbol());
      } else if (op.is_builtin()) {
        // Check if this is a 64-bit special register (e.g., %clock64).
        int builtin_id = op.get_int();
        if ((builtin_id & 0xFFFF) == CLOCK64_REG ||
            (builtin_id & 0xFFFF) == GLOBALTIMER_REG ||
            (builtin_id & 0xFFFF) == PM64_REG ||
            (builtin_id & 0xFFFF) == CURRENT_GRAPH_EXEC_REG ||
            (builtin_id & 0xFFFF) == PERCTA_MEMORY_OFFSET_REG) {
          result.u64 = get_builtin_u64(builtin_id, op.get_addr_offset());
        } else {
          result.u32 = get_builtin(builtin_id, op.get_addr_offset());
        }
      } else if (op.is_immediate_address()) {
        result.u64 = op.get_addr_offset();
      } else if (op.is_memory_operand()) {
        // a few options here...
        const symbol *sym = op.get_symbol();
        const type_info *type = sym->type();
        const type_info_key &info = type->get_key();

        if (info.is_reg()) {
          const symbol *name = op.get_symbol();
          result.u64 = get_reg(name).u64 + op.get_addr_offset();
        } else if (info.is_param_kernel()) {
          result.u64 = sym->get_address() + op.get_addr_offset();
        } else if (info.is_param_local()) {
          result.u64 = sym->get_address() + op.get_addr_offset();
        } else if (info.is_global()) {
          assert(op.get_addr_offset() == 0);
          result.u64 = sym->get_address();
        } else if (info.is_local()) {
          result.u64 = sym->get_address() + op.get_addr_offset();
        } else if (info.is_const()) {
          result.u64 = sym->get_address() + op.get_addr_offset();
        } else if (op.is_shared()) {
          const symbol *name = op.get_symbol();
          if (name->is_reg())
            result.u64 = get_reg(name).u64 + op.get_addr_offset();
          else
            result.u64 = name->get_address() + op.get_addr_offset();
        } else if (op.is_sstarr()) {
          const symbol *name = op.get_symbol();
          if (name->is_reg())
            result.u64 = get_reg(name).u64 + op.get_addr_offset();
          else
            result.u64 = name->get_address() + op.get_addr_offset();
        } else {
          const char *name = op.name().c_str();
          printf(
              "GPGPU-Sim PTX: ERROR ** get_operand_value : unknown memory "
              "operand type for %s\n",
              name);
          abort();
        }

      } else if (op.get_type() == address_t && op.get_symbol()->is_reg()) {
        const symbol *name = op.get_symbol();
        result.u64 = get_reg(name).u64 + op.get_addr_offset();
      } else if (op.is_literal()) {
        result = op.get_literal_value();
      } else if (op.is_label()) {
        result.u64 = op.get_symbol()->get_address();
      } else if (op.is_shared()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_sstarr()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_const()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_global()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_local()) {
        const symbol *name = op.get_symbol();
        result.u64 = name->is_reg() ? get_reg(name).u64 : name->get_address();
      } else if (op.is_function_address()) {
        result.u64 = (size_t)op.get_symbol()->get_pc();
      } else if (op.is_param_kernel()) {
        result.u64 = op.get_symbol()->get_address();
      } else {
        const char *name = op.name().c_str();
        const symbol *sym2 = op.get_symbol();
        const type_info *type2 = sym2->type();
        const type_info_key &info2 = type2->get_key();
        if (info2.is_param_kernel()) {
          result.u64 = sym2->get_address() + op.get_addr_offset();
        } else {
          printf(
              "GPGPU-Sim PTX: ERROR ** get_operand_value : unknown operand "
              "type for %s\n",
              name);
          assert(0);
        }
      }

      if (op.get_operand_lohi() == 1)
        result.u64 = result.u64 & 0xFFFF;
      else if (op.get_operand_lohi() == 2)
        result.u64 = (result.u64 >> 16) & 0xFFFF;
    } else if (opType == BB128_TYPE) {
      if (!op.is_vector()) {
        // Scalar .b128 register (e.g. a CLC response handle in %rq).
        result = get_reg(op.get_symbol());
      } else {
        // PTXPlus b128 vector of four .b32 registers.
        result.u128.lowest = get_reg(op.vec_symbol(0)).u32;
        result.u128.low = get_reg(op.vec_symbol(1)).u32;
        result.u128.high = get_reg(op.vec_symbol(2)).u32;
        result.u128.highest = get_reg(op.vec_symbol(3)).u32;
      }
    } else {
      // bb64 or ff64
      result.bits.ls = get_reg(op.vec_symbol(0)).u32;
      result.bits.ms = get_reg(op.vec_symbol(1)).u32;
    }
  } else if (op.get_double_operand_type() == 1) {
    ptx_reg_t firstHalf, secondHalf;
    firstHalf.u64 = get_reg(op.vec_symbol(0)).u64;
    secondHalf.u64 = get_reg(op.vec_symbol(1)).u64;
    if (op.get_operand_lohi() == 1)
      secondHalf.u64 = secondHalf.u64 & 0xFFFF;
    else if (op.get_operand_lohi() == 2)
      secondHalf.u64 = (secondHalf.u64 >> 16) & 0xFFFF;
    result.u64 = firstHalf.u64 + secondHalf.u64;
  } else if (op.get_double_operand_type() == 2) {
    // s[reg1 += reg2]
    // reg1 is incremented after value is returned: the value returned is
    // s[reg1]
    ptx_reg_t firstHalf, secondHalf;
    firstHalf.u64 = get_reg(op.vec_symbol(0)).u64;
    secondHalf.u64 = get_reg(op.vec_symbol(1)).u64;
    if (op.get_operand_lohi() == 1)
      secondHalf.u64 = secondHalf.u64 & 0xFFFF;
    else if (op.get_operand_lohi() == 2)
      secondHalf.u64 = (secondHalf.u64 >> 16) & 0xFFFF;
    result.u64 = firstHalf.u64;
    firstHalf.u64 = firstHalf.u64 + secondHalf.u64;
    set_reg(op.vec_symbol(0), firstHalf);
  } else if (op.get_double_operand_type() == 3) {
    // s[reg += immediate]
    // reg is incremented after value is returned: the value returned is s[reg]
    ptx_reg_t firstHalf;
    firstHalf.u64 = get_reg(op.get_symbol()).u64;
    result.u64 = firstHalf.u64;
    firstHalf.u64 = firstHalf.u64 + op.get_addr_offset();
    set_reg(op.get_symbol(), firstHalf);
  }

  ptx_reg_t finalResult;
  memory_space *mem = NULL;
  size_t size = 0;
  int t = 0;
  finalResult.u64 = 0;

  // complete other cases for reading from memory, such as reading from other
  // const memory
  if ((op.get_addr_space() == global_space) && (derefFlag)) {
    // global memory - g[4], g[$r0]
    mem = thread->get_global_memory();
    type_info_key::type_decode(opType, size, t);
    mem->read(result.u32, size / 8, &finalResult.u128);
    thread->m_last_effective_address = result.u32;
    thread->m_last_memory_space = global_space;

    if (opType == S16_TYPE || opType == S32_TYPE)
      sign_extend(finalResult, size, dstInfo);
  } else if ((op.get_addr_space() == shared_space) && (derefFlag)) {
    // shared memory - s[4], s[$r0]
    mem = thread->m_shared_mem;
    type_info_key::type_decode(opType, size, t);
    mem->read(result.u32, size / 8, &finalResult.u128);
    thread->m_last_effective_address = result.u32;
    thread->m_last_memory_space = shared_space;

    if (opType == S16_TYPE || opType == S32_TYPE)
      sign_extend(finalResult, size, dstInfo);
  } else if ((op.get_addr_space() == const_space) && (derefFlag)) {
    // const memory - ce0c1[4], ce0c1[$r0]
    mem = thread->get_global_memory();
    type_info_key::type_decode(opType, size, t);
    mem->read((result.u32 + op.get_const_mem_offset()), size / 8,
              &finalResult.u128);
    thread->m_last_effective_address = result.u32;
    thread->m_last_memory_space = const_space;
    if (opType == S16_TYPE || opType == S32_TYPE)
      sign_extend(finalResult, size, dstInfo);
  } else if ((op.get_addr_space() == local_space) && (derefFlag)) {
    // local memory - l0[4], l0[$r0]
    mem = thread->m_local_mem;
    type_info_key::type_decode(opType, size, t);
    mem->read(result.u32, size / 8, &finalResult.u128);
    thread->m_last_effective_address = result.u32;
    thread->m_last_memory_space = local_space;
    if (opType == S16_TYPE || opType == S32_TYPE)
      sign_extend(finalResult, size, dstInfo);
  } else {
    finalResult = result;
  }

  if ((op.get_operand_neg() == true) && (derefFlag)) {
    switch (opType) {
      // Default to f32 for now, need to add support for others
      case S8_TYPE:
      case U8_TYPE:
      case B8_TYPE:
        finalResult.s8 = -finalResult.s8;
        break;
      case S16_TYPE:
      case U16_TYPE:
      case B16_TYPE:
        finalResult.s16 = -finalResult.s16;
        break;
      case S32_TYPE:
      case U32_TYPE:
      case B32_TYPE:
        finalResult.s32 = -finalResult.s32;
        break;
      case S64_TYPE:
      case U64_TYPE:
      case B64_TYPE:
        finalResult.s64 = -finalResult.s64;
        break;
      case F16_TYPE:
        finalResult.f16 = -finalResult.f16;
        break;
      case F32_TYPE:
        finalResult.f32 = -finalResult.f32;
        break;
      case F64_TYPE:
      case FF64_TYPE:
        finalResult.f64 = -finalResult.f64;
        break;
      default:
        assert(0);
    }
  }

  return finalResult;
}

unsigned get_operand_nbits(const operand_info &op) {
  if (op.is_reg()) {
    const symbol *sym = op.get_symbol();
    const type_info *typ = sym->type();
    type_info_key t = typ->get_key();
    switch (t.scalar_type()) {
      case PRED_TYPE:
        return 1;
      case B8_TYPE:
      case S8_TYPE:
      case U8_TYPE:
        return 8;
      case S16_TYPE:
      case U16_TYPE:
      case F16_TYPE:
      case B16_TYPE:
        return 16;
      case S32_TYPE:
      case U32_TYPE:
      case F32_TYPE:
      case B32_TYPE:
        return 32;
      case S64_TYPE:
      case U64_TYPE:
      case F64_TYPE:
      case B64_TYPE:
        return 64;
      default:
        printf("ERROR: unknown register type\n");
        fflush(stdout);
        abort();
    }
  } else {
    printf(
        "ERROR: Need to implement get_operand_nbits() for currently "
        "unsupported operand_info type\n");
    fflush(stdout);
    abort();
  }

  return 0;
}

void ptx_thread_info::get_vector_operand_values(const operand_info &op,
                                                ptx_reg_t *ptx_regs,
                                                unsigned num_elements) {
  assert(op.is_vector());
  assert(num_elements <= 8);

  for (int idx = num_elements - 1; idx >= 0; --idx) {
    if (op.vec_is_literal(idx)) {
      ptx_regs[idx] = op.vec_literal_value(idx);
      continue;
    }
    const symbol *sym = op.vec_symbol(idx);
    if (strcmp(sym->name().c_str(), "_") != 0) {
      ptx_regs[idx] = get_reg(sym);
    }
  }
}

void sign_extend(ptx_reg_t &data, unsigned src_size, const operand_info &dst) {
  if (!dst.is_reg()) return;
  unsigned dst_size = get_operand_nbits(dst);
  if (src_size >= dst_size) return;
  // src_size < dst_size
  unsigned long long mask = 1;
  mask <<= (src_size - 1);
  if ((mask & data.u64) == 0) {
    // no need to sign extend
    return;
  }
  // need to sign extend
  mask = 1;
  mask <<= dst_size - src_size;
  mask -= 1;
  mask <<= src_size;
  data.u64 |= mask;
}

void ptx_thread_info::set_operand_value(const operand_info &dst,
                                        const ptx_reg_t &data, unsigned type,
                                        ptx_thread_info *thread,
                                        const ptx_instruction *pI, int overflow,
                                        int carry) {
  thread->set_operand_value(dst, data, type, thread, pI);

  if (dst.get_double_operand_type() == -2) {
    ptx_reg_t predValue;

    const symbol *sym = dst.vec_symbol(0);
    predValue.u64 = get_reg(sym).u64 & ~(0x0C);
    predValue.u64 |= ((overflow & 0x01) << 3);
    predValue.u64 |= ((carry & 0x01) << 2);

    set_reg(sym, predValue);
  } else if (dst.get_double_operand_type() == 0) {
    // intentionally do nothing
  } else {
    printf("Unexpected double destination\n");
    assert(0);
  }
}

void ptx_thread_info::set_operand_value(const operand_info &dst,
                                        const ptx_reg_t &data, unsigned type,
                                        ptx_thread_info *thread,
                                        const ptx_instruction *pI) {
  ptx_reg_t dstData;
  memory_space *mem = NULL;
  size_t size;
  int t;

  type_info_key::type_decode(type, size, t);

  /*complete this section for other cases*/
  if (dst.get_addr_space() == undefined_space) {
    ptx_reg_t setValue;
    setValue.u64 = data.u64;

    // Double destination in set instruction ($p0|$p1) - second is negation of
    // first
    if (dst.get_double_operand_type() == -1) {
      ptx_reg_t setValue2;
      const symbol *name1 = dst.vec_symbol(0);
      const symbol *name2 = dst.vec_symbol(1);

      if ((type == F16_TYPE) || (type == F32_TYPE) || (type == F64_TYPE) ||
          (type == FF64_TYPE)) {
        setValue2.f32 = (setValue.u64 == 0) ? 1.0f : 0.0f;
      } else {
        setValue2.u32 = (setValue.u64 == 0) ? 0xFFFFFFFF : 0;
      }

      set_reg(name1, setValue);
      set_reg(name2, setValue2);
    }

    // Double destination in cvt,shr,mul,etc. instruction ($p0|$r4) - second
    // register operand receives data, first predicate operand is set as
    // $p0=($r4!=0) Also for Double destination in set instruction ($p0/$r1)
    else if ((dst.get_double_operand_type() == -2) ||
             (dst.get_double_operand_type() == -3)) {
      ptx_reg_t predValue;
      const symbol *predName = dst.vec_symbol(0);
      const symbol *regName = dst.vec_symbol(1);
      predValue.u64 = 0;

      switch (type) {
        case S8_TYPE:
          if ((setValue.s8 & 0x7F) == 0) predValue.u64 |= 1;
          break;
        case S16_TYPE:
          if ((setValue.s16 & 0x7FFF) == 0) predValue.u64 |= 1;
          break;
        case S32_TYPE:
          if ((setValue.s32 & 0x7FFFFFFF) == 0) predValue.u64 |= 1;
          break;
        case S64_TYPE:
          if ((setValue.s64 & 0x7FFFFFFFFFFFFFFF) == 0) predValue.u64 |= 1;
          break;
        case U8_TYPE:
        case B8_TYPE:
          if (setValue.u8 == 0) predValue.u64 |= 1;
          break;
        case U16_TYPE:
        case B16_TYPE:
          if (setValue.u16 == 0) predValue.u64 |= 1;
          break;
        case U32_TYPE:
        case B32_TYPE:
          if (setValue.u32 == 0) predValue.u64 |= 1;
          break;
        case U64_TYPE:
        case B64_TYPE:
          if (setValue.u64 == 0) predValue.u64 |= 1;
          break;
        case F16_TYPE:
          if (setValue.f16 == 0) predValue.u64 |= 1;
          break;
        case F32_TYPE:
          if (setValue.f32 == 0) predValue.u64 |= 1;
          break;
        case F64_TYPE:
        case FF64_TYPE:
          if (setValue.f64 == 0) predValue.u64 |= 1;
          break;
        default:
          assert(0);
          break;
      }

      if ((type == S8_TYPE) || (type == S16_TYPE) || (type == S32_TYPE) ||
          (type == S64_TYPE) || (type == U8_TYPE) || (type == U16_TYPE) ||
          (type == U32_TYPE) || (type == U64_TYPE) || (type == B8_TYPE) ||
          (type == B16_TYPE) || (type == B32_TYPE) || (type == B64_TYPE)) {
        if ((setValue.u32 & (1 << (size - 1))) != 0) predValue.u64 |= 1 << 1;
      }
      if (type == F32_TYPE) {
        if (setValue.f32 < 0) predValue.u64 |= 1 << 1;
      }

      if (dst.get_operand_lohi() == 1) {
        setValue.u64 =
            (get_reg(regName).u64 & (~(0xFFFF))) + (data.u64 & 0xFFFF);
      } else if (dst.get_operand_lohi() == 2) {
        setValue.u64 = (get_reg(regName).u64 & (~(0xFFFF0000))) +
                       ((data.u64 << 16) & 0xFFFF0000);
      }

      set_reg(predName, predValue);
      set_reg(regName, setValue);
    } else if (type == BB128_TYPE && !dst.is_vector()) {
      // Scalar .b128 register (e.g. a CLC response handle in %rq).
      set_reg(dst.get_symbol(), data);
    } else if (type == BB128_TYPE) {
      // PTXPlus b128 vector of four .b32 registers.
      ptx_reg_t setValue2, setValue3, setValue4;
      setValue.u64 = 0;
      setValue2.u64 = 0;
      setValue3.u64 = 0;
      setValue4.u64 = 0;
      setValue.u32 = data.u128.lowest;
      setValue2.u32 = data.u128.low;
      setValue3.u32 = data.u128.high;
      setValue4.u32 = data.u128.highest;

      const symbol *name1, *name2, *name3, *name4 = NULL;

      name1 = dst.vec_symbol(0);
      name2 = dst.vec_symbol(1);
      name3 = dst.vec_symbol(2);
      name4 = dst.vec_symbol(3);

      set_reg(name1, setValue);
      set_reg(name2, setValue2);
      set_reg(name3, setValue3);
      set_reg(name4, setValue4);
    } else if (type == BB64_TYPE || type == FF64_TYPE) {
      // ptxplus version of storing 64 bit values to registers stores to two
      // adjacent registers
      ptx_reg_t setValue2;
      setValue.u32 = 0;
      setValue2.u32 = 0;

      setValue.u32 = data.bits.ls;
      setValue2.u32 = data.bits.ms;

      const symbol *name1, *name2 = NULL;

      name1 = dst.vec_symbol(0);
      name2 = dst.vec_symbol(1);

      set_reg(name1, setValue);
      set_reg(name2, setValue2);
    } else {
      if (dst.get_operand_lohi() == 1) {
        setValue.u64 = (get_reg(dst.get_symbol()).u64 & (~(0xFFFF))) +
                       (data.u64 & 0xFFFF);
      } else if (dst.get_operand_lohi() == 2) {
        setValue.u64 =
            (get_reg(dst.get_symbol()).u64 & (~(0xFFFF0000))) +
            ((data.u64 << 16) & 0xFFFF0000);
      }
      set_reg(dst.get_symbol(), setValue);
    }
  }

  // global memory - g[4], g[$r0]
  else if (dst.get_addr_space() == global_space) {
    dstData = thread->get_operand_value(dst, dst, type, thread, 0);
    mem = thread->get_global_memory();
    type_info_key::type_decode(type, size, t);

    mem->write(dstData.u32, size / 8, &data.u128, thread, pI);
    thread->m_last_effective_address = dstData.u32;
    thread->m_last_memory_space = global_space;
  }

  // shared memory - s[4], s[$r0]
  else if (dst.get_addr_space() == shared_space) {
    dstData = thread->get_operand_value(dst, dst, type, thread, 0);
    mem = thread->m_shared_mem;
    type_info_key::type_decode(type, size, t);

    mem->write(dstData.u32, size / 8, &data.u128, thread, pI);
    thread->m_last_effective_address = dstData.u32;
    thread->m_last_memory_space = shared_space;
  }

  // local memory - l0[4], l0[$r0]
  else if (dst.get_addr_space() == local_space) {
    dstData = thread->get_operand_value(dst, dst, type, thread, 0);
    mem = thread->m_local_mem;
    type_info_key::type_decode(type, size, t);

    mem->write(dstData.u32, size / 8, &data.u128, thread, pI);
    thread->m_last_effective_address = dstData.u32;
    thread->m_last_memory_space = local_space;
  }

  else {
    printf("Destination stores to unknown location.");
    assert(0);
  }
}

void ptx_thread_info::set_vector_operand_values(const operand_info &dst,
                                                const ptx_reg_t *values,
                                                unsigned num_elements) {
  assert(dst.is_vector());
  assert(num_elements == dst.get_vect_nelem());
  assert(num_elements > 0 && num_elements <= 8);
  for (unsigned i = 0; i < num_elements; ++i) {
    set_reg(dst.vec_symbol(i), values[i]);
  }
  m_last_set_operand_value = values[0];
}

void ptx_thread_info::set_vector_operand_values(const operand_info &dst,
                                                const ptx_reg_t &data1,
                                                const ptx_reg_t &data2,
                                                const ptx_reg_t &data3,
                                                const ptx_reg_t &data4) {
  assert(dst.get_vect_nelem() <= 4);
  const ptx_reg_t values[] = {data1, data2, data3, data4};
  set_vector_operand_values(dst, values, dst.get_vect_nelem());
}
void ptx_thread_info::set_wmma_vector_operand_values(
    const operand_info &dst, const ptx_reg_t &data1, const ptx_reg_t &data2,
    const ptx_reg_t &data3, const ptx_reg_t &data4, const ptx_reg_t &data5,
    const ptx_reg_t &data6, const ptx_reg_t &data7, const ptx_reg_t &data8) {
  const ptx_reg_t values[] = {data1, data2, data3, data4,
                              data5, data6, data7, data8};
  set_vector_operand_values(dst, values, 8);
  m_last_set_operand_value = data8;
}

#define my_abs(a) (((a) < 0) ? (-a) : (a))

#define MY_MAX_I(a, b) (a > b) ? a : b
#define MY_MAX_F(a, b) isNaN(a) ? b : isNaN(b) ? a : (a > b) ? a : b

#define MY_MIN_I(a, b) (a < b) ? a : b
#define MY_MIN_F(a, b) isNaN(a) ? b : isNaN(b) ? a : (a < b) ? a : b

#define MY_INC_I(a, b) (a >= b) ? 0 : a + 1
#define MY_DEC_I(a, b) ((a == 0) || (a > b)) ? b : a - 1

#define MY_CAS_I(a, b, c) (a == b) ? c : a

#define MY_EXCH(a, b) b

void alloca_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // alloca.type ptr, size{, immAlign}: dynamic stack allocation in
  // local space. The result is a frame-relative local offset usable
  // directly as an ld.local/st.local address.
  unsigned i_type = pI->get_type();
  if ((i_type != U32_TYPE && i_type != U64_TYPE) ||
      (pI->get_num_operands() != 2 && pI->get_num_operands() != 3)) {
    printf("Execution error: alloca requires .u32/.u64 and 2-3 operands\n");
    assert(0);
  }
  ptx_reg_t size =
      thread->get_operand_value(pI->src1(), pI->dst(), i_type, thread, 1);
  unsigned align = 1;
  if (pI->get_num_operands() == 3) {
    if (!pI->src2().is_literal()) {
      printf("Execution error: alloca alignment must be an immediate\n");
      assert(0);
    }
    align = static_cast<unsigned>(pI->src2().get_literal_value().u64);
  }
  ptx_reg_t d;
  d.u64 = thread->alloca_local(size.u64, align);
  thread->set_operand_value(pI->dst(), d, i_type, thread, pI);
}

void stacksave_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  unsigned i_type = pI->get_type();
  if ((i_type != U32_TYPE && i_type != U64_TYPE) ||
      pI->get_num_operands() != 1) {
    printf("Execution error: stacksave requires .u32/.u64 and 1 operand\n");
    assert(0);
  }
  ptx_reg_t d;
  d.u64 = thread->stacksave_local();
  thread->set_operand_value(pI->dst(), d, i_type, thread, pI);
}

void stackrestore_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  unsigned i_type = pI->get_type();
  if ((i_type != U32_TYPE && i_type != U64_TYPE) ||
      pI->get_num_operands() != 1) {
    printf(
        "Execution error: stackrestore requires .u32/.u64 and 1 operand\n");
    assert(0);
  }
  ptx_reg_t saved =
      thread->get_operand_value(pI->dst(), pI->dst(), i_type, thread, 1);
  thread->stackrestore_local(static_cast<unsigned>(saved.u64));
}

void abs_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case S16_TYPE:
      d.s16 = my_abs(a.s16);
      break;
    case S32_TYPE:
      d.s32 = my_abs(a.s32);
      break;
    case S64_TYPE:
      d.s64 = my_abs(a.s64);
      break;
    case U16_TYPE:
      d.s16 = my_abs(a.u16);
      break;
    case U32_TYPE:
      d.s32 = my_abs(a.u32);
      break;
    case U64_TYPE:
      d.s64 = my_abs(a.u64);
      break;
    case F32_TYPE:
      d.f32 = my_abs(a.f32);
      break;
    case F16_TYPE:
    case BF16_TYPE:
      d.u64 = a.u64 & 0x7fffu;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      d.f64 = my_abs(a.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void addp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // PTXPlus add instruction with carry (carry is kept in a predicate) register
  ptx_reg_t src1_data, src2_data, src3_data, data;
  int overflow = 0;
  int carry = 0;

  const operand_info &dst =
      pI->dst();  // get operand info of sources and destination
  const operand_info &src1 =
      pI->src1();  // use them to determine that they are of type 'register'
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);
  src3_data = thread->get_operand_value(src3, dst, i_type, thread, 1);

  unsigned rounding_mode = pI->rounding_mode();
  int orig_rm = fegetround();
  set_fenv_rounding_mode(rounding_mode);

  // performs addition. Sets carry and overflow if needed.
  // src3_data.pred&0x4 is the carry flag
  switch (i_type) {
    case S8_TYPE:
      data.s64 = (src1_data.s64 & 0x0000000FF) + (src2_data.s64 & 0x0000000FF) +
                 (src3_data.pred & 0x4);
      if (((src1_data.s64 & 0x80) - (src2_data.s64 & 0x80)) == 0) {
        overflow = ((src1_data.s64 & 0x80) - (data.s64 & 0x80)) == 0 ? 0 : 1;
      }
      carry = (data.u64 & 0x000000100) >> 8;
      break;
    case S16_TYPE:
      data.s64 = (src1_data.s64 & 0x00000FFFF) + (src2_data.s64 & 0x00000FFFF) +
                 (src3_data.pred & 0x4);
      if (((src1_data.s64 & 0x8000) - (src2_data.s64 & 0x8000)) == 0) {
        overflow =
            ((src1_data.s64 & 0x8000) - (data.s64 & 0x8000)) == 0 ? 0 : 1;
      }
      carry = (data.u64 & 0x000010000) >> 16;
      break;
    case S32_TYPE:
      data.s64 = (src1_data.s64 & 0x0FFFFFFFF) + (src2_data.s64 & 0x0FFFFFFFF) +
                 (src3_data.pred & 0x4);
      if (((src1_data.s64 & 0x80000000) - (src2_data.s64 & 0x80000000)) == 0) {
        overflow = ((src1_data.s64 & 0x80000000) - (data.s64 & 0x80000000)) == 0
                       ? 0
                       : 1;
      }
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case S64_TYPE:
      data.s64 = src1_data.s64 + src2_data.s64 + (src3_data.pred & 0x4);
      break;
    case U8_TYPE:
      data.u64 = (src1_data.u64 & 0xFF) + (src2_data.u64 & 0xFF) +
                 (src3_data.pred & 0x4);
      carry = (data.u64 & 0x100) >> 8;
      break;
    case U16_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFF) + (src2_data.u64 & 0xFFFF) +
                 (src3_data.pred & 0x4);
      carry = (data.u64 & 0x10000) >> 16;
      break;
    case U32_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFFFFFF) + (src2_data.u64 & 0xFFFFFFFF) +
                 (src3_data.pred & 0x4);
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case U64_TYPE:
      data.s64 = src1_data.s64 + src2_data.s64 + (src3_data.pred & 0x4);
      break;
    case F16_TYPE:
      data.f16 = src1_data.f16 + src2_data.f16;
      break;  // assert(0); break;
    case F32_TYPE:
      data.f32 = src1_data.f32 + src2_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = src1_data.f64 + src2_data.f64;
      break;
    default:
      assert(0);
      break;
  }
  fesetround(orig_rm);

  thread->set_operand_value(dst, data, i_type, thread, pI, overflow, carry);
}

namespace {
// Packed .u16x2/.s16x2 arithmetic operates on the two 16-bit lanes of a
// .b32 register independently: no carry, borrow, or comparison crosses
// the lane boundary.
unsigned packed16x2_add(unsigned a, unsigned b) {
  unsigned lo = ((a & 0xFFFFu) + (b & 0xFFFFu)) & 0xFFFFu;
  unsigned hi = (((a >> 16) & 0xFFFFu) + ((b >> 16) & 0xFFFFu)) & 0xFFFFu;
  return (hi << 16) | lo;
}
// Packed .u8x4/.s8x4: four independent 8-bit lanes, lane 0 in the
// least significant byte.  .sat clamps each lane to its type range.
unsigned packed8x4_arith(unsigned a, unsigned b, bool is_signed,
                         bool subtract, bool sat) {
  unsigned result = 0;
  for (unsigned lane = 0; lane < 4; lane++) {
    int av = static_cast<int>((a >> (8 * lane)) & 0xFFu);
    int bv = static_cast<int>((b >> (8 * lane)) & 0xFFu);
    if (is_signed) {
      if (av & 0x80) av -= 0x100;
      if (bv & 0x80) bv -= 0x100;
    }
    int r = subtract ? av - bv : av + bv;
    if (sat) {
      const int lo = is_signed ? -128 : 0;
      const int hi = is_signed ? 127 : 255;
      if (r < lo) r = lo;
      if (r > hi) r = hi;
    }
    result |= (static_cast<unsigned>(r) & 0xFFu) << (8 * lane);
  }
  return result;
}
unsigned packed8x4_minmax(unsigned a, unsigned b, bool is_signed,
                          bool is_max, bool relu) {
  unsigned result = 0;
  for (unsigned lane = 0; lane < 4; lane++) {
    int av = static_cast<int>((a >> (8 * lane)) & 0xFFu);
    int bv = static_cast<int>((b >> (8 * lane)) & 0xFFu);
    if (is_signed) {
      if (av & 0x80) av -= 0x100;
      if (bv & 0x80) bv -= 0x100;
    }
    int r = is_max ? (av > bv ? av : bv) : (av < bv ? av : bv);
    if (relu && r < 0) r = 0;
    result |= (static_cast<unsigned>(r) & 0xFFu) << (8 * lane);
  }
  return result;
}
unsigned packed16x2_minmax(unsigned a, unsigned b, bool is_signed,
                           bool is_max, bool relu) {
  unsigned result = 0;
  for (unsigned lane = 0; lane < 2; lane++) {
    int av = static_cast<int>((a >> (16 * lane)) & 0xFFFFu);
    int bv = static_cast<int>((b >> (16 * lane)) & 0xFFFFu);
    if (is_signed) {
      if (av & 0x8000) av -= 0x10000;
      if (bv & 0x8000) bv -= 0x10000;
    }
    int r = is_max ? (av > bv ? av : bv) : (av < bv ? av : bv);
    if (relu && r < 0) r = 0;
    result |= (static_cast<unsigned>(r) & 0xFFFFu) << (16 * lane);
  }
  return result;
}
}  // namespace

void add_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  int overflow = 0;
  int carry = 0;

  const operand_info &dst =
      pI->dst();  // get operand info of sources and destination
  const operand_info &src1 =
      pI->src1();  // use them to determine that they are of type 'register'
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  unsigned rounding_mode = pI->rounding_mode();
  int orig_rm = fegetround();
  set_fenv_rounding_mode(rounding_mode);

  // performs addition. Sets carry and overflow if needed.
  switch (i_type) {
    case S8_TYPE:
      data.s64 = (src1_data.s64 & 0x0000000FF) + (src2_data.s64 & 0x0000000FF);
      if (((src1_data.s64 & 0x80) - (src2_data.s64 & 0x80)) == 0) {
        overflow = ((src1_data.s64 & 0x80) - (data.s64 & 0x80)) == 0 ? 0 : 1;
      }
      carry = (data.u64 & 0x000000100) >> 8;
      break;
    case S16_TYPE:
      data.s64 = (src1_data.s64 & 0x00000FFFF) + (src2_data.s64 & 0x00000FFFF);
      if (((src1_data.s64 & 0x8000) - (src2_data.s64 & 0x8000)) == 0) {
        overflow =
            ((src1_data.s64 & 0x8000) - (data.s64 & 0x8000)) == 0 ? 0 : 1;
      }
      carry = (data.u64 & 0x000010000) >> 16;
      break;
    case S32_TYPE:
      data.s64 = (src1_data.s64 & 0x0FFFFFFFF) + (src2_data.s64 & 0x0FFFFFFFF);
      if (((src1_data.s64 & 0x80000000) - (src2_data.s64 & 0x80000000)) == 0) {
        overflow = ((src1_data.s64 & 0x80000000) - (data.s64 & 0x80000000)) == 0
                       ? 0
                       : 1;
      }
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case S64_TYPE:
      data.u64 = src1_data.u64 + src2_data.u64;
      carry = (data.u64 < src1_data.u64) ? 1 : 0;
      break;
    case U8_TYPE:
      data.u64 = (src1_data.u64 & 0xFF) + (src2_data.u64 & 0xFF);
      carry = (data.u64 & 0x100) >> 8;
      break;
    case U16_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFF) + (src2_data.u64 & 0xFFFF);
      carry = (data.u64 & 0x10000) >> 16;
      break;
    case U32_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFFFFFF) + (src2_data.u64 & 0xFFFFFFFF);
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case U64_TYPE:
      data.u64 = src1_data.u64 + src2_data.u64;
      carry = (data.u64 < src1_data.u64) ? 1 : 0;
      break;
    case F16_TYPE:
      data.f16 = src1_data.f16 + src2_data.f16;
      break;  // assert(0); break;
    case BF16_TYPE:
      data.u64 = bf16_arith_result(
          f32_from_bf16_bits(static_cast<uint16_t>(src1_data.u64)) +
              f32_from_bf16_bits(static_cast<uint16_t>(src2_data.u64)),
          pI->saturation_mode() != 0, rounding_mode);
      break;
    case U16X2_TYPE:
    case S16X2_TYPE:
      data.u32 = packed16x2_add(src1_data.u32, src2_data.u32);
      break;
    case U8X4_TYPE:
    case S8X4_TYPE:
      data.u32 = packed8x4_arith(src1_data.u32, src2_data.u32,
                                 i_type == S8X4_TYPE, false,
                                 pI->saturation_mode() != 0);
      break;
    case F16X2_TYPE: {
      bool ftz = false;
      for (int option : pI->get_options()) ftz |= option == FTZ_OPTION;
      data.u64 = 0;
      data.u32 = f16x2_arith(src1_data.u32, src2_data.u32, f16x2_op::add,
                             ftz, pI->saturation_mode() != 0, rounding_mode);
      break;
    }
    case BF16X2_TYPE:
      data.u64 = 0;
      data.u32 = bf16x2_arith(src1_data.u32, src2_data.u32, 0,
                              bf16x2_op::add,
                              pI->saturation_mode() != 0, rounding_mode);
      break;
    case F32X2_TYPE: {
      // packed dual-f32: lo=bits[31:0], hi=bits[63:32]
      uint32_t s1lo = (uint32_t)(src1_data.u64 & 0xFFFFFFFFu);
      uint32_t s1hi = (uint32_t)(src1_data.u64 >> 32);
      uint32_t s2lo = (uint32_t)(src2_data.u64 & 0xFFFFFFFFu);
      uint32_t s2hi = (uint32_t)(src2_data.u64 >> 32);
      float f1lo = f32_from_bits(s1lo);
      float f1hi = f32_from_bits(s1hi);
      float f2lo = f32_from_bits(s2lo);
      float f2hi = f32_from_bits(s2hi);
      float rlo, rhi;
      rlo = f1lo + f2lo; rhi = f1hi + f2hi;
      uint32_t rlo_b = bits_from_f32(rlo);
      uint32_t rhi_b = bits_from_f32(rhi);
      data.u64 = ((uint64_t)rhi_b << 32) | (uint64_t)rlo_b;
      break;
    }
    case F32_TYPE:
      data.f32 = src1_data.f32 + src2_data.f32;
      GPPRINTF_INST_EXEC(PTX_INST_EXEC, "%.3f = %.3f + %.3f\n", data.f32, src1_data.f32,
                         src2_data.f32);
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = src1_data.f64 + src2_data.f64;
      break;
    default:
      assert(0);
      break;
  }
  fesetround(orig_rm);

  thread->set_operand_value(dst, data, i_type, thread, pI, overflow, carry);
  ptx_write_carry_if_cc(pI, thread, carry);
}

void addc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // addc{.cc}.type d, a, b;  d = a + b + carry_in
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const unsigned i_type = pI->get_type();
  const ptx_reg_t a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  const ptx_reg_t b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  const unsigned carry_in = thread->get_carry_flag() ? 1 : 0;
  ptx_reg_t data;
  data.u64 = 0;
  int carry = 0;
  switch (i_type) {
    case S32_TYPE:
    case U32_TYPE: {
      const uint64_t sum =
          (uint64_t)(uint32_t)a.u64 + (uint32_t)b.u64 + carry_in;
      data.u64 = sum & 0xffffffffull;
      carry = (sum >> 32) & 1;
      break;
    }
    case S64_TYPE:
    case U64_TYPE: {
      data.u64 = a.u64 + b.u64 + carry_in;
      carry = (__uint128_t)a.u64 + b.u64 + carry_in > (__uint128_t)~0ull;
      break;
    }
    default:
      fprintf(stderr, "GPGPU-Sim PTX: addc type %s not supported\n",
              decode_token(i_type));
      abort();
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
  ptx_write_carry_if_cc(pI, thread, carry);
}

void and_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(~(src1_data.pred) & ~(src2_data.pred));
  else
    data.u64 = src1_data.u64 & src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void andn_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case B16_TYPE:
      src2_data.u16 = ~src2_data.u16;
      break;
    case B32_TYPE:
      src2_data.u32 = ~src2_data.u32;
      break;
    case B64_TYPE:
      src2_data.u64 = ~src2_data.u64;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  data.u64 = src1_data.u64 & src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void bar_callback(const inst_t *inst, ptx_thread_info *thread) {
  unsigned ctaid = thread->get_hw_ctaid();
  unsigned barid = inst->bar_id;
  unsigned value = thread->get_reduction_value(ctaid, barid);
  const ptx_instruction *pI = dynamic_cast<const ptx_instruction *>(inst);
  const operand_info &dst = pI->dst();
  ptx_reg_t data;
  // PTX predicate registers encode true as a cleared low bit.
  if (pI->get_type() == PRED_TYPE) data.pred = !value;
  else data.u32 = value;
  thread->set_operand_value(dst, data, pI->get_type(), thread, pI);
}

namespace {
// Shared f32 read-modify-write for the supported atom/red subset.  The
// .noftz helpers preserve subnormals; plain f32 add/min/max in this subset
// use the same operation so scalar and .v2 forms cannot diverge.
float atom_red_f32_result(unsigned atomic_spec, float old_value,
                          float operand) {
  switch (atomic_spec) {
    case ATOMIC_ADD:
      return flash_gpgpu_sim::atom_f32_add_noftz(old_value, operand);
    case ATOMIC_MIN:
      return flash_gpgpu_sim::atom_f32_min_noftz(old_value, operand);
    case ATOMIC_MAX:
      return flash_gpgpu_sim::atom_f32_max_noftz(old_value, operand);
    default:
      printf("Execution error: unsupported f32 atom/red operation\n");
      fflush(stdout);
      abort();
  }
}

[[noreturn]] void fail_createpolicy(const ptx_instruction *pI,
                                    const char *why) {
  printf("GPGPU-Sim PTX: ERROR ** createpolicy %s: %s\n", why,
         pI->get_source());
  fflush(stdout);
  abort();
}
}  // namespace

// Shared read-modify-write for atom and red. Operand layout differs:
//   atom.space.op.type d, [a], b[, c];   (d receives the old value)
//   red.space.op.type [a], b;            (no return value)
// The .v2.f32 add/min/max forms take/return a two-element vector b/d.
void atom_red_callback(const inst_t *inst, ptx_thread_info *thread,
                       bool is_red) {
  const ptx_instruction *pI = dynamic_cast<const ptx_instruction *>(inst);

  // "Decode" the output type
  unsigned to_type = pI->get_type();
  size_t size;
  int t;
  type_info_key::type_decode(to_type, size, t);

  // Set up operand variables
  ptx_reg_t data;       // d
  ptx_reg_t src1_data;  // a
  ptx_reg_t src2_data;  // b
  ptx_reg_t op_result;  // temp variable to hold operation result

  bool data_ready = false;

  // Get operand info of sources and destination. For red the address is
  // the destination (memory) operand and the value is src1; there is no
  // result register.
  const operand_info &dst = pI->dst();              // atom: d, red: [a]
  const operand_info &src1 = is_red ? dst : pI->src1();  // a
  const operand_info &src2 = is_red ? pI->src1() : pI->src2();  // b

  // Get operand values
  src1_data = thread->get_operand_value(src1, src1, to_type, thread, 1);  // a
  if (pI->get_vector() != 0) {
    // .v2.f32: handled below once the address is decoded; the scalar
    // operand fetch would misread the vector source/destination.
  } else if (!is_red && dst.get_symbol()->type()) {
    src2_data = thread->get_operand_value(src2, dst, to_type, thread, 1);  // b
  } else {
    // atom with dest '_', or red (no dest register)
    src2_data = thread->get_operand_value(src2, src1, to_type, thread, 1);  // b
  }

  // Generic atom.add (CUDA atomicAdd on a mapa'd pointer) must use the
  // same shared-window decode as remote ld/st: owner SM smem, not the
  // issuer's local smid.
  addr_t effective_address = src1_data.u64;
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);
  if (space == undefined_space)
    space = generic_space;
  if (space == shared_space && effective_address < SHARED_GENERIC_START)
    effective_address &= 0x00000000FFFFFFFFULL;
  memory_space *mem = NULL;
  decode_space(space, thread, src1, mem, effective_address);
  assert(mem);
  assert(space == global_space || space == shared_space);

  if (pI->get_vector() != 0) {
    // .v2.f32 add/min/max (validated in ptx_instruction): one 8-byte
    // read-modify-write; atom also returns the old pair to its vector
    // destination, red has no destination register.
    if ((effective_address & 7ULL) != 0 || !src2.is_vector() ||
        src2.get_vect_nelem() != 2 ||
        (!is_red && (!dst.is_vector() || dst.get_vect_nelem() != 2))) {
      printf(
          "Execution error: atom/red .v2.f32 needs an 8-byte aligned "
          "address and two-element vector operands\n");
      fflush(stdout);
      abort();
    }
    float old_pair[2] = {0.0f, 0.0f};
    mem->read(effective_address, sizeof(old_pair), old_pair);
    ptx_reg_t operand_pair[2] = {};
    thread->get_vector_operand_values(src2, operand_pair, 2);
    float new_pair[2];
    for (unsigned i = 0; i < 2; ++i) {
      new_pair[i] = atom_red_f32_result(pI->get_atomic(), old_pair[i],
                                        operand_pair[i].f32);
      if (!is_red && !dst.vector_element_is_sink(i)) {
        ptx_reg_t old_reg;
        old_reg.f32 = old_pair[i];
        thread->set_reg(dst.vec_symbol(i), old_reg);
      }
    }
    mem->write(effective_address, sizeof(new_pair), new_pair, thread, pI);
    return;
  }

  // Copy value pointed to in operand 'a' into register 'd'
  // (i.e. copy src1_data to dst)
  mem->read(effective_address, size / 8, &data.s64);
  if (!is_red && dst.get_symbol()->type()) {
    thread->set_operand_value(dst, data, to_type, thread,
                              pI);  // Write value into register 'd'
  }

  // Get the atomic operation to be performed
  unsigned m_atomic_spec = pI->get_atomic();

  switch (m_atomic_spec) {
    // AND
    case ATOMIC_AND: {
      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = data.u32 & src2_data.u32;
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = data.s32 & src2_data.s32;
          data_ready = true;
          break;
        case B64_TYPE:
        case U64_TYPE:
        case S64_TYPE:
          op_result.u64 = data.u64 & src2_data.u64;
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.AND "
              "only accepts b32\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // OR
    case ATOMIC_OR: {
      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = data.u32 | src2_data.u32;
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = data.s32 | src2_data.s32;
          data_ready = true;
          break;
        case B64_TYPE:
        case U64_TYPE:
        case S64_TYPE:
          op_result.u64 = data.u64 | src2_data.u64;
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.OR "
              "only accepts b32\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // XOR
    case ATOMIC_XOR: {
      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = data.u32 ^ src2_data.u32;
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = data.s32 ^ src2_data.s32;
          data_ready = true;
          break;
        case B64_TYPE:
        case U64_TYPE:
        case S64_TYPE:
          op_result.u64 = data.u64 ^ src2_data.u64;
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.XOR "
              "only accepts b32\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // CAS
    case ATOMIC_CAS: {
      ptx_reg_t src3_data;
      const operand_info &src3 = pI->src3();
      src3_data = thread->get_operand_value(src3, dst, to_type, thread, 1);

      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = MY_CAS_I(data.u32, src2_data.u32, src3_data.u32);
          data_ready = true;
          break;
        case B64_TYPE:
        case U64_TYPE:
          op_result.u64 = MY_CAS_I(data.u64, src2_data.u64, src3_data.u64);
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = MY_CAS_I(data.s32, src2_data.s32, src3_data.s32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.CAS "
              "only accepts b32 and b64\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // EXCH
    case ATOMIC_EXCH: {
      switch (to_type) {
        case B32_TYPE:
        case U32_TYPE:
          op_result.u32 = MY_EXCH(data.u32, src2_data.u32);
          data_ready = true;
          break;
        case B64_TYPE:
        case U64_TYPE:
          op_result.u64 = MY_EXCH(data.u64, src2_data.u64);
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = MY_EXCH(data.s32, src2_data.s32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch (%x) with instruction\natom.EXCH "
              "only accepts b32\n",
              to_type);
          assert(0);
          break;
      }

      break;
    }
      // ADD
    case ATOMIC_ADD: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = data.u32 + src2_data.u32;
          data_ready = true;
          break;
        case S32_TYPE:
          // Unsigned arithmetic: signed overflow would be C++ UB; PTX
          // wraps modulo 2^32.
          op_result.u32 = data.u32 + src2_data.u32;
          data_ready = true;
          break;
        case U64_TYPE:
          op_result.u64 = data.u64 + src2_data.u64;
          data_ready = true;
          break;
        case F32_TYPE:
          op_result.f32 =
              atom_red_f32_result(ATOMIC_ADD, data.f32, src2_data.f32);
          data_ready = true;
          break;
        case F64_TYPE:
          op_result.f64 = data.f64 + src2_data.f64;
          data_ready = true;
          break;
        case F16_TYPE:
          op_result.u16 = f16_bits_from_f32(
              f32_from_f16_bits(data.u16) + f32_from_f16_bits(src2_data.u16),
              RN_OPTION);
          data_ready = true;
          break;
        case BF16_TYPE: {
          auto bf16_to_f32 = [](uint16_t bits) {
            uint32_t wide = static_cast<uint32_t>(bits) << 16;
            float value;
            memcpy(&value, &wide, sizeof(value));
            return value;
          };
          float sum = bf16_to_f32(data.u16) + bf16_to_f32(src2_data.u16);
          uint32_t wide;
          memcpy(&wide, &sum, sizeof(wide));
          // Round to nearest even into bf16.
          uint32_t rounding_bias = ((wide >> 16) & 1u) + 0x7fffu;
          op_result.u16 = static_cast<uint16_t>((wide + rounding_bias) >> 16);
          data_ready = true;
          break;
        }
        case F16X2_TYPE:
        case BF16X2_TYPE: {
          // Packed pair add (red.add.noftz.f16x2 / .bf16x2 and atom form).
          uint32_t result = 0;
          for (int half_idx = 0; half_idx < 2; ++half_idx) {
            uint16_t a = static_cast<uint16_t>(data.u32 >> (16 * half_idx));
            uint16_t b =
                static_cast<uint16_t>(src2_data.u32 >> (16 * half_idx));
            uint16_t lane;
            if (to_type == F16X2_TYPE) {
              lane = f16_bits_from_f32(
                  f32_from_f16_bits(a) + f32_from_f16_bits(b), RN_OPTION);
            } else {
              auto bf16_to_f32 = [](uint16_t bits) {
                uint32_t wide = static_cast<uint32_t>(bits) << 16;
                float value;
                memcpy(&value, &wide, sizeof(value));
                return value;
              };
              float sum = bf16_to_f32(a) + bf16_to_f32(b);
              uint32_t wide;
              memcpy(&wide, &sum, sizeof(wide));
              uint32_t rounding_bias = ((wide >> 16) & 1u) + 0x7fffu;
              lane = static_cast<uint16_t>((wide + rounding_bias) >> 16);
            }
            result |= static_cast<uint32_t>(lane) << (16 * half_idx);
          }
          op_result.u32 = result;
          data_ready = true;
          break;
        }
        default:
          printf(
              "Execution error: type mismatch with instruction\natom/red.ADD "
              "only accepts u32, s32, u64, f32, f64, f16, bf16, f16x2, and "
              "bf16x2\n");
          assert(0);
          break;
      }

      break;
    }
      // INC
    case ATOMIC_INC: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = MY_INC_I(data.u32, src2_data.u32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.INC only "
              "accepts u32 and s32\n");
          assert(0);
          break;
      }

      break;
    }
      // DEC
    case ATOMIC_DEC: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = MY_DEC_I(data.u32, src2_data.u32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.DEC only "
              "accepts u32 and s32\n");
          assert(0);
          break;
      }

      break;
    }
      // MIN
    case ATOMIC_MIN: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = MY_MIN_I(data.u32, src2_data.u32);
          data_ready = true;
          break;
        case U64_TYPE:
          op_result.u64 = MY_MIN_I(data.u64, src2_data.u64);
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = MY_MIN_I(data.s32, src2_data.s32);
          data_ready = true;
          break;
        case S64_TYPE:
          op_result.s64 = MY_MIN_I(data.s64, src2_data.s64);
          data_ready = true;
          break;
        case F32_TYPE:
          op_result.f32 =
              atom_red_f32_result(ATOMIC_MIN, data.f32, src2_data.f32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.MIN only "
              "accepts u32, u64, s32, and s64\n");
          assert(0);
          break;
      }

      break;
    }
      // MAX
    case ATOMIC_MAX: {
      switch (to_type) {
        case U32_TYPE:
          op_result.u32 = MY_MAX_I(data.u32, src2_data.u32);
          data_ready = true;
          break;
        case U64_TYPE:
          op_result.u64 = MY_MAX_I(data.u64, src2_data.u64);
          data_ready = true;
          break;
        case S32_TYPE:
          op_result.s32 = MY_MAX_I(data.s32, src2_data.s32);
          data_ready = true;
          break;
        case S64_TYPE:
          op_result.s64 = MY_MAX_I(data.s64, src2_data.s64);
          data_ready = true;
          break;
        case F32_TYPE:
          op_result.f32 =
              atom_red_f32_result(ATOMIC_MAX, data.f32, src2_data.f32);
          data_ready = true;
          break;
        default:
          printf(
              "Execution error: type mismatch with instruction\natom.MAX only "
              "accepts u32, u64, s32, and s64\n");
          assert(0);
          break;
      }

      break;
    }
      // DEFAULT
    default: {
      assert(0);
      break;
    }
  }

  // Write operation result into  memory
  // (i.e. copy src1_data to dst)
  if (data_ready) {
    mem->write(effective_address, size / 8, &op_result.s64, thread, pI);
    if (is_red && ptx_has_option(pI, ASYNC_OPTION) &&
        pI->get_num_operands() > 2) {  // release form has no mbarrier
      // The reduction is visible before the mbarrier transaction
      // completes; byte count is the reduction type size.
      const operand_info &mbar = pI->src2();
      uint64_t raw =
          thread->get_operand_value(mbar, mbar, U64_TYPE, thread, 1).u64;
      unsigned owner = 0;
      addr_t off = 0;
      if (!((raw >> 32) != 0 &&
            flash_gpgpu_sim::decode_shared_generic(raw, &owner, &off)))
        raw = static_cast<uint32_t>(raw);
      flash_gpgpu_sim::complete_tx_for_red_async(
          thread, raw, static_cast<uint32_t>(size / 8));
    }
  } else {
    printf("Execution error: data_ready not set\n");
    assert(0);
  }
}

void atom_callback(const inst_t *inst, ptx_thread_info *thread) {
  atom_red_callback(inst, thread, false);
}

void red_callback(const inst_t *inst, ptx_thread_info *thread) {
  atom_red_callback(inst, thread, true);
}

// atom_impl will now result in a callback being called in mem_ctrl_pop
// (gpu-sim.c)
void atom_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // SYNTAX
  // atom.space.operation.type d, a, b[, c]; (now read in callback)
  reject_unsupported_atom_red(pI, false);

  // obtain memory space of the operation
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);

  // get the memory address
  const operand_info &src1 = pI->src1();
  // calculation
  unsigned i_type = pI->get_type();
  ptx_reg_t src1_data;
  src1_data = thread->get_operand_value(src1, src1, i_type, thread, 1);
  addr_t effective_address = src1_data.u64;

  // Same decode as the atom callback / remote ld/st: a generic shared
  // window may belong to a peer CTA. Explicit shared offsets stay 32-bit.
  if (space == undefined_space)
    space = generic_space;
  if (space == shared_space && effective_address < SHARED_GENERIC_START)
    effective_address &= 0x00000000FFFFFFFFULL;
  memory_space *mem = NULL;
  decode_space(space, thread, src1, mem, effective_address);
  (void)mem;
  assert(space == global_space || space == shared_space);

  if (thread->m_dsm_remote) thread->m_dsm_offset = effective_address;
  auto *atom_core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  if (thread->m_dsm_remote) {
    if (!flash_gpgpu_sim::dsm_fabric_enabled(atom_core)) {
      flash_gpgpu_sim::abort_dsm_disabled("atom.add", thread->get_hw_sid(),
                                          effective_address);
    }
    const unsigned atom_op = pI->get_atomic();
    const bool integer_add =
        atom_op == ATOMIC_ADD &&
        (i_type == U32_TYPE || i_type == S32_TYPE || i_type == B32_TYPE ||
         i_type == U64_TYPE || i_type == S64_TYPE || i_type == B64_TYPE);
    if (!integer_add) {
      const char *op_name = "other";
      if (atom_op == ATOMIC_ADD) op_name = "add";
      else if (atom_op == ATOMIC_EXCH) op_name = "exch";
      else if (atom_op == ATOMIC_CAS) op_name = "cas";
      const char *type_name = "other";
      if (i_type == F32_TYPE) type_name = "f32";
      else if (i_type == F64_TYPE) type_name = "f64";
      else if (i_type == B32_TYPE) type_name = "b32";
      else if (i_type == B64_TYPE) type_name = "b64";
      else if (i_type == U32_TYPE || i_type == S32_TYPE) type_name = "32";
      else if (i_type == U64_TYPE || i_type == S64_TYPE) type_name = "64";
      else if (i_type == S16_TYPE || i_type == U16_TYPE) type_name = "16";
      char message[256];
      snprintf(message, sizeof(message),
               "GPGPU-Sim ERROR: remote DSM atomic %s type %s is not "
               "supported (only 32/64-bit integer atom.add).\n",
               op_name, type_name);
      printf("%s", message);
      fprintf(stderr, "%s", message);
      fflush(stdout);
      fflush(stderr);
      if (!flash_gpgpu_sim::observe_cluster_fatal(message)) abort();
      thread->m_last_dram_callback.function = NULL;
      thread->m_last_dram_callback.instruction = NULL;
      return;
    }
    size_t at_size;
    int at_t;
    type_info_key::type_decode(i_type, at_size, at_t);
    const operand_info &src2 = pI->src2();
    ptx_reg_t addend =
        thread->get_operand_value(src2, src2, i_type, thread, 1);
    dsm_note_fabric(thread, pI, flash_gpgpu_sim::dsm_op_kind::atom_add,
                    &addend.s64, at_size / 8);
  }

  thread->m_last_effective_address = effective_address;
  thread->m_last_memory_space = space;
  thread->m_last_dram_callback.function = atom_callback;
  thread->m_last_dram_callback.instruction = pI;
}

std::pair<unsigned, unsigned> ptx_thread_info::cta_barrier_operands(
    const ptx_instruction &inst) {
  const auto &id = inst.dst();
  const unsigned barrier = get_operand_value(id, id, U32_TYPE, this, 1).u32;
  if (inst.get_num_operands() == 1) return {barrier, (unsigned)-1};
  const auto &count = inst.src1();
  return {barrier, get_operand_value(count, count, U32_TYPE, this, 1).u32};
}

unsigned ptx_thread_info::bar_warp_mask(const ptx_instruction &inst) {
  const auto &mask = inst.dst();
  return get_operand_value(mask, mask, U32_TYPE, this, 1).u32;
}

void bar_warp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // bar.warp.sync membermask: warp-local synchronization. The SIMT stack
  // (simt_stack::reconverge_barrier) holds every lane in membermask at the
  // instruction until all non-exited member lanes have arrived with the
  // same membermask, so by the time a lane executes this handler the
  // participating lanes are reconverged and prior memory accesses by those
  // lanes are visible. This handler only validates the form; executing
  // with the executing lane outside membermask is undefined in PTX, so it
  // fails closed instead of silently passing as the old NOP mapping did.
  if (pI->barrier_op() != SYNC_OPTION || pI->get_num_operands() != 1) {
    fprintf(stderr,
            "bar.warp: only bar.warp.sync with one membermask operand is "
            "supported\n");
    abort();
  }
  const unsigned mask = thread->bar_warp_mask(*pI);
  const unsigned warp_size =
      thread->get_core() ? thread->get_core()->get_warp_size() : 32;
  const unsigned lane = thread->get_hw_tid() % warp_size;
  if ((warp_size < 32 && (mask >> warp_size) != 0) ||
      !(mask & (1u << lane))) {
    fprintf(stderr,
            "bar.warp.sync: executing lane %u is not in membermask "
            "0x%08x\n",
            lane, mask);
    abort();
  }
}

void bar_impl(const ptx_instruction *pIin, ptx_thread_info *thread) {
  ptx_instruction *pI = const_cast<ptx_instruction *>(pIin);
  const auto &options = pI->get_options();
  if (std::find(options.begin(), options.end(), CLUSTER_OPTION) !=
      options.end()) {
    thread->m_last_dram_callback.function = bar_callback;
    thread->m_last_dram_callback.instruction = pIin;
    return;
  }
  unsigned bar_op = pI->barrier_op();
  unsigned red_op = pI->get_atomic();
  unsigned ctaid = thread->get_hw_ctaid();

  switch (bar_op) {
    case SYNC_OPTION: {
      const auto [id, count] = thread->cta_barrier_operands(*pI);
      pI->set_bar_id(id);
      pI->set_bar_count(count);
      break;
    }
    case ARRIVE_OPTION: {
      const operand_info &op0 = pI->dst();
      const operand_info &op1 = pI->src1();
      ptx_reg_t op0_data;
      ptx_reg_t op1_data;
      op0_data = thread->get_operand_value(op0, op0, U32_TYPE, thread, 1);
      op1_data = thread->get_operand_value(op1, op1, U32_TYPE, thread, 1);
      pI->set_bar_id(op0_data.u32);
      pI->set_bar_count(op1_data.u32);
      break;
    }
    case RED_OPTION: {
      if (pI->get_num_operands() > 3) {
        const operand_info &op1 = pI->src1();
        const operand_info &op2 = pI->src2();
        const operand_info &op3 = pI->src3();
        ptx_reg_t op1_data;
        ptx_reg_t op2_data;
        ptx_reg_t op3_data;
        op1_data = thread->get_operand_value(op1, op1, U32_TYPE, thread, 1);
        op2_data = thread->get_operand_value(op2, op2, U32_TYPE, thread, 1);
        op3_data = thread->get_operand_value(op3, op3, PRED_TYPE, thread, 1);
        op3_data.u32 = (!(op3_data.pred & 0x0001)) ^ op3.is_neg_pred();
        pI->set_bar_id(op1_data.u32);
        pI->set_bar_count(op2_data.u32);
        switch (red_op) {
          case ATOMIC_POPC:
            thread->popc_reduction(ctaid, op1_data.u32, op3_data.u32);
            break;
          case ATOMIC_AND:
            thread->and_reduction(ctaid, op1_data.u32, op3_data.u32);
            break;
          case ATOMIC_OR:
            thread->or_reduction(ctaid, op1_data.u32, op3_data.u32);
            break;
          default:
            abort();
            break;
        }
      } else {
        const operand_info &op1 = pI->src1();
        const operand_info &op2 = pI->src2();
        ptx_reg_t op1_data;
        ptx_reg_t op2_data;
        op1_data = thread->get_operand_value(op1, op1, U32_TYPE, thread, 1);
        op2_data = thread->get_operand_value(op2, op2, PRED_TYPE, thread, 1);
        op2_data.u32 = (!(op2_data.pred & 0x0001)) ^ op2.is_neg_pred();
        pI->set_bar_id(op1_data.u32);
        pI->set_bar_count(thread->get_ntid().x * thread->get_ntid().y *
                          thread->get_ntid().z);
        switch (red_op) {
          case ATOMIC_POPC:
            thread->popc_reduction(ctaid, op1_data.u32, op2_data.u32);
            break;
          case ATOMIC_AND:
            thread->and_reduction(ctaid, op1_data.u32, op2_data.u32);
            break;
          case ATOMIC_OR:
            thread->or_reduction(ctaid, op1_data.u32, op2_data.u32);
            break;
          default:
            abort();
            break;
        }
      }
      break;
    }
    default:
      abort();
      break;
  }

  thread->m_last_dram_callback.function = bar_callback;
  thread->m_last_dram_callback.instruction = pIin;
}

void mbarrier_impl(const ptx_instruction *pIin, ptx_thread_info *thread) {
  handle_mbarrier_inst(pIin, thread);
}

void tma_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  handle_tma_inst(pI, thread);
}

void tensormap_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  handle_tensormap_inst(pI, thread);
}

void fence_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // fence.sc.* ordering is enforced by the timing memory-barrier path.
  // Proxy/tensormap fences retain their separate timing classification.
}

void griddepcontrol_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  (void)pI;
  (void)thread;
}

void clc_try_cancel_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  handle_clc_try_cancel_inst(pI, thread);
}

void clc_is_canceled_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  handle_clc_query_is_canceled_inst(pI, thread);
}

void clc_first_ctaid_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  handle_clc_query_get_first_ctaid_inst(pI, thread);
}

void elect_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  handle_elect_inst(pI, core, inst);
}

void ldmatrix_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  handle_ldmatrix_inst(pI, core, inst);
}

void stmatrix_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  handle_stmatrix_inst(pI, core, inst);
}

void tcgen05_alloc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_alloc_inst(pI, thread);
}

void tcgen05_dealloc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_dealloc_inst(pI, thread);
}

void tcgen05_relinq_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_relinq_inst(pI, thread);
}

void tcgen05_mma_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_mma_inst(pI, thread);
}

void tcgen05_commit_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_commit_inst(pI, thread);
}

void tcgen05_ld_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_ld_inst(pI, thread);
}

void tcgen05_st_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_st_inst(pI, thread);
}

void tcgen05_wait_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_wait_inst(pI, thread);
}

void tcgen05_cp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_cp_inst(pI, thread);
}

void tcgen05_shift_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_shift_inst(pI, thread);
}

void tcgen05_fence_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_tcgen05_fence_inst(pI, thread);
}

void cp_async_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // PTX ISA: cp.async requires sm_80 or higher (not sm_75).
  const unsigned ptx_target = thread->get_ptx_version().target();
  if (ptx_target < 80) {
    fprintf(stderr,
            "GPGPU-Sim PTX: ERROR ** cp.async requires sm_80 or higher "
            "(target sm_%u, fail-closed): %s\n",
            ptx_target, pI->to_string().c_str());
    abort();
  }
  const int opcode = pI->get_opcode();
  if (opcode == CP_ASYNC_MBARRIER_ARRIVE_OP) {
    assert(pI->get_num_operands() == 1);
    assert(pI->membar_level() == CTA_OPTION);
    assert(pI->get_type() == B64_TYPE);
    const operand_info &addr_op = pI->operand_lookup(0);
    const uint32_t addr =
        thread->get_operand_value(addr_op, addr_op, U32_TYPE, thread, 0).u32;
    inst_t::mbarrier_info_t info;
    info.bar_id = addr;
    const_cast<ptx_instruction *>(pI)->set_mbarrier_info(
        thread->get_laneid(), info);
    return;
  }

  if (opcode == CP_ASYNC_COMMIT_OP || opcode == CP_ASYNC_WAIT_OP) return;

  for (int opt : pI->get_options()) {
    if (opt == COMMIT_GROUP_OPTION || opt == WAIT_GROUP_OPTION) return;
  }

  const operand_info &dst = pI->dst();
  const operand_info &src = pI->src1();

  addr_t smem_addr =
      thread->get_operand_value(dst, dst, U64_TYPE, thread, 1).u64;
  addr_t gmem_addr =
      thread->get_operand_value(src, dst, U64_TYPE, thread, 1).u64;
  smem_addr &= 0x00000000FFFFFFFFULL;

  unsigned cp_size = 16;
  const operand_info &cp_size_op = pI->src2();
  if (cp_size_op.is_literal()) {
    cp_size = (unsigned)cp_size_op.get_literal_value().u64;
  }
  assert((cp_size == 4 || cp_size == 8 || cp_size == 16) &&
         "cp.async cp-size must be 4, 8, or 16 bytes");

  unsigned source_bytes = cp_size;
  if (const operand_info *source_size_op =
          pI->cp_async_source_control_operand()) {
    bool is_ignore_src = false;
    if (source_size_op->is_reg()) {
      const type_info_key &type =
          source_size_op->get_symbol()->type()->get_key();
      is_ignore_src = type.scalar_type() == PRED_TYPE;
    }

    if (is_ignore_src) {
      const ptx_reg_t value = thread->get_operand_value(
          *source_size_op, *source_size_op, PRED_TYPE, thread, 0);
      // Predicate bit 0 is the inverted zero flag: zero represents true.
      source_bytes = (value.pred & 0x1) ? cp_size : 0;
    } else {
      source_bytes = thread
                         ->get_operand_value(*source_size_op, *source_size_op,
                                             U32_TYPE, thread, 0)
                         .u32;
    }
  }
  if (source_bytes > cp_size) {
    fprintf(stderr,
            "GPGPU-Sim PTX: cp.async source size %u exceeds copy size %u\n",
            source_bytes, cp_size);
    abort();
  }

  memory_space *gmem = thread->get_global_memory();
  memory_space *smem = thread->m_shared_mem;

  unsigned char buf[16] = {0};
  if (source_bytes > 0) gmem->read(gmem_addr, source_bytes, buf);
  smem->write(smem_addr, cp_size, buf, thread, pI);

  thread->m_last_effective_address = gmem_addr;
  thread->m_last_memory_space = global_space;
  thread->m_last_memory_access_size = source_bytes;
}

void bfe_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  unsigned i_type = pI->get_type();
  unsigned msb = (i_type == U32_TYPE || i_type == S32_TYPE) ? 31 : 63;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  ptx_reg_t src = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  ptx_reg_t c = thread->get_operand_value(src3, dst, i_type, thread, 1);
  ptx_reg_t data;
  unsigned pos = b.u32 & 0xFF;
  unsigned len = c.u32 & 0xFF;
  switch (i_type) {
    case U32_TYPE: {
      unsigned mask;
      data.u32 = src.u32 >> pos;
      mask = 0xFFFFFFFF >> (32 - len);
      data.u32 &= mask;
      break;
    }
    case U64_TYPE: {
      unsigned long mask;
      data.u64 = src.u64 >> pos;
      mask = 0xFFFFFFFFFFFFFFFF >> (64 - len);
      data.u64 &= mask;
      break;
    }
    case S32_TYPE: {
      unsigned mask;
      unsigned min = MY_MIN_I(pos + len - 1, msb);
      unsigned sbit = len == 0 ? 0 : (src.s32 >> min) & 0x1;
      data.s32 = src.s32 >> pos;
      if (sbit > 0) {
        mask = 0xFFFFFFFF << len;
        data.s32 |= mask;
      } else {
        mask = 0xFFFFFFFF >> (32 - len);
        data.s32 &= mask;
      }
      break;
    }
    case S64_TYPE: {
      unsigned long mask;
      unsigned min = MY_MIN_I(pos + len - 1, msb);
      unsigned sbit = len == 0 ? 0 : (src.s64 >> min) & 0x1;
      data.s64 = src.s64 >> pos;
      if (sbit > 0) {
        mask = 0xFFFFFFFFFFFFFFFF << len;
        data.s64 |= mask;
      } else {
        mask = 0xFFFFFFFFFFFFFFFF >> (64 - len);
        data.s64 &= mask;
      }
      break;
    }
    default:
      printf("Operand type not supported for BFE instruction.\n");
      abort();
      return;
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void bfi_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  int i, max;
  ptx_reg_t src1_data, src2_data;
  ptx_reg_t src3_data, src4_data, data;

  const operand_info &dst =
      pI->dst();  // get operand info of sources and destination
  const operand_info &src1 =
      pI->src1();  // use them to determine that they are of type 'register'
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  const operand_info &src4 = pI->src4();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);
  src3_data = thread->get_operand_value(src3, dst, i_type, thread, 1);
  src4_data = thread->get_operand_value(src4, dst, i_type, thread, 1);

  switch (i_type) {
    case B32_TYPE:
      max = 32;
      break;
    case B64_TYPE:
      max = 64;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }
  data = src2_data;
  unsigned pos = src3_data.u32 & 0xFF;
  unsigned len = src4_data.u32 & 0xFF;
  // Operate on the full register width: the previous u32-only loop broke
  // bfi.b64 field insertions at or above bit 32 (e.g. the bfi chains nvcc
  // emits to assemble a 64-bit value from byte loads).
  for (i = 0; i < len && pos + i < max; i++) {
    data.u64 = (~(1ULL << (pos + i))) & data.u64;
    data.u64 = data.u64 | (((src1_data.u64 >> i) & 1ULL) << (pos + i));
  }
  if (max == 32) data.u64 &= 0xffffffffULL;
  thread->set_operand_value(dst, data, i_type, thread, pI);
}
void bfind_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const unsigned i_type = pI->get_type();

  const ptx_reg_t src1_data =
      thread->get_operand_value(src1, dst, i_type, thread, 1);
  const unsigned bits = (i_type == U32_TYPE || i_type == S32_TYPE) ? 32 : 64;
  assert(i_type == U32_TYPE || i_type == S32_TYPE || i_type == U64_TYPE ||
         i_type == S64_TYPE);
  const uint64_t value = bits == 32 ? src1_data.u32 : src1_data.u64;
  bool shift_amount = false;
  for (int option : pI->get_options())
    shift_amount |= option == SHIFTAMT_OPTION;
  const uint32_t d_data = flash_gpgpu_sim::find_non_sign_bit(
      value, bits, i_type == S32_TYPE || i_type == S64_TYPE, shift_amount);

  // store d
  thread->set_operand_value(dst, d_data, U32_TYPE, thread, pI);
}

void bra_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &target = pI->dst();
  ptx_reg_t target_pc =
      thread->get_operand_value(target, target, U32_TYPE, thread, 1);

  thread->m_branch_taken = true;
  thread->set_npc(target_pc);
}

void brx_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &target = pI->dst();
  ptx_reg_t target_pc =
      thread->get_operand_value(target, target, U32_TYPE, thread, 1);

  thread->m_branch_taken = true;
  thread->set_npc(target_pc);
}

void break_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &target = thread->pop_breakaddr();
  ptx_reg_t target_pc =
      thread->get_operand_value(target, target, U32_TYPE, thread, 1);

  thread->m_branch_taken = true;
  thread->set_npc(target_pc);
}

void breakaddr_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &target = pI->dst();
  thread->push_breakaddr(target);
  assert(
      pI->has_pred() ==
      false);  // pdom analysis cannot handle if this instruction is predicated
}

void brev_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);

  unsigned msb;
  switch (i_type) {
    case B32_TYPE:
      msb = 31;
      for (unsigned i = 0; i <= msb; i++) {
        if ((src1_data.u32 & (1 << i))) data.u32 |= 1 << (msb - i);
      }
      break;
    case B64_TYPE:
      msb = 63;
      for (unsigned i = 0; i <= msb; i++) {
        if ((src1_data.u64 & (1 << i))) data.u64 |= 1 << (msb - i);
      }
      break;
    default:
      assert(0);
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
}
void brkpt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // PTX brkpt is a breakpoint for an attached debugger; with no debugger
  // it has no architectural effect and execution continues.
  (void)pI;
  (void)thread;
}

unsigned trunc(unsigned num, unsigned precision) {
  int mask = 1, latest_one = -1;
  unsigned data = num;
  for (unsigned j = 0; j < sizeof(unsigned) * 8; j++) {
    int bit = data & mask;
    if (bit == 1) latest_one = j;
    data >>= 1;
  }
  if (latest_one >= precision) {
    num >>= (latest_one - precision + 1);
  }
  return num;
}
void mapping(int thread, int wmma_type, int wmma_layout, int type, int index,
             int stride, int &row, int &col, int &assg_offset) {
  int offset;
  int c_row_offset[] = {0, 8, 0, 8, 4, 12, 4, 12};
  int c_col_offset[] = {0, 0, 8, 8, 0, 0, 8, 8};
  int c_tg_inside_row_offset[] = {0, 1, 0, 1};
  int c_tg_inside_col_offset[] = {0, 0, 2, 2};
  int c_inside_row_offset[] = {0, 0, 2, 2, 0, 0, 2, 2};
  int c_inside_col_offset[] = {0, 1, 0, 1, 4, 5, 4, 5};

  offset = thread_group_offset(thread, wmma_type, wmma_layout, type, stride);

  if (wmma_type == LOAD_A) {
    if (wmma_layout == ROW) {
      offset += index + 8 * ((thread % 16) / 8);
    } else {
      offset += 64 * (index / 4) + index % 4 + 128 * ((thread % 16) / 8);
    }
    offset = (offset / 16) * stride + offset % 16;
    assg_offset = index + 8 * ((thread % 16) / 8);
  } else if (wmma_type == LOAD_B) {
    if (wmma_layout == ROW) {
      offset += 64 * (index / 4) + index % 4 + 128 * ((thread % 16) / 8);
    } else {
      offset += index + 8 * ((thread % 16) / 8);
    }
    offset = (offset / 16) * stride + offset % 16;
    assg_offset = index + 8 * ((thread % 16) / 8);
  } else if (wmma_type == LOAD_C) {
    if (type == F16_TYPE) {
      row = c_row_offset[thread / 4] + thread % 4;
      col = c_col_offset[thread / 4] + index;
    } else {
      row = c_row_offset[thread / 4] + c_tg_inside_row_offset[thread % 4] +
            c_inside_row_offset[index];
      col = c_col_offset[thread / 4] + c_tg_inside_col_offset[thread % 4] +
            c_inside_col_offset[index];
    }
    assg_offset = index;
  }

  if (wmma_type == LOAD_A || wmma_type == LOAD_B) {
    if (wmma_layout == ROW) {
      row = offset / 16;
      col = offset % 16;
    } else {
      col = offset / 16;
      row = offset % 16;
    }
  }
}

void mma_impl(const ptx_instruction *pI, core_t *core, warp_inst_t inst) {
  int i, j, k, thrd;
  int row, col, offset;
  ptx_reg_t matrix_a[16][16];
  ptx_reg_t matrix_b[16][16];
  ptx_reg_t matrix_c[16][16];
  ptx_reg_t matrix_d[16][16];
  ptx_reg_t src_data;
  ptx_thread_info *thread;

  unsigned a_layout = pI->get_wmma_layout(0);
  unsigned b_layout = pI->get_wmma_layout(1);
  unsigned type = pI->get_type();
  unsigned type2 = pI->get_type2();
  int tid;
  const operand_info &dst = pI->operand_lookup(0);

  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();
  float temp;
  half temp2;

  for (thrd = 0; thrd < core->get_warp_size(); thrd++) {
    thread = core->get_thread_info()[tid + thrd];
    MMA_TRACE_LANE(core, inst, thrd, { mma_trace.append("lane=%d\n", thrd); });
    for (int operand_num = 1; operand_num <= 3; operand_num++) {
      const operand_info &src_a = pI->operand_lookup(operand_num);
      unsigned nelem = src_a.get_vect_nelem();
      ptx_reg_t v[8];
      thread->get_vector_operand_values(src_a, v, nelem);
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("lane=%d operand=%d values: ", thrd, operand_num);
        for (k = 0; k < nelem; k++) {
          mma_trace.append("%llx ", v[k].u64);
        }
        mma_trace.append("\n");
      });
      ptx_reg_t nw_v[16];
      int hex_val;

      if (!((operand_num == 3) && (type2 == F32_TYPE))) {
        for (k = 0; k < 2 * nelem; k++) {
          if (k % 2 == 1)
            hex_val = (v[k / 2].s64 & 0xffff);
          else
            hex_val = ((v[k / 2].s64 & 0xffff0000) >> 16);
          nw_v[k].f16 = *(reinterpret_cast<half *>(hex_val));
        }
      }
      if (!((operand_num == 3) && (type2 == F32_TYPE))) {
        MMA_TRACE_LANE(core, inst, thrd, {
          mma_trace.append("lane=%d operand=%d unpacked: ", thrd, operand_num);
          for (k = 0; k < 2 * nelem; k++) {
            mma_trace.append("%.2f ", static_cast<float>(nw_v[k].f16));
          }
          mma_trace.append("\n");
        });
      } else {
        MMA_TRACE_LANE(core, inst, thrd, {
          mma_trace.append("lane=%d operand=%d unpacked: ", thrd, operand_num);
          for (k = 0; k < 8; k++) {
            mma_trace.append("%.2f ", v[k].f32);
          }
          mma_trace.append("\n");
        });
      }
      switch (operand_num) {
        case 1:  // operand 1
          for (k = 0; k < 8; k++) {
            mapping(thrd, LOAD_A, a_layout, F16_TYPE, k, 16, row, col, offset);
            MMA_TRACE_LANE(core, inst, thrd, {
              mma_trace.append("A:thread=%d,row=%d,col=%d,offset=%d\n", thrd,
                               row, col, offset);
            });
            matrix_a[row][col] = nw_v[offset];
          }
          break;
        case 2:  // operand 2
          for (k = 0; k < 8; k++) {
            mapping(thrd, LOAD_B, b_layout, F16_TYPE, k, 16, row, col, offset);
            MMA_TRACE_LANE(core, inst, thrd, {
              mma_trace.append("B:thread=%d,row=%d,col=%d,offset=%d\n", thrd,
                               row, col, offset);
            });
            matrix_b[row][col] = nw_v[offset];
          }
          break;
        case 3:  // operand 3
          for (k = 0; k < 8; k++) {
            mapping(thrd, LOAD_C, ROW, type2, k, 16, row, col, offset);
            MMA_TRACE_LANE(core, inst, thrd, {
              mma_trace.append("C:thread=%d,row=%d,col=%d,offset=%d\n", thrd,
                               row, col, offset);
            });
            if (type2 != F16_TYPE) {
              matrix_c[row][col] = v[offset];
            } else {
              matrix_c[row][col] = nw_v[offset];
            }
          }
          break;
        default:
          printf("Invalid Operand Index\n");
      }
    }
  }
  MMA_TRACE(core, inst, {
    mma_trace.append("MATRIX_A\n");
    for (i = 0; i < 16; i++) {
      for (j = 0; j < 16; j++) {
        temp = matrix_a[i][j].f16;
        mma_trace.append("%.2f ", temp);
      }
      mma_trace.append("\n");
    }
    mma_trace.append("MATRIX_B\n");
    for (i = 0; i < 16; i++) {
      for (j = 0; j < 16; j++) {
        temp = matrix_b[i][j].f16;
        mma_trace.append("%.2f ", temp);
      }
      mma_trace.append("\n");
    }
    mma_trace.append("MATRIX_C\n");
    for (i = 0; i < 16; i++) {
      for (j = 0; j < 16; j++) {
        if (type2 == F16_TYPE) {
          temp = matrix_c[i][j].f16;
          mma_trace.append("%.2f ", temp);
        } else
          mma_trace.append("%.2f ", matrix_c[i][j].f32);
      }
      mma_trace.append("\n");
    }
  });
  for (i = 0; i < 16; i++) {
    for (j = 0; j < 16; j++) {
      matrix_d[i][j].f16 = 0;
    }
  }

  for (i = 0; i < 16; i++) {
    for (j = 0; j < 16; j++) {
      for (k = 0; k < 16; k++) {
        matrix_d[i][j].f16 =
            matrix_d[i][j].f16 + matrix_a[i][k].f16 * matrix_b[k][j].f16;
      }
      if ((type == F16_TYPE) && (type2 == F16_TYPE))
        matrix_d[i][j].f16 += matrix_c[i][j].f16;
      else if ((type == F32_TYPE) && (type2 == F16_TYPE)) {
        temp2 = matrix_d[i][j].f16 + matrix_c[i][j].f16;
        temp = temp2;
        matrix_d[i][j].f32 = temp;
      } else if ((type == F16_TYPE) && (type2 == F32_TYPE)) {
        temp = matrix_d[i][j].f16;
        temp += matrix_c[i][j].f32;
        matrix_d[i][j].f16 = half(temp);
      } else {
        temp = matrix_d[i][j].f16;
        temp += matrix_c[i][j].f32;
        matrix_d[i][j].f32 = temp;
      }
    }
  }
  MMA_TRACE(core, inst, {
    mma_trace.append("MATRIX_D\n");
    for (i = 0; i < 16; i++) {
      for (j = 0; j < 16; j++) {
        if (type == F16_TYPE) {
          temp = matrix_d[i][j].f16;
          mma_trace.append("%.2f ", temp);
        } else
          mma_trace.append("%.2f ", matrix_d[i][j].f32);
      }
      mma_trace.append("\n");
    }
  });
  for (thrd = 0; thrd < core->get_warp_size(); thrd++) {
    int row_t[8];
    int col_t[8];
    for (k = 0; k < 8; k++) {
      mapping(thrd, LOAD_C, ROW, type, k, 16, row_t[k], col_t[k], offset);
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("mma:store:row:%d,col%d\n", row_t[k], col_t[k]);
      });
    }
    thread = core->get_thread_info()[tid + thrd];

    if (type == F32_TYPE) {
      thread->set_wmma_vector_operand_values(
          dst, matrix_d[row_t[0]][col_t[0]], matrix_d[row_t[1]][col_t[1]],
          matrix_d[row_t[2]][col_t[2]], matrix_d[row_t[3]][col_t[3]],
          matrix_d[row_t[4]][col_t[4]], matrix_d[row_t[5]][col_t[5]],
          matrix_d[row_t[6]][col_t[6]], matrix_d[row_t[7]][col_t[7]]);

      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("thread%d:", thrd);
        for (k = 0; k < 8; k++) {
          mma_trace.append("%.2f ", matrix_d[row_t[k]][col_t[k]].f32);
        }
        mma_trace.append("\n");
      });
    } else if (type == F16_TYPE) {
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("thread%d:", thrd);
        for (k = 0; k < 8; k++) {
          temp = matrix_d[row_t[k]][col_t[k]].f16;
          mma_trace.append("%.2f ", temp);
        }
        mma_trace.append("\n");

        mma_trace.append("thread%d:", thrd);
        for (k = 0; k < 8; k++) {
          mma_trace.append("%x ",
                           (unsigned int)matrix_d[row_t[k]][col_t[k]].f16);
        }
        mma_trace.append("\n");
      });
      ptx_reg_t nw_data1, nw_data2, nw_data3, nw_data4;
      nw_data1.s64 = ((matrix_d[row_t[0]][col_t[0]].s64 & 0xffff)) |
                     ((matrix_d[row_t[1]][col_t[1]].s64 & 0xffff) << 16);
      nw_data2.s64 = ((matrix_d[row_t[2]][col_t[2]].s64 & 0xffff)) |
                     ((matrix_d[row_t[3]][col_t[3]].s64 & 0xffff) << 16);
      nw_data3.s64 = ((matrix_d[row_t[4]][col_t[4]].s64 & 0xffff)) |
                     ((matrix_d[row_t[5]][col_t[5]].s64 & 0xffff) << 16);
      nw_data4.s64 = ((matrix_d[row_t[6]][col_t[6]].s64 & 0xffff)) |
                     ((matrix_d[row_t[7]][col_t[7]].s64 & 0xffff) << 16);
      thread->set_vector_operand_values(dst, nw_data1, nw_data2, nw_data3,
                                        nw_data4);
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append("thread%d=%llx,%llx,%llx,%llx", thrd, nw_data1.s64,
                         nw_data2.s64, nw_data3.s64, nw_data4.s64);
      });

    } else {
      printf("wmma:mma:wrong type\n");
      abort();
    }
  }
}

void call_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  static unsigned call_uid_next = 1;

  const operand_info &target = pI->func_addr();
  assert(target.is_function_address());
  const symbol *func_addr = target.get_symbol();
  function_info *target_func = func_addr->get_pc();
  if (target_func->is_pdom_set()) {
    printf("GPGPU-Sim PTX: PDOM analysis already done for %s \n",
           target_func->get_name().c_str());
  } else {
    printf("GPGPU-Sim PTX: finding reconvergence points for \'%s\'...\n",
           target_func->get_name().c_str());
    /*
     * Some of the instructions like printf() gives the gpgpusim the wrong
     * impression that it is a function call. As printf() doesnt have a body
     * like functions do, doing pdom analysis for printf() causes a crash.
     */
    if (target_func->get_function_size() > 0) target_func->do_pdom();
    target_func->set_pdom();
  }

  // check that number of args and return match function requirements
  if (pI->has_return() ^ target_func->has_return()) {
    printf(
        "GPGPU-Sim PTX: Execution error - mismatch in number of return values "
        "between\n"
        "               call instruction and function declaration\n");
    abort();
  }
  unsigned n_return = target_func->has_return();
  unsigned n_args = target_func->num_args();
  unsigned n_operands = pI->get_num_operands();

  if (n_operands != (n_return + 1 + n_args)) {
    printf(
        "GPGPU-Sim PTX: Execution error - mismatch in number of arguements "
        "between\n"
        "               call instruction and function declaration\n");
    abort();
  }

  // handle intrinsic functions
  std::string fname = target_func->get_name();
  if (fname == "vprintf") {
    gpgpusim_cuda_vprintf(pI, thread, target_func);
    return;
  }
#if (CUDART_VERSION >= 5000)
  // Jin: handle device runtime apis for CDP
  else if (fname == "cudaGetParameterBufferV2") {
    target_func->gpgpu_ctx->device_runtime->gpgpusim_cuda_getParameterBufferV2(
        pI, thread, target_func);
    return;
  } else if (fname == "cudaLaunchDeviceV2") {
    target_func->gpgpu_ctx->device_runtime->gpgpusim_cuda_launchDeviceV2(
        pI, thread, target_func);
    return;
  } else if (fname == "cudaStreamCreateWithFlags") {
    target_func->gpgpu_ctx->device_runtime->gpgpusim_cuda_streamCreateWithFlags(
        pI, thread, target_func);
    return;
  } else if (fname == "cudaGraphSetConditional") {
    // Device-side conditional graph node control: an extern PTX function
    // with no body, like the CDP runtime calls above.
    target_func->gpgpu_ctx->device_runtime->gpgpusim_cuda_graphSetConditional(
        pI, thread, target_func);
    return;
  } else if (fname == "cudaCGGetIntrinsicHandle" ||
             fname == "cudaCGSynchronize" ||
             fname == "cudaCGSynchronizeGrid" || fname == "cudaCGGetSize" ||
             fname == "cudaCGGetRank" ||
             fname == "cudaGraphKernelNodeSetEnabled" ||
             fname == "cudaGraphKernelNodeSetGridDim" ||
             fname == "cudaGraphKernelNodeSetParam" ||
             fname == "cudaGraphKernelNodeUpdatesApply" ||
             fname == "__cudaCDP2GetParameterBuffer" ||
             fname == "cudaGetParameterBuffer" ||
             fname == "__cudaCDP2LaunchDevice_ptsz" ||
             fname == "__cudaCDP2LaunchDevice" ||
             fname == "cudaLaunchDevice") {
    // Device-runtime remainder: cooperative-groups intrinsics,
    // device-side graph kernel-node updates, and the CDP2
    // parameter-buffer/launch spellings behind cudaGetParameterBuffer
    // and cudaLaunchDevice.  cudaGetCurrentGraphExec,
    // cudaGridDependencySynchronize and
    // cudaTriggerProgrammaticLaunchCompletion compile to PTX
    // (%current_graph_exec / griddepcontrol), not calls.
    target_func->gpgpu_ctx->device_runtime->gpgpusim_cuda_device_remainder(
        pI, thread, target_func);
    return;
  }
#endif

  // read source arguements into register specified in declaration of function
  arg_buffer_list_t arg_values;
  copy_args_into_buffer_list(pI, thread, target_func, arg_values);

  // record local for return value (we only support a single return value)
  const symbol *return_var_src = NULL;
  const symbol *return_var_dst = NULL;
  if (target_func->has_return()) {
    return_var_dst = pI->dst().get_symbol();
    return_var_src = target_func->get_return_var();
  }

  gpgpu_sim *gpu = thread->get_gpu();
  unsigned callee_pc = 0, callee_rpc = 0;
  if (gpu->simd_model() == POST_DOMINATOR) {
    thread->get_core()->get_pdom_stack_top_info(thread->get_hw_wid(),
                                                &callee_pc, &callee_rpc);
    assert(callee_pc == thread->get_pc());
  }

  thread->callstack_push(callee_pc + pI->inst_size(), callee_rpc,
                         return_var_src, return_var_dst, call_uid_next++);

  copy_buffer_list_into_frame(thread, arg_values);

  thread->set_npc(target_func);
}

// Ptxplus version of call instruction. Jumps to a label not a different Kernel.
void callp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  static unsigned call_uid_next = 1;

  const operand_info &target = pI->dst();
  ptx_reg_t target_pc =
      thread->get_operand_value(target, target, U32_TYPE, thread, 1);

  const symbol *return_var_src = NULL;
  const symbol *return_var_dst = NULL;

  gpgpu_sim *gpu = thread->get_gpu();
  unsigned callee_pc = 0, callee_rpc = 0;
  if (gpu->simd_model() == POST_DOMINATOR) {
    thread->get_core()->get_pdom_stack_top_info(thread->get_hw_wid(),
                                                &callee_pc, &callee_rpc);
    assert(callee_pc == thread->get_pc());
  }

  thread->callstack_push_plus(callee_pc + pI->inst_size(), callee_rpc,
                              return_var_src, return_var_dst, call_uid_next++);
  thread->set_npc(target_pc);
}

void clmad_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // clmad.mode.u64 d, a, b, c: carryless (GF(2)) multiply-add. The
  // 128-bit carryless product of a and b XORs b shifted left by i for
  // every set bit i of a; .lo/.hi selects one 64-bit half of that
  // product, which is then XORed with the accumulator c.
  const operand_info &dst = pI->dst();
  unsigned i_type = pI->get_type();
  if (i_type != U64_TYPE || pI->get_num_operands() != 4 ||
      pI->is_lo() == pI->is_hi()) {
    printf("Execution error: clmad requires .lo or .hi with .u64 type\n");
    assert(0);
  }
  ptx_reg_t a = thread->get_operand_value(pI->src1(), dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(pI->src2(), dst, i_type, thread, 1);
  ptx_reg_t c = thread->get_operand_value(pI->src3(), dst, i_type, thread, 1);

  unsigned __int128 product = 0;
  for (unsigned i = 0; i < 64; i++) {
    if ((a.u64 >> i) & 1ULL) {
      product ^= static_cast<unsigned __int128>(b.u64) << i;
    }
  }
  ptx_reg_t d;
  d.u64 = (pI->is_hi() ? static_cast<unsigned long long>(product >> 64)
                        : static_cast<unsigned long long>(product)) ^
          c.u64;
  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void clz_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  int max;
  unsigned long long mask;
  d.u64 = 0;

  switch (i_type) {
    case B32_TYPE:
      max = 32;
      mask = 0x80000000;
      break;
    case B64_TYPE:
      max = 64;
      mask = 0x8000000000000000;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  while ((d.u32 < max) && ((a.u64 & mask) == 0)) {
    d.u32++;
    a.u64 = a.u64 << 1;
  }

  thread->set_operand_value(dst, d, B32_TYPE, thread, pI);
}

void cnot_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case PRED_TYPE:
      d.pred = ((a.pred & 0x0001) == 0) ? 1 : 0;
      break;
    case B16_TYPE:
      d.u16 = (a.u16 == 0) ? 1 : 0;
      break;
    case B32_TYPE:
      d.u32 = (a.u32 == 0) ? 1 : 0;
      break;
    case B64_TYPE:
      d.u64 = (a.u64 == 0) ? 1 : 0;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void copysign_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // copysign.type d, a, b: magnitude of b with the sign bit of a
  // (PTX ISA operand order is the reverse of C99 copysign(mag, sign)).
  const operand_info &dst = pI->dst();
  const unsigned i_type = pI->get_type();
  ptx_reg_t a = thread->get_operand_value(pI->src1(), dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(pI->src2(), dst, i_type, thread, 1);
  ptx_reg_t d;
  d.u64 = 0;
  switch (i_type) {
    case F32_TYPE:
      d.u32 = (b.u32 & 0x7fffffffu) | (a.u32 & 0x80000000u);
      break;
    case F64_TYPE:
    case FF64_TYPE:
      d.u64 = (b.u64 & 0x7fffffffffffffffull) | (a.u64 & 0x8000000000000000ull);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }
  thread->set_operand_value(dst, d, i_type, thread, pI);
}

namespace {
// sin/cos.approx.2pi.ftz.f32: the input is in cycles, so the argument is
// 2*pi*a.  .ftz flushes subnormal inputs and results to signed zero.
// The double evaluation keeps the approx result correctly rounded for
// the reduced arguments the form is meant for; large arguments lose
// phase precision exactly as an approximate SFU form may.
float sin_cos_2pi_ftz(float a, bool is_sin) {
  if ((bits_from_f32(a) & 0x7f800000u) == 0) a = std::copysign(0.0f, a);
  const double angle = 6.283185307179586476925286766559 * (double)a;
  float r = (float)(is_sin ? std::sin(angle) : std::cos(angle));
  if ((bits_from_f32(r) & 0x7f800000u) == 0 && r != 0)
    r = std::copysign(0.0f, r);
  return r;
}
}  // namespace

void cos_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      d.f32 = ptx_has_option(pI, TWO_PI_OPTION)
                  ? sin_cos_2pi_ftz(a.f32, false)
                  : cos(a.f32);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

ptx_reg_t chop(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
               int rounding_mode, int saturation_mode) {
  switch (to_width) {
    case 8:
      x.mask_and(0, 0xFF);
      break;
    case 16:
      x.mask_and(0, 0xFFFF);
      break;
    case 32:
      x.mask_and(0, 0xFFFFFFFF);
      break;
    case 64:
      break;
    default:
      assert(0);
  }
  return x;
}

ptx_reg_t sext(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
               int rounding_mode, int saturation_mode) {
  x = chop(x, 0, from_width, 0, rounding_mode, saturation_mode);
  switch (from_width) {
    case 8:
      if (x.get_bit(7)) x.mask_or(0xFFFFFFFF, 0xFFFFFF00);
      break;
    case 16:
      if (x.get_bit(15)) x.mask_or(0xFFFFFFFF, 0xFFFF0000);
      break;
    case 32:
      if (x.get_bit(31)) x.mask_or(0xFFFFFFFF, 0x00000000);
      break;
    case 64:
      break;
    default:
      assert(0);
  }
  return x;
}

// sign extend depending on the destination register size - hack to get
// SobelFilter working in CUDA 4.2
ptx_reg_t sexd(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
               int rounding_mode, int saturation_mode) {
  x = chop(x, 0, from_width, 0, rounding_mode, saturation_mode);
  switch (to_width) {
    case 8:
      if (x.get_bit(7)) x.mask_or(0xFFFFFFFF, 0xFFFFFF00);
      break;
    case 16:
      if (x.get_bit(15)) x.mask_or(0xFFFFFFFF, 0xFFFF0000);
      break;
    case 32:
      if (x.get_bit(31)) x.mask_or(0xFFFFFFFF, 0x00000000);
      break;
    case 64:
      break;
    default:
      assert(0);
  }
  return x;
}

ptx_reg_t zext(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
               int rounding_mode, int saturation_mode) {
  return chop(x, 0, from_width, 0, rounding_mode, saturation_mode);
}

// Float-to-integer cvt (PTX ISA, cvt instruction): the result is clamped
// to the destination range by default (.sat is redundant). NaN converts
// to zero when the source is not .f64 and the destination is not
// .s64/.u64, otherwise to 1 << (BitWidth(dst) - 1) (MININT for signed,
// (MAXINT >> 1) + 1 for unsigned). Bounds are powers of two so the
// 64-bit maxima are never materialized as doubles ((double)INT64_MAX
// rounds to 2^63, and casting that back is undefined behavior).
static ptx_reg_t float_to_int(double value, unsigned from_width,
                              unsigned to_width, int to_sign,
                              int rounding_mode) {
  double tmp;
  switch (rounding_mode) {
    case RNI_OPTION:
      tmp = std::nearbyint(value);
      break;
    case RMI_OPTION:
      tmp = std::floor(value);
      break;
    case RPI_OPTION:
      tmp = std::ceil(value);
      break;
    case RZI_OPTION:
    default:
      tmp = std::trunc(value);
      break;
  }

  ptx_reg_t y;
  y.u64 = 0;
  if (std::isnan(tmp)) {
    if (from_width == 64 || to_width == 64) {
      y.u64 = 1ULL << (to_width - 1);
    }
    return y;
  }
  if (to_sign == 1) {
    const double bound = std::ldexp(1.0, static_cast<int>(to_width) - 1);
    long long result;
    if (tmp >= bound) {
      result = (to_width == 64) ? INT64_MAX
                                : static_cast<long long>(bound) - 1;
    } else if (tmp < -bound) {
      result = (to_width == 64) ? INT64_MIN
                                : -static_cast<long long>(bound);
    } else {
      result = static_cast<long long>(tmp);
    }
    switch (to_width) {
      case 8: y.s8 = static_cast<int8_t>(result); break;
      case 16: y.s16 = static_cast<short>(result); break;
      case 32: y.s32 = static_cast<int>(result); break;
      case 64: y.s64 = result; break;
      default: assert(0); break;
    }
  } else {
    const double bound = std::ldexp(1.0, static_cast<int>(to_width));
    unsigned long long result;
    if (tmp >= bound) {
      result = (to_width == 64)
                   ? UINT64_MAX
                   : static_cast<unsigned long long>(bound) - 1;
    } else if (tmp < 0) {
      result = 0;
    } else {
      result = static_cast<unsigned long long>(tmp);
    }
    switch (to_width) {
      case 8: y.u8 = static_cast<unsigned char>(result); break;
      case 16: y.u16 = static_cast<unsigned short>(result); break;
      case 32: y.u32 = static_cast<unsigned int>(result); break;
      case 64: y.u64 = result; break;
      default: assert(0); break;
    }
  }
  return y;
}

ptx_reg_t f2x(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  (void)saturation_mode;  // .sat is redundant for float-to-int
  if (to_sign == 0 || to_sign == 1) {
    const double value = (from_width == 16)
                             ? static_cast<double>(float(x.f16))
                             : static_cast<double>(x.f32);
    return float_to_int(value, from_width, to_width, to_sign,
                        rounding_mode);
  }
  ptx_reg_t y;
  switch (to_width) {
    case 16:
      y.f16 = half_float::half_cast<half,
                                    std::numeric_limits<float>::round_style>(
          x.f32);
      break;
    case 32:
      y.f32 = float(x.f16);
      break;  // handled by f2f
    case 64:
      y.f64 = x.f32;
      break;
    default:
      assert(0);
      break;
  }
  return y;
}

ptx_reg_t d2x(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  assert(from_width == 64);
  (void)saturation_mode;  // .sat is redundant for float-to-int
  if (to_sign == 0 || to_sign == 1) {
    return float_to_int(x.f64, from_width, to_width, to_sign,
                        rounding_mode);
  }
  ptx_reg_t y;
  switch (to_width) {
    case 16:
      assert(0);
      break;
    case 32:
      y.f32 = x.f64;
      break;
    case 64:
      y.f64 = x.f64;  // should be handled by d2d
      break;
    default:
      assert(0);
      break;
  }
  return y;
}

ptx_reg_t s2f(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  ptx_reg_t y;

  if (from_width < 64) {  // 32-bit conversion
    y = sext(x, from_width, 32, 0, rounding_mode, saturation_mode);

    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        switch (rounding_mode) {
          case RZ_OPTION:
            y.f32 = cuda_math::__int2float_rz(y.s32);
            break;
          case RN_OPTION:
            y.f32 = cuda_math::__int2float_rn(y.s32);
            break;
          case RM_OPTION:
            y.f32 = cuda_math::__int2float_rd(y.s32);
            break;
          case RP_OPTION:
            y.f32 = cuda_math::__int2float_ru(y.s32);
            break;
          default:
            break;
        }
        break;
      case 64:
        y.f64 = y.s32;
        break;  // no rounding needed
      default:
        assert(0);
        break;
    }
  } else {
    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        switch (rounding_mode) {
          case RZ_OPTION:
            y.f32 = cuda_math::__ll2float_rz(x.s64);
            break;
          case RN_OPTION:
            y.f32 = cuda_math::__ll2float_rn(x.s64);
            break;
          case RM_OPTION:
            y.f32 = cuda_math::__ll2float_rd(x.s64);
            break;
          case RP_OPTION:
            y.f32 = cuda_math::__ll2float_ru(x.s64);
            break;
          default:
            break;
        }
        break;
      case 64:
        y.f64 = (double)x.s64;
        break;  // no internal implementation found
      default:
        assert(0);
        break;
    }
  }

  // saturating an integer to 1 or 0?
  return y;
}

ptx_reg_t u2f(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  ptx_reg_t y;

  if (from_width < 64) {  // 32-bit conversion
    y = zext(x, from_width, 32, 0, rounding_mode, saturation_mode);

    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        switch (rounding_mode) {
          case RZ_OPTION:
            y.f32 = cuda_math::__uint2float_rz(y.u32);
            break;
          case RN_OPTION:
            y.f32 = cuda_math::__uint2float_rn(y.u32);
            break;
          case RM_OPTION:
            y.f32 = cuda_math::__uint2float_rd(y.u32);
            break;
          case RP_OPTION:
            y.f32 = cuda_math::__uint2float_ru(y.u32);
            break;
          default:
            break;
        }
        break;
      case 64:
        y.f64 = y.u32;
        break;  // no rounding needed
      default:
        assert(0);
        break;
    }
  } else {
    switch (to_width) {
      case 16:
        assert(0);
        break;
      case 32:
        switch (rounding_mode) {
          case RZ_OPTION:
            y.f32 = cuda_math::__ull2float_rz(x.u64);
            break;
          case RN_OPTION:
            y.f32 = cuda_math::__ull2float_rn(x.u64);
            break;
          case RM_OPTION:
            y.f32 = cuda_math::__ull2float_rd(x.u64);
            break;
          case RP_OPTION:
            y.f32 = cuda_math::__ull2float_ru(x.u64);
            break;
          default:
            break;
        }
        break;
      case 64:
        y.f64 = (double)x.u64;
        break;  // no internal implementation found
      default:
        assert(0);
        break;
    }
  }

  // saturating an integer to 1 or 0?
  return y;
}

ptx_reg_t f2f(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  ptx_reg_t y;
  if (from_width == 16) {
    half_float::detail::uint16 val = x.u16;
    y.f32 = half_float::detail::half2float<float>(val);
  } else {
    switch (rounding_mode) {
      case RZI_OPTION:
        y.f32 = truncf(x.f32);
        break;
      case RNI_OPTION:
#if CUDART_VERSION >= 3000
        y.f32 = nearbyintf(x.f32);
#else
        y.f32 = cuda_math::__internal_nearbyintf(x.f32);
#endif
        break;
      case RMI_OPTION:
        if ((x.u32 & 0x7f800000) == 0) {
          y.u32 = x.u32 & 0x80000000;  // round denorm. FP to 0, keeping sign
        } else {
          y.f32 = floorf(x.f32);
        }
        break;
      case RPI_OPTION:
        if ((x.u32 & 0x7f800000) == 0) {
          y.u32 = x.u32 & 0x80000000;  // round denorm. FP to 0, keeping sign
        } else {
          y.f32 = ceilf(x.f32);
        }
        break;
      default:
        if ((x.u32 & 0x7f800000) == 0) {
          y.u32 = x.u32 & 0x80000000;  // round denorm. FP to 0, keeping sign
        } else {
          y.f32 = x.f32;
        }
        break;
    }
#if CUDART_VERSION >= 3000
    if (isnanf(y.f32))
#else
    if (cuda_math::__cuda___isnanf(y.f32))
#endif
    {
      y.u32 = 0x7fffffff;
    } else if (saturation_mode) {
      y.f32 = cuda_math::__saturatef(y.f32);
    }
  }

  return y;
}

ptx_reg_t d2d(ptx_reg_t x, unsigned from_width, unsigned to_width, int to_sign,
              int rounding_mode, int saturation_mode) {
  ptx_reg_t y;
  switch (rounding_mode) {
    case RZI_OPTION:
      y.f64 = trunc(x.f64);
      break;
    case RNI_OPTION:
#if CUDART_VERSION >= 3000
      y.f64 = nearbyint(x.f64);
#else
      y.f64 = cuda_math::__internal_nearbyintf(x.f64);
#endif
      break;
    case RMI_OPTION:
      y.f64 = floor(x.f64);
      break;
    case RPI_OPTION:
      y.f64 = ceil(x.f64);
      break;
    default:
      y.f64 = x.f64;
      break;
  }
  if (std::isnan(y.f64)) {
    y.u64 = 0xfff8000000000000ull;
  } else if (saturation_mode) {
    y.f64 = cuda_math::__saturatef(y.f64);
  }
  return y;
}

ptx_reg_t (*g_cvt_fn[11][11])(ptx_reg_t x, unsigned from_width,
                              unsigned to_width, int to_sign, int rounding_mode,
                              int saturation_mode) = {
    {NULL, sext, sext, sext, NULL, sext, sext, sext, s2f, s2f, s2f},
    {chop, NULL, sext, sext, chop, NULL, sext, sext, s2f, s2f, s2f},
    {chop, sexd, NULL, sext, chop, chop, NULL, sext, s2f, s2f, s2f},
    {chop, chop, chop, NULL, chop, chop, chop, NULL, s2f, s2f, s2f},
    {NULL, zext, zext, zext, NULL, zext, zext, zext, u2f, u2f, u2f},
    {chop, NULL, zext, zext, chop, NULL, zext, zext, u2f, u2f, u2f},
    {chop, chop, NULL, zext, chop, chop, NULL, zext, u2f, u2f, u2f},
    {chop, chop, chop, NULL, chop, chop, chop, NULL, u2f, u2f, u2f},
    {f2x, f2x, f2x, f2x, f2x, f2x, f2x, f2x, NULL, f2f, f2x},
    {f2x, f2x, f2x, f2x, f2x, f2x, f2x, f2x, f2x, f2f, f2x},
    {d2x, d2x, d2x, d2x, d2x, d2x, d2x, d2x, d2x, d2x, d2d}};

void ptx_round(ptx_reg_t &data, int rounding_mode, int type) {
  if (rounding_mode == RN_OPTION) {
    return;
  }
  switch (rounding_mode) {
    case RZI_OPTION:
      switch (type) {
        case S8_TYPE:
        case S16_TYPE:
        case S32_TYPE:
        case S64_TYPE:
        case U8_TYPE:
        case U16_TYPE:
        case U32_TYPE:
        case U64_TYPE:
          printf("Trying to round an integer??\n");
          assert(0);
          break;
        case F16_TYPE:
          data.f16 = truncf(data.f16);
          break;  // assert(0); break;
        case F32_TYPE:
          data.f32 = truncf(data.f32);
          break;
        case F64_TYPE:
        case FF64_TYPE:
          if (data.f64 < 0)
            data.f64 = ceil(data.f64);  // negative
          else
            data.f64 = floor(data.f64);  // positive
          break;
        default:
          assert(0);
          break;
      }
      break;
    case RNI_OPTION:
      switch (type) {
        case S8_TYPE:
        case S16_TYPE:
        case S32_TYPE:
        case S64_TYPE:
        case U8_TYPE:
        case U16_TYPE:
        case U32_TYPE:
        case U64_TYPE:
          printf("Trying to round an integer??\n");
          assert(0);
          break;
        case F16_TYPE:  // assert(0); break;
#if CUDART_VERSION >= 3000
          data.f16 = nearbyintf(data.f16);
#else
          data.f16 = cuda_math::__cuda_nearbyintf(data.f16);
#endif
          break;
        case F32_TYPE:
#if CUDART_VERSION >= 3000
          data.f32 = nearbyintf(data.f32);
#else
          data.f32 = cuda_math::__cuda_nearbyintf(data.f32);
#endif
          break;
        case F64_TYPE:
        case FF64_TYPE:
          data.f64 = round(data.f64);
          break;
        default:
          assert(0);
          break;
      }
      break;
    case RMI_OPTION:
      switch (type) {
        case S8_TYPE:
        case S16_TYPE:
        case S32_TYPE:
        case S64_TYPE:
        case U8_TYPE:
        case U16_TYPE:
        case U32_TYPE:
        case U64_TYPE:
          printf("Trying to round an integer??\n");
          assert(0);
          break;
        case F16_TYPE:
          data.f16 = floorf(data.f16);
          break;  // assert(0); break;
        case F32_TYPE:
          data.f32 = floorf(data.f32);
          break;
        case F64_TYPE:
        case FF64_TYPE:
          data.f64 = floor(data.f64);
          break;
        default:
          assert(0);
          break;
      }
      break;
    case RPI_OPTION:
      switch (type) {
        case S8_TYPE:
        case S16_TYPE:
        case S32_TYPE:
        case S64_TYPE:
        case U8_TYPE:
        case U16_TYPE:
        case U32_TYPE:
        case U64_TYPE:
          printf("Trying to round an integer??\n");
          assert(0);
          break;
        case F16_TYPE:
          data.f16 = ceilf(data.f16);
          break;  // assert(0); break;
        case F32_TYPE:
          data.f32 = ceilf(data.f32);
          break;
        case F64_TYPE:
        case FF64_TYPE:
          data.f64 = ceil(data.f64);
          break;
        default:
          assert(0);
          break;
      }
      break;
    default:
      break;
  }

  if (type == F32_TYPE) {
#if CUDART_VERSION >= 3000
    if (isnanf(data.f32))
#else
    if (cuda_math::__cuda___isnanf(data.f32))
#endif
    {
      data.u32 = 0x7fffffff;
    }
  }
  if ((type == F64_TYPE) || (type == FF64_TYPE)) {
    if (std::isnan(data.f64)) {
      data.u64 = 0xfff8000000000000ull;
    }
  }
}

void ptx_saturate(ptx_reg_t &data, int saturation_mode, int type) {
  if (!saturation_mode) {
    return;
  }
  switch (type) {
    case S8_TYPE:
    case S16_TYPE:
    case S32_TYPE:
    case S64_TYPE:
    case U8_TYPE:
    case U16_TYPE:
    case U32_TYPE:
    case U64_TYPE:
      printf("Trying to clamp an integer to 1??\n");
      assert(0);
      break;
    case F16_TYPE:                           // assert(0); break;
      if (data.f16 > 1.0f) data.f16 = 1.0f;  // negative
      if (data.f16 < 0.0f) data.f16 = 0.0f;  // positive
      break;
    case F32_TYPE:
      if (data.f32 > 1.0f) data.f32 = 1.0f;  // negative
      if (data.f32 < 0.0f) data.f32 = 0.0f;  // positive
      break;
    case F64_TYPE:
    case FF64_TYPE:
      if (data.f64 > 1.0f) data.f64 = 1.0f;  // negative
      if (data.f64 < 0.0f) data.f64 = 0.0f;  // positive
      break;
    default:
      assert(0);
      break;
  }
}

// ---------------------------------------------------------------------------
// Packed narrow-float cvt (Blackwell): f16x2/bf16x2, e4m3/e5m2/e2m1/e2m3/
// e3m2 in x2 and x4 packings, ue8m0x2 block scales, .scaled::n2::ue8m0
// up-conversion, and .rs stochastic rounding with an rbits operand.
//
// Lane order follows PTX: the first source operand (a) occupies the most
// significant lane, then b, e, f.  rbits slicing follows the PTX ISA
// figures: f16x2 uses 13 bits per lane (a from rbits[28:16], b from
// rbits[12:0]); bf16x2 uses 16 bits per lane (a upper, b lower); the
// x4 fp8/fp6 forms share one 16-bit half between a/b (upper) and e/f
// (lower); e2m1x4 uses one byte per lane (a=rbits[31:24], b=[23:16],
// e=[15:8], f=[7:0]).  Stochastic rounding adds the random bits to the
// discarded significand field: the result rounds away from zero iff
// frac + rbits / 2^rbits_width >= 1, where frac is the exact position of
// the input between its two neighbouring destination values.
// ---------------------------------------------------------------------------
namespace {

struct narrow_fmt_t {
  int exp_bits;
  int mant_bits;
  int bias;
  bool has_inf;
  int nan_code;   // magnitude code for NaN, or -1 if the format has none
  bool unsigned_only;
};

bool narrow_fmt_for_lane(unsigned packed_type, narrow_fmt_t *fmt,
                         int *lanes, int *lane_bits) {
  switch (packed_type) {
    case F16X2_TYPE: *fmt = {5, 10, 15, true, 0x7e00, false}; *lanes = 2; *lane_bits = 16; return true;
    case BF16X2_TYPE: *fmt = {8, 7, 127, true, 0x7fc0, false}; *lanes = 2; *lane_bits = 16; return true;
    case E4M3X2_TYPE: case E4M3X4_TYPE:
      *fmt = {4, 3, 7, false, 0x7f, false}; *lane_bits = 8;
      *lanes = packed_type == E4M3X2_TYPE ? 2 : 4; return true;
    case E5M2X2_TYPE: case E5M2X4_TYPE:
      *fmt = {5, 2, 15, true, 0x7f, false}; *lane_bits = 8;
      *lanes = packed_type == E5M2X2_TYPE ? 2 : 4; return true;
    case E2M1X2_TYPE: case E2M1X4_TYPE:
      *fmt = {2, 1, 1, false, -1, false}; *lane_bits = 4;
      *lanes = packed_type == E2M1X2_TYPE ? 2 : 4; return true;
    case E2M3X2_TYPE: case E2M3X4_TYPE:
      *fmt = {2, 3, 1, false, -1, false}; *lane_bits = 6;
      *lanes = packed_type == E2M3X2_TYPE ? 2 : 4; return true;
    case E3M2X2_TYPE: case E3M2X4_TYPE:
      *fmt = {3, 2, 3, false, -1, false}; *lane_bits = 6;
      *lanes = packed_type == E3M2X2_TYPE ? 2 : 4; return true;
    case UE8M0X2_TYPE:
      *fmt = {8, 0, 127, false, 0xff, true}; *lanes = 2; *lane_bits = 8;
      return true;
    default: return false;
  }
}

uint32_t narrow_max_code(const narrow_fmt_t &fmt) {
  uint32_t all = (1u << (fmt.exp_bits + fmt.mant_bits)) - 1;
  if (fmt.has_inf) return all - (1u << fmt.mant_bits);  // largest finite
  if (fmt.nan_code >= 0) return static_cast<uint32_t>(fmt.nan_code) - 1;
  return all;
}

// Magnitude decode (code without sign bit).
double narrow_decode_mag(const narrow_fmt_t &fmt, uint32_t code) {
  if (fmt.unsigned_only) {
    if (code == 0xff) return NAN;
    return std::ldexp(1.0, static_cast<int>(code) - fmt.bias);
  }
  uint32_t exp_field = code >> fmt.mant_bits;
  uint32_t mant = code & ((1u << fmt.mant_bits) - 1);
  uint32_t exp_max = (1u << fmt.exp_bits) - 1;
  if (exp_field == exp_max) {
    if (fmt.has_inf) return mant == 0 ? INFINITY : NAN;
    if (fmt.nan_code >= 0 && code == static_cast<uint32_t>(fmt.nan_code))
      return NAN;
  }
  if (exp_field == 0)
    return std::ldexp(static_cast<double>(mant) / (1u << fmt.mant_bits),
                      1 - fmt.bias);
  return std::ldexp(1.0 + static_cast<double>(mant) / (1u << fmt.mant_bits),
                    static_cast<int>(exp_field) - fmt.bias);
}

double narrow_decode(const narrow_fmt_t &fmt, uint32_t code, int lane_bits) {
  if (fmt.unsigned_only) return narrow_decode_mag(fmt, code);
  uint32_t sign_bit = 1u << (lane_bits - 1);
  double mag = narrow_decode_mag(fmt, code & (sign_bit - 1));
  return (code & sign_bit) ? -mag : mag;
}

uint32_t narrow_encode(const narrow_fmt_t &fmt, int lane_bits, double value,
                       unsigned rounding_mode, uint32_t rbits,
                       int rbits_width, bool relu, bool satfinite) {
  const uint32_t sign_bit = fmt.unsigned_only ? 0 : (1u << (lane_bits - 1));
  const uint32_t max_code = narrow_max_code(fmt);
  if (std::isnan(value)) {
    // .satfinite: fp4/fp6 destinations yield +MAX_NORM, the rest NaN.
    if (fmt.nan_code < 0) return max_code;
    return static_cast<uint32_t>(fmt.nan_code);
  }
  if (relu && value < 0) return 0;
  if (fmt.unsigned_only && value < 0) value = 0;
  uint32_t sign = (value < 0 || (value == 0 && std::signbit(value)))
                      ? sign_bit : 0;
  double a = std::fabs(value);
  if (a == 0) return sign;
  double max_norm = narrow_decode_mag(fmt, max_code);
  if (a > max_norm) {
    if (satfinite || fmt.nan_code < 0) return sign | max_code;
    if (fmt.has_inf) {
      bool to_inf = rounding_mode == RN_OPTION ||
                    rounding_mode == RS_OPTION ||
                    (rounding_mode == RP_OPTION && !sign) ||
                    (rounding_mode == RM_OPTION && sign);
      if (!to_inf) return sign | max_code;
      return sign | ((1u << (fmt.exp_bits + fmt.mant_bits)) - 1 -
                     ((1u << fmt.mant_bits) - 1));
    }
    return sign | static_cast<uint32_t>(fmt.nan_code);  // e4m3 overflow
  }
  // Largest magnitude code whose value does not exceed a (codes are
  // monotonic in value for sign-magnitude formats).
  uint32_t lo = 0, hi = max_code;
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo + 1) / 2;
    if (narrow_decode_mag(fmt, mid) <= a) lo = mid; else hi = mid - 1;
  }
  double lo_val = narrow_decode_mag(fmt, lo);
  if (lo_val == a || lo == max_code) return sign | lo;
  double hi_val = narrow_decode_mag(fmt, lo + 1);
  double frac = (a - lo_val) / (hi_val - lo_val);
  bool round_up = false;
  switch (rounding_mode) {
    case RZ_OPTION: round_up = false; break;
    case RP_OPTION: round_up = !sign; break;
    case RM_OPTION: round_up = sign != 0; break;
    case RS_OPTION:
      round_up = frac + static_cast<double>(rbits) /
                            static_cast<double>(1u << rbits_width) >= 1.0;
      break;
    case RN_OPTION:
    default:
      round_up = frac > 0.5 || (frac == 0.5 && (lo & 1u));
      break;
  }
  return sign | (lo + (round_up ? 1 : 0));
}

bool is_packed_narrow_type(unsigned type) {
  narrow_fmt_t fmt; int lanes, lane_bits;
  return narrow_fmt_for_lane(type, &fmt, &lanes, &lane_bits);
}

uint32_t lane_rbits(unsigned to_type, int lane_index, int lanes,
                    uint32_t rbits, int *width) {
  // lane_index 0 is the first source operand (most significant lane).
  if (to_type == F16X2_TYPE) {
    *width = 13;
    return lane_index == 0 ? ((rbits >> 16) & 0x1fff) : (rbits & 0x1fff);
  }
  if (to_type == BF16X2_TYPE) {
    *width = 16;
    return lane_index == 0 ? (rbits >> 16) : (rbits & 0xffff);
  }
  if (to_type == E2M1X4_TYPE) {
    *width = 8;
    return (rbits >> (24 - 8 * lane_index)) & 0xff;
  }
  // x4 fp8/fp6: a/b share the upper half, e/f share the lower half.
  *width = 16;
  (void)lanes;
  return lane_index < 2 ? (rbits >> 16) : (rbits & 0xffff);
}

bool cvt_packed_narrow_impl(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  const unsigned to_type = pI->get_type();
  const unsigned from_type = pI->get_type2();
  if (!is_packed_narrow_type(to_type) && !is_packed_narrow_type(from_type))
    return false;

  bool relu = false, satfinite = false, scaled = false;
  for (int op : pI->get_options()) {
    relu |= op == RELU_OPTION;
    satfinite |= op == SATFINITE_OPTION;
    scaled |= op == SCALED_N2_UE8M0_OPTION;
  }
  const unsigned rounding = pI->rounding_mode();
  const operand_info &dst = pI->dst();
  const std::vector<operand_info> &ops = pI->get_operands();
  ptx_reg_t result;
  result.u64 = 0;

  narrow_fmt_t to_fmt, from_fmt;
  int to_lanes = 0, to_lane_bits = 0, from_lanes = 0, from_lane_bits = 0;
  const bool to_packed =
      narrow_fmt_for_lane(to_type, &to_fmt, &to_lanes, &to_lane_bits);
  const bool from_packed =
      narrow_fmt_for_lane(from_type, &from_fmt, &from_lanes, &from_lane_bits);

  if (to_packed && from_type == F32_TYPE) {
    // Sources: two scalar f32 operands, or one {a, b, e, f} vector for x4.
    double src[4] = {0, 0, 0, 0};
    uint32_t rbits = 0;
    if (ops.size() >= 2 && ops[1].is_vector()) {
      assert(static_cast<int>(ops[1].get_vect_nelem()) == to_lanes &&
             "packed cvt vector source lane count mismatch");
      for (int i = 0; i < to_lanes; ++i) {
        const symbol *sym = ops[1].vec_symbol(i);
        src[i] = sym ? thread->get_reg(sym).f32 : 0.0f;
      }
      if (rounding == RS_OPTION) {
        assert(ops.size() >= 3 && "cvt.rs requires an rbits operand");
        rbits = thread->get_operand_value(ops[2], dst, U32_TYPE, thread, 1).u32;
      }
    } else {
      assert(to_lanes == 2 && ops.size() >= 3 &&
             "packed x2 cvt requires two f32 sources");
      src[0] = thread->get_operand_value(ops[1], dst, F32_TYPE, thread, 1).f32;
      src[1] = thread->get_operand_value(ops[2], dst, F32_TYPE, thread, 1).f32;
      if (rounding == RS_OPTION) {
        assert(ops.size() >= 4 && "cvt.rs requires an rbits operand");
        rbits = thread->get_operand_value(ops[3], dst, U32_TYPE, thread, 1).u32;
      }
    }
    // fp6 lanes sit in 8-bit slots with the top two bits zero.
    const int slot_bits = to_lane_bits == 6 ? 8 : to_lane_bits;
    uint32_t packed = 0;
    for (int i = 0; i < to_lanes; ++i) {
      int width = 0;
      uint32_t rb = lane_rbits(to_type, i, to_lanes, rbits, &width);
      uint32_t code = narrow_encode(to_fmt, to_lane_bits, src[i], rounding,
                                    rb, width, relu, satfinite);
      packed |= code << (slot_bits * (to_lanes - 1 - i));
    }
    result.u32 = packed;
    thread->set_operand_value(dst, result, to_type, thread, pI);
    return true;
  }

  if (to_packed && from_packed) {
    // x2 <-> f16x2/bf16x2/ue8m0x2 lane-wise conversion.  The optional
    // .scaled::n2::ue8m0 scale-factor operand holds two ue8m0 scales,
    // upper byte for the upper lane.
    assert(to_lanes == 2 && from_lanes == 2 &&
           "only x2 packed-to-packed cvt is supported");
    uint32_t src = thread->get_operand_value(ops[1], dst, U32_TYPE, thread, 1).u32;
    uint32_t scale = 0x7f7f;
    if (scaled && ops.size() >= 3)
      scale = thread->get_operand_value(ops[2], dst, U32_TYPE, thread, 1).u32;
    const int from_slot = from_lane_bits == 6 ? 8 : from_lane_bits;
    const int to_slot = to_lane_bits == 6 ? 8 : to_lane_bits;
    uint32_t packed = 0;
    for (int i = 0; i < 2; ++i) {
      uint32_t code = (src >> (from_slot * (1 - i))) &
                      ((1u << from_lane_bits) - 1);
      double value = narrow_decode(from_fmt, code, from_lane_bits);
      if (scaled && to_type == BF16X2_TYPE) {
        uint32_t s = (scale >> (8 * (1 - i))) & 0xff;
        value *= s == 0xff ? NAN : std::ldexp(1.0, static_cast<int>(s) - 127);
      }
      uint32_t out = narrow_encode(to_fmt, to_lane_bits, value, rounding, 0,
                                   0, relu, satfinite);
      packed |= out << (to_slot * (1 - i));
    }
    result.u32 = packed;
    thread->set_operand_value(dst, result, to_type, thread, pI);
    return true;
  }

  printf("GPGPU-Sim PTX: ERROR ** unsupported packed cvt conversion: %s\n",
         pI->to_string().c_str());
  abort();
}


// cvt with .s2f6x2: each lane is an 8-bit two's-complement fixed-point
// value xx.xxxxxx, i.e. s8 * 2^-6, range [-2, 127/64], with no inf/NaN
// encoding.  Forms (PTX ISA 9.5):
//   cvt.{rn,rz}.satfinite{.relu}{.scaled::n2::ue8m0}.s2f6x2.f32 d,a,b{,s}
//   cvt.{rn,rz}.satfinite{.relu}{.scaled::n2::ue8m0}.s2f6x2.bf16x2 d,a{,s}
//   cvt.rn{.satfinite}{.relu}{.scaled::n2::ue8m0}.bf16x2.s2f6x2 d,a{,s}
// The first source occupies the upper lane, as for f16x2/bf16x2.
// .scaled::n2::ue8m0 divides by the per-lane ue8m0 scale when
// converting to s2f6x2 and multiplies when converting from it.
// .satfinite is mandatory towards s2f6x2: overflow clamps and NaN
// yields +MAX_NORM (127/64).
bool cvt_s2f6x2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const unsigned to_type = pI->get_type();
  const unsigned from_type = pI->get_type2();
  if (to_type != S2F6X2_TYPE && from_type != S2F6X2_TYPE) return false;
  bool relu = false, satfinite = false, scaled = false;
  for (int op : pI->get_options()) {
    relu |= op == RELU_OPTION;
    satfinite |= op == SATFINITE_OPTION;
    scaled |= op == SCALED_N2_UE8M0_OPTION;
  }
  const unsigned rounding = pI->rounding_mode();
  const operand_info &dst = pI->dst();
  const std::vector<operand_info> &ops = pI->get_operands();
  auto fail = [&](const char *what) {
    printf("GPGPU-Sim PTX: ERROR ** unsupported %s: %s\n", what,
           pI->to_string().c_str());
    abort();
  };
  auto scale_for = [&](int lane, size_t operand_index) {
    if (!scaled) return 1.0;
    if (ops.size() <= operand_index) fail("scaled s2f6x2 cvt scale operand");
    uint32_t scale =
        thread->get_operand_value(ops[operand_index], dst, U32_TYPE, thread, 1)
            .u32;
    uint32_t code = (scale >> (8 * (1 - lane))) & 0xff;
    return code == 0xff ? NAN
                        : std::ldexp(1.0, static_cast<int>(code) - 127);
  };
  auto encode_lane = [&](double value) -> uint32_t {
    if (std::isnan(value)) return 127;  // +MAX_NORM under .satfinite
    if (relu && value < 0) value = 0;
    double scaled_value = value * 64.0;
    double rounded = rounding == RZ_OPTION
                         ? std::trunc(scaled_value)
                         : std::nearbyint(scaled_value);  // rn: ties to even
    if (rounded > 127) rounded = 127;
    if (rounded < -128) rounded = -128;
    return static_cast<uint32_t>(static_cast<int>(rounded)) & 0xff;
  };

  ptx_reg_t result;
  result.u64 = 0;
  if (to_type == S2F6X2_TYPE) {
    if (!satfinite) fail("s2f6x2 cvt without .satfinite");
    if (rounding != RN_OPTION && rounding != RZ_OPTION)
      fail("s2f6x2 cvt rounding (only .rn/.rz)");
    double src[2];
    size_t scale_index;
    if (from_type == F32_TYPE) {
      if (ops.size() < 3) fail("s2f6x2.f32 cvt operand count");
      src[0] = thread->get_operand_value(ops[1], dst, F32_TYPE, thread, 1).f32;
      src[1] = thread->get_operand_value(ops[2], dst, F32_TYPE, thread, 1).f32;
      scale_index = 3;
    } else if (from_type == BF16X2_TYPE) {
      uint32_t packed =
          thread->get_operand_value(ops[1], dst, U32_TYPE, thread, 1).u32;
      src[0] = f32_from_bits((packed >> 16) << 16);
      src[1] = f32_from_bits((packed & 0xffff) << 16);
      scale_index = 2;
    } else {
      fail("s2f6x2 cvt source (only .f32/.bf16x2)");
      return true;
    }
    uint32_t packed = 0;
    for (int lane = 0; lane < 2; lane++) {
      double value = src[lane] / scale_for(lane, scale_index);
      packed |= encode_lane(value) << (8 * (1 - lane));
    }
    result.u32 = packed;
    thread->set_operand_value(dst, result, to_type, thread, pI);
    return true;
  }
  // bf16x2.s2f6x2
  if (to_type != BF16X2_TYPE) fail("s2f6x2 cvt destination (only .bf16x2)");
  if (rounding != RN_OPTION) fail("bf16x2.s2f6x2 cvt rounding (only .rn)");
  uint32_t packed =
      thread->get_operand_value(ops[1], dst, U32_TYPE, thread, 1).u32;
  uint32_t out = 0;
  for (int lane = 0; lane < 2; lane++) {
    int code = static_cast<int>((packed >> (8 * (1 - lane))) & 0xff);
    if (code & 0x80) code -= 0x100;
    double value = code / 64.0 * scale_for(lane, 2);
    if (relu && value < 0) value = 0;
    uint16_t bf16 = static_cast<uint16_t>(
        narrow_encode({8, 7, 127, true, 0x7fc0, false}, 16, value,
                      RN_OPTION, 0, 0, false, satfinite));
    out |= static_cast<uint32_t>(bf16) << (16 * (1 - lane));
  }
  result.u32 = out;
  thread->set_operand_value(dst, result, to_type, thread, pI);
  return true;
}

}  // namespace

void cvt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  unsigned to_type = pI->get_type();
  unsigned from_type = pI->get_type2();
  unsigned rounding_mode = pI->rounding_mode();
  unsigned saturation_mode = pI->saturation_mode();

  // cvt.rna{.satfinite}.tf32.f32: round to nearest, ties away from
  // zero, keeping the top 10 mantissa bits.  A discarded field of
  // exactly half an ulp (0x1000) rounds the magnitude up, unlike .rn.
  if (rounding_mode == RNA_OPTION) {
    ptx_reg_t src = thread->get_operand_value(src1, dst, F32_TYPE, thread, 1);
    const uint32_t bits = src.u32;
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t magnitude = bits & 0x7fffffffu;
    const bool satfinite = ptx_has_option(pI, SATFINITE_OPTION);
    uint32_t result;
    if (magnitude > 0x7f800000u) {
      result = 0x7fc00000u;  // NaN stays a quiet NaN
    } else if (magnitude == 0x7f800000u) {
      result = satfinite ? (sign | 0x7f7fe000u) : bits;  // inf / max finite
    } else {
      uint32_t kept = magnitude >> 13;
      if ((magnitude & 0x1fffu) >= 0x1000u) kept += 1;
      result = sign | (kept << 13);
      if ((result & 0x7fffffffu) >= 0x7f800000u && satfinite)
        result = sign | 0x7f7fe000u;
    }
    ptx_reg_t data;
    data.u64 = result;
    thread->set_operand_value(dst, data, TF32_TYPE, thread, pI);
    return;
  }

  // Packed narrow-float cvt (x2/x4, .rs, .scaled::n2::ue8m0,
  // .relu/.satfinite): subsumes the former x2-only e4m3/e5m2/e2m1 path.
  if (cvt_s2f6x2_impl(pI, thread)) return;
  if (cvt_packed_narrow_impl(pI, thread)) return;


  int to_sign, from_sign;
  size_t from_width, to_width;
  unsigned src_fmt =
      type_info_key::type_decode(from_type, from_width, from_sign);
  unsigned dst_fmt = type_info_key::type_decode(to_type, to_width, to_sign);

  // Special handling for cvt.f16x2.f32: convert two f32 sources to one f16x2 destination
  if (to_type == F16X2_TYPE && from_type == F32_TYPE) {

    // Get both source operands
    assert(pI->get_num_operands() >= 3 &&
          "cvt.rn.f16x2.f32 requires 3 operands (dst, src1, src2).");
    const std::vector<operand_info> &operands = pI->get_operands();
    const operand_info &src2 = operands[2];  // dst=0, src1=1, src2=2
    ptx_reg_t src1_data = thread->get_operand_value(src1, dst, from_type, thread, 1);
    ptx_reg_t src2_data = thread->get_operand_value(src2, dst, from_type, thread, 1);


    // Convert each f32 to f16 using the specified rounding mode
    half_float::detail::uint16 f16_low, f16_high;
    switch (rounding_mode) {
      case RZI_OPTION:
        f16_low = half_float::detail::float2half<std::round_toward_zero>(src2_data.f32);
        f16_high = half_float::detail::float2half<std::round_toward_zero>(src1_data.f32);
        break;
      case RMI_OPTION:
        f16_low = half_float::detail::float2half<std::round_toward_neg_infinity>(src2_data.f32);
        f16_high = half_float::detail::float2half<std::round_toward_neg_infinity>(src1_data.f32);
        break;
      case RPI_OPTION:
        f16_low = half_float::detail::float2half<std::round_toward_infinity>(src2_data.f32);
        f16_high = half_float::detail::float2half<std::round_toward_infinity>(src1_data.f32);
        break;
      case RNI_OPTION:
      case RN_OPTION:
      default:
        f16_low = half_float::detail::float2half<std::round_to_nearest>(src2_data.f32);
        f16_high = half_float::detail::float2half<std::round_to_nearest>(src1_data.f32);
        break;
    }

    // Pack two f16 values into one 32-bit register
    // Low 16 bits: second f16 (from src2)
    // High 16 bits: first f16 (from src1)
    ptx_reg_t result;
    result.u32 = (static_cast<uint32_t>(f16_high) << 16) | static_cast<uint32_t>(f16_low);

    thread->set_operand_value(dst, result, to_type, thread, pI);
    return;
  }

  // Abort for other unimplemented conversions involving F16X2_TYPE
  if (to_type == F16X2_TYPE || from_type == F16X2_TYPE) {
    printf("GPGPU-Sim PTX: ERROR ** Unsupported cvt conversion involving f16x2\n");
    printf("  Instruction: %s\n", pI->to_string().c_str());
    printf("  From type: %s, To type: %s\n",
           decode_token(from_type), decode_token(to_type));
    printf("  Only cvt.f16x2.f32 is currently supported\n");
    abort();
  }

  ptx_reg_t data = thread->get_operand_value(src1, dst, from_type, thread, 1);

  if (pI->is_neg()) {
    switch (from_type) {
      // Default to f32 for now, need to add support for others
      case S8_TYPE:
      case U8_TYPE:
      case B8_TYPE:
        data.s8 = -data.s8;
        break;
      case S16_TYPE:
      case U16_TYPE:
      case B16_TYPE:
        data.s16 = -data.s16;
        break;
      case S32_TYPE:
      case U32_TYPE:
      case B32_TYPE:
        data.s32 = -data.s32;
        break;
      case S64_TYPE:
      case U64_TYPE:
      case B64_TYPE:
        data.s64 = -data.s64;
        break;
      case F16_TYPE:
        data.f16 = -data.f16;
        break;
      case F32_TYPE:
        data.f32 = -data.f32;
        break;
      case F64_TYPE:
      case FF64_TYPE:
        data.f64 = -data.f64;
        break;
      default:
        assert(0);
    }
  }

  if (from_type == F32_TYPE) {
    bool ftz = false;
    for (int option : pI->get_options()) ftz |= option == FTZ_OPTION;
    if (ftz && (data.u32 & 0x7f800000u) == 0) {
      data.u32 &= 0x80000000u;  // flush subnormal input to signed zero
    }
  }

  if (g_cvt_fn[src_fmt][dst_fmt] != NULL) {
    ptx_reg_t result = g_cvt_fn[src_fmt][dst_fmt](
        data, from_width, to_width, to_sign, rounding_mode, saturation_mode);
    data = result;
  }

  if (to_sign == 1) sign_extend(data, to_width, dst);
  thread->set_operand_value(dst, data, to_type, thread, pI);
}

void cvta_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  memory_space_t space = pI->get_space();
  bool to_non_generic = pI->is_to();

  unsigned i_type = pI->get_type();
  ptx_reg_t from_addr = thread->get_operand_value(src1, dst, i_type, thread, 1);
  addr_t from_addr_hw = (addr_t)from_addr.u64;
  addr_t to_addr_hw = 0;
  unsigned smid = thread->get_hw_sid();
  unsigned hwtid = thread->get_hw_tid();

  if (to_non_generic) {
    switch (space.get_type()) {
      case shared_space: {
        unsigned owner_smid = 0;
        addr_t offset = 0;
        if (flash_gpgpu_sim::decode_shared_generic(from_addr_hw, &owner_smid,
                                                   &offset)) {
          // PTX shared addresses are opaque values.  Keep the owner SM in the
          // high part of that value so a mapa-produced peer address survives
          // cvta.to.shared and can be decoded by ld/st.shared::cluster.
          to_addr_hw = owner_smid == smid
                           ? offset
                           : (owner_smid + 1) * SHARED_MEM_SIZE_MAX + offset;
        } else {
          to_addr_hw = generic_to_shared(smid, from_addr_hw);
        }
        break;
      }
      case local_space:
        to_addr_hw = generic_to_local(smid, hwtid, from_addr_hw);
        break;
      case global_space:
        to_addr_hw = generic_to_global(from_addr_hw);
        break;
      case param_space_unclassified:
      case param_space_kernel:
        to_addr_hw = from_addr_hw;
        break;
      default:
        abort();
    }
  } else {
    switch (space.get_type()) {
      case shared_space:
        to_addr_hw = shared_to_generic(smid, from_addr_hw);
        break;
      case local_space:
        to_addr_hw = local_to_generic(smid, hwtid, from_addr_hw) +
                     thread->get_local_mem_stack_pointer();
        break;  // add stack ptr here so that it can be passed as a pointer at
                // function call
      case global_space:
        to_addr_hw = global_to_generic(from_addr_hw);
        break;
      case param_space_unclassified:
      case param_space_kernel:
        to_addr_hw = from_addr_hw;
        break;
      default:
        abort();
    }
  }

  ptx_reg_t to_addr;
  to_addr.u64 = to_addr_hw;
  thread->set_reg(dst.get_symbol(), to_addr);
  GPPRINTF_INST_EXEC(PTX_INST_EXEC,
                      "cvta_impl: from_addr 0x%llx to_addr 0x%llx inst %s\n",
                      from_addr.u64, to_addr.u64, pI->to_string().c_str());
}

void div_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();

  ptx_reg_t src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case S8_TYPE:
      data.s8 = src1_data.s8 / src2_data.s8;
      break;
    case S16_TYPE:
      data.s16 = src1_data.s16 / src2_data.s16;
      break;
    case S32_TYPE:
      data.s32 = src1_data.s32 / src2_data.s32;
      break;
    case S64_TYPE:
      data.s64 = src1_data.s64 / src2_data.s64;
      break;
    case U8_TYPE:
      data.u8 = src1_data.u8 / src2_data.u8;
      break;
    case U16_TYPE:
      data.u16 = src1_data.u16 / src2_data.u16;
      break;
    case U32_TYPE:
      data.u32 = src1_data.u32 / src2_data.u32;
      break;
    case U64_TYPE:
      data.u64 = src1_data.u64 / src2_data.u64;
      break;
    case B8_TYPE:
      data.u8 = src1_data.u8 / src2_data.u8;
      break;
    case B16_TYPE:
      data.u16 = src1_data.u16 / src2_data.u16;
      break;
    case B32_TYPE:
      data.u32 = src1_data.u32 / src2_data.u32;
      break;
    case B64_TYPE:
      data.u64 = src1_data.u64 / src2_data.u64;
      break;
    case F16_TYPE:
      data.f16 = src1_data.f16 / src2_data.f16;
      break;  // assert(0); break;
    case F32_TYPE:
      data.f32 = src1_data.f32 / src2_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = src1_data.f64 / src2_data.f64;
      break;
    default:
      assert(0);
      break;
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
}

// createpolicy.{fractional,range,range.fabric,cvt}...b64 policy, ...;
//
// The policy is an opaque 64-bit cache-eviction hint consumed by
// .L2::cache_hint memory operations, whose eviction behavior the simulator
// does not model.  The fractional/range forms use the deterministic
// simulator-internal encoding in cache_policy_atom.h (magic, kind,
// primary/secondary eviction priorities including evict_no_allocate, the
// exact f32 fraction, or a mix of base and sizes) without claiming
// hardware bit compatibility; out-of-range fractions and sizes fail
// closed.  An absent secondary priority defaults to
// .L2::evict_unchanged, and an absent fractional operand defaults to
// 1.0.  The range.fabric pair [aLe, aOff] is mixed into the range base
// with a fabric tag so it cannot collide with a plain range base.
// .cvt passes its opaque CUDA access property through unchanged, matching
// the PTX contract that the converted policy represents the same property.
void createpolicy_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const unsigned num_operands = pI->get_num_operands();
  bool fabric = false, cvt = false;
  for (int option : pI->get_options()) {
    if (option == FABRIC_OPTION) fabric = true;
    if (option == CVT_OPTION) cvt = true;
  }

  ptx_reg_t data;
  data.u64 = 0;
  if (cvt) {
    data = thread->get_operand_value(pI->src1(), dst, B64_TYPE, thread, 1);
    thread->set_operand_value(dst, data, B64_TYPE, thread, pI);
    return;
  }

  const unsigned primary = pI->createpolicy_primary();
  const unsigned secondary =
      pI->createpolicy_secondary() == 7
          ? static_cast<unsigned>(flash_gpgpu_sim::evict_priority::unchanged)
          : pI->createpolicy_secondary();
  uint64_t bits = 0;
  bool ok = false;
  if (pI->createpolicy_kind() == 0) {
    // Optional f32 fraction in [0, 1]; default 1.0.  A decimal literal
    // is rounded to the f32 the policy encodes.
    float fraction = 1.0f;
    if (num_operands == 2) {
      const operand_info &op = pI->src1();
      if (op.is_literal()) {
        if (op.get_type() == double_op_t) {
          fraction = static_cast<float>(op.get_literal_value().f64);
        } else if (op.get_type() == float_op_t) {
          fraction = op.get_literal_value().f32;
        } else if (op.get_type() == int_t || op.get_type() == unsigned_t) {
          fraction = static_cast<float>(op.get_literal_value().s64);
        } else {
          fail_createpolicy(pI, "fraction operand is not a numeric literal");
        }
      } else {
        fraction =
            thread->get_operand_value(op, dst, F32_TYPE, thread, 1).f32;
      }
    }
    ok = flash_gpgpu_sim::encode_fractional_policy(primary, secondary,
                                                   fraction, &bits);
  } else {
    // range:      policy, [a], primary-size, total-size
    // range.fabric: policy, [aLe, aOff], primary-size, total-size
    const operand_info &base_op = pI->src1();
    uint64_t base = 0;
    if (fabric) {
      // [aLe, aOff] parses as a double operand (type 4): a fabric logical
      // endpoint id and a 64-bit offset within the fabric handle.  Neither
      // is dereferenced; both identify the primary range.
      if (base_op.get_double_operand_type() != 4) {
        fail_createpolicy(pI, "range.fabric expects [aLe, aOff]");
      }
      base = flash_gpgpu_sim::policy_mix(
                 thread->get_reg(base_op.vec_symbol(0)).u64 ^
                 0x666162726963ULL /* "fabric" tag */) ^
             thread->get_reg(base_op.vec_symbol(1)).u64;
    } else {
      // get_operand_value returns the address itself for a [reg]/[symbol]
      // operand; it does not dereference it.
      base = thread->get_operand_value(base_op, base_op, B64_TYPE, thread, 1)
                 .u64;
    }
    uint32_t sizes[2] = {0, 0};
    for (unsigned i = 0; i < 2; ++i) {
      const operand_info &op = pI->operand_lookup(2 + i);
      sizes[i] = op.is_literal()
                     ? static_cast<uint32_t>(op.get_literal_value().u64)
                     : thread->get_operand_value(op, dst, U32_TYPE, thread, 1)
                           .u32;
    }
    ok = flash_gpgpu_sim::encode_range_policy(primary, secondary, base,
                                              sizes[0], sizes[1], &bits);
  }
  if (!ok) {
    fail_createpolicy(
        pI, "arguments outside the supported subset (fraction in [0,1], "
            "or 0 < total-size and primary-size <= total-size)");
  }
  data.u64 = bits;
  thread->set_operand_value(dst, data, B64_TYPE, thread, pI);
}

// dp4a.atype.btype d, a, b, c;
// d = c + sum over the four packed bytes of a and b, each byte interpreted
// signed or unsigned according to atype/btype respectively.  The result
// wraps modulo 2^32, matching the integer arithmetic of the instruction.
void dp4a_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // dp4a.atype.btype d, a, b, c; with .atype/.btype in {.s32, .u32}.
  // Operands a and b each pack four bytes; each byte is sign-extended
  // (.s32) or zero-extended (.u32) according to its operand type, the
  // four products are summed, and the sum is accumulated into c.
  // The accumulator (and destination) is .u32 only when both operand
  // types are .u32, otherwise .s32; the 32-bit result wraps.
  const operand_info &dst = pI->dst();
  const int a_type = pI->get_type();
  const int b_type = pI->get_type2();
  assert(a_type == S32_TYPE || a_type == U32_TYPE);
  assert(b_type == S32_TYPE || b_type == U32_TYPE);
  const unsigned result_type =
      (a_type == U32_TYPE && b_type == U32_TYPE) ? U32_TYPE : S32_TYPE;

  const ptx_reg_t a =
      thread->get_operand_value(pI->src1(), dst, U32_TYPE, thread, 1);
  const ptx_reg_t b =
      thread->get_operand_value(pI->src2(), dst, U32_TYPE, thread, 1);
  const ptx_reg_t c =
      thread->get_operand_value(pI->src3(), dst, result_type, thread, 1);

  int64_t sum = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const uint32_t a_byte = (a.u32 >> (8 * i)) & 0xffu;
    const uint32_t b_byte = (b.u32 >> (8 * i)) & 0xffu;
    const int64_t a_value =
        a_type == S32_TYPE
            ? static_cast<int64_t>(static_cast<int8_t>(a_byte))
            : static_cast<int64_t>(a_byte);
    const int64_t b_value =
        b_type == S32_TYPE
            ? static_cast<int64_t>(static_cast<int8_t>(b_byte))
            : static_cast<int64_t>(b_byte);
    sum += a_value * b_value;
  }

  ptx_reg_t data;
  data.u64 = 0;
  data.u32 = static_cast<uint32_t>(static_cast<int64_t>(c.u32) + sum);
  thread->set_operand_value(dst, data, result_type, thread, pI);
}

void ex2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();

  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      data.f32 = cuda_math::__powf(2.0, src1_data.f32);
      break;
    case F16_TYPE:
    case F16X2_TYPE: {
      const bool ftz = ptx_has_option(pI, FTZ_OPTION);
      uint16_t lanes[2] = {0, 0};
      const unsigned n = (i_type == F16_TYPE) ? 1 : 2;
      for (unsigned lane = 0; lane < n; ++lane) {
        const uint16_t bits =
            static_cast<uint16_t>(src1_data.u32 >> (16 * lane));
        const float x = f16_lane_value(bits, ftz);
        lanes[lane] = f16_lane_result(cuda_math::__powf(2.0f, x), ftz, false,
                                      false, RN_OPTION);
      }
      data.u64 = 0;
      data.u32 = f16x2_pack(lanes[0], lanes[1]);
      break;
    }
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void exit_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  thread->set_done();
  thread->exitCore();
  thread->registerExit();
}

void getctarank_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // getctarank{.shared::cluster}.u32 d, a;
  // Rank, within its cluster, of the CTA that owns shared address a.
  const operand_info &dst = pI->dst();
  const operand_info &src = pI->src1();
  ptx_reg_t a = thread->get_operand_value(src, dst, U64_TYPE, thread, 1);
  addr_t addr = a.u64;
  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  unsigned rank = core ? core->get_cta_cluster_rank(thread->get_hw_ctaid()) : 0;

  unsigned owner = 0;
  addr_t offset = 0;
  bool remote = false;
  if (flash_gpgpu_sim::decode_shared_generic(addr, &owner, &offset)) {
    remote = owner != thread->get_hw_sid();
  } else if (addr >= SHARED_MEM_SIZE_MAX) {
    // mapa.shared::cluster.u32 compact owner/offset encoding.
    owner = static_cast<unsigned>(addr / SHARED_MEM_SIZE_MAX) - 1;
    remote = owner != thread->get_hw_sid();
  }
  if (remote) {
    flash_gpgpu_sim::tb_cluster_target_t target;
    if (!core || !flash_gpgpu_sim::resolve_tb_cluster_owner_sm(
                     core, thread->get_hw_ctaid(), owner, &target)) {
      flash_gpgpu_sim::abort_tb_cluster_dead_owner(
          owner, thread->get_hw_sid(), thread->get_hw_ctaid(), addr);
      if (flash_gpgpu_sim::cluster_fatal_latched()) {
        ptx_reg_t zero;
        zero.u64 = 0;
        thread->set_operand_value(dst, zero, U32_TYPE, thread, pI);
        return;
      }
    }
    rank = target.core->get_cta_cluster_rank(target.cta_slot);
  }
  ptx_reg_t result;
  result.u64 = rank;
  thread->set_operand_value(dst, result, U32_TYPE, thread, pI);
}

void mad_def(const ptx_instruction *pI, ptx_thread_info *thread,
             bool use_carry = false);

void fma_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const auto types = pI->get_scalar_type();
  const unsigned type = pI->get_type();
  if (type == F16_TYPE || type == F16X2_TYPE) {
    const bool ftz = ptx_has_option(pI, FTZ_OPTION);
    const bool relu = ptx_has_option(pI, RELU_OPTION);
    const auto a =
        thread->get_operand_value(pI->src1(), pI->dst(), type, thread, 1);
    const auto b =
        thread->get_operand_value(pI->src2(), pI->dst(), type, thread, 1);
    const auto c =
        thread->get_operand_value(pI->src3(), pI->dst(), type, thread, 1);
    uint16_t lanes[2] = {0, 0};
    const unsigned n = (type == F16_TYPE) ? 1 : 2;
    for (unsigned lane = 0; lane < n; ++lane) {
      const float x = f16_lane_value(
          static_cast<uint16_t>(a.u32 >> (16 * lane)), ftz);
      const float y = f16_lane_value(
          static_cast<uint16_t>(b.u32 >> (16 * lane)), ftz);
      const float z = f16_lane_value(
          static_cast<uint16_t>(c.u32 >> (16 * lane)), ftz);
      // The f16 product is exact in double; rounding the double FMA
      // result once to f16 matches fused semantics except for rare
      // double-rounding ties at extreme exponent separation.
      const double r = std::fma(static_cast<double>(x),
                                static_cast<double>(y),
                                static_cast<double>(z));
      lanes[lane] = f16_lane_result(static_cast<float>(r), ftz,
                                    pI->saturation_mode() != 0, relu,
                                    pI->rounding_mode());
    }
    ptx_reg_t result;
    result.u64 = 0;
    result.u32 = f16x2_pack(lanes[0], lanes[1]);
    thread->set_operand_value(pI->dst(), result, type, thread, pI);
    return;
  }
  if (types.size() == 1 && (type == F32_TYPE || type == F32X2_TYPE)) {
    bool ftz = false;
    for (int option : pI->get_options()) ftz |= option == FTZ_OPTION;
    const auto flush = [ftz](float value) {
      return ftz && std::fpclassify(value) == FP_SUBNORMAL
                 ? std::copysign(0.0f, value) : value;
    };
    const auto a = thread->get_operand_value(pI->src1(), pI->dst(), type, thread, 1);
    const auto b = thread->get_operand_value(pI->src2(), pI->dst(), type, thread, 1);
    const auto c = thread->get_operand_value(pI->src3(), pI->dst(), type, thread, 1);
    const unsigned mode = pI->rounding_mode();
    const int rounding = mode == RZ_OPTION ? FE_TOWARDZERO :
        mode == RM_OPTION ? FE_DOWNWARD : mode == RP_OPTION ? FE_UPWARD : FE_TONEAREST;
    const auto evaluate = [&](float x, float y, float z) {
      return flush(flash_gpgpu_sim::rounded_f32_fma(
          flush(x), flush(y), flush(z), rounding, pI->saturation_mode()));
    };
    ptx_reg_t result;
    if (type == F32_TYPE) {
      result.f32 = evaluate(a.f32, b.f32, c.f32);
    } else {
      result.u64 = 0;
      for (unsigned shift : {0u, 32u}) {
        ptx_reg_t x, y, z, lane;
        x.u32 = static_cast<uint32_t>(a.u64 >> shift);
        y.u32 = static_cast<uint32_t>(b.u64 >> shift);
        z.u32 = static_cast<uint32_t>(c.u64 >> shift);
        lane.f32 = evaluate(x.f32, y.f32, z.f32);
        result.u64 |= static_cast<uint64_t>(lane.u32) << shift;
      }
    }
    thread->set_operand_value(pI->dst(), result, type, thread, pI);
    return;
  }

  mad_def(pI, thread);
}

void isspacep_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a;
  bool t = false;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  memory_space_t space = pI->get_space();

  a = thread->get_reg(src1.get_symbol());
  addr_t addr = (addr_t)a.u64;
  unsigned smid = thread->get_hw_sid();
  unsigned hwtid = thread->get_hw_tid();

  switch (space.get_type()) {
    case shared_space:
      t = isspace_shared(smid, addr);
      break;
    case local_space:
      t = isspace_local(smid, hwtid, addr);
      break;
    case global_space:
      t = isspace_global(addr);
      break;
    default:
      abort();
  }

  ptx_reg_t p;
  p.pred = t ? 0 : 1;  // predicate registers store true as 0

  thread->set_reg(dst.get_symbol(), p);
}

namespace {

// A latched dead-owner access must not touch the issuer CTA's smem. The
// latch stays set for the kernel, so only this instruction uses the sink.
struct dsm_refused_mem : memory_space {
  void write(mem_addr_t, size_t, const void *, ptx_thread_info *,
             const ptx_instruction *) override {}
  void write_only(mem_addr_t, mem_addr_t, size_t, const void *) override {}
  void read(mem_addr_t, size_t length, void *data) const override {
    if (data && length) memset(data, 0, length);
  }
  void print(const char *, FILE *) const override {}
  void set_watch(addr_t, unsigned) override {}
};

memory_space *dsm_refused_space() {
  static dsm_refused_mem space;
  return &space;
}

}  // namespace

void decode_space(memory_space_t &space, ptx_thread_info *thread,
                  const operand_info &op, memory_space *&mem, addr_t &addr) {
  unsigned smid = thread->get_hw_sid();
  unsigned hwtid = thread->get_hw_tid();
  // Each decode starts local; remote generic shared sets this again below.
  thread->m_dsm_remote = false;

  if (space == param_space_unclassified) {
    // need to op to determine whether it refers to a kernel param or local
    // param
    const symbol *s = op.get_symbol();
    const type_info *t = s->type();
    type_info_key ti = t->get_key();
    if (ti.is_param_kernel())
      space = param_space_kernel;
    else if (ti.is_param_local()) {
      space = param_space_local;
    }
    // mov r1, param-label
    else if (ti.is_reg()) {
      space = param_space_kernel;
    } else {
      printf("GPGPU-Sim PTX: ERROR ** cannot resolve .param space for '%s'\n",
             s->name().c_str());
      abort();
    }
  }
  switch (space.get_type()) {
    case global_space:
      mem = thread->get_global_memory();
      break;
    case param_space_local:
    case local_space:
      mem = thread->m_local_mem;
      addr += thread->get_local_mem_stack_pointer();
      break;
    case tex_space:
      mem = thread->get_tex_memory();
      break;
    case surf_space:
      mem = thread->get_surf_memory();
      break;
    case param_space_kernel:
      mem = thread->get_param_memory();
      break;
    case shared_space: {
      // Explicit shared offsets are 32-bit. Compact cluster addresses
      // (mapa) also fit in 32 bits; bits above that are carry garbage.
      if (addr < SHARED_GENERIC_START)
        addr &= 0x00000000FFFFFFFFULL;
      const bool mapped_cluster_address = addr >= SHARED_MEM_SIZE_MAX;
      const unsigned owner_smid = mapped_cluster_address
                                      ? addr / SHARED_MEM_SIZE_MAX - 1
                                      : smid;
      const addr_t offset = addr % SHARED_MEM_SIZE_MAX;
      if (owner_smid == smid) {
        mem = thread->m_shared_mem;
        addr = offset;
        break;
      }
      auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
      flash_gpgpu_sim::tb_cluster_target_t tgt;
      if (!core || !flash_gpgpu_sim::resolve_tb_cluster_owner_sm(
                       core, thread->get_hw_ctaid(), owner_smid, &tgt)) {
        flash_gpgpu_sim::abort_tb_cluster_dead_owner(
            owner_smid, thread->get_hw_sid(), thread->get_hw_ctaid(), addr);
        if (flash_gpgpu_sim::cluster_fatal_latched()) {
          mem = dsm_refused_space();
          addr = 0;
          break;
        }
      }
      mem = tgt.smem;
      addr = offset;
      thread->m_dsm_remote = true;
      thread->m_dsm_owner_smid = owner_smid;
      thread->m_dsm_dst_cid = tgt.local_sm;
      thread->m_dsm_dst_hw_cta = tgt.cta_slot;
      thread->m_dsm_offset = offset;
      break;
    }
    case sstarr_space:
      mem = thread->m_sstarr_mem;
      break;
    case const_space:
      mem = thread->get_global_memory();
      break;
    case generic_space:
      if (thread->get_ptx_version().ver() >= 2.0) {
        // convert generic address to memory space address
        space = whichspace(addr);
        switch (space.get_type()) {
          case global_space:
            mem = thread->get_global_memory();
            addr = generic_to_global(addr);
            break;
          case local_space:
            mem = thread->m_local_mem;
            addr = generic_to_local(smid, hwtid, addr);
            break;
          case shared_space: {
            // Local or remote (DSM via mapa) shared window.
            thread->m_dsm_remote = false;
            unsigned owner_smid = smid;
            addr_t offset = 0;
            if (flash_gpgpu_sim::decode_shared_generic(addr, &owner_smid,
                                                      &offset)) {
              if (owner_smid == smid) {
                mem = thread->m_shared_mem;
                addr = offset;
              } else {
                mem = nullptr;
                auto *core =
                    dynamic_cast<shader_core_ctx *>(thread->get_core());
                flash_gpgpu_sim::tb_cluster_target_t tgt;
                if (!core ||
                    !flash_gpgpu_sim::resolve_tb_cluster_owner_sm(
                        core, thread->get_hw_ctaid(), owner_smid, &tgt)) {
                  flash_gpgpu_sim::abort_tb_cluster_dead_owner(
                      owner_smid, thread->get_hw_sid(), thread->get_hw_ctaid(),
                      addr);
                  if (flash_gpgpu_sim::cluster_fatal_latched()) {
                    mem = dsm_refused_space();
                    addr = 0;
                    break;
                  }
                }
                mem = tgt.smem;
                thread->m_dsm_remote = true;
                thread->m_dsm_owner_smid = owner_smid;
                thread->m_dsm_dst_cid = tgt.local_sm;
                thread->m_dsm_dst_hw_cta = tgt.cta_slot;
                thread->m_dsm_offset = offset;
                addr = offset;
              }
            } else {
              mem = thread->m_shared_mem;
              addr = generic_to_shared(smid, addr);
            }
            break;
          }
          default:
            abort();
        }
      } else {
        abort();
      }
      break;
    case param_space_unclassified:
    case undefined_space:
    default:
      abort();
  }
}

void ld_exec(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned type = pI->get_type();

  ptx_reg_t src1_data = thread->get_operand_value(src1, dst, type, thread, 1);
  ptx_reg_t data;
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);
  unsigned vector_spec = pI->get_vector();

  memory_space *mem = NULL;
  // CRITICAL: Use 64-bit address (u64) instead of 32-bit (u32)
  // With GLOBAL_HEAP_START=0xC00000000 and modern GPUs (e.g., RTX 5090 with
  // 170 SMs), generic addresses can exceed 32-bit range. Using u32 here would
  // truncate addresses and cause incorrect memory accesses.
  addr_t addr = src1_data.u64;

  decode_space(space, thread, src1, mem, addr);

  if (ptx_has_option(pI, MMIO_OPTION) &&
      (space != global_space || !ptx_has_option(pI, SYS_OPTION) ||
       !(ptx_has_option(pI, ACQUIRE_OPTION) ||
         ptx_has_option(pI, RELAXED_OPTION)))) {
    printf("GPGPU-Sim ERROR: ld.mmio requires "
           ".{acquire,relaxed}.sys global form (fail-closed)\n");
    fflush(stdout);
    abort();
  }

  size_t size;
  int t;
  data.u64 = 0;
  type_info_key::type_decode(type, size, t);
  unsigned nbytes = (unsigned)(size / 8);
  if (vector_spec == V2_TYPE) nbytes *= 2;
  else if (vector_spec == V3_TYPE) nbytes *= 3;
  else if (vector_spec == V4_TYPE) nbytes *= 4;
  else if (vector_spec == V8_TYPE) nbytes *= 8;
  // PTX ISA 8.8 256-bit ld (.v8.32b / .v4.64b): sm_100+ and global space only.
  if (nbytes == 32) {
    const unsigned ptx_target = thread->get_ptx_version().target();
    if (ptx_target < 100) {
      fprintf(stderr,
              "GPGPU-Sim PTX: ERROR ** 256-bit ld requires sm_100 or higher "
              "(target sm_%u, fail-closed): %s\n",
              ptx_target, pI->to_string().c_str());
      abort();
    }
    if (space != global_space) {
      fprintf(stderr,
              "GPGPU-Sim PTX: ERROR ** 256-bit ld is only legal on global "
              "state space (fail-closed): %s\n",
              pI->to_string().c_str());
      abort();
    }
  }
  if (dsm_note_fabric(thread, pI, flash_gpgpu_sim::dsm_op_kind::load, nullptr,
                      nbytes)) {
    thread->m_last_effective_address = addr;
    thread->m_last_memory_space = space;
    return;
  }
  if (thread->m_dsm_remote)
    flash_gpgpu_sim::abort_dsm_disabled("load", thread->get_hw_sid(), addr);
  if (!vector_spec) {
    mem->read(addr, size / 8, &data.s64);
    if (type == S8_TYPE || type == S16_TYPE || type == S32_TYPE)
      sign_extend(data, size, dst);
    thread->set_operand_value(dst, data, type, thread, pI);

    if (type == F32_TYPE) {
      GPPRINTF_INST_EXEC(
          PTX_INST_EXEC, "ld: space %p type %s addr %llx val %.3f inst %s\n",
          mem, decode_token(type), (unsigned long long)addr, data.f32, pI->to_string().c_str());
    } else {
      GPPRINTF_INST_EXEC(
          PTX_INST_EXEC, "ld: space %p type %s addr %llx val %llu inst %s\n",
          mem, decode_token(type), (unsigned long long)addr, data.u64, pI->to_string().c_str());
    }

  } else {
    unsigned vector_width = 0;
    if (vector_spec == V2_TYPE) vector_width = 2;
    if (vector_spec == V3_TYPE) vector_width = 3;
    if (vector_spec == V4_TYPE) vector_width = 4;
    if (vector_spec == V8_TYPE) vector_width = 8;
    assert(vector_width == dst.get_vect_nelem());

    ptx_reg_t values[8] = {};
    const size_t element_bytes = size / 8;
    for (unsigned i = 0; i < vector_width; ++i) {
      if (dst.vector_element_is_sink(i)) continue;
      mem->read(addr + i * element_bytes, element_bytes, &values[i].s64);
    }
    thread->set_vector_operand_values(dst, values, vector_width);
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = space;
}

void ld_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ld_exec(pI, thread);
}
void ldu_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ld_exec(pI, thread);
}


// multimem.ld_reduce / multimem.st / multimem.red (NVLink SHARP).
// The address must be a multicast VA (cuMemMap of a multicast handle);
// the reduction runs over every allocation bound at that offset, a store
// broadcasts to all of them, and red applies the operation in each.
// A non-multicast address degenerates to a single-location operation.
#include "vm_memory.h"
namespace {
float multimem_half_to_float(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1f;
  uint32_t frac = h & 0x3ff;
  uint32_t bits;
  if (exp == 0) {
    if (frac == 0) {
      bits = sign;
    } else {
      exp = 1;
      while (!(frac & 0x400)) { frac <<= 1; exp--; }
      frac &= 0x3ff;
      bits = sign | ((exp + 112) << 23) | (frac << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000 | (frac << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (frac << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
uint16_t multimem_float_to_half(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  uint32_t sign = (bits >> 16) & 0x8000;
  int exp = (int)((bits >> 23) & 0xff) - 112;
  uint32_t frac = bits & 0x7fffff;
  if (exp >= 31) return (uint16_t)(sign | 0x7c00 | (frac ? 0x200 : 0));
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    frac |= 0x800000;
    uint32_t m = frac >> (14 - exp);
    if ((frac >> (13 - exp)) & 1) m++;
    return (uint16_t)(sign | m);
  }
  uint32_t h = sign | (exp << 10) | (frac >> 13);
  if (frac & 0x1000) h++;
  return (uint16_t)h;
}
float multimem_bf16_to_float(uint16_t b) {
  uint32_t bits = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
uint16_t multimem_float_to_bf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  if ((bits & 0x7fffffff) > 0x7f800000) return 0x7fc0;
  uint32_t lsb = (bits >> 16) & 1;
  bits += 0x7fff + lsb;
  return (uint16_t)(bits >> 16);
}
uint64_t multimem_reduce_elem(unsigned op, unsigned type, uint64_t a,
                              uint64_t b) {
  switch (type) {
    case F16X2_TYPE:
    case BF16X2_TYPE: {
      uint64_t out = 0;
      for (int lane = 0; lane < 2; lane++) {
        uint16_t ha = (uint16_t)(a >> (16 * lane));
        uint16_t hb = (uint16_t)(b >> (16 * lane));
        float fa = type == F16X2_TYPE ? multimem_half_to_float(ha)
                                      : multimem_bf16_to_float(ha);
        float fb = type == F16X2_TYPE ? multimem_half_to_float(hb)
                                      : multimem_bf16_to_float(hb);
        float r = op == ATOMIC_ADD ? fa + fb
                  : op == ATOMIC_MIN ? std::fmin(fa, fb)
                                     : std::fmax(fa, fb);
        uint16_t hr = type == F16X2_TYPE ? multimem_float_to_half(r)
                                         : multimem_float_to_bf16(r);
        out |= (uint64_t)hr << (16 * lane);
      }
      return out;
    }
    case F32_TYPE: {
      float fa, fb;
      uint32_t ua = (uint32_t)a, ub = (uint32_t)b;
      std::memcpy(&fa, &ua, 4);
      std::memcpy(&fb, &ub, 4);
      float r = op == ATOMIC_ADD ? fa + fb
                : op == ATOMIC_MIN ? std::fmin(fa, fb)
                                   : std::fmax(fa, fb);
      uint32_t ur;
      std::memcpy(&ur, &r, 4);
      return ur;
    }
    case S32_TYPE: {
      int32_t ia = (int32_t)a, ib = (int32_t)b;
      int32_t r = op == ATOMIC_ADD ? ia + ib
                  : op == ATOMIC_MIN ? std::min(ia, ib)
                  : op == ATOMIC_MAX ? std::max(ia, ib)
                  : op == ATOMIC_AND ? ia & ib
                  : op == ATOMIC_OR  ? ia | ib
                                     : ia ^ ib;
      return (uint32_t)r;
    }
    case S64_TYPE: {
      int64_t ia = (int64_t)a, ib = (int64_t)b;
      int64_t r = op == ATOMIC_ADD ? ia + ib
                  : op == ATOMIC_MIN ? std::min(ia, ib)
                  : op == ATOMIC_MAX ? std::max(ia, ib)
                  : op == ATOMIC_AND ? ia & ib
                  : op == ATOMIC_OR  ? ia | ib
                                     : ia ^ ib;
      return (uint64_t)r;
    }
    default: {  // U32/U64/B32/B64
      uint64_t r = op == ATOMIC_ADD ? a + b
                   : op == ATOMIC_MIN ? std::min(a, b)
                   : op == ATOMIC_MAX ? std::max(a, b)
                   : op == ATOMIC_AND ? a & b
                   : op == ATOMIC_OR  ? a | b
                                      : a ^ b;
      return type == U32_TYPE || type == B32_TYPE ? (uint32_t)r : r;
    }
  }
}
size_t multimem_elem_bytes(unsigned type) {
  switch (type) {
    case U64_TYPE: case S64_TYPE: case B64_TYPE: case F64_TYPE: return 8;
    case F16_TYPE: case BF16_TYPE: case U16_TYPE: case S16_TYPE:
    case B16_TYPE: return 2;
    default: return 4;  // f16x2/bf16x2/f32/u32/s32/b32
  }
}
}  // namespace

static void multimem_exec(const ptx_instruction *pI, ptx_thread_info *thread,
                          int mode) {  // 0 ld_reduce, 1 st, 2 red
  unsigned type = pI->get_type();
  unsigned op = pI->get_atomic();
  unsigned vector_spec = pI->get_vector();
  unsigned width = vector_spec == V2_TYPE ? 2 : vector_spec == V4_TYPE ? 4 : 1;
  size_t elem = multimem_elem_bytes(type);
  size_t total = elem * width;

  const operand_info &addr_op = mode == 0 ? pI->src1() : pI->dst();
  ptx_reg_t addr_data =
      thread->get_operand_value(addr_op, addr_op, U64_TYPE, thread, 1);
  addr_t addr = addr_data.u64;

  if (flash_vm::check_access(addr, total, mode != 0) != 0) {
    fprintf(stderr,
            "FlashGPU-Sim: multimem fault addr=0x%llx (unmapped or access "
            "denied)\n",
            (unsigned long long)addr);
    abort();
  }
  auto targets = flash_vm::multicast_targets(addr, total);

  uint64_t src_vals[4] = {0, 0, 0, 0};
  if (mode != 0) {
    const operand_info &src = pI->src1();
    if (width == 1) {
      src_vals[0] = thread->get_operand_value(src, src, type, thread, 1).u64;
    } else {
      ptx_reg_t v[8] = {};
      thread->get_vector_operand_values(src, v, width);
      for (unsigned i = 0; i < width; i++) src_vals[i] = v[i].u64;
    }
  }

  // Gather per-target element values (single global location if the
  // address is not a multicast mapping).
  std::vector<std::vector<uint64_t>> per_target;
  if (!targets.empty()) {
    for (auto &t : targets) {
      std::vector<uint64_t> vals(width, 0);
      std::lock_guard<std::mutex> lock(t.backing->mutex);
      for (unsigned i = 0; i < width; i++)
        std::memcpy(&vals[i], t.backing->data + t.offset + i * elem, elem);
      per_target.push_back(vals);
    }
  } else {
    memory_space_t space = global_space;
    memory_space *mem = NULL;
    decode_space(space, thread, addr_op, mem, addr);
    std::vector<uint64_t> vals(width, 0);
    for (unsigned i = 0; i < width; i++)
      mem->read(addr + i * elem, elem, &vals[i]);
    per_target.push_back(vals);
    if (mode != 0) {
      uint64_t out[4];
      for (unsigned i = 0; i < width; i++)
        out[i] = mode == 1 ? src_vals[i]
                           : multimem_reduce_elem(op, type, vals[i],
                                                  src_vals[i]);
      for (unsigned i = 0; i < width; i++)
        mem->write(addr + i * elem, elem, &out[i], thread, pI);
    }
  }

  if (mode == 0) {
    ptx_reg_t values[8] = {};
    for (unsigned i = 0; i < width; i++) {
      uint64_t r = per_target[0][i];
      for (size_t t = 1; t < per_target.size(); t++)
        r = multimem_reduce_elem(op, type, r, per_target[t][i]);
      values[i].u64 = r;
    }
    if (width == 1)
      thread->set_operand_value(pI->dst(), values[0], type, thread, pI);
    else
      thread->set_vector_operand_values(pI->dst(), values, width);
  } else if (!targets.empty()) {
    for (size_t t = 0; t < targets.size(); t++) {
      std::lock_guard<std::mutex> lock(targets[t].backing->mutex);
      for (unsigned i = 0; i < width; i++) {
        uint64_t out = mode == 1 ? src_vals[i]
                                 : multimem_reduce_elem(
                                       op, type, per_target[t][i], src_vals[i]);
        std::memcpy(targets[t].backing->data + targets[t].offset + i * elem,
                    &out, elem);
      }
    }
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = global_space;
}
void multimem_ld_reduce_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  multimem_exec(pI, thread, 0);
}
void multimem_st_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // multimem.st.async.release.{gpu,sys}{.global}.type [a], b;
  if (ptx_has_option(pI, ASYNC_OPTION) &&
      !(ptx_has_option(pI, RELEASE_OPTION) &&
        (ptx_has_option(pI, GPU_OPTION) ||
         ptx_has_option(pI, SYS_OPTION)))) {
    printf("GPGPU-Sim ERROR: multimem.st.async requires "
           ".release.{gpu,sys} (fail-closed)\n");
    fflush(stdout);
    abort();
  }
  multimem_exec(pI, thread, 1);
}
void multimem_red_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // multimem.red.async.release.{gpu,sys}{.global}.add.{u32,s32,u64} [a], b;
  if (ptx_has_option(pI, ASYNC_OPTION) &&
      !(ptx_has_option(pI, RELEASE_OPTION) &&
        (ptx_has_option(pI, GPU_OPTION) ||
         ptx_has_option(pI, SYS_OPTION)) &&
        pI->get_atomic() == ATOMIC_ADD &&
        (pI->get_type() == U32_TYPE || pI->get_type() == S32_TYPE ||
         pI->get_type() == U64_TYPE))) {
    printf("GPGPU-Sim ERROR: multimem.red.async requires "
           ".release.{gpu,sys}.add.{u32,s32,u64} (fail-closed)\n");
    fflush(stdout);
    abort();
  }
  multimem_exec(pI, thread, 2);
}
void fabric_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  flash_gpgpu_sim::handle_fabric_inst(pI, thread);
}
void multimem_cp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // multimem.cp.async.bulk{.weak}{.relaxed.scope}.global.shared::cta
  //   .bulk_group{.cp_mask} [dst], [src], size{, byteMask};
  // multimem.cp.reduce.async.bulk{.relaxed.scope}.global.shared::cta
  //   .bulk_group.redOp.type [dst], [src], size;
  // Synchronous execution: the copy/reduction lands in every multicast
  // target (or the single global location) before the next instruction,
  // so the bulk group is complete on commit.
  auto fatal = [&](const char *what) {
    printf("GPGPU-Sim ERROR: multimem.cp %s (fail-closed)\n", what);
    fflush(stdout);
    abort();
  };
  if (!ptx_has_option(pI, ASYNC_OPTION) || !ptx_has_option(pI, BULK_OPTION) ||
      !ptx_has_option(pI, BULK_GROUP_OPTION))
    fatal("requires .async.bulk.bulk_group");
  const bool reduce = ptx_has_option(pI, REDUCE_OPTION);
  const bool cp_mask = ptx_has_option(pI, CP_MASK_OPTION);
  if (pI->get_num_operands() < 3) fatal("too few operands");
  const operand_info &dst = pI->dst();
  const operand_info &src = pI->src1();
  uint64_t dst_addr =
      thread->get_operand_value(dst, dst, U64_TYPE, thread, 1).u64;
  uint32_t src_addr =
      thread->get_operand_value(src, src, U32_TYPE, thread, 1).u32;
  uint64_t size =
      thread->get_operand_value(pI->src2(), pI->src2(), U64_TYPE, thread, 1)
          .u64;
  if (size == 0 || size % 16 != 0 || (dst_addr & 15) || (src_addr & 15))
    fatal("size/alignment must be nonzero multiples of 16");
  uint16_t bytemask = 0xffff;
  if (cp_mask) {
    if (reduce) fatal(".cp_mask on cp.reduce form");
    if (pI->get_num_operands() < 4) fatal(".cp_mask missing byteMask");
    bytemask =
        thread->get_operand_value(pI->src3(), pI->src3(), U32_TYPE, thread, 1)
            .u32 &
        0xffff;
  }
  if (flash_vm::check_access(dst_addr, size, true) != 0)
    fatal("destination unmapped or access denied");
  std::vector<uint8_t> buf(size);
  thread->m_shared_mem->read(src_addr, size, buf.data());
  auto targets = flash_vm::multicast_targets(dst_addr, size);
  unsigned type = pI->get_type();
  unsigned op = pI->get_atomic();
  if (reduce) {
    const size_t elem = multimem_elem_bytes(type);
    auto apply = [&](uint8_t *old_bytes) {
      for (uint64_t off = 0; off < size; off += elem) {
        uint64_t a = 0, b = 0;
        std::memcpy(&a, old_bytes + off, elem);
        std::memcpy(&b, &buf[off], elem);
        uint64_t r;
        if (op == ATOMIC_INC || op == ATOMIC_DEC) {
          uint32_t bound = (uint32_t)b;
          uint32_t v = (uint32_t)a;
          r = op == ATOMIC_INC ? (v >= bound ? 0 : v + 1)
                               : (v == 0 || v > bound ? bound : v - 1);
        } else {
          r = multimem_reduce_elem(op, type, a, b);
        }
        std::memcpy(old_bytes + off, &r, elem);
      }
    };
    if (!targets.empty()) {
      for (auto &t : targets) {
        std::lock_guard<std::mutex> lock(t.backing->mutex);
        apply(t.backing->data + t.offset);
      }
    } else {
      memory_space_t space = global_space;
      memory_space *mem = NULL;
      addr_t eff = (addr_t)dst_addr;
      decode_space(space, thread, dst, mem, eff);
      std::vector<uint8_t> old(size);
      mem->read(eff, size, old.data());
      apply(old.data());
      mem->write(eff, size, old.data(), thread, pI);
    }
  } else if (!targets.empty()) {
    for (auto &t : targets) {
      std::lock_guard<std::mutex> lock(t.backing->mutex);
      if (cp_mask) {
        for (uint64_t chunk = 0; chunk < size / 16; chunk++)
          for (int byte = 0; byte < 16; byte++)
            if (bytemask & (1u << byte))
              t.backing->data[t.offset + chunk * 16 + byte] =
                  buf[chunk * 16 + byte];
      } else {
        std::memcpy(t.backing->data + t.offset, buf.data(), size);
      }
    }
  } else {
    memory_space_t space = global_space;
    memory_space *mem = NULL;
    addr_t eff = (addr_t)dst_addr;
    decode_space(space, thread, dst, mem, eff);
    if (cp_mask) {
      for (uint64_t chunk = 0; chunk < size / 16; chunk++)
        for (int byte = 0; byte < 16; byte++)
          if (bytemask & (1u << byte))
            mem->write(eff + chunk * 16 + byte, 1,
                       &buf[chunk * 16 + byte], thread, pI);
    } else {
      mem->write(eff, size, buf.data(), thread, pI);
    }
  }
  thread->m_last_effective_address = dst_addr;
  thread->m_last_memory_space = global_space;
}


void mma_st_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  size_t size;
  unsigned smid;
  int t;
  int thrd, k;
  ptx_thread_info *thread;

  const operand_info &src = pI->operand_lookup(1);
  const operand_info &src1 = pI->operand_lookup(0);
  const operand_info &src2 = pI->operand_lookup(2);
  int tid;
  unsigned type = pI->get_type();
  unsigned wmma_type = pI->get_wmma_type();
  unsigned wmma_layout = pI->get_wmma_layout(0);
  int stride;

  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();

  _memory_op_t insn_memory_op =
      pI->has_memory_read() ? memory_load : memory_store;
  for (thrd = 0; thrd < core->get_warp_size(); thrd++) {
    thread = core->get_thread_info()[tid + thrd];
    ptx_reg_t addr_reg = thread->get_operand_value(src1, src, type, thread, 1);
    ptx_reg_t src2_data = thread->get_operand_value(src2, src, type, thread, 1);
    const operand_info &src_a = pI->operand_lookup(1);
    unsigned nelem = src_a.get_vect_nelem();
    ptx_reg_t *v = new ptx_reg_t[8];
    thread->get_vector_operand_values(src_a, v, nelem);
    stride = src2_data.u32;

    memory_space_t space = pI->get_space();

    memory_space *mem = NULL;
    // CRITICAL: Use 64-bit address (u64) for MMA store operations
    // MMA instructions can access shared memory with generic addressing, and
    // with large SM counts (e.g., 170 SMs), the generic address window exceeds
    // 32-bit.
    addr_t addr = addr_reg.u64;

    new_addr_type mem_txn_addr[MAX_ACCESSES_PER_INSN_PER_THREAD];
    int num_mem_txn = 0;

    smid = thread->get_hw_sid();
    if (whichspace(addr) == shared_space) {
      addr = generic_to_shared(smid, addr);
      space = shared_space;
    }
    decode_space(space, thread, src1, mem, addr);

    type_info_key::type_decode(type, size, t);
    MMA_TRACE_LANE(core, inst, thrd, {
      mma_trace.append("mma_st: thrd=%d, addr=%x, fp(size=%zu), stride=%d\n",
                       thrd, addr_reg.u32, size, src2_data.u32);
    });
    addr_t new_addr =
        addr + thread_group_offset(thrd, wmma_type, wmma_layout, type, stride) *
                   size / 8;
    addr_t push_addr;

    ptx_reg_t nw_v[8];
    for (k = 0; k < 8; k++) {
      if (k % 2 == 0)
        nw_v[k].s64 = (v[k / 2].s64 & 0xffff);
      else
        nw_v[k].s64 = ((v[k / 2].s64 & 0xffff0000) >> 16);
    }

    for (k = 0; k < 8; k++) {
      if (type == F32_TYPE) {
        push_addr = new_addr + 4 * acc_float_offset(k, wmma_layout, stride);
        mem->write(push_addr, size / 8, &v[k].s64, thread, pI);
        mem_txn_addr[num_mem_txn++] = push_addr;

        MMA_TRACE_LANE(core, inst, thrd, {
          mma_trace.append(
              "wmma:store:thread%d=%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx\n",
              thrd, v[0].s64, v[1].s64, v[2].s64, v[3].s64, v[4].s64, v[5].s64,
              v[6].s64, v[7].s64);
          float temp;
          int l;
          mma_trace.append("thread=%d:", thrd);
          for (l = 0; l < 8; l++) {
            temp = v[l].f32;
            mma_trace.append("%.2f", temp);
          }
          mma_trace.append("\n");
        });
      } else if (type == F16_TYPE) {
        if (wmma_layout == ROW) {
          push_addr = new_addr + k * 2;
          mem->write(push_addr, size / 8, &nw_v[k].s64, thread, pI);
          if (k % 2 == 0) mem_txn_addr[num_mem_txn++] = push_addr;
        } else if (wmma_layout == COL) {
          push_addr = new_addr + k * 2 * stride;
          mem->write(push_addr, size / 8, &nw_v[k].s64, thread, pI);
          mem_txn_addr[num_mem_txn++] = push_addr;
        }

        MMA_TRACE_LANE(core, inst, thrd, {
          mma_trace.append(
              "wmma:store:thread%d=%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx\n",
              thrd, nw_v[0].s64, nw_v[1].s64, nw_v[2].s64, nw_v[3].s64,
              nw_v[4].s64, nw_v[5].s64, nw_v[6].s64, nw_v[7].s64);
        });
      }
    }

    delete[] v;
    inst.space = space;
    inst.set_addr(thrd, (new_addr_type *)mem_txn_addr, num_mem_txn);

    if ((type == F16_TYPE) &&
        (wmma_layout == COL))  // check the profiling xls for details
      inst.data_size = 2;      // 2 byte transaction
    else
      inst.data_size = 4;  // 4 byte transaction

    assert(inst.memory_op == insn_memory_op);
  }
}

void mma_ld_impl(const ptx_instruction *pI, core_t *core, warp_inst_t &inst) {
  size_t size;
  int t, i;
  unsigned smid;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned type = pI->get_type();
  unsigned wmma_type = pI->get_wmma_type();
  unsigned wmma_layout = pI->get_wmma_layout(0);
  int tid;
  int thrd, stride;
  ptx_thread_info *thread;

  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();

  _memory_op_t insn_memory_op =
      pI->has_memory_read() ? memory_load : memory_store;

  for (thrd = 0; thrd < core->get_warp_size(); thrd++) {
    thread = core->get_thread_info()[tid + thrd];
    ptx_reg_t src1_data =
        thread->get_operand_value(src1, dst, U32_TYPE, thread, 1);
    ptx_reg_t src2_data =
        thread->get_operand_value(src2, dst, U32_TYPE, thread, 1);
    stride = src2_data.u32;
    memory_space_t space = pI->get_space();

    memory_space *mem = NULL;
    // CRITICAL: Use 64-bit address (u64) for MMA load operations
    // MMA instructions can access shared memory with generic addressing, and
    // with large SM counts (e.g., 170 SMs), the generic address window exceeds
    // 32-bit.
    addr_t addr = src1_data.u64;
    smid = thread->get_hw_sid();
    if (whichspace(addr) == shared_space) {
      addr = generic_to_shared(smid, addr);
      space = shared_space;
    }

    decode_space(space, thread, src1, mem, addr);
    type_info_key::type_decode(type, size, t);

    ptx_reg_t data[16];
    MMA_TRACE_LANE(core, inst, thrd, {
      mma_trace.append("mma_ld: thrd=%d,addr=%x, fpsize=%zu, stride=%d\n", thrd,
                       src1_data.u32, size, src2_data.u32);
    });

    addr_t new_addr =
        addr + thread_group_offset(thrd, wmma_type, wmma_layout, type, stride) *
                   size / 8;
    addr_t fetch_addr;
    new_addr_type mem_txn_addr[MAX_ACCESSES_PER_INSN_PER_THREAD];
    int num_mem_txn = 0;

    if (wmma_type == LOAD_A) {
      for (i = 0; i < 16; i++) {
        if (wmma_layout == ROW) {
          fetch_addr = new_addr + 2 * i;
          mem->read(fetch_addr, size / 8, &data[i].s64);
        } else if (wmma_layout == COL) {
          fetch_addr = new_addr + 2 * (i % 4) + 2 * stride * 4 * (i / 4);
          mem->read(fetch_addr, size / 8, &data[i].s64);
        } else {
          printf("mma_ld:wrong_layout_type\n");
          abort();
        }
        if (i % 2 == 0) mem_txn_addr[num_mem_txn++] = fetch_addr;
      }
    } else if (wmma_type == LOAD_B) {
      for (i = 0; i < 16; i++) {
        if (wmma_layout == COL) {
          fetch_addr = new_addr + 2 * i;
          mem->read(fetch_addr, size / 8, &data[i].s64);
        } else if (wmma_layout == ROW) {
          fetch_addr = new_addr + 2 * (i % 4) + 2 * stride * 4 * (i / 4);
          mem->read(fetch_addr, size / 8, &data[i].s64);
        } else {
          printf("mma_ld:wrong_layout_type\n");
          abort();
        }
        if (i % 2 == 0) mem_txn_addr[num_mem_txn++] = fetch_addr;
      }
    } else if (wmma_type == LOAD_C) {
      for (i = 0; i < 8; i++) {
        if (type == F16_TYPE) {
          if (wmma_layout == ROW) {
            fetch_addr = new_addr + 2 * i;
            mem->read(fetch_addr, size / 8, &data[i].s64);
            if (i % 2 == 0) mem_txn_addr[num_mem_txn++] = fetch_addr;
          } else if (wmma_layout == COL) {
            fetch_addr = new_addr + 2 * stride * i;
            mem->read(fetch_addr, size / 8, &data[i].s64);
            mem_txn_addr[num_mem_txn++] = fetch_addr;
          } else {
            printf("mma_ld:wrong_type\n");
            abort();
          }
        } else if (type == F32_TYPE) {
          fetch_addr = new_addr + 4 * acc_float_offset(i, wmma_layout, stride);
          mem->read(fetch_addr, size / 8, &data[i].s64);
          mem_txn_addr[num_mem_txn++] = fetch_addr;
        } else {
          printf("wrong type");
          abort();
        }
      }
    } else {
      printf("wrong wmma type\n");
      ;
      abort();
    }
    // generate timing memory request
    inst.space = space;
    inst.set_addr(thrd, (new_addr_type *)mem_txn_addr, num_mem_txn);

    if ((wmma_type == LOAD_C) && (type == F16_TYPE) &&
        (wmma_layout == COL))  // memory address is scattered, check the
                               // profiling xls for more detail.
      inst.data_size = 2;      // 2 byte transaction
    else
      inst.data_size = 4;  // 4 byte transaction
    assert(inst.memory_op == insn_memory_op);

    MMA_TRACE_LANE(core, inst, thrd, {
      if (type == F16_TYPE) {
        mma_trace.append("\nmma_ld:thread%d= ", thrd);
        for (i = 0; i < 16; i++) {
          mma_trace.append("%llx ", data[i].u64);
        }
        mma_trace.append("\n");

        mma_trace.append("\nmma_ld:thread%d= ", thrd);
        float temp;
        for (i = 0; i < 16; i++) {
          temp = data[i].f16;
          mma_trace.append("%.2f ", temp);
        }
        mma_trace.append("\n");
      } else {
        mma_trace.append("\nmma_ld:thread%d= ", thrd);
        for (i = 0; i < 8; i++) {
          mma_trace.append("%.2f ", data[i].f32);
        }
        mma_trace.append("\n");
        mma_trace.append("\nmma_ld:thread%d= ", thrd);
        for (i = 0; i < 8; i++) {
          mma_trace.append("%llx ", data[i].u64);
        }
        mma_trace.append("\n");
      }
    });

    if ((wmma_type == LOAD_C) && (type == F32_TYPE)) {
      thread->set_wmma_vector_operand_values(dst, data[0], data[1], data[2],
                                             data[3], data[4], data[5], data[6],
                                             data[7]);
    } else {
      ptx_reg_t nw_data[8];
      int num_reg;

      if (wmma_type == LOAD_C)
        num_reg = 4;
      else
        num_reg = 8;

      for (i = 0; i < num_reg; i++) {
        nw_data[i].s64 = ((data[2 * i].s64 & 0xffff) << 16) |
                         ((data[2 * i + 1].s64 & 0xffff));
      }

      if (wmma_type == LOAD_C)
        thread->set_vector_operand_values(dst, nw_data[0], nw_data[1],
                                          nw_data[2], nw_data[3]);
      else
        thread->set_wmma_vector_operand_values(
            dst, nw_data[0], nw_data[1], nw_data[2], nw_data[3], nw_data[4],
            nw_data[5], nw_data[6], nw_data[7]);
      MMA_TRACE_LANE(core, inst, thrd, {
        mma_trace.append(
            "mma_ld:data[0].s64=%llx,data[1].s64=%llx,new_data[0].s64=%llx\n",
            data[0].u64, data[1].u64, nw_data[0].u64);
        mma_trace.append(
            "mma_ld:data[2].s64=%llx,data[3].s64=%llx,new_data[1].s64=%llx\n",
            data[2].u64, data[3].u64, nw_data[1].u64);
        mma_trace.append(
            "mma_ld:data[4].s64=%llx,data[5].s64=%llx,new_data[2].s64=%llx\n",
            data[4].u64, data[5].u64, nw_data[2].u64);
        mma_trace.append(
            "mma_ld:data[6].s64=%llx,data[7].s64=%llx,new_data[3].s64=%llx\n",
            data[6].u64, data[7].u64, nw_data[3].u64);
        if (wmma_type != LOAD_C) {
          mma_trace.append(
              "mma_ld:data[8].s64=%llx,data[9].s64=%llx,new_data[4].s64=%llx\n",
              data[8].u64, data[9].u64, nw_data[4].s64);
          mma_trace.append(
              "mma_ld:data[10].s64=%llx,data[11].s64=%llx,new_data[5].s64=%"
              "llx\n",
              data[10].u64, data[11].u64, nw_data[5].u64);
          mma_trace.append(
              "mma_ld:data[12].s64=%llx,data[13].s64=%llx,new_data[6].s64=%"
              "llx\n",
              data[12].u64, data[13].u64, nw_data[6].u64);
          mma_trace.append(
              "mma_ld:data[14].s64=%llx,data[15].s64=%llx,new_data[7].s64=%"
              "llx\n",
              data[14].u64, data[15].u64, nw_data[7].u64);
        }
      });
    }

  }
}

void lg2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();

  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      d.f32 = log(a.f32) / log(2);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void mad24_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  ptx_reg_t d, t;

  unsigned i_type = pI->get_type();
  ptx_reg_t a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  ptx_reg_t c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  unsigned sat_mode = pI->saturation_mode();

  assert(!pI->is_wide());

  switch (i_type) {
    case S32_TYPE:
      t.s64 = a.s32 * b.s32;
      if (pI->is_hi()) {
        d.s64 = (t.s64 >> 16) + c.s32;
        if (sat_mode) {
          if (d.s64 > (int)0x7FFFFFFF)
            d.s64 = (int)0x7FFFFFFF;
          else if (d.s64 < (int)0x80000000)
            d.s64 = (int)0x80000000;
        }
      } else if (pI->is_lo())
        d.s64 = t.s32 + c.s32;
      else
        assert(0);
      break;
    case U32_TYPE:
      t.u64 = a.u32 * b.u32;
      if (pI->is_hi())
        d.u64 = (t.u64 >> 16) + c.u32;
      else if (pI->is_lo())
        d.u64 = t.u32 + c.u32;
      else
        assert(0);
      break;
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void mad_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // PTX defines mad.f32 as fma.f32 for SM20+ targets. Keep the legacy,
  // integer and other-type paths separate.
  if (pI->get_scalar_type().size() == 1 && pI->get_type() == F32_TYPE &&
      thread->get_ptx_version().target() >= 20) {
    fma_impl(pI, thread);
    return;
  }
  mad_def(pI, thread, false);
}

void madp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  mad_def(pI, thread, true);
}

void madc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  mad_def(pI, thread, true);
}

void mapa_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // mapa{.shared::cluster}.type d, a, b
  // Map shared address `a` into the CTA of cluster rank `b`.
  // Destination is a generic shared address in the target SM's window so
  // subsequent ld/st.generic can resolve remote DSM.
  // If no active CTA has the requested rank, abort (do not alias local smem).
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  unsigned i_type = pI->get_type();

  ptx_reg_t a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, U32_TYPE, thread, 1);
  const unsigned target_rank = b.u32;
  const unsigned local_smid = thread->get_hw_sid();

  // Resolve local shared offset from operand a.
  addr_t local_offset = 0;
  addr_t a_addr = (i_type == U64_TYPE || i_type == B64_TYPE) ? a.u64 : a.u32;
  unsigned owner = 0;
  addr_t off = 0;
  if (flash_gpgpu_sim::decode_shared_generic(a_addr, &owner, &off) &&
      owner == local_smid) {
    local_offset = off;
  } else if (a_addr < SHARED_MEM_SIZE_MAX) {
    // Shared-relative address (mapa.shared::cluster.u32 form).
    local_offset = a_addr;
  } else {
    // Treat as local shared offset truncated (legacy).
    local_offset = a_addr & (SHARED_MEM_SIZE_MAX - 1);
  }

  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  flash_gpgpu_sim::tb_cluster_target_t tgt;
  unsigned found_sid = local_smid;
  if (!flash_gpgpu_sim::resolve_tb_cluster_rank(
          core, thread->get_hw_ctaid(), target_rank, &tgt)) {
    flash_gpgpu_sim::abort_tb_cluster_dead_rank(target_rank, local_smid,
                                               thread->get_hw_ctaid());
    if (flash_gpgpu_sim::cluster_fatal_latched()) {
      ptx_reg_t result;
      result.u64 = 0;
      thread->set_operand_value(dst, result, i_type, thread, pI);
      return;
    }
  }
  found_sid = tgt.sm_id;

  ptx_reg_t result;
  if (i_type == U32_TYPE || i_type == B32_TYPE) {
    // Use the same compact owner/offset encoding as cvta.to.shared, not a
    // truncated generic pointer whose owner bits live above bit 31.
    result.u64 = (static_cast<uint64_t>(found_sid) + 1) *
                     SHARED_MEM_SIZE_MAX + local_offset;
    assert(result.u64 <= UINT32_MAX);
  } else {
    result.u64 = shared_to_generic(found_sid, local_offset);
  }
  thread->set_operand_value(dst, result, i_type, thread, pI);
}

void mad_def(const ptx_instruction *pI, ptx_thread_info *thread,
             bool use_carry) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  ptx_reg_t d, t;

  int carry = 0;
  int overflow = 0;

  unsigned i_type = pI->get_type();
  unsigned mul_type = i_type;
  const std::list<int> scalar_type = pI->get_scalar_type();
  if (pI->get_opcode() == FMA_OP && scalar_type.size() == 2) {
    mul_type = scalar_type.back();
  }

  ptx_reg_t a = thread->get_operand_value(src1, dst, mul_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, mul_type, thread, 1);
  ptx_reg_t c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  // Carry-in: legacy PTXPlus madp/madc carries an explicit predicate as a
  // fifth operand; standard PTX madc reads the condition-code carry.
  ptx_reg_t carry_bit;
  carry_bit.u64 = 0;
  if (use_carry) {
    if (pI->get_num_operands() >= 5) {
      const operand_info &carry = pI->operand_lookup(4);
      carry_bit = thread->get_operand_value(carry, dst, PRED_TYPE, thread, 0);
      carry_bit.pred &= 0x4;
      carry_bit.pred >>= 2;
    } else {
      carry_bit.pred = thread->get_carry_flag() ? 1 : 0;
    }
  }

  unsigned rounding_mode = pI->rounding_mode();

  switch (i_type) {
    case S16_TYPE:
      t.s32 = a.s16 * b.s16;
      if (pI->is_wide())
        d.s32 = t.s32 + c.s32 + carry_bit.pred;
      else if (pI->is_hi())
        d.s16 = (t.s32 >> 16) + c.s16 + carry_bit.pred;
      else if (pI->is_lo())
        d.s16 = t.s16 + c.s16 + carry_bit.pred;
      else
        assert(0);
      carry =
          ((long long int)(t.s32 + c.s32 + carry_bit.pred) & 0x100000000) >> 32;
      break;
    case S32_TYPE: {
      t.s64 = (int64_t)a.s32 * b.s32;
      if (pI->is_wide()) {
        d.s64 = t.s64 + c.s64 + carry_bit.pred;
        carry = ((__int128)t.s64 + c.s64 + carry_bit.pred) > INT64_MAX ||
                ((__int128)t.s64 + c.s64 + carry_bit.pred) < INT64_MIN;
      } else if (pI->is_hi()) {
        const uint64_t sum = (uint64_t)(uint32_t)(t.s64 >> 32) +
                             (uint32_t)c.s32 + carry_bit.pred;
        d.s32 = (int32_t)(uint32_t)sum;
        carry = (sum >> 32) & 1;
      } else if (pI->is_lo()) {
        const uint64_t sum =
            (uint64_t)(uint32_t)t.s64 + (uint32_t)c.s32 + carry_bit.pred;
        d.s32 = (int32_t)(uint32_t)sum;
        carry = (sum >> 32) & 1;
      } else
        assert(0);
      break;
    }
    case S64_TYPE:
      t.u64 = a.u64 * b.u64;
      assert(!pI->is_wide());
      assert(!pI->is_hi());
      if (pI->is_lo()) {
        d.u64 = t.u64 + c.u64 + carry_bit.pred;
        carry = (__uint128_t)t.u64 + c.u64 + carry_bit.pred > (__uint128_t)~0ull;
      } else
        assert(0);
      break;
    case U16_TYPE:
      t.u32 = a.u16 * b.u16;
      if (pI->is_wide())
        d.u32 = t.u32 + c.u32 + carry_bit.pred;
      else if (pI->is_hi())
        d.u16 = (t.u32 + c.u16 + carry_bit.pred) >> 16;
      else if (pI->is_lo())
        d.u16 = t.u16 + c.u16 + carry_bit.pred;
      else
        assert(0);
      carry = ((long long int)((long long int)t.u32 + c.u32 + carry_bit.pred) &
               0x100000000) >>
              32;
      break;
    case U32_TYPE:
      t.u64 = (uint64_t)a.u32 * b.u32;
      if (pI->is_wide()) {
        d.u64 = t.u64 + c.u64 + carry_bit.pred;
        carry = (__uint128_t)t.u64 + c.u64 + carry_bit.pred > (__uint128_t)~0ull;
      } else if (pI->is_hi()) {
        const uint64_t sum = (t.u64 >> 32) + c.u32 + carry_bit.pred;
        d.u32 = (uint32_t)sum;
        carry = (sum >> 32) & 1;
      } else if (pI->is_lo()) {
        const uint64_t sum =
            (uint64_t)(uint32_t)t.u64 + c.u32 + carry_bit.pred;
        d.u32 = (uint32_t)sum;
        carry = (sum >> 32) & 1;
      } else
        assert(0);
      break;
    case U64_TYPE:
      t.u64 = a.u64 * b.u64;
      assert(!pI->is_wide());
      assert(!pI->is_hi());
      if (pI->is_lo()) {
        d.u64 = t.u64 + c.u64 + carry_bit.pred;
        carry = (__uint128_t)t.u64 + c.u64 + carry_bit.pred > (__uint128_t)~0ull;
      } else
        assert(0);
      break;
    case F16_TYPE: {
      assert(use_carry == false);
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }
      d.f16 = a.f16 * b.f16 + c.f16;
      if (pI->saturation_mode()) {
        if (d.f16 < 0)
          d.f16 = 0;
        else if (d.f16 > 1.0f)
          d.f16 = 1.0f;
      }
      fesetround(orig_rm);
      break;
    }
    case BF16_TYPE: {
      assert(use_carry == false);
      float fa = f32_from_bf16_bits(static_cast<uint16_t>(a.u64));
      float fb = f32_from_bf16_bits(static_cast<uint16_t>(b.u64));
      float fc = f32_from_bf16_bits(static_cast<uint16_t>(c.u64));
      float r = pI->get_opcode() == FMA_OP ? std::fma(fa, fb, fc)
                                           : fa * fb + fc;
      d.u64 = bf16_arith_result(r, pI->saturation_mode() != 0, rounding_mode);
      break;
    }
    case BF16X2_TYPE: {
      assert(use_carry == false);
      d.u64 = 0;
      if (pI->get_opcode() == FMA_OP) {
        d.u32 = bf16x2_arith(a.u32, b.u32, c.u32, bf16x2_op::fma,
                              pI->saturation_mode() != 0, rounding_mode);
      } else {
        // Unfused packed multiply-add, lane by lane, for completeness
        // if a future PTX form reaches mad_def.
        uint32_t result = 0;
        for (unsigned lane = 0; lane < 2; ++lane) {
          const float fa = f32_from_bf16_bits(
              static_cast<uint16_t>(a.u32 >> (16 * lane)));
          const float fb = f32_from_bf16_bits(
              static_cast<uint16_t>(b.u32 >> (16 * lane)));
          const float fc = f32_from_bf16_bits(
              static_cast<uint16_t>(c.u32 >> (16 * lane)));
          result |= static_cast<uint32_t>(bf16_arith_result(
                        fa * fb + fc, pI->saturation_mode() != 0,
                        rounding_mode))
                    << (16 * lane);
        }
        d.u32 = result;
      }
      break;
    }
    case F32_TYPE: {
      assert(use_carry == false);
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          break;
      }
      if (mul_type == F16_TYPE) {
        d.f32 = static_cast<float>(a.f16) * static_cast<float>(b.f16) + c.f32;
      } else {
        d.f32 = a.f32 * b.f32 + c.f32;
      }
      if (pI->saturation_mode()) {
        if (d.f32 < 0)
          d.f32 = 0;
        else if (d.f32 > 1.0f)
          d.f32 = 1.0f;
      }
      fesetround(orig_rm);
      break;
    }
    case F64_TYPE:
    case FF64_TYPE: {
      assert(use_carry == false);
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }
      d.f64 = a.f64 * b.f64 + c.f64;
      if (pI->saturation_mode()) {
        if (d.f64 < 0)
          d.f64 = 0;
        else if (d.f64 > 1.0f)
          d.f64 = 1.0;
      }
      fesetround(orig_rm);
      break;
    }
    case F32X2_TYPE: {
      // packed dual-f32 FMA: lo=bits[31:0], hi=bits[63:32]
      assert(use_carry == false);
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          break;
      }
      uint32_t alo = (uint32_t)(a.u64 & 0xFFFFFFFFu);
      uint32_t ahi = (uint32_t)(a.u64 >> 32);
      uint32_t blo = (uint32_t)(b.u64 & 0xFFFFFFFFu);
      uint32_t bhi = (uint32_t)(b.u64 >> 32);
      uint32_t clo = (uint32_t)(c.u64 & 0xFFFFFFFFu);
      uint32_t chi = (uint32_t)(c.u64 >> 32);
      float fa_lo, fa_hi, fb_lo, fb_hi, fc_lo, fc_hi;
      memcpy(&fa_lo, &alo, 4); memcpy(&fa_hi, &ahi, 4);
      memcpy(&fb_lo, &blo, 4); memcpy(&fb_hi, &bhi, 4);
      memcpy(&fc_lo, &clo, 4); memcpy(&fc_hi, &chi, 4);
      float rlo = pI->get_opcode() == FMA_OP ? std::fma(fa_lo, fb_lo, fc_lo) : fa_lo * fb_lo + fc_lo;
      float rhi = pI->get_opcode() == FMA_OP ? std::fma(fa_hi, fb_hi, fc_hi) : fa_hi * fb_hi + fc_hi;
      if (pI->saturation_mode()) {
        rlo = (rlo < 0) ? 0 : (rlo > 1.0f) ? 1.0f : rlo;
        rhi = (rhi < 0) ? 0 : (rhi > 1.0f) ? 1.0f : rhi;
      }
      uint32_t rlo_b, rhi_b;
      memcpy(&rlo_b, &rlo, 4); memcpy(&rhi_b, &rhi, 4);
      d.u64 = ((uint64_t)rhi_b << 32) | (uint64_t)rlo_b;
      fesetround(orig_rm);
      break;
    }
    default:
      assert(0);
      break;
  }
  thread->set_operand_value(dst, d, i_type, thread, pI, overflow, carry);
  ptx_write_carry_if_cc(pI, thread, carry);
}

bool isNaN(float x) { return std::isnan(x); }

bool isNaN(double x) { return std::isnan(x); }

// PTX floating-point min/max modifiers (.ftz/.NaN/.xorsign.abs) are defined
// for f32, f16/f16x2 and bf16/bf16x2; plain f64 has no modifiers in the
// PTX ISA. The helpers below apply the same rules to every floating type
// they are handed, so a modifier on f64 (or .abs without .xorsign in the
// two-input form, which ptxas also rejects) still executes with the
// documented meaning instead of being silently ignored.
//
// Rules (PTX ISA, min/max):
//  - .ftz flushes subnormal inputs to sign-preserving zero.
//  - .xorsign considers the input sign bits before .abs is applied; the
//    result sign is the XOR of the input signs, unless the result is NaN.
//  - .abs compares magnitudes.
//  - With .NaN, any NaN input yields the canonical NaN. Without .NaN, a
//    single NaN input yields the other operand; two NaN inputs yield the
//    canonical NaN.
//  - +0.0 orders above -0.0 regardless of operand order.
struct minmax_modifiers {
  bool nan;
  bool abs;
  bool xorsign;
  bool ftz;
};

static minmax_modifiers get_minmax_modifiers(const ptx_instruction *pI) {
  minmax_modifiers mods = {false, false, false, false};
  for (int option : pI->get_options()) {
    // ".NaN" lexes as REDUX_NAN_OPTION (first ptx.l rule, from the
    // redux.sync support) ahead of NAN_PROP_OPTION; accept both so
    // min/max.NaN and redux.sync.min/max.NaN both see the modifier.
    if (option == NAN_PROP_OPTION || option == REDUX_NAN_OPTION)
      mods.nan = true;
    if (option == ABS_OPTION) mods.abs = true;
    if (option == XORSIGN_OPTION) mods.xorsign = true;
    if (option == FTZ_OPTION) mods.ftz = true;
  }
  return mods;
}

// Generic bit-level min/max for one IEEE-style lane. `exp_bits`/`mant_bits`
// describe the format; the value is compared through `as_float`, which must
// map the (sign-cleared) lane bits to a float with the same ordering.
// Canonical NaN is the all-ones exponent/mantissa pattern with clear sign
// (0x7fffffff f32, 0x7fffffffffffffff f64, 0x7fff f16/bf16), matching
// hardware FMNMX/HMNMX NaN results.
template <typename Bits, typename AsFloat>
static Bits minmax_lane(Bits a, Bits b, bool maximum,
                        const minmax_modifiers &mods, unsigned exp_bits,
                        unsigned mant_bits, AsFloat as_float) {
  const unsigned sign_shift = exp_bits + mant_bits;
  const Bits sign_bit = Bits(1) << sign_shift;
  const Bits exp_mask = ((Bits(1) << exp_bits) - 1) << mant_bits;
  const Bits mant_mask = (Bits(1) << mant_bits) - 1;
  const Bits canonical_nan = exp_mask | mant_mask;

  if (mods.ftz) {
    if ((a & exp_mask) == 0 && (a & mant_mask) != 0) a &= sign_bit;
    if ((b & exp_mask) == 0 && (b & mant_mask) != 0) b &= sign_bit;
  }
  const bool xorsign = ((a & sign_bit) != 0) != ((b & sign_bit) != 0);
  if (mods.abs) {
    a &= ~sign_bit;
    b &= ~sign_bit;
  }
  const bool a_nan = (a & exp_mask) == exp_mask && (a & mant_mask) != 0;
  const bool b_nan = (b & exp_mask) == exp_mask && (b & mant_mask) != 0;
  if ((a_nan && b_nan) || (mods.nan && (a_nan || b_nan)))
    return canonical_nan;

  Bits result;
  if (a_nan) {
    result = b;
  } else if (b_nan) {
    result = a;
  } else if ((a & ~sign_bit) == 0 && (b & ~sign_bit) == 0) {
    // Both zeros: +0 is the maximum, -0 the minimum, in either order.
    // .abs has already cleared both signs; .xorsign is applied below.
    result = maximum ? (a & b & sign_bit) : ((a | b) & sign_bit);
  } else {
    const float fa = as_float(a & ~sign_bit);
    const float fb = as_float(b & ~sign_bit);
    bool pick_a;
    if (fa != fb) {
      // Magnitudes differ, but without .abs the signs still decide the
      // ordering of two negative (or mixed-sign) values.
      const float va = (a & sign_bit) ? -fa : fa;
      const float vb = (b & sign_bit) ? -fb : fb;
      pick_a = maximum ? (va > vb) : (va < vb);
    } else if ((a & sign_bit) != (b & sign_bit)) {
      // Equal magnitudes, opposite signs (non-zero): the positive operand
      // is the maximum, the negative operand the minimum.
      pick_a = maximum ? ((a & sign_bit) == 0) : ((a & sign_bit) != 0);
    } else {
      pick_a = true;  // Identical values.
    }
    result = pick_a ? a : b;
  }
  if (mods.xorsign) {
    result = (result & ~sign_bit) | (xorsign ? sign_bit : Bits(0));
  }
  return result;
}

static uint32_t minmax_f32_bits(uint32_t a, uint32_t b, bool maximum,
                                const minmax_modifiers &mods) {
  return minmax_lane<uint32_t>(
      a, b, maximum, mods, 8, 23,
      [](uint32_t bits) { return f32_from_bits(bits); });
}

static uint64_t minmax_f64_bits(uint64_t a, uint64_t b, bool maximum,
                                const minmax_modifiers &mods) {
  // Compare through double, not float: distinct f64 magnitudes can round
  // to the same f32. The lane template compares via float, so order the
  // sign-cleared bit patterns directly instead (IEEE bit patterns with the
  // sign cleared order identically to their magnitudes).
  const uint64_t sign_bit = 1ULL << 63;
  const uint64_t exp_mask = 0x7ffULL << 52;
  const uint64_t mant_mask = (1ULL << 52) - 1;
  if (mods.ftz) {
    if ((a & exp_mask) == 0 && (a & mant_mask) != 0) a &= sign_bit;
    if ((b & exp_mask) == 0 && (b & mant_mask) != 0) b &= sign_bit;
  }
  const bool xorsign = ((a & sign_bit) != 0) != ((b & sign_bit) != 0);
  if (mods.abs) {
    a &= ~sign_bit;
    b &= ~sign_bit;
  }
  const bool a_nan = (a & exp_mask) == exp_mask && (a & mant_mask) != 0;
  const bool b_nan = (b & exp_mask) == exp_mask && (b & mant_mask) != 0;
  if (mods.nan && (a_nan || b_nan)) return exp_mask | mant_mask;
  // Plain min/max.f64 has no .NaN modifier and the PTX ISA does not pin
  // down the NaN payload when both inputs are NaN; hardware DMNMX returns
  // the second operand unchanged, so match it instead of canonicalizing
  // (f32/f16/bf16 lanes do canonicalize, verified on hardware).
  if (a_nan && b_nan) return b;
  uint64_t result;
  if (a_nan) {
    result = b;
  } else if (b_nan) {
    result = a;
  } else if ((a & ~sign_bit) == 0 && (b & ~sign_bit) == 0) {
    result = maximum ? (a & b & sign_bit) : ((a | b) & sign_bit);
  } else {
    // Total order key: flip the sign bit for positives, invert negatives.
    const uint64_t ka = (a & sign_bit) ? ~a : (a | sign_bit);
    const uint64_t kb = (b & sign_bit) ? ~b : (b | sign_bit);
    result = (maximum ? (ka > kb) : (ka < kb)) ? a : b;
  }
  if (mods.xorsign)
    result = (result & ~sign_bit) | (xorsign ? sign_bit : 0ULL);
  return result;
}

static uint16_t minmax_f16_bits(uint16_t a, uint16_t b, bool maximum,
                                const minmax_modifiers &mods) {
  return minmax_lane<uint16_t>(a, b, maximum, mods, 5, 10, [](uint16_t bits) {
    return f32_from_f16_bits(bits);
  });
}

static uint16_t minmax_bf16_bits(uint16_t a, uint16_t b, bool maximum,
                                 const minmax_modifiers &mods) {
  return minmax_lane<uint16_t>(a, b, maximum, mods, 8, 7, [](uint16_t bits) {
    return f32_from_bits(static_cast<uint32_t>(bits) << 16);
  });
}

static void minmax_impl(const ptx_instruction *pI, ptx_thread_info *thread,
                        bool maximum) {
  const operand_info &dst = pI->dst();
  const unsigned i_type = pI->get_type();
  const unsigned num_operands = pI->get_num_operands();
  assert(num_operands == 3 || num_operands == 4);
  minmax_modifiers mods = get_minmax_modifiers(pI);
  // Three-input min/max is .f32 only (PTX 8.8, sm_100+); integer,
  // half, packed and f64 forms are two-input only, and .xorsign
  // cannot be specified for the three-input operation. Previously
  // integer forms silently dropped the third input and the other
  // float forms executed a form PTX does not define.
  if (num_operands == 4) {
    const unsigned ptx_target = thread->get_ptx_version().target();
    if (ptx_target < 100) {
      fprintf(stderr,
              "GPGPU-Sim PTX: ERROR ** three-input %s requires sm_100 or "
              "higher (target sm_%u, fail-closed): %s\n",
              maximum ? "max" : "min", ptx_target, pI->to_string().c_str());
      abort();
    }
    if (i_type != F32_TYPE) {
      fprintf(stderr,
              "GPGPU-Sim PTX: ERROR ** three-input %s is .f32 only "
              "(fail-closed): %s\n",
              maximum ? "max" : "min", pI->to_string().c_str());
      abort();
    }
    if (mods.xorsign) {
      fprintf(stderr,
              "GPGPU-Sim PTX: ERROR ** three-input %s.xorsign.f32 is "
              "illegal (fail-closed): %s\n",
              maximum ? "max" : "min", pI->to_string().c_str());
      abort();
    }
    if (pI->relu_mode()) {
      fprintf(stderr,
              "GPGPU-Sim PTX: ERROR ** three-input %s.relu.f32 is "
              "illegal (fail-closed): %s\n",
              maximum ? "max" : "min", pI->to_string().c_str());
      abort();
    }
  } else if (pI->relu_mode() && i_type != S32_TYPE && i_type != S16X2_TYPE &&
             i_type != S8X4_TYPE) {
    fprintf(stderr,
            "GPGPU-Sim PTX: ERROR ** .relu on %s requires .s32/.s16x2/.s8x4 "
            "(fail-closed): %s\n",
            maximum ? "max" : "min", pI->to_string().c_str());
    abort();
  }

  ptx_reg_t a = thread->get_operand_value(pI->src1(), dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(pI->src2(), dst, i_type, thread, 1);
  ptx_reg_t c = b;
  if (num_operands == 4)
    c = thread->get_operand_value(pI->src3(), dst, i_type, thread, 1);

  ptx_reg_t d;
  d.u64 = 0;
  switch (i_type) {
    case U16_TYPE:
      d.u16 = maximum ? MY_MAX_I(a.u16, b.u16) : MY_MIN_I(a.u16, b.u16);
      break;
    case U16X2_TYPE:
      d.u32 = packed16x2_minmax(a.u32, b.u32, false, maximum, false);
      break;
    case S16X2_TYPE:
      d.u32 = packed16x2_minmax(a.u32, b.u32, true, maximum, pI->relu_mode());
      break;
    case U8X4_TYPE:
      d.u32 = packed8x4_minmax(a.u32, b.u32, false, maximum, false);
      break;
    case S8X4_TYPE:
      d.u32 = packed8x4_minmax(a.u32, b.u32, true, maximum, pI->relu_mode());
      break;
    case U32_TYPE:
      d.u32 = maximum ? MY_MAX_I(a.u32, b.u32) : MY_MIN_I(a.u32, b.u32);
      break;
    case U64_TYPE:
      d.u64 = maximum ? MY_MAX_I(a.u64, b.u64) : MY_MIN_I(a.u64, b.u64);
      break;
    case S16_TYPE:
      d.s16 = maximum ? MY_MAX_I(a.s16, b.s16) : MY_MIN_I(a.s16, b.s16);
      break;
    case S32_TYPE:
      d.s32 = maximum ? MY_MAX_I(a.s32, b.s32) : MY_MIN_I(a.s32, b.s32);
      if (pI->relu_mode() && d.s32 < 0) d.s32 = 0;
      break;
    case S64_TYPE:
      d.s64 = maximum ? MY_MAX_I(a.s64, b.s64) : MY_MIN_I(a.s64, b.s64);
      break;
    case F32_TYPE: {
      uint32_t r = minmax_f32_bits(a.u32, b.u32, maximum, mods);
      if (num_operands == 4) r = minmax_f32_bits(r, c.u32, maximum, mods);
      d.u32 = r;
      break;
    }
    case F32X2_TYPE: {
      uint32_t lo = minmax_f32_bits(static_cast<uint32_t>(a.u64),
                                    static_cast<uint32_t>(b.u64), maximum,
                                    mods);
      uint32_t hi = minmax_f32_bits(static_cast<uint32_t>(a.u64 >> 32),
                                    static_cast<uint32_t>(b.u64 >> 32),
                                    maximum, mods);
      if (num_operands == 4) {
        lo = minmax_f32_bits(lo, static_cast<uint32_t>(c.u64), maximum, mods);
        hi = minmax_f32_bits(hi, static_cast<uint32_t>(c.u64 >> 32), maximum,
                             mods);
      }
      d.u64 = (static_cast<uint64_t>(hi) << 32) | lo;
      break;
    }
    case F64_TYPE:
    case FF64_TYPE: {
      uint64_t r = minmax_f64_bits(a.u64, b.u64, maximum, mods);
      if (num_operands == 4) r = minmax_f64_bits(r, c.u64, maximum, mods);
      d.u64 = r;
      break;
    }
    case F16_TYPE:
    case BF16_TYPE: {
      const bool bf16 = i_type == BF16_TYPE;
      uint16_t r = bf16 ? minmax_bf16_bits(a.u16, b.u16, maximum, mods)
                        : minmax_f16_bits(a.u16, b.u16, maximum, mods);
      if (num_operands == 4)
        r = bf16 ? minmax_bf16_bits(r, c.u16, maximum, mods)
                 : minmax_f16_bits(r, c.u16, maximum, mods);
      d.u16 = r;
      break;
    }
    case F16X2_TYPE:
    case BF16X2_TYPE: {
      const bool bf16 = i_type == BF16X2_TYPE;
      auto lane = [&](uint16_t x, uint16_t y) {
        return bf16 ? minmax_bf16_bits(x, y, maximum, mods)
                    : minmax_f16_bits(x, y, maximum, mods);
      };
      uint16_t lo = lane(static_cast<uint16_t>(a.u32),
                         static_cast<uint16_t>(b.u32));
      uint16_t hi = lane(static_cast<uint16_t>(a.u32 >> 16),
                         static_cast<uint16_t>(b.u32 >> 16));
      if (num_operands == 4) {
        lo = lane(lo, static_cast<uint16_t>(c.u32));
        hi = lane(hi, static_cast<uint16_t>(c.u32 >> 16));
      }
      d.u32 = (static_cast<uint32_t>(hi) << 16) | lo;
      break;
    }
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }
  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void max_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  minmax_impl(pI, thread, true);
}

void membar_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // handled by timing simulator
}

void min_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  minmax_impl(pI, thread, false);
}

// lop3.b32 d, a, b, c, immLut;
// lop3{.or,.and}.b32 d|p, a, b, c, immLut, q;   (d may be the sink `_`)
// immLut bit ((a_bit<<2)|(b_bit<<1)|c_bit) is the output bit for that input
// combination; equivalently immLut = F(0xF0, 0xCC, 0xAA). With a BoolOp,
// p = (d != 0) BoolOp q.
void lop3_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const unsigned num_operands = pI->get_num_operands();
  assert(pI->get_type() == B32_TYPE);
  assert(num_operands == 5 || num_operands == 6);
  const uint32_t a =
      thread->get_operand_value(pI->src1(), dst, B32_TYPE, thread, 1).u32;
  const uint32_t b =
      thread->get_operand_value(pI->src2(), dst, B32_TYPE, thread, 1).u32;
  const uint32_t c =
      thread->get_operand_value(pI->src3(), dst, B32_TYPE, thread, 1).u32;
  assert(pI->src4().is_literal());
  const uint32_t lut =
      static_cast<uint32_t>(pI->src4().get_literal_value().u64) & 0xffu;

  uint32_t d = 0;
  for (unsigned idx = 0; idx < 8; ++idx) {
    if ((lut >> idx) & 1u) {
      d |= ((idx & 4u) ? a : ~a) & ((idx & 2u) ? b : ~b) &
           ((idx & 1u) ? c : ~c);
    }  }

  if (num_operands == 5) {
    ptx_reg_t data;
    data.u64 = d;
    thread->set_operand_value(dst, data, B32_TYPE, thread, pI);
    return;
  }

  bool bool_or = false, bool_and = false;
  for (int option : pI->get_options()) {
    if (option == ATOMIC_OR) bool_or = true;
    if (option == ATOMIC_AND) bool_and = true;
  }
  assert(bool_or != bool_and);
  assert(dst.is_vector() && dst.get_vect_nelem() == 2);
  bool q_true;
  if (pI->src5().is_literal()) {
    q_true = pI->src5().get_literal_value().u64 != 0;
  } else {
    const ptx_reg_t q =
        thread->get_operand_value(pI->src5(), dst, PRED_TYPE, thread, 1);
    // Predicate registers store 0 for true, 1 for false (ptxplus zero flag).
    q_true = (!(q.pred & 1u)) != pI->src5().is_neg_pred();
  }
  const bool p_true = bool_or ? ((d != 0) || q_true) : ((d != 0) && q_true);

  ptx_reg_t data;
  data.u64 = d;
  thread->set_reg(dst.vec_symbol(0), data);  // no-op for the `_` sink
  data.u64 = 0;
  data.pred = p_true ? 0 : 1;
  thread->set_reg(dst.vec_symbol(1), data);
}

// dp2a{.lo,.hi}.atype.btype d, a, b, c;
// a holds two 16-bit values, b holds four bytes; .lo selects b bytes 0,1
// and .hi bytes 2,3. Each lane is sign- or zero-extended per its type and
// d = c + a0*b0 + a1*b1 (mod 2^32).
void dp2a_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  assert(pI->get_num_operands() == 4);
  assert(pI->is_lo() != pI->is_hi());
  const int atype = pI->get_type();
  const int btype = pI->get_type2();
  assert(atype == S32_TYPE || atype == U32_TYPE);
  assert(btype == S32_TYPE || btype == U32_TYPE);
  const uint32_t a =
      thread->get_operand_value(pI->src1(), dst, B32_TYPE, thread, 1).u32;
  const uint32_t b =
      thread->get_operand_value(pI->src2(), dst, B32_TYPE, thread, 1).u32;
  const uint32_t c =
      thread->get_operand_value(pI->src3(), dst, B32_TYPE, thread, 1).u32;

  int64_t va[2], vb[2];
  for (int i = 0; i < 2; ++i) {
    const uint32_t half = (a >> (16 * i)) & 0xffffu;
    va[i] = atype == S32_TYPE
                ? static_cast<int64_t>(static_cast<int16_t>(half))
                : static_cast<int64_t>(half);
    const unsigned byte_index = (pI->is_hi() ? 2 : 0) + i;
    const uint32_t byte = (b >> (8 * byte_index)) & 0xffu;
    vb[i] = btype == S32_TYPE
                ? static_cast<int64_t>(static_cast<int8_t>(byte))
                : static_cast<int64_t>(byte);
  }
  ptx_reg_t data;
  data.u64 = static_cast<uint32_t>(static_cast<int64_t>(
      static_cast<int32_t>(c)) + va[0] * vb[0] + va[1] * vb[1]);
  thread->set_operand_value(dst, data, B32_TYPE, thread, pI);
}

// bmsk{.clamp,.wrap}.b32 d, a, b;  -- mask of b ones starting at bit a.
// Semantics transcribed from the PTX ISA so the clamp/wrap overflow cases
// (a or b >= 32, a+b >= 32, b == 0) match exactly.
void bmsk_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  assert(pI->get_type() == B32_TYPE);
  assert(pI->get_num_operands() == 3);
  const uint32_t a =
      thread->get_operand_value(pI->src1(), dst, B32_TYPE, thread, 1).u32;
  const uint32_t b =
      thread->get_operand_value(pI->src2(), dst, B32_TYPE, thread, 1).u32;
  const bool clamp = pI->clamp_mode() == 1;

  const uint32_t a1 = a & 0x1fu;
  uint32_t mask0 = ~0u << a1;
  const uint32_t b1 = b & 0x1fu;
  const uint32_t sum = a1 + b1;
  uint32_t mask1 = sum >= 32 ? 0u : (~0u << sum);
  bool bit_position_overflow = false;
  bool bit_width_overflow = false;
  if (clamp) {
    if (a >= 32) {
      bit_position_overflow = true;
      mask0 = 0;
    }
    if (b >= 32) bit_width_overflow = true;
  }
  if (sum >= 32 || bit_position_overflow || bit_width_overflow) {
    mask1 = 0;
  } else if (b1 == 0) {
    mask1 = ~0u;
  }
  ptx_reg_t data;
  data.u64 = mask0 & ~mask1;
  thread->set_operand_value(dst, data, B32_TYPE, thread, pI);
}

// szext{.clamp,.wrap}.{s32,u32} d, a, b;
// Sign- (.s32) or zero- (.u32) extend the low b bits of a. b == 0 yields 0;
// .clamp with b >= 32 yields a unchanged, .wrap uses b mod 32.
void szext_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const unsigned i_type = pI->get_type();
  assert(i_type == S32_TYPE || i_type == U32_TYPE);
  assert(pI->get_num_operands() == 3);
  const uint32_t a =
      thread->get_operand_value(pI->src1(), dst, B32_TYPE, thread, 1).u32;
  const uint32_t b =
      thread->get_operand_value(pI->src2(), dst, B32_TYPE, thread, 1).u32;
  const bool clamp = pI->clamp_mode() == 1;

  const uint32_t b1 = b & 0x1fu;
  const bool too_large = b >= 32 && clamp;
  const uint32_t mask = too_large ? 0u : (~0u << b1);
  bool sign_bit = false;
  if (b1 != 0 && !too_large && i_type == S32_TYPE) {
    sign_bit = ((a >> (b1 - 1)) & 1u) != 0;
  }
  ptx_reg_t data;
  data.u64 = (a & ~mask) | (sign_bit ? mask : 0u);
  thread->set_operand_value(dst, data, B32_TYPE, thread, pI);
}

// testp.{finite,infinite,number,notanumber,normal,subnormal}.{f32,f64} p, a;
// Zero counts as normal (PTX ISA special case).
void testp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const unsigned i_type = pI->get_type();
  assert(pI->get_num_operands() == 2);
  int op = 0;
  for (int option : pI->get_options()) {
    if (option == FINITE_OPTION || option == INFINITE_OPTION ||
        option == NUMBER_OPTION || option == NOTANUMBER_OPTION ||
        option == NORMAL_OPTION || option == SUBNORMAL_OPTION) {
      assert(op == 0);
      op = option;
    }
  }
  assert(op != 0);

  bool is_zero, is_subnormal, is_infinite, is_nan;
  if (i_type == F32_TYPE) {
    const uint32_t bits =
        thread->get_operand_value(pI->src1(), dst, F32_TYPE, thread, 1).u32;
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    is_zero = exp == 0 && mant == 0;
    is_subnormal = exp == 0 && mant != 0;
    is_infinite = exp == 0xffu && mant == 0;
    is_nan = exp == 0xffu && mant != 0;
  } else if (i_type == F64_TYPE || i_type == FF64_TYPE) {
    const uint64_t bits =
        thread->get_operand_value(pI->src1(), dst, F64_TYPE, thread, 1).u64;
    const uint64_t exp = (bits >> 52) & 0x7ffULL;
    const uint64_t mant = bits & ((1ULL << 52) - 1);
    is_zero = exp == 0 && mant == 0;
    is_subnormal = exp == 0 && mant != 0;
    is_infinite = exp == 0x7ffULL && mant == 0;
    is_nan = exp == 0x7ffULL && mant != 0;
  } else {
    printf("Execution error: type mismatch with instruction\n");
    assert(0);
    return;
  }

  bool result;
  switch (op) {
    case FINITE_OPTION:
      result = !is_infinite && !is_nan;
      break;
    case INFINITE_OPTION:
      result = is_infinite;
      break;
    case NUMBER_OPTION:
      result = !is_nan;
      break;
    case NOTANUMBER_OPTION:
      result = is_nan;
      break;
    case NORMAL_OPTION:
      result = is_zero || (!is_subnormal && !is_infinite && !is_nan);
      break;
    default:  // SUBNORMAL_OPTION
      result = is_subnormal;
      break;
  }
  ptx_reg_t data;
  data.u64 = 0;
  data.pred = result ? 0 : 1;  // 0 = true in the ptxplus encoding
  thread->set_operand_value(dst, data, PRED_TYPE, thread, pI);
}

// nanosleep.u32 a;  -- suspends the thread for roughly a nanoseconds.
// Functional model: no architectural state changes, so this is a no-op;
// timing charges the default single-cycle ALU latency rather than the
// requested sleep duration.
void nanosleep_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  assert(pI->get_type() == U32_TYPE);
  assert(pI->get_num_operands() == 1);
}

void mov_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  unsigned i_type = pI->get_type();
  assert(src1.is_param_local() == 0);

  if (i_type == B64_TYPE && pI->get_num_operands() == 3 &&
      !src1.is_vector() && pI->src2().is_literal()) {
    ptx_reg_t lo = thread->get_operand_value(src1, dst, B32_TYPE, thread, 1);
    ptx_reg_t hi = pI->src2().get_literal_value();
    data.u64 = (lo.u32 & 0xffffffffull) | ((hi.u64 & 0xffffffffull) << 32);
    thread->set_operand_value(dst, data, i_type, thread, pI);
    return;
  }

  if (i_type == BB128_TYPE && (src1.is_vector() || dst.is_vector())) {
    if (src1.is_vector() && !dst.is_vector()) {
      ptx_reg_t packed;
      const unsigned nelem = src1.get_vect_nelem();
      if (nelem == 2) {
        ptx_reg_t halves[2];
        thread->get_vector_operand_values(src1, halves, 2);
        packed.u128.lowest = halves[0].u32;
        packed.u128.low = static_cast<uint32_t>(halves[0].u64 >> 32);
        packed.u128.high = halves[1].u32;
        packed.u128.highest = static_cast<uint32_t>(halves[1].u64 >> 32);
      } else if (nelem == 4) {
        ptx_reg_t words[4];
        thread->get_vector_operand_values(src1, words, 4);
        packed.u128.lowest = words[0].u32;
        packed.u128.low = words[1].u32;
        packed.u128.high = words[2].u32;
        packed.u128.highest = words[3].u32;
      } else {
        printf("Execution error: mov.b128 pack expects 2 or 4 components\n");
        assert(0);
      }
      thread->set_operand_value(dst, packed, i_type, thread, pI);
      return;
    }
    if (dst.is_vector() && !src1.is_vector()) {
      ptx_reg_t packed =
          thread->get_operand_value(src1, dst, i_type, thread, 1);
      const unsigned nelem = dst.get_vect_nelem();
      if (nelem == 2) {
        ptx_reg_t halves[2];
        halves[0].u64 = packed.u128.lowest |
                        (static_cast<uint64_t>(packed.u128.low) << 32);
        halves[1].u64 = packed.u128.high |
                        (static_cast<uint64_t>(packed.u128.highest) << 32);
        thread->set_vector_operand_values(dst, halves, 2);
      } else if (nelem == 4) {
        ptx_reg_t words[4];
        words[0].u32 = packed.u128.lowest;
        words[1].u32 = packed.u128.low;
        words[2].u32 = packed.u128.high;
        words[3].u32 = packed.u128.highest;
        thread->set_vector_operand_values(dst, words, 4);
      } else {
        printf("Execution error: mov.b128 unpack expects 2 or 4 components\n");
        assert(0);
      }
      return;
    }
    // Vector-to-vector .b128 falls through to the generic path below.
  }

  if ((src1.is_vector() || dst.is_vector()) && (i_type != BB64_TYPE) &&
      (i_type != BB128_TYPE) && (i_type != FF64_TYPE)) {
    // pack or unpack operation
    unsigned nbits_to_move;
    ptx_reg_t tmp_bits;

    switch (pI->get_type()) {
      case B16_TYPE:
        nbits_to_move = 16;
        break;
      case B32_TYPE:
        nbits_to_move = 32;
        break;
      case B64_TYPE:
        nbits_to_move = 64;
        break;
      default:
        printf(
            "Execution error: mov pack/unpack with unsupported type "
            "qualifier\n");
        assert(0);
        break;
    }

    if (src1.is_vector()) {
      unsigned nelem = src1.get_vect_nelem();
      ptx_reg_t v[4];
      thread->get_vector_operand_values(src1, v, nelem);

      unsigned bits_per_src_elem = nbits_to_move / nelem;
      for (unsigned i = 0; i < nelem; i++) {
        switch (bits_per_src_elem) {
          case 8:
            tmp_bits.u64 |= ((unsigned long long)(v[i].u8) << (8 * i));
            break;
          case 16:
            tmp_bits.u64 |= ((unsigned long long)(v[i].u16) << (16 * i));
            break;
          case 32:
            tmp_bits.u64 |= ((unsigned long long)(v[i].u32) << (32 * i));
            break;
          default:
            printf(
                "Execution error: mov pack/unpack with unsupported source/dst "
                "size ratio (src)\n");
            assert(0);
            break;
        }
      }
    } else {
      data = thread->get_operand_value(src1, dst, i_type, thread, 1);

      switch (pI->get_type()) {
        case B16_TYPE:
          tmp_bits.u16 = data.u16;
          break;
        case B32_TYPE:
          tmp_bits.u32 = data.u32;
          break;
        case B64_TYPE:
          tmp_bits.u64 = data.u64;
          break;
        default:
          assert(0);
          break;
      }
    }

    if (dst.is_vector()) {
      unsigned nelem = dst.get_vect_nelem();
      ptx_reg_t v[4];
      unsigned bits_per_dst_elem = nbits_to_move / nelem;
      for (unsigned i = 0; i < nelem; i++) {
        switch (bits_per_dst_elem) {
          case 8:
            v[i].u8 = (tmp_bits.u64 >> (8 * i)) & ((unsigned long long)0xFF);
            break;
          case 16:
            v[i].u16 =
                (tmp_bits.u64 >> (16 * i)) & ((unsigned long long)0xFFFF);
            break;
          case 32:
            v[i].u32 =
                (tmp_bits.u64 >> (32 * i)) & ((unsigned long long)0xFFFFFFFF);
            break;
          default:
            printf(
                "Execution error: mov pack/unpack with unsupported source/dst "
                "size ratio (dst)\n");
            assert(0);
            break;
        }
      }
      thread->set_vector_operand_values(dst, v[0], v[1], v[2], v[3]);
    } else {
      thread->set_operand_value(dst, tmp_bits, i_type, thread, pI);
    }
  } else if (i_type == PRED_TYPE and src1.is_literal() == true) {
    // in ptx, literal input translate to predicate as 0 = false and 1 = true
    // we have adopted the opposite to simplify implementation of zero flags in
    // ptxplus
    data = thread->get_operand_value(src1, dst, i_type, thread, 1);

    ptx_reg_t finaldata;
    finaldata.pred = (data.u32 == 0) ? 1 : 0;  // setting zero-flag in predicate
    thread->set_operand_value(dst, finaldata, i_type, thread, pI);
  } else {
    data = thread->get_operand_value(src1, dst, i_type, thread, 1);

    thread->set_operand_value(dst, data, i_type, thread, pI);
  }
}

void mul24_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);


  src1_data.mask_and(0, 0x00FFFFFF);
  src2_data.mask_and(0, 0x00FFFFFF);

  switch (i_type) {
    case S32_TYPE:
      if (src1_data.get_bit(23)) src1_data.mask_or(0xFFFFFFFF, 0xFF000000);
      if (src2_data.get_bit(23)) src2_data.mask_or(0xFFFFFFFF, 0xFF000000);
      data.s64 = src1_data.s64 * src2_data.s64;
      break;
    case U32_TYPE:
      data.u64 = src1_data.u64 * src2_data.u64;
      break;
    default:
      printf(
          "GPGPU-Sim PTX: Execution error - type mismatch with instruction\n");
      assert(0);
      break;
  }

  if (pI->is_hi()) {
    data.u64 = data.u64 >> 16;
    data.mask_and(0, 0xFFFFFFFF);
  } else if (pI->is_lo()) {
    data.mask_and(0, 0xFFFFFFFF);
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void mul_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  ptx_reg_t d, t;

  unsigned i_type = pI->get_type();
  ptx_reg_t a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t b = thread->get_operand_value(src2, dst, i_type, thread, 1);

  unsigned rounding_mode = pI->rounding_mode();

  switch (i_type) {
    case S16_TYPE:
      t.s32 = ((int)a.s16) * ((int)b.s16);
      if (pI->is_wide())
        d.s32 = t.s32;
      else if (pI->is_hi())
        d.s16 = (t.s32 >> 16);
      else if (pI->is_lo())
        d.s16 = t.s16;
      else
        assert(0);
      break;
    case S32_TYPE:
      t.s64 = ((long long)a.s32) * ((long long)b.s32);
      if (pI->is_wide())
        d.s64 = t.s64;
      else if (pI->is_hi())
        d.s32 = (t.s64 >> 32);
      else if (pI->is_lo())
        d.s32 = t.s32;
      else
        assert(0);
      break;
    case S64_TYPE:
      assert(!pI->is_wide());
      if (pI->is_hi()) {
        const __int128 product = static_cast<__int128>(a.s64) * b.s64;
        d.u64 = static_cast<unsigned __int128>(product) >> 64;
      } else if (pI->is_lo()) {
        // Low bits are identical for signed and unsigned multiplication;
        // unsigned arithmetic also avoids host signed-overflow UB.
        d.u64 = a.u64 * b.u64;
      } else {
        assert(0);
      }
      break;
    case U16_TYPE:
      t.u32 = ((unsigned)a.u16) * ((unsigned)b.u16);
      if (pI->is_wide())
        d.u32 = t.u32;
      else if (pI->is_lo())
        d.u16 = t.u16;
      else if (pI->is_hi())
        d.u16 = (t.u32 >> 16);
      else
        assert(0);
      break;
    case U32_TYPE:
      t.u64 = ((unsigned long long)a.u32) * ((unsigned long long)b.u32);
      if (pI->is_wide())
        d.u64 = t.u64;
      else if (pI->is_lo())
        d.u32 = t.u32;
      else if (pI->is_hi())
        d.u32 = (t.u64 >> 32);
      else
        assert(0);
      break;
    case U64_TYPE:
      assert(!pI->is_wide());
      if (pI->is_hi())
        d.u64 = (static_cast<unsigned __int128>(a.u64) * b.u64) >> 64;
      else if (pI->is_lo())
        d.u64 = a.u64 * b.u64;
      else
        assert(0);
      break;
    case F16_TYPE: {
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }

      d.f16 = a.f16 * b.f16;

      if (pI->saturation_mode()) {
        if (d.f16 < 0)
          d.f16 = 0;
        else if (d.f16 > 1.0f)
          d.f16 = 1.0f;
      }
      fesetround(orig_rm);
      break;
    }
    case F16X2_TYPE: {
      bool ftz = false;
      for (int option : pI->get_options()) ftz |= option == FTZ_OPTION;
      d.u64 = 0;
      d.u32 = f16x2_arith(a.u32, b.u32, f16x2_op::mul, ftz,
                            pI->saturation_mode() != 0, rounding_mode);
      break;
    }
    case BF16_TYPE:
      d.u64 = bf16_arith_result(
          f32_from_bf16_bits(static_cast<uint16_t>(a.u64)) *
              f32_from_bf16_bits(static_cast<uint16_t>(b.u64)),
          pI->saturation_mode() != 0, rounding_mode);
      break;
    case BF16X2_TYPE:
      d.u64 = 0;
      d.u32 = bf16x2_arith(a.u32, b.u32, 0, bf16x2_op::mul,
                            pI->saturation_mode() != 0, rounding_mode);
      break;
    case F32_TYPE: {
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }

      d.f32 = a.f32 * b.f32;
      // Preserve the original rounded product and +0 subtraction, including
      // signed zero. Negating an input would change these semantics.
      if (pI->is_compiler_negated_mul()) d.f32 = 0.0f - d.f32;

      if (pI->saturation_mode()) {
        if (d.f32 < 0)
          d.f32 = 0;
        else if (d.f32 > 1.0f)
          d.f32 = 1.0f;
      }
      fesetround(orig_rm);
      break;
    }
    case F32X2_TYPE: {
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          break;
      }

      uint32_t alo = static_cast<uint32_t>(a.u64 & 0xFFFFFFFFu);
      uint32_t ahi = static_cast<uint32_t>(a.u64 >> 32);
      uint32_t blo = static_cast<uint32_t>(b.u64 & 0xFFFFFFFFu);
      uint32_t bhi = static_cast<uint32_t>(b.u64 >> 32);
      float rlo = f32_from_bits(alo) * f32_from_bits(blo);
      float rhi = f32_from_bits(ahi) * f32_from_bits(bhi);
      if (pI->saturation_mode()) {
        rlo = (rlo < 0.0f) ? 0.0f : (rlo > 1.0f) ? 1.0f : rlo;
        rhi = (rhi < 0.0f) ? 0.0f : (rhi > 1.0f) ? 1.0f : rhi;
      }
      d.u64 = (static_cast<uint64_t>(bits_from_f32(rhi)) << 32) |
              static_cast<uint64_t>(bits_from_f32(rlo));
      fesetround(orig_rm);
      break;
    }
    case F64_TYPE:
    case FF64_TYPE: {
      int orig_rm = fegetround();
      switch (rounding_mode) {
        case RN_OPTION:
          break;
        case RZ_OPTION:
          fesetround(FE_TOWARDZERO);
          break;
        default:
          assert(0);
          break;
      }
      d.f64 = a.f64 * b.f64;
      if (pI->saturation_mode()) {
        if (d.f64 < 0)
          d.f64 = 0;
        else if (d.f64 > 1.0f)
          d.f64 = 1.0;
      }
      fesetround(orig_rm);
      break;
    }
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void neg_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned to_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, to_type, thread, 1);

  switch (to_type) {
    case S8_TYPE:
    case S16_TYPE:
    case S32_TYPE:
    case S64_TYPE:
      data.s64 = 0 - src1_data.s64;
      break;  // seems buggy, but not (just ignore higher bits)
    case U8_TYPE:
    case U16_TYPE:
    case U32_TYPE:
    case U64_TYPE:
      assert(0);
      break;
    case S8X4_TYPE: {
      unsigned result = 0;
      for (unsigned lane = 0; lane < 4; lane++) {
        int v = static_cast<int>((src1_data.u32 >> (8 * lane)) & 0xFFu);
        if (v & 0x80) v -= 0x100;
        result |= (static_cast<unsigned>(-v) & 0xFFu) << (8 * lane);
      }
      data.u32 = result;
      break;
    }
    case S16X2_TYPE: {
      unsigned result = 0;
      for (unsigned lane = 0; lane < 2; lane++) {
        int v = static_cast<int>((src1_data.u32 >> (16 * lane)) & 0xFFFFu);
        if (v & 0x8000) v -= 0x10000;
        result |= (static_cast<unsigned>(-v) & 0xFFFFu) << (16 * lane);
      }
      data.u32 = result;
      break;
    }
    case F16_TYPE:
      data.f16 = 0.0f - src1_data.f16;
      break;  // assert(0); break;
    case BF16_TYPE:
      data.u64 = (src1_data.u64 & 0x7fffu) | (~src1_data.u64 & 0x8000u);
      break;
    case F32_TYPE:
      data.f32 = 0.0f - src1_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = 0.0f - src1_data.f64;
      break;
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, to_type, thread, pI);
}

// nandn bitwise negates second operand then bitwise nands with the first
// operand
void nandn_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = (~src1_data.pred & src2_data.pred);
  else
    data.u64 = ~(src1_data.u64 & ~src2_data.u64);

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

// norn bitwise negates first operand then bitwise ands with the second operand
void norn_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(src1_data.pred & ~(src2_data.pred));
  else
    data.u64 = ~(src1_data.u64) & src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void not_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case PRED_TYPE:
      d.pred = (~(a.pred) & 0x000F);
      break;
    case B16_TYPE:
      d.u16 = ~a.u16;
      break;
    case B32_TYPE:
      d.u32 = ~a.u32;
      break;
    case B64_TYPE:
      d.u64 = ~a.u64;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void or_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(~(src1_data.pred) | ~(src2_data.pred));
  else
    data.u64 = src1_data.u64 | src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void orn_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(~(src1_data.pred) | (src2_data.pred));
  else
    data.u64 = src1_data.u64 | ~src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void pmevent_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Performance-monitor event trigger: no functional effect.
  (void)pI;
  (void)thread;
}
void popc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src = pI->src1();

  unsigned i_type = pI->get_type();
  src_data = thread->get_operand_value(src, dst, i_type, thread, 1);

  switch (i_type) {
    case B32_TYPE: {
      std::bitset<32> mask(src_data.u32);
      data.u32 = mask.count();
    } break;
    case B64_TYPE: {
      std::bitset<64> mask(src_data.u64);
      data.u32 = mask.count();
    } break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}
void istypep_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // istypep.type p, a: true iff a points to an opaque variable of the
  // given type (.texref/.samplerref/.surfref).
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  unsigned i_type = pI->get_type();
  if (i_type != TEXREF_TYPE && i_type != SAMPLERREF_TYPE &&
      i_type != SURFREF_TYPE) {
    printf("Execution error: istypep requires .texref/.samplerref/.surfref\n");
    assert(0);
  }
  const symbol *sym = nullptr;
  if (src1.is_reg()) {
    addr_t addr = thread->get_reg(src1.get_symbol()).u64;
    if (thread->get_symbol_table())
      sym = thread->get_symbol_table()->lookup_by_addr(addr);
  } else if (src1.get_symbol()) {
    sym = src1.get_symbol();
  }
  bool t = false;
  if (sym && sym->type()) {
    const type_info_key &key = sym->type()->get_key();
    t = key.scalar_type() == static_cast<int>(i_type) ||
        (i_type == TEXREF_TYPE && key.is_tex()) ||
        (i_type == SURFREF_TYPE &&
         key.get_memory_space().get_type() == surf_space);
  }
  ptx_reg_t p;
  p.pred = t ? 0 : 1;  // predicate registers store true as 0
  thread->set_reg(dst.get_symbol(), p);
}

void applypriority_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // applypriority{.global}.L2::evict_normal [a], size: cache eviction
  // priority hint for the 128-byte line at a. Functionally a no-op,
  // like prefetch; unsupported forms fail closed.
  bool evict_normal = false;
  for (int option : pI->get_options()) {
    if (option == EVICT_NORMAL_OPTION) evict_normal = true;
  }
  if (!evict_normal || pI->get_num_operands() != 2 ||
      !pI->src1().is_literal() ||
      pI->src1().get_literal_value().u64 != 128) {
    printf(
        "Execution error: applypriority requires .L2::evict_normal with "
        "size 128\n");
    assert(0);
  }
  ptx_reg_t addr =
      thread->get_operand_value(pI->dst(), pI->dst(), B64_TYPE, thread, 1);
  if (addr.u64 % 128 != 0) {
    printf("Execution error: applypriority address must be 128B aligned\n");
    assert(0);
  }
}

void prefetch_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Functional no-op. Prefetch instructions are cache hints; the simulator
  // handles the actual data movement through the load/store/TMA instructions.
}
void prefetchu_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Functional no-op. See prefetch_impl.
}
void discard_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // discard.global.L2 [addr], size; is a cache hint: the addressed lines
  // may be dropped from L2 without writeback of clean data. It has no
  // functional effect on memory contents.
  (void)pI;
  (void)thread;
}

int prmt_mode_present(int mode) {
  int returnval = 0;
  switch (mode) {
    case PRMT_F4E_MODE:
    case PRMT_B4E_MODE:
    case PRMT_RC8_MODE:
    case PRMT_RC16_MODE:
    case PRMT_ECL_MODE:
    case PRMT_ECR_MODE:
      returnval = 1;
      break;
    default:
      break;
  }
  return returnval;
}
unsigned read_byte(int mode, int control, int d_sel_index,
                   unsigned long long value) {
  int byte_index = 0;
  int prmt_f4e_mode[4][4] = {
      {0, 1, 2, 3}, {1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}};
  int prmt_b4e_mode[4][4] = {
      {0, 7, 6, 5}, {1, 0, 7, 6}, {2, 1, 0, 7}, {3, 2, 1, 0}};
  int prmt_rc8_mode[4][4] = {
      {0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}};
  int prmt_ecl_mode[4][4] = {
      {0, 1, 2, 3}, {1, 1, 2, 3}, {2, 2, 2, 3}, {3, 3, 3, 3}};
  int prmt_ecr_mode[4][4] = {
      {0, 0, 0, 0}, {0, 1, 1, 1}, {0, 1, 2, 2}, {0, 1, 2, 3}};
  int prmt_rc16_mode[4][4] = {
      {0, 1, 0, 1}, {2, 3, 2, 3}, {0, 1, 0, 1}, {2, 3, 2, 3}};

  if (!prmt_mode_present(mode)) {
    // The low three bits of the selection value pick one of the eight
    // source bytes; the high bit replicates that byte's sign bit over
    // the whole destination byte instead of copying the byte.
    byte_index = control & 0x7;
    unsigned byte_value = (value >> (8 * byte_index)) & 0xff;
    if (control & 0x8) byte_value = (byte_value & 0x80) ? 0xff : 0x00;
    return (byte_value << 8 * d_sel_index);
  }
  switch (mode) {
    case PRMT_F4E_MODE:
      byte_index = prmt_f4e_mode[control][d_sel_index];
      break;
    case PRMT_B4E_MODE:
      byte_index = prmt_b4e_mode[control][d_sel_index];
      break;
    case PRMT_RC8_MODE:
      byte_index = prmt_rc8_mode[control][d_sel_index];
      break;
    case PRMT_ECL_MODE:
      byte_index = prmt_ecl_mode[control][d_sel_index];
      break;
    case PRMT_ECR_MODE:
      byte_index = prmt_ecr_mode[control][d_sel_index];
      break;
    case PRMT_RC16_MODE:
      byte_index = prmt_rc16_mode[control][d_sel_index];
      break;
    default:
      assert(false);
  }
  unsigned byte_value = (value >> (8 * byte_index)) & 0xff;
  return (byte_value << 8 * d_sel_index);
}

void prmt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, src3_data, tmpdata, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  unsigned mode = pI->prmt_op();
  unsigned i_type = pI->get_type();

  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);
  src3_data = thread->get_operand_value(src3, dst, i_type, thread, 1);

  // The eight source bytes are src1 in the low half and src2 in the
  // high half. Both operands are .b32 bit patterns, so they are
  // zero-extended into the 64-bit pool; sign-extending src1 would
  // overwrite the src2 byte lanes with 0xff whenever src1 is negative.
  tmpdata.u64 = static_cast<unsigned long long>(src1_data.u32) |
                (static_cast<unsigned long long>(src2_data.u32) << 32);
  int ctl[4];

  if (!prmt_mode_present(mode)) {
    ctl[0] = (src3_data.u32 >> 0) & 0xf;
    ctl[1] = (src3_data.u32 >> 4) & 0xf;
    ctl[2] = (src3_data.u32 >> 8) & 0xf;
    ctl[3] = (src3_data.u32 >> 12) & 0xf;
  } else {
    ctl[0] = ctl[1] = ctl[2] = ctl[3] = (src3_data.u32 >> 0) & 0x3;
  }

  data.u32 = 0;
  data.u32 = data.u32 | read_byte(mode, ctl[0], 0, tmpdata.u64);
  data.u32 = data.u32 | read_byte(mode, ctl[1], 1, tmpdata.u64);
  data.u32 = data.u32 | read_byte(mode, ctl[2], 2, tmpdata.u64);
  data.u32 = data.u32 | read_byte(mode, ctl[3], 3, tmpdata.u64);

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void rcp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      data.f32 = 1.0f / src1_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = 1.0f / src1_data.f64;
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void red_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // SYNTAX
  // red{.sem}{.scope}.space.operation.type [a], b;
  // Like atom without the returned old value (including the
  // .noftz/.v2.f32 add/min/max forms); the read-modify-write runs in
  // red_callback when the memory request completes.
  reject_unsupported_atom_red(pI, true);
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);

  const operand_info &addr = pI->dst();
  unsigned i_type = pI->get_type();
  ptx_reg_t addr_data;
  addr_data = thread->get_operand_value(addr, addr, i_type, thread, 1);
  addr_t effective_address = addr_data.u64;

  if (space == undefined_space) space = generic_space;
  if (space == shared_space && effective_address < SHARED_GENERIC_START)
    effective_address &= 0x00000000FFFFFFFFULL;
  memory_space *mem = NULL;
  decode_space(space, thread, addr, mem, effective_address);
  (void)mem;
  assert(space == global_space || space == shared_space);

  if (thread->m_dsm_remote) {
    auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
    if (!flash_gpgpu_sim::dsm_fabric_enabled(core)) {
      flash_gpgpu_sim::abort_dsm_disabled("red", thread->get_hw_sid(),
                                          effective_address);
    }
    thread->m_dsm_offset = effective_address;
    // Timing-only identity fabric op: red_callback performs the actual
    // RMW (all ops/types, incl. red.async mbarrier completion) on the
    // owner CTA window resolved by decode_space, so the callback must
    // not be suppressed as it is for fabric atom.add.
    size_t red_size;
    int red_t;
    type_info_key::type_decode(i_type, red_size, red_t);
    const uint64_t zero = 0;
    dsm_note_fabric(thread, pI, flash_gpgpu_sim::dsm_op_kind::atom_add,
                    &zero, red_size / 8, false);
  }

  thread->m_last_effective_address = effective_address;
  thread->m_last_memory_space = space;
  thread->m_last_dram_callback.function = red_callback;
  thread->m_last_dram_callback.instruction = pI;
}

void rem_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case S32_TYPE:
      data.s32 = src1_data.s32 % src2_data.s32;
      break;
    case S64_TYPE:
      data.s64 = src1_data.s64 % src2_data.s64;
      break;
    case U32_TYPE:
      data.u32 = src1_data.u32 % src2_data.u32;
      break;
    case U64_TYPE:
      data.u64 = src1_data.u64 % src2_data.u64;
      break;
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void ret_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  bool empty = thread->callstack_pop();
  if (empty) {
    thread->set_done();
    thread->exitCore();
    thread->registerExit();
  }
}

// Ptxplus version of ret instruction.
void retp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  bool empty = thread->callstack_pop_plus();
  if (empty) {
    thread->set_done();
    thread->exitCore();
    thread->registerExit();
  }
}

void rsqrt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      // PTX ISA rsqrt.approx: NaN or negative input -> canonical qNaN;
      // +/-0 -> -/+Inf following the sign bit.
      if (isnan(a.f32) || a.f32 < 0) {
        d.u64 = 0x7fc00000ULL;  // canonical qNaN
      } else if (a.f32 == 0) {
        d.u64 = signbit(a.f32) ? 0xff800000ULL : 0x7f800000ULL;
      } else
        d.f32 = cuda_math::__internal_accurate_fdividef(1.0f, sqrtf(a.f32));
      break;
    case F64_TYPE:
    case FF64_TYPE:
      if (isnan(a.f64) || a.f64 < 0) {
        d.u64 = 0x7ff8000000000000ULL;  // canonical qNaN
      } else if (a.f64 == 0) {
        d.u64 = signbit(a.f64) ? 0xfff0000000000000ULL
                               : 0x7ff0000000000000ULL;
      } else
        d.f64 = 1.0 / sqrt(a.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

#define SAD(d, a, b, c) d = c + ((a < b) ? (b - a) : (a - b))

void sad_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, c, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  switch (i_type) {
    case U16_TYPE:
      SAD(d.u16, a.u16, b.u16, c.u16);
      break;
    case U32_TYPE:
      SAD(d.u32, a.u32, b.u32, c.u32);
      break;
    case U64_TYPE:
      SAD(d.u64, a.u64, b.u64, c.u64);
      break;
    case S16_TYPE:
      SAD(d.s16, a.s16, b.s16, c.s16);
      break;
    case S32_TYPE:
      SAD(d.s32, a.s32, b.s32, c.s32);
      break;
    case S64_TYPE:
      SAD(d.s64, a.s64, b.s64, c.s64);
      break;
    case F32_TYPE:
      SAD(d.f32, a.f32, b.f32, c.f32);
      break;
    case F64_TYPE:
    case FF64_TYPE:
      SAD(d.f64, a.f64, b.f64, c.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void selp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  ptx_reg_t a, b, c, d;

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  // predicate value was changed so the lowest bit being set means the zero flag
  // is set. As a result, the value of c.pred must be inverted to get proper
  // behavior
  d = (!(c.pred & 0x0001)) ? a : b;

  thread->set_operand_value(dst, d, PRED_TYPE, thread, pI);
}

bool isFloat(int type) {
  switch (type) {
    case F16_TYPE:
    case F32_TYPE:
    case F64_TYPE:
    case FF64_TYPE:
      return true;
    default:
      return false;
  }
}

bool CmpOp(int type, ptx_reg_t a, ptx_reg_t b, unsigned cmpop) {
  bool t = false;

  switch (type) {
    case B16_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u16 == b.u16);
          break;
        case NE_OPTION:
          t = (a.u16 != b.u16);
          break;
        default:
          assert(0);
      }
      break;

    case B32_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u32 == b.u32);
          break;
        case NE_OPTION:
          t = (a.u32 != b.u32);
          break;
        default:
          assert(0);
      }
      break;
    case B64_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u64 == b.u64);
          break;
        case NE_OPTION:
          t = (a.u64 != b.u64);
          break;
        default:
          assert(0);
      }
      break;
    case S8_TYPE:
    case S16_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.s16 == b.s16);
          break;
        case NE_OPTION:
          t = (a.s16 != b.s16);
          break;
        case LT_OPTION:
          t = (a.s16 < b.s16);
          break;
        case LE_OPTION:
          t = (a.s16 <= b.s16);
          break;
        case GT_OPTION:
          t = (a.s16 > b.s16);
          break;
        case GE_OPTION:
          t = (a.s16 >= b.s16);
          break;
        default:
          assert(0);
      }
      break;
    case S32_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.s32 == b.s32);
          break;
        case NE_OPTION:
          t = (a.s32 != b.s32);
          break;
        case LT_OPTION:
          t = (a.s32 < b.s32);
          break;
        case LE_OPTION:
          t = (a.s32 <= b.s32);
          break;
        case GT_OPTION:
          t = (a.s32 > b.s32);
          break;
        case GE_OPTION:
          t = (a.s32 >= b.s32);
          break;
        default:
          assert(0);
      }
      break;
    case S64_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.s64 == b.s64);
          break;
        case NE_OPTION:
          t = (a.s64 != b.s64);
          break;
        case LT_OPTION:
          t = (a.s64 < b.s64);
          break;
        case LE_OPTION:
          t = (a.s64 <= b.s64);
          break;
        case GT_OPTION:
          t = (a.s64 > b.s64);
          break;
        case GE_OPTION:
          t = (a.s64 >= b.s64);
          break;
        default:
          assert(0);
      }
      break;
    case U8_TYPE:
    case U16_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u16 == b.u16);
          break;
        case NE_OPTION:
          t = (a.u16 != b.u16);
          break;
        case LT_OPTION:
          t = (a.u16 < b.u16);
          break;
        case LE_OPTION:
          t = (a.u16 <= b.u16);
          break;
        case GT_OPTION:
          t = (a.u16 > b.u16);
          break;
        case GE_OPTION:
          t = (a.u16 >= b.u16);
          break;
        case LO_OPTION:
          t = (a.u16 < b.u16);
          break;
        case LS_OPTION:
          t = (a.u16 <= b.u16);
          break;
        case HI_OPTION:
          t = (a.u16 > b.u16);
          break;
        case HS_OPTION:
          t = (a.u16 >= b.u16);
          break;
        default:
          assert(0);
      }
      break;
    case U32_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u32 == b.u32);
          break;
        case NE_OPTION:
          t = (a.u32 != b.u32);
          break;
        case LT_OPTION:
          t = (a.u32 < b.u32);
          break;
        case LE_OPTION:
          t = (a.u32 <= b.u32);
          break;
        case GT_OPTION:
          t = (a.u32 > b.u32);
          break;
        case GE_OPTION:
          t = (a.u32 >= b.u32);
          break;
        case LO_OPTION:
          t = (a.u32 < b.u32);
          break;
        case LS_OPTION:
          t = (a.u32 <= b.u32);
          break;
        case HI_OPTION:
          t = (a.u32 > b.u32);
          break;
        case HS_OPTION:
          t = (a.u32 >= b.u32);
          break;
        default:
          assert(0);
      }
      break;
    case U64_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.u64 == b.u64);
          break;
        case NE_OPTION:
          t = (a.u64 != b.u64);
          break;
        case LT_OPTION:
          t = (a.u64 < b.u64);
          break;
        case LE_OPTION:
          t = (a.u64 <= b.u64);
          break;
        case GT_OPTION:
          t = (a.u64 > b.u64);
          break;
        case GE_OPTION:
          t = (a.u64 >= b.u64);
          break;
        case LO_OPTION:
          t = (a.u64 < b.u64);
          break;
        case LS_OPTION:
          t = (a.u64 <= b.u64);
          break;
        case HI_OPTION:
          t = (a.u64 > b.u64);
          break;
        case HS_OPTION:
          t = (a.u64 >= b.u64);
          break;
        default:
          assert(0);
      }
      break;
    case F16_TYPE:
      assert(0);
      break;
    case F32_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.f32 == b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case NE_OPTION:
          t = (a.f32 != b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case LT_OPTION:
          t = (a.f32 < b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case LE_OPTION:
          t = (a.f32 <= b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case GT_OPTION:
          t = (a.f32 > b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case GE_OPTION:
          t = (a.f32 >= b.f32) && !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case EQU_OPTION:
          t = (a.f32 == b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case NEU_OPTION:
          t = (a.f32 != b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case LTU_OPTION:
          t = (a.f32 < b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case LEU_OPTION:
          t = (a.f32 <= b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case GTU_OPTION:
          t = (a.f32 > b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case GEU_OPTION:
          t = (a.f32 >= b.f32) || isNaN(a.f32) || isNaN(b.f32);
          break;
        case NUM_OPTION:
          t = !isNaN(a.f32) && !isNaN(b.f32);
          break;
        case NAN_OPTION:
          t = isNaN(a.f32) || isNaN(b.f32);
          break;
        default:
          assert(0);
      }
      break;
    case F64_TYPE:
    case FF64_TYPE:
      switch (cmpop) {
        case EQ_OPTION:
          t = (a.f64 == b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case NE_OPTION:
          t = (a.f64 != b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case LT_OPTION:
          t = (a.f64 < b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case LE_OPTION:
          t = (a.f64 <= b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case GT_OPTION:
          t = (a.f64 > b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case GE_OPTION:
          t = (a.f64 >= b.f64) && !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case EQU_OPTION:
          t = (a.f64 == b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case NEU_OPTION:
          t = (a.f64 != b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case LTU_OPTION:
          t = (a.f64 < b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case LEU_OPTION:
          t = (a.f64 <= b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case GTU_OPTION:
          t = (a.f64 > b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case GEU_OPTION:
          t = (a.f64 >= b.f64) || isNaN(a.f64) || isNaN(b.f64);
          break;
        case NUM_OPTION:
          t = !isNaN(a.f64) && !isNaN(b.f64);
          break;
        case NAN_OPTION:
          t = isNaN(a.f64) || isNaN(b.f64);
          break;
        default:
          assert(0);
      }
      break;
    default:
      assert(0);
      break;
  }

  return t;
}

void setp_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b;

  int t = 0;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  if (pI->is_compiler_predicate_byte_extract()) {
    assert(dst.is_vector() && dst.get_vect_nelem() == 7);
    assert(src1.is_reg() && src2.is_vector() &&
           src2.get_vect_nelem() == dst.get_vect_nelem());
    const ptx_reg_t source = thread->get_reg(src1.get_symbol());
    for (unsigned i = 0; i < dst.get_vect_nelem(); ++i) {
      assert(src2.vec_is_literal(i));
      const unsigned long long encoded = src2.vec_literal_value(i).u64;
      const unsigned mask = static_cast<unsigned>(encoded);
      const bool compare_equal_to_zero = (encoded & (1ULL << 32)) != 0;
      const bool bit_is_set = (source.u32 & mask) != 0;
      const bool predicate_true =
          compare_equal_to_zero ? !bit_is_set : bit_is_set;
      ptx_reg_t data;
      data.u64 = 0;
      data.pred = predicate_true ? 0 : 1;
      thread->set_reg(dst.vec_symbol(i), data);
    }
    return;
  }

  unsigned type = pI->get_type();
  unsigned cmpop = pI->get_cmpop();
  a = thread->get_operand_value(src1, dst, type, thread, 1);
  b = thread->get_operand_value(src2, dst, type, thread, 1);

  t = CmpOp(type, a, b, cmpop);

  if (pI->get_num_operands() >= 4) {
    // setp.cmp.boolOp.type p, a, b, q;
    const operand_info &src3 = pI->src3();
    const ptx_reg_t q =
        thread->get_operand_value(src3, dst, PRED_TYPE, thread, 1);
    const bool q_value = !(q.pred & 0x0001) ^ src3.is_neg_pred();
    if (ptx_has_option(pI, ATOMIC_AND))
      t = (t != 0) && q_value;
    else if (ptx_has_option(pI, ATOMIC_OR))
      t = (t != 0) || q_value;
    else if (ptx_has_option(pI, ATOMIC_XOR))
      t = (t != 0) ^ q_value;
    else {
      fprintf(stderr, "GPGPU-Sim PTX: setp with predicate operand but no "
                      ".and/.or/.xor\n");
      abort();
    }
  }

  ptx_reg_t data;

  // the way ptxplus handles the zero flag, 1 = false and 0 = true
  data.pred =
      (t ==
       0);  // inverting predicate since ptxplus uses "1" for a set zero flag

  thread->set_operand_value(dst, data, PRED_TYPE, thread, pI);
}

void set_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b;

  int t = 0;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  assert(pI->get_num_operands() <
         4);  // or need to deal with "c" operand / boolOp

  unsigned src_type = pI->get_type2();
  unsigned cmpop = pI->get_cmpop();

  a = thread->get_operand_value(src1, dst, src_type, thread, 1);
  b = thread->get_operand_value(src2, dst, src_type, thread, 1);

  // Take abs of first operand if needed
  if (pI->is_abs()) {
    switch (src_type) {
      case S16_TYPE:
        a.s16 = my_abs(a.s16);
        break;
      case S32_TYPE:
        a.s32 = my_abs(a.s32);
        break;
      case S64_TYPE:
        a.s64 = my_abs(a.s64);
        break;
      case U16_TYPE:
        a.u16 = a.u16;
        break;
      case U32_TYPE:
        a.u32 = my_abs(a.u32);
        break;
      case U64_TYPE:
        a.u64 = my_abs(a.u64);
        break;
      case F32_TYPE:
        a.f32 = my_abs(a.f32);
        break;
      case F64_TYPE:
      case FF64_TYPE:
        a.f64 = my_abs(a.f64);
        break;
      default:
        printf("Execution error: type mismatch with instruction\n");
        assert(0);
        break;
    }
  }

  t = CmpOp(src_type, a, b, cmpop);

  ptx_reg_t data;
  if (isFloat(pI->get_type())) {
    data.f32 = (t != 0) ? 1.0f : 0.0f;
  } else {
    data.u32 = (t != 0) ? 0xFFFFFFFF : 0;
  }

  thread->set_operand_value(dst, data, pI->get_type(), thread, pI);
}


// Snapshot src1 (64-bit) and the active+predicated lane mask for every
// participating lane before any lane writes the (possibly aliasing)
// destination or predicate. Reuses the per-warp-instruction shuffle
// snapshot cache, which core_t resets in execute_warp_inst_t.
static void snapshot_warp_src1(const ptx_instruction *pI, core_t *core,
                               warp_inst_t inst, unsigned tid) {
  if (core->shuffle_sources_valid()) return;
  uint32_t pred_mask = 0;
  for (unsigned lane = 0; lane < core->get_warp_size(); ++lane) {
    core->shuffle_sources()[lane] = 0;
    if (!inst.active(lane)) continue;
    auto *source = core->get_thread_info()[tid + lane];
    if (!source->predicate_allows(*pI)) continue;
    pred_mask |= 1u << lane;
    // dstInfo only steers 128-bit operand handling; a vector destination
    // (match.all mask|pred) would misroute the scalar src1 read, so pass
    // src1 itself in that case.
    const operand_info &dst_info =
        pI->dst().is_vector() ? pI->src1() : pI->dst();
    core->shuffle_sources()[lane] =
        source->get_operand_value(pI->src1(), dst_info, pI->get_type(),
                                  source, 1)
            .u64;
  }
  core->set_shuffle_pred_mask(pred_mask);
  core->mark_shuffle_sources_valid();
}

static unsigned warp_base_tid(core_t *core, warp_inst_t inst) {
  return (core->get_gpu()->is_functional_sim() ? inst.warp_id_func()
                                               : inst.warp_id()) *
         core->get_warp_size();
}

void match_impl(const ptx_instruction *pI, core_t *core, warp_inst_t inst) {
  const unsigned tid = warp_base_tid(core, inst);
  snapshot_warp_src1(pI, core, inst, tid);
  const int lane = inst.current_lane();
  ptx_thread_info *thread = core->get_thread_info()[tid + lane];
  const unsigned membermask =
      thread->get_operand_value(pI->src2(), pI->src2(), U32_TYPE, thread, 1)
          .u32;
  const uint32_t participants = membermask & core->shuffle_pred_mask();
  const uint64_t mine = core->shuffle_sources()[lane];
  const std::list<int> options = pI->get_options();
  const bool all_mode =
      std::find(options.begin(), options.end(), ALL_OPTION) != options.end();

  uint32_t matches = 0;
  for (unsigned peer = 0; peer < core->get_warp_size(); ++peer) {
    if (!(participants & (1u << peer))) continue;
    if (core->shuffle_sources()[peer] == mine) matches |= 1u << peer;
  }

  const operand_info &dst = pI->dst();
  uint32_t result = matches;
  bool all_match = (matches == participants);
  if (all_mode) result = all_match ? participants : 0;
  if (dst.is_vector()) {
    // match.all mask|predicate; PTXPlus predicate 0=true, 1=false,
    // matching shfl_impl. Either element may be the sink "_".
    if (!dst.vector_element_is_sink(0))
      thread->set_reg(dst.vec_symbol(0), result);
    if (!dst.vector_element_is_sink(1)) {
      ptx_reg_t pred;
      pred.pred = all_match ? 0 : 1;
      thread->set_reg(dst.vec_symbol(1), pred);
    }
  } else {
    ptx_reg_t data;
    data.u32 = result;
    thread->set_operand_value(dst, data, U32_TYPE, thread, pI);
  }
}

void shfl_impl(const ptx_instruction *pI, core_t *core, warp_inst_t inst) {
  unsigned i_type = pI->get_type();
  int tid;

  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();

  // Snapshot once, before any lane writes the aliased destination. Each lane
  // still writes its own result in the original dispatch order; predicates,
  // instruction accounting, PC advancement and timing are unchanged.
  if (!core->shuffle_sources_valid()) {
    for (unsigned source_lane = 0; source_lane < core->get_warp_size(); ++source_lane) {
      core->shuffle_sources()[source_lane] = 0;
      if (!inst.active(source_lane)) continue;
      auto *source = core->get_thread_info()[tid + source_lane];
      // Later lanes have not passed ptx_exec_inst's predicate check yet.
      // Do not read an operand belonging to a nonparticipating lane.
      if (!source->predicate_allows(*pI)) continue;
      core->shuffle_sources()[source_lane] =
          source->get_operand_value(pI->src1(), pI->dst(), i_type, source, 1).u32;
    }
    core->mark_shuffle_sources_valid();
  }

  int lane = inst.current_lane();
  ptx_thread_info *thread = core->get_thread_info()[tid + lane];

  const operand_info &dst = pI->dst();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  int bval = (thread->get_operand_value(src2, dst, i_type, thread, 1)).u32;
  int cval = (thread->get_operand_value(src3, dst, i_type, thread, 1)).u32;
  int mask = cval >> 8;
  bval &= 0x1F;
  cval &= 0x1F;

  int maxLane = (lane & mask) | (cval & ~mask);
  int minLane = lane & mask;

  int src_idx;
  unsigned p;
  switch (pI->shfl_op()) {
    case UP_OPTION:
      src_idx = lane - bval;
      p = (src_idx >= maxLane);
      break;
    case DOWN_OPTION:
      src_idx = lane + bval;
      p = (src_idx <= maxLane);
      break;
    case BFLY_OPTION:
      src_idx = lane ^ bval;
      p = (src_idx <= maxLane);
      break;
    case IDX_OPTION:
      src_idx = minLane | (bval & ~mask);
      p = (src_idx <= maxLane);
      break;
    default:
      printf("GPGPU-Sim PTX: ERROR: Invalid shfl option\n");
      assert(0);
      break;
  }
  // copy from own lane
  if (!p) src_idx = lane;

  // copy input from lane src_idx
  ptx_reg_t data;
  if (inst.active(src_idx)) {
    data.u32 = core->shuffle_sources()[src_idx];
  } else {
    printf(
        "GPGPU-Sim PTX: WARNING: shfl input value unpredictable for inactive "
        "threads in a warp\n");
    data.u32 = 0;
  }
  if (dst.is_vector()) {
    ptx_reg_t pred;
    pred.pred = p ? 0 : 1;  // PTXPlus predicate convention: 0=true, 1=false.
    thread->set_reg(dst.vec_symbol(0), data);
    thread->set_reg(dst.vec_symbol(1), pred);
  } else {
    thread->set_operand_value(dst, data, i_type, thread, pI);
  }

  /*
  TODO: deal with predicates appropriately using the following pseudocode:
  if (!isGuardPredicateTrue(src_idx)) {
          printf("GPGPU-Sim PTX: WARNING: shfl input value unpredictable for
  predicated-off threads in a warp\n");
  }
  if (dest predicate selected) data.pred = p;
  */

}

// redux.sync.op.type dst, src, membermask (PTX ISA redux.sync).
// Integer forms: add/min/max on .s32/.u32, and/or/xor on .b32.
// Floating forms: min/max on .f32 with optional .abs (reduce over
// absolute values) and .NaN (any NaN input gives canonical NaN;
// without it NaN inputs are ignored and the result is canonical NaN
// only when every participating input is NaN). +0 orders above -0.
// Only lanes in membermask that are active participate; sources are
// snapshotted before any lane writes an aliased destination, using the
// same snapshot storage as shfl.
void redux_impl(const ptx_instruction *pI, core_t *core, warp_inst_t inst) {
  const unsigned i_type = pI->get_type();
  int tid;
  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * core->get_warp_size();
  else
    tid = inst.warp_id() * core->get_warp_size();

  if (!core->shuffle_sources_valid()) {
    for (unsigned lane = 0; lane < core->get_warp_size(); ++lane) {
      core->shuffle_sources()[lane] = 0;
      if (!inst.active(lane)) continue;
      auto *source = core->get_thread_info()[tid + lane];
      if (!source->predicate_allows(*pI)) continue;
      core->shuffle_sources()[lane] =
          source->get_operand_value(pI->src1(), pI->dst(), i_type, source, 1)
              .u32;
    }
    core->mark_shuffle_sources_valid();
  }

  const int lane = inst.current_lane();
  ptx_thread_info *thread = core->get_thread_info()[tid + lane];
  const uint32_t membermask =
      thread->get_operand_value(pI->src2(), pI->dst(), U32_TYPE, thread, 1)
          .u32;
  const unsigned op = pI->get_atomic();
  bool nan_propagate = false;
  for (int option : pI->get_options())
    nan_propagate |=
        option == REDUX_NAN_OPTION || option == NAN_PROP_OPTION;

  uint32_t result = 0;
  if (i_type == F32_TYPE) {
    assert(op == ATOMIC_MIN || op == ATOMIC_MAX);
    const bool is_max = op == ATOMIC_MAX;
    bool any_nan = false;
    bool have_value = false;
    float best = 0.0f;
    for (unsigned src_lane = 0; src_lane < core->get_warp_size(); ++src_lane) {
      if (!(membermask & (1u << src_lane)) || !inst.active(src_lane))
        continue;
      float v = f32_from_bits(core->shuffle_sources()[src_lane]);
      if (pI->is_abs()) v = std::fabs(v);
      if (std::isnan(v)) {
        any_nan = true;
        continue;
      }
      if (!have_value || (is_max ? v > best : v < best) ||
          (v == best && v == 0.0f &&
           std::signbit(v) != std::signbit(best) &&
           (is_max != std::signbit(v)))) {
        best = v;
        have_value = true;
      }
    }
    if (!have_value || (nan_propagate && any_nan))
      result = 0x7fc00000u;  // canonical NaN
    else
      result = bits_from_f32(best);
  } else {
    bool first = true;
    for (unsigned src_lane = 0; src_lane < core->get_warp_size(); ++src_lane) {
      if (!(membermask & (1u << src_lane)) || !inst.active(src_lane))
        continue;
      const uint32_t v = core->shuffle_sources()[src_lane];
      if (first) {
        result = v;
        first = false;
        continue;
      }
      switch (op) {
        case ATOMIC_ADD: result += v; break;
        case ATOMIC_AND: result &= v; break;
        case ATOMIC_OR: result |= v; break;
        case ATOMIC_XOR: result ^= v; break;
        case ATOMIC_MIN:
          result = i_type == S32_TYPE
                       ? static_cast<uint32_t>(std::min(
                             static_cast<int32_t>(result),
                             static_cast<int32_t>(v)))
                       : std::min(result, v);
          break;
        case ATOMIC_MAX:
          result = i_type == S32_TYPE
                       ? static_cast<uint32_t>(std::max(
                             static_cast<int32_t>(result),
                             static_cast<int32_t>(v)))
                       : std::max(result, v);
          break;
        default: assert(0 && "unsupported redux.sync operation");
      }
    }
    assert(!first && "redux.sync with empty membermask");
  }

  ptx_reg_t data;
  data.u64 = 0;
  data.u32 = result;
  thread->set_operand_value(pI->dst(), data, i_type, thread, pI);
}

void movmatrix_impl(const ptx_instruction *pI, core_t *core, warp_inst_t inst) {
  // movmatrix.sync.aligned.m8n8.trans.b16 d, a
  // Warp-collective transpose of an 8x8 matrix of .b16 elements.
  // Lane L holds row L/4, columns 2*(L%4) (low half) and 2*(L%4)+1
  // (high half) of the source; after the transpose lane L holds
  // column L/4, rows 2*(L%4) (low) and 2*(L%4)+1 (high).
  bool sync = false, aligned = false, m8n8 = false, trans = false;
  for (int option : pI->get_options()) {
    if (option == SYNC_OPTION) sync = true;
    if (option == ALIGNED_OPTION) aligned = true;
    if (option == M8N8_OPTION) m8n8 = true;
    if (option == TRANS_OPTION) trans = true;
  }
  if (!sync || !aligned || !m8n8 || !trans || pI->get_type() != B16_TYPE ||
      pI->get_num_operands() != 2) {
    printf(
        "Execution error: only movmatrix.sync.aligned.m8n8.trans.b16 is "
        "supported\n");
    assert(0);
  }
  unsigned warp_size = core->get_warp_size();
  if (warp_size != 32) {
    printf("Execution error: movmatrix requires a 32-lane warp\n");
    assert(0);
  }
  int tid;
  if (core->get_gpu()->is_functional_sim())
    tid = inst.warp_id_func() * warp_size;
  else
    tid = inst.warp_id() * warp_size;

  // Snapshot every lane's source before any lane writes the possibly
  // aliased destination (same mechanism as shfl).
  if (!core->shuffle_sources_valid()) {
    for (unsigned source_lane = 0; source_lane < warp_size; ++source_lane) {
      core->shuffle_sources()[source_lane] = 0;
      if (!inst.active(source_lane)) continue;
      auto *source = core->get_thread_info()[tid + source_lane];
      if (!source->predicate_allows(*pI)) continue;
      core->shuffle_sources()[source_lane] =
          source->get_operand_value(pI->src1(), pI->dst(), B32_TYPE, source, 1)
              .u32;
    }
    core->mark_shuffle_sources_valid();
  }

  int lane = inst.current_lane();
  ptx_thread_info *thread = core->get_thread_info()[tid + lane];
  // Destination lane L receives elements (row, col) = (2*(L%4), L/4)
  // in its low half and (2*(L%4)+1, L/4) in its high half. Element
  // (r, c) lives in source lane r*4 + c/2, half c%2.
  unsigned col = lane / 4;
  unsigned row_lo = 2 * (lane % 4);
  unsigned src_lo_lane = row_lo * 4 + col / 2;
  unsigned src_hi_lane = (row_lo + 1) * 4 + col / 2;
  if (!inst.active(src_lo_lane) || !inst.active(src_hi_lane)) {
    printf(
        "GPGPU-Sim PTX: WARNING: movmatrix input value unpredictable for "
        "inactive threads in a warp\n");
  }
  uint32_t lo = (core->shuffle_sources()[src_lo_lane] >> ((col % 2) * 16)) &
                0xFFFFu;
  uint32_t hi = (core->shuffle_sources()[src_hi_lane] >> ((col % 2) * 16)) &
                0xFFFFu;
  ptx_reg_t data;
  data.u32 = lo | (hi << 16);
  thread->set_operand_value(pI->dst(), data, B32_TYPE, thread, pI);
}

void shf_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, c, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  // Only b32 is allowed
  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, i_type, thread, 1);

  if (i_type != B32_TYPE)
    printf("Only the b32 data_type is allowed per the ISA\n");

  d.u32 = flash_gpgpu_sim::funnel_shift32(a.u32, b.u32, c.u32,
                                        pI->left_mode(), !pI->clamp_mode());

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void shl_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case B16_TYPE:
    case U16_TYPE:
      if (b.u16 >= 16)
        d.u16 = 0;
      else
        d.u16 = (unsigned short)((a.u16 << b.u16) & 0xFFFF);
      break;
    case B32_TYPE:
    case U32_TYPE:
      if (b.u32 >= 32)
        d.u32 = 0;
      else
        d.u32 = (unsigned)((a.u32 << b.u32) & 0xFFFFFFFF);
      break;
    case B64_TYPE:
    case U64_TYPE:
      if (b.u32 >= 64)
        d.u64 = 0;
      else
        d.u64 = (a.u64 << b.u64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void shr_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, b, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);

  switch (i_type) {
    case U16_TYPE:
    case B16_TYPE:
      if (b.u16 < 16)
        d.u16 = (unsigned short)((a.u16 >> b.u16) & 0xFFFF);
      else
        d.u16 = 0;
      break;
    case U32_TYPE:
    case B32_TYPE:
      if (b.u32 < 32)
        d.u32 = (unsigned)((a.u32 >> b.u32) & 0xFFFFFFFF);
      else
        d.u32 = 0;
      break;
    case U64_TYPE:
    case B64_TYPE:
      if (b.u32 < 64)
        d.u64 = (a.u64 >> b.u64);
      else
        d.u64 = 0;
      break;
    case S16_TYPE:
      if (b.u16 < 16)
        d.s64 = (a.s16 >> b.s16);
      else {
        if (a.s16 < 0) {
          d.s64 = -1;
        } else {
          d.s64 = 0;
        }
      }
      break;
    case S32_TYPE:
      if (b.u32 < 32)
        d.s64 = (a.s32 >> b.s32);
      else {
        if (a.s32 < 0) {
          d.s64 = -1;
        } else {
          d.s64 = 0;
        }
      }
      break;
    case S64_TYPE:
      if (b.u64 < 64)
        d.s64 = (a.s64 >> b.u64);
      else {
        if (a.s64 < 0) {
          if (b.s32 < 0) {
            d.u64 = -1;
            d.s32 = 0;
          } else {
            d.s64 = -1;
          }
        } else {
          d.s64 = 0;
        }
      }
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void sin_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      d.f32 = ptx_has_option(pI, TWO_PI_OPTION)
                  ? sin_cos_2pi_ftz(a.f32, true)
                  : sin(a.f32);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void tanh_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      d.f32 = tanhf(a.f32);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void slct_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();

  ptx_reg_t a, b, c, d;

  unsigned i_type = pI->get_type();
  unsigned c_type = pI->get_type2();
  bool t = false;
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  c = thread->get_operand_value(src3, dst, c_type, thread, 1);

  switch (c_type) {
    case S32_TYPE:
      t = c.s32 >= 0;
      break;
    case F32_TYPE:
      t = c.f32 >= 0;
      break;
    default:
      assert(0);
  }

  switch (i_type) {
    case B16_TYPE:
    case S16_TYPE:
    case U16_TYPE:
      d.u16 = t ? a.u16 : b.u16;
      break;
    case F32_TYPE:
    case B32_TYPE:
    case S32_TYPE:
    case U32_TYPE:
      d.u32 = t ? a.u32 : b.u32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
    case B64_TYPE:
    case S64_TYPE:
    case U64_TYPE:
      d.u64 = t ? a.u64 : b.u64;
      break;
    default:
      assert(0);
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void sqrt_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t a, d;
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();

  unsigned i_type = pI->get_type();
  a = thread->get_operand_value(src1, dst, i_type, thread, 1);

  switch (i_type) {
    case F32_TYPE:
      if (a.f32 < 0)
        d.f32 = nanf("");
      else
        d.f32 = sqrt(a.f32);
      break;
    case F64_TYPE:
    case FF64_TYPE:
      if (a.f64 < 0)
        d.f64 = nan("");
      else
        d.f64 = sqrt(a.f64);
      break;
    default:
      printf("Execution error: type mismatch with instruction\n");
      assert(0);
      break;
  }

  thread->set_operand_value(dst, d, i_type, thread, pI);
}

void sst_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_instruction *cpI = const_cast<ptx_instruction *>(pI);  // constant
  const operand_info &dst = cpI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const operand_info &src3 = pI->src3();
  unsigned type = pI->get_type();
  ptx_reg_t dst_data = thread->get_operand_value(dst, dst, type, thread, 1);
  ptx_reg_t src1_data = thread->get_operand_value(src1, src1, type, thread, 1);
  ptx_reg_t src2_data = thread->get_operand_value(src2, src1, type, thread, 1);
  ptx_reg_t src3_data = thread->get_operand_value(src3, src1, type, thread, 1);
  memory_space_t space = pI->get_space();
  memory_space *mem = NULL;
  addr_t addr =
      src2_data.u32 * 4;  // this assumes sstarr memory starts at address 0
  ptx_cta_info *cta_info = thread->m_cta_info;

  decode_space(space, thread, src1, mem, addr);

  size_t size;
  int t;
  type_info_key::type_decode(type, size, t);

  // store data in sstarr memory
  mem->write(addr, size / 8, &src3_data.s64, thread, pI);

  // sync threads
  cpI->set_bar_id(16);  // use 16 for sst because bar uses an int from 0-15

  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = space;
  thread->m_last_dram_callback.function = bar_callback;
  thread->m_last_dram_callback.instruction = cpI;

  // the last thread that executes loads all of the data back from sstarr memory
  int NUM_THREADS = cta_info->num_threads();
  cta_info->inc_bar_threads();
  if (NUM_THREADS == cta_info->get_bar_threads()) {
    unsigned offset = 0;
    addr = 0;
    ptx_reg_t data;
    float sstarr_fdata[NUM_THREADS];
    signed long long sstarr_ldata[NUM_THREADS];
    // loop through all of the threads
    for (int tid = 0; tid < NUM_THREADS; tid++) {
      data.u64 = 0;
      mem->read(addr + (tid * 4), size / 8, &data.s64);
      sstarr_fdata[tid] = data.f32;
      sstarr_ldata[tid] = data.s64;
    }

    // squeeze the zeros out of the array and store data back into original
    // array
    mem = NULL;
    addr = src1_data.u32;
    space.set_type(global_space);
    decode_space(space, thread, src1, mem, addr);
    // store nonzero entries and indices
    for (int tid = 0; tid < NUM_THREADS; tid++) {
      if (sstarr_fdata[tid] != 0) {
        float ftid = (float)tid;
        mem->write(addr + (offset * 4), size / 8, &sstarr_ldata[tid], thread,
                   pI);
        mem->write(addr + ((NUM_THREADS + offset) * 4), size / 8, &ftid, thread,
                   pI);
        offset++;
      }
    }
    // store the number of nonzero elements in the array
    data = thread->get_operand_value(src1, dst, type, thread, 1);
    data.s64 += 4 * (offset - 1);
    thread->set_operand_value(dst, data, type, thread, pI);

    // fill the rest of the array with zeros (dst should always have a 0 in it)
    while (offset < NUM_THREADS) {
      mem->write(addr + (offset * 4), size / 8, &dst_data.s64, thread, pI);
      offset++;
    }

    cta_info->reset_bar_threads();
    thread->m_last_effective_address = addr + (NUM_THREADS - 1) * 4;
    thread->m_last_memory_space = space;
  }
}

void ssy_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // TODO: add implementation
}

void st_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // st.bulk{.weak}{.shared::cta} [a], size, initval;  (initval must be 0)
  if (ptx_has_option(pI, BULK_OPTION) &&
      !ptx_has_option(pI, BULK_GROUP_OPTION)) {
    const operand_info &dst = pI->dst();
    uint64_t addr =
        thread->get_operand_value(dst, dst, U64_TYPE, thread, 1).u64;
    uint64_t size =
        thread->get_operand_value(pI->src1(), pI->src1(), U64_TYPE, thread, 1)
            .u64;
    uint64_t initval =
        thread->get_operand_value(pI->src2(), pI->src2(), U64_TYPE, thread, 1)
            .u64;
    memory_space_t space = pI->get_space();
    normalize_scoped_shared_space(space, pI);
    memory_space *mem = NULL;
    addr_t eff = (addr_t)addr;
    decode_space(space, thread, dst, mem, eff);
    if (initval != 0 || size == 0 || size % 8 != 0 || size > 16777216 ||
        space != shared_space) {
      printf("GPGPU-Sim ERROR: st.bulk requires shared::cta, size a "
             "nonzero multiple of 8 up to 16777216, initval 0 "
             "(fail-closed)\n");
      fflush(stdout);
      abort();
    }
    std::vector<uint8_t> zeros(size, 0);
    mem->write(eff & 0xFFFFFFFFULL, size, zeros.data(), thread, pI);
    thread->m_last_effective_address = eff;
    thread->m_last_memory_space = space;
    return;
  }
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();  // may be scalar or vector of regs
  unsigned type = pI->get_type();
  ptx_reg_t addr_reg = thread->get_operand_value(dst, dst, type, thread, 1);
  ptx_reg_t data;
  memory_space_t space = pI->get_space();
  normalize_scoped_shared_space(space, pI);
  unsigned vector_spec = pI->get_vector();

  memory_space *mem = NULL;
  // CRITICAL: Use 64-bit address (u64) instead of 32-bit (u32)
  // With GLOBAL_HEAP_START=0xC00000000 and modern GPUs (e.g., RTX 5090 with
  // 170 SMs), generic addresses can exceed 32-bit range. Using u32 here would
  // truncate addresses and cause incorrect memory accesses.
  addr_t addr = addr_reg.u64;

  decode_space(space, thread, dst, mem, addr);

  const bool st_async = ptx_has_option(pI, ASYNC_OPTION);
  const bool st_mmio = ptx_has_option(pI, MMIO_OPTION);
  if (st_mmio && space != global_space) {
    printf("GPGPU-Sim ERROR: st.mmio requires global form (fail-closed)\n");
    fflush(stdout);
    abort();
  }
  if (st_async && !ptx_has_option(pI, TMA_MBAR_COMPLETE_BYTES) &&
      !(ptx_has_option(pI, RELEASE_OPTION) &&
        (ptx_has_option(pI, GPU_OPTION) ||
         ptx_has_option(pI, SYS_OPTION)) &&
        space == global_space)) {
    printf("GPGPU-Sim ERROR: st.async requires "
           ".shared::cluster.mbarrier::complete_tx::bytes or "
           ".release.{gpu,sys} global form (fail-closed)\n");
    fflush(stdout);
    abort();
  }

  size_t size;
  int t;
  type_info_key::type_decode(type, size, t);

  // mask to shared memory address range
  if (space == shared_space) {
    addr &= 0x00000000FFFFFFFF;
  }
  if (thread->m_dsm_remote) thread->m_dsm_offset = addr;

  auto try_dsm_store = [&](const void *bytes, size_t nbytes) -> bool {
    if (dsm_note_fabric(thread, pI, flash_gpgpu_sim::dsm_op_kind::store, bytes,
                        nbytes))
      return true;
    if (thread->m_dsm_remote && nbytes > 0)
      flash_gpgpu_sim::abort_dsm_disabled("store", thread->get_hw_sid(), addr);
    return false;
  };
  
  if (!vector_spec) {
    if (src1.is_vector() && src1.get_vect_nelem() == 1) {
      thread->get_vector_operand_values(src1, &data, 1);
    } else {
      data = thread->get_operand_value(src1, dst, type, thread, 1);
    }
    if (!try_dsm_store(&data.s64, size / 8)) {
      mem->write(addr, size / 8, &data.s64, thread, pI);
    }

    if (type == F32_TYPE) {
      GPPRINTF_INST_EXEC(
          PTX_INST_EXEC, "st: space %p type %s addr %llx data %.3f inst %s\n",
          mem, decode_token(type), addr, data.f32, pI->to_string().c_str());
    } else {
      GPPRINTF_INST_EXEC(
          PTX_INST_EXEC, "st: space %p type %s addr %llx data %llu inst %s\n",
          mem, decode_token(type), addr, data.u64, pI->to_string().c_str());
    }

  } else {
    unsigned vector_width = 0;
    if (vector_spec == V2_TYPE) vector_width = 2;
    if (vector_spec == V3_TYPE) vector_width = 3;
    if (vector_spec == V4_TYPE) vector_width = 4;
    if (vector_spec == V8_TYPE) vector_width = 8;
    assert(vector_width == src1.get_vect_nelem());
    const size_t element_bytes = size / 8;
    // PTX ISA 8.8 256-bit st (.v8.32b / .v4.64b): sm_100+ and global space only.
    if (vector_width * element_bytes == 32) {
      const unsigned ptx_target = thread->get_ptx_version().target();
      if (ptx_target < 100) {
        fprintf(stderr,
                "GPGPU-Sim PTX: ERROR ** 256-bit st requires sm_100 or higher "
                "(target sm_%u, fail-closed): %s\n",
                ptx_target, pI->to_string().c_str());
        abort();
      }
      if (space != global_space) {
        fprintf(stderr,
                "GPGPU-Sim PTX: ERROR ** 256-bit st is only legal on global "
                "state space (fail-closed): %s\n",
                pI->to_string().c_str());
        abort();
      }
    }

    ptx_reg_t values[8] = {};
    thread->get_vector_operand_values(src1, values, vector_width);
    // Preserve the upstream DSM transaction for valid contiguous shared
    // vectors. Sink operands are a global-memory form in PTX 8.8.
    uint8_t buffer[8 * sizeof(uint64_t)] = {};
    for (unsigned i = 0; i < vector_width; ++i)
      memcpy(buffer + i * element_bytes, &values[i].s64, element_bytes);
    if (!try_dsm_store(buffer, vector_width * element_bytes)) {
      for (unsigned i = 0; i < vector_width; ++i) {
        if (src1.vector_element_is_sink(i)) continue;
        mem->write(addr + i * element_bytes, element_bytes, &values[i].s64,
                   thread, pI);
      }
    }
  }
  if (st_async && ptx_has_option(pI, TMA_MBAR_COMPLETE_BYTES)) {
    if (pI->get_num_operands() < 3) {
      printf("GPGPU-Sim ERROR: st.async mbarrier form missing mbarrier "
             "operand (fail-closed)\n");
      fflush(stdout);
      abort();
    }
    const operand_info &mbar = pI->src2();
    uint64_t mbar_addr =
        thread->get_operand_value(mbar, mbar, U64_TYPE, thread, 1).u64;
    unsigned bytes = (unsigned)(size / 8);
    if (vector_spec == V2_TYPE) bytes *= 2;
    if (vector_spec == V4_TYPE) bytes *= 4;
    flash_gpgpu_sim::complete_tx_for_red_async(thread, mbar_addr, bytes);
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = space;
}

void sub_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t data;
  int overflow = 0;
  int carry = 0;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  ptx_reg_t src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  ptx_reg_t src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // performs addition. Sets carry and overflow if needed.
  // the constant is added in during subtraction so the carry bit is set
  // properly.
  switch (i_type) {
    case S8_TYPE:
      data.s64 = (src1_data.s64 & 0xFF) - (src2_data.s64 & 0xFF) + 0x100;
      if (((src1_data.s64 & 0x80) - (src2_data.s64 & 0x80)) != 0) {
        overflow = ((src1_data.s64 & 0x80) - (data.s64 & 0x80)) == 0 ? 0 : 1;
      }
      carry = (data.s32 & 0x100) >> 8;
      break;
    case S16_TYPE:
      data.s64 = (src1_data.s64 & 0xFFFF) - (src2_data.s64 & 0xFFFF) + 0x10000;
      if (((src1_data.s64 & 0x8000) - (src2_data.s64 & 0x8000)) != 0) {
        overflow =
            ((src1_data.s64 & 0x8000) - (data.s64 & 0x8000)) == 0 ? 0 : 1;
      }
      carry = (data.s32 & 0x10000) >> 16;
      break;
    case S32_TYPE:
      data.s64 = (src1_data.s64 & 0xFFFFFFFF) - (src2_data.s64 & 0xFFFFFFFF) +
                 0x100000000;
      if (((src1_data.s64 & 0x80000000) - (src2_data.s64 & 0x80000000)) != 0) {
        overflow = ((src1_data.s64 & 0x80000000) - (data.s64 & 0x80000000)) == 0
                       ? 0
                       : 1;
      }
      carry = ((data.u64) >> 32) & 0x0001;
      break;
    case S64_TYPE:
      data.u64 = src1_data.u64 - src2_data.u64;
      carry = (src1_data.u64 >= src2_data.u64) ? 1 : 0;
      break;
    case B8_TYPE:
    case U8_TYPE:
      data.u64 = (src1_data.u64 & 0xFF) - (src2_data.u64 & 0xFF) + 0x100;
      carry = (data.u64 & 0x100) >> 8;
      break;
    case B16_TYPE:
    case U16_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFF) - (src2_data.u64 & 0xFFFF) + 0x10000;
      carry = (data.u64 & 0x10000) >> 16;
      break;
    case B32_TYPE:
    case U32_TYPE:
      data.u64 = (src1_data.u64 & 0xFFFFFFFF) - (src2_data.u64 & 0xFFFFFFFF) +
                 0x100000000;
      carry = (data.u64 & 0x100000000) >> 32;
      break;
    case B64_TYPE:
    case U64_TYPE:
      data.u64 = src1_data.u64 - src2_data.u64;
      carry = (src1_data.u64 >= src2_data.u64) ? 1 : 0;
      break;
    case F16_TYPE:
      data.f16 = src1_data.f16 - src2_data.f16;
      break;  // assert(0); break;
    case U16X2_TYPE:
    case S16X2_TYPE:
      data.u32 =
          (((src1_data.u32 & 0xFFFFu) - (src2_data.u32 & 0xFFFFu)) &
           0xFFFFu) |
          (((((src1_data.u32 >> 16) & 0xFFFFu) -
             ((src2_data.u32 >> 16) & 0xFFFFu)) &
            0xFFFFu)
           << 16);
      break;
    case U8X4_TYPE:
    case S8X4_TYPE:
      data.u32 = packed8x4_arith(src1_data.u32, src2_data.u32,
                                 i_type == S8X4_TYPE, true,
                                 pI->saturation_mode() != 0);
      break;
    case F16X2_TYPE: {
      bool ftz = false;
      for (int option : pI->get_options()) ftz |= option == FTZ_OPTION;
      data.u64 = 0;
      data.u32 = f16x2_arith(src1_data.u32, src2_data.u32, f16x2_op::sub, ftz,
                               pI->saturation_mode() != 0,
                               pI->rounding_mode());
      break;
    }
    case BF16_TYPE: {
      unsigned rounding_mode = pI->rounding_mode();
      data.u64 = bf16_arith_result(
          f32_from_bf16_bits(static_cast<uint16_t>(src1_data.u64)) -
              f32_from_bf16_bits(static_cast<uint16_t>(src2_data.u64)),
          pI->saturation_mode() != 0, rounding_mode);
      break;
    }
    case BF16X2_TYPE:
      data.u64 = 0;
      data.u32 = bf16x2_arith(src1_data.u32, src2_data.u32, 0,
                              bf16x2_op::sub,
                              pI->saturation_mode() != 0,
                              pI->rounding_mode());
      break;
    case F32X2_TYPE: {
      uint32_t s1lo = static_cast<uint32_t>(src1_data.u64 & 0xFFFFFFFFu);
      uint32_t s1hi = static_cast<uint32_t>(src1_data.u64 >> 32);
      uint32_t s2lo = static_cast<uint32_t>(src2_data.u64 & 0xFFFFFFFFu);
      uint32_t s2hi = static_cast<uint32_t>(src2_data.u64 >> 32);
      uint32_t rlo_b = bits_from_f32(f32_from_bits(s1lo) - f32_from_bits(s2lo));
      uint32_t rhi_b = bits_from_f32(f32_from_bits(s1hi) - f32_from_bits(s2hi));
      data.u64 = (static_cast<uint64_t>(rhi_b) << 32) | static_cast<uint64_t>(rlo_b);
      break;
    }
    case F32_TYPE:
      data.f32 = src1_data.f32 - src2_data.f32;
      break;
    case F64_TYPE:
    case FF64_TYPE:
      data.f64 = src1_data.f64 - src2_data.f64;
      break;
    default:
      assert(0);
      break;
  }

  thread->set_operand_value(dst, data, i_type, thread, pI, overflow, carry);
  ptx_write_carry_if_cc(pI, thread, carry);
}

void nop_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Do nothing
}

void subc_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // subc{.cc}.type d, a, b;  d = a - b - (1 - carry_in)
  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();
  const unsigned i_type = pI->get_type();
  const ptx_reg_t a = thread->get_operand_value(src1, dst, i_type, thread, 1);
  const ptx_reg_t b = thread->get_operand_value(src2, dst, i_type, thread, 1);
  const unsigned borrow = thread->get_carry_flag() ? 0 : 1;
  ptx_reg_t data;
  data.u64 = 0;
  int carry = 0;
  switch (i_type) {
    case S32_TYPE:
    case U32_TYPE: {
      const uint64_t av = (uint32_t)a.u64;
      const uint64_t bv = (uint32_t)b.u64 + borrow;
      data.u64 = (av - bv) & 0xffffffffull;
      carry = (av >= bv) ? 1 : 0;
      break;
    }
    case S64_TYPE:
    case U64_TYPE:
      data.u64 = a.u64 - b.u64 - borrow;
      carry = ((__uint128_t)a.u64 >= (__uint128_t)b.u64 + borrow) ? 1 : 0;
      break;
    default:
      fprintf(stderr, "GPGPU-Sim PTX: subc type %s not supported\n",
              decode_token(i_type));
      abort();
  }
  thread->set_operand_value(dst, data, i_type, thread, pI);
  ptx_write_carry_if_cc(pI, thread, carry);
}
// ---------------------------------------------------------------------------
// Texture and surface objects / references.
//
// PTX surface instructions (suld/sust/sured/suq), texture fetch
// (tex/tld4) and texture query (txq) resolve their first operand
// through the gpgpu_t registry: a register operand holds an opaque
// cudaTextureObject_t/cudaSurfaceObject_t handle created by
// cudaCreateTextureObject/cudaCreateSurfaceObject (or the driver
// equivalents), while a named operand is a legacy .texref/.surfref
// binding.  Backing storage is the cudaArray's device allocation in
// global memory (linear/pitch2D resources synthesize an array view
// over the caller's allocation), so surface stores are visible to
// later texture fetches, plain loads and cudaMemcpyFromArray.
// ---------------------------------------------------------------------------
namespace {

struct ts_view {
  const tex_surf_object *obj;
  const struct cudaArray *array;
  cudaChannelFormatDesc desc;
  int width, height, depth;
  size_t pitch;       // bytes per row
  int texel_bytes;
  int channels;
  addr_t base;
};

int ts_channel_count(const cudaChannelFormatDesc &d) {
  return (d.x ? 1 : 0) + (d.y ? 1 : 0) + (d.z ? 1 : 0) + (d.w ? 1 : 0);
}

// Resource-view formats override the array channel descriptor.
bool ts_view_desc(int format, cudaChannelFormatDesc *desc) {
  struct F { int ch, bits, kind; };
  // cudaResourceViewFormat order; kind: 0 unsigned, 1 signed, 2 float.
  static const F kFormats[] = {
      {0, 0, 0}, {1, 8, 0},  {2, 8, 0},  {4, 8, 0},  {1, 8, 1},
      {2, 8, 1}, {4, 8, 1},  {1, 16, 0}, {2, 16, 0}, {4, 16, 0},
      {1, 16, 1}, {2, 16, 1}, {4, 16, 1}, {1, 32, 0}, {2, 32, 0},
      {4, 32, 0}, {1, 32, 1}, {2, 32, 1}, {4, 32, 1}, {1, 16, 2},
      {2, 16, 2}, {4, 16, 2}, {1, 32, 2}, {2, 32, 2}, {4, 32, 2},
  };
  if (format <= 0 || format >= (int)(sizeof(kFormats) / sizeof(kFormats[0])))
    return false;  // none or block-compressed: keep array descriptor
  const F &f = kFormats[format];
  desc->x = f.bits;
  desc->y = f.ch > 1 ? f.bits : 0;
  desc->z = f.ch > 2 ? f.bits : 0;
  desc->w = f.ch > 3 ? f.bits : 0;
  desc->f = f.kind == 0 ? cudaChannelFormatKindUnsigned
            : f.kind == 1 ? cudaChannelFormatKindSigned
                          : cudaChannelFormatKindFloat;
  return true;
}

const tex_surf_object *ts_resolve(const ptx_instruction *pI,
                                  ptx_thread_info *thread,
                                  const operand_info &op, bool is_surface) {
  gpgpu_t *gpu = thread->get_gpu();
  const tex_surf_object *obj = NULL;
  // Query instructions spell the object as [%rd], which the parser
  // records as a memory operand over the handle register; the other
  // forms carry the handle as a plain register operand.
  if (op.is_reg() ||
      (op.is_memory_operand() && op.get_symbol() &&
       op.get_symbol()->is_reg())) {
    ptx_reg_t v = thread->get_operand_value(op, pI->dst(), B64_TYPE, thread, 1);
    obj = gpu->lookup_tex_surf_object(v.u64);
    if (!obj) {
      // Legacy indirect reference: the register holds the address of
      // the .texref/.surfref symbol.
      symbol *sym = thread->get_symbol_table()->lookup_by_addr(v.u64);
      if (sym) obj = gpu->get_named_tex_surf_object(sym->name());
    }
  } else {
    obj = gpu->get_named_tex_surf_object(op.name());
  }
  if (!obj || !obj->array) {
    printf(
        "GPGPU-Sim PTX: ERROR: %s operand is not a bound %s object or "
        "reference\n",
        g_opcode_string[pI->get_opcode()], is_surface ? "surface" : "texture");
    fflush(stdout);
    abort();
  }
  return obj;
}

ts_view ts_make_view(const tex_surf_object *obj, int level) {
  ts_view v;
  v.obj = obj;
  const struct cudaArray *array = obj->array;
  if (array->levels && array->num_levels > 0) {
    int lv = level;
    if (lv < 0) lv = 0;
    if (lv >= (int)array->num_levels) lv = (int)array->num_levels - 1;
    array = array->levels[lv];
  }
  v.array = array;
  v.desc = array->desc;
  ts_view_desc(obj->view_format, &v.desc);
  v.width = obj->view_width ? (int)obj->view_width : array->width;
  v.height = obj->view_height ? (int)obj->view_height : array->height;
  v.depth = obj->view_depth ? (int)obj->view_depth : array->depth;
  if (v.height <= 0) v.height = 1;
  if (v.depth <= 0) v.depth = 1;
  v.texel_bytes = (v.desc.x + v.desc.y + v.desc.z + v.desc.w) / 8;
  if (v.texel_bytes <= 0) v.texel_bytes = 4;
  v.channels = ts_channel_count(v.desc);
  v.pitch = array->pitch ? array->pitch : (size_t)v.width * v.texel_bytes;
  v.base = array->devPtr ? (addr_t)(size_t)array->devPtr
                         : (addr_t)(unsigned)array->devPtr32;
  return v;
}

int ts_type_bytes(int type) {
  switch (type) {
    case B8_TYPE: case U8_TYPE: case S8_TYPE: return 1;
    case B16_TYPE: case U16_TYPE: case S16_TYPE: case F16_TYPE: return 2;
    case B64_TYPE: case U64_TYPE: case S64_TYPE: case F64_TYPE:
    case FF64_TYPE: return 8;
    default: return 4;
  }
}

// Surface coordinate decode.  x_scale converts the lowest-dimension
// coordinate to bytes: 1 for .b (byte addressing), the texel size
// for formatted .p loads/stores (sample addressing), and the
// reduction type size for sured.p (PTX scales its sample coordinate
// by the .ctype size).  Returns false when the access is out of
// bounds under .zero; aborts on an out-of-bounds .trap, matching a
// hardware trap with no handler.  No surface instruction reports
// bounds through a predicate destination.
bool ts_surface_addr(const ptx_instruction *pI, const ts_view &v,
                     const int32_t coords[4], int access_bytes,
                     int x_scale, addr_t *addr) {
  unsigned geom = pI->dimension();
  // PTX array geometries put the layer first: a1d {layer, x},
  // a2d {layer, x, y}, acube {layer, x, y, face}; cube is {x, y, face}.
  int xi = (geom == GEOM_MODIFIER_A1D || geom == GEOM_MODIFIER_A2D ||
            geom == GEOM_MODIFIER_ACUBE)
               ? 1
               : 0;
  int64_t x_bytes = (int64_t)coords[xi] * x_scale;
  int64_t y = 0, layer = 0;
  switch (geom) {
    case GEOM_MODIFIER_1D: break;
    case GEOM_MODIFIER_2D: y = coords[1]; break;
    case GEOM_MODIFIER_3D: y = coords[1]; layer = coords[2]; break;
    case GEOM_MODIFIER_A1D: layer = coords[0]; break;
    case GEOM_MODIFIER_A2D: layer = coords[0]; y = coords[2]; break;
    case GEOM_MODIFIER_CUBE: y = coords[1]; layer = coords[2]; break;
    case GEOM_MODIFIER_ACUBE:
      layer = coords[3] + 6LL * coords[0];
      y = coords[2];
      break;
    default: y = coords[1]; break;  // no geom modifier: 2D
  }
  int64_t width_bytes = (int64_t)v.width * v.texel_bytes;
  bool oob = x_bytes < 0 || x_bytes + access_bytes > width_bytes || y < 0 ||
             y >= v.height || layer < 0 || layer >= v.depth;
  if (oob) {
    if (pI->boundary_mode() == 1) {  // clamp
      if (x_bytes < 0) x_bytes = 0;
      if (x_bytes + access_bytes > width_bytes)
        x_bytes = width_bytes - access_bytes;
      if (x_bytes < 0) x_bytes = 0;
      y = y < 0 ? 0 : (y >= v.height ? v.height - 1 : y);
      layer = layer < 0 ? 0 : (layer >= v.depth ? v.depth - 1 : layer);
    } else if (pI->boundary_mode() == 2) {
      return false;  // .zero: loads return zero, stores are dropped
    } else {
      printf(
          "GPGPU-Sim PTX: ERROR: surface access out of bounds "
          "(x=%lld y=%lld layer=%lld, extent %dx%dx%d) with .trap "
          "boundary mode\n",
          (long long)x_bytes, (long long)y, (long long)layer, v.width,
          v.height, v.depth);
      fflush(stdout);
      abort();
    }
  }
  *addr = v.base + (addr_t)((layer * v.height + y) * (int64_t)v.pitch +
                            x_bytes);
  return true;
}

void ts_read_coords(const ptx_instruction *pI, ptx_thread_info *thread,
                    const operand_info &op, ptx_reg_t regs[4]) {
  for (int i = 0; i < 4; i++) regs[i].u64 = 0;
  if (op.is_vector()) {
    unsigned n = op.get_vect_nelem();
    if (n > 4) n = 4;
    thread->get_vector_operand_values(op, regs, n);
  } else {
    regs[0] = thread->get_operand_value(op, pI->dst(), S32_TYPE, thread, 1);
  }
}

void ts_write_dst(const ptx_instruction *pI, ptx_thread_info *thread,
                  const operand_info &dst, const ptx_reg_t *values,
                  unsigned nelem) {
  if (dst.is_vector()) {
    thread->set_vector_operand_values(dst, values, nelem);
  } else {
    thread->set_operand_value(dst, values[0], pI->get_type(), thread, pI);
  }
}

unsigned ts_dst_nelem(const operand_info &dst) {
  if (!dst.is_vector()) return 1;
  unsigned n = dst.get_vect_nelem();
  return n > 4 ? 4 : n;
}

// Formatted (.p) surface access converts between 32-bit register
// values and the surface sample format.  The register interpretation
// follows the format kind: f32 for float/normalized formats, u32 for
// unsigned integer, s32 for signed integer.  (Plain unsigned/signed
// channel descriptors are integer formats; normalized formats carry
// their own descriptor kinds.)
bool ts_unsigned_normalized(const ts_view &v) {
  return v.desc.f >= cudaChannelFormatKindUnsignedNormalized8X1 &&
         v.desc.f <= cudaChannelFormatKindUnsignedNormalized16X4;
}

bool ts_signed_normalized(const ts_view &v) {
  return v.desc.f >= cudaChannelFormatKindSignedNormalized8X1 &&
         v.desc.f <= cudaChannelFormatKindSignedNormalized16X4;
}

uint64_t ts_formatted_to_channel(const ts_view &v, int bits,
                                 const ptx_reg_t &value) {
  if (v.desc.f == cudaChannelFormatKindFloat) {
    if (bits == 16) return f16_bits_from_f32(value.f32, RN_OPTION);
    if (bits == 64) {
      double d = value.f32;
      uint64_t raw;
      memcpy(&raw, &d, 8);
      return raw;
    }
    return value.u32;
  }
  if (ts_unsigned_normalized(v)) {
    double f = value.f32;
    if (!(f > 0.0)) f = 0.0;  // also maps NaN to 0
    if (f > 1.0) f = 1.0;
    return (uint64_t)llround(f * (double)((1ULL << bits) - 1));
  }
  if (ts_signed_normalized(v)) {
    double f = value.f32;
    if (!(f >= -1.0)) f = -1.0;
    if (f > 1.0) f = 1.0;
    int64_t scale = (1LL << (bits - 1)) - 1;
    return (uint64_t)(llround(f * (double)scale) &
                      (int64_t)((1ULL << bits) - 1));
  }
  if (v.desc.f == cudaChannelFormatKindSigned) {
    int64_t lo = -(1LL << (bits - 1));
    int64_t hi = (1LL << (bits - 1)) - 1;
    int64_t s = value.s32;
    if (s < lo) s = lo;
    if (s > hi) s = hi;
    return (uint64_t)s & ((1ULL << bits) - 1);
  }
  uint64_t hi = bits >= 32 ? 0xffffffffULL : ((1ULL << bits) - 1);
  return value.u32 > hi ? hi : value.u32;
}

// Inverse conversion for a formatted load.  The destination type
// selects the register interpretation; .b32 takes the format's
// natural interpretation (f32 bits for float/normalized, s32 for
// signed, u32 otherwise).
ptx_reg_t ts_channel_to_formatted(const ts_view &v, int bits, uint64_t raw,
                                  int type) {
  ptx_reg_t result;
  result.u64 = 0;
  double as_float;
  int64_t as_signed;
  uint64_t as_unsigned;
  if (v.desc.f == cudaChannelFormatKindFloat) {
    if (bits == 16) {
      as_float = (double)f32_from_f16_bits((uint16_t)raw);
    } else if (bits == 64) {
      memcpy(&as_float, &raw, 8);
    } else {
      uint32_t u = (uint32_t)raw;
      float f;
      memcpy(&f, &u, 4);
      as_float = f;
    }
    as_signed = (int64_t)as_float;
    as_unsigned = as_float > 0.0 ? (uint64_t)as_float : 0;
  } else if (ts_unsigned_normalized(v)) {
    as_unsigned = raw;
    as_signed = (int64_t)raw;
    as_float = (double)raw / (double)((1ULL << bits) - 1);
  } else if (ts_signed_normalized(v) ||
             v.desc.f == cudaChannelFormatKindSigned) {
    as_signed = bits == 8 ? (int8_t)raw
                : bits == 16 ? (int16_t)raw
                             : (int32_t)raw;
    as_unsigned = (uint64_t)(uint32_t)as_signed;
    as_float = ts_signed_normalized(v)
                   ? std::max(-1.0, (double)as_signed /
                                         (double)((1LL << (bits - 1)) - 1))
                   : (double)as_signed;
  } else {
    as_unsigned = raw;
    as_signed = (int64_t)raw;
    as_float = (double)raw;
  }
  bool float_result =
      type == F32_TYPE ||
      (type == B32_TYPE &&
       (v.desc.f == cudaChannelFormatKindFloat ||
        ts_unsigned_normalized(v) || ts_signed_normalized(v)));
  if (float_result) {
    result.f32 = (float)as_float;
  } else if (type == S32_TYPE ||
             (type == B32_TYPE &&
              v.desc.f == cudaChannelFormatKindSigned)) {
    result.s32 = (int32_t)as_signed;
  } else {
    result.u32 = (uint32_t)as_unsigned;
  }
  return result;
}

}  // namespace

void suld_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->src1(), true);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->src2(), coords);
  int32_t c[4] = {coords[0].s32, coords[1].s32, coords[2].s32, coords[3].s32};
  unsigned nelem = ts_dst_nelem(dst);
  int elem_bytes = ts_type_bytes(pI->get_type());
  ptx_reg_t values[4];
  for (int i = 0; i < 4; i++) values[i].u64 = 0;
  addr_t addr = v.base;
  if (pI->sample_coord()) {
    // Legacy formatted load (suld.p.geom.v4.dtype): modern PTX only
    // has the unformatted suld.b form, but PTX written for older
    // targets still reaches the simulator's own PTX parser.  The x
    // coordinate is a sample offset; each present channel is
    // converted to the destination type and destination elements
    // for absent channels are left unwritten.
    if (dst.is_vector())
      thread->get_vector_operand_values(dst, values, nelem);
    bool in_bounds =
        ts_surface_addr(pI, v, c, v.texel_bytes, v.texel_bytes, &addr);
    if (in_bounds) {
      memory_space *mem = thread->get_global_memory();
      int bits[4] = {v.desc.x, v.desc.y, v.desc.z, v.desc.w};
      size_t offset = 0;
      for (unsigned ch = 0; ch < nelem && ch < 4; ch++) {
        if (!bits[ch]) continue;
        uint64_t raw = 0;
        mem->read(addr + offset, bits[ch] / 8, &raw);
        offset += bits[ch] / 8;
        values[ch] =
            ts_channel_to_formatted(v, bits[ch], raw, pI->get_type());
      }
    } else {
      // .zero boundary: present channels read as zero.
      int bits[4] = {v.desc.x, v.desc.y, v.desc.z, v.desc.w};
      for (unsigned ch = 0; ch < nelem && ch < 4; ch++)
        if (bits[ch]) values[ch].u64 = 0;
    }
  } else {
    // suld.b: unformatted load, x is a byte offset.
    bool in_bounds =
        ts_surface_addr(pI, v, c, (int)nelem * elem_bytes, 1, &addr);
    if (in_bounds) {
      memory_space *mem = thread->get_global_memory();
      for (unsigned i = 0; i < nelem; i++)
        mem->read(addr + i * elem_bytes, elem_bytes, &values[i].u64);
    }
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = surf_space;
  ts_write_dst(pI, thread, dst, values, nelem);
}

void sust_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->dst(), true);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->src1(), coords);
  int32_t c[4] = {coords[0].s32, coords[1].s32, coords[2].s32, coords[3].s32};
  const operand_info &src = pI->src2();
  unsigned nelem = src.is_vector() ? src.get_vect_nelem() : 1;
  if (nelem > 4) nelem = 4;
  int elem_bytes = ts_type_bytes(pI->get_type());
  ptx_reg_t values[4];
  for (int i = 0; i < 4; i++) values[i].u64 = 0;
  if (src.is_vector())
    thread->get_vector_operand_values(src, values, nelem);
  else
    values[0] =
        thread->get_operand_value(src, src, pI->get_type(), thread, 1);
  addr_t addr = v.base;
  if (pI->sample_coord()) {
    // sust.p.geom.vec.b32: formatted store, x is a sample offset.
    // Source elements map to R,G,B,A; elements with no matching
    // surface channel are ignored and each written channel is
    // converted to the surface format.
    bool in_bounds =
        ts_surface_addr(pI, v, c, v.texel_bytes, v.texel_bytes, &addr);
    if (in_bounds) {
      memory_space *mem = thread->get_global_memory();
      int bits[4] = {v.desc.x, v.desc.y, v.desc.z, v.desc.w};
      size_t offset = 0;
      for (unsigned ch = 0; ch < nelem && ch < 4; ch++) {
        if (!bits[ch]) continue;
        uint64_t raw = ts_formatted_to_channel(v, bits[ch], values[ch]);
        mem->write(addr + offset, bits[ch] / 8, &raw, thread, pI);
        offset += bits[ch] / 8;
      }
    }
  } else {
    // sust.b: unformatted store, x is a byte offset.
    bool in_bounds =
        ts_surface_addr(pI, v, c, (int)nelem * elem_bytes, 1, &addr);
    if (in_bounds) {
      memory_space *mem = thread->get_global_memory();
      for (unsigned i = 0; i < nelem; i++)
        mem->write(addr + i * elem_bytes, elem_bytes, &values[i].u64,
                   thread, pI);
    }
  }
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = surf_space;
}

void sured_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->dst(), true);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->src1(), coords);
  int32_t c[4] = {coords[0].s32, coords[1].s32, coords[2].s32, coords[3].s32};
  int type = pI->get_type();
  int elem_bytes = ts_type_bytes(type);
  ptx_reg_t operand =
      thread->get_operand_value(pI->src2(), pI->src2(), type, thread, 1);
  addr_t addr = v.base;
  // sured.b takes a byte x coordinate; sured.p takes a sample x
  // coordinate scaled by the reduction type size (.b32/.b64).
  int x_scale = pI->sample_coord() ? elem_bytes : 1;
  bool in_bounds = ts_surface_addr(pI, v, c, elem_bytes, x_scale, &addr);
  thread->m_last_effective_address = addr;
  thread->m_last_memory_space = surf_space;
  if (!in_bounds) return;
  memory_space *mem = thread->get_global_memory();
  ptx_reg_t old;
  old.u64 = 0;
  mem->read(addr, elem_bytes, &old.u64);
  ptx_reg_t result = old;
  unsigned op = pI->get_atomic();
  // PTX sured types are integer/bit types only (add/min/max on
  // .u32/.s32/.u64/.s64, and/or on .b32); there is no float sured.
  // The float branch below only serves hand-written PTX that the
  // simulator's parser accepts anyway.
  bool is_float = type == F32_TYPE || type == F64_TYPE || type == FF64_TYPE;
  // sured.p's .b32/.b64 data is interpreted as signed or unsigned
  // according to the surface format (SINT vs UINT).
  bool is_signed = type == S32_TYPE || type == S64_TYPE || type == S16_TYPE ||
                   type == S8_TYPE ||
                   (pI->sample_coord() &&
                    v.desc.f == cudaChannelFormatKindSigned);
  if (is_float) {
    double a = type == F32_TYPE ? old.f32 : old.f64;
    double b = type == F32_TYPE ? operand.f32 : operand.f64;
    double r = a;
    switch (op) {
      case ATOMIC_ADD: r = a + b; break;
      case ATOMIC_MIN: r = a < b ? a : b; break;
      case ATOMIC_MAX: r = a > b ? a : b; break;
      case ATOMIC_EXCH: r = b; break;
      default:
        printf("GPGPU-Sim PTX: ERROR: unsupported sured float op\n");
        abort();
    }
    if (type == F32_TYPE) result.f32 = (float)r; else result.f64 = r;
  } else if (elem_bytes == 8) {
    uint64_t a = old.u64, b = operand.u64, r = a;
    switch (op) {
      case ATOMIC_ADD: r = a + b; break;
      case ATOMIC_AND: r = a & b; break;
      case ATOMIC_OR: r = a | b; break;
      case ATOMIC_XOR: r = a ^ b; break;
      case ATOMIC_EXCH: r = b; break;
      case ATOMIC_MIN:
        r = is_signed ? (uint64_t)std::min((int64_t)a, (int64_t)b)
                      : std::min(a, b);
        break;
      case ATOMIC_MAX:
        r = is_signed ? (uint64_t)std::max((int64_t)a, (int64_t)b)
                      : std::max(a, b);
        break;
      case ATOMIC_INC: r = a + 1; break;
      case ATOMIC_DEC: r = a - 1; break;
      default:
        printf("GPGPU-Sim PTX: ERROR: unsupported sured op\n");
        abort();
    }
    result.u64 = r;
  } else {
    uint32_t mask = elem_bytes == 4 ? 0xffffffffu
                    : elem_bytes == 2 ? 0xffffu : 0xffu;
    uint32_t a = old.u32 & mask, b = operand.u32 & mask, r = a;
    auto sign_extend = [&](uint32_t x) -> int32_t {
      if (elem_bytes == 4) return (int32_t)x;
      if (elem_bytes == 2) return (int16_t)x;
      return (int8_t)x;
    };
    switch (op) {
      case ATOMIC_ADD: r = a + b; break;
      case ATOMIC_AND: r = a & b; break;
      case ATOMIC_OR: r = a | b; break;
      case ATOMIC_XOR: r = a ^ b; break;
      case ATOMIC_EXCH: r = b; break;
      case ATOMIC_MIN:
        r = is_signed ? (uint32_t)std::min(sign_extend(a), sign_extend(b))
                      : std::min(a, b);
        break;
      case ATOMIC_MAX:
        r = is_signed ? (uint32_t)std::max(sign_extend(a), sign_extend(b))
                      : std::max(a, b);
        break;
      case ATOMIC_INC: r = a + 1; break;
      case ATOMIC_DEC: r = a - 1; break;
      default:
        printf("GPGPU-Sim PTX: ERROR: unsupported sured op\n");
        abort();
    }
    result.u64 = r & mask;
  }
  mem->write(addr, elem_bytes, &result.u64, thread, pI);
}

namespace {

void ts_query(const ptx_instruction *pI, ptx_thread_info *thread,
                   bool is_surface) {
  const operand_info &dst = pI->dst();
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->src1(), is_surface);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t data;
  data.u64 = 0;
  bool is_float = false;
  switch (pI->query_kind()) {
    case QUERY_WIDTH_OPTION: data.u32 = (unsigned)v.width; break;
    case QUERY_HEIGHT_OPTION: data.u32 = (unsigned)v.height; break;
    case QUERY_DEPTH_OPTION: data.u32 = (unsigned)v.depth; break;
    case QUERY_CHANNEL_DATA_TYPE_OPTION:
      // PTX: 0 = unsigned, 1 = signed, 2 = float.
      data.u32 = v.desc.f == cudaChannelFormatKindUnsigned ? 0
                 : v.desc.f == cudaChannelFormatKindSigned ? 1 : 2;
      break;
    case QUERY_CHANNEL_ORDER_OPTION:
      // PTX: 0 = one channel, 1 = two channels, 2 = four channels.
      data.u32 = v.channels <= 1 ? 0 : v.channels == 2 ? 1 : 2;
      break;
    case QUERY_NORMALIZED_COORDS_OPTION:
      data.u32 = obj->normalized_coords ? 1 : 0;
      break;
    case QUERY_FILTER_MODE_OPTION: data.u32 = (unsigned)obj->filter_mode; break;
    case QUERY_ADDRESS_MODE_0_OPTION:
      data.u32 = (unsigned)obj->address_mode[0];
      break;
    case QUERY_ADDRESS_MODE_1_OPTION:
      data.u32 = (unsigned)obj->address_mode[1];
      break;
    case QUERY_ADDRESS_MODE_2_OPTION:
      data.u32 = (unsigned)obj->address_mode[2];
      break;
    case QUERY_MIPMAP_FILTER_MODE_OPTION:
      data.u32 = (unsigned)obj->mipmap_filter_mode;
      break;
    case QUERY_MAX_ANISOTROPY_OPTION: data.u32 = obj->max_anisotropy; break;
    case QUERY_MIPMAP_LEVEL_CLAMP_OPTION:
    case QUERY_MIN_MIPMAP_LEVEL_CLAMP_OPTION:
      data.f32 = obj->min_mipmap_level_clamp;
      is_float = true;
      break;
    case QUERY_MAX_MIPMAP_LEVEL_CLAMP_OPTION:
      data.f32 = obj->max_mipmap_level_clamp;
      is_float = true;
      break;
    case QUERY_FORCE_UNNORMALIZED_OPTION: data.u32 = 0; break;
    default: data.u32 = 0; break;
  }
  (void)is_float;
  thread->m_last_effective_address = v.base;
  thread->m_last_memory_space = is_surface ? surf_space : tex_space;
  thread->set_operand_value(dst, data, pI->get_type(), thread, pI);
}

}  // namespace

void suq_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ts_query(pI, thread, true);
}

union intfloat {
  int a;
  float b;
};

float reduce_precision(float x, unsigned bits) {
  intfloat tmp;
  tmp.b = x;
  int v = tmp.a;
  int man = v & ((1 << 23) - 1);
  int mask = ((1 << bits) - 1) << (23 - bits);
  int nv = (v & ((-1) - ((1 << 23) - 1))) | (mask & man);
  tmp.a = nv;
  float result = tmp.b;
  return result;
}

unsigned wrap(unsigned x, unsigned y, unsigned mx, unsigned my,
              size_t elem_size) {
  unsigned nx = (mx + x) % mx;
  unsigned ny = (my + y) % my;
  return nx + mx * ny;
}

unsigned clamp(unsigned x, unsigned y, unsigned mx, unsigned my,
               size_t elem_size) {
  unsigned nx = x;
  while (nx >= mx) nx -= elem_size;
  unsigned ny = (y >= my) ? my - 1 : y;
  return nx + mx * ny;
}

typedef unsigned (*texAddr_t)(unsigned x, unsigned y, unsigned mx, unsigned my,
                              size_t elem_size);
float tex_linf_sampling(memory_space *mem, unsigned tex_array_base, int x,
                        int y, unsigned int width, unsigned int height,
                        size_t elem_size, float alpha, float beta,
                        texAddr_t b_lim) {
  float Tij;
  float Ti1j;
  float Tij1;
  float Ti1j1;

  mem->read(tex_array_base + b_lim(x, y, width, height, elem_size), 4, &Tij);
  mem->read(tex_array_base + b_lim(x + elem_size, y, width, height, elem_size),
            4, &Ti1j);
  mem->read(tex_array_base + b_lim(x, y + 1, width, height, elem_size), 4,
            &Tij1);
  mem->read(
      tex_array_base + b_lim(x + elem_size, y + 1, width, height, elem_size), 4,
      &Ti1j1);

  float sample = (1 - alpha) * (1 - beta) * Tij + alpha * (1 - beta) * Ti1j +
                 (1 - alpha) * beta * Tij1 + alpha * beta * Ti1j1;

  return sample;
}

float textureNormalizeElementSigned(int element, int bits) {
  if (bits) {
    int maxN = (1 << bits) - 1;
    // removing upper bits
    element &= maxN;
    // normalizing the number to [-1.0,1.0]
    maxN >>= 1;
    float output = (float)element / maxN;
    if (output < -1.0f) output = -1.0f;
    return output;
  } else {
    return 0.0f;
  }
}

float textureNormalizeElementUnsigned(unsigned int element, int bits) {
  if (bits) {
    unsigned int maxN = (1 << bits) - 1;
    // removing upper bits and normalizing the number to [0.0,1.0]
    return (float)(element & maxN) / maxN;
  } else {
    return 0.0f;
  }
}

void textureNormalizeOutput(const struct cudaChannelFormatDesc &desc,
                            ptx_reg_t &datax, ptx_reg_t &datay,
                            ptx_reg_t &dataz, ptx_reg_t &dataw) {
  if (desc.f == cudaChannelFormatKindSigned) {
    datax.f32 = textureNormalizeElementSigned(datax.s32, desc.x);
    datay.f32 = textureNormalizeElementSigned(datay.s32, desc.y);
    dataz.f32 = textureNormalizeElementSigned(dataz.s32, desc.z);
    dataw.f32 = textureNormalizeElementSigned(dataw.s32, desc.w);
  } else if (desc.f == cudaChannelFormatKindUnsigned) {
    datax.f32 = textureNormalizeElementUnsigned(datax.u32, desc.x);
    datay.f32 = textureNormalizeElementUnsigned(datay.u32, desc.y);
    dataz.f32 = textureNormalizeElementUnsigned(dataz.u32, desc.z);
    dataw.f32 = textureNormalizeElementUnsigned(dataw.u32, desc.w);
  } else {
    assert(0 &&
           "Undefined texture read mode: cudaReadModeNormalizedFloat expect "
           "integer elements");
  }
}

namespace {

// Fetch one texel as raw channel values plus float conversion.
// Returns false for a border-addressed texel (border color applies).
bool ts_fetch_texel(ptx_thread_info *thread, const ts_view &v, int x, int y,
                    int layer, uint64_t raw[4], double flt[4]) {
  for (int i = 0; i < 4; i++) { raw[i] = 0; flt[i] = 0.0; }
  if (x < 0 || x >= v.width || y < 0 || y >= v.height || layer < 0 ||
      layer >= v.depth)
    return false;
  addr_t addr = v.base + (addr_t)(((int64_t)layer * v.height + y) *
                                      (int64_t)v.pitch +
                                  (int64_t)x * v.texel_bytes);
  memory_space *mem = thread->get_global_memory();
  int bits[4] = {v.desc.x, v.desc.y, v.desc.z, v.desc.w};
  size_t offset = 0;
  for (int ch = 0; ch < 4; ch++) {
    if (!bits[ch]) continue;
    int bytes = bits[ch] / 8;
    uint64_t value = 0;
    mem->read(addr + offset, bytes, &value);
    offset += bytes;
    raw[ch] = value;
    if (v.desc.f == cudaChannelFormatKindFloat) {
      if (bits[ch] == 16) {
        uint16_t h = (uint16_t)value;
        flt[ch] = (double)half_float::half(h);
      } else if (bits[ch] == 32) {
        uint32_t u = (uint32_t)value;
        float f;
        memcpy(&f, &u, 4);
        flt[ch] = f;
      } else {
        double d;
        memcpy(&d, &value, 8);
        flt[ch] = d;
      }
    } else if (v.obj->read_mode == 1) {
      // cudaReadModeNormalizedFloat
      if (v.desc.f == cudaChannelFormatKindSigned) {
        int64_t sv = bits[ch] == 8 ? (int8_t)value
                     : bits[ch] == 16 ? (int16_t)value
                                      : (int32_t)value;
        double denom = (double)((1LL << (bits[ch] - 1)) - 1);
        flt[ch] = sv / denom;
        if (flt[ch] < -1.0) flt[ch] = -1.0;
      } else {
        flt[ch] = (double)value / (double)((1ULL << bits[ch]) - 1);
      }
      if (v.obj->sRGB && ch < 3) {
        double c = flt[ch];
        flt[ch] = c <= 0.04045 ? c / 12.92
                               : pow((c + 0.055) / 1.055, 2.4);
      }
    } else {
      flt[ch] = v.desc.f == cudaChannelFormatKindSigned
                    ? (double)(bits[ch] == 8 ? (int8_t)value
                               : bits[ch] == 16 ? (int16_t)value
                                                : (int32_t)value)
                    : (double)value;
    }
  }
  // Missing channels read as 0, except alpha which reads as 1 for
  // normalized-float textures (CUDA texture fetch semantics).
  if (v.obj->read_mode == 1 && !v.desc.w) flt[3] = 1.0;
  return true;
}

// Address-mode transform for one axis.  Returns -1 for border.
int ts_address(int coord, int extent, int mode) {
  if (extent <= 0) return -1;
  switch (mode) {
    case 0: {  // wrap
      int r = coord % extent;
      return r < 0 ? r + extent : r;
    }
    case 2: {  // mirror
      int period = 2 * extent;
      int r = coord % period;
      if (r < 0) r += period;
      return r < extent ? r : period - 1 - r;
    }
    case 3:  // border
      return (coord < 0 || coord >= extent) ? -1 : coord;
    default:  // clamp
      return coord < 0 ? 0 : (coord >= extent ? extent - 1 : coord);
  }
}

void ts_sample_point(ptx_thread_info *thread, const ts_view &v, int x, int y,
                     int layer, uint64_t raw[4], double flt[4]) {
  int ax = ts_address(x, v.width, v.obj->address_mode[0]);
  int ay = ts_address(y, v.height, v.obj->address_mode[1]);
  int az = layer;
  if (v.depth > 1 && layer >= v.depth) az = v.depth - 1;
  if (az < 0) az = 0;
  if (ax < 0 || ay < 0 ||
      !ts_fetch_texel(thread, v, ax, ay, az, raw, flt)) {
    for (int i = 0; i < 4; i++) {
      raw[i] = 0;
      flt[i] = v.obj->border_color[i];
    }
  }
}

// Bilinear (or linear/trilinear handled by caller across levels)
// sample at texel-space coordinates (already denormalized).
void ts_sample_linear(ptx_thread_info *thread, const ts_view &v, double u,
                      double w, int layer, double flt[4]) {
  double fx = u - 0.5, fy = w - 0.5;
  int x0 = (int)floor(fx), y0 = (int)floor(fy);
  double ax = fx - x0, ay = fy - y0;
  if (v.height <= 1) { y0 = 0; ay = 0.0; }
  double acc[4] = {0, 0, 0, 0};
  for (int dy = 0; dy < 2; dy++) {
    for (int dx = 0; dx < 2; dx++) {
      double weight = (dx ? ax : 1.0 - ax) * (dy ? ay : 1.0 - ay);
      if (weight == 0.0) continue;
      uint64_t raw[4];
      double f[4];
      ts_sample_point(thread, v, x0 + dx, y0 + dy, layer, raw, f);
      for (int ch = 0; ch < 4; ch++) acc[ch] += weight * f[ch];
    }
  }
  for (int ch = 0; ch < 4; ch++) flt[ch] = acc[ch];
}

}  // namespace

void tex_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  const operand_info &dst = pI->dst();
  // Operand layout: dst, tex [, sampler], {coords} [, level/bias |
  // {gradx}, {grady}].  A sampler operand (separate sampler state)
  // is accepted; sampling state comes from the texture object, which
  // is where cudaCreateTextureObject recorded it.
  unsigned nops = pI->get_num_operands();
  unsigned coord_idx = 2;
  if (nops > 3 && !pI->operand_lookup(2).is_vector() &&
      pI->operand_lookup(3).is_vector())
    coord_idx = 3;
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->src1(), false);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->operand_lookup(coord_idx), coords);

  unsigned geom = pI->dimension();
  int layer = 0;
  double u = 0, w = 0, z = 0;
  bool int_coords = false;
  {
    std::list<int> types = pI->get_scalar_type();
    int coord_type = types.size() > 1 ? types.back() : F32_TYPE;
    int_coords = coord_type == S32_TYPE || coord_type == U32_TYPE;
  }
  auto coord_f = [&](int i) {
    return int_coords ? (double)coords[i].s32 : (double)coords[i].f32;
  };
  switch (geom) {
    case GEOM_MODIFIER_1D: u = coord_f(0); break;
    case GEOM_MODIFIER_A1D: layer = coords[0].s32; u = coord_f(1); break;
    case GEOM_MODIFIER_3D:
      u = coord_f(0); w = coord_f(1); z = coord_f(2);
      break;
    case GEOM_MODIFIER_A2D:  // {layer, u, v}
      layer = coords[0].s32; u = coord_f(1); w = coord_f(2);
      break;
    case GEOM_MODIFIER_CUBE:
      u = coord_f(0); w = coord_f(1); z = coord_f(2);
      break;
    case GEOM_MODIFIER_ACUBE:  // {layer, dx, dy, dz}
      layer = coords[0].s32;
      u = coord_f(1); w = coord_f(2); z = coord_f(3);
      break;
    default:  // 2D
      u = coord_f(0); w = coord_f(1);
      break;
  }

  // Mipmap level from tex.level / tex.bias / tex.grad.  Bias and
  // gradients have no screen-space derivatives in the functional
  // model; bias shifts the base level and gradient magnitude gives
  // the level directly, both clamped to the object's mip range.
  double level = 0.0;
  ts_view base_view = ts_make_view(obj, 0);
  if (pI->tex_mode() == TEX_LEVEL_OPTION ||
      pI->tex_mode() == TEX_LEVEL_CLAMP_OPTION) {
    if (nops > coord_idx + 1) {
      ptx_reg_t lv = thread->get_operand_value(
          pI->operand_lookup(coord_idx + 1), dst, F32_TYPE, thread, 1);
      level = lv.f32;
    }
  } else if (pI->tex_mode() == TEX_BIAS_OPTION) {
    if (nops > coord_idx + 1) {
      ptx_reg_t lv = thread->get_operand_value(
          pI->operand_lookup(coord_idx + 1), dst, F32_TYPE, thread, 1);
      level = lv.f32 + obj->mipmap_level_bias;
    }
  } else if (pI->tex_mode() == TEX_GRAD_OPTION) {
    double rho = 0.0;
    for (unsigned gi = coord_idx + 1; gi < nops && gi <= coord_idx + 2;
         gi++) {
      ptx_reg_t g[4];
      ts_read_coords(pI, thread, pI->operand_lookup(gi), g);
      double gx = g[0].f32 * (obj->normalized_coords ? base_view.width : 1);
      double gy = g[1].f32 * (obj->normalized_coords ? base_view.height : 1);
      rho = std::max(rho, sqrt(gx * gx + gy * gy));
    }
    level = rho > 1.0 ? log2(rho) : 0.0;
    level += obj->mipmap_level_bias;
  }
  int max_level = obj->array->num_levels ? (int)obj->array->num_levels - 1 : 0;
  double level_lo = obj->min_mipmap_level_clamp;
  double level_hi = obj->max_mipmap_level_clamp > 0
                        ? obj->max_mipmap_level_clamp
                        : (double)max_level;
  if (level < level_lo) level = level_lo;
  if (level > level_hi) level = level_hi;
  if (level > max_level) level = max_level;
  if (level < 0) level = 0;

  auto sample_at_level = [&](int lv, uint64_t raw[4], double flt[4]) {
    ts_view v = ts_make_view(obj, lv);
    double su = u, sw = w, sz = z;
    int slayer = layer;
    if (geom == GEOM_MODIFIER_CUBE || geom == GEOM_MODIFIER_ACUBE) {
      // Direction vector -> face + uv (OpenGL cube map convention,
      // which CUDA cubemap textures follow).
      double ax = fabs(su), ay = fabs(sw), az = fabs(sz);
      double ma, sc, tc;
      int face;
      if (ax >= ay && ax >= az) {
        ma = ax;
        if (su >= 0) { face = 0; sc = -sz; tc = -sw; }
        else { face = 1; sc = sz; tc = -sw; }
      } else if (ay >= az) {
        ma = ay;
        if (sw >= 0) { face = 2; sc = su; tc = sz; }
        else { face = 3; sc = su; tc = -sz; }
      } else {
        ma = az;
        if (sz >= 0) { face = 4; sc = su; tc = -sw; }
        else { face = 5; sc = -su; tc = -sw; }
      }
      if (ma == 0) ma = 1;
      su = 0.5 * (sc / ma + 1.0);
      sw = 0.5 * (tc / ma + 1.0);
      slayer = face + 6 * layer;
      // Cube coordinates are always normalized.
      su *= v.width;
      sw *= v.height;
    } else if (obj->normalized_coords && !int_coords) {
      su *= v.width;
      sw *= v.height;
      sz *= v.depth;
    }
    bool linear = obj->filter_mode == 1 && !int_coords;
    if (linear && geom != GEOM_MODIFIER_3D) {
      double sample_w =
          geom == GEOM_MODIFIER_1D || geom == GEOM_MODIFIER_A1D ? 0.5 : sw;
      ts_sample_linear(thread, v, su, sample_w, slayer, flt);
      // Raw values are not meaningful under filtering; mirror the
      // nearest texel for integer destinations.
      double nearest[4];
      ts_sample_point(thread, v, (int)floor(su), (int)floor(sw), slayer,
                      raw, nearest);
    } else if (linear && geom == GEOM_MODIFIER_3D) {
      double fz = sz - 0.5;
      int z0 = (int)floor(fz);
      double az = fz - z0;
      double f0[4], f1[4];
      uint64_t r0[4];
      ts_sample_linear(thread, v, su, sw, z0, f0);
      ts_sample_linear(thread, v, su, sw, z0 + 1, f1);
      for (int ch = 0; ch < 4; ch++)
        flt[ch] = (1.0 - az) * f0[ch] + az * f1[ch];
      ts_sample_point(thread, v, (int)floor(su), (int)floor(sw),
                      (int)floor(sz), r0, f0);
      for (int ch = 0; ch < 4; ch++) raw[ch] = r0[ch];
    } else {
      int ix = (int)floor(su), iy = (int)floor(sw);
      int iz = geom == GEOM_MODIFIER_3D ? (int)floor(sz) : slayer;
      ts_sample_point(thread, v, ix, iy, iz, raw, flt);
    }
    thread->m_last_effective_address = v.base;
  };

  uint64_t raw[4];
  double flt[4];
  if (obj->mipmap_filter_mode == 1 && max_level > 0 &&
      level != floor(level)) {
    int l0 = (int)floor(level), l1 = l0 + 1;
    if (l1 > max_level) l1 = max_level;
    double f0[4], f1[4];
    uint64_t r0[4], r1[4];
    sample_at_level(l0, r0, f0);
    sample_at_level(l1, r1, f1);
    double t = level - l0;
    for (int ch = 0; ch < 4; ch++) {
      flt[ch] = (1.0 - t) * f0[ch] + t * f1[ch];
      raw[ch] = r0[ch];
    }
  } else {
    int lv = obj->mipmap_filter_mode == 1 ? (int)floor(level)
                                          : (int)floor(level + 0.5);
    sample_at_level(lv, raw, flt);
  }
  thread->m_last_memory_space = tex_space;

  unsigned nelem = dst.is_vector() ? dst.get_vect_nelem() : 1;
  if (nelem > 4) nelem = 4;
  int dst_type = pI->get_type();
  ptx_reg_t values[4];
  for (unsigned i = 0; i < 4; i++) {
    values[i].u64 = 0;
    if (dst_type == F32_TYPE) {
      values[i].f32 = (float)flt[i];
    } else if (dst_type == F16_TYPE) {
      values[i].f16 = (float)flt[i];
    } else if (dst_type == F64_TYPE || dst_type == FF64_TYPE) {
      values[i].f64 = flt[i];
    } else if (dst_type == S8_TYPE || dst_type == S16_TYPE ||
               dst_type == S32_TYPE || dst_type == S64_TYPE) {
      int bits = base_view.desc.x;
      int64_t sv = bits == 8 ? (int8_t)raw[i]
                   : bits == 16 ? (int16_t)raw[i]
                                : (int32_t)raw[i];
      values[i].s64 = sv;
    } else {
      values[i].u64 = raw[i];
    }
  }
  if (dst.is_vector())
    thread->set_vector_operand_values(dst, values, nelem);
  else
    thread->set_operand_value(dst, values[0], dst_type, thread, pI);
}

void tld4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Texture gather: the four texels around (u, v), one channel.
  const operand_info &dst = pI->dst();
  unsigned nops = pI->get_num_operands();
  unsigned coord_idx = 2;
  if (nops > 3 && !pI->operand_lookup(2).is_vector() &&
      pI->operand_lookup(3).is_vector())
    coord_idx = 3;
  const tex_surf_object *obj = ts_resolve(pI, thread, pI->src1(), false);
  ts_view v = ts_make_view(obj, 0);
  ptx_reg_t coords[4];
  ts_read_coords(pI, thread, pI->operand_lookup(coord_idx), coords);
  double u = coords[0].f32, w = coords[1].f32;
  if (obj->normalized_coords) {
    u *= v.width;
    w *= v.height;
  }
  int layer = pI->dimension() == GEOM_MODIFIER_A2D ? coords[2].s32 : 0;
  int x0 = (int)floor(u - 0.5), y0 = (int)floor(w - 0.5);
  // Gather footprint order: (0,1), (1,1), (1,0), (0,0) offsets.
  static const int kOffsets[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
  int channel = pI->channel();
  ptx_reg_t values[4];
  for (int i = 0; i < 4; i++) {
    uint64_t raw[4];
    double flt[4];
    ts_sample_point(thread, v, x0 + kOffsets[i][0], y0 + kOffsets[i][1],
                    layer, raw, flt);
    values[i].u64 = 0;
    if (pI->get_type() == F32_TYPE)
      values[i].f32 = (float)flt[channel];
    else if (pI->get_type() == F16_TYPE)
      values[i].f16 = (float)flt[channel];
    else
      values[i].u64 = raw[channel];
  }
  thread->m_last_effective_address = v.base;
  thread->m_last_memory_space = tex_space;
  unsigned nelem = dst.is_vector() ? dst.get_vect_nelem() : 1;
  if (nelem > 4) nelem = 4;
  if (dst.is_vector())
    thread->set_vector_operand_values(dst, values, nelem);
  else
    thread->set_operand_value(dst, values[0], pI->get_type(), thread, pI);
}

void txq_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ts_query(pI, thread, false);
}

void trap_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // PTX trap aborts the kernel (unspecified launch failure on hardware).
  // There is no resumable state, so fail closed with a clear diagnostic.
  (void)thread;
  printf("GPGPU-Sim PTX: trap instruction executed; aborting kernel\n");
  inst_not_implemented(pI);
}
// ---------------------------------------------------------------------------
// Video instructions (PTX ISA "Video Instructions"): scalar vop, vmad, and
// SIMD vop2/vop4 forms, including byte/half selectors, destination merge,
// saturation, secondary operations, and SIMD mask/accumulate forms.
//
// Semantics follow the PTX ISA specification: source elements are sign- or
// zero-extended according to atype/btype, the primary operation is evaluated
// in a wide signed intermediate, optional saturation clamps to the
// destination element width, and only then is the secondary operation or
// merge with the c operand applied.
// ---------------------------------------------------------------------------

static void video_fail(const ptx_instruction *pI, const char *message) {
  fprintf(stderr, "GPGPU-Sim PTX: ERROR ** %s: %s\n", pI->get_opcode_cstr(),
          message);
  fflush(stderr);
  abort();
}

static bool video_has_option(const ptx_instruction *pI, int option) {
  for (int opt : pI->get_options()) {
    if (opt == option) return true;
  }
  return false;
}

static std::vector<int> video_types(const ptx_instruction *pI, unsigned count) {
  std::list<int> types = pI->get_scalar_type();
  if (types.size() != count)
    video_fail(pI, "unexpected number of type specifiers");
  std::vector<int> result(types.begin(), types.end());
  for (int type : result) {
    if (type != U32_TYPE && type != S32_TYPE)
      video_fail(pI, "video types must be .u32 or .s32");
  }
  return result;
}

// Reads the raw 32 bits of a register or integer-literal operand. Negation
// and selectors are applied by the caller; .lo/.hi are not video modifiers.
static uint32_t video_raw_bits(const ptx_instruction *pI,
                               ptx_thread_info *thread, const operand_info &op,
                               bool reg_only) {
  if (op.get_operand_lohi() != 0)
    video_fail(pI, ".lo/.hi are not video operand modifiers");
  if (op.is_reg()) {
    int reg_type = op.get_symbol()->type()->get_key().scalar_type();
    if (reg_type == B64_TYPE || reg_type == S64_TYPE || reg_type == U64_TYPE ||
        reg_type == F64_TYPE || reg_type == PRED_TYPE)
      video_fail(pI, "operand must be a 32-bit register");
    return thread->get_operand_value(op, pI->dst(), U32_TYPE, thread, 0).u32;
  }
  if (!reg_only && op.is_literal() &&
      (op.get_type() == int_t || op.get_type() == unsigned_t)) {
    return thread->get_operand_value(op, pI->dst(), U32_TYPE, thread, 0).u32;
  }
  video_fail(pI, "operand must be a 32-bit register");
  return 0;
}

static void video_check_dst(const ptx_instruction *pI) {
  const operand_info &dst = pI->dst();
  int reg_type =
      dst.is_reg() ? dst.get_symbol()->type()->get_key().scalar_type() : 0;
  if (!dst.is_reg() || dst.get_operand_neg() || dst.get_operand_lohi() != 0 ||
      reg_type == B64_TYPE || reg_type == S64_TYPE || reg_type == U64_TYPE ||
      reg_type == F64_TYPE || reg_type == PRED_TYPE)
    video_fail(pI, "destination must be a plain 32-bit register");
}

static void video_write(const ptx_instruction *pI, ptx_thread_info *thread,
                        uint32_t value) {
  ptx_reg_t data;
  data.u64 = 0;
  data.u32 = value;
  thread->set_operand_value(pI->dst(), data, U32_TYPE, thread, pI);
}

// Sign- or zero-extends the selected byte/half/word element.
static int64_t video_extract(uint32_t bits, int selector, bool signed_type) {
  int width = 32;
  int shift = 0;
  if (selector >= 0) {
    if (video_selector_is_half(selector)) {
      width = 16;
      shift = video_selector_digit(selector, 0) * 16;
    } else {
      width = 8;
      shift = video_selector_digit(selector, 0) * 8;
    }
  }
  uint32_t mask = width == 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
  uint32_t element = (bits >> shift) & mask;
  if (signed_type && width < 32 && (element & (1u << (width - 1))))
    return (int64_t)element - (int64_t)(1u << width);
  if (signed_type && width == 32) return (int64_t)(int32_t)element;
  return (int64_t)element;
}

static __int128 video_clamp(__int128 value, bool signed_dst, int width) {
  __int128 low = signed_dst ? -((__int128)1 << (width - 1)) : 0;
  __int128 high = signed_dst ? (((__int128)1 << (width - 1)) - 1)
                             : (((__int128)1 << width) - 1);
  if (value < low) return low;
  if (value > high) return high;
  return value;
}

static int video_secop(const ptx_instruction *pI, bool allow_min_max) {
  int secop = 0;
  for (int opt : pI->get_options()) {
    if (opt == ATOMIC_ADD || opt == ATOMIC_MIN || opt == ATOMIC_MAX) {
      if (!allow_min_max && opt != ATOMIC_ADD)
        video_fail(pI, "illegal secondary operation");
      if (secop != 0 && secop != opt)
        video_fail(pI, "multiple secondary operations");
      secop = opt;
    }
  }
  return secop;
}

static int video_cmpop(const ptx_instruction *pI, bool required) {
  int cmpop = 0;
  for (int opt : pI->get_options()) {
    if (opt == EQ_OPTION || opt == NE_OPTION || opt == LT_OPTION ||
        opt == LE_OPTION || opt == GT_OPTION || opt == GE_OPTION) {
      if (!required) video_fail(pI, "comparison modifier not allowed");
      if (cmpop != 0 && cmpop != opt)
        video_fail(pI, "multiple comparison modifiers");
      cmpop = opt;
    }
  }
  if (required && cmpop == 0) video_fail(pI, "comparison modifier required");
  return cmpop;
}

static bool video_compare(int cmpop, int64_t a, int64_t b) {
  switch (cmpop) {
    case EQ_OPTION:
      return a == b;
    case NE_OPTION:
      return a != b;
    case LT_OPTION:
      return a < b;
    case LE_OPTION:
      return a <= b;
    case GT_OPTION:
      return a > b;
    case GE_OPTION:
      return a >= b;
    default:
      return false;
  }
}

// Rejects options that no video form accepts; each form additionally checks
// the options it does accept.
static void video_check_options(const ptx_instruction *pI, bool allow_sat,
                                bool allow_clamp_wrap, bool allow_po_scale) {
  for (int opt : pI->get_options()) {
    switch (opt) {
      case SAT_OPTION:
        if (!allow_sat) video_fail(pI, "illegal .sat modifier");
        break;
      case CLAMP_OPTION:
      case WRAP_OPTION:
        if (!allow_clamp_wrap) video_fail(pI, "illegal .clamp/.wrap modifier");
        break;
      case PO_OPTION:
      case SHR7_OPTION:
      case SHR15_OPTION:
        if (!allow_po_scale) video_fail(pI, "illegal .po/.shr modifier");
        break;
      case ATOMIC_ADD:
      case ATOMIC_MIN:
      case ATOMIC_MAX:
      case EQ_OPTION:
      case NE_OPTION:
      case LT_OPTION:
      case LE_OPTION:
      case GT_OPTION:
      case GE_OPTION:
        break;  // validated by video_secop / video_cmpop
      default:
        video_fail(pI, "unsupported modifier");
    }
  }
}

static void video_scalar_impl(const ptx_instruction *pI,
                              ptx_thread_info *thread) {
  const int opcode = pI->get_opcode();
  const bool is_vset = opcode == VSET_OP;
  const bool is_shift = opcode == VSHL_OP || opcode == VSHR_OP;
  video_check_options(pI, !is_vset, is_shift, false);
  const int secop = video_secop(pI, true);
  const int cmpop = video_cmpop(pI, is_vset);

  std::vector<int> types = video_types(pI, is_vset ? 2 : 3);
  const int dtype = is_vset ? U32_TYPE : types[0];
  const int atype = is_vset ? types[0] : types[1];
  const int btype = is_vset ? types[1] : types[2];
  if (is_shift && btype != U32_TYPE)
    video_fail(pI, "shift amount type must be .u32");

  unsigned operands = pI->get_num_operands();
  if (operands != 3 && operands != 4)
    video_fail(pI, "expected three or four operands");
  video_check_dst(pI);
  const int dsel = pI->dst().get_video_selector();
  if (dsel >= 0 && operands != 4)
    video_fail(pI, "destination selector requires the c operand");
  if (dsel >= 0 && secop != 0)
    video_fail(pI, "destination selector cannot combine with secondary op");
  if (secop != 0 && operands != 4)
    video_fail(pI, "secondary operation requires the c operand");

  bool clamp = video_has_option(pI, CLAMP_OPTION);
  bool wrap = video_has_option(pI, WRAP_OPTION);
  if (is_shift && clamp == wrap)
    video_fail(pI, "exactly one of .clamp/.wrap is required");

  const operand_info &a_op = pI->src1();
  const operand_info &b_op = pI->src2();
  if (a_op.get_operand_neg() || b_op.get_operand_neg())
    video_fail(pI, "operand negation is only allowed for vmad");
  int64_t ta = video_extract(video_raw_bits(pI, thread, a_op, false),
                             a_op.get_video_selector(), atype == S32_TYPE);
  int64_t tb = video_extract(video_raw_bits(pI, thread, b_op, false),
                             b_op.get_video_selector(), btype == S32_TYPE);

  __int128 tmp = 0;
  switch (opcode) {
    case VADD_OP:
      tmp = (__int128)ta + tb;
      break;
    case VSUB_OP:
      tmp = (__int128)ta - tb;
      break;
    case VABSDIFF_OP:
      tmp = ta >= tb ? (__int128)ta - tb : (__int128)tb - ta;
      break;
    case VMIN_OP:
      tmp = ta < tb ? ta : tb;
      break;
    case VMAX_OP:
      tmp = ta > tb ? ta : tb;
      break;
    case VSET_OP:
      tmp = video_compare(cmpop, ta, tb) ? 1 : 0;
      break;
    case VSHL_OP:
    case VSHR_OP: {
      // tb is an unsigned extraction, so it is never negative.
      int64_t shift = clamp ? (tb > 32 ? 32 : tb) : (tb & 31);
      tmp = opcode == VSHL_OP ? (__int128)ta << shift : (__int128)(ta >> shift);
      break;
    }
    default:
      video_fail(pI, "not a scalar video instruction");
  }

  if (video_has_option(pI, SAT_OPTION)) {
    int width = dsel < 0 ? 32 : (video_selector_is_half(dsel) ? 16 : 8);
    tmp = video_clamp(tmp, dtype == S32_TYPE, width);
  }

  uint32_t result;
  if (dsel >= 0) {
    const operand_info &c_op = pI->src3();
    if (c_op.get_operand_neg() || c_op.get_video_selector() >= 0)
      video_fail(pI, "invalid c operand");
    uint32_t c_bits = video_raw_bits(pI, thread, c_op, false);
    int width = video_selector_is_half(dsel) ? 16 : 8;
    int shift = video_selector_digit(dsel, 0) * width;
    uint32_t mask = ((1u << width) - 1u) << shift;
    result = (c_bits & ~mask) | (((uint32_t)tmp << shift) & mask);
  } else if (secop != 0) {
    const operand_info &c_op = pI->src3();
    if (c_op.get_operand_neg() || c_op.get_video_selector() >= 0)
      video_fail(pI, "invalid c operand");
    uint32_t c_bits = video_raw_bits(pI, thread, c_op, false);
    int64_t c = dtype == S32_TYPE ? (int64_t)(int32_t)c_bits : (int64_t)c_bits;
    if (secop == ATOMIC_ADD)
      tmp += c;
    else if (secop == ATOMIC_MIN)
      tmp = tmp < c ? tmp : c;
    else
      tmp = tmp > c ? tmp : c;
    result = (uint32_t)tmp;
  } else {
    // A fourth operand without a secondary op or destination selector is
    // accepted by ptxas; the primary result replaces it entirely.
    result = (uint32_t)tmp;
  }
  video_write(pI, thread, result);
}

static void video_vmad_impl(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  video_check_options(pI, true, false, true);
  if (video_secop(pI, true) != 0)
    video_fail(pI, "vmad has no secondary operation");
  video_cmpop(pI, false);
  std::vector<int> types = video_types(pI, 3);
  const int atype = types[1];
  const int btype = types[2];
  if (pI->get_num_operands() != 4) video_fail(pI, "expected four operands");
  video_check_dst(pI);
  if (pI->dst().get_video_selector() >= 0)
    video_fail(pI, "vmad has no destination selector");

  const bool po = video_has_option(pI, PO_OPTION);
  const bool shr7 = video_has_option(pI, SHR7_OPTION);
  const bool shr15 = video_has_option(pI, SHR15_OPTION);
  if (shr7 && shr15) video_fail(pI, "multiple shift-right modifiers");

  const operand_info &a_op = pI->src1();
  const operand_info &b_op = pI->src2();
  const operand_info &c_op = pI->src3();
  if (c_op.get_video_selector() >= 0) video_fail(pI, "invalid c operand");
  const bool a_neg = a_op.get_operand_neg();
  const bool b_neg = b_op.get_operand_neg();
  const bool c_neg = c_op.get_operand_neg();
  if (po && (a_neg || b_neg || c_neg))
    video_fail(pI, ".po cannot combine with operand negation");
  const bool product_neg = a_neg != b_neg;
  if (product_neg && c_neg)
    video_fail(pI, "negation limited to either (a xor b) or c");

  int64_t ta = video_extract(video_raw_bits(pI, thread, a_op, false),
                             a_op.get_video_selector(), atype == S32_TYPE);
  int64_t tb = video_extract(video_raw_bits(pI, thread, b_op, false),
                             b_op.get_video_selector(), btype == S32_TYPE);
  uint32_t c_bits = video_raw_bits(pI, thread, c_op, false);

  const bool signed_final =
      atype == S32_TYPE || btype == S32_TYPE || product_neg || c_neg;
  __int128 tmp = (__int128)ta * tb;
  if (product_neg) tmp = -tmp;
  int64_t c = signed_final ? (int64_t)(int32_t)c_bits : (int64_t)c_bits;
  if (c_neg) c = -c;
  tmp += c + (po ? 1 : 0);
  if (shr7) tmp >>= 7;
  if (shr15) tmp >>= 15;
  if (video_has_option(pI, SAT_OPTION))
    tmp = video_clamp(tmp, signed_final, 32);
  video_write(pI, thread, (uint32_t)tmp);
}

static void video_simd_impl(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  const int opcode = pI->get_opcode();
  const bool simd2 = opcode == VADD2_OP || opcode == VSUB2_OP ||
                     opcode == VAVRG2_OP || opcode == VABSDIFF2_OP ||
                     opcode == VMIN2_OP || opcode == VMAX2_OP ||
                     opcode == VSET2_OP;
  const bool is_vset = opcode == VSET2_OP || opcode == VSET4_OP;
  const int lanes = simd2 ? 2 : 4;
  const int width = simd2 ? 16 : 8;
  video_check_options(pI, !is_vset, false, false);
  const int secop = video_secop(pI, false);
  const int cmpop = video_cmpop(pI, is_vset);
  const bool sat = video_has_option(pI, SAT_OPTION);
  if (sat && secop != 0)
    video_fail(pI, ".sat cannot combine with the .add accumulate form");

  std::vector<int> types = video_types(pI, is_vset ? 2 : 3);
  const int dtype = is_vset ? U32_TYPE : types[0];
  const int atype = is_vset ? types[0] : types[1];
  const int btype = is_vset ? types[1] : types[2];

  if (pI->get_num_operands() != 4) video_fail(pI, "expected four operands");
  video_check_dst(pI);
  const operand_info &a_op = pI->src1();
  const operand_info &b_op = pI->src2();
  const operand_info &c_op = pI->src3();
  if (a_op.get_operand_neg() || b_op.get_operand_neg() ||
      c_op.get_operand_neg() || c_op.get_video_selector() >= 0)
    video_fail(pI, "invalid operand modifier");
  // SIMD a, b and c are registers; immediates have no selector form.
  uint32_t a_bits = video_raw_bits(pI, thread, a_op, true);
  uint32_t b_bits = video_raw_bits(pI, thread, b_op, true);
  uint32_t c_bits = video_raw_bits(pI, thread, c_op, true);

  // Destination mask positions; default is every lane.
  bool masked[4] = {true, true, true, true};
  int mask_selector = pI->dst().get_video_selector();
  if (mask_selector >= 0) {
    for (int i = 0; i < 4; ++i) masked[i] = false;
    for (int i = 0; i < video_selector_digit_count(mask_selector); ++i)
      masked[video_selector_digit(mask_selector, i)] = true;
  }
  // Source selectors list element indices high lane first, over the
  // combined a (indices 0..lanes-1) and b (lanes..2*lanes-1) elements.
  int a_index[4], b_index[4];
  for (int pos = 0; pos < lanes; ++pos) {
    a_index[pos] = pos;
    b_index[pos] = lanes + pos;
  }
  int a_selector = a_op.get_video_selector();
  int b_selector = b_op.get_video_selector();
  for (int pos = 0; pos < lanes; ++pos) {
    int digit = lanes - 1 - pos;
    if (a_selector >= 0) a_index[pos] = video_selector_digit(a_selector, digit);
    if (b_selector >= 0) b_index[pos] = video_selector_digit(b_selector, digit);
  }

  auto element = [&](int index, bool signed_type) -> int64_t {
    uint32_t bits = index < lanes ? a_bits : b_bits;
    int shift = (index % lanes) * width;
    uint32_t mask = (1u << width) - 1u;
    uint32_t value = (bits >> shift) & mask;
    if (signed_type && (value & (1u << (width - 1))))
      return (int64_t)value - (int64_t)(1u << width);
    return (int64_t)value;
  };

  int64_t lane_result[4] = {0, 0, 0, 0};
  for (int pos = 0; pos < lanes; ++pos) {
    int64_t va = element(a_index[pos], atype == S32_TYPE);
    int64_t vb = element(b_index[pos], btype == S32_TYPE);
    int64_t t = 0;
    switch (opcode) {
      case VADD2_OP:
      case VADD4_OP:
        t = va + vb;
        break;
      case VSUB2_OP:
      case VSUB4_OP:
        t = va - vb;
        break;
      case VAVRG2_OP:
      case VAVRG4_OP: {
        int64_t sum = va + vb;
        t = sum >= 0 ? (sum + 1) >> 1 : sum >> 1;
        break;
      }
      case VABSDIFF2_OP:
      case VABSDIFF4_OP:
        t = va >= vb ? va - vb : vb - va;
        break;
      case VMIN2_OP:
      case VMIN4_OP:
        t = va < vb ? va : vb;
        break;
      case VMAX2_OP:
      case VMAX4_OP:
        t = va > vb ? va : vb;
        break;
      case VSET2_OP:
      case VSET4_OP:
        t = video_compare(cmpop, va, vb) ? 1 : 0;
        break;
      default:
        video_fail(pI, "not a SIMD video instruction");
    }
    if (sat) t = (int64_t)video_clamp(t, dtype == S32_TYPE, width);
    lane_result[pos] = t;
  }

  uint32_t result;
  if (secop != 0) {
    int64_t accumulated = (int64_t)c_bits;
    for (int pos = 0; pos < lanes; ++pos)
      if (masked[pos]) accumulated += lane_result[pos];
    result = (uint32_t)accumulated;
  } else {
    result = c_bits;
    for (int pos = 0; pos < lanes; ++pos) {
      if (!masked[pos]) continue;
      uint32_t mask = ((1u << width) - 1u) << (pos * width);
      result = (result & ~mask) |
               (((uint32_t)lane_result[pos] << (pos * width)) & mask);
    }
  }
  video_write(pI, thread, result);
}

void vabsdiff_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_scalar_impl(pI, thread);
}
void vadd_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_scalar_impl(pI, thread);
}
void vmad_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_vmad_impl(pI, thread);
}
void vmax_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_scalar_impl(pI, thread);
}
void vmin_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_scalar_impl(pI, thread);
}
void vset_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_scalar_impl(pI, thread);
}
void vshl_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_scalar_impl(pI, thread);
}
void vshr_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_scalar_impl(pI, thread);
}
void vsub_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_scalar_impl(pI, thread);
}
void vadd2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vsub2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vavrg2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vabsdiff2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vmin2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vmax2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vset2_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vadd4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vsub4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vavrg4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vabsdiff4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vmin4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vmax4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}
void vset4_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  video_simd_impl(pI, thread);
}

void vote_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  // Shader clusters execute concurrently when FLASH_GPGPU_SIM_OMP is
  // enabled.  Each host thread visits a warp's lanes serially, but function
  // statics were shared by all host threads and corrupted the cross-lane
  // accumulator (including the std::list) when two clusters voted at once.
  static thread_local bool first_in_warp = true;
  static thread_local bool and_all;
  static thread_local bool or_all;
  static thread_local unsigned int ballot_result;
  static thread_local std::list<ptx_thread_info *> threads_in_warp;
  static thread_local unsigned last_tid;

  if (first_in_warp) {
    first_in_warp = false;
    threads_in_warp.clear();
    and_all = true;
    or_all = false;
    ballot_result = 0;
    int offset = 31;
    while ((offset >= 0) && !pI->active(offset)) offset--;
    assert(offset >= 0);
    last_tid =
        (thread->get_hw_tid() - (thread->get_hw_tid() % pI->warp_size())) +
        offset;
  }

  ptx_reg_t src1_data;
  const operand_info &src1 = pI->src1();
  src1_data = thread->get_operand_value(src1, pI->dst(), PRED_TYPE, thread, 1);

  // predicate value was changed so the lowest bit being set means the zero flag
  // is set. As a result, the value of src1_data.pred must be inverted to get
  // proper behavior
  bool pred_value = !(src1_data.pred & 0x0001);
  bool invert = src1.is_neg_pred();

  threads_in_warp.push_back(thread);
  and_all &= (invert ^ pred_value);
  or_all |= (invert ^ pred_value);

  // vote.ballot
  if (invert ^ pred_value) {
    int lane_id = thread->get_hw_tid() % pI->warp_size();
    ballot_result |= (1 << lane_id);
  }

  if (thread->get_hw_tid() == last_tid) {
    if (pI->vote_mode() == ptx_instruction::vote_ballot) {
      ptx_reg_t data = ballot_result;
      for (std::list<ptx_thread_info *>::iterator t = threads_in_warp.begin();
           t != threads_in_warp.end(); ++t) {
        const operand_info &dst = pI->dst();
        (*t)->set_operand_value(dst, data, pI->get_type(), (*t), pI);
      }
    } else {
      bool pred_value = false;

      switch (pI->vote_mode()) {
        case ptx_instruction::vote_any:
          pred_value = or_all;
          break;
        case ptx_instruction::vote_all:
          pred_value = and_all;
          break;
        case ptx_instruction::vote_uni:
          // .uni is true when the predicate is the same in every
          // participating thread.
          pred_value = !(or_all ^ and_all);
          break;
        default:
          abort();
      }
      ptx_reg_t data;
      data.pred = pred_value ? 0 : 1;  // the way ptxplus handles the zero flag,
                                       // 1 = false and 0 = true

      for (std::list<ptx_thread_info *>::iterator t = threads_in_warp.begin();
           t != threads_in_warp.end(); ++t) {
        const operand_info &dst = pI->dst();
        (*t)->set_operand_value(dst, data, PRED_TYPE, (*t), pI);
      }
    }
    first_in_warp = true;
  }
}

void activemask_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  active_mask_t l_activemask_bitset = pI->get_warp_active_mask();
  uint32_t l_activemask_uint =
      static_cast<uint32_t>(l_activemask_bitset.to_ulong());

  const operand_info &dst = pI->dst();
  thread->set_operand_value(dst, l_activemask_uint, U32_TYPE, thread, pI);
}

void xor_impl(const ptx_instruction *pI, ptx_thread_info *thread) {
  ptx_reg_t src1_data, src2_data, data;

  const operand_info &dst = pI->dst();
  const operand_info &src1 = pI->src1();
  const operand_info &src2 = pI->src2();

  unsigned i_type = pI->get_type();
  src1_data = thread->get_operand_value(src1, dst, i_type, thread, 1);
  src2_data = thread->get_operand_value(src2, dst, i_type, thread, 1);

  // the way ptxplus handles predicates: 1 = false and 0 = true
  if (i_type == PRED_TYPE)
    data.pred = ~(~(src1_data.pred) ^ ~(src2_data.pred));
  else
    data.u64 = src1_data.u64 ^ src2_data.u64;

  thread->set_operand_value(dst, data, i_type, thread, pI);
}

void inst_not_implemented(const ptx_instruction *pI) {
  // stderr, not buffered stdout: abort() discards unflushed stdout, which
  // made unimplemented instructions fail silently.
  fprintf(stderr,
          "GPGPU-Sim PTX: ERROR (%s:%u) instruction \"%s\" not (yet) "
          "implemented\n",
          pI->source_file(), pI->source_line(), pI->get_opcode_cstr());
  fflush(stderr);
  fflush(stdout);
  abort();
}

ptx_reg_t srcOperandModifiers(ptx_reg_t opData, operand_info opInfo,
                              operand_info dstInfo, unsigned type,
                              ptx_thread_info *thread) {
  ptx_reg_t result;
  memory_space *mem = NULL;
  size_t size;
  int t;
  result.u64 = 0;

  // complete other cases for reading from memory, such as reading from other
  // const memory
  if (opInfo.get_addr_space() == global_space) {
    mem = thread->get_global_memory();
    type_info_key::type_decode(type, size, t);
    mem->read(opData.u32, size / 8, &result.u64);
    if (type == S16_TYPE || type == S32_TYPE)
      sign_extend(result, size, dstInfo);
  } else if (opInfo.get_addr_space() == shared_space) {
    mem = thread->m_shared_mem;
    type_info_key::type_decode(type, size, t);
    mem->read(opData.u32, size / 8, &result.u64);

    if (type == S16_TYPE || type == S32_TYPE)
      sign_extend(result, size, dstInfo);

  } else if (opInfo.get_addr_space() == const_space) {
    mem = thread->get_global_memory();
    type_info_key::type_decode(type, size, t);

    mem->read((opData.u32 + opInfo.get_const_mem_offset()), size / 8,
              &result.u64);

    if (type == S16_TYPE || type == S32_TYPE)
      sign_extend(result, size, dstInfo);
  } else {
    result = opData;
  }

  if (opInfo.get_operand_lohi() == 1) {
    result.u64 = result.u64 & 0xFFFF;
  } else if (opInfo.get_operand_lohi() == 2) {
    result.u64 = (result.u64 >> 16) & 0xFFFF;
  }

  if (opInfo.get_operand_neg() == true) {
    result.f32 = -result.f32;
  }

  return result;
}
