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

#include "tcgen05.h"
#include "tcgen05/ldst.h"

#include "../../cuda-sim/ptx_ir.h"
#include "../../cuda-sim/ptx_sim.h"
#include "../../trace.h"
#include "../gpu-sim.h"
#include "../shader.h"
#include "tb_cluster.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"

namespace flash_gpgpu_sim {

static unsigned tcgen05_cta_group(const ptx_instruction *pI) {
  std::list<int> options = pI->get_options();
  for (std::list<int>::const_iterator i = options.begin(); i != options.end();
       ++i) {
    if (*i == TCGEN05_CTA_GROUP_1_OPTION)
      return 1;
    if (*i == TCGEN05_CTA_GROUP_2_OPTION)
      return 2;
  }
  return 1;
}

[[noreturn]] static void tcgen05_fail(const char *message) {
  fprintf(stderr, "GPGPU-Sim ERROR: %s\n", message);
  abort();
}

// The peer CTA of a cta_group::2 operation: the cluster CTA whose
// %cluster_ctarank differs in the last bit only (PTX ISA "CTA Pair").
struct tcgen05_peer_t {
  unsigned rank = 0;
  tcgen05_tmem_scope_t scope{0, 0, 1};
  memory_space *smem = nullptr;
};

static tcgen05_peer_t tcgen05_resolve_peer(ptx_thread_info *thread,
                                           unsigned *issuer_rank) {
  auto *core = dynamic_cast<shader_core_ctx *>(thread->get_core());
  if (!core)
    tcgen05_fail("tcgen05 cta_group::2 requires a cluster CTA pair, but "
                 "the issuing thread has no shader core");
  unsigned rank = core->get_cta_cluster_rank(thread->get_hw_ctaid());
  if (issuer_rank)
    *issuer_rank = rank;
  tb_cluster_target_t target;
  if (!resolve_tb_cluster_rank(core, thread->get_hw_ctaid(), rank ^ 1u,
                               &target)) {
    fprintf(stderr,
            "GPGPU-Sim ERROR: tcgen05 cta_group::2 peer CTA (cluster "
            "rank %u) is not an active CTA in the cluster\n",
            rank ^ 1u);
    abort();
  }
  tcgen05_peer_t peer;
  peer.rank = rank ^ 1u;
  peer.scope = tcgen05_tmem_scope_t{target.sm_id, target.cta_slot, 1};
  peer.smem = target.smem;
  return peer;
[[noreturn]] static void tcgen05_fatal(const ptx_instruction *pI,
                                       const char *message) {
  fprintf(stderr, "GPGPU-Sim PTX: ERROR ** %s: %s\n", message,
          pI->to_string().c_str());
  abort();
}

// Exactly one .kind qualifier must be present; returns UNKNOWN (with
// *count set) when it is missing or repeated.
static tcgen05_mma_kind_t tcgen05_mma_kind(const ptx_instruction *pI,
                                           unsigned *count) {
  static const struct {
    int option;
    tcgen05_mma_kind_t kind;
  } kKinds[] = {{TCGEN05_KIND_F16_OPTION, TCGEN05_MMA_KIND_F16},
                {TCGEN05_KIND_TF32_OPTION, TCGEN05_MMA_KIND_TF32},
                {TCGEN05_KIND_I8_OPTION, TCGEN05_MMA_KIND_I8},
                {TCGEN05_KIND_F8F6F4_OPTION, TCGEN05_MMA_KIND_F8F6F4},
                {TCGEN05_KIND_MXF8F6F4_OPTION, TCGEN05_MMA_KIND_MXF8F6F4},
                {TCGEN05_KIND_MXF4_OPTION, TCGEN05_MMA_KIND_MXF4},
                {TCGEN05_KIND_MXF4NVF4_OPTION, TCGEN05_MMA_KIND_MXF4NVF4}};
  tcgen05_mma_kind_t result = TCGEN05_MMA_KIND_UNKNOWN;
  *count = 0;
  for (const auto &entry : kKinds) {
    if (tcgen05_has_option(pI, entry.option)) {
      result = entry.kind;
      ++*count;
    }
  }
  return result;
}

// Validate a tcgen05.ld/st shape/.num/register-vector combination and
// return the b32 registers per thread. Fatal with a named constraint on
// any illegal combination, in release builds too.
static unsigned tcgen05_validate_ldst_shape(const ptx_instruction *pI,
                                            const operand_info &vector_op,
                                            const char *opcode_name) {
  static const struct {
    int option;
    tcgen05_ldst_shape_kind_t shape;
  } kShapes[] = {{TCGEN05_16X64B_OPTION, TCGEN05_LDST_SHAPE_16X64B},
                 {TCGEN05_16X128B_OPTION, TCGEN05_LDST_SHAPE_16X128B},
                 {TCGEN05_16X256B_OPTION, TCGEN05_LDST_SHAPE_16X256B},
                 {TCGEN05_32X32B_OPTION, TCGEN05_LDST_SHAPE_32X32B},
                 {TCGEN05_16X32BX2_OPTION, TCGEN05_LDST_SHAPE_16X32BX2}};
  static const struct {
    int option;
    unsigned num;
  } kNums[] = {{X1_OPTION, 1},   {X2_OPTION, 2},    {X4_OPTION, 4},
               {X8_OPTION, 8},   {X16_OPTION, 16},  {X32_OPTION, 32},
               {X64_OPTION, 64}, {X128_OPTION, 128}};
  tcgen05_ldst_shape_kind_t shape = TCGEN05_LDST_SHAPE_UNKNOWN;
  unsigned shape_count = 0;
  for (const auto &entry : kShapes) {
    if (tcgen05_has_option(pI, entry.option)) {
      shape = entry.shape;
      ++shape_count;
    }
  }
  unsigned num = 0;
  unsigned num_count = 0;
  for (const auto &entry : kNums) {
    if (tcgen05_has_option(pI, entry.option)) {
      num = entry.num;
      ++num_count;
    }
  }
  if (shape_count != 1 || num_count != 1 || !vector_op.is_vector()) {
    fprintf(stderr,
            "GPGPU-Sim PTX: ERROR ** tcgen05.%s needs exactly one shape "
            "(.16x64b/.16x128b/.16x256b/.32x32b/.16x32bx2), one .num "
            "(.x1-.x128) and a register vector: %s\n",
            opcode_name, pI->to_string().c_str());
    abort();
  }
  if (const char *error =
          tcgen05_ldst_shape_error(shape, num, vector_op.get_vect_nelem())) {
    fprintf(stderr,
            "GPGPU-Sim PTX: ERROR ** invalid tcgen05.%s shape "
            ".x%u with %u registers: %s: %s\n",
            opcode_name, num, vector_op.get_vect_nelem(), error,
            pI->to_string().c_str());
    abort();
  }
  return tcgen05_ldst_registers_per_thread(shape, num);
}

bool tcgen05_has_option(const ptx_instruction *pI, int option) {
  std::list<int> options = pI->get_options();
  for (std::list<int>::const_iterator i = options.begin(); i != options.end();
       ++i) {
    if (*i == option)
      return true;
  }
  return false;
}

// Collector-buffer state for tcgen05.mma / tcgen05.mma.ws.  The PTX
// collector qualifier lets a sequence of MMAs reuse the A matrix
// (activation-stationary form) or the B matrix (.ws weight-stationary
// form) from one of four collector buffers instead of re-reading shared
// memory: ::fill loads the buffer, ::use/::lastuse read the matrix from
// the buffer (the descriptor operand is then not dereferenced), and
// ::discard invalidates it.  Entries are keyed by TMEM scope and cleared
// on alloc/dealloc so a stale fill cannot leak across allocation epochs.
struct tcgen05_collector_key_t {
  unsigned sm_id;
  unsigned cta_id;
  unsigned cta_group;
  bool is_b;
  unsigned buffer;
  bool operator<(const tcgen05_collector_key_t &o) const {
    return std::tie(sm_id, cta_id, cta_group, is_b, buffer) <
           std::tie(o.sm_id, o.cta_id, o.cta_group, o.is_b, o.buffer);
  }
};
static std::map<tcgen05_collector_key_t, std::vector<uint16_t>>
    g_tcgen05_collectors;
static std::mutex g_tcgen05_collector_mutex;

static void
tcgen05_clear_collectors(const flash_gpgpu_sim::tcgen05_tmem_scope_t &scope) {
  std::lock_guard<std::mutex> lock(g_tcgen05_collector_mutex);
  for (auto it = g_tcgen05_collectors.begin();
       it != g_tcgen05_collectors.end();) {
    if (it->first.sm_id == scope.sm_id && it->first.cta_id == scope.cta_id &&
        it->first.cta_group == scope.cta_group)
      it = g_tcgen05_collectors.erase(it);
    else
      ++it;
  }
}

enum tcgen05_collector_op_t {
  TCGEN05_COLLECTOR_FILL = 0,
  TCGEN05_COLLECTOR_USE = 1,
  TCGEN05_COLLECTOR_LASTUSE = 2,
  TCGEN05_COLLECTOR_DISCARD = 3,
};

// Returns true and fills is_b/buffer/op when a .collector::xN::op
// qualifier is present (encoded by the lexer as 10000 + 16*is_b +
// 4*buffer + op).
static bool tcgen05_collector_qualifier(const ptx_instruction *pI, bool *is_b,
                                        unsigned *buffer, unsigned *op) {
  for (int option : pI->get_options()) {
    if (option >= 10000 && option < 10032) {
      int code = option - 10000;
      *is_b = code >= 16;
      *buffer = (code % 16) / 4;
      *op = code % 4;
      return true;
    }
  }
  return false;
}

static bool tcgen05_is_warp_leader(const ptx_thread_info *thread) {
  return thread->get_laneid() == 0;
}

static flash_gpgpu_sim::tcgen05_tmem_scope_t
tcgen05_tmem_scope(const ptx_instruction *pI, const ptx_thread_info *thread) {
  unsigned sm_id = thread->get_hw_sid();
  if (sm_id == (unsigned)-1)
    sm_id = 0;

  unsigned cta_id = thread->get_hw_ctaid();
  if (cta_id == (unsigned)-1)
    cta_id = thread->get_flat_ctaid();

  (void)pI;
  return flash_gpgpu_sim::tcgen05_tmem_scope_t{sm_id, cta_id, 1};
}

// Shape/num decoding for tcgen05.ld/st. The .num qualifier is the
// repeat factor; the vector size must match the shape x num table.
static bool tcgen05_ldst_shape_num(const ptx_instruction *pI,
                                   flash_gpgpu_sim::tcgen05_ldst_shape_t *shape,
                                   unsigned *num) {
  using flash_gpgpu_sim::tcgen05_ldst_shape_t;
  *num = 1;
  bool have_shape = false;
  for (int option : pI->get_options()) {
    switch (option) {
      case TCGEN05_32X32B_OPTION:
        *shape = tcgen05_ldst_shape_t::k32x32b;
        have_shape = true;
        break;
      case TCGEN05_16X64B_OPTION:
        *shape = tcgen05_ldst_shape_t::k16x64b;
        have_shape = true;
        break;
      case TCGEN05_16X128B_OPTION:
        *shape = tcgen05_ldst_shape_t::k16x128b;
        have_shape = true;
        break;
      case TCGEN05_16X256B_OPTION:
        *shape = tcgen05_ldst_shape_t::k16x256b;
        have_shape = true;
        break;
      case TCGEN05_16X32BX2_OPTION:
        *shape = tcgen05_ldst_shape_t::k16x32bx2;
        have_shape = true;
        break;
      case X1_OPTION: *num = 1; break;
      case X2_OPTION: *num = 2; break;
      case X4_OPTION: *num = 4; break;
      case X8_OPTION: *num = 8; break;
      case X16_OPTION: *num = 16; break;
      case X32_OPTION: *num = 32; break;
      case X64_OPTION: *num = 64; break;
      case X128_OPTION: *num = 128; break;
      default: break;
    }
  }
  return have_shape;
}

// Cell address for one register of this lane. split_off is the
// immHalfSplitoff added to taddr for the second .16x32bx2 access;
// pack/unpack doubles the column footprint. The taddr lane field is
// authoritative for the warp's 32-lane slab: the access restriction is
// not an implicit warp offset, so none is added.
static uint32_t tcgen05_ldst_cell(uint32_t taddr, uint32_t split_off,
                                  flash_gpgpu_sim::tcgen05_ldst_shape_t shape,
                                  unsigned lane, unsigned reg, bool packed,
                                  unsigned half) {
  const auto coord = flash_gpgpu_sim::tcgen05_ldst_coord(shape, lane, reg);
  const uint32_t base = taddr + (coord.access ? split_off : 0);
  const auto decoded = flash_gpgpu_sim::tcgen05_decode_tmem_address(base);
  const unsigned column =
      decoded.column + (packed ? 2 * coord.column + half : coord.column);
  return flash_gpgpu_sim::tcgen05_encode_tmem_address(decoded.lane + coord.row,
                                                      column);
}

static ptx_reg_t tcgen05_read_operand(const ptx_instruction *pI,
                                      ptx_thread_info *thread,
                                      unsigned operand_index) {
  assert(operand_index < pI->get_num_operands());
  const operand_info &op = pI->operand_lookup(operand_index);
  return thread->get_operand_value(op, op, B32_TYPE, thread, 1);
}

static ptx_reg_t tcgen05_read_u64_operand(const ptx_instruction *pI,
                                          ptx_thread_info *thread,
                                          unsigned operand_index) {
  assert(operand_index < pI->get_num_operands());
  const operand_info &op = pI->operand_lookup(operand_index);
  return thread->get_operand_value(op, op, B64_TYPE, thread, 1);
}

static mem_addr_t tcgen05_eval_address(const operand_info &op,
                                       ptx_thread_info *thread) {
  ptx_reg_t addr = thread->get_operand_value(op, op, B32_TYPE, thread, 0);
  return addr.u32;
}

static enum _memory_space_t tcgen05_effective_space(const operand_info &op) {
  if (op.get_addr_space() != undefined_space)
    return op.get_addr_space();
  if (op.is_shared())
    return shared_space;
  if (op.is_memory_operand() || op.get_type() == address_t ||
      op.get_type() == symbolic_t) {
    const symbol *sym = op.get_symbol();
    if (sym->is_global())
      return global_space;
    if (sym->is_local())
      return local_space;
  }
  return undefined_space;
}

static void tcgen05_write_u32_destination(
    const ptx_instruction *pI, ptx_thread_info *thread, const operand_info &dst,
    uint32_t value, enum _memory_space_t default_space = undefined_space) {
  ptx_reg_t data;
  data.u32 = value;

  if (dst.is_reg()) {
    thread->set_operand_value(dst, data, B32_TYPE, thread, pI);
    return;
  }

  enum _memory_space_t space = tcgen05_effective_space(dst);
  if (space == undefined_space && default_space != undefined_space) {
    space = default_space;
  }
  mem_addr_t addr = tcgen05_eval_address(dst, thread);
  switch (space) {
  case shared_space:
    thread->m_shared_mem->write(addr, sizeof(uint32_t), &data.u128, thread, pI);
    thread->m_last_effective_address = addr;
    thread->m_last_memory_space = shared_space;
    return;
  case global_space:
    thread->get_global_memory()->write(addr, sizeof(uint32_t), &data.u128,
                                       thread, pI);
    thread->m_last_effective_address = addr;
    thread->m_last_memory_space = global_space;
    return;
  case local_space:
    thread->m_local_mem->write(addr, sizeof(uint32_t), &data.u128, thread, pI);
    thread->m_last_effective_address = addr;
    thread->m_last_memory_space = local_space;
    return;
  default:
    printf("GPGPU-Sim PTX: ERROR ** tcgen05.alloc destination is not a "
           "supported b32 register or memory operand: %s\n",
           dst.name().c_str());
    abort();
  }
}

static std::vector<uint32_t>
tcgen05_read_vector_words(const operand_info &src, ptx_thread_info *thread) {
  assert(src.is_vector());
  unsigned nelem = src.get_vect_nelem();
  std::vector<uint32_t> values(nelem, 0);
  for (unsigned i = 0; i < nelem; ++i) {
    const symbol *sym = src.vec_symbol(i);
    if (sym && strcmp(sym->name().c_str(), "_") != 0) {
      values[i] = thread->get_reg(sym).u32;
    }
  }
  return values;
}

static void tcgen05_write_vector_words(const operand_info &dst,
                                       ptx_thread_info *thread,
                                       const std::vector<uint32_t> &values) {
  assert(dst.is_vector());
  assert(dst.get_vect_nelem() == values.size());
  for (unsigned i = 0; i < values.size(); ++i) {
    const symbol *sym = dst.vec_symbol(i);
    if (sym && strcmp(sym->name().c_str(), "_") != 0) {
      ptx_reg_t value;
      value.u32 = values[i];
      thread->set_reg(sym, value);
      if (i == 0)
        thread->m_last_set_operand_value = value;
    }
  }
}

static void tcgen05_set_commit_mbarrier_info(const ptx_instruction *pI,
                                             ptx_thread_info *thread,
                                             uint32_t addr) {
  inst_t::mbarrier_info_t info;
  if (tcgen05_is_warp_leader(thread)) {
    info.bar_id = addr;
    info.bar_count = 1;
    if (tcgen05_has_option(pI, MULTICAST_CLUSTER_OPTION) &&
        pI->get_num_operands() >= 2) {
      // tcgen05.commit...multicast::cluster.b64 [mbar], ctaMask
      info.has_cta_mask = true;
      info.cta_mask = static_cast<uint16_t>(
          thread
              ->get_operand_value(pI->operand_lookup(1),
                                  pI->operand_lookup(1), U32_TYPE, thread, 1)
              .u32 &
          0xffff);
    }
  }
  const_cast<ptx_instruction *>(pI)->set_mbarrier_info(thread->get_laneid(),
                                                       info);
}

static bool tcgen05_read_enable_input_d(const operand_info &op,
                                        ptx_thread_info *thread) {
  if (op.is_reg() && op.get_symbol() &&
      op.get_symbol()->type()->get_key().scalar_type() == PRED_TYPE) {
    ptx_reg_t predicate =
        thread->get_operand_value(op, op, PRED_TYPE, thread, 1);
    // PTX: D = A*B + D when enable-input-d is true, D = A*B when false.
    return (predicate.pred & 0x1) != 0;
  }

  ptx_reg_t value = thread->get_operand_value(op, op, B32_TYPE, thread, 1);
  return value.u32 != 0;
}

// Linearized shared-memory read: elements are taken contiguously from
// the descriptor start address (no swizzle/LBO/SBO/transpose modeling).
// This is the layout model the .ws/collector forms (#121) and the
// sparse/CTA-pair forms were built and tested against; a descriptor
// that carries a swizzle mode or LBO/SBO instead selects the canonical
// gather (tcgen05_read_shared_matrix_logical below) on the datapath
// path, and plain tcgen05.mma.ws/.collector always gathers linearized.
template <typename T>
static std::vector<T> tcgen05_read_shared_linearized(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc, uint32_t nelem,
    memory_space *smem, ptx_thread_info *thread) {
  if (desc.leading_dimension_absolute)
    tcgen05_fail("tcgen05 MMA absolute leading-dimension mode is not "
                 "implemented");
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid()) && desc.swizzle_mode != 0) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "shared_desc swizzle=%u linearized start=%u "
                      "nelem=%u\n",
                      desc.swizzle_mode, desc.start_address, nelem);
  }
  std::vector<T> values(nelem, 0);
  for (uint32_t i = 0; i < nelem; ++i) {
    smem->read(desc.start_address + i * sizeof(T), sizeof(T), &values[i]);
  }
  return values;
}

// Gather an (mn_dim x k_dim) f16/bf16 operand from shared memory through
// its matrix descriptor, honoring the canonical layout (swizzle mode,
// LBO/SBO, major-ness). Values are returned in the indexing
// tcgen05_mma_f16_compute_words expects operands in their stored
// orientation: A transposed / B non-transposed are k-first in the vector
// (index k * mn_dim + mn), A non-transposed / B transposed are mn-first
// (index mn * k_dim + k). vector_k_first selects between the two.
static std::vector<uint16_t> tcgen05_read_shared_f16_matrix(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc, uint32_t mn_dim,
    uint32_t k_dim, bool mn_major, bool vector_k_first,
    ptx_thread_info *thread) {
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "shared_desc swizzle=%u start=%u lbo=%u sbo=%u "
                      "mn=%u k=%u mn_major=%u\n",
                      desc.swizzle_mode, desc.start_address,
                      desc.leading_dimension_byte_offset,
                      desc.stride_dimension_byte_offset, mn_dim, k_dim,
                      mn_major ? 1 : 0);
  }

  std::vector<uint16_t> values(mn_dim * k_dim, 0);
  for (uint32_t mn = 0; mn < mn_dim; ++mn) {
    for (uint32_t k = 0; k < k_dim; ++k) {
      const uint32_t address = flash_gpgpu_sim::tcgen05_shared_matrix_address(
          desc, mn, k, mn_major, sizeof(uint16_t));
      uint16_t value = 0;
      thread->m_shared_mem->read(address, sizeof(uint16_t), &value);
      values[vector_k_first ? k * mn_dim + mn : mn * k_dim + k] = value;
    }
  }
  return values;
}

// Gather a tcgen05.cp source matrix (rows x words_per_row 32-bit words)
// from shared memory through its matrix descriptor. The copy shape is in
// 128-bit elements and the source uses the K-major canonical layout, as
// for a shared-memory A operand. Values are returned row-major by word.
static std::vector<uint32_t> tcgen05_read_shared_words_matrix(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc, uint32_t rows,
    uint32_t words_per_row, ptx_thread_info *thread, uint32_t row_stride = 1) {
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "cp shared_desc swizzle=%u start=%u lbo=%u sbo=%u "
                      "rows=%u row_words=%u\n",
                      desc.swizzle_mode, desc.start_address,
                      desc.leading_dimension_byte_offset,
                      desc.stride_dimension_byte_offset, rows, words_per_row);
  }

  std::vector<uint32_t> values(rows * words_per_row, 0);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t word = 0; word < words_per_row; ++word) {
      const uint32_t byte_column = word * sizeof(uint32_t);
      const uint32_t address = flash_gpgpu_sim::tcgen05_shared_matrix_address(
                                   desc, row * row_stride, byte_column / 16,
                                   /*mn_major=*/false, /*element_bytes=*/16) +
                               byte_column % 16;
      thread->m_shared_mem->read(address, sizeof(uint32_t),
                                 &values[row * words_per_row + word]);
    }
  }
  return values;
}

static unsigned tcgen05_option_count(const ptx_instruction *pI, int option) {
  unsigned count = 0;
  std::list<int> options = pI->get_options();
  for (std::list<int>::const_iterator i = options.begin(); i != options.end();
       ++i) {
    if (*i == option)
      ++count;
  }
  return count;
}

[[noreturn]] static void tcgen05_cp_fatal(const char *message) {
  fprintf(stderr, "GPGPU-Sim: %s\n", message);
  abort();
}

// Decode and validate the tcgen05.cp qualifiers. Illegal combinations
// abort with the violated constraint named, in release builds too,
// instead of being silently ignored (the previous behavior for the
// multicast qualifiers) or failing to parse (decompression formats).
static void tcgen05_decode_cp_qualifiers(
    const ptx_instruction *pI, flash_gpgpu_sim::tcgen05_cp_shape_t *shape,
    flash_gpgpu_sim::tcgen05_cp_multicast_t *multicast,
    flash_gpgpu_sim::tcgen05_cp_src_fmt_t *src_fmt) {
  using flash_gpgpu_sim::tcgen05_cp_multicast_t;
  using flash_gpgpu_sim::tcgen05_cp_shape_t;
  using flash_gpgpu_sim::tcgen05_cp_src_fmt_t;

  const struct {
    int option;
    tcgen05_cp_shape_t shape;
  } shapes[] = {
      {TCGEN05_128X256B_OPTION, tcgen05_cp_shape_t::k128x256b},
      {TCGEN05_128X128B_OPTION, tcgen05_cp_shape_t::k128x128b},
      {TCGEN05_64X128B_OPTION, tcgen05_cp_shape_t::k64x128b},
      {TCGEN05_32X128B_OPTION, tcgen05_cp_shape_t::k32x128b},
      {TCGEN05_4X256B_OPTION, tcgen05_cp_shape_t::k4x256b},
  };
  unsigned shape_count = 0;
  for (const auto &entry : shapes) {
    unsigned count = tcgen05_option_count(pI, entry.option);
    shape_count += count;
    if (count != 0)
      *shape = entry.shape;
  }
  if (shape_count != 1)
    tcgen05_cp_fatal("tcgen05.cp requires exactly one shape qualifier "
                     "(.128x256b/.4x256b/.128x128b/.64x128b/.32x128b)");

  const struct {
    int option;
    tcgen05_cp_multicast_t multicast;
  } multicasts[] = {
      {TCGEN05_WARPX2_02_13_OPTION, tcgen05_cp_multicast_t::kWarpx2_02_13},
      {TCGEN05_WARPX2_01_23_OPTION, tcgen05_cp_multicast_t::kWarpx2_01_23},
      {TCGEN05_WARPX4_OPTION, tcgen05_cp_multicast_t::kWarpx4},
  };
  *multicast = tcgen05_cp_multicast_t::kNone;
  unsigned multicast_count = 0;
  for (const auto &entry : multicasts) {
    unsigned count = tcgen05_option_count(pI, entry.option);
    multicast_count += count;
    if (count != 0)
      *multicast = entry.multicast;
  }
  if (multicast_count > 1)
    tcgen05_cp_fatal("tcgen05.cp takes at most one multicast qualifier");

  unsigned dst_fmt_count = tcgen05_option_count(pI, TCGEN05_B8X16_OPTION);
  unsigned b6_count = tcgen05_option_count(pI, TCGEN05_B6X16_P32_OPTION);
  unsigned b4_count = tcgen05_option_count(pI, TCGEN05_B4X16_P64_OPTION);
  *src_fmt = b6_count != 0 ? tcgen05_cp_src_fmt_t::kB6x16P32
             : b4_count != 0 ? tcgen05_cp_src_fmt_t::kB4x16P64
                             : tcgen05_cp_src_fmt_t::kNone;

  const char *error = flash_gpgpu_sim::tcgen05_cp_qualifier_error(
      *shape, *multicast, dst_fmt_count, b6_count + b4_count);
  if (error != nullptr)
    tcgen05_cp_fatal(error);
}

static std::vector<uint32_t>
tcgen05_read_disable_output_lane(const operand_info &op,
                                 ptx_thread_info *thread, unsigned cta_group) {
  assert(op.is_vector());
  const unsigned expected = cta_group == 2 ? 8 : 4;
  if (op.get_vect_nelem() != expected)
    tcgen05_fail("tcgen05.mma disable-output-lane vector must have 4 "
                 "elements for cta_group::1 and 8 for cta_group::2");
  return tcgen05_read_vector_words(op, thread);
}

static bool tcgen05_is_block_scaled(flash_gpgpu_sim::tcgen05_mma_kind_t kind) {
  return kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF8F6F4 ||
         kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4 ||
         kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4NVF4;
}

static bool tcgen05_is_narrow(flash_gpgpu_sim::tcgen05_mma_kind_t kind) {
  return kind != flash_gpgpu_sim::TCGEN05_MMA_KIND_F16 &&
         kind != flash_gpgpu_sim::TCGEN05_MMA_KIND_TF32;
}

// The .scale_vectorsize qualifier as written.  When it is omitted
// the PTX default is .block32 (the only form common to every mx
// kind), so an omitted qualifier is legal, not an error.  The
// descriptor decoder resolves the qualifier against kind and K
// into the effective scale-factor count.
static flash_gpgpu_sim::tcgen05_scale_qualifier_t
tcgen05_scale_qualifier(const ptx_instruction *pI) {
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_1X_OPTION))
    return flash_gpgpu_sim::TCGEN05_SCALE_QUALIFIER_VEC_1X;
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_2X_OPTION))
    return flash_gpgpu_sim::TCGEN05_SCALE_QUALIFIER_VEC_2X;
  if (tcgen05_has_option(pI, TCGEN05_SCALE_VEC_4X_OPTION))
    return flash_gpgpu_sim::TCGEN05_SCALE_QUALIFIER_VEC_4X;
  if (tcgen05_has_option(pI, TCGEN05_BLOCK16_OPTION))
    return flash_gpgpu_sim::TCGEN05_SCALE_QUALIFIER_BLOCK16;
  return flash_gpgpu_sim::TCGEN05_SCALE_QUALIFIER_BLOCK32;
}

// Gather one MN-major (transposed) narrow operand from shared
// memory into logical row-major element order (rows x k, row = M/N
// index).  Only 8-bit formats may be MN-major (descriptor decode
// rejects sub-byte transpose and mxf4 transpose), so each element
// is the byte at its M/N position within the K line's 16B chunk.
static std::vector<uint32_t> tcgen05_read_shared_narrow_mn_major(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc,
    flash_gpgpu_sim::tcgen05_mma_kind_t kind, uint8_t format, uint32_t rows,
    uint32_t k, memory_space *smem) {
  assert(kind != flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4 &&
         kind != flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4NVF4 &&
         "TCGen05 mxf4 operands are K-major only");
  assert((kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_I8 ||
          flash_gpgpu_sim::tcgen05_narrow_format_bits(format) == 8) &&
         "TCGen05 MN-major narrow operands require an 8-bit format");
  std::vector<uint32_t> values(rows * k, 0);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t kk = 0; kk < k; ++kk) {
      const uint32_t chunk_addr =
          flash_gpgpu_sim::tcgen05_shared_mn_major_chunk_address(
              desc, kk, (row / 16) * 16, rows);
      uint8_t byte = 0;
      smem->read(chunk_addr + (row % 16), 1, &byte);
      values[row * k + kk] = byte;
    }
  }
  return values;
}

static std::vector<uint32_t> tcgen05_transpose_matrix(
    const std::vector<uint32_t> &values, uint32_t rows, uint32_t cols) {
  std::vector<uint32_t> transposed(rows * cols, 0);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t col = 0; col < cols; ++col)
      transposed[col * rows + row] = values[row * cols + col];
  return transposed;
}

// Gather one K-major narrow operand from shared memory into logical
// row-major element order (rows x k).  Element packing follows PTX:
// 8-bit formats are one byte per element; 6/4-bit formats in
// f8f6f4/mxf8f6f4 occupy padded containers (16 elements per 16B for
// f4, 16 elements per 32B pair of chunks for f6), while mxf4 kinds
// pack two E2M1 elements per byte, low nibble first.
static std::vector<uint32_t> tcgen05_read_shared_narrow_k_major(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc,
    flash_gpgpu_sim::tcgen05_mma_kind_t kind, uint8_t format, uint32_t rows,
    uint32_t k, memory_space *smem) {
  const bool mxf4 = kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4 ||
                    kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4NVF4;
  const uint32_t bits =
      mxf4 ? 4 : (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_I8
                      ? 8
                      : flash_gpgpu_sim::tcgen05_narrow_format_bits(format));
  // Packed bytes per row in the descriptor's K extent.
  uint32_t row_bytes;
  if (mxf4)
    row_bytes = k / 2;
  else if (bits == 8)
    row_bytes = k;
  else if (bits == 4)
    row_bytes = k; // padded: one byte container per element group slot
  else
    row_bytes = k * 2; // f6 padded containers

  std::vector<uint32_t> values(rows * k, 0);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t kk = 0; kk < k; ++kk) {
      uint32_t byte_offset;
      uint32_t bit_offset;
      if (mxf4) {
        byte_offset = kk / 2;
        bit_offset = (kk % 2) * 4;
      } else if (bits == 8) {
        byte_offset = kk;
        bit_offset = 0;
      } else if (bits == 4) {
        byte_offset = (kk / 16) * 16 + (kk % 16) / 2;
        bit_offset = ((kk % 16) % 2) * 4;
      } else {
        byte_offset = (kk / 16) * 32 + ((kk % 16) * 6) / 8;
        bit_offset = ((kk % 16) * 6) % 8;
      }
      const uint32_t chunk_byte = (byte_offset / 16) * 16;
      const uint32_t chunk_addr =
          flash_gpgpu_sim::tcgen05_shared_k_major_chunk_address(
              desc, row, chunk_byte, row_bytes);
      uint8_t byte = 0;
      smem->read(chunk_addr + (byte_offset % 16), 1, &byte);
      uint32_t element = byte >> bit_offset;
      if (bits == 6 && bit_offset > 2) {
        uint8_t next = 0;
        const uint32_t next_offset = byte_offset + 1;
        const uint32_t next_chunk = (next_offset / 16) * 16;
        const uint32_t next_addr =
            flash_gpgpu_sim::tcgen05_shared_k_major_chunk_address(
                desc, row, next_chunk, row_bytes);
        smem->read(next_addr + (next_offset % 16), 1, &next);
        element |= static_cast<uint32_t>(next) << (8 - bit_offset);
      }
      values[row * k + kk] = element & ((1u << bits) - 1);
    }
  }
  return values;
}

// A descriptor with no swizzle and zero LBO/SBO carries no canonical
// layout information; such operands keep the linearized gather the
// sparse/CTA-pair and .ws/collector models were built against. Any
// swizzle mode or stride selects the PTX canonical layout.
static bool tcgen05_desc_is_linearized(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc) {
  return desc.swizzle_mode == 0 &&
         desc.leading_dimension_byte_offset == 0 &&
         desc.stride_dimension_byte_offset == 0;
}

// Gather an (mn_dim x k_dim) operand from shared memory through its
// matrix descriptor in the PTX canonical layout (swizzle mode,
// LBO/SBO, major-ness), returned in logical row-major order
// (index mn * k_dim + k) regardless of the stored orientation.
template <typename T>
static std::vector<T> tcgen05_read_shared_matrix_logical(
    const flash_gpgpu_sim::tcgen05_shared_descriptor_t &desc, uint32_t mn_dim,
    uint32_t k_dim, bool mn_major, memory_space *smem,
    ptx_thread_info *thread) {
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "shared_desc swizzle=%u start=%u lbo=%u sbo=%u "
                      "mn=%u k=%u mn_major=%u\n",
                      desc.swizzle_mode, desc.start_address,
                      desc.leading_dimension_byte_offset,
                      desc.stride_dimension_byte_offset, mn_dim, k_dim,
                      mn_major ? 1 : 0);
  }
  std::vector<T> values(static_cast<size_t>(mn_dim) * k_dim, 0);
  for (uint32_t mn = 0; mn < mn_dim; ++mn) {
    for (uint32_t k = 0; k < k_dim; ++k) {
      const uint32_t address = flash_gpgpu_sim::tcgen05_shared_matrix_address(
          desc, mn, k, mn_major, sizeof(T));
      smem->read(address, sizeof(T), &values[mn * k_dim + k]);
    }
  }
  return values;
}

void handle_tcgen05_alloc_inst(const ptx_instruction *pI,
                               ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  if (tcgen05_cta_group(pI) == 2)
    tcgen05_resolve_peer(thread, nullptr);
  assert(pI->get_num_operands() >= 2);

  const operand_info &dst = pI->operand_lookup(0);
  uint32_t ncols = tcgen05_read_operand(pI, thread, 1).u32;
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  tcgen05_clear_collectors(scope);
  uint32_t base = manager.alloc(scope, ncols);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "alloc line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "base=%u ncols=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, base, ncols);
  }
  tcgen05_write_u32_destination(pI, thread, dst, base, shared_space);
}

void handle_tcgen05_dealloc_inst(const ptx_instruction *pI,
                                 ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  assert(pI->get_num_operands() >= 2);

  uint32_t base = tcgen05_read_operand(pI, thread, 0).u32;
  uint32_t ncols = tcgen05_read_operand(pI, thread, 1).u32;
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "dealloc line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "base=%u ncols=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, base, ncols);
  }
  tcgen05_clear_collectors(scope);
  manager.dealloc(scope, base, ncols);
}

void handle_tcgen05_relinq_inst(const ptx_instruction *pI,
                                ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  manager.relinquish_alloc_permit(tcgen05_tmem_scope(pI, thread));
}

// tcgen05.mma execution.  The plain form is unified for every kind,
// dense and sparse, cta_group::1 and ::2:
//
//   f16/tf32/f8f6f4/i8:  [d], a, b, [sp-meta], idesc
//                        {, disable-output-lane}, enable-input-d
//                        {, scale-input-d (f16/tf32 only)}
//   mx kinds (.block_scale): [d], a, b, [sp-meta], idesc,
//                        [scale-A], [scale-B], enable-input-d
//                        (no disable-output-lane, no scale-input-d)
//
// The sp-meta operand sits after b-desc and before idesc.  A may be
// a shared-memory descriptor or a TMEM address in every plain form.
// Sparse A is packed Mx(K/2); B and D use the full logical K/N.
// The .ws/collector f16 forms keep their cta_group::1 path below.
void handle_tcgen05_mma_inst(const ptx_instruction *pI,
                             ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  assert(pI->get_num_operands() >= 5);
  unsigned kind_count = 0;
  const flash_gpgpu_sim::tcgen05_mma_kind_t kind =
      tcgen05_mma_kind(pI, &kind_count);
  if (tcgen05_has_option(pI, TCGEN05_KIND_TI16_OPTION))
    tcgen05_fatal(pI, "tcgen05.mma kind::ti16 is PTX ISA 9.4 / sm_107f "
                      "and is not implemented");
  if (kind_count != 1)
    tcgen05_fatal(pI, "tcgen05.mma needs exactly one .kind qualifier");
  const unsigned cta_group = tcgen05_cta_group(pI);
  const bool sparse = tcgen05_has_option(pI, TCGEN05_SP_OPTION);
  const bool is_ws = tcgen05_has_option(pI, TCGEN05_WS_OPTION);
  bool collector_is_b = is_ws;
  unsigned collector_buffer = 0;
  unsigned collector_op = TCGEN05_COLLECTOR_DISCARD;
  const bool has_collector = tcgen05_collector_qualifier(
      pI, &collector_is_b, &collector_buffer, &collector_op);
  if (has_collector && collector_is_b != is_ws) {
    fprintf(stderr,
            "GPGPU-Sim: tcgen05.mma%s collector must target matrix %s: "
            "%s\n",
            is_ws ? ".ws" : "", is_ws ? "B" : "A", pI->to_string().c_str());
    abort();
  }
  if (tcgen05_has_option(pI, TCGEN05_ASHIFT_OPTION))
    tcgen05_fatal(pI, "tcgen05.mma .ashift is not implemented");
  if ((is_ws || has_collector) &&
      kind != flash_gpgpu_sim::TCGEN05_MMA_KIND_F16)
    tcgen05_fatal(pI, "tcgen05.mma.ws/.collector is only implemented "
                      "for kind::f16");
  if ((is_ws || has_collector) && sparse)
    tcgen05_fatal(pI, "tcgen05.mma.ws/.collector sparse (.sp) form is "
                      "not implemented");
  if ((is_ws || has_collector) && cta_group != 1)
    tcgen05_fatal(pI, "tcgen05.mma.ws/.collector cta_group::2 is "
                      "PTX-legal but not implemented");
  const bool block_scaled = tcgen05_is_block_scaled(kind);
  const bool narrow = tcgen05_is_narrow(kind);
  const bool has_block_scale =
      tcgen05_has_option(pI, TCGEN05_BLOCK_SCALE_OPTION);
  const bool has_scale_vec =
      tcgen05_has_option(pI, TCGEN05_SCALE_VEC_1X_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_SCALE_VEC_2X_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_SCALE_VEC_4X_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_BLOCK16_OPTION) ||
      tcgen05_has_option(pI, TCGEN05_BLOCK32_OPTION);
  if (block_scaled && !has_block_scale)
    tcgen05_fail("tcgen05.mma mx kinds require the .block_scale "
                 "qualifier");
  if (!block_scaled && (has_block_scale || has_scale_vec))
    tcgen05_fail("tcgen05.mma .block_scale requires an mx kind");
  if (!block_scaled) {
    // The non-block-scaled kinds share the idesc M/N/sparsity layout, so
    // validate the shape (fatal, release builds too) before dispatch;
    // block-scaled idesc layouts differ and are validated by their
    // descriptor decoder below. The decoders additionally apply
    // the Table 38 shape sets (see descriptor.h).
    const uint32_t shape_idesc =
        tcgen05_read_operand(pI, thread, sparse ? 4 : 3).u32;
    const bool idesc_sparse = ((shape_idesc >> 2) & 0x1) != 0;
    const uint32_t m = ((shape_idesc >> 24) & 0x1f) << 4;
    const uint32_t n = ((shape_idesc >> 17) & 0x3f) << 3;
    const uint32_t k = tcgen05_mma_dense_k(kind) * (idesc_sparse ? 2 : 1);
    if (const char *error = tcgen05_mma_shape_error(kind, cta_group,
                                                    idesc_sparse, m, n, k)) {
      fprintf(stderr,
              "GPGPU-Sim PTX: ERROR ** invalid tcgen05.mma shape "
              "M=%u N=%u K=%u %s cta_group::%u: %s: %s\n",
              m, n, k, tcgen05_mma_kind_name(kind), cta_group, error,
              pI->to_string().c_str());
      abort();
    }
  }

  // Dispatch: every plain kind (dense or sparse, cta_group::1 or
  // ::2) executes on the datapath-layout path; .ws/.collector f16
  // executes on the cta_group::1 path below it.
  const bool datapath = !is_ws && !has_collector;
  const operand_info &d_tmem = pI->operand_lookup(0);
  const operand_info &a_desc_op = pI->operand_lookup(1);
  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope{0, 0, 1};
  const operand_info *enable_input_d_op = nullptr;
  uint32_t idesc = 0;
  uint32_t d_address = 0;
  uint32_t a_tmem_address = 0;
  bool a_in_tmem = false;
  // Datapath-path state.
  tcgen05_mma_descriptor_t desc;
  tcgen05_layout_t layout = TCGEN05_LAYOUT_D;
  uint32_t rows_per_cta = 0;
  uint32_t k_packed = 0;
  uint32_t lane_alignment = 0;
  tcgen05_tmem_address_t d_decoded{0, 0};
  uint32_t sp_meta_address = 0;
  uint32_t meta_chunks = 0;
  uint32_t scale_a_address = 0;
  uint32_t scale_b_address = 0;
  std::vector<uint32_t> disable_lane_mask;
  uint32_t scale_input_d = 0;
  // .ws/collector-path state.
  flash_gpgpu_sim::tcgen05_mma_descriptor_t mma_desc;
  uint32_t scale_vec = 0;

  if (datapath) {
  const unsigned idesc_operand = sparse ? 4 : 3;
  if (pI->get_num_operands() < idesc_operand + 2)
    tcgen05_fail("tcgen05.mma has too few operands");

  a_in_tmem = a_desc_op.is_memory_operand();
  uint32_t next_operand = idesc_operand + 1;
  uint32_t scale_a_operand = 0;
  uint32_t scale_b_operand = 0;
  if (block_scaled) {
    // [scale-A-tmem], [scale-B-tmem], enable-input-d; PTX has no
    // disable-output-lane or scale-input-d in this form.
    if (pI->get_num_operands() != next_operand + 3)
      tcgen05_fail("tcgen05.mma block-scaled form requires exactly "
                   "[scale-A], [scale-B], enable-input-d after idesc "
                   "(no disable-output-lane / scale-input-d)");
    scale_a_operand = next_operand++;
    scale_b_operand = next_operand++;
  } else if (next_operand < pI->get_num_operands() &&
             pI->operand_lookup(next_operand).is_vector()) {
    disable_lane_mask = tcgen05_read_disable_output_lane(
        pI->operand_lookup(next_operand), thread, cta_group);
    ++next_operand;
  }
  if (next_operand >= pI->get_num_operands())
    tcgen05_fail("tcgen05.mma is missing the enable-input-d operand");
  enable_input_d_op = &pI->operand_lookup(next_operand++);
  if (next_operand < pI->get_num_operands()) {
    if (kind != flash_gpgpu_sim::TCGEN05_MMA_KIND_F16 &&
        kind != flash_gpgpu_sim::TCGEN05_MMA_KIND_TF32)
      tcgen05_fail("tcgen05.mma scale-input-d is only valid for "
                   "kind::f16 and kind::tf32");
    scale_input_d = tcgen05_read_operand(pI, thread, next_operand++).u32;
  }
  if (next_operand != pI->get_num_operands())
    tcgen05_fail("tcgen05.mma has unexpected extra operands");

  idesc = tcgen05_read_operand(pI, thread, idesc_operand).u32;
  if (block_scaled) {
    const unsigned compute_capability =
        static_cast<unsigned>(thread->get_gpu()->compute_capability_major()) *
            10 +
        static_cast<unsigned>(thread->get_gpu()->compute_capability_minor());
    desc = tcgen05_decode_block_scaled_mma_descriptor(
        idesc, cta_group, kind, tcgen05_scale_qualifier(pI),
        compute_capability, sparse);
    scale_vec = desc.scale_vec;
  } else if (narrow) {
    desc = tcgen05_decode_narrow_mma_descriptor(idesc, cta_group, kind,
                                                sparse);
  } else {
    desc = tcgen05_decode_mma_descriptor(idesc, kind, cta_group, sparse);
  }
  layout = tcgen05_mma_layout(desc);
  rows_per_cta = tcgen05_rows_per_cta(desc);
  k_packed = sparse ? desc.k / 2 : desc.k;
  meta_chunks = !sparse ? 0 : (narrow ? 16 : 8);

  d_address = tcgen05_eval_address(d_tmem, thread);
  d_decoded = tcgen05_decode_tmem_address(d_address);
  lane_alignment = d_decoded.lane;
  if (tcgen05_layout_half_datapath(layout)) {
    if (lane_alignment != 0 && lane_alignment != 16)
      tcgen05_fail("tcgen05.mma half-datapath layout (M=64 "
                   "cta_group::1 or M=128 cta_group::2 sparse) "
                   "requires a d-tmem lane alignment of 0 or 16");
  } else if (lane_alignment != 0) {
    tcgen05_fail("tcgen05.mma d-tmem lane alignment must be 0 for "
                 "this datapath layout");
  }
  if (a_in_tmem) {
    a_tmem_address =
        static_cast<uint32_t>(tcgen05_eval_address(a_desc_op, thread));
    if (tcgen05_decode_tmem_address(a_tmem_address).lane != lane_alignment)
      tcgen05_fail("tcgen05.mma a-tmem lane alignment must match "
                   "d-tmem");
    if (desc.transpose_a)
      tcgen05_fail("tcgen05.mma transpose-A with A in Tensor Memory "
                   "is not a PTX form (A in TMEM is row-major only)");
  }
  if (sparse) {
    sp_meta_address = static_cast<uint32_t>(
        tcgen05_eval_address(pI->operand_lookup(3), thread));
    if (tcgen05_decode_tmem_address(sp_meta_address).lane != lane_alignment)
      tcgen05_fail("tcgen05.mma.sp sp-meta-tmem lane alignment must "
                   "match d-tmem");
  }
  if (block_scaled) {
    scale_a_address = static_cast<uint32_t>(
        tcgen05_eval_address(pI->operand_lookup(scale_a_operand), thread));
    scale_b_address = static_cast<uint32_t>(
        tcgen05_eval_address(pI->operand_lookup(scale_b_operand), thread));
  }

  } else {
  unsigned enable_input_d_operand = 4;
  if (block_scaled) {
    // [d], a, b, idesc, [scale-A], [scale-B], enable-input-d
    assert(pI->get_num_operands() >= 7);
    enable_input_d_operand = 6;
  } else if (pI->operand_lookup(4).is_vector()) {
    assert(pI->get_num_operands() >= 6);
    disable_lane_mask =
        tcgen05_read_disable_output_lane(pI->operand_lookup(4), thread, 1);
    for (uint32_t lane_mask : disable_lane_mask) {
      if (lane_mask != 0)
        tcgen05_fatal(pI, "tcgen05.mma disable-output-lane masks are not "
                          "implemented for .ws/.collector forms");
    }
    enable_input_d_operand = 5;
  }
  enable_input_d_op = &pI->operand_lookup(enable_input_d_operand);
  if (pI->get_num_operands() > enable_input_d_operand + 1) {
    uint64_t zcm =
        tcgen05_read_u64_operand(pI, thread, enable_input_d_operand + 1).u64;
    if (zcm != 0) {
      fprintf(stderr,
              "GPGPU-Sim: tcgen05.mma zero-column-mask descriptor is "
              "not implemented: %s\n",
              pI->to_string().c_str());
      abort();
    }
  }

  d_address = tcgen05_eval_address(d_tmem, thread);
  a_tmem_address =
      a_desc_op.is_memory_operand()
          ? static_cast<uint32_t>(tcgen05_eval_address(a_desc_op, thread))
          : 0;
  scope = tcgen05_tmem_scope(pI, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "mma line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "d=%u a_mem=%u kind=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, d_address,
                      a_desc_op.is_memory_operand() ? 1 : 0,
                      static_cast<unsigned>(kind));
  }
  idesc = tcgen05_read_operand(pI, thread, 3).u32;
  if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_F16) {
    mma_desc = flash_gpgpu_sim::tcgen05_decode_f16_mma_descriptor(
        idesc, tcgen05_cta_group(pI));
  } else if (block_scaled) {
    const unsigned compute_capability =
        static_cast<unsigned>(thread->get_gpu()->compute_capability_major()) *
            10 +
        static_cast<unsigned>(thread->get_gpu()->compute_capability_minor());
    mma_desc = flash_gpgpu_sim::tcgen05_decode_block_scaled_mma_descriptor(
        idesc, tcgen05_cta_group(pI), kind, tcgen05_scale_qualifier(pI),
        compute_capability);
    scale_vec = mma_desc.scale_vec;
  } else {
    mma_desc = flash_gpgpu_sim::tcgen05_decode_narrow_mma_descriptor(
        idesc, tcgen05_cta_group(pI), kind);
  }
  desc = mma_desc;
  }
  inst_t::tcgen05_dyn_info_t perf_info;
  perf_info.mma_work = 2ULL * desc.m * desc.n * desc.k;
  const_cast<ptx_instruction *>(pI)->set_tcgen05_dyn_info(thread->get_laneid(),
                                                          perf_info);
  if (datapath) {

  const tcgen05_tmem_scope_t local_scope = tcgen05_tmem_scope(pI, thread);

  // CTA-pair halves, indexed by pair position (0 = even rank,
  // 1 = odd rank). For cta_group::2 each CTA holds half the A rows
  // (and sparsity metadata / scale-A rows / D rows) in its own
  // TMEM/SMEM and half the B columns (and scale-B columns) in its
  // own SMEM/TMEM, at the same descriptor/TMEM offsets.
  struct cta_half_t {
    tcgen05_tmem_scope_t scope;
    memory_space *smem;
  };
  std::vector<cta_half_t> halves;
  if (cta_group == 1) {
    halves.push_back(cta_half_t{local_scope, thread->m_shared_mem});
  } else {
    unsigned issuer_rank = 0;
    tcgen05_peer_t peer = tcgen05_resolve_peer(thread, &issuer_rank);
    cta_half_t local{local_scope, thread->m_shared_mem};
    cta_half_t remote{peer.scope, peer.smem};
    if ((issuer_rank & 1u) == 0) {
      halves.push_back(local);
      halves.push_back(remote);
    } else {
      halves.push_back(remote);
      halves.push_back(local);
    }
  }

  const uint64_t a_desc_value =
      a_in_tmem ? 0 : tcgen05_read_u64_operand(pI, thread, 1).u64;
  const uint64_t b_desc_value = tcgen05_read_u64_operand(pI, thread, 2).u64;
  const tcgen05_shared_descriptor_t b_desc =
      tcgen05_decode_shared_descriptor(b_desc_value);
  const bool enable_input_d =
      tcgen05_read_enable_input_d(*enable_input_d_op, thread);
  const uint32_t n_per_cta = desc.n / cta_group;

  // Gather the full logical A (m x k, sparse-expanded), B (k x n),
  // scales and D input, compute, and write D back per CTA half.
  // Element type is uint16_t for kind::f16, uint32_t otherwise
  // (tf32 bit patterns; narrow elements in their low bits).
  auto gather_and_compute = [&](auto element_tag) {
    using element_t = decltype(element_tag);
    std::vector<element_t> a_full(static_cast<size_t>(desc.m) * desc.k, 0);
    std::vector<element_t> b_full(static_cast<size_t>(desc.k) * desc.n, 0);
    std::vector<uint8_t> scale_a_full;
    std::vector<uint8_t> scale_b_full;
    if (block_scaled) {
      scale_a_full.assign(static_cast<size_t>(desc.m) * scale_vec, 0);
      scale_b_full.assign(static_cast<size_t>(scale_vec) * desc.n, 0);
    }
    std::vector<uint32_t> input_d;
    if (enable_input_d)
      input_d.assign(static_cast<size_t>(desc.m) * desc.n, 0);

    for (uint32_t cta = 0; cta < cta_group; ++cta) {
      const cta_half_t &half = halves[cta];
      // --- A half (rows_per_cta x k_packed, logical order) ---
      std::vector<element_t> a_packed(
          static_cast<size_t>(rows_per_cta) * k_packed, 0);
      if (a_in_tmem) {
        // A in TMEM: rows on datapath lanes, K packed into 32-bit
        // columns.  f16: 2 elements/word; tf32: 1/word; narrow
        // byte-container kinds (f8f6f4/i8/mxf8f6f4, incl. f6/f4 in
        // 8-bit containers): 4/word; mxf4 kinds: 8 E2M1/word, low
        // nibble first.
        const tcgen05_tmem_address_t a_decoded =
            tcgen05_decode_tmem_address(a_tmem_address);
        const bool mxf4 = kind == TCGEN05_MMA_KIND_MXF4 ||
                          kind == TCGEN05_MMA_KIND_MXF4NVF4;
        const uint32_t elems_per_word =
            kind == TCGEN05_MMA_KIND_F16 ? 2
            : kind == TCGEN05_MMA_KIND_TF32 ? 1
            : mxf4 ? 8
                   : 4;
        const uint32_t words_per_row = k_packed / elems_per_word;
        std::vector<uint32_t> addresses;
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t word = 0; word < words_per_row; ++word)
            addresses.push_back(tcgen05_encode_tmem_address(
                tcgen05_a_tmem_lane(layout, lane_alignment, row),
                a_decoded.column + word));
        std::vector<uint32_t> words =
            manager.read_cells(half.scope, addresses);
        for (uint32_t row = 0; row < rows_per_cta; ++row) {
          for (uint32_t j = 0; j < k_packed; ++j) {
            const uint32_t word =
                words[row * words_per_row + j / elems_per_word];
            uint32_t element;
            if (elems_per_word == 1)
              element = word;
            else if (elems_per_word == 2)
              element = (j & 1) ? (word >> 16) : (word & 0xffff);
            else if (elems_per_word == 4)
              element = (word >> ((j % 4) * 8)) & 0xff;
            else
              element = (word >> ((j % 8) * 4)) & 0xf;
            if (narrow && !mxf4 &&
                kind != TCGEN05_MMA_KIND_I8)
              element &= (1u << tcgen05_narrow_format_bits(desc.a_type)) - 1;
            a_packed[row * k_packed + j] =
                static_cast<element_t>(element);
          }
        }
      } else if (narrow) {
        tcgen05_shared_descriptor_t a_desc =
            tcgen05_decode_shared_descriptor(a_desc_value);
        std::vector<uint32_t> gathered =
            desc.transpose_a
                ? tcgen05_read_shared_narrow_mn_major(
                      a_desc, kind, desc.a_type, rows_per_cta, k_packed,
                      half.smem)
                : tcgen05_read_shared_narrow_k_major(
                      a_desc, kind, desc.a_type, rows_per_cta, k_packed,
                      half.smem);
        a_packed.assign(gathered.begin(), gathered.end());
      } else {
        tcgen05_shared_descriptor_t a_desc =
            tcgen05_decode_shared_descriptor(a_desc_value);
        if (tcgen05_desc_is_linearized(a_desc)) {
          std::vector<element_t> storage =
              tcgen05_read_shared_linearized<element_t>(
                  a_desc, rows_per_cta * k_packed, half.smem, thread);
          for (uint32_t row = 0; row < rows_per_cta; ++row)
            for (uint32_t j = 0; j < k_packed; ++j)
              a_packed[row * k_packed + j] =
                  desc.transpose_a ? storage[j * rows_per_cta + row]
                                   : storage[row * k_packed + j];
        } else {
          a_packed = tcgen05_read_shared_matrix_logical<element_t>(
              a_desc, rows_per_cta, k_packed, desc.transpose_a, half.smem,
              thread);
        }
      }
      // --- sparsity metadata + expansion ---
      std::vector<element_t> a_dense;
      if (sparse) {
        const tcgen05_tmem_address_t meta_decoded =
            tcgen05_decode_tmem_address(sp_meta_address);
        std::vector<uint32_t> addresses;
        std::vector<tcgen05_sparse_meta_cell_t> cells;
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t chunk = 0; chunk < meta_chunks; ++chunk) {
            tcgen05_sparse_meta_cell_t cell = tcgen05_sparse_meta_cell(
                layout, lane_alignment, desc.sparsity_selector, row,
                chunk);
            cells.push_back(cell);
            addresses.push_back(tcgen05_encode_tmem_address(
                cell.lane, meta_decoded.column + cell.column));
          }
        std::vector<uint32_t> words =
            manager.read_cells(half.scope, addresses);
        std::vector<uint32_t> meta_indices(cells.size(), 0);
        for (size_t i = 0; i < cells.size(); ++i)
          meta_indices[i] = (words[i] >> cells[i].bit_offset) & 0xf;
        tcgen05_mma_descriptor_t half_desc = desc;
        half_desc.m = rows_per_cta;
        if (kind == TCGEN05_MMA_KIND_F16) {
          std::vector<uint16_t> packed(a_packed.begin(), a_packed.end());
          std::vector<uint16_t> expanded =
              tcgen05_expand_sparse_a_f16(half_desc, packed, meta_indices);
          a_dense.assign(expanded.begin(), expanded.end());
        } else if (kind == TCGEN05_MMA_KIND_TF32) {
          std::vector<uint32_t> packed(a_packed.begin(), a_packed.end());
          std::vector<uint32_t> expanded =
              tcgen05_expand_sparse_a_tf32(half_desc, packed, meta_indices);
          a_dense.assign(expanded.begin(), expanded.end());
        } else {
          std::vector<uint32_t> packed(a_packed.begin(), a_packed.end());
          std::vector<uint32_t> expanded =
              tcgen05_expand_sparse_a_narrow(half_desc, packed,
                                             meta_indices);
          a_dense.assign(expanded.begin(), expanded.end());
        }
      } else {
        a_dense = a_packed;
      }
      for (uint32_t row = 0; row < rows_per_cta; ++row)
        for (uint32_t k = 0; k < desc.k; ++k)
          a_full[(cta * rows_per_cta + row) * desc.k + k] =
              a_dense[row * desc.k + k];

      // --- B half (k x n_per_cta in this CTA's shared memory) ---
      if (narrow) {
        std::vector<uint32_t> gathered;
        if (desc.transpose_b) {
          // MN-major storage; returns (col, k) logical order.
          gathered = tcgen05_read_shared_narrow_mn_major(
              b_desc, kind, desc.b_type, n_per_cta, desc.k, half.smem);
          for (uint32_t col = 0; col < n_per_cta; ++col)
            for (uint32_t k = 0; k < desc.k; ++k)
              b_full[k * desc.n + cta * n_per_cta + col] =
                  static_cast<element_t>(gathered[col * desc.k + k]);
        } else {
          gathered = tcgen05_read_shared_narrow_k_major(
              b_desc, kind, desc.b_type, n_per_cta, desc.k, half.smem);
          for (uint32_t col = 0; col < n_per_cta; ++col)
            for (uint32_t k = 0; k < desc.k; ++k)
              b_full[k * desc.n + cta * n_per_cta + col] =
                  static_cast<element_t>(gathered[col * desc.k + k]);
        }
      } else if (tcgen05_desc_is_linearized(b_desc)) {
        std::vector<element_t> b_storage =
            tcgen05_read_shared_linearized<element_t>(
                b_desc, desc.k * n_per_cta, half.smem, thread);
        for (uint32_t k = 0; k < desc.k; ++k)
          for (uint32_t col = 0; col < n_per_cta; ++col)
            b_full[k * desc.n + cta * n_per_cta + col] =
                desc.transpose_b ? b_storage[col * desc.k + k]
                                 : b_storage[k * n_per_cta + col];
      } else {
        // Canonical layout, returned as n_per_cta rows of k.
        std::vector<element_t> b_rows =
            tcgen05_read_shared_matrix_logical<element_t>(
                b_desc, n_per_cta, desc.k, desc.transpose_b, half.smem,
                thread);
        for (uint32_t col = 0; col < n_per_cta; ++col)
          for (uint32_t k = 0; k < desc.k; ++k)
            b_full[k * desc.n + cta * n_per_cta + col] =
                b_rows[col * desc.k + k];
      }

      // --- scale halves (block-scaled kinds) ---
      if (block_scaled) {
        std::vector<uint8_t> scale_a_half = manager.read_scale_matrix(
            half.scope, scale_a_address, rows_per_cta, scale_vec,
            desc.a_scale_factor_id);
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t v = 0; v < scale_vec; ++v)
            scale_a_full[(cta * rows_per_cta + row) * scale_vec + v] =
                scale_a_half[row * scale_vec + v];
        std::vector<uint8_t> scale_b_half = manager.read_scale_matrix(
            half.scope, scale_b_address, n_per_cta, scale_vec,
            desc.b_scale_factor_id);
        for (uint32_t col = 0; col < n_per_cta; ++col)
          for (uint32_t v = 0; v < scale_vec; ++v)
            scale_b_full[v * desc.n + cta * n_per_cta + col] =
                scale_b_half[col * scale_vec + v];
      }

      // --- D input half ---
      if (enable_input_d) {
        std::vector<uint32_t> addresses;
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t col = 0; col < desc.n; ++col) {
            tcgen05_tmem_cell_t cell =
                tcgen05_d_cell(layout, desc.n, lane_alignment, row, col);
            addresses.push_back(tcgen05_encode_tmem_address(
                cell.lane, d_decoded.column + cell.column));
          }
        std::vector<uint32_t> words =
            manager.read_cells(half.scope, addresses);
        for (uint32_t row = 0; row < rows_per_cta; ++row)
          for (uint32_t col = 0; col < desc.n; ++col)
            input_d[(cta * rows_per_cta + row) * desc.n + col] =
                words[row * desc.n + col];
      }
    }

    tcgen05_mma_descriptor_t compute_desc = desc;
    compute_desc.transpose_a = false;
    compute_desc.transpose_b = false;
    std::vector<uint32_t> output;
    if (kind == TCGEN05_MMA_KIND_F16) {
      std::vector<uint16_t> a(a_full.begin(), a_full.end());
      std::vector<uint16_t> b(b_full.begin(), b_full.end());
      output = tcgen05_mma_f16_compute_words(compute_desc, a, b, input_d,
                                             enable_input_d, scale_input_d);
    } else {
      // tf32 / narrow kinds: element_t is uint32_t here (the f16
      // instantiation never reaches this branch at run time, but
      // must still compile).
      std::vector<uint32_t> a(a_full.begin(), a_full.end());
      std::vector<uint32_t> b(b_full.begin(), b_full.end());
      if (kind == TCGEN05_MMA_KIND_TF32)
        output = tcgen05_mma_tf32_compute_words(
            compute_desc, a, b, input_d, enable_input_d, scale_input_d);
      else if (kind == TCGEN05_MMA_KIND_F8F6F4)
        output = tcgen05_mma_f8f6f4_compute_words(compute_desc, a, b,
                                                  input_d, enable_input_d);
      else if (kind == TCGEN05_MMA_KIND_I8)
        output = tcgen05_mma_i8_compute_words(compute_desc, a, b, input_d,
                                              enable_input_d);
      else
        output = tcgen05_mma_block_scaled_compute_words(
            compute_desc, scale_vec, a, b, scale_a_full, scale_b_full,
            input_d, enable_input_d);
    }

    // --- D output halves, honoring disable-output-lane ---
    for (uint32_t cta = 0; cta < cta_group; ++cta) {
      std::vector<uint32_t> addresses;
      std::vector<uint32_t> values;
      for (uint32_t row = 0; row < rows_per_cta; ++row) {
        for (uint32_t col = 0; col < desc.n; ++col) {
          tcgen05_tmem_cell_t cell =
              tcgen05_d_cell(layout, desc.n, lane_alignment, row, col);
          const uint32_t global_lane = cta * 128 + cell.lane;
          if (!disable_lane_mask.empty() &&
              ((disable_lane_mask[global_lane / 32] >>
                (global_lane % 32)) &
               1u))
            continue;
          addresses.push_back(tcgen05_encode_tmem_address(
              cell.lane, d_decoded.column + cell.column));
          values.push_back(
              output[(cta * rows_per_cta + row) * desc.n + col]);
        }
      }
      if (!addresses.empty())
        manager.write_cells(halves[cta].scope, addresses, values);
    }
  };

  if (kind == TCGEN05_MMA_KIND_F16)
    gather_and_compute(uint16_t{});
  else
    gather_and_compute(uint32_t{});
  } else {
  uint64_t a_desc_value = 0;
  if (!a_desc_op.is_memory_operand()) {
    a_desc_value = tcgen05_read_u64_operand(pI, thread, 1).u64;
  }
  uint64_t b_desc_value = tcgen05_read_u64_operand(pI, thread, 2).u64;
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(
        thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
        "mma_desc line=%u a=0x%016llx a_tmem=%u "
        "b=0x%016llx idesc=0x%08x\n",
        pI->source_line(), static_cast<unsigned long long>(a_desc_value),
        a_tmem_address, static_cast<unsigned long long>(b_desc_value), idesc);
  }
  flash_gpgpu_sim::tcgen05_shared_descriptor_t b_desc =
      flash_gpgpu_sim::tcgen05_decode_shared_descriptor(b_desc_value);
  bool enable_input_d = tcgen05_read_enable_input_d(*enable_input_d_op, thread);

  // f16 operands, resolved through the collector buffer when the
  // qualifier targets them (see resolve_collector below); the narrow /
  // block-scaled kinds gather their operands in their branch further down.
  std::vector<uint16_t> a_values;
  std::vector<uint16_t> b_values;
  if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_F16) {
    // .ws/.collector forms keep #121's linearized shared-memory layout
    // model; plain tcgen05.mma uses the canonical descriptor layout
    // (swizzle/LBO/SBO/transpose) via tcgen05_read_shared_f16_matrix.
    const bool linearized = is_ws || has_collector;
    // Resolve one multiplicand through its collector buffer when the
    // qualifier targets it.  ::use/::lastuse must not dereference the
    // descriptor: the matrix comes from the earlier ::fill.
    auto resolve_collector = [&](bool target_is_b, uint32_t expected,
                                 const std::vector<uint16_t> &from_memory,
                                 bool have_from_memory) {
      tcgen05_collector_key_t key{scope.sm_id, scope.cta_id, scope.cta_group,
                                  target_is_b, collector_buffer};
      std::lock_guard<std::mutex> lock(g_tcgen05_collector_mutex);
      if (collector_op == TCGEN05_COLLECTOR_FILL) {
        assert(have_from_memory);
        g_tcgen05_collectors[key] = from_memory;
        return from_memory;
      }
      if (collector_op == TCGEN05_COLLECTOR_USE ||
          collector_op == TCGEN05_COLLECTOR_LASTUSE) {
        auto it = g_tcgen05_collectors.find(key);
        if (it == g_tcgen05_collectors.end() || it->second.size() != expected) {
          fprintf(stderr,
                  "GPGPU-Sim: tcgen05.mma%s collector::%c%u::%s without a "
                  "valid prior fill of matching shape\n",
                  is_ws ? ".ws" : "", target_is_b ? 'b' : 'a', collector_buffer,
                  collector_op == TCGEN05_COLLECTOR_USE ? "use" : "lastuse");
          abort();
        }
        std::vector<uint16_t> values = it->second;
        if (collector_op == TCGEN05_COLLECTOR_LASTUSE)
          g_tcgen05_collectors.erase(it);
        return values;
      }
      g_tcgen05_collectors.erase(key); // ::discard (also the default)
      assert(have_from_memory);
      return from_memory;
    };
    const bool collector_on_a = !is_ws;
    const bool collector_use_a =
        collector_on_a && (collector_op == TCGEN05_COLLECTOR_USE ||
                           collector_op == TCGEN05_COLLECTOR_LASTUSE);
    const bool collector_use_b =
        is_ws && (collector_op == TCGEN05_COLLECTOR_USE ||
                  collector_op == TCGEN05_COLLECTOR_LASTUSE);

    if (!collector_use_a) {
      if (a_desc_op.is_memory_operand()) {
        a_values = manager.read_matrix_packed_u16(scope, a_tmem_address,
                                                  mma_desc.m, mma_desc.k);
      } else {
        flash_gpgpu_sim::tcgen05_shared_descriptor_t a_desc =
            flash_gpgpu_sim::tcgen05_decode_shared_descriptor(a_desc_value);
        a_values = linearized
                       ? tcgen05_read_shared_linearized<uint16_t>(
                             a_desc, mma_desc.m * mma_desc.k,
                             thread->m_shared_mem, thread)
                       : tcgen05_read_shared_f16_matrix(
                             a_desc, mma_desc.m, mma_desc.k,
                             mma_desc.transpose_a,
                             /*vector_k_first=*/mma_desc.transpose_a, thread);
      }
    }
    if (collector_on_a)
      a_values = resolve_collector(false, mma_desc.m * mma_desc.k, a_values,
                                   !collector_use_a);
    if (!collector_use_b)
      b_values = linearized
                     ? tcgen05_read_shared_linearized<uint16_t>(
                           b_desc, mma_desc.k * mma_desc.n,
                           thread->m_shared_mem, thread)
                     : tcgen05_read_shared_f16_matrix(
                           b_desc, mma_desc.n, mma_desc.k, mma_desc.transpose_b,
                           /*vector_k_first=*/!mma_desc.transpose_b, thread);
    if (is_ws)
      b_values = resolve_collector(true, mma_desc.k * mma_desc.n, b_values,
                                   !collector_use_b);

  }
  std::vector<uint32_t> input_d;
  if (enable_input_d) {
    input_d =
        manager.read_matrix_words(scope, d_address, mma_desc.m, mma_desc.n);
  }

  std::vector<uint32_t> output;
  if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_F16) {
    output = flash_gpgpu_sim::tcgen05_mma_f16_compute_words(
        mma_desc, a_values, b_values, input_d, enable_input_d);
  } else {
    // Gather A as m x k and B as n x k logical rows, whichever
    // majorness each descriptor declares, then hand compute the
    // orientation its transpose indexing expects (A: k x m when
    // transpose_a; B: n x k when transpose_b, else k x n).
    std::vector<uint32_t> a_values;
    if (a_desc_op.is_memory_operand()) {
      assert(!mma_desc.transpose_a &&
             "TCGen05 A operand in TMEM is K-major only");
      const bool mxf4 = kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4 ||
                        kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_MXF4NVF4;
      const uint32_t word_columns = mxf4 ? mma_desc.k / 8 : mma_desc.k / 4;
      std::vector<uint32_t> a_words = manager.read_matrix_words(
          scope, a_tmem_address, mma_desc.m, word_columns);
      a_values = flash_gpgpu_sim::tcgen05_unpack_tmem_narrow_words(
          mma_desc, a_words, word_columns);
    } else {
      flash_gpgpu_sim::tcgen05_shared_descriptor_t a_desc =
          flash_gpgpu_sim::tcgen05_decode_shared_descriptor(a_desc_value);
      a_values =
          mma_desc.transpose_a
              ? tcgen05_read_shared_narrow_mn_major(
                    a_desc, kind, mma_desc.a_type, mma_desc.m, mma_desc.k,
                    thread->m_shared_mem)
              : tcgen05_read_shared_narrow_k_major(
                    a_desc, kind, mma_desc.a_type, mma_desc.m, mma_desc.k,
                    thread->m_shared_mem);
    }
    if (mma_desc.transpose_a)
      a_values =
          tcgen05_transpose_matrix(a_values, mma_desc.m, mma_desc.k);
    std::vector<uint32_t> b_values =
        mma_desc.transpose_b
            ? tcgen05_read_shared_narrow_mn_major(
                  b_desc, kind, mma_desc.b_type, mma_desc.n, mma_desc.k,
                  thread->m_shared_mem)
            : tcgen05_read_shared_narrow_k_major(
                  b_desc, kind, mma_desc.b_type, mma_desc.n, mma_desc.k,
                  thread->m_shared_mem);
    std::vector<uint32_t> b_logical =
        mma_desc.transpose_b
            ? b_values
            : tcgen05_transpose_matrix(b_values, mma_desc.n, mma_desc.k);

    if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_F8F6F4) {
      output = flash_gpgpu_sim::tcgen05_mma_f8f6f4_compute_words(
          mma_desc, a_values, b_logical, input_d, enable_input_d);
    } else if (kind == flash_gpgpu_sim::TCGEN05_MMA_KIND_I8) {
      output = flash_gpgpu_sim::tcgen05_mma_i8_compute_words(
          mma_desc, a_values, b_logical, input_d, enable_input_d);
    } else {
      const uint32_t scale_a_address =
          tcgen05_eval_address(pI->operand_lookup(4), thread);
      const uint32_t scale_b_address =
          tcgen05_eval_address(pI->operand_lookup(5), thread);
      std::vector<uint8_t> scale_a = manager.read_scale_matrix(
          scope, scale_a_address, mma_desc.m, scale_vec,
          mma_desc.a_scale_factor_id);
      std::vector<uint8_t> scale_b_rows = manager.read_scale_matrix(
          scope, scale_b_address, mma_desc.n, scale_vec,
          mma_desc.b_scale_factor_id);
      // Compute expects scale_b as scale_vec x n.
      std::vector<uint8_t> scale_b(scale_vec * mma_desc.n, 0);
      for (uint32_t col = 0; col < mma_desc.n; ++col)
        for (uint32_t chunk = 0; chunk < scale_vec; ++chunk)
          scale_b[chunk * mma_desc.n + col] =
              scale_b_rows[col * scale_vec + chunk];
      output = flash_gpgpu_sim::tcgen05_mma_block_scaled_compute_words(
          mma_desc, scale_vec, a_values, b_logical, scale_a, scale_b,
          input_d, enable_input_d);
    }
  }
  manager.write_matrix_words(scope, d_address, output, mma_desc.m, mma_desc.n);
  }
}

void handle_tcgen05_commit_inst(const ptx_instruction *pI,
                                ptx_thread_info *thread) {
  assert(pI->get_num_operands() >= 1);
  assert(tcgen05_has_option(pI, TCGEN05_MBARRIER_ARRIVE_ONE_OPTION));

  const operand_info &bar = pI->operand_lookup(0);
  tcgen05_set_commit_mbarrier_info(pI, thread,
                                   tcgen05_eval_address(bar, thread));
}

void handle_tcgen05_ld_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  if (tcgen05_has_option(pI, TCGEN05_LD_RED_OPTION))
    tcgen05_fail("tcgen05.ld.red is sm_101a/sm_103a only and is not "
                 "supported on sm_100");
  assert(pI->get_num_operands() >= 2);

  const operand_info &dst = pI->operand_lookup(0);
  const operand_info &addr = pI->operand_lookup(1);
  // Fatal shape/.num/vector validation (release builds too), then the
  // shape/num decode that drives pack/split addressing below.
  tcgen05_validate_ldst_shape(pI, dst, "ld");
  flash_gpgpu_sim::tcgen05_ldst_shape_t shape =
      flash_gpgpu_sim::tcgen05_ldst_shape_t::k32x32b;
  unsigned num = 0;
  assert(tcgen05_ldst_shape_num(pI, &shape, &num) &&
         "tcgen05.ld requires a .shape qualifier");
  assert(flash_gpgpu_sim::tcgen05_ldst_registers(shape, num) ==
             dst.get_vect_nelem() &&
         "tcgen05.ld register count does not match shape x num");
  const bool pack = tcgen05_has_option(pI, TCGEN05_PACK_16B_OPTION);
  const bool split =
      shape == flash_gpgpu_sim::tcgen05_ldst_shape_t::k16x32bx2;
  assert((!split || pI->get_num_operands() == 3) &&
         ".16x32bx2 requires immHalfSplitoff");
  const uint32_t split_off =
      split ? static_cast<uint32_t>(
                  pI->operand_lookup(2).get_literal_value().u64)
            : 0;

  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  const uint32_t taddr = tcgen05_eval_address(addr, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "ld line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "taddr=%u n=%u pack=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, taddr, dst.get_vect_nelem(),
                      pack ? 1u : 0u);
  }
  std::vector<uint32_t> values(dst.get_vect_nelem(), 0);
  for (unsigned reg = 0; reg < dst.get_vect_nelem(); ++reg) {
    if (!pack) {
      values[reg] = manager.read_words(
          scope,
          tcgen05_ldst_cell(taddr, split_off, shape, thread->get_laneid(),
                            reg, false, 0),
          1)[0];
    } else {
      // .pack::16b: low 16 bits of adjacent columns 2c / 2c+1 form the
      // low / high half of the destination register.
      const uint32_t lo = manager.read_words(
          scope,
          tcgen05_ldst_cell(taddr, split_off, shape, thread->get_laneid(),
                            reg, true, 0),
          1)[0];
      const uint32_t hi = manager.read_words(
          scope,
          tcgen05_ldst_cell(taddr, split_off, shape, thread->get_laneid(),
                            reg, true, 1),
          1)[0];
      values[reg] = (lo & 0xffffu) | ((hi & 0xffffu) << 16);
    }
  }
  tcgen05_write_vector_words(dst, thread, values);
}

void handle_tcgen05_st_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  assert(pI->get_num_operands() >= 2);

  const operand_info &addr = pI->operand_lookup(0);
  flash_gpgpu_sim::tcgen05_ldst_shape_t shape =
      flash_gpgpu_sim::tcgen05_ldst_shape_t::k32x32b;
  unsigned num = 0;
  const bool have_shape = tcgen05_ldst_shape_num(pI, &shape, &num);
  const bool split =
      have_shape &&
      shape == flash_gpgpu_sim::tcgen05_ldst_shape_t::k16x32bx2;
  // .16x32bx2 operand order: [taddr], immHalfSplitoff, {regs}
  const operand_info &src = pI->operand_lookup(split ? 2 : 1);
  // Fatal shape/.num/vector validation (release builds too) against the
  // actual register vector; also rejects a missing/duplicated shape.
  tcgen05_validate_ldst_shape(pI, src, "st");
  assert(have_shape && "tcgen05.st requires a .shape qualifier");
  const uint32_t split_off =
      split ? static_cast<uint32_t>(
                  pI->operand_lookup(1).get_literal_value().u64)
            : 0;
  assert(flash_gpgpu_sim::tcgen05_ldst_registers(shape, num) ==
             src.get_vect_nelem() &&
         "tcgen05.st register count does not match shape x num");
  const bool unpack = tcgen05_has_option(pI, TCGEN05_UNPACK_16B_OPTION);

  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  const uint32_t taddr = tcgen05_eval_address(addr, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "st line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "taddr=%u n=%u unpack=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, taddr, src.get_vect_nelem(),
                      unpack ? 1u : 0u);
  }
  const std::vector<uint32_t> values = tcgen05_read_vector_words(src, thread);
  for (unsigned reg = 0; reg < values.size(); ++reg) {
    if (!unpack) {
      manager.write_words(
          scope,
          tcgen05_ldst_cell(taddr, split_off, shape, thread->get_laneid(),
                            reg, false, 0),
          {values[reg]});
    } else {
      // .unpack::16b: each register half is stored zero-extended in its
      // own adjacent column.
      manager.write_words(
          scope,
          tcgen05_ldst_cell(taddr, split_off, shape, thread->get_laneid(),
                            reg, true, 0),
          {values[reg] & 0xffffu});
      manager.write_words(
          scope,
          tcgen05_ldst_cell(taddr, split_off, shape, thread->get_laneid(),
                            reg, true, 1),
          {(values[reg] >> 16) & 0xffffu});
    }
  }
}

void handle_tcgen05_wait_inst(const ptx_instruction *pI,
                              ptx_thread_info *thread) {
  (void)pI;
  (void)thread;
}

void handle_tcgen05_cp_inst(const ptx_instruction *pI,
                            ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  assert(pI->get_num_operands() >= 2);

  flash_gpgpu_sim::tcgen05_cp_shape_t shape;
  flash_gpgpu_sim::tcgen05_cp_multicast_t multicast;
  flash_gpgpu_sim::tcgen05_cp_src_fmt_t src_fmt;
  tcgen05_decode_cp_qualifiers(pI, &shape, &multicast, &src_fmt);
  const uint32_t rows = flash_gpgpu_sim::tcgen05_cp_shape_rows(shape);
  const uint32_t words_per_row =
      flash_gpgpu_sim::tcgen05_cp_shape_words_per_row(shape);

  const operand_info &dst_tmem = pI->operand_lookup(0);
  uint32_t dst_address =
      static_cast<uint32_t>(tcgen05_eval_address(dst_tmem, thread));
  uint64_t src_desc_value = tcgen05_read_u64_operand(pI, thread, 1).u64;
  flash_gpgpu_sim::tcgen05_shared_descriptor_t src_desc =
      flash_gpgpu_sim::tcgen05_decode_shared_descriptor(src_desc_value);
  if (src_desc.swizzle_mode == 1) {
    std::fprintf(stderr,
                 "tcgen05.cp with 128B/32B-atomicity swizzle descriptor "
                 "is not supported\n");
    std::abort();
  }
  const bool subpartition = tcgen05_has_option(pI, TCGEN05_4X256B_OPTION);
  std::vector<uint32_t> values = tcgen05_read_shared_words_matrix(
      src_desc, rows, words_per_row, thread, subpartition ? 32 : 1);

  // Decompress each 16-byte chunk of the gathered tile, then replicate
  // multicast tiles across the warp blocks so all 128 TMEM lanes hold
  // the data the consuming MMA will read.
  flash_gpgpu_sim::tcgen05_cp_decompress_tile(&values, rows, words_per_row,
                                              src_fmt);
  std::vector<uint32_t> expanded = flash_gpgpu_sim::tcgen05_cp_expand_multicast(
      values, rows, words_per_row, multicast);
  const uint32_t dst_rows =
      multicast == flash_gpgpu_sim::tcgen05_cp_multicast_t::kNone ? rows
                                                                   : 128;
  uint32_t dst_lane =
      flash_gpgpu_sim::tcgen05_decode_tmem_address(dst_address).lane;
  if (dst_lane + dst_rows > 128)
    tcgen05_cp_fatal("tcgen05.cp destination lane range exceeds the 128 "
                     "TMEM lanes");

  flash_gpgpu_sim::tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  flash_gpgpu_sim::tcgen05_tmem_scope_t scope = tcgen05_tmem_scope(pI, thread);
  if (GPTRACE_CORE(TCGEN05, thread->get_hw_sid())) {
    GPPRINTF_GPU_CORE(thread->get_gpu(), thread->get_hw_sid(), TCGEN05,
                      "cp line=%u tid=%u lane=%u scope=(%u,%u,%u) "
                      "dst=%u rows=%u dst_rows=%u row_words=%u\n",
                      pI->source_line(), thread->get_tid().x,
                      thread->get_laneid(), scope.sm_id, scope.cta_id,
                      scope.cta_group, dst_address, rows, dst_rows,
                      words_per_row);
  }
  auto write_cp_dst = [&](const flash_gpgpu_sim::tcgen05_tmem_scope_t &dst_scope) {
    if (subpartition) {
      // .4x256b refreshes TMEM lanes L, L+32, L+64, L+96. Multicast is
      // illegal with .4x256b, so expanded is the (decompressed) tile
      // itself; scatter its 4 rows across the warp blocks.
      for (uint32_t row = 0; row < rows; ++row) {
        std::vector<uint32_t> lane(
            expanded.begin() + row * words_per_row,
            expanded.begin() + (row + 1) * words_per_row);
        manager.write_matrix_words(dst_scope,
                                   dst_address + (row * 32 << 16), lane, 1,
                                   words_per_row);
      }
    } else {
      manager.write_matrix_words(dst_scope, dst_address, expanded, dst_rows,
                                 words_per_row);
    }
  };
  write_cp_dst(scope);
  if (tcgen05_cta_group(pI) == 2) {
    tcgen05_peer_t peer = tcgen05_resolve_peer(thread, nullptr);
    write_cp_dst(peer.scope);
  }
}

void handle_tcgen05_shift_inst(const ptx_instruction *pI,
                               ptx_thread_info *thread) {
  if (!tcgen05_is_warp_leader(thread))
    return;
  assert(pI->get_num_operands() >= 1);
  // tcgen05.shift.down: 32-byte row elements shift down one lane in
  // the 32-lane block at taddr; cta_group::2 shifts both CTAs' TMEM.
  uint32_t address = static_cast<uint32_t>(
      tcgen05_eval_address(pI->operand_lookup(0), thread));
  tcgen05_tmem_manager_t &manager =
      thread->get_gpu()->get_tcgen05_tmem_manager();
  manager.shift_down(tcgen05_tmem_scope(pI, thread), address);
  if (tcgen05_cta_group(pI) == 2) {
    tcgen05_peer_t peer = tcgen05_resolve_peer(thread, nullptr);
    manager.shift_down(peer.scope, address);
  }
}

void handle_tcgen05_fence_inst(const ptx_instruction *pI,
                               ptx_thread_info *thread) {
  (void)pI;
  (void)thread;
}

tcgen05_timing_config_t
tcgen05_timing_config(const shader_core_config *config) {
  tcgen05_timing_config_t result;
  result.mma_issue_interval = config->ptx_opcode_tcgen05_mma_issue_interval;
  result.mma_completion_tail_latency =
      config->ptx_opcode_tcgen05_mma_completion_tail_latency;
  result.mma_f16_flops_per_cycle =
      config->ptx_opcode_tcgen05_mma_f16_flops_per_cycle;
  result.async_queue_depth = config->gpgpu_tcgen05_async_queue_depth;
  return result;
}

int tcgen05_opcode(const warp_inst_t *inst) {
  const ptx_instruction *ptx_inst = dynamic_cast<const ptx_instruction *>(inst);
  return ptx_inst == NULL ? -1 : ptx_inst->get_opcode();
}

tcgen05_op_kind_t tcgen05_timing_kind(int opcode) {
  switch (opcode) {
  case TCGEN05_MMA_OP:
    return TCGEN05_TIMING_MMA;
  case TCGEN05_CP_OP:
    return TCGEN05_TIMING_CP;
  case TCGEN05_SHIFT_OP:
    return TCGEN05_TIMING_SHIFT;
  case TCGEN05_LD_OP:
    return TCGEN05_TIMING_LD;
  case TCGEN05_ST_OP:
    return TCGEN05_TIMING_ST;
  default:
    abort();
  }
}

bool is_tcgen05_timing_data_op(int opcode) {
  return opcode == TCGEN05_MMA_OP || opcode == TCGEN05_CP_OP ||
         opcode == TCGEN05_SHIFT_OP || opcode == TCGEN05_LD_OP ||
         opcode == TCGEN05_ST_OP;
}

static unsigned tcgen05_cp_shape_index(const ptx_instruction *inst) {
  if (tcgen05_has_option(inst, TCGEN05_128X256B_OPTION))
    return 0;
  if (tcgen05_has_option(inst, TCGEN05_128X128B_OPTION))
    return 1;
  if (tcgen05_has_option(inst, TCGEN05_64X128B_OPTION))
    return 2;
  if (tcgen05_has_option(inst, TCGEN05_32X128B_OPTION))
    return 3;
  if (tcgen05_has_option(inst, TCGEN05_4X256B_OPTION))
    return 4;
  fprintf(stderr, "GPGPU-Sim: unsupported TCGen05 CP timing shape: %s\n",
          inst->to_string().c_str());
  abort();
}

static unsigned tcgen05_vector_width_index(unsigned width) {
  unsigned index = 0;
  unsigned value = 1;
  while (value < width && index < 7) {
    value <<= 1;
    ++index;
  }
  if (value != width) {
    fprintf(stderr, "GPGPU-Sim: unsupported TCGen05 vector width x%u\n", width);
    abort();
  }
  return index;
}

tcgen05_op_t tcgen05_timing_op(const ptx_instruction *inst,
                               const ptx_instruction *dynamic_inst,
                               const shader_core_config *config) {
  tcgen05_op_t op;
  const int opcode = inst->get_opcode();
  op.kind = tcgen05_timing_kind(opcode);
  if (opcode == TCGEN05_MMA_OP) {
    assert(dynamic_inst != NULL);
    op.work = dynamic_inst->get_tcgen05_dyn_info(0).mma_work;
    assert(op.work != 0);
  } else if (opcode == TCGEN05_CP_OP) {
    const unsigned index = tcgen05_cp_shape_index(inst);
    op.completion_latency = config->tcgen05_cp_completion_latency[index];
    op.initiation_interval = config->tcgen05_cp_initiation_interval[index];
  } else if (opcode == TCGEN05_LD_OP || opcode == TCGEN05_ST_OP) {
    const unsigned operand_index =
        opcode == TCGEN05_LD_OP
            ? 0
            : (tcgen05_has_option(inst, TCGEN05_16X32BX2_OPTION) ? 2 : 1);
    const operand_info &vector_operand = inst->operand_lookup(operand_index);
    const unsigned registers = tcgen05_validate_ldst_shape(
        inst, vector_operand, opcode == TCGEN05_LD_OP ? "ld" : "st");
    const unsigned index = tcgen05_vector_width_index(registers);
    if (opcode == TCGEN05_LD_OP) {
      op.completion_latency = config->tcgen05_ld_completion_latency[index];
      op.initiation_interval = config->tcgen05_ld_initiation_interval[index];
    } else {
      op.completion_latency = config->tcgen05_st_completion_latency[index];
      op.initiation_interval = config->tcgen05_st_initiation_interval[index];
    }
    // The register vector drains through the register file, so wide
    // forms (x64/x128) occupy it proportionally longer: floor both the
    // completion tcgen05.wait drains on and the initiation interval.
    const unsigned rf_cycles = tcgen05_rf_service_cycles(
        registers, config->warp_size,
        config->gpgpu_tcgen05_ldst_rf_bytes_per_cycle);
    if (rf_cycles > op.completion_latency)
      op.completion_latency = rf_cycles;
    if (rf_cycles > op.initiation_interval)
      op.initiation_interval = rf_cycles;
  } else {
    assert(opcode == TCGEN05_SHIFT_OP);
    op.completion_latency = config->ptx_opcode_tcgen05_shift_latency;
    op.initiation_interval = config->ptx_opcode_tcgen05_mma_issue_interval;
  }
  return op;
}

} // namespace flash_gpgpu_sim
