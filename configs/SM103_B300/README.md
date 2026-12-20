# SM103_B300 Configuration

PTX execution-driven configuration for Blackwell Ultra
(`sm_103` / `sm_103a`, B300 SXM), including TCGen05 and TMA modeling.
It derives from the [SM100_B200](../SM100_B200/README.md) model with
the documented Blackwell Ultra deltas applied; values not listed here
are inherited from that model and carry the same assumptions.

## Modeled device

| Property | Configuration |
| --- | --- |
| Compute capability | 10.3 |
| SMs | 148 enabled (160 in the full implementation) |
| HBM3e | 288 GiB @ 8 TB/s |
| L2 | 126 MiB |
| Shared memory per SM | 228 KiB |
| TMEM | 512 columns |

## Blackwell Ultra deltas vs B200

- **FP4 `tcgen05.mma` K=96** (`.kind::mxf4` / `.kind::mxf4nvf4`,
  `.block16` / `.block32` scale vectors): 1.5x dense NVFP4
  throughput per issue. Sparse FP4 stays at logical K=128.
- **`tcgen05.ld.red`** TMEM load-and-reduce (`.min`/`.max`,
  `.f32`/`.u32`/`.s32`).
- **96B TMA swizzle** via `tensormap.replace.tile.swizzle_mode`
  value 4.
- **Three-input `min`/`max`** (`.f32` only, PTX 8.8).
- **Accelerated softmax:** EX2 initiation interval halved
  (`-ptx_opcode_initiation_ex2 4` vs the generic SFU 8), modelling
  the doubled SFU exponential throughput; other SFU ops unchanged.
  EX2 latency is not publicly documented and is kept at the B200
  value.
- **FP64 collapse:** CC 10.3 FP64 throughput is 2 ops/clock/SM vs
  64 on CC 10.0 (FP32:FP64 = 64:1, ~1.2 TFLOPS vs ~37 TFLOPS on B200,
  no FP64 tensor-core rate). With 4 DP units x 32 lanes per SM,
  `-ptx_opcode_initiation_dp 64,64,64,64,130` models 2 results/clock/SM
  directly (note `SM100_B200` currently inherits the same consumer-derived
  DP=64 setting rather than B200's 64 results/clock/SM = initiation 2).
- **Removals:** `tcgen05.mma .kind::i8` and the
  `.scale_vec::1X/2X/4X` spellings are not legal on `sm_103a` and
  fail closed (warp-level IMMA remains; block-scaled forms use
  `.block16`/`.block32`).

## Usage

```bash
./tests/run_tests.py -c SM103_B300 run --arch sm103 --group unit
```
