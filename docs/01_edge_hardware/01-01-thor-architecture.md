---
title: "01 Thor Architecture"
---

# 01 Thor Architecture { .note-title }

> **TL;DR**: what's on the Thor SoC → GPU hierarchy (GPC → TPC → SM → Tensor Core) and peak FLOPs by precision → unified LPDDR5X memory and the cache hierarchy → CPU and the fixed-function engines → power modes → what the spec sheet already tells us about batch-1 inference (ridge points, decode lower bounds)

- **[Source]**: NVIDIA Jetson Thor Series Technical Brief (TB-12572-001, Aug 2025). All numbers below are vendor specs for **Jetson T5000** unless marked otherwise; nothing here is measured yet.
- **[Key numbers]**
  - GPU: 2560 CUDA cores, 20 SMs, 3 GPCs / 10 TPCs, 1.57 GHz max
  - Peak compute (dense): FP16 258 TFLOPS · FP8 517 · FP4 1035 (headline 2070 is FP4 *sparse*)
  - Memory: 128 GB LPDDR5X, 256-bit, 273 GB/s, shared by CPU and GPU
  - Caches: GPU L2 32 MB · system cache 16 MB · CPU L2 1 MB/core
  - Power: 40–130 W; preset modes 75 W / 90 W / 120 W / MAXN
- **[Questions this note should answer]**
  - Where does the headline "2 PFLOPS" come from, and what's the number that applies to my model?
  - Why does unified memory matter for a robot pipeline?
  - At batch size 1, is Thor compute-bound or memory-bound?



## Intro

Every later note profiles a model on Thor. Before measuring anything, I want to know what the hardware *should* be able to do, so that each measurement can be read as a fraction of a ceiling.

This note reads the spec sheet the way a profiler would: for each block, what limits throughput, and what that limit means for VLA and WAM inference. It assumes familiarity with GPUs at the level of "SMs run warps, Tensor Cores do matmuls."

<!-- Figure 1 (to draw): Thor SoC overview: CPU complex, GPU (3 GPCs), accelerators (PVA, ISP, OFA, VIC, codecs), 16 MB system cache, 256-bit LPDDR5X. Redraw from brief Fig. 6; don't copy NVIDIA's figure. -->



## 1. Thor at a glance

The Jetson Thor family has two modules built on the same Thor SoC (brief Table 1):

| | Jetson T5000 | Jetson T4000 |
|---|---|---|
| AI performance | 2070 TFLOPS (FP4 sparse) | 1200 TFLOPS (FP4 sparse) |
| GPU | 2560 CUDA cores, 10 TPCs | 1536 CUDA cores, 6 TPCs |
| GPU max freq | 1.57 GHz | 1.57 GHz |
| CPU | 14× Neoverse-V3AE, 2.6 GHz | 12× Neoverse-V3AE, 2.6 GHz |
| Memory | 128 GB LPDDR5X, 273 GB/s | 64 GB LPDDR5X, 273 GB/s |
| Power | 40–130 W | 40–90 W |

The dev kit ships with the T5000, so that's the module this series profiles.

Three things set Thor apart from a desktop GPU, and each gets a section below:

1. **The GPU is small and the memory is shared.** There's no separate VRAM; CPU and GPU sit on the same LPDDR5X (§3).
2. **Peak FLOPs depend heavily on precision.** FP4 sparse is 8× FP16 dense (§2.2).
3. **Power is configurable.** The same chip runs anywhere from 40 W to 130 W, and the mode decides clocks (§6).



## 2. GPU

### 2.1 Hierarchy: GPC → TPC → SM

The GPU is a Blackwell-architecture part, organized as:

| Level | Count (T5000) | Notes |
|---|---|---|
| GPC (Graphics Processing Cluster) | 3 | MIG partitions at this level (§2.3) |
| TPC (Texture Processing Cluster) | 10 | nvpmodel can take TPCs offline in lower power modes (§6) |
| SM (Streaming Multiprocessor) | 20 | 2 SMs per TPC |
| CUDA cores | 2560 | 128 per SM |
| 5th-gen Tensor Cores | 4 per SM | see the inconsistency note in the Appendix |

<!-- Figure 2 (to draw): one GPC → TPCs → SMs, with CUDA cores and Tensor Cores inside an SM, all sharing the 32 MB L2. -->

For scale: a data-center Blackwell GPU has well over 100 SMs. A batch-1 kernel that leaves most of those idle can keep a much larger share of **Thor's 20 SMs** busy, so occupancy problems that dominate on an H100 may barely show up here.

### 2.2 Tensor Cores and peak FLOPs by precision

The 5th-gen Tensor Cores support TF32, BF16, FP16, FP8, FP4 and INT8, plus 2:4 structured sparsity (brief p.16). Peak numbers from brief Table 2:

| Precision | Dense | Sparse |
|---|---|---|
| FP16 | 258 TFLOPS | — |
| FP8 | 517 TFLOPS | 1035 TFLOPS |
| INT8 | 517 TOPS | — |
| FP4 | 1035 TFLOPS | 2070 TFLOPS |

Two things to take away:

- **The headline "2070 TFLOPS" is FP4 with structured sparsity.** A model running dense BF16/FP16, which is how most VLAs ship today, has a ceiling of 258 TFLOPS, **8× lower**.
- **Each halving of precision doubles the peak.** FP16 → FP8 → FP4 goes 258 → 517 → 1035 dense. Whether a model *gets* that speedup depends on whether it's compute-bound (§7).

The Transformer Engine adds micro-tensor scaling, so FP4 keeps usable accuracy, and it can switch between FP4 and FP8 per layer (brief p.15–16).

??? note "Sanity check: peak FP16 per SM per clock"
    258 TFLOPS ÷ (20 SMs × 1.57 GHz) ≈ 8,200 FLOP per SM per clock, or about 2,050 per Tensor Core per clock (4 per SM).
    That's the number to compare against when a single matmul kernel's measured throughput comes in low.

### 2.3 Multi-Instance GPU (MIG)

MIG splits the GPU into isolated instances at the **GPC** level. Each instance gets its own SMs, cache slice and memory path (brief p.15). Example from the brief: MIG_0 gets 1 GPC (4 TPCs) and MIG_1 gets 2 GPCs (6 TPCs).

Why it matters for robots: a safety-critical controller and a large VLA can share the chip without the VLA's bursts stealing SMs from the controller. The cost is that each instance sees only part of the GPU. Profiling a model inside a MIG slice measures a smaller GPU.



## 3. Memory

### 3.1 Unified LPDDR5X

Thor has **one** pool of DRAM: 128 GB of LPDDR5X on a 256-bit bus, delivering **273 GB/s** peak (brief p.17). The CPU, GPU and every accelerator reach it through the same memory control fabric (brief Fig. 8).

<!-- Figure 3 (to draw): discrete GPU (CPU RAM ↔ PCIe ↔ VRAM) vs Thor (CPU + GPU + accelerators → one memory fabric → LPDDR5X). -->

Consequences:

- **No host-to-device copy.** A camera frame decoded by NVDEC or preprocessed on the CPU is already in the memory the GPU reads.
- **Bandwidth is shared.** CPU preprocessing, video decode and the GPU all draw from the same 273 GB/s. A busy CPU shows up as a slower GPU kernel.
- **Capacity isn't the constraint.** 128 GB holds even a 30B-parameter model in FP16. On Thor the question is how fast weights stream, not whether they fit.

??? note "Derivation: where 273 GB/s comes from"
    A 256-bit bus moves 256 / 8 = 32 bytes per transfer.

    273 GB/s ÷ 32 B ≈ 8.53 G transfers/s, i.e. **LPDDR5X-8533**, which matches the brief's 4266 MHz clock (two transfers per clock).

    Peak bandwidth assumes perfect streaming. Sustained bandwidth on real kernels is lower, and measuring it is a job for 02.

### 3.2 Cache hierarchy

| Level | Size | Shared by |
|---|---|---|
| CPU L1 | 64 KB I + 64 KB D per core | one core |
| CPU L2 | 1 MB per core | one core |
| System cache (L3/LLC) | 16 MB | CPU complex (and the SoC fabric) |
| GPU L2 | 32 MB | all SMs |

A **32 MB GPU L2** is large relative to a 20-SM GPU. Small models, or individual layers of a VLA action head, may fit entirely in L2, and then they're no longer limited by DRAM bandwidth. Watch for this in later profiles: a kernel that "beats" 273 GB/s is reading from L2.

### 3.3 Compression

Blackwell adds compute data compression at the L2: for compressible data (e.g. unstructured sparsity), up to **4× effective DRAM bandwidth** and 2× effective L2 capacity (brief p.16). It's workload-dependent, so treat it as a possible upside, not part of the baseline.



## 4. CPU

The CPU complex has 14 Arm Neoverse-V3AE cores at up to 2.6 GHz, each with private L1/L2, plus the shared 16 MB system cache (brief p.18, Fig. 9).

In a VLA pipeline the CPU usually owns:

- the control loop and scheduling (when to call the policy),
- input preprocessing (resize, normalize, tokenize),
- kernel launches. At batch size 1, **launch overhead** can be a real fraction of total latency, which is why CUDA Graphs matter (later note).

A slow CPU stage shows up in an nsys timeline as gaps between GPU kernels, not as slow kernels.



## 5. Fixed-function engines

Besides the GPU, the SoC carries engines that can take preprocessing off the GPU (brief p.19–23):

| Engine | Does | Relevance to VLA inference |
|---|---|---|
| NVDEC / NVENC (2× each) | Video decode / encode | Camera streams decoded without GPU SMs |
| ISP | Camera image signal processing | Raw sensor → usable image |
| VIC | Scaling, color conversion, lens correction | Resize/normalize frames before the vision encoder |
| PVA v3 | Vision DSP (filtering, warping, features) | Classical CV next to the model |
| OFA | Optical flow, stereo disparity | Depth/motion inputs |

Most VLA reference code does all preprocessing in PyTorch on the GPU. Moving it to VIC/NVDEC frees SMs and bandwidth, a possible optimization to test later.



## 6. Power modes

The T5000 supports preset **75 W, 90 W, 120 W and MAXN** modes, with custom modes down to 40 W, set via `nvpmodel` (brief p.24). Each mode caps component frequencies and the number of online CPU cores, GPU **TPCs** and PVA cores.

This means **"Thor" isn't one performance number**. The same model can run on 10 TPCs at full clock or on fewer TPCs at lower clocks, depending on the mode. Every measurement in this series records the mode it ran in, and post 03 covers how to lock clocks.



## 7. What the spec sheet says about batch size 1

### 7.1 Ridge points

The roofline ridge point is peak compute ÷ peak bandwidth: the arithmetic intensity (FLOPs per byte) a kernel needs before compute becomes the limit.

| Precision (dense) | Peak | Ridge point at 273 GB/s |
|---|---|---|
| FP16 | 258 TFLOPS | ≈ 945 FLOP/byte |
| FP8 | 517 TFLOPS | ≈ 1,890 FLOP/byte |
| FP4 | 1035 TFLOPS | ≈ 3,790 FLOP/byte |

A matrix-vector product at batch size 1 does ~2 FLOPs per weight. In FP16 that's ~1 FLOP/byte, **hundreds of times below the ridge point**. So autoregressive decode and small action heads are memory-bound on Thor, and lower precision helps mainly by moving fewer bytes, not by unlocking more FLOPs.

### 7.2 Back-of-envelope: decode lower bound

If every weight is read once per step, the time per step can't beat *model bytes ÷ bandwidth*. For a 3B-parameter backbone at 273 GB/s:

| Weight precision | Weight bytes | Lower bound per step | Upper bound on steps/s |
|---|---|---|---|
| FP16 | 6 GB | ≈ 22 ms | ≈ 45 |
| FP8 | 3 GB | ≈ 11 ms | ≈ 90 |
| FP4 | 1.5 GB | ≈ 5.5 ms | ≈ 180 |

This ignores KV-cache and activation traffic and assumes peak bandwidth, so real numbers will be worse. That gap between the estimate and the measurement is exactly what this series is about.

### 7.3 What's next

- **02 Roofline at Batch Size 1**: measure the real bandwidth and compute ceilings, and place each VLA stage on the roofline.
- **03 Profiling Toolkit & Methodology**: how every number in this series is measured.



## Appendix: inconsistencies in the brief

Things to confirm on the device (e.g. `deviceQuery`, `nvpmodel -q --verbose`) before relying on them:

- **Tensor Core count.** The brief says 96 Tensor Cores, but also 20 SMs × 4 per SM = 80.
- **Memory bandwidth units.** Table 1 lists "273 Gb/s"; the text says 273 GB/s. GB/s is consistent with the 256-bit bus (§3.1).
- **Per-pin rate.** The brief says "6400 Gbps per pin," which doesn't match 273 GB/s on 256 bits (≈ 8.5 Gbps per pin).
- **CPU L2.** Table 1 says 1 MB L2 per core; the CPU section says "4×256 KB."
