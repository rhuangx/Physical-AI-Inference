---
title: "01 Thor Architecture"
---

# 01 Thor Architecture { .note-title }

## Foreword

Every later note profiles a model on Thor. Before measuring anything, I want to know what the hardware *should* be able to do, so that each measurement can be read as a fraction of a ceiling. This note reads the spec sheet the way a profiler would: for each block, what limits throughput, and what that limit means for VLA and WAM inference.



## 1. Thor at a glance

The [Jetson Thor](https://dam-cdn.nvd.orangelogic.com/AssetLink/v686u306w26ftuk863xjeimilimtx55e.pdf){ target="_blank" rel="noopener" } family has two modules built on the same Thor SoC:

| | Jetson T5000 | Jetson T4000 |
|---|---|---|
| AI performance | 2070 TFLOPS (FP4 sparse) | 1200 TFLOPS (FP4 sparse) |
| GPU | 2560 CUDA cores, 10 TPCs | 1536 CUDA cores, 6 TPCs |
| GPU max freq | 1.57 GHz | 1.57 GHz |
| CPU | 14× Neoverse-V3AE, 2.6 GHz | 12× Neoverse-V3AE, 2.6 GHz |
| Memory | 128 GB LPDDR5X, 273 GB/s | 64 GB LPDDR5X, 273 GB/s |
| Power | 40–130 W | 40–90 W |

The dev kit ships with the T5000, so that's the module this series profiles.

Three things set Thor apart from a desktop GPU:

1. **The GPU is small and the memory is shared.** There's no separate VRAM; CPU and GPU sit on the same LPDDR5X.
2. **Peak FLOPs depend heavily on precision.** FP4 sparse is 8× FP16 dense.
3. **Power is configurable.** The same chip runs anywhere from 40 W to 130 W, and the mode decides clocks.



<figure markdown="span">
  ![Thor block diagram: 14-core Arm CPU and 20-SM Blackwell GPU, each with private caches, over a 16 MB system cache, the memory control fabric, and 128 GB of LPDDR5X at 273 GB/s](../assets/01-01-thor-architecture/fig-00-thor-overview.png){ width="760" }
  <figcaption>Jetson T5000: CPU and GPU share one LPDDR5X pool through the memory control fabric.</figcaption>
</figure>



## 2. GPU

### 2.1 Hierarchy: GPC → TPC → SM

Thor's GPU uses the Blackwell architecture and is organized as follows:

| Level | Count (T5000) | What it is |
|---|---|---|
| GPC (Graphics Processing Cluster) | 3 | Top-level group of TPCs; a thread block cluster stays within one GPC |
| TPC (Texture Processing Cluster) | 10 | Pair of SMs; power modes take whole TPCs offline |
| SM (Streaming Multiprocessor) | 20 (2 per TPC) | Runs thread blocks using its own registers and shared memory |
| CUDA core | 2560 (128 per SM) | FP32 lane: one fused multiply-add (2 FLOPs) per clock |
| Tensor Core (5th gen) | 80 (4 per SM) | Matrix multiply-accumulate unit (D = A × B + C) for low-precision math |

<figure markdown="span">
  ![SMs each containing control, registers, cores, constant cache, shared memory and L1, connected to a shared L2 cache and global memory](../assets/01-01-thor-architecture/fig-01-sm-memory-hierarchy.png){ width="720" }
  <figcaption>Inside an SM and the memory below it. Sizes shown are for an H100 (50 MB L2, 80 GB at ~3 TB/s); Thor has 32 MB L2 and 128 GB at 273 GB/s. Source: <a href="https://www.youtube.com/watch?v=ZQKMZIP3Fzg" target="_blank" rel="noopener">youtube.com/watch?v=ZQKMZIP3Fzg</a></figcaption>
</figure>

Without Tensor Cores, the CUDA cores peak at 2560 × 2 FLOPs × 1.575 GHz
≈ **8 TFLOPS FP32**. In practice, elementwise ops like softmax and layer
norm rarely hit this ceiling: they do only a few FLOPs per byte loaded,
so memory bandwidth limits them first.

For scale: an H100 has 132 SMs, Thor has **20**. A batch-1 kernel that
launches 40 thread blocks fills only 40 of the H100's 132 SMs (30%), but
covers all 20 of Thor's twice over. My hypothesis is that the
"too few blocks to fill the GPU" problem that hurts small-batch inference
on data-center GPUs mostly disappears on Thor. The profiling posts will
test this.

### 2.2 Tensor Cores and peak FLOPs by precision

The 5th-gen Tensor Cores support TF32, BF16, FP16, FP8, FP4 and INT8, plus 2:4 structured sparsity. Peak numbers:

| Precision | Dense | Sparse |
|---|---|---|
| FP16 | 258 TFLOPS | — |
| FP8 | 517 TFLOPS | 1035 TFLOPS |
| INT8 | 517 TOPS | — |
| FP4 | 1035 TFLOPS | 2070 TFLOPS |

Two things to take away:

- **The headline "2070 TFLOPS" is FP4 with structured sparsity.** A model running dense BF16/FP16, which is how most VLAs ship today, has a ceiling of 258 TFLOPS, **8× lower**.
- **Each halving of precision doubles the peak.** FP16 → FP8 → FP4 goes 258 → 517 → 1035 dense. Whether a model *gets* that speedup depends on whether it's compute-bound.

The Transformer Engine adds micro-tensor scaling, so FP4 keeps usable accuracy, and it can switch between FP4 and FP8 per layer.

??? note "Sanity check: peak FP16 per SM per clock"
    258 TFLOPS ÷ (20 SMs × 1.57 GHz) ≈ 8,200 FLOP per SM per clock, or about 2,050 per Tensor Core per clock (4 per SM).
    That's the number to compare against when a single matmul kernel's measured throughput comes in low.

### 2.3 Multi-Instance GPU (MIG)

MIG splits the GPU into isolated instances at the **GPC** level. Each instance gets its own SMs, cache slice and memory path. For example, MIG_0 gets 1 GPC (4 TPCs) and MIG_1 gets 2 GPCs (6 TPCs).

Why it matters for robots: a safety-critical controller and a large VLA can share the chip without the VLA's bursts stealing SMs from the controller. The cost is that each instance sees only part of the GPU. Profiling a model inside a MIG slice measures a smaller GPU.



## 3. Memory

### 3.1 Unified LPDDR5X

Thor has **one** pool of DRAM: 128 GB of LPDDR5X on a 256-bit bus, delivering **273 GB/s** peak. The CPU, GPU and every accelerator reach it through the same memory control fabric.

<!-- Figure 3 (to draw): discrete GPU (CPU RAM ↔ PCIe ↔ VRAM) vs Thor (CPU + GPU + accelerators → one memory fabric → LPDDR5X). -->

Consequences:

- **No host-to-device copy.** A camera frame decoded by NVDEC or preprocessed on the CPU is already in the memory the GPU reads.
- **Bandwidth is shared.** CPU preprocessing, video decode and the GPU all draw from the same 273 GB/s. A busy CPU shows up as a slower GPU kernel.
- **Capacity isn't the constraint.** 128 GB holds even a 30B-parameter model in FP16. On Thor the question is how fast weights stream, not whether they fit.

??? note "Derivation: where 273 GB/s comes from"
    A 256-bit bus moves 256 / 8 = 32 bytes per transfer.

    273 GB/s ÷ 32 B ≈ 8.53 G transfers/s, i.e. **LPDDR5X-8533**, which matches the 4266 MHz DRAM clock (two transfers per clock).

    Peak bandwidth assumes perfect streaming. Sustained bandwidth on real kernels is lower.

### 3.2 Cache hierarchy

| Level | Size | Shared by |
|---|---|---|
| CPU L1 | 64 KB I + 64 KB D per core | one core |
| CPU L2 | 1 MB per core | one core |
| System cache (L3/LLC) | 16 MB | CPU complex (and the SoC fabric) |
| GPU L2 | 32 MB | all SMs |

A **32 MB GPU L2** is large relative to a 20-SM GPU. Small models, or individual layers of a VLA action head, may fit entirely in L2, and then they're no longer limited by DRAM bandwidth. Watch for this in later profiles: a kernel that "beats" 273 GB/s is reading from L2.

### 3.3 Compression

Blackwell adds compute data compression at the L2: for compressible data (e.g. unstructured sparsity), up to **4× effective DRAM bandwidth** and 2× effective L2 capacity. It's workload-dependent, so treat it as a possible upside, not part of the baseline.



## 4. CPU

The CPU complex has 14 Arm Neoverse-V3AE cores at up to 2.6 GHz, each with private L1/L2, plus the shared 16 MB system cache.

In a VLA pipeline the CPU usually owns:

- the control loop and scheduling (when to call the policy),
- input preprocessing (resize, normalize, tokenize),
- kernel launches. At batch size 1, **launch overhead** can be a real fraction of total latency, which is why CUDA Graphs matter.

A slow CPU stage shows up in an nsys timeline as gaps between GPU kernels, not as slow kernels.



## 5. Fixed-function engines

Besides the GPU, the SoC carries engines that can take preprocessing off the GPU:

| Engine | Does | Relevance to VLA inference |
|---|---|---|
| NVDEC / NVENC (2× each) | Video decode / encode | Camera streams decoded without GPU SMs |
| ISP | Camera image signal processing | Raw sensor → usable image |
| VIC | Scaling, color conversion, lens correction | Resize/normalize frames before the vision encoder |
| PVA v3 | Vision DSP (filtering, warping, features) | Classical CV next to the model |
| OFA | Optical flow, stereo disparity | Depth/motion inputs |

Most VLA reference code does all preprocessing in PyTorch on the GPU. Moving it to VIC/NVDEC frees SMs and bandwidth, a possible optimization to test later.



## 6. Power modes

The T5000 supports preset **75 W, 90 W, 120 W and MAXN** modes, with custom modes down to 40 W, set via `nvpmodel`. Each mode caps component frequencies and the number of online CPU cores, GPU **TPCs** and PVA cores.

This means **"Thor" isn't one performance number**. The same model can run on 10 TPCs at full clock or on fewer TPCs at lower clocks, depending on the mode. Every measurement in this series records the mode it ran in.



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

- **Tensor Core count.** NVIDIA lists 96 Tensor Cores, but 20 SMs × 4 per SM = 80, and 96 doesn't divide evenly by 20. Check the SM count on the board with `deviceQuery`.
- **Memory bandwidth units.** Table 1 lists "273 Gb/s"; the text says 273 GB/s. GB/s is consistent with the 256-bit bus.
- **Per-pin rate.** The brief says "6400 Gbps per pin," which doesn't match 273 GB/s on 256 bits (≈ 8.5 Gbps per pin).
- **CPU L2.** Table 1 says 1 MB L2 per core; the CPU description says "4×256 KB."
