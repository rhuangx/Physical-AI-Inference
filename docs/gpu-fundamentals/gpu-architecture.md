---
title: "GPU Architecture"
---

# GPU Architecture { .note-title }

## Foreword

This series profiles the same models on two GPUs: a desktop **RTX 4090** and an edge **Jetson AGX Thor**. Before measuring anything, I want to know what each one *should* be able to do, so that every measurement can be read as a fraction of a ceiling. This note covers the parts of a GPU that set those ceilings (SMs, Tensor Cores and memory) so later notes can read every measurement as a fraction of a ceiling.

<figure markdown="span" style="margin-top: 2.5em">
  ![Thor block diagram: 14-core Arm CPU and 20-SM Blackwell GPU, each with its own caches, over a 16 MB system cache that is also the CPU's L3, the memory controller fabric, and 128 GB of LPDDR5X at 273 GB/s](../assets/gpu-architecture/thor-overview.png){ width="760" }
  <figcaption style="max-width: none">Unified memory on Thor: CPU and GPU share one LPDDR5X pool.</figcaption>
</figure>



## 1. GPUs at a glance

The two GPUs side by side:

| | RTX 4090 | Jetson AGX Thor (T5000) |
|---|---|---|
| Class | Desktop | Edge SoC |
| Architecture | Ada Lovelace | Blackwell |
| SMs | 128 | 20 |
| Boost clock | 2.52 GHz | 1.575 GHz (MAXN mode) |
| Dense FP16 Tensor peak | 165 TFLOPS | 258 TFLOPS (MAXN mode) |
| Lowest float precision on Tensor Cores | FP8 | FP4 |
| Memory | 24 GB GDDR6X | 128 GB LPDDR5X, shared with CPU |
| Memory bandwidth | 1,008 GB/s | 273 GB/s |
| L2 cache | 72 MB | 32 MB |
| Power | 450 W | 40–130 W |

The 4090 has several times Thor's memory bandwidth but less dense FP16 compute. That gap drives most of what follows. Thor beats the 4090's FP16 peak with a sixth of the SMs because each Blackwell SM does 16× the matrix math per clock (8,192 vs 512 FLOPs), partly because GeForce cards run FP32-accumulate Tensor math at half rate.

??? note "Derivation: SMs and matrix math per SM"
    - SMs: 20 ÷ 128 ≈ **⅙**
    - FP16 FLOPs per SM per clock: Thor 4 × 2,048 = 8,192, 4090 4 × 128 = 512, ratio **16×**



## 2. Inside a GPU

### 2.1 GPC, TPC and SM

Every NVIDIA GPU is built from the same nested blocks:

| Level | RTX 4090 | Thor | Role in the GPU |
|---|---|---|---|
| GPC (Graphics Processing Cluster) | 11 | 3 | Major GPU partition that contains several TPCs |
| TPC (Texture Processing Cluster) | 64 | 10 | Hardware cluster that contains two SMs |
| SM (Streaming Multiprocessor) | 128 | 20 | Runs CUDA thread blocks, schedules their warps, and provides registers and shared memory |
| CUDA cores per SM | 128 | 128 | Executes scalar FP32 arithmetic for individual threads. One fused multiply-add counts as two FLOPs |
| Tensor Cores per SM | 4 (4th gen) | 4 (5th gen) | Executes tiled matrix multiply-accumulate operations used by workloads such as neural network inference |


Without Tensor Cores, the CUDA cores peak at *cores × 2 FLOPs × clock*: **82.6 TFLOPS** FP32 on the 4090 and **8** on Thor. In practice, elementwise ops like softmax and layer norm rarely hit this ceiling: they do only a few FLOPs per byte loaded, so memory bandwidth limits them first.

SM count matters at batch size 1. A kernel with 40 thread blocks fills only 31% of a 4090's 128 SMs, but all of Thor's 20. So the low GPU utilization seen at small batch sizes on big GPUs will probably disappear on Thor.

??? note "Derivation: CUDA-core peaks and SM fill"
    - RTX 4090: 128 × 128 × 2 × 2.52 GHz ≈ **82.6 TFLOPS**
    - Thor: 20 × 128 × 2 × 1.575 GHz ≈ **8 TFLOPS**
    - SM fill: 40 ÷ 128 ≈ **31%**

### 2.2 Tensor Core peaks

Each Tensor Core generation adds a lower floating-point precision: the 4090 goes down to FP8, and Thor adds FP4. Both also run INT8. Dense peaks (2:4 structured sparsity doubles each):

| Precision | RTX 4090 | Thor |
|---|---|---|
| FP16 / BF16 | 165 TFLOPS | 258 TFLOPS |
| FP8 | 330 TFLOPS | 517 TFLOPS |
| INT8 | 661 TOPS | 517 TOPS |
| FP4 | — | 1035 TFLOPS |

The 4090 numbers assume FP32 accumulation, which is what PyTorch uses for FP16/BF16 matmuls. GeForce cards run at half rate with FP32 accumulation. With FP16 accumulation, the 4090 doubles to 330 TFLOPS FP16 and 661 FP8.

Two things to take away:

- **Headline numbers use the lowest precision plus sparsity.** Thor's "2070 TFLOPS" is sparse FP4. A model running dense BF16, which is how most VLAs ship today, gets 258 TFLOPS, **8× lower**.
- **Each halving of precision doubles the peak and halves the bytes.** Compute-bound layers gain from the extra FLOPs, and memory-bound layers gain because there's half as much data to move.

??? note "Derivation: peak Tensor FLOPs"
    Peak = Tensor Cores × clock × FLOPs per Tensor Core per clock. Working backward from dense FP16:

    | | Tensor Cores | Clock | FP16 FLOPs / Tensor Core / clock |
    |---|---|---|---|
    | RTX 4090 | 512 | 2.52 GHz | 165.2 TFLOPS ÷ (512 × 2.52 GHz) ≈ **128** (256 with FP16 accumulate) |
    | Thor | 80 | 1.575 GHz | 258 TFLOPS ÷ (80 × 1.575 GHz) ≈ **2,048** |

    Each Tensor Core on Thor does 16× the FP16 work per clock of a 4090's, which is how 80 of them beat 512.

    For Thor's headline: FP8 doubles 2,048 to 4,096 and FP4 doubles it again to 8,192, so 80 × 1.575 GHz × 8,192 ≈ **1,032 TFLOPS** dense FP4. 2:4 sparsity doubles that to **≈ 2,064**, which NVIDIA rounds to 2070.

    Headline vs dense BF16: 2,070 ÷ 258 ≈ **8×**.



## 3. Memory

### 3.1 Discrete vs unified

The 4090 is a **discrete** GPU: it has its own memory, and input data must be copied from host RAM over PCIe Gen4 first. Thor is **unified**: CPU and GPU share one LPDDR5X pool, so there's no copy, but the CPU and GPU compete for the same 273 GB/s.

| | RTX 4090 | Thor |
|---|---|---|
| Type | GDDR6X, on-board | LPDDR5X, shared with CPU |
| Bus width | 384-bit | 256-bit |
| Bandwidth | 1,008 GB/s | 273 GB/s |
| Capacity | 24 GB | 128 GB |

Capacity and bandwidth pull in opposite directions. Thor holds the largest models but streams them slowest. The 4090 is fast but 24 GB rules out larger models in FP16.

??? note "Derivation: peak bandwidth"
    Bandwidth = bus width in bytes × transfers per second per pin.

    - RTX 4090: 384 bits = 48 B × 21 GT/s = **1,008 GB/s**
    - Thor: 256 bits = 32 B × ~8.53 GT/s ≈ **273 GB/s**

    These are peaks that assume perfect streaming. Sustained bandwidth on real kernels is lower.

### 3.2 L2 cache

All SMs share one L2 cache in front of DRAM: **72 MB** on the 4090 and **32 MB** on Thor. Small models, or individual layers of a VLA action head, may fit entirely in L2 and stop being limited by DRAM bandwidth. Watch for this in later profiles: a kernel that "beats" peak DRAM bandwidth is reading from L2.



## 4. Clocks and power

The same GPU can run at different clocks, so every measurement records how the GPU was configured:

- **RTX 4090:** clocks boost up and down with temperature and power. Lock them with `nvidia-smi --lock-gpu-clocks` so runs are comparable.
- **Thor:** power modes (`nvpmodel`) set clocks and how many TPCs are online: 70 W, 90 W, 120 W, which is the default, and MAXN, which has no power budget. Every Thor run in this series uses MAXN, the mode behind the 1.575 GHz and 258 TFLOPS above. Pin the clocks with `jetson_clocks`.

What these numbers mean for inference at batch size 1 is the topic of the next note, [Roofline at Batch Size 1](roofline-batch-1.md).
