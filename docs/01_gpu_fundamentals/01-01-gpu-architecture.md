---
title: "01 GPU Architecture"
---

# 01 GPU Architecture { .note-title }

## Foreword

This series profiles the same models on three GPUs: a data-center **A100**, a desktop **RTX 4090**, and an edge **Jetson AGX Thor**. Before measuring anything, I want to know what each one *should* be able to do, so that every measurement can be read as a fraction of a ceiling. This note covers the parts of a GPU that set those ceilings (SMs, Tensor Cores and memory) and what they mean for VLA and WAM inference at batch size 1.



## 1. The three GPUs at a glance

Specs from NVIDIA's [A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-nvidia-us-2188504-web.pdf){ target="_blank" rel="noopener" }, [Ada architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf){ target="_blank" rel="noopener" } and [Jetson Thor technical brief](https://dam-cdn.nvd.orangelogic.com/AssetLink/v686u306w26ftuk863xjeimilimtx55e.pdf){ target="_blank" rel="noopener" }:

| | A100 80GB SXM | RTX 4090 | Jetson AGX Thor (T5000) |
|---|---|---|---|
| Class | Data center | Desktop | Edge SoC |
| Architecture | Ampere | Ada Lovelace | Blackwell |
| SMs | 108 | 128 | 20 |
| Boost clock | 1.41 GHz | 2.52 GHz | 1.575 GHz |
| Dense FP16 Tensor peak | 312 TFLOPS | 165 TFLOPS | 258 TFLOPS |
| Lowest float precision on Tensor Cores | FP16 / BF16 | FP8 | FP4 |
| Memory | 80 GB HBM2e | 24 GB GDDR6X | 128 GB LPDDR5X, shared with CPU |
| Memory bandwidth | 2,039 GB/s | 1,008 GB/s | 273 GB/s |
| L2 cache | 40 MB | 72 MB | 32 MB |
| Power | 400 W | 450 W | 40–130 W |

The three span almost an order of magnitude in memory bandwidth but much less in compute. That gap drives most of what follows.



## 2. Inside a GPU

### 2.1 Hierarchy: GPC → TPC → SM

Every NVIDIA GPU is built from the same nested blocks:

| Level | A100 | RTX 4090 | Thor | What it is |
|---|---|---|---|---|
| GPC (Graphics Processing Cluster) | 7 | 11 | 3 | Top-level group of TPCs; a thread block cluster stays within one GPC |
| TPC (Texture Processing Cluster) | 54 | 64 | 10 | Pair of SMs |
| SM (Streaming Multiprocessor) | 108 | 128 | 20 | Runs thread blocks using its own registers and shared memory |
| CUDA cores per SM | 64 | 128 | 128 | FP32 lane: one fused multiply-add (2 FLOPs) per clock |
| Tensor Cores per SM | 4 (3rd gen) | 4 (4th gen) | 4 (5th gen) | Matrix multiply-accumulate unit (D = A × B + C) for low-precision math |

Without Tensor Cores, the CUDA cores peak at *cores × 2 FLOPs × clock*: **19.5 TFLOPS** FP32 on the A100, **82.6** on the 4090 and **8** on Thor. In practice, elementwise ops like softmax and layer norm rarely hit this ceiling: they do only a few FLOPs per byte loaded, so memory bandwidth limits them first.

SM count matters at batch size 1. A kernel with 40 thread blocks fills only 37% of an A100's 108 SMs and 31% of a 4090's 128, but all of Thor's 20. So the low GPU utilization seen at small batch sizes on big GPUs will probably disappear on Thor.

### 2.2 Tensor Cores and peak FLOPs by precision

Each Tensor Core generation adds a lower floating-point precision: the A100 goes down to FP16/BF16, the 4090 adds FP8, and Thor adds FP4. All three also run INT8. Dense peaks (2:4 structured sparsity doubles each):

| Precision | A100 | RTX 4090 | Thor |
|---|---|---|---|
| FP16 / BF16 | 312 TFLOPS | 165 TFLOPS | 258 TFLOPS |
| FP8 | — | 330 TFLOPS | 517 TFLOPS |
| INT8 | 624 TOPS | 661 TOPS | 517 TOPS |
| FP4 | — | — | 1035 TFLOPS |

The 4090 numbers assume FP32 accumulation, which is what PyTorch uses for FP16/BF16 matmuls. GeForce cards run at half rate with FP32 accumulation; with FP16 accumulation the 4090 doubles to 330 TFLOPS FP16 and 661 FP8.

Two things to take away:

- **Headline numbers use the lowest precision plus sparsity.** Thor's "2070 TFLOPS" is sparse FP4. A model running dense BF16, which is how most VLAs ship today, gets 258 TFLOPS, **8× lower**.
- **Each halving of precision doubles the peak and halves the bytes.** Compute-bound layers gain from the extra FLOPs; memory-bound layers gain because there's half as much data to move.

??? note "Derivation: peak Tensor FLOPs"
    Peak = Tensor Cores × clock × FLOPs per Tensor Core per clock. Working backward from dense FP16:

    | | Tensor Cores | Clock | FP16 FLOPs / Tensor Core / clock |
    |---|---|---|---|
    | A100 | 432 | 1.41 GHz | 312 TFLOPS ÷ (432 × 1.41 GHz) ≈ **512** |
    | RTX 4090 | 512 | 2.52 GHz | 165.2 TFLOPS ÷ (512 × 2.52 GHz) ≈ **128** (256 with FP16 accumulate) |
    | Thor | 80 | 1.575 GHz | 258 TFLOPS ÷ (80 × 1.575 GHz) ≈ **2,048** |

    Each Tensor Core on Thor does 4× the FP16 work per clock of an A100's, which is how 80 of them get close to 432.

    For Thor's headline: FP8 doubles 2,048 to 4,096 and FP4 doubles it again to 8,192, so 80 × 1.575 GHz × 8,192 ≈ **1,032 TFLOPS** dense FP4. 2:4 sparsity doubles that to **≈ 2,064**, which NVIDIA rounds to 2070.



## 3. Memory

### 3.1 Discrete vs unified memory

The A100 and 4090 are **discrete** GPUs: they have their own memory, and input data must be copied from host RAM over PCIe Gen4 first. Thor is **unified**: CPU and GPU share one LPDDR5X pool, so there's no copy, but the CPU and GPU compete for the same 273 GB/s.

| | A100 | RTX 4090 | Thor |
|---|---|---|---|
| Type | HBM2e, on-package | GDDR6X, on-board | LPDDR5X, shared with CPU |
| Bus width | 5,120-bit | 384-bit | 256-bit |
| Bandwidth | 2,039 GB/s | 1,008 GB/s | 273 GB/s |
| Capacity | 80 GB | 24 GB | 128 GB |

Capacity and bandwidth pull in opposite directions. Thor holds the largest models but streams them slowest; the 4090 is fast but 24 GB rules out larger models in FP16.

<figure markdown="span">
  ![Thor block diagram: 14-core Arm CPU and 20-SM Blackwell GPU, each with private caches, over a 16 MB system cache, the memory control fabric, and 128 GB of LPDDR5X at 273 GB/s](../assets/01-01-gpu-architecture/fig-00-thor-overview.png){ width="760" }
  <figcaption>Unified memory on Thor: CPU and GPU share one LPDDR5X pool through the memory control fabric.</figcaption>
</figure>

??? note "Derivation: peak bandwidth"
    Bandwidth = bus width in bytes × transfers per second per pin.

    - A100: 5,120 bits = 640 B × ~3.19 GT/s ≈ **2,039 GB/s**
    - RTX 4090: 384 bits = 48 B × 21 GT/s = **1,008 GB/s**
    - Thor: 256 bits = 32 B × ~8.53 GT/s ≈ **273 GB/s**

    These are peaks that assume perfect streaming. Sustained bandwidth on real kernels is lower.

### 3.2 L2 cache

All SMs share one L2 cache in front of DRAM: **40 MB** on the A100, **72 MB** on the 4090 and **32 MB** on Thor. Small models, or individual layers of a VLA action head, may fit entirely in L2 and stop being limited by DRAM bandwidth. Watch for this in later profiles: a kernel that "beats" peak DRAM bandwidth is reading from L2.



## 4. Clocks and power settings

The same GPU can run at different clocks, so every measurement records how the GPU was configured:

- **A100 and 4090:** clocks boost up and down with temperature and power. Lock them with `nvidia-smi --lock-gpu-clocks` so runs are comparable.
- **Thor:** power modes (`nvpmodel`) set clocks and how many TPCs are online, from 40 W to 130 W. Use the same mode for every run and pin clocks with `jetson_clocks`.



## 5. What the specs say about batch size 1

### 5.1 Ridge points

The roofline ridge point is peak compute ÷ peak bandwidth: the arithmetic intensity (FLOPs per byte) a kernel needs before compute becomes the limit.

| | Dense FP16 peak | Bandwidth | Ridge point |
|---|---|---|---|
| A100 | 312 TFLOPS | 2,039 GB/s | ≈ 153 FLOP/byte |
| RTX 4090 | 165 TFLOPS | 1,008 GB/s | ≈ 164 FLOP/byte |
| Thor | 258 TFLOPS | 273 GB/s | ≈ 945 FLOP/byte |

A matrix-vector product at batch size 1 does ~2 FLOPs per weight. In FP16 that's ~1 FLOP/byte, **far below the ridge point on all three**. Thor's ridge point is about 6× higher than the others, so it needs much more reuse per byte before compute becomes the limit.

### 5.2 Back-of-envelope: decode lower bound

If every weight is read once per step, the time per step can't beat *model bytes ÷ bandwidth*. For a 3B-parameter backbone in FP16 (6 GB):

| | Bandwidth | Lower bound per step | Upper bound on steps/s |
|---|---|---|---|
| A100 | 2,039 GB/s | ≈ 2.9 ms | ≈ 340 |
| RTX 4090 | 1,008 GB/s | ≈ 6.0 ms | ≈ 170 |
| Thor | 273 GB/s | ≈ 22 ms | ≈ 45 |

FP8 halves each bound and FP4 halves it again, on the GPUs that support them. This ignores KV-cache and activation traffic and assumes peak bandwidth, so real numbers will be worse. That gap between the estimate and the measurement is exactly what this series is about.
