---
title: "Roofline at Batch Size 1"
---

# Roofline at Batch Size 1 { .note-title }

## Foreword

The previous note listed each GPU's peak compute and memory bandwidth. A kernel can't exceed either one, and which of the two it hits first decides how fast it runs. This note combines the two into a roofline for the A100, RTX 4090 and Jetson Thor, and shows why a robot running one inference at a time is almost always limited by memory, not compute.



## 1. The roofline model

Every kernel has an **arithmetic intensity**: the FLOPs it performs per byte it moves to or from memory. Its speed is capped by whichever limit it hits first:

**attainable FLOP/s = min(peak compute, arithmetic intensity × memory bandwidth)**

Kernels with low intensity sit on the sloped part of the roofline and are **memory-bound**: a faster memory system helps them, more FLOPs don't. Kernels with high intensity sit on the flat part and are **compute-bound**.



## 2. Ridge points

The **ridge point** is where the two limits meet, peak compute ÷ peak bandwidth: the arithmetic intensity a kernel needs before compute becomes the limit.

| | Dense FP16 peak | Bandwidth | Ridge point |
|---|---|---|---|
| A100 | 312 TFLOPS | 2,039 GB/s | ≈ 153 FLOP/byte |
| RTX 4090 | 165 TFLOPS | 1,008 GB/s | ≈ 164 FLOP/byte |
| Thor | 258 TFLOPS | 273 GB/s | ≈ 945 FLOP/byte |

Thor's ridge point is about 6× higher than the others. It has nearly the A100's FP16 compute but about an eighth of its bandwidth, so it needs much more reuse per byte before compute becomes the limit.



## 3. Why batch size 1 is memory-bound

A linear layer multiplies a batch of *B* input vectors by a *K × N* weight matrix. It does 2*BKN* FLOPs and, when *B* is small, its traffic is dominated by reading the weights once: 2*KN* bytes in FP16. So its arithmetic intensity is roughly **B FLOPs per byte**.

At batch size 1 that's ~1 FLOP/byte, **far below the ridge point on all three GPUs**. To reach the ridge point, a layer would need a batch of about 150 on the A100 or 4090, and about 950 on Thor. A robot running one inference at a time never gets close, so its linear layers run at memory speed.

Lower precision helps mainly by moving fewer bytes. FP8 weights halve the traffic and FP4 halves it again, while the peak FLOPs those formats unlock mostly go unused.



## 4. Back-of-envelope: decode lower bound

If every weight is read once per step, the time per step can't beat *model bytes ÷ bandwidth*. For a 3B-parameter backbone in FP16 (6 GB):

| | Bandwidth | Lower bound per step | Upper bound on steps/s |
|---|---|---|---|
| A100 | 2,039 GB/s | ≈ 2.9 ms | ≈ 340 |
| RTX 4090 | 1,008 GB/s | ≈ 6.0 ms | ≈ 170 |
| Thor | 273 GB/s | ≈ 22 ms | ≈ 45 |

FP8 halves each bound and FP4 halves it again, on the GPUs that support them. This ignores KV-cache and activation traffic and assumes peak bandwidth, so real numbers will be worse. That gap between the estimate and the measurement is exactly what this series is about.
