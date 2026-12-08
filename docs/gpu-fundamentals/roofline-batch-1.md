---
title: "Roofline at Batch Size 1"
---

# Roofline at Batch Size 1 { .note-title }

## Foreword

The previous note listed each GPU's peak compute and memory bandwidth. This note turns those two numbers into a simple time model and applies it to the A100, RTX 4090 and Jetson Thor. The result predicts which limit a kernel hits first, and when a robot running one inference at a time is limited by memory instead of compute.



## 1. The roofline model

### 1.1 Compute and memory

Any kernel does two things: arithmetic, and moving data between DRAM and the chip. Each has its own time. With $P$ the GPU's peak FLOPs/s and $B$ its memory bandwidth in bytes/s:

$$
T_\text{math} = \frac{\text{FLOPs}}{P}
\qquad\qquad
T_\text{mem} = \frac{\text{Bytes}}{B}
$$

GPUs overlap the two, so a kernel can run no faster than the slower one:

$$
T \;\ge\; \max(T_\text{math},\, T_\text{mem})
$$

This lower bound is the usual estimate. Real kernels take longer, because they rarely reach either peak. Whichever term is larger names the regime: **compute-bound** if $T_\text{math} > T_\text{mem}$, **memory-bound** if $T_\text{mem} > T_\text{math}$.

### 1.2 Intensity

A kernel's **arithmetic intensity** is the work it does per byte it moves:

$$
I = \frac{\text{FLOPs}}{\text{Bytes}}
$$

Dividing FLOPs by the lower bound on time gives the throughput the kernel can reach, which is the roofline:

$$
\text{FLOPs/s} \;=\; \frac{\text{FLOPs}}{\max(T_\text{math},\, T_\text{mem})} \;=\; \min(P,\; I \cdot B)
$$

On a log-log plot of FLOPs/s against $I$, this is a rising line whose height is set by $B$ (memory-bound) until it hits the flat ceiling $P$ (compute-bound). Lower bandwidth shifts the rising line down, so it reaches the ceiling later.

<figure markdown="span">
  ![Roofline with one peak-compute ceiling and two bandwidth slopes: the higher-bandwidth slope reaches the ceiling at P/B_high, the lower-bandwidth slope later at P/B_low. Kernels left of P/B_high are memory-bound, right of P/B_low compute-bound, and in between it depends on bandwidth](../assets/roofline-batch-1/roofline.png){ width="720" }
</figure>



## 2. Ridge points

### 2.1 The ridge point

A kernel is compute-bound exactly when its intensity beats the hardware's:

$$
T_\text{math} > T_\text{mem}
\;\Longleftrightarrow\;
\frac{\text{FLOPs}}{P} > \frac{\text{Bytes}}{B}
\;\Longleftrightarrow\;
\underbrace{\frac{\text{FLOPs}}{\text{Bytes}}}_{I\ \text{(kernel)}} > \underbrace{\frac{P}{B}}_{I^{*}\ \text{(hardware)}}
$$

$I^{*} = P/B$ is the **ridge point**: the intensity where the slope meets the ceiling. Using dense FP16 Tensor Core peaks:

| | $P$ (dense FP16) | $B$ | $I^{*} = P/B$ |
|---|---|---|---|
| A100 | 312 TFLOPS | 2,039 GB/s | ≈ 153 FLOP/byte |
| RTX 4090 | 165 TFLOPS | 1,008 GB/s | ≈ 164 FLOP/byte |
| Thor | 258 TFLOPS | 273 GB/s | ≈ 945 FLOP/byte |

Thor's ridge point is about 6× higher than the others: nearly the A100's FP16 compute, but about an eighth of its bandwidth.

??? note "Derivation: ridge points"
    - A100: 312 TFLOPS ÷ 2,039 GB/s ≈ **153**
    - RTX 4090: 165.2 ÷ 1,008 ≈ **164**
    - Thor: 258 ÷ 273 ≈ **945**, about **6×** the others

    Thor vs A100: 258 ÷ 312 ≈ 83% of the compute, 273 ÷ 2,039 ≈ ⅛ of the bandwidth.

<figure markdown="span">
  ![Log-log roofline for the A100, RTX 4090 and Thor: memory-bound slopes starting near 2, 1 and 0.27 TFLOPS at 1 FLOP/byte, rising to compute ceilings of 312, 165 and 258 TFLOPS at ridge points 153, 164 and 945 FLOP/byte](../assets/roofline-batch-1/roofline-three-gpus.png){ width="760" }
</figure>

### 2.2 A linear layer

This example uses $N$ for the sequence length, $D$ for the model's hidden size and $F$ for the MLP's inner width. A linear layer multiplies activations $X$: fp16$[N, D]$ by weights $W$: fp16$[D, F]$, giving $Z$: fp16$[N, F]$. At 2 bytes per element:

$$
\text{FLOPs} = 2NDF
\qquad
\text{Bytes} = \underbrace{2ND}_{X} + \underbrace{2DF}_{W} + \underbrace{2NF}_{Z}
$$

$$
I = \frac{2NDF}{2ND + 2DF + 2NF} = \frac{NDF}{ND + DF + NF}
$$

When $N$ is small next to the layer sizes ($N \ll D, F$), as in decoding or a small action head, the weight term dominates the denominator:

$$
I \;\approx\; \frac{NDF}{DF} \;=\; N
$$

So a linear layer is compute-bound only when $N > I^{*}$. With the exact formula, a Gemma-2B MLP layer ($D = 2048$, $F = 16384$) on Thor has to process about 2,000 tokens at once to become compute-bound. On the A100 and 4090 about 170 and 180 are enough. So at batch size 1, a long prompt can be compute-bound on those two, while decoding one token at a time is memory-bound on all three.

??? note "Derivation: compute-bound threshold for Gemma-2B"
    $$
    \frac{NDF}{ND + DF + NF} > 945
    \;\Longrightarrow\;
    N > \frac{945}{1 - \frac{945}{F} - \frac{945}{D}} = \frac{945}{1 - 0.058 - 0.461} \approx \mathbf{1{,}965}
    $$

    The same formula with ridge points 153 and 164 gives about 167 tokens on the A100 and 180 on the 4090.

    $I \approx N$ undercounts because at this size $N$ is no longer small next to $D$.
