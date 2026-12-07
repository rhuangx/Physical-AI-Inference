---
title: "Octo"
---

# Octo { .note-title }

## Foreword

[Octo](https://arxiv.org/pdf/2405.12213) was one of the first open generalist robot policies, trained on 800k episodes from 25 Open X-Embodiment datasets. It comes in two sizes, Octo-Small at 27M parameters and Octo-Base at 93M, and both read the instruction through a frozen T5 encoder of 110M more. Each step it reads the last two frames from a workspace camera and a wrist camera and outputs a chunk of 4 actions with a diffusion head. This note covers how one Octo step runs, what it should cost, and how fast Octo-Base runs on the A100 and RTX 4090.

- **Result:** one Octo-Base step takes 7.4 ms on the RTX 4090 and 9.7 ms on the A100, about 1,900 kernels. The transformer over 690 tokens takes 50 to 57% of it, and the diffusion head's 20 small steps 19 to 25%, though they are 0.1% of the FLOPs. The A100 averages 24% of its limit, half the 4090's 47%.
- **What to do:** run the step as one CUDA graph. Without one it takes 34 to 36 ms, 3.5 to 4.9× slower. At batch 1 the 4090 beats the A100. Fusing the elementwise kernels targets 36 to 46% of the step, and the head's 20 sequential steps are a candidate for a single fused kernel.



## 1. Background

### 1.1 One step

Every step, Octo reads the two most recent frames from a workspace camera at 256 × 256 and a wrist camera at 128 × 128, together with the instruction, and outputs a chunk of 4 actions. Four stages do the work: T5 for the instruction, a small CNN for each image, a transformer over all the tokens, and a diffusion head.

<figure markdown="span">
  ![Octo, 27M or 93M parameters. The instruction goes through a T5 encoder into task tokens, and the camera frames go through a CNN into observation tokens. A transformer runs over the task, observation and readout tokens, and the readout token feeds a diffusion head that outputs continuous actions, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/octo-architecture.svg){ width="100%" }
</figure>

### 1.2 Tokens

<figure markdown="span">
  ![The instruction "pick up the apple" goes through the frozen T5 encoder into 16 instruction tokens. The workspace frame at 256 × 256 goes through a CNN of 4 stride-2 convolutions into a 16 × 16 grid, 256 tokens, and the wrist frame at 128 × 128 into an 8 × 8 grid, 64 tokens. One step's sequence is 690 tokens: 16 instruction tokens in front, then two timesteps, each with 16 instruction tokens, 256 workspace tokens, 64 wrist tokens and 1 readout token](../assets/octo/tokens.svg){ width="100%" }
</figure>

- **The instruction** is cut or padded to 16 tokens and run through the encoder half of T5-base, which stays frozen. A linear layer maps its 768-wide output to the transformer's width.
- **Each image** goes through its own small CNN: four 3 × 3 convolutions with stride 2, each followed by GroupNorm and ReLU, then a 1 × 1 convolution to 512 channels. That turns the workspace frame into a 16 × 16 grid, 256 tokens, and the wrist frame into an 8 × 8 grid, 64 tokens. A linear layer maps each to the transformer's width.
- **A goal image,** when given, is stacked onto the camera frame as 3 more channels, so the CNN reads 6 channels and the token count stays the same. Without one, those channels are zero.
- **Each of the two timesteps** holds 256 workspace tokens, 64 wrist tokens, a copy of the 16 instruction tokens and 1 readout token, 337 in all. With the 16 instruction tokens in front, the transformer reads 690 tokens, each with a learned position embedding.

### 1.3 Transformer

<figure markdown="span">
  ![Octo's transformer. 690 tokens go through 12 identical layers. Each layer normalizes, applies attention with 12 heads of 64 and adds the result back, then normalizes, applies an MLP of 768 to 3072 to 768 with GELU and adds that back. Octo-Small has width 384, 6 heads and an MLP of 1536. The readout tokens go to the head. A grid shows who attends to whom: instruction tokens see only the instruction, observation tokens see the instruction and the observations of their own and earlier timesteps, and a readout token sees those and itself, while nothing attends to a readout token](../assets/octo/transformer.svg){ width="100%" }
</figure>

| | Octo-Small | Octo-Base |
|---|---|---|
| Layers | 12 | 12 |
| Width | 384 | 768 |
| Attention heads | 6 of 64 | 12 of 64 |
| MLP | 1536 | 3072 |
| Parameters | 27M | 93M |

- **Standard ViT layers:** each normalizes, applies attention and adds the result back, then normalizes, applies a two-layer MLP with GELU and adds that back. Octo-Small has the shape of a ViT-S and Octo-Base of a ViT-B.
- **A block-wise causal mask:** the instruction tokens see only each other. Observation tokens see the instruction and the observations of their own and earlier timesteps. A readout token sees all of those but nothing attends to it, so it gathers what the actions need without changing any other token.

### 1.4 Diffusion head

<figure markdown="span">
  ![Octo's diffusion head. It starts from noise in the shape of 4 actions of 7 numbers. The same MLP runs 20 times: a linear layer to 256, 3 residual blocks of 256 to 1024 to 256 with swish, and a layer that predicts the noise in 28 numbers, conditioned on the readout token and an embedding of the step. Each step removes part of the predicted noise, and the result is an action chunk of 4 actions, each a change in position and rotation and a gripper command](../assets/octo/diffusion-head.svg){ width="100%" }
</figure>

- **The head starts from noise:** 28 numbers, a chunk of 4 actions with 7 numbers each, a change in position and rotation and a gripper command.
- **Each denoising step** feeds the noisy actions, the newest readout token and a 32-number embedding of the step into an MLP: a 256-wide input layer, 3 residual blocks that widen to 1024 and back with swish, and an output layer that predicts the noise. That is about 1.8M parameters.
- **20 steps with a cosine noise schedule** turn the noise into the action chunk.
- **The transformer runs once per step.** Only the head repeats, 20 times, on the same readout token.



## 2. Theoretical cost

### 2.1 FLOPs

The released code runs T5 and both cameras' CNNs on both frames every step, then the transformer once over 690 tokens and the head 20 times:

| Stage | Octo-Small | Octo-Base |
|---|---|---|
| T5 encoder, 16 tokens | 2.7 G | 2.7 G |
| Image CNNs, 2 frames from 2 cameras | 2.9 G | 3.2 G |
| Transformer, 690 tokens | 38.1 G | 134.8 G |
| Diffusion head, 20 steps | 0.1 G | 0.1 G |
| Total | 43.8 G | 140.7 G |

In Octo-Base the transformer is 96% of the work. In Octo-Small it is 87%, and T5 and the CNNs make up most of the rest, 6% and 7%.

??? note "Derivation: FLOPs"
    - Workspace CNN at 256 × 256 with 6 input channels, counting 2 FLOPs per multiply-add: $2 \times (128^2 \times 9 \times 6 \times 32 + 64^2 \times 9 \times 32 \times 96 + 32^2 \times 9 \times 96 \times 192 + 16^2 \times 9 \times 192 \times 384 + 16^2 \times 384 \times 512) \approx 1.06$ GFLOPs. The wrist CNN at 128 × 128 does a quarter of that, 0.27 GFLOPs
    - Projection to width $E$: $2 \times (256 + 64) \times 512 \times E$, 0.13 GFLOPs at $E = 384$ and 0.25 at $E = 768$, per timestep
    - Two timesteps: $2 \times (1.33 + 0.13) \approx 2.9$ GFLOPs for Octo-Small and $2 \times (1.33 + 0.25) \approx 3.2$ for Octo-Base
    - T5-base encoder, 12 layers of width 768 and MLP 3072: $2 \times 16 \times 12 \times (4 \times 768^2 + 2 \times 768 \times 3072) \approx 2.7$ GFLOPs, attention over 16 tokens adds 0.01
    - Transformer layers, $T$ tokens, width $E$, MLP $4E$: $2T \times 12 \times 12E^2 + 4 \times 12 \times T^2 \times E$, with the masked attention computed in full
    - At $T = 690$: Octo-Small $29.3 + 8.8 = 38.1$ GFLOPs and Octo-Base $117.2 + 17.6 = 134.8$
    - Diffusion head, per step and timestep: $2 \times ((32 + E + 28) \times 256 + 3 \times 2 \times 256 \times 1024 + 256 \times 28) \approx 3.6$ MFLOPs. It runs on both timesteps and keeps the newest, so $20 \times 2 \times 3.6 \approx 0.14$ GFLOPs
    - Parameters from the same shapes: Octo-Base has 84.9M in the transformer layers, 2.6M in position embeddings, 2.1M in the two CNNs, 1.4M in the projections and 1.8M in the head, 92.8M in all. Octo-Small has 21.2M, 1.3M, 2.1M, 0.7M and 1.7M, 27.0M in all. The T5 encoder adds 84.9M in its layers and 24.7M in its embedding table, 110M

### 2.2 Bytes and intensity

The released checkpoints store and run Octo in FP32, and JAX does the matrix math in TF32 on the A100 and RTX 4090. The weights are read once per step: 0.37 GB for Octo-Base or 0.11 GB for Octo-Small, plus 0.34 GB for T5's layers. In Octo-Small, T5 is three quarters of the weight bytes. The activations cost more than the weights. The transformer's 690 tokens make every layer's attention scores large: 690 × 690 per head, which in Octo-Base comes to 1.1 GB a step, more than all the weights. All the transformer's activations come to 2.06 GB in Octo-Base and 1.03 GB in Octo-Small, against 0.1 GB for the CNNs and T5.

$$
I_{\text{Base}} \approx \frac{140.7\text{ GFLOPs}}{2.87\text{ GB}} \approx 49 \text{ FLOP/byte} \qquad I_{\text{Small}} \approx \frac{43.8\text{ GFLOPs}}{1.58\text{ GB}} \approx 28 \text{ FLOP/byte}
$$

Both are below the TF32 ridge point of the A100 (77) and the RTX 4090 (82), so **a step is memory-bound**. It is the activations that make it so. The weight traffic alone gives about 198 FLOP/byte for Octo-Base and 97 for Octo-Small, both above the ridge.

??? note "Derivation: bytes and intensity"
    - Weights: Octo-Base $93\text{M} \times 4 \approx 0.37$ GB, Octo-Small $27\text{M} \times 4 \approx 0.11$ GB, T5 layers $84.9\text{M} \times 4 \approx 0.34$ GB. Only 16 rows of T5's embedding table are read
    - Transformer activations per layer, $T = 690$: the inputs and outputs of the two LayerNorms, Q, K and V, the attention output, the output projection, the MLP's input and output and the two residual adds come to 22 reads or writes of $T \times E$, and the MLP's hidden layer before and after GELU to 4 of $T \times 4E$, 38 of $T \times E$ in all. The attention scores, their softmax and the weighted sum read or write 4 tensors of $H \times T \times T$
    - In FP32, Octo-Base: $38 \times 2.1$ MB $+ 4 \times 22.9$ MB $\approx 172$ MB per layer, $12 \times 172 \approx 2.06$ GB per step, 1.10 GB of it in the scores
    - In FP32, Octo-Small: $38 \times 1.06$ MB $+ 4 \times 11.4$ MB $\approx 86$ MB per layer, $12 \times 86 \approx 1.03$ GB per step
    - CNN activations: each layer's output written by the convolution, read and written by GroupNorm and by ReLU, and read by the next layer, about 32 MB per workspace frame and 8 MB per wrist frame, 0.08 GB for both timesteps. T5's activations over 16 tokens add 0.02 GB
    - Totals: Octo-Base $0.71 + 2.06 + 0.10 \approx 2.87$ GB, Octo-Small $0.45 + 1.03 + 0.10 \approx 1.58$ GB
    - Weights only: Octo-Base $140.7\text{ G} \div 0.71\text{ GB} \approx 198$, Octo-Small $43.8\text{ G} \div 0.45\text{ GB} \approx 97$
    - TF32 ridge points: A100 $156\text{ TFLOPS} \div 2{,}039\text{ GB/s} \approx 77$, RTX 4090 $82.6 \div 1{,}008 \approx 82$



## 3. Profiling

This section measures Octo-Base on the A100 and RTX 4090 in PyTorch. Octo-Small and Thor are left out for now.

### 3.1 Setup

- **Model:** Octo-Base with the released octo-base-1.5 weights, run through an unofficial PyTorch port, and T5-base's encoder, in FP32 with TF32 matrix math, as the released checkpoint stores it.
- **Inputs:** random frames for two timesteps from the 256 × 256 workspace camera and the 128 × 128 wrist camera, and the instruction "pick up the apple".
- **One step:** T5 on the instruction, both CNNs on both frames, one transformer pass over 690 tokens, and 20 denoising steps of the head.
- **Timing:** batch 1, 20 warmup steps, then the median of 100, with CUDA graphs, which capture the whole step once and replay it with a single launch.

Without CUDA graphs, a step took 34 ms on the A100 and 36 ms on the 4090, 3.5 and 4.9× slower.

### 3.2 Per step

<figure markdown="span">
  ![Measured Octo-Base time per step with CUDA graphs, as stacked bars split into matmul and convolution, and elementwise, norm and softmax: A100 9.7 ms, RTX 4090 7.4 ms. The elementwise part is larger on the A100](../assets/octo/per-step.svg){ width="556" }
</figure>

- **One step takes 7.4 ms on the 4090 and 9.7 ms on the A100.** Each step outputs a chunk of 4 actions, about 2 ms per action.
- **The transformer takes 50 to 57% of the step,** T5 and the CNNs 24 to 25%, and the diffusion head 19 to 25%. The head's 20 steps are 0.1% of the FLOPs but run one after another on a single token.
- **Neither GPU comes close to section 2.2's limit.** A step moves its 2.87 GB at 295 GB/s on the A100 and 387 GB/s on the 4090, 14% and 38% of peak bandwidth, and runs its 140.7 GFLOPs at 9% and 23% of peak TF32.

### 3.3 Utilization over time

One step with CUDA graphs. Each bar is a kernel: width is its run time, height its share of peak FLOPS or DRAM bandwidth, whichever is higher. White gaps are idle time.

<figure markdown="span">
  ![One Octo-Base step per GPU, with each kernel drawn as a bar as long as it ran and as tall as its share of peak FLOPS or DRAM bandwidth, plus one enlarged transformer layer. T5 and the CNNs come first, then the transformer's larger matmuls, then the head's 20 steps of short kernels. A100: 10.7 ms, 1,852 kernels, matmul bars mostly under 50%, 24% on average. RTX 4090: 9.0 ms, 1,947 kernels, matmul bars at 40 to 100%, 47% on average](../assets/octo/timeline.svg){ width="100%" }
</figure>

- **A step is about 1,900 kernels.** The median elementwise kernel runs 1.1 to 1.7 µs and the average matmul 8 to 10 µs.
- **The A100 averages 24% of its limit and the 4090 47%.** On the A100, 41% of the step runs below 20%. Its median matmul reaches 7% of peak, against 27% on the 4090.
- **The GPU is rarely idle.** Gaps between kernels take 6 to 7% of the step.

### 3.4 Where the time goes

<figure markdown="span">
  ![Share of GPU time by kernel type for one step. A100: matmul and convolution 54%, elementwise, norm and softmax 46%. RTX 4090: 64% and 36%](../assets/octo/kernel-time-mix.svg){ width="100%" }
</figure>

- **Elementwise kernels, norms and the softmax take 46% of the A100's time** and 36% of the 4090's. The attention softmax over 690 × 690 scores in each of 12 layers alone takes 7 to 8% of the step.
- **The A100's matmuls run far below its peak.** At batch 1 the transformer's matmuls have 690 rows, and the head's have 2, too few to fill 108 SMs, so the A100 ends up slower than the 4090 despite twice the bandwidth.
- **So Octo is limited by kernel count and small matmuls, not by bandwidth.** Fusing the elementwise kernels and the head's 20 steps would remove most of its 1,900 kernels.
