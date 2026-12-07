---
title: "RT-1"
---

# RT-1 { .note-title }

## Foreword

[RT-1](https://arxiv.org/pdf/2212.06817) was the first robot transformer trained at scale. It has 35M parameters, reads the last six camera frames and an instruction, and outputs an action three times a second. It is the smallest VLA in this series and the first one profiled end to end. This note covers how one RT-1 step runs, what it should cost, and how fast it runs on the A100 and RTX 4090.

- **Result:** one RT-1 step takes 9.0 ms on the RTX 4090 and 13.7 ms on the A100 in PyTorch with CUDA graphs, 4.7× and 14× its roofline time, which is moving its 1.94 GB at full bandwidth. A step is about 2,300 short kernels with a median of 2 to 3 µs, and the A100 averages 9% of its limit.
- **What to do:** run the step as one CUDA graph. Without one it takes 57 ms on both GPUs, 4.2× and 6.4× slower. Then run the transformer once instead of 11 times, which gives the same actions from 6.9× fewer FLOPs. <!-- TODO(run): bench_torch.py single-pass timing on A100 and 4090 → add the measured single-pass speedup here --> At batch 1 the 4090 beats the A100.



## 1. Background

### 1.1 One step

Every step, RT-1 reads the six most recent camera frames, each resized to 300 × 300, together with the instruction, and outputs one action. Three stages do the work: a FiLM EfficientNet for each frame, TokenLearner, and a transformer over all six frames.

<figure markdown="span">
  ![RT-1, 35M parameters. The instruction, as tokens, and a stack of camera frames of an open drawer with an apple go into a FiLM-conditioned EfficientNet, then TokenLearner reduces the image tokens to a few, and a transformer outputs action tokens: 1 for the mode, 7 for the arm and 3 for the base. The robot then reaches into the drawer for the apple](../assets/history-of-vlas/rt1-architecture.svg){ width="100%" }
</figure>

### 1.2 FiLM EfficientNet

<figure markdown="span">
  ![The instruction "pick up the apple" goes through the Universal Sentence Encoder into an embedding of 512 numbers. A camera frame goes through MBConv blocks, each followed by a FiLM layer that the embedding feeds, then a 1 × 1 convolution, giving a 9 × 9 × 512 grid, 81 tokens per frame. Each FiLM layer computes scale × input + shift per channel](../assets/rt-1/film-efficientnet.svg){ width="100%" }
</figure>

- **The image encoder** is an EfficientNet-B3 pretrained on ImageNet. It turns each frame into a 9 × 9 grid of 512-wide features, so 81 tokens per frame.
- **The instruction** is embedded once by the Universal Sentence Encoder into 512 numbers. After each of the encoder's 26 MBConv blocks, a FiLM layer uses that embedding to scale and shift every channel, so the image features depend on the task from the first layers on.
- **FiLM starts as the identity,** so at the start of training the pretrained EfficientNet behaves exactly as it did on ImageNet.

### 1.3 TokenLearner

<figure markdown="span">
  ![TokenLearner. A frame's 81 feature tokens, a 9 × 9 × 512 grid, go through an MLP of 512 to 64 to 8 that produces 8 attention maps, each with one weight per position and focused on a different part of the image. Each map takes a weighted average of the 81 features, giving 8 tokens per frame, and six frames give 48 tokens for the transformer](../assets/rt-1/tokenlearner.svg){ width="100%" }
</figure>

- **A small MLP learns 8 attention maps** over the 81 positions and keeps one weighted average per map, so each frame becomes 8 tokens.
- **Six frames give 48 tokens,** each with a learned position embedding.

### 1.4 Transformer

<figure markdown="span">
  ![RT-1's transformer. 48 tokens, six frames of 8 with a position embedding, go through 8 identical layers. Each layer normalizes, applies causal attention with 8 heads of 128 and adds the result back, then normalizes, applies a single 512 to 512 linear layer with no activation and adds that back. A final 512 to 256 linear layer gives the action tokens](../assets/rt-1/transformer.svg){ width="100%" }
</figure>

- **8 decoder layers** of width 512, each with 8 attention heads of 128 and a causal mask.
- **An unusually small feed-forward block:** a single 512 → 512 linear layer, with no activation.
- **19M parameters,** more than the 16M on the image side.

### 1.5 Action tokens

<figure markdown="span">
  ![RT-1's 11 action tokens, grouped as 1 for the mode, 7 for the arm (x, y, z, roll, pitch, yaw and the gripper) and 3 for the base (x, y and yaw). Each is drawn as a distribution over bins with the most likely bin highlighted. Each token is a choice among 256 bins over that dimension's range, and the most likely bin becomes the command](../assets/rt-1/action-tokens.svg){ width="100%" }
</figure>

- **11 action dimensions:** 7 for the arm (x, y, z, roll, pitch, yaw and the gripper), 3 for the base (x, y and yaw) and 1 that switches between three modes.
- **256 bins each.** The output layer maps each token to 256 logits, and the most likely bin becomes the command for that dimension.
- **All 11 come out of one pass,** not one at a time. Predicting them one after another did not help and made inference more than 2× slower.



## 2. Theoretical cost

### 2.1 FLOPs

The released code, whose schedule section 3 measures, encodes only the newest frame each step and keeps the other five frames' tokens from earlier steps. Then it runs the transformer 11 times, once per action token, and each pass covers 114 tokens: the 48 image tokens and 66 action slots, 11 per frame, set to zero. Every pass gets the same input. Most of the work is in those passes:

| Stage | FLOPs per step |
|---|---|
| FiLM EfficientNet, newest frame | 3.4 G |
| TokenLearner, newest frame | under 0.1 G |
| Transformer, 11 passes over 114 tokens | 53.3 G |
| Total | 56.7 G |

The transformer's repeated passes are 94% of the work, and encoding the new frame is 6%. Since every pass gets the same input, a single pass would give the same 11 action tokens for 8.2 GFLOPs, 6.9× less.

??? note "Derivation: FLOPs"
    - EfficientNet-B3 at 300 × 300: a 3 × 3 stem, then 26 MBConv blocks, each a 1 × 1 expansion (6×, except the first stage), a depthwise 3 × 3 or 5 × 5 convolution and a 1 × 1 projection, then a 1 × 1 top convolution to 1536 channels and one to 512. Counting 2 FLOPs per multiply-add: 3.38 GFLOPs per frame, 0.25 G of it in the depthwise convolutions
    - TokenLearner, per frame: the MLP on 81 positions and 8 weighted averages of 512, $2 \times 81 \times (512 \times 64 + 64 \times 8) + 2 \times 8 \times 81 \times 512 \approx 6$ MFLOPs
    - Transformer layers, $T$ tokens: $2T \times 8 \times (3 \times 512 \times 1024 + 1024 \times 512 + 512 \times 512) + 4 \times 8 \times T^2 \times 1024$
    - Around the layers, per pass: $2T \times 512 \times (512 + 114 + 256)$ for the input, position and output layers, and $2 \times 66 \times 256 \times 512$ to embed the action slots, which are then set to zero
    - At $T = 114$: 4.85 GFLOPs per pass, $11 \times 4.85 \approx 53.3$ GFLOPs per step
    - A single pass: $3.38 + 0.01 + 4.85 \approx 8.2$ GFLOPs, $56.7 \div 8.2 \approx 6.9\times$ less
    - A single pass over the 48 image tokens only, the sequence the paper describes, without the 66 zeroed action slots: $3.38 + 0.01 + 1.92 \approx 5.3$ GFLOPs. The released weights were trained with the slots, so this needs retraining
    - Parameters from the same shapes: 11.4M in the EfficientNet, 4.2M in the FiLM layers and 0.03M in TokenLearner, 15.6M on the image side, and 19.3M in the transformer, 35.0M in all. The paper gives 16M, 19M and 35M

### 2.2 Bytes and intensity

The released checkpoint stores and runs RT-1 in FP32, and on the A100 and RTX 4090 its matrix math runs in TF32. The weights are small, 35M parameters or 140 MB, but the transformer's 77 MB is read again on every pass, so a step reads about 0.9 GB of weights. The activations add about 1 GB. The new frame's EfficientNet keeps large feature maps in its early layers, such as 144 channels at 150 × 150, 13 MB for a single tensor, and reading and writing every layer's input and output moves 0.27 GB. The 11 transformer passes move another 0.76 GB.

$$
I \approx \frac{56.7\text{ GFLOPs}}{1.94\text{ GB}} \approx 29 \text{ FLOP/byte}
$$

That is far below the TF32 ridge point of the A100 (77) and the RTX 4090 (82), so **a step is memory-bound**. Even the weight traffic alone, at about 62 FLOP/byte, would keep it below the ridge.

??? note "Derivation: bytes and intensity"
    - Weights: $35.0\text{M} \times 4$ bytes $\approx 140$ MB, 62 MB on the image side and 77 MB in the transformer
    - Weight traffic: the image side read once and the transformer once per pass, $0.062 + 11 \times 0.077 \approx 0.91$ GB per step
    - Encoder activations: each layer's input and output read or written once in FP32, including the squeeze-excite scaling and the FiLM layer after every block: 270 MB for the new frame
    - Largest single tensor: the second stage's first expansion, $150 \times 150 \times 144 \times 4$ bytes $\approx 13$ MB
    - Transformer activations per layer, $T = 114$: the inputs and outputs of the two LayerNorms, Q, K and V, the output projection, the feed-forward layer and the two residual adds come to 30 tensors of $T \times 512$, and the attention scores, their softmax and the weighted sum read or write 4 tensors of $8 \times T \times T$. In FP32 that is 8.7 MB per layer, 69 MB per pass and $11 \times 69 \approx 0.76$ GB per step
    - Intensity: $56.7\text{ G} \div (0.91 + 0.27 + 0.76)\text{ GB} \approx 29$ FLOP/byte. Weights only: $56.7\text{ G} \div 0.91\text{ GB} \approx 62$
    - TF32 ridge points: A100 $156\text{ TFLOPS} \div 2{,}039\text{ GB/s} \approx 77$, RTX 4090 $82.6 \div 1{,}008 \approx 82$
    - One transformer layer's weights: Q, K, V, output projection, feed-forward layer and two LayerNorms, $2.37\text{M} \times 4$ bytes $\approx 9.5$ MB
    - Roofline time per step, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$: A100 $\max(56.7\text{ G} \div 156\text{ T}, 1.94\text{ GB} \div 2{,}039\text{ GB/s}) = \max(0.36, 0.95) = 0.95$ ms, RTX 4090 $\max(0.69, 1.92) = 1.92$ ms. Both are set by bandwidth



## 3. Profiling

This section measures RT-1 on the A100 and RTX 4090 in PyTorch.

### 3.1 Setup

- **Model:** an unofficial PyTorch port of Google's code, with random weights in FP32 and TF32 matrix math.
- **Inputs:** a random 256 × 320 camera frame, resized to 300 × 300, and a random 512-number instruction embedding. The other five frames' tokens come from the policy state.
- **One step:** what the released code does once the six-frame history is full: encode the new frame, then run the transformer 11 times over 114 tokens and detokenize the 11 action tokens.
- **Timing:** batch 1, 20 warmup steps, then the median of 100 steps, with the whole step captured as one CUDA graph. <!-- TODO(run): run_torch.sh on both GPUs with the 1,000-step default → replace with "then 1,000 timed steps, with every step's latency kept and the SM clock, memory clock and power sampled ten times a second during the timed loop", refresh every timing in this section, and mention the per-step latency plot only if it shows outliers or two modes -->

### 3.2 Roofline vs measured

<figure markdown="span">
  ![RT-1 time per step, with the roofline next to the measured time per GPU. The measured bars are split into matmul and elementwise. A100: roofline 0.95 ms, measured 13.7 ms, 9.4 ms of it matmul and 4.3 ms elementwise. RTX 4090: roofline 1.9 ms, measured 9.0 ms, 6.7 and 2.3 ms](../assets/rt-1/ideal-vs-measured.svg){ width="100%" }
</figure>

The roofline here is the time to move a step's 1.94 GB at full DRAM bandwidth, 0.95 ms on the A100 and 1.92 ms on the 4090, since bandwidth, not compute, bounds RT-1 on both. **The fastest run still takes 14× the roofline on the A100 and 4.7× on the 4090.**

### 3.3 Where the time goes

<!-- TODO(run): run_torch.sh timeline on A100 and 4090 → time-by-block.svg (stacked: Vision encoder, Language model, Diffusion / flow matching, Other, time with no kernel running) and block-op-classes.svg (matmul vs elementwise inside each block), then the bullets on block shares -->

Over the whole step, with CUDA graphs:

- **Matmuls take 67% of the A100's step and 73% of the 4090's.** These are the transformer's projections and its single feed-forward layer, run again in every pass, and the encoder's convolutions.
- **Elementwise work takes 30% and 25%.** Each activation, add, norm, softmax and depthwise convolution is its own kernel.
- **Time with no kernel running is 2.4% and 2.5%,** so the GPU is busy almost all the step, just not with much work per kernel.
- **A step is 2,406 kernels on the A100 and 2,294 on the 4090,** with a median kernel time of 3.3 µs and 2.0 µs.

RT-1 has no diffusion or flow-matching head, so that block stays at zero in every chart, as the legend keeps the same five entries in every VLA note.

### 3.4 Utilization by block

<!-- TODO(run): run_torch.sh ncu on A100 and 4090 → utilization.svg (per block: % of peak FLOP/s with section 2.1's FLOPs, % of peak DRAM bandwidth from measured bytes, SM busy, one panel per GPU) -->

<!-- TODO(run): run_torch.sh timeline on A100 and 4090 → timeline-blocks.svg (one step, kernels coloured matmul or elementwise, block regions marked, one transformer layer enlarged), then bullets on the 11 identical passes -->

Peaks are dense TF32 on the A100 (156 TFLOP/s, 2,039 GB/s) and the RTX 4090 (82.6 TFLOP/s, 1,008 GB/s).

### 3.5 Roofline

<!-- TODO(run): run_torch.sh ncu on A100 and 4090 → roofline-a100.svg, roofline-rtx4090.svg (one point per block and one for the whole step from measured DRAM bytes, section 2.2's prediction hollow), then compare measured bytes with 1.94 GB -->

The [roofline](../gpu-fundamentals/roofline-batch-1.md) places each block by its FLOPs per byte of DRAM traffic. Section 2.2 predicts 29 FLOP/byte for the step, below every ridge point. If the measured traffic comes in well under 1.94 GB, the cache is why: the transformer's 77 MB of weights nearly fits in the 4090's 72 MB L2, and one 9.5 MB layer fits easily in the A100's 40 MB, so the 11 passes need not reread every weight from DRAM.

### 3.6 Takeaways

- **RT-1 takes 4.7 to 14× its roofline time even at its best.**
- **Kernel count limits it, not bandwidth or FLOPs.** About 2,300 kernels of 2 to 3 µs each do too little work per launch, and the GPU is busy almost the whole step.
- **The fixes, in order:** capture the step as one CUDA graph (4.2 to 6.4× measured), then run the transformer once (6.9× fewer FLOPs, same actions). <!-- TODO(run): measured single-pass speedup --> Retraining without the action slots would save a little more.
- **What carries over to larger VLAs:** at batch 1 the A100's extra FLOPs go unused and the 4090 wins, launch overhead dominates small models, and repeated passes over the same input are worth looking for before any kernel work.
