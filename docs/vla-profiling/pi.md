---
title: "π0 and π0.5"
---

# π0 and π0.5 { .note-title }

## Foreword

[π0](https://arxiv.org/pdf/2410.24164) kept a pretrained vision-language model but stopped writing actions as tokens. A small action expert reads the language model's KV cache and generates a chunk of 50 continuous actions with flow matching. [π0.5](https://arxiv.org/pdf/2504.16054) keeps that design and trains it on far broader data, so it works in homes it has never seen. Both are released with open weights. This note covers how one step of each runs, what it should cost, and how fast both run on the A100, RTX 4090 and Thor.

- **Result:** one π0 step takes 65 ms on the RTX 4090, 80 ms on the A100 and 153 ms on Thor for 50 actions, 1.8×, 4.2× and 1.4× its roofline time. π0.5 takes 75, 85 and 181 ms. The action expert is the largest block at 43 to 55% of every step, though it does under 10% of the FLOPs, because its 10 denoising steps launch 9,500 to 12,000 small kernels.
- **What to do:** run the step as one CUDA graph. Without one it is 1.2× slower on Thor, 1.9 to 2.1× on the A100 and 3.6 to 3.8× on the 4090. At batch 1 the 4090 beats the A100. Fewer denoising steps is the biggest lever, since each costs 3 to 9 ms. Fused attention and one batch for the three cameras should help too: π0's three blocks measured that way in Putting It Together add up to 57 to 121 ms, 13 to 25% less.



## 1. Background

### 1.1 One step

Every step, π0 reads up to three camera frames at 224 × 224, the instruction and the robot's state, and outputs a chunk of 50 actions. Three stages do the work: SigLIP on each frame, Gemma 2B once over the image and prompt tokens, and the action expert, which runs 10 times. π0.5 has the same three stages.

<figure markdown="span">
  ![π0, 3.3B parameters. The instruction "pick up the apple" and three camera images of an open drawer with an apple go in, a workspace, an overhead and a wrist view. Each image goes through SigLIP into tokens, and Gemma 2B reads them with the prompt. Its KV cache goes to the action expert, which reads the robot state and noise and loops 10 times to output a chunk of continuous actions, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/pi0-architecture.svg){ width="100%" }
</figure>

### 1.2 Tokens

<figure markdown="span">
  ![Three camera images of an open drawer with an apple, a workspace, an overhead and a wrist view, each go through SigLIP, 412M parameters, giving 256 tokens each. Two sequences drawn to the same scale: π0 has 816 tokens, 3 × 256 image tokens and 48 prompt tokens. π0.5 has 968, 3 × 256 image tokens and 200 tokens for the prompt and the robot state](../assets/pi/tokens.svg){ width="100%" }
</figure>

- **SigLIP So400m/14** cuts each frame into a 16 × 16 grid of 14-pixel patches, 256 tokens, and a linear layer of 1152 → 2048 maps them to Gemma's width. Each camera runs on its own.
- **The prompt is padded to a fixed length,** 48 tokens in π0 and 200 in π0.5, so Gemma reads 816 and 968 tokens.
- **Padding costs as much as real input.** A robot with fewer than three cameras sends blank images for the rest. The attention mask hides them and the prompt's padding, but both still run through every layer.

### 1.3 Transformer

<figure markdown="span">
  ![Two stacks of 18 layers, one above the other. Gemma 2B runs once over 816 tokens of width 2048, with attention of 8 heads of 256 and a gated MLP of 2048 to 16,384 to 2048. Its output is not used, only its KV cache of 15 MB, with one key and one value head per layer. The action expert runs 10 times over 51 tokens of width 1024, with attention of 8 heads of 256 and a gated MLP of 1024 to 4096 to 1024, and each of its layers reads the cache of Gemma's layer of the same number. Its output is the velocity of 50 actions of 32 numbers](../assets/pi/transformer.svg){ width="100%" }
</figure>

| | Gemma 2B | Action expert |
|---|---|---|
| Layers | 18 | 18 |
| Width | 2048 | 1024 |
| Attention | 8 query heads of 256, 1 key and value head | the same |
| MLP | 16,384 | 4096 |
| Parameters | 1.98B, plus 0.53B of embeddings | 0.31B |
| Runs per step | 1 | 10 |

- **Gemma 2B fills a KV cache.** Its image and prompt tokens all see each other, and its output is thrown away. Only the keys and values it leaves behind are used.
- **The action expert is a smaller Gemma** with the same 18 layers and the same head size, so each of its layers can attend to the cache of Gemma's layer of the same number.
- **The expert's tokens** are the robot's state and the 50 noisy actions, 51 in all. The actions see the cache, the state and each other, and nothing in the cache changes between steps.

### 1.4 Flow matching

<figure markdown="span">
  ![Flow matching in π0. It starts from noise in the shape of 50 actions of 32 numbers. Ten times, an MLP mixes the noisy actions with the step, the action expert runs its 18 layers over 51 tokens, reading the robot state and Gemma's KV cache, a linear layer of 1024 to 32 gives the velocity, and an Euler step adds 0.1 times the velocity. The result is an action chunk of 50 actions of 32 numbers](../assets/pi/flow-matching.svg){ width="100%" }
</figure>

- **The chunk starts as noise:** 50 actions of 32 numbers. Robots with fewer joints use the first few numbers and ignore the rest.
- **Each step predicts a velocity** for the whole chunk and moves the actions a tenth of the way along it. Ten steps turn the noise into actions.
- **Only the expert repeats.** SigLIP and Gemma run once, however many steps follow.

### 1.5 What π0.5 changes

<figure markdown="span">
  ![π0 above π0.5 in the same layout: Gemma 2B passes its KV cache to the action expert, which outputs 50 actions. In π0, Gemma reads the images and the instruction. The action expert reads the robot state and the noisy actions, 51 tokens, and each of its 18 layers is an RMSNorm, attention, an RMSNorm and an MLP. In π0.5, the robot state moves up to Gemma, the action expert reads only the noisy actions, 50 tokens, and both norms in every layer are adaptive RMSNorms](../assets/pi/pi05.svg){ width="100%" }
</figure>

- **Gemma reads the robot's state,** written as text after the instruction, one number from 0 to 255 per value. The KV cache now depends on where the robot is. The prompt grows from 48 to 200 tokens, and the expert drops from 51 to 50.
- **Adaptive RMSNorm lets every layer respond to the denoising step.** π0 mixes the step into the action tokens once before the first layer. In π0.5 the step controls the scale, shift and gate of every norm. A layer can then learn to contribute more in the early steps to shape the reach or more in the late steps to line up the gripper. The adaptive norms add 117M parameters.
- **The released code skips subtasks.** The paper's π0.5 first writes the next subtask as text. The code, and section 2, go straight from the prompt to the actions.

| | π0 | π0.5 |
|---|---|---|
| Tokens into Gemma 2B | 816 | 968 |
| Tokens into the action expert | 51 | 50 |
| Robot state | 1 token in the expert | text in the prompt |
| Denoising steps | 10 | 10 |
| Actions per step | 50 | 50 |
| Parameters | 3.24B | 3.35B |



## 2. Theoretical cost

### 2.1 FLOPs

The released code encodes all three cameras, runs Gemma 2B once over the padded prefix, and runs the action expert 10 times:

| Stage | π0 | π0.5 |
|---|---|---|
| SigLIP and projector, 3 cameras | 661 G | 661 G |
| Gemma 2B, 1 prefill | 3,332 G | 3,975 G |
| Action expert, 10 steps | 386 G | 389 G |
| Total per step | 4.38 T | 5.02 T |
| Per action | 88 G | 100 G |

- **Gemma's prefill is 76% of π0's work and 79% of π0.5's.** The vision encoder is 13 to 15% and the action expert 8 to 9%.
- **π0.5 does 15% more work,** nearly all of it from its longer prompt. The expert's new norm layers add under 1% to a denoising step.
- **Part of the prefill is wasted.** Only the last layer's keys and values are used, not its attention output or MLP, which are 183 G in π0 and 219 G in π0.5.

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and computing masked attention in full
    - SigLIP So400m/14 at 224, 256 tokens, 27 layers of width 1152 and MLP 4304: $27 \times (2 \times 256 \times (4 \times 1152^2 + 2 \times 1152 \times 4304) + 4 \times 256^2 \times 1152) + 2 \times 256 \times 588 \times 1152 \approx 219.0$ GFLOPs. Projector: $2 \times 256 \times 1152 \times 2048 \approx 1.2$ GFLOPs. Three cameras: $3 \times 220.2 \approx 660.5$
    - Gemma 2B, per layer: attention $2048 \times (2048 + 256 + 256) + 2048 \times 2048 \approx 9.4$M, gated MLP $3 \times 2048 \times 16{,}384 \approx 100.7$M, 110.1M in all and $18 \times 110.1\text{M} \approx 1.98$B in the 18 layers
    - Prefill over $N$ tokens: $2 \times 1.98\text{B} \times N + 4 \times 18 \times N^2 \times 2048$. π0 at $N = 816$: $3{,}234.3 + 98.2 \approx 3{,}332.5$ GFLOPs. π0.5 at $N = 968$: $3{,}836.8 + 138.2 \approx 3{,}975.0$
    - Unused work in the last layer, everything but its K and V projections: $2N \times (110.1\text{M} - 1.0\text{M}) + 4 \times N^2 \times 2048$, 183.4 GFLOPs in π0 and 218.8 in π0.5
    - Action expert, per layer: attention $1024 \times (2048 + 256 + 256) + 2048 \times 1024 \approx 4.7$M, gated MLP $3 \times 1024 \times 4096 \approx 12.6$M, 17.3M in all and 311M in the 18 layers
    - One π0 denoising step, 51 tokens attending to 867: $2 \times 311.4\text{M} \times 51 + 4 \times 18 \times 51 \times 867 \times 2048 \approx 31.8 + 6.5$, plus 0.3 in the action and step layers, 38.6 GFLOPs
    - One π0.5 denoising step, 50 tokens attending to 1,018: $2 \times 311.4\text{M} \times 50 + 4 \times 18 \times 50 \times 1{,}018 \times 2048 \approx 31.1 + 7.5$, plus $37 \times 2 \times 1024 \times 3072 \approx 0.2$ in the norm layers, 38.9 GFLOPs
    - Totals: π0 $660.5 + 3{,}332.5 + 386.1 \approx 4{,}379$ GFLOPs, π0.5 $660.5 + 3{,}975.0 + 388.9 \approx 5{,}024$. Per action, divided by 50
    - Parameters from the same shapes: SigLIP 412.4M, projector 2.4M, Gemma 2B 1,981.8M in its layers and $257{,}152 \times 2048 \approx 526.6$M in its embeddings, action expert 311.4M and the action, state and step layers 3.2M, 3.24B in all. π0.5 adds $37 \times (1024 \times 3072 + 3072) \approx 116.5$M in the norm layers and drops 1.1M elsewhere, 3.35B

### 2.2 Bytes and intensity

Both run in BF16. SigLIP reads its 0.8 GB of weights once per camera, and Gemma reads its 4.0 GB once. The action expert reads its 0.62 GB in every denoising step, 6.2 GB per action chunk. π0.5's norm layers stay in FP32 in the released code, so they add another 0.47 GB to every step. The activations cost more than the weights. Gemma's 816 or 968 tokens move 8.4 or 10.6 GB through its MLP, its residual stream and its attention scores, which the released code computes without a fused kernel.

$$
I_{\pi_0} \approx \frac{4.38\text{ TFLOPs}}{29.0\text{ GB}} \approx 151 \text{ FLOP/byte} \qquad I_{\pi_{0.5}} \approx \frac{5.02\text{ TFLOPs}}{36.6\text{ GB}} \approx 137 \text{ FLOP/byte}
$$

Over the whole step, both are just below the BF16 ridge point of the A100 (153) and the RTX 4090 (164), and far below Thor's (945). But that average hides three very different blocks:

| | π0 | π0.5 |
|---|---|---|
| SigLIP and projector | 4.3 GB, 155 FLOP/byte | 4.3 GB, 155 FLOP/byte |
| Gemma 2B, prefill | 12.4 GB, 270 FLOP/byte | 14.5 GB, 274 FLOP/byte |
| Action expert, 10 steps | 12.4 GB, 31 FLOP/byte | 17.8 GB, 22 FLOP/byte |

**The prefill is compute-bound on the A100 and 4090, and the action expert is memory-bound on every GPU.** The vision encoder sits right at the ridge point of both. On Thor all three are memory-bound. The expert does 8 to 9% of the FLOPs but moves 43% of π0's bytes and 49% of π0.5's, so π0.5's extra cost is mostly in its denoising steps: 1.4× the bytes of π0's for the same FLOPs.

??? note "Derivation: bytes and intensity"
    - Weights in BF16: SigLIP and projector $414.8\text{M} \times 2 \approx 0.83$ GB, Gemma's layers $1.98\text{B} \times 2 \approx 3.96$ GB, action expert $311.4\text{M} \times 2 \approx 0.62$ GB. The action, state and step layers stay in FP32, 0.01 GB, and so do π0.5's norm layers, $116.5\text{M} \times 4 \approx 0.47$ GB. Gemma's embedding table is only read one row per token
    - SigLIP activations per camera: 22 reads or writes of $256 \times 1152$ and 4 of $256 \times 4304$ per layer, 0.59 GB. Three cameras with their weights: $3 \times (0.83 + 0.59) \approx 4.26$ GB
    - Gemma activations per layer over $N$ tokens: 30 reads or writes of $N \times 2048$ (the two RMSNorms, Q, the repeated K and V, the attention output, the output projection and the two residual adds) and 8 of $N \times 16{,}384$ (the gate and up projections, GELU, their product and the down projection's input). In BF16 5.66 GB at $N = 816$ and 6.71 GB at $N = 968$
    - Gemma attention scores: scaling, the mask, a softmax in FP32, the cast back and the weighted sum read or write about 14 tensors of $8 \times N \times N$ in BF16 per layer, 2.73 GB at $N = 816$ and 3.85 GB at $N = 968$
    - Prefill: π0 $3.96 + 5.66 + 2.73 \approx 12.4$ GB, π0.5 $3.96 + 6.71 + 3.85 \approx 14.5$ GB
    - KV cache: $2 \times 18 \times 256 \times 2$ bytes $\approx 18.4$ KB per token, 15.0 MB in π0 and 17.8 MB in π0.5. In every denoising step, each layer appends the expert's own keys and values to it and repeats the result for the 8 query heads, 0.30 GB of traffic per step in π0 and 0.36 GB in π0.5
    - One denoising step: π0 $0.62 + 0.01$ GB of weights, 0.30 for the cache, 0.18 for the attention scores and 0.12 for the other activations, 1.24 GB. π0.5 $0.62 + 0.47 + 0.01$, 0.36, 0.21 and 0.12, 1.78 GB. $1.78 \div 1.24 \approx 1.4\times$
    - Totals: π0 $4.26 + 12.35 + 12.43 \approx 29.0$ GB, π0.5 $4.26 + 14.52 + 17.83 \approx 36.6$ GB
    - BF16 peaks: A100 312 TFLOPS and 2,039 GB/s, RTX 4090 165.2 and 1,008, Thor 258 and 273. Ridge points 153, 164 and 945
    - Roofline time per π0 step, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for each of the three blocks, added up: A100 $2.1 + 10.7 + 6.1 \approx 18.9$ ms, RTX 4090 $4.2 + 20.2 + 12.3 \approx 36.7$ ms, Thor $15.6 + 45.2 + 45.5 \approx 106$ ms
    - Roofline time per π0.5 step: A100 $2.1 + 12.7 + 8.7 \approx 23.6$ ms, RTX 4090 $4.2 + 24.1 + 17.7 \approx 46.0$ ms, Thor $15.6 + 53.2 + 65.3 \approx 134$ ms



## 3. Profiling

This section measures π0 and π0.5 on the A100, RTX 4090 and Thor in PyTorch, version 2.7.1 on the first two and 2.13 on Thor.

### 3.1 Setup

- **Models:** openpi's released PyTorch code with the released base weights, in BF16 with the norms and the small action layers in FP32. On Thor, π0.5 uses the weights fine-tuned on LIBERO, which have the same layers and sizes.
- **Inputs:** three random camera frames at 224 × 224, a random robot state, and the prompt for "pick up the apple", padded to 48 or 200 tokens. The frames are already on the GPU, so preprocessing is not included.
- **One step:** SigLIP on each frame, one prefill over 816 or 968 tokens, and 10 denoising steps for a chunk of 50 actions.
- **Timing:** batch 1, 20 warmup steps, then the median of 1,000, with the whole step captured as one CUDA graph.

Without CUDA graphs, a π0 step took 154 ms on the A100, 237 ms on the 4090 and 189 ms on Thor, 1.9, 3.6 and 1.2× slower, and a π0.5 step 179, 284 and 225 ms, 2.1, 3.8 and 1.2× slower.

### 3.2 Roofline vs measured

One step's roofline time from section 2.2, against its measured time. The vision encoder is SigLIP and the projector, the language model is Gemma 2B's prefill, and the action part is the action expert's 10 denoising steps:

<figure markdown="span">
  ![Time per step in two panels on the same axis, with the roofline next to the measured time per GPU. The measured bars are split into vision encoder, language model and action. π0: A100 roofline 18.9 ms, measured 79.5 ms, of which 12.6 ms vision encoder, 23.3 ms language model and 43.6 ms action. RTX 4090 roofline 36.7 ms, measured 65.3 ms, of which 10.7, 26.5 and 28.0 ms. Thor roofline 106 ms, measured 153 ms, of which 25.1, 58.8 and 69.4 ms. π0.5: A100 roofline 23.6 ms, measured 85.4 ms, of which 12.6, 25.9 and 46.9 ms. RTX 4090 roofline 46.0 ms, measured 75.1 ms, of which 10.8, 31.0 and 33.3 ms. Thor roofline 134 ms, measured 181 ms, of which 24.9, 72.2 and 83.5 ms](../assets/pi/ideal-vs-measured.svg){ width="100%" }
</figure>

- **The action expert is the slowest block on every GPU.** In π0 it takes 44 ms on the A100, 28 ms on the 4090 and 69 ms on Thor, and in π0.5 47, 33 and 84 ms.
- **The language model takes 23 to 27 ms on the A100 and 4090 in π0 and 59 ms on Thor.** The vision encoder takes 11 to 13 ms for its three cameras, and 25 ms on Thor.
- **The A100 is furthest from its roofline,** at 4.2× for π0 and 3.6× for π0.5, against 1.8× and 1.6× on the 4090 and 1.4× on Thor. The 4090 is faster than the A100 on both models, with half its bandwidth.
- **π0.5 is 7 to 18% slower than π0,** the most on Thor. About half of that is Gemma reading a longer prompt, and the other half is the action expert, with its adaptive norms and a longer cache to read.

### 3.3 Utilization over time

One step with CUDA graphs. Each bar is a kernel or a run of very short ones: width is its run time, height its share of peak FLOPS or DRAM bandwidth, whichever is higher, and color its block. Gaps are time with no kernel running. The number above each section is its average, and the one on the right is the whole step's.

<figure markdown="span">
  ![One π0 step per GPU, drawn as bars as long as each kernel ran and as tall as its share of peak FLOPS or DRAM bandwidth, colored by block, plus one enlarged denoising step. The vision encoder comes first, then Gemma's prefill with the tallest bars, then 10 identical denoising steps of short kernels. A100: 83.7 ms, 12,471 kernels, vision encoder 22%, language model 61%, action 13%, 28% on average. RTX 4090: 67.0 ms, 13,056 kernels, 49%, 91% and 42%, 62% on average. Thor: 158.0 ms, 11,823 kernels, 69%, 74% and 58%, 66% on average](../assets/pi/timeline-pi0.svg){ width="100%" }
</figure>

- **π0 averages 28% of the A100's limit, 62% of the 4090's and 66% of Thor's.** On the A100, 46% of the step runs below 20%.
- **The prefill uses the GPU best,** at 61% on the A100, 91% on the 4090 and 74% on Thor. Its matmuls have 816 rows.
- **The action expert uses it least,** at 13%, 42% and 58%. Its matmuls have 51 rows, and a kernel's median time is 2 to 3 µs.

<figure markdown="span">
  ![One π0.5 step per GPU, drawn the same way. A100: 90.3 ms, 13,881 kernels, vision encoder 22%, language model 66%, action 18%, 32% on average. RTX 4090: 76.7 ms, 14,516 kernels, 49%, 96% and 50%, 68% on average. Thor: 195.7 ms, 13,253 kernels, 69%, 75% and 70%, 68% on average](../assets/pi/timeline-pi05.svg){ width="100%" }
</figure>

- **π0.5 runs slightly fuller,** at 32%, 68% and 68%. Its adaptive norms add about 1,400 kernels to the 10 denoising steps, and they read more weights per step, so the expert gets closer to the bandwidth limit.

### 3.4 Where the time goes

<figure markdown="span">
  ![Time per step with CUDA graphs, split into vision encoder, language model, action and time with no kernel running. π0: A100 13.0, 23.8, 44.7 and 0 ms, 81.5 ms in all, RTX 4090 10.8, 26.6, 28.1 and 0 ms, 65.5 ms, Thor 25.4, 59.5, 70.3 and 1.48 ms, 157 ms. π0.5: A100 13.0, 26.6, 48.1 and 0 ms, 87.7 ms, RTX 4090 10.8, 31.1, 33.4 and 0 ms, 75.2 ms, Thor 25.4, 73.6, 85.2 and 0.53 ms, 185 ms](../assets/pi/time-by-block.svg){ width="100%" }
</figure>

- **The action expert takes 55% of the A100's step and 43 to 46% on the 4090 and Thor,** for 8 to 9% of the FLOPs. The language model takes 29 to 41%, and the vision encoder 14 to 16%.
- **More than 80% of the kernels are in the action expert.** One denoising step is 950 to 1,200 kernels and takes 4.4 to 4.8 ms on the A100, 2.8 to 3.3 ms on the 4090 and 7 to 8.4 ms on Thor.
- **So the denoising steps are what to fix.** On the A100 the expert is limited by its kernel count, since it uses only 13 to 18% of the GPU. On Thor it is already at 58 to 70%, so only fewer steps or fewer bytes per step would help much.
