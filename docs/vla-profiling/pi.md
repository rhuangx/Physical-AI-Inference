---
title: "π0 and π0.5"
---

# π0 and π0.5 { .note-title }

## Foreword

[π0](https://arxiv.org/pdf/2410.24164) kept a pretrained vision-language model but stopped writing actions as tokens. A small action expert reads the language model's KV cache and generates a chunk of 50 continuous actions with flow matching. [π0.5](https://arxiv.org/pdf/2504.16054) keeps that design and trains it on far broader data, so it works in homes it has never seen. Both are released with open weights. The surprise is that the action expert, a tenth of the model's size, takes the most time on every GPU, and that is why a desktop RTX 4090 runs both models faster than an A100. This note covers how one step of each runs, what it should cost, and how fast both run on the A100, RTX 4090 and Thor.



## 1. Background

### 1.1 One step

Every step, π0 reads up to three camera frames, the instruction and the robot's state, and outputs a chunk of actions. Three stages do the work: SigLIP on each frame, Gemma 2B once over the image and prompt tokens, and the action expert, which runs 10 times. π0.5 has the same three stages.

<figure markdown="span">
  ![π0, 3.3B parameters. The instruction "pick up the apple" and three camera images of an open drawer with an apple go in, a workspace, an overhead and a wrist view. Each image goes through SigLIP into tokens, and Gemma 2B reads them with the prompt. Its KV cache goes to the action expert, which reads the robot state and noise and loops 10 times to output a chunk of continuous actions, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/pi0-architecture.svg){ width="100%" }
</figure>

### 1.2 Image tokens

SigLIP cuts each frame into 14-pixel patches, and a linear layer maps them to Gemma's width. Each camera runs on its own, so three cameras cost three times one. The prompt is padded to a fixed length, and a robot with fewer than three cameras sends blank images for the rest. The attention mask hides both, but they still run through every layer, so **padding costs as much as real input**.

<figure markdown="span">
  ![The instruction "pick up the apple" goes through a tokenizer that pads it to a fixed length, 48 or 200 prompt tokens. Three camera images of an open drawer with an apple at 224 × 224, a workspace, an overhead and a wrist view, each go through SigLIP, 27 layers, into a 16 × 16 grid, 256 tokens each. Gemma reads them as one sequence, drawn to the same scale for both models: 3 × 256 + 48 = 816 tokens in π0, and 3 × 256 + 200 = 968 in π0.5, whose prompt also holds the robot state](../assets/pi/tokens.svg){ width="100%" }
</figure>

### 1.3 Transformer

Gemma 2B runs once to fill a KV cache. Its image and prompt tokens all see each other, and its output is thrown away. The action expert is a smaller Gemma, 0.31B parameters against Gemma's 1.98B, with the same depth and head size, which is what lets each of its layers attend to the cache of Gemma's layer of the same number. Its tokens are the robot's state and the noisy actions. They see the cache, the state and each other. Nothing in the cache changes between denoising steps, so Gemma never runs again.

<figure markdown="span">
  ![Two stacks of 18 layers, one above the other. Gemma 2B runs once over 816 tokens of width 2048, with attention of 8 heads of 256 and a gated MLP of 2048 to 16,384 to 2048. Its output is not used, only its KV cache of 15 MB, with one key and one value head per layer. The action expert runs 10 times over 51 tokens of width 1024, with attention of 8 heads of 256 and a gated MLP of 1024 to 4096 to 1024, and each of its layers reads the cache of Gemma's layer of the same number. Its output is the velocity of 50 actions of 32 numbers](../assets/pi/transformer.svg){ width="100%" }
</figure>

### 1.4 Flow matching

The chunk starts as noise in the shape of the actions. In each step the expert predicts a velocity for the whole chunk, and the actions move a tenth of the way along it, so ten steps turn the noise into actions. **Only the expert repeats.** SigLIP and Gemma run once however many steps follow, which is why the smallest block ends up mattering most in section 3.

<figure markdown="span">
  ![Flow matching in π0. It starts from noise in the shape of 50 actions of 32 numbers. Ten times, an MLP mixes the noisy actions with the step, the action expert runs its 18 layers over 51 tokens, reading the robot state and Gemma's KV cache, a linear layer of 1024 to 32 gives the velocity, and an Euler step adds 0.1 times the velocity. The result is an action chunk of 50 actions of 32 numbers](../assets/pi/flow-matching.svg){ width="100%" }
</figure>

### 1.5 What π0.5 changes

π0.5 changes two things that matter for cost. First, the robot's state moves into Gemma's prompt as text. The KV cache now depends on where the robot is, and the prompt grows. Second, every norm in the action expert becomes an adaptive RMSNorm, whose scale, shift and gate are set by the denoising step. π0 mixes the step into the action tokens once, before the first layer. With adaptive norms, a layer can learn to do more in the early steps to shape the reach, or in the late steps to line up the gripper. The price is 117M extra parameters, which the expert reads in every step, for 3.35B in all against π0's 3.24B.

<figure markdown="span">
  ![π0 above π0.5 in the same layout: Gemma 2B passes its KV cache to the action expert, which outputs 50 actions. In π0, Gemma reads the images and the instruction. The action expert reads the robot state and the noisy actions, 51 tokens, and each of its 18 layers is an RMSNorm, attention, an RMSNorm and an MLP. In π0.5, the robot state moves up to Gemma, the action expert reads only the noisy actions, 50 tokens, and both norms in every layer are adaptive RMSNorms](../assets/pi/pi05.svg){ width="100%" }
</figure>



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

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and computing masked attention in full
    - SigLIP So400m/14 at 224, 256 tokens, 27 layers of width 1152 and MLP 4304: $27 \times (2 \times 256 \times (4 \times 1152^2 + 2 \times 1152 \times 4304) + 4 \times 256^2 \times 1152) + 2 \times 256 \times 588 \times 1152 \approx 219.0$ GFLOPs. Projector: $2 \times 256 \times 1152 \times 2048 \approx 1.2$ GFLOPs. Three cameras: $3 \times 220.2 \approx 660.5$
    - Gemma 2B, per layer: attention $2048 \times (2048 + 256 + 256) + 2048 \times 2048 \approx 9.4$M, gated MLP $3 \times 2048 \times 16{,}384 \approx 100.7$M, 110.1M in all and $18 \times 110.1\text{M} \approx 1.98$B in the 18 layers
    - Prefill over $N$ tokens: $2 \times 1.98\text{B} \times N + 4 \times 18 \times N^2 \times 2048$. π0 at $N = 816$: $3{,}234.3 + 98.2 \approx 3{,}332.5$ GFLOPs. π0.5 at $N = 968$: $3{,}836.8 + 138.2 \approx 3{,}975.0$
    - Action expert, per layer: attention $1024 \times (2048 + 256 + 256) + 2048 \times 1024 \approx 4.7$M, gated MLP $3 \times 1024 \times 4096 \approx 12.6$M, 17.3M in all and 311M in the 18 layers
    - One π0 denoising step, 51 tokens attending to 867: $2 \times 311.4\text{M} \times 51 + 4 \times 18 \times 51 \times 867 \times 2048 \approx 31.8 + 6.5$, plus 0.3 in the action and step layers, 38.6 GFLOPs
    - One π0.5 denoising step, 50 tokens attending to 1,018: $2 \times 311.4\text{M} \times 50 + 4 \times 18 \times 50 \times 1{,}018 \times 2048 \approx 31.1 + 7.5$, plus $37 \times 2 \times 1024 \times 3072 \approx 0.2$ in the norm layers, 38.9 GFLOPs
    - Totals: π0 $660.5 + 3{,}332.5 + 386.1 \approx 4{,}379$ GFLOPs, π0.5 $660.5 + 3{,}975.0 + 388.9 \approx 5{,}024$. Per action, divided by 50
    - Parameters from the same shapes: SigLIP 412.4M, projector 2.4M, Gemma 2B 1,981.8M in its layers and $257{,}152 \times 2048 \approx 526.6$M in its embeddings, action expert 311.4M and the action, state and step layers 3.2M, 3.24B in all. π0.5 adds $37 \times (1024 \times 3072 + 3072) \approx 116.5$M in the norm layers and drops 1.1M elsewhere, 3.35B

### 2.2 Bytes and intensity

Both run in BF16. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does. The vision encoder sits almost exactly on the A100's ridge point, so there it needs both.

| | π0 AI | π0.5 AI | A100 (153) | RTX 4090 (164) | Thor (945) |
|---|---|---|---|---|---|
| Vision encoder | 152 | 152 | memory-bound | memory-bound | memory-bound |
| Language model | 270 | 274 | compute-bound | compute-bound | memory-bound |
| Action | 31 | 22 | memory-bound | memory-bound | memory-bound |
| **Whole step** | **150** | **137** | **memory-bound** | **memory-bound** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Weights in BF16: SigLIP and projector $414.8\text{M} \times 2 \approx 0.83$ GB, Gemma's layers $1.98\text{B} \times 2 \approx 3.96$ GB, action expert $311.4\text{M} \times 2 \approx 0.62$ GB. The action, state and step layers stay in FP32, 0.01 GB, and so do π0.5's norm layers, $116.5\text{M} \times 4 \approx 0.47$ GB. Gemma's embedding table is only read one row per token
    - SigLIP activations per camera: 24 reads or writes of $256 \times 1152$, with Q, K and V each reading the input, and 4 of $256 \times 4304$ per layer, 0.62 GB. Three cameras with their weights: $3 \times (0.83 + 0.62) \approx 4.35$ GB
    - Gemma activations per layer over $N$ tokens: 30 reads or writes of $N \times 2048$ (the two RMSNorms, Q, the repeated K and V, the attention output, the output projection and the two residual adds) and 8 of $N \times 16{,}384$ (the gate and up projections, GELU, their product and the down projection's input). In BF16 5.66 GB at $N = 816$ and 6.71 GB at $N = 968$
    - Gemma attention scores: scaling, the mask, a softmax in FP32, the cast back and the weighted sum read or write about 14 tensors of $8 \times N \times N$ in BF16 per layer, 2.73 GB at $N = 816$ and 3.85 GB at $N = 968$
    - Prefill: π0 $3.96 + 5.66 + 2.73 \approx 12.4$ GB, π0.5 $3.96 + 6.71 + 3.85 \approx 14.5$ GB
    - KV cache: $2 \times 18 \times 256 \times 2$ bytes $\approx 18.4$ KB per token, 15.0 MB in π0 and 17.8 MB in π0.5. In every denoising step, each layer appends the expert's own keys and values to it and repeats the result for the 8 query heads, 0.30 GB of traffic per step in π0 and 0.36 GB in π0.5
    - One denoising step: π0 $0.62 + 0.01$ GB of weights, 0.30 for the cache, 0.18 for the attention scores and 0.12 for the other activations, 1.24 GB. π0.5 $0.62 + 0.47 + 0.01$, 0.36, 0.21 and 0.12, 1.78 GB. $1.78 \div 1.24 \approx 1.4\times$
    - Totals: π0 $4.35 + 12.35 + 12.43 \approx 29.1$ GB, π0.5 $4.35 + 14.52 + 17.83 \approx 36.7$ GB
    - BF16 peaks: A100 312 TFLOPS and 2,039 GB/s, RTX 4090 165.2 and 1,008, Thor 258 and 273. Ridge points 153, 164 and 945
    - Roofline time per π0 step, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for each of the three blocks, added up: A100 $2.1 + 10.7 + 6.1 \approx 18.9$ ms, RTX 4090 $4.3 + 20.2 + 12.3 \approx 36.8$ ms, Thor $16.0 + 45.2 + 45.5 \approx 107$ ms
    - Roofline time per π0.5 step: A100 $2.1 + 12.7 + 8.7 \approx 23.6$ ms, RTX 4090 $4.3 + 24.1 + 17.7 \approx 46.1$ ms, Thor $16.0 + 53.2 + 65.3 \approx 134$ ms



## 3. Profiling

### 3.1 Setup

- **Inputs:** three random camera frames at 224 × 224, a random robot state, and the prompt for "pick up the apple", padded to 48 or 200 tokens. The frames are already on the GPU, so preprocessing is not included.
- **One step:** SigLIP on each frame, one prefill over 816 or 968 tokens, and 10 denoising steps for a chunk of 50 actions.
- **Timing:** batch 1, 20 warmup steps, then the median of 1,000, with the whole step captured as one CUDA graph.

### 3.2 Roofline vs measured

One step's roofline time from section 2.2, against its measured time. The vision encoder is SigLIP and the projector, the language model is Gemma 2B's prefill, and the action part is the action expert's 10 denoising steps:

<figure markdown="span">
  ![Time per step in two panels on the same axis, with the roofline next to the measured time per GPU. The measured bars are split into vision encoder, language model and action. π0: A100 roofline 18.9 ms, measured 79.5 ms, of which 12.6 ms vision encoder, 23.3 ms language model and 43.6 ms action. RTX 4090 roofline 36.8 ms, measured 65.3 ms, of which 10.7, 26.5 and 28.0 ms. Thor roofline 107 ms, measured 153 ms, of which 25.1, 58.8 and 69.4 ms. π0.5: A100 roofline 23.6 ms, measured 85.4 ms, of which 12.6, 25.9 and 46.9 ms. RTX 4090 roofline 46.1 ms, measured 75.1 ms, of which 10.8, 31.0 and 33.3 ms. Thor roofline 134 ms, measured 181 ms, of which 24.9, 72.2 and 83.5 ms](../assets/pi/ideal-vs-measured.svg){ width="100%" }
</figure>

The action expert is the smallest block and the slowest on every GPU, because it runs again in every denoising step while SigLIP and Gemma run once. That also decides which GPU wins. The A100 is faster on Gemma's prefill, but it loses more than that in the action expert, so **the RTX 4090 finishes first**. π0.5 is slower than π0 because Gemma reads a longer prompt and the action expert reads more weights in every step.

### 3.3 Utilization over time

The first figure is one step of π0 and the second one step of π0.5, both with CUDA graphs. Each bar is a kernel or a run of very short ones: width is its run time and color its block. Its height is its estimated share of peak FLOP/s in the top strip of each GPU and of peak DRAM bandwidth in the bottom one. Gaps are time with no kernel running. The number above each section is its average, and the one on the right is the whole step's.

**One π0 step:** SigLIP on three cameras, Gemma's prefill and 10 denoising steps, for 50 actions.

<figure markdown="span">
  ![One π0 step per GPU, drawn as bars as long as each kernel ran, colored by block, in one strip of each kernel's share of peak FLOP/s and one of its share of peak DRAM bandwidth. The vision encoder comes first, then Gemma's prefill, then 10 identical denoising steps of short kernels. A100: 82.4 ms, peak FLOP/s vision encoder 16%, language model 45%, action 3%, 17% on average, and peak DRAM bandwidth 19%, 30%, 13%, 19% on average. RTX 4090: 66.9 ms, FLOP/s 37%, 76%, 8%, 40% on average, DRAM 44%, 40%, 42%, 40% on average. Thor: 156.4 ms, FLOP/s 10%, 21%, 2%, 11% on average, DRAM 69%, 74%, 58%, 66% on average](../assets/pi/timeline-pi0.svg){ width="100%" }
</figure>

Gemma's prefill is well used, because its long prompt gives the GPU plenty to do at once. The action expert is the opposite. Its kernels are too small to fill the A100, so most of the GPU sits idle. Thor is small enough that the same kernels come close to its memory limit instead, which is why Thor lands nearest its roofline.

**One π0.5 step:** the same stages, with a longer prompt and adaptive norms.

<figure markdown="span">
  ![One π0.5 step per GPU, drawn the same way. A100: 88.7 ms, peak FLOP/s vision encoder 16%, language model 48%, action 3%, 18% on average, and peak DRAM bandwidth 19%, 32%, 18%, 22% on average. RTX 4090: 76.6 ms, FLOP/s 37%, 77%, 7%, 40% on average, DRAM 44%, 41%, 50%, 45% on average. Thor: 185.7 ms, FLOP/s 10%, 21%, 2%, 10% on average, DRAM 69%, 75%, 70%, 72% on average](../assets/pi/timeline-pi05.svg){ width="100%" }
</figure>

The adaptive norms add kernels and weights to every denoising step, so π0.5 leans harder on memory than π0.
