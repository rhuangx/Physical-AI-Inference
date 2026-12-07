---
title: "RT-1"
---

# RT-1 { .note-title }

## Foreword

[RT-1](https://arxiv.org/pdf/2212.06817) was the first robot transformer trained at scale. It has 35M parameters, reads the last six camera frames and an instruction, and outputs an action three times a second. It is the smallest VLA in this series and the first one profiled end to end. This note covers how one RT-1 step runs, what it should cost, and how fast it runs on the A100, RTX 4090 and Thor.

- **Result:** one RT-1 step takes 9.0 ms on the RTX 4090, 13.5 ms on Thor and 13.7 ms on the A100 in PyTorch with CUDA graphs, 4.7×, 1.9× and 14× its roofline time, which is moving its 1.94 GB at full bandwidth. The language model takes 69 to 81% of the step, because the transformer runs 11 times, the vision encoder 15 to 30% and the action part 1%. The A100 averages 9% of its limit and Thor 63%, which is how Thor keeps up with it.
- **What to do:** run the step as one CUDA graph. Without one it takes 57 ms on the A100 and 4090 and 41 ms on Thor, 3.1 to 6.4× slower. Then run the transformer once instead of 11 times, which gives the same actions from 6.9× fewer FLOPs and cuts Thor's step from 13.5 to 5.0 ms. <!-- TODO(run): bench_torch.py single-pass timing on A100 and 4090 → add the measured single-pass speedup here --> At batch 1 the 4090 beats the A100.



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

That is far below the TF32 ridge point of the A100 (77) and the RTX 4090 (82), and below Thor's BF16 ridge point (945), so **a step is memory-bound**. Even the weight traffic alone, at about 62 FLOP/byte, would keep it below the ridge.

??? note "Derivation: bytes and intensity"
    - Weights: $35.0\text{M} \times 4$ bytes $\approx 140$ MB, 62 MB on the image side and 77 MB in the transformer
    - Weight traffic: the image side read once and the transformer once per pass, $0.062 + 11 \times 0.077 \approx 0.91$ GB per step
    - Encoder activations: each layer's input and output read or written once in FP32, including the squeeze-excite scaling and the FiLM layer after every block: 270 MB for the new frame
    - Largest single tensor: the second stage's first expansion, $150 \times 150 \times 144 \times 4$ bytes $\approx 13$ MB
    - Transformer activations per layer, $T = 114$: the inputs and outputs of the two LayerNorms, Q, K and V, the output projection, the feed-forward layer and the two residual adds come to 30 tensors of $T \times 512$, and the attention scores, their softmax and the weighted sum read or write 4 tensors of $8 \times T \times T$. In FP32 that is 8.7 MB per layer, 69 MB per pass and $11 \times 69 \approx 0.76$ GB per step
    - Intensity: $56.7\text{ G} \div (0.91 + 0.27 + 0.76)\text{ GB} \approx 29$ FLOP/byte. Weights only: $56.7\text{ G} \div 0.91\text{ GB} \approx 62$
    - TF32 ridge points: A100 $156\text{ TFLOPS} \div 2{,}039\text{ GB/s} \approx 77$, RTX 4090 $82.6 \div 1{,}008 \approx 82$
    - Roofline time per step, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$: A100 $\max(56.7\text{ G} \div 156\text{ T}, 1.94\text{ GB} \div 2{,}039\text{ GB/s}) = \max(0.36, 0.95) = 0.95$ ms, RTX 4090 $\max(0.69, 1.92) = 1.92$ ms, Thor $\max(0.22, 7.11) = 7.11$ ms with its BF16 peak of 258 TFLOPS and 273 GB/s. All three are set by bandwidth



## 3. Profiling

This section measures RT-1 on the A100, RTX 4090 and Thor in PyTorch, version 2.5.1 on the first two and 2.13 on Thor.

### 3.1 Setup

- **Model:** an unofficial PyTorch port of Google's code, with random weights in FP32 and TF32 matrix math.
- **Inputs:** a random 256 × 320 camera frame, resized to 300 × 300, and a random 512-number instruction embedding. The other five frames' tokens come from the policy state.
- **One step:** what the released code does once the six-frame history is full: encode the new frame, then run the transformer 11 times over 114 tokens and detokenize the 11 action tokens.
- **Timing:** batch 1, 20 warmup steps, then the median of 100 steps, 1,000 on Thor, with the whole step captured as one CUDA graph. <!-- TODO(run): run_torch.sh on both GPUs with the 1,000-step default → replace with "then 1,000 timed steps, with every step's latency kept and the SM clock, memory clock and power sampled ten times a second during the timed loop", refresh every timing in this section, and mention the per-step latency plot only if it shows outliers or two modes -->

### 3.2 Roofline vs measured

One step's roofline time from section 2.2, against its measured time. The vision encoder is EfficientNet and TokenLearner on the new frame, the language model is the 11 transformer passes, and the action part turns each pass's output into an action token:

<figure markdown="span">
  ![RT-1 time per step, with the roofline next to the measured time per GPU. The measured bars are split into vision encoder, language model and action. A100: roofline 0.95 ms, measured 13.7 ms, of which 2.5 ms vision encoder, 11.1 ms language model and 0.15 ms action. RTX 4090: roofline 1.9 ms, measured 9.0 ms, of which 1.4, 7.5 and 0.09 ms. Thor: roofline 7.1 ms, measured 13.5 ms, of which 4.1, 9.3 and 0.13 ms](../assets/rt-1/ideal-vs-measured.svg){ width="100%" }
</figure>

- **The language model takes most of the step,** 11.1 ms on the A100, 7.5 ms on the 4090 and 9.3 ms on Thor, because the transformer runs 11 times, at 0.7 to 1.0 ms per pass.
- **The vision encoder takes 2.5 ms on the A100, 1.4 ms on the 4090 and 4.1 ms on Thor.** Only the new frame is encoded, since the other five come from the policy state.
- **The action part takes 1%.** It is one small output layer and an argmax per token.
- **A step takes 14× its roofline on the A100, 4.7× on the 4090 and 1.9× on Thor.** The roofline is the time to move the step's 1.94 GB at full bandwidth. Thor has an eighth of the A100's bandwidth, yet it runs the step just as fast.

### 3.3 Utilization over time

One step with CUDA graphs. Each bar is a kernel: width is its run time, height its share of peak FLOPS or DRAM bandwidth, whichever is higher, and color its block. Gaps are time with no kernel running. The number above each section is its average, and the one on the right is the whole step's.

<figure markdown="span">
  ![One RT-1 step per GPU, with each kernel drawn as a bar as long as it ran and as tall as its share of peak FLOPS or DRAM bandwidth, colored by block, plus one enlarged transformer pass. The vision encoder comes first, then 11 identical transformer passes, each ending in a sliver of action kernels. A100: 15.3 ms, 2,406 kernels, vision encoder 15%, language model 8%, 9% on average. RTX 4090: 10.1 ms, 2,294 kernels, vision encoder 45%, language model 25%, 25% on average. Thor: 14.1 ms, 2,301 kernels, vision encoder 54%, language model 69%, 63% on average](../assets/rt-1/timeline.svg){ width="100%" }
</figure>

- **The step is one encoder pass and 11 identical transformer passes.** Each pass is 8 layers of the same short kernels.
- **The A100 averages 9% of its limit, the 4090 25% and Thor 63%.** On the A100, 84% of the step runs below 20%. On Thor, 10% does.
- **The language model's matmuls have only 114 rows, too few for the larger GPUs.** It reaches 8% on the A100 and 25% on the 4090, below the vision encoder's 15% and 45%. On Thor it reaches 69%, above the encoder's 54%. The action kernels, a sliver at the end of each pass, reach 3%, 10% and 26%.

### 3.4 Where the time goes

<figure markdown="span">
  ![Time per RT-1 step with CUDA graphs, split into vision encoder, language model, action and time with no kernel running. A100: 2.49, 11.0, 0.15 and 0.34 ms, 14.0 ms in all. RTX 4090: 1.40, 7.45, 0.09 and 0.23 ms, 9.18 ms. Thor: 4.24, 9.58, 0.13 and 0 ms, 14.0 ms](../assets/rt-1/time-by-block.svg){ width="100%" }
</figure>

- **The language model takes 79% of the A100's step, 81% of the 4090's and 69% of Thor's,** the vision encoder 18%, 15% and 30%, and the action part 1%.
- **Time with no kernel running is at most 2.5%,** so the GPU is busy almost all the step, just not with much work per kernel.
- **On the A100 and 4090, kernel count limits RT-1, not bandwidth or FLOPs.** A step is about 2,300 kernels with a median of 2 to 4 µs, and 1,600 to 1,700 of them are in the language model. Thor is small enough for those kernels to fill it, so it runs close to its bandwidth limit.
- **So the transformer is the block to fix.** Running it once instead of 11 times gives the same actions from 6.9× fewer FLOPs, and on Thor it takes 5.0 ms instead of 13.5, 2.7× faster.
