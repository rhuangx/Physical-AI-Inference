---
title: "RT-1"
---

# RT-1 { .note-title }

## Foreword

[RT-1](https://arxiv.org/pdf/2212.06817) was the first robot transformer trained at scale. It has 35M parameters, reads the last six camera frames and an instruction, and outputs an action three times a second. It is the smallest VLA in this series and the first one profiled end to end. This note covers how one RT-1 step runs, what it should cost, and how fast it runs on the A100 and RTX 4090.

- **Result:** one step of the released RT-1 takes 27 ms on the A100 and 32 ms on the RTX 4090 with XLA, about 10× faster than its 3 Hz control loop needs. But it moves data at only 4 to 6% of peak bandwidth, far from the memory limit that sets its cost on paper.
- **What to do:** turn on XLA. TensorFlow's default executor is 3.7× slower on the A100 and 5.7× on the 4090. Then cut the work itself: the released code runs the transformer 11 times on the same input, 6.9× the FLOPs of a single pass that gives the same actions.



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

The released code, which section 3 measures, encodes only the newest frame each step and keeps the other five frames' tokens from earlier steps. Then it runs the transformer 11 times, once per action token, and each pass covers 114 tokens: the 48 image tokens and 66 action slots, 11 per frame, set to zero. Every pass gets the same input. Most of the work is in those passes:

| Stage | FLOPs per step |
|---|---|
| FiLM EfficientNet, newest frame | 3.4 G |
| TokenLearner, newest frame | under 0.1 G |
| Transformer, 11 passes over 114 tokens | 53.3 G |
| Total | 56.7 G |

The transformer's repeated passes are 94% of the work, and encoding the new frame is 6%.

??? note "Derivation: FLOPs"
    - EfficientNet-B3 at 300 × 300: a 3 × 3 stem, then 26 MBConv blocks, each a 1 × 1 expansion (6×, except the first stage), a depthwise 3 × 3 or 5 × 5 convolution and a 1 × 1 projection, then a 1 × 1 top convolution to 1536 channels and one to 512. Counting 2 FLOPs per multiply-add: 3.38 GFLOPs per frame, 0.25 G of it in the depthwise convolutions
    - TokenLearner, per frame: the MLP on 81 positions and 8 weighted averages of 512, $2 \times 81 \times (512 \times 64 + 64 \times 8) + 2 \times 8 \times 81 \times 512 \approx 6$ MFLOPs
    - Transformer layers, $T$ tokens: $2T \times 8 \times (3 \times 512 \times 1024 + 1024 \times 512 + 512 \times 512) + 4 \times 8 \times T^2 \times 1024$
    - Around the layers, per pass: $2T \times 512 \times (512 + 114 + 256)$ for the input, position and output layers, and $2 \times 66 \times 256 \times 512$ to embed the action slots, which are then set to zero
    - At $T = 114$: 4.85 GFLOPs per pass, $11 \times 4.85 \approx 53.3$ GFLOPs per step
    - Parameters from the same shapes: 11.4M in the EfficientNet, 4.2M in the FiLM layers and 0.03M in TokenLearner, 15.6M on the image side, and 19.3M in the transformer, 35.0M in all. The paper gives 16M, 19M and 35M

### 2.2 Bytes and intensity

The released checkpoint stores and runs RT-1 in FP32, and on the A100 and RTX 4090 TensorFlow does its matrix math in TF32. The weights are small, 35M parameters or 140 MB, but the transformer's 77 MB is read again on every pass, so a step reads about 0.9 GB of weights. The activations add about 1 GB. The new frame's EfficientNet keeps large feature maps in its early layers, such as 144 channels at 150 × 150, 13 MB for a single tensor, and reading and writing every layer's input and output moves 0.27 GB. The 11 transformer passes move another 0.76 GB.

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

### 2.3 Passes and tokens

The 11 passes are the biggest cost, and they repeat the same work:

| Schedule | FLOPs per step |
|---|---|
| Released code: 11 passes over 114 tokens | 56.7 G |
| One pass over 114 tokens, same actions | 8.2 G |
| One pass over the 48 image tokens, as in the paper | 5.3 G |

- **One pass gives the same 11 action tokens,** because the 11 released passes see the same input. It cuts the work by 6.9×.
- **Dropping the 66 zeroed action slots,** as the paper describes, cuts another 1.6×. But the released weights were trained with those slots, so it changes the actions and would need retraining.



## 3. Profiling

This section measures the released RT-1 checkpoint on the A100 and RTX 4090. Thor is left out for now: the released checkpoint needs TensorFlow, and this series has no working TensorFlow GPU build on Thor yet.

### 3.1 Setup

- **Model:** rt1main, the released checkpoint of RT-1 trained on 700 tasks, run as Google shipped it: the TF-Agents policy in TensorFlow 2.15, with FP32 weights and TF32 matrix math.
- **Inputs:** a random 256 × 320 camera image and a random 512-number instruction embedding each step. The policy keeps the last six frames and the action tokens in its state, and each step feeds in the state returned by the step before.
- **Timing:** batch 1, the only batch size the released checkpoint accepts, 20 warmup steps, then the median of 100, with TensorFlow's default executor and with XLA auto-clustering, which compiles groups of operations into fused kernels.

### 3.2 Per step

<figure markdown="span">
  ![Median time per RT-1 step at batch 1. Default executor: A100 99.4 ms, RTX 4090 185.4 ms. XLA: A100 26.8 ms, RTX 4090 32.4 ms](../assets/rt-1/per-step.svg){ width="292" }
</figure>

- **With XLA, one step takes 27 ms on the A100 and 32 ms on the 4090,** 37 and 31 steps a second. RT-1 acts three times a second, so both have about 10× headroom.
- **The default executor is 3.7× slower on the A100 and 5.7× on the 4090,** 99 and 185 ms. Its steps also vary widely: on the 4090 the fastest took 81 ms and the slowest 5% over 198 ms.
- **Neither GPU comes close to section 2.2's limit.** With XLA, a step moves its 1.94 GB at 72 GB/s on the A100 and 60 GB/s on the 4090, 4% and 6% of peak bandwidth, and runs its 56.7 GFLOPs at about 2% of peak TF32.
