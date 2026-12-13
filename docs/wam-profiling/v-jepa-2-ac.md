---
title: "V-JEPA 2-AC"
---

# V-JEPA 2-AC { .note-title }

## Foreword

[V-JEPA 2-AC](https://arxiv.org/pdf/2506.09985) is Meta's action-conditioned world model. It predicts the next camera frame as embeddings, never as pixels, and it has no action head. To act, it searches: it tries hundreds of candidate actions, predicts where each one leads, and keeps the ones that come closest to a goal image. This note uses the released [checkpoint](https://github.com/facebookresearch/vjepa2#v-jepa-2-ac), a frozen 1B ViT-g encoder from V-JEPA 2 and a 300M predictor trained on about 62 hours of [DROID](https://arxiv.org/pdf/2403.12945) video. With the released planner's defaults, 400 candidates rolled out 2 steps in FP32, the robot waits more than a minute for every move. On Thor, one planning call takes 487 s and on the RTX 4090 72.7 s, almost all of it in the predictor, for one action that spans the 0.25 s between the frames it was trained on. This note covers how one planning call runs, what it should cost, and how fast it runs on the RTX 4090 and Thor.



## 1. Background

### 1.1 One step

Every call, V-JEPA 2-AC reads one camera image at 256 × 256 and the robot's state, plans two actions ahead and outputs the first, a small move of the gripper. The task is a goal image, not an instruction. Two stages do the work: the encoder turns the image into an embedding, and a Cross-Entropy Method (CEM) search runs the predictor on 400 candidates in each of 10 rounds, each candidate a pair of actions rolled out 2 steps.

<figure markdown="span">
  ![V-JEPA 2-AC, 1.3B parameters. A frozen ViT-g encoder of 1.0B parameters encodes the current image and the goal image. The goal embedding goes to the score. A Cross-Entropy Method search takes the current embedding and the robot state, which holds the position, the rotation and the gripper. In each of 10 rounds it samples 400 candidates of 2 actions each, the predictor rolls each out 2 steps ahead, and each is scored by the L1 distance of its last predicted embedding to the goal. The best 10 move the Gaussian the actions are sampled from, and the search repeats. The result is the next action, 7 numbers, the first of the 2 planned, and then it plans again](../assets/v-jepa-2-ac/one-step.svg){ width="100%" }
</figure>

### 1.2 What it sees

The model was trained on DROID's left exterior camera, so it reads one camera image, and a goal image takes the place of an instruction. The encoder reads video in tubelets of 2 frames, so the image is repeated to fill one. The state and the action each hold the gripper's position, its rotation as three angles and how far it is closed. An action is the change of the state from one frame to the next, 0.25 s apart at the 4 frames per second it was trained on.

<figure markdown="span">
  ![A camera image of 256 × 256 pixels is repeated to make 2 frames, one tubelet. It is cut into patches of 2 × 16 × 16 pixels, a grid of 16 × 16. ViT-g with 40 blocks turns it into the image's embedding, 256 tokens of width 1408. The goal image is encoded the same way. Step 1 reads 1 action token, 1 state token and the 256 frame tokens, 258 tokens of width 1024, per candidate with its first action. Step 2 reads 516 tokens, the whole sequence again plus the second action, with the second frame a predicted embedding. Each round of the search sends 400 candidates through each step as one batch, 400 × 258 = 103,200 tokens, then 400 × 516 = 206,400](../assets/v-jepa-2-ac/tokens.svg){ width="100%" }
</figure>

### 1.3 Encoder

The encoder is V-JEPA 2's, which learned from over a million hours of internet video without labels and stays frozen while the action-conditioned model trains. Its positions come from 3D RoPE in time, height and width, not from a learned table. It runs once per call on the current image, and the goal image is encoded once per goal.

<figure markdown="span">
  ![The ViT-g encoder. Two frames of 256 × 256 become 256 patch tokens of width 1408. Each of 40 blocks has a LayerNorm and self-attention with 22 heads of 64 and 3D RoPE, then a LayerNorm and an MLP of 1408 to 6,144 to 1408, each with a residual add. After a final norm it outputs 256 tokens of width 1408. Each image is encoded on its own, and every token attends to all 256](../assets/v-jepa-2-ac/encoder.svg){ width="100%" }
</figure>

### 1.4 Predictor

Only the predictor is trained, 305M parameters, on about 62 hours of DROID video at 4 frames per second with no rewards or task labels. It predicts one step ahead, so its output at a frame's tokens is the embedding of the frame after it, given the action and the state. Besides predicting each of 15 steps from real frames, it is also trained to feed its own prediction back for a second step, which is what lets it roll out.

<figure markdown="span">
  ![The predictor. The action, 7 numbers, goes through a linear layer of 7 to 1024, the frame's 256 × 1408 embedding through one of 1408 to 1024, and the state, 7 numbers, through one of 7 to 1024. The 258 tokens of width 1024 go through 24 blocks, each with a LayerNorm and self-attention with 16 heads of 64, then a LayerNorm and an MLP of 1024 to 4,096 to 1024, each with a residual add. Attention uses a block-causal mask. At the end it keeps the 256 frame tokens, applies a norm and a linear layer of 1024 to 1408, and outputs the next frame's embedding. The action and state tokens shape the prediction and are dropped](../assets/v-jepa-2-ac/predictor.svg){ width="100%" }
</figure>

### 1.5 Rollout

The horizon is how many steps each candidate is rolled out. Each step adds the predicted frame to the sequence and runs the predictor over all of it again, because **there is no KV cache**. Between steps the [wrapper](https://github.com/facebookresearch/vjepa2/blob/main/notebooks/utils/world_model_wrapper.py) adds each candidate's action to its pose with SciPy rotations, on the CPU. The released planner uses a horizon of 2, so every candidate is two predictor passes, and the second one reads twice the tokens of the first.

<figure markdown="span">
  ![Two steps of a rollout. Step 1 reads 258 tokens, the first action, a state and 256 frame tokens, and the predictor outputs frame 2. Step 2 reads 516 tokens, all of step 1 again plus the second action, the next state and predicted frame 2, and outputs frame 3. On the right, the block-causal mask for two steps: each step sees itself and the steps before. Between steps the new pose is the old one plus the action, computed on the CPU for every candidate. Step 2 does not reuse step 1's keys and values, so it costs about twice step 1](../assets/v-jepa-2-ac/rollout.svg){ width="100%" }
</figure>

### 1.6 Planning with CEM

The [`cem`](https://github.com/facebookresearch/vjepa2/blob/main/notebooks/utils/mpc_utils.py) function searches four numbers per step, a move in x, y and z and the gripper, and holds the rotation at 0. Each of the 2 steps has its own Gaussian, which starts from a mean of 0 and a spread of 0.05 for each move and 1 for the gripper. Samples are clipped to 0.05 per axis for the moves and 0.75 for the gripper. A candidate's score is the mean absolute difference between its last predicted embedding and the goal's, over all 256 × 1408 numbers. The new mean and spread are 85% those of the best 10 candidates and 15% the old ones, and after the last round the mean is the plan. Only its first action runs before the next plan, so **the robot waits for each plan**.

<figure markdown="span">
  ![One planning call. ViT-g encodes the current image once. Then 10 rounds follow. A Gaussian over x, y, z and the gripper for each of 2 steps gives 400 candidates of 2 actions, with the rotation held at 0. The predictor runs on all 400 at once, 2 steps, and each is given an L1 score against the goal. The best 10 pull the Gaussian's mean and spread toward them. After 10 rounds the mean of step 1 is the action and the robot runs it. One planning call is 1 encoder pass, too small to draw to scale, then 10 rounds of 2 predictor passes, 400 × 258 and 400 × 516 tokens, the second about twice the first. Then the robot moves, a new image comes in, and it plans again](../assets/v-jepa-2-ac/cem.svg){ width="100%" }
</figure>



## 2. Theoretical cost

### 2.1 FLOPs

A planning call encodes one image and runs 10 rounds of 400 candidates, each rolled out 2 steps. Almost all of the work is the predictor, about 5.05 TFLOPs per candidate across the 10 rounds, and two thirds of it is step 2:

| Stage | FLOPs |
|---|---|
| ViT-g encoder, 1 image | 0.53 T |
| Predictor step 1, 10 rounds of 400 | 655.4 T |
| Predictor step 2, 10 rounds of 400 | 1,363.1 T |
| **Total per planning call** | **2,019.0 T** |

A call returns one action, so the cost per action is the same.

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add
    - ViT-g, per block and token: attention $4 \times 1408^2 \approx 7.93$M, MLP $2 \times 1408 \times 6144 \approx 17.30$M, 25.23M multiply-adds in all
    - One image over 256 tokens and 40 blocks: linear layers $2 \times 25.23\text{M} \times 256 \times 40 \approx 516.7$ GFLOPs, attention $4 \times 256^2 \times 1408 \times 40 \approx 14.8$, patch embedding $2 \times 256 \times 1536 \times 1408 \approx 1.1$. That is 532.6 GFLOPs
    - Predictor, per block and token: attention $4 \times 1024^2 \approx 4.19$M, MLP $2 \times 1024 \times 4096 \approx 8.39$M, 12.58M multiply-adds in all
    - Step 1, one candidate over 258 tokens and 24 blocks: linear layers $2 \times 12.58\text{M} \times 258 \times 24 \approx 155.8$ GFLOPs, attention $4 \times 258^2 \times 1024 \times 24 \approx 6.5$, the projections of 256 tokens from 1408 to 1024 and back $2 \times 2 \times 256 \times 1408 \times 1024 \approx 1.5$. That is 163.8 GFLOPs
    - Step 2, one candidate over 516 tokens and 24 blocks: linear layers $2 \times 12.58\text{M} \times 516 \times 24 \approx 311.6$ GFLOPs, attention $4 \times 516^2 \times 1024 \times 24 \approx 26.2$, the projections of 512 tokens $2 \times 2 \times 512 \times 1408 \times 1024 \approx 3.0$. That is 340.8 GFLOPs, 2.1 times step 1
    - The block-causal mask hides a quarter of step 2's scores, but an attention kernel given a mask still computes them, so they are counted
    - One candidate per round: $163.8 + 340.8 = 504.6$ GFLOPs, and over 10 rounds $10 \times 504.6 \approx 5{,}046$ GFLOPs
    - One planning call: step 1 $10 \times 400 \times 0.1638 \approx 655.4$ TFLOPs, step 2 $10 \times 400 \times 0.3408 \approx 1{,}363.1$, plus the encoder's 0.53. That is $0.53 + 655.4 + 1{,}363.1 \approx 2{,}019.0$ TFLOPs
    - Sampling, scoring and the CEM update: about $400 \times 256 \times 1408$ operations per round, under 0.01 TFLOPs, left out. So is the pose update on the CPU
    - Parameters from the released shapes: encoder 1,012M, predictor 305M, of which the 24 blocks are 302M. 1.32B in all

### 2.2 Bytes and intensity

The released planner runs in FP32. Nothing in it casts to a lower precision, and PyTorch leaves TF32 off for matrix multiplies by default, so the linear layers and attention run on the CUDA cores, not the Tensor Cores. Its weights are then 5.3 GB, so it fits on both GPUs. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its FP32 ridge point. Below it memory limits the speed, and above it compute does.

| | AI | RTX 4090 (82) | Thor (30) |
|---|---|---|---|
| ViT-g encoder | 84 | compute-bound | compute-bound |
| Predictor step 1 | 169 | compute-bound | compute-bound |
| Predictor step 2 | 177 | compute-bound | compute-bound |
| **Whole call** | **174** | **compute-bound** | **compute-bound** |

The predictor's intensity sits well above both ridge points. All 400 candidates share one read of its weights per step, but each brings its own activations, so the bytes grow with the candidates as fast as the FLOPs. Without Tensor Cores the RTX 4090 has more than ten times Thor's FP32 peak, so it comes out faster. The roofline time per planning call, and so per action:

| | RTX 4090 | Thor |
|---|---|---|
| ViT-g encoder | 6.4 ms | 66.6 ms |
| Predictor, 10 rounds | 24.4 s | 252.3 s |
| **Total per planning call** | **24.4 s** | **252.4 s** |

??? note "Derivation: bytes and intensity"
    - Weights in FP32: encoder $1{,}012\text{M} \times 4 \approx 4.05$ GB, predictor $305\text{M} \times 4 \approx 1.22$ GB, 5.27 GB in all. A round runs all 400 candidates as one batch per step, so the predictor's weights are read twice per round, 20 times per call
    - Activations: about 22 reads or writes per block of a tensor as wide as the model and 4 of one as wide as the MLP, 4 bytes each. With fused attention the attention scores never reach memory
    - Encoder activations: $(22 \times 1408 + 4 \times 6144) \times 4 \times 256 \times 40 \approx 2.28$ GB. Intensity $532.6 \div (4.05 + 2.28) \approx 84$ FLOP/byte
    - Predictor activations per candidate: step 1 $(22 \times 1024 + 4 \times 4096) \times 4 \times 258 \times 24 \approx 0.964$ GB, step 2 over 516 tokens $\approx 1.928$ GB
    - Bytes per round: step 1 $1.22 + 400 \times 0.964 \approx 386.7$ GB, step 2 $1.22 + 400 \times 1.928 \approx 772.2$ GB, 1,158.9 GB in all
    - Intensity: step 1 $400 \times 163.8 \div 386.7 \approx 169$ FLOP/byte, step 2 $400 \times 340.8 \div 772.2 \approx 177$. Whole call $2{,}019.0\text{ T} \div (10 \times 1{,}158.9 + 4.05 + 2.28)\text{ GB} \approx 174$
    - FP32 peaks on the CUDA cores: RTX 4090 82.6 TFLOPS and 1,008 GB/s. Thor 8 and 273. Ridge points $82.6 \div 1{,}008 \approx 81.9$ and $8 \div 273 \approx 29.3$
    - The patch embedding is a convolution, which PyTorch lets run in TF32 by default, but at 1.1 GFLOPs it is counted at the FP32 peak with the rest
    - Roofline time per call, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for the encoder and each step of the 10 rounds, added up. Encoder: RTX 4090 $532.6 \div 82.6 \approx 6.4$ ms, Thor $532.6 \div 8 \approx 66.6$ ms. Predictor: RTX 4090 $2{,}018.5 \div 82.6 \approx 24.4$ s, Thor $2{,}018.5 \div 8 \approx 252.3$ s. Totals 24.4 and 252.4 s
    - Memory alone would take $11{,}596 \div 1{,}008 \approx 11.5$ s on the RTX 4090 and $11{,}596 \div 273 \approx 42.5$ s on Thor, both below the compute time
    - The encoder is about 0.03% of the time on both GPUs
    - The robot waits for each plan, so there is no fixed control period. One action is the change between two training frames, 0.25 s apart at 4 frames per second. Roofline time over 0.25 s: RTX 4090 98, Thor 1,010



## 3. Profiling

### 3.1 Setup

- **Inputs:** a random camera image at 256 × 256, a zero robot state of 7 numbers, and the embedding of a random goal image, which is encoded once per goal, outside the timing. The image starts on the CPU.
- **One call:** the ViT-g encoder on the current image, then 10 CEM rounds, each sampling 400 candidates of 2 actions and rolling them out 2 steps through the predictor, over 400 × 258 tokens and then 400 × 516, with the pose update on the CPU after each step. A call ends with the plan on the CPU, and its first action is the one the robot runs.
- **Timing:** batch 1, 1 warmup call, then the median of 5, without CUDA graphs or compile. It runs in FP32 as released, with TF32 off for matrix multiplies, so the linear layers and attention run on the CUDA cores. The peak memory is 18.6 GiB on both.

### 3.2 Time per call

One planning call's measured time on each GPU, split into the encoder, the predictor's first and second step over the 10 rounds, and the pose update with the rest of the call:

<figure markdown="span">
  ![V-JEPA 2-AC measured time per planning call, one horizontal bar per GPU, split into ViT-g encoder, predictor step 1, predictor step 2, and pose update and other. RTX 4090: 72.7 s, of which 0.11 s ViT-g encoder, 23.26 s predictor step 1, 48.30 s predictor step 2 and 1.04 s pose update and other. Thor: 486.6 s, of which 0.14, 159.33, 326.09 and 1.08 s](../assets/v-jepa-2-ac/ideal-vs-measured.svg){ width="100%" }
</figure>

On both GPUs **the predictor takes almost the whole call**, and its second step takes longer than its first, because it runs over the whole sequence again without a cache. The encoder runs once and is too short to see. Thor falls far behind, since its FP32 peak on the CUDA cores is far below the RTX 4090's.

### 3.3 Utilization over time

One planning call on Thor, recorded under PyTorch's profiler. Each bar is a kernel, as wide as its run time and as tall as its estimated share of peak FLOP/s or DRAM bandwidth, and the numbers are averages over the whole call.

<figure markdown="span">
  ![One V-JEPA 2-AC planning call on Thor, drawn as bars as long as each kernel ran, colored by part, in one strip of each kernel's share of peak FP32 FLOP/s and one of its share of peak DRAM bandwidth. The encoder is too short to see, then 10 rounds alternate predictor step 1 and predictor step 2. 484.9 s under the profiler, 120,144 kernels, peak FLOP/s 46% in the encoder and 52% in both predictor steps, 52% on average, and peak DRAM bandwidth 22%, 16% and 16%, 16% on average, with almost no gaps](../assets/v-jepa-2-ac/timeline.svg){ width="100%" }
</figure>

Thor is compute-bound through the whole call, with the predictor using far more of its FP32 FLOP/s than of its bandwidth, as section 2.2 predicts, and almost no time without a kernel running. **The CUDA cores set the pace**, and every round looks the same. The RTX 4090 runs further from its own peak FLOP/s and uses a larger share of its bandwidth.

### 3.4 Before the action

A planning call returns one action, and only that one runs before the next plan, so the robot waits for every call. One action is the change between two of the frames the model was trained on, 0.25 s apart. The real-time ratio is the time a call takes divided by those 0.25 s. Below 1, the next plan would be ready before the current action ends.

<figure markdown="span">
  ![Time per planning call on each GPU, stacked by part, against a dashed line at 0.25 s, the time one action spans, which sits at the left edge of both bars. RTX 4090: 72.7 s, real-time ratio 291. Thor: 486.6 s, ratio 1,947](../assets/v-jepa-2-ac/before-the-action.svg){ width="100%" }
</figure>

On both GPUs a call takes far longer than the action it returns, so the robot stands still through every plan, for minutes on Thor. Nearly all of the wait is the predictor scoring candidates, so **the search sets the wait**, not the encoder that reads the camera.
