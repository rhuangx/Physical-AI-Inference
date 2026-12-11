---
title: "Cosmos 3 Edge"
---

# Cosmos 3 Edge { .note-title }

## Foreword

[Cosmos 3](https://arxiv.org/pdf/2606.02800) is NVIDIA's family of world models that read and write text, video, audio and actions. Its smallest size, Edge, has 4B parameters and is made to run on a Jetson Thor. This note uses its robot policy, the [checkpoint](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID) Cosmos3-Edge-Policy-DROID, post-trained on [DROID](https://arxiv.org/pdf/2403.12945), a single-arm robot dataset. Like Cosmos Policy, it denoises future video and actions together. Its roofline puts one call at 0.34 s on the A100 and about 0.65 s on the RTX 4090 and Thor, well inside the 2.13 s the chunk lasts, and the generator's 8 passes take almost all of that time. This note covers how one call runs, what changed from Cosmos Policy and what a call should cost on the A100, RTX 4090 and Thor.



## 1. Background

### 1.1 One step

Every call, Cosmos 3 Edge reads three cameras put together in one 540 × 640 frame, the instruction and the robot's joints and gripper, and outputs 32 actions, 2.13 s of motion at 15 Hz. Three stages do the work: the video VAE encodes the camera frame, the reasoner tower reads the instruction, and the generator tower denoises 8 future latent frames and the 32 actions together in 4 steps.

<figure markdown="span">
  ![Cosmos 3 Edge, 4B parameters. The reasoner tower reads the instruction, the Wan2.2 video VAE encodes one camera frame, and a linear layer turns the robot's joints and gripper into the first action row. The generator tower denoises video and actions together in 4 steps of 2 passes each, 8 latent frames of noisy video and 2.13 s of noisy actions. It outputs 32 actions at 15 Hz and a future video that is not decoded to act](../assets/cosmos-3-edge/cosmos-3-edge.svg){ width="100%" }
</figure>

### 1.2 What it sees

The robot has three cameras, and Cosmos 3 Edge puts them together in one frame, with the wrist view on top and the two exterior views below. The frame is padded to the 480p size closest to its shape. The VAE of [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) shrinks it 16× in space, and each 2 × 2 patch of latents becomes one token. Only the camera frame is encoded. The next 32 frames at 15 frames per second start as noise, so **most of the generator's tokens are future video**.

Each action is one token of 8 numbers, the 7 joints and the gripper, padded to 64. The instruction is wrapped in JSON with the camera layout, the duration, the frame rate and the frame size before the reasoner reads it.

<figure markdown="span">
  ![Three camera images, a wrist view of 360 × 640 and a left and a right exterior view of 180 × 320, go into one frame of 540 × 640, with the wrist view on top and the two exterior views below, padded to 544 × 736. The video VAE makes it 16× smaller, one latent frame of 34 × 46 × 48, and 2 × 2 patches of 192 numbers give 17 × 23 = 391 tokens per latent frame. One pass reads 156 text tokens in the reasoner and 3,552 tokens in the generator: 391 for the camera frame, 8 × 391 for the future frames that start as noise, 1 state token and 32 action tokens. 156 + 9 × 391 + 1 + 32 = 3,708 tokens](../assets/cosmos-3-edge/frame.svg){ width="100%" }
</figure>

### 1.3 Two towers

Every layer has two sets of weights, 1.41B parameters per tower. Text goes through the reasoner's, video and actions through the generator's, and the two meet in one attention. Because text attends only to earlier text, its keys and values are the same at every step. The released code keeps them after the first pass, so the reasoner runs twice per call, once for the instruction and once for the empty prompt, while the generator runs in every pass. The noise level is added once, as an embedding on every noisy token before the first layer, so there are no adaptive norms. The checkpoint also holds a vision encoder of 0.49B and an output head over 131,072 words, which Cosmos 3 uses when it answers in text and which never run when acting.

<figure markdown="span">
  ![One layer of the transformer, repeated 28 times. It has two rows. The reasoner tower takes 156 text tokens and the generator tower 3,552 video and action tokens. Each row has its own RMSNorm, Q, K and V projections with 16 query heads and 8 key and value heads, an output projection to 2048, a residual add, a second RMSNorm, an MLP of 2048 to 9216 to 2048 with ReLU squared and a second residual add. The two rows share one joint attention with heads of 128. Text attends only to earlier text, video and actions attend to all the text and to each other. The reasoner's keys and values are cached, and the generator outputs the velocity of its 3,552 tokens](../assets/cosmos-3-edge/layer.svg){ width="100%" }
</figure>

### 1.4 Denoising

The [policy server](https://github.com/NVIDIA/cosmos-framework/blob/main/cosmos_framework/scripts/action_policy_server_robolab.py) runs the UniPC sampler for 4 steps with a shift of 5. Each step runs the generator once with the instruction and once with an empty prompt, and guidance with a scale of 3 mixes the two for video and actions alike, so a call makes 8 passes. The video stays in latent form, because the server returns only the actions unless asked for the video.

<figure markdown="span">
  ![One call. The VAE encodes 1 camera frame. Then 4 sampler steps follow at noise levels 999, 937, 833 and 624, and each runs 2 passes, one with the instruction and one with an empty prompt, 8 passes in all. The result is 32 actions, 2.13 s at 15 Hz. The two passes are mixed as u + 3 × (c − u), for video and actions](../assets/cosmos-3-edge/denoising.svg){ width="100%" }
</figure>

### 1.5 From Cosmos Policy

Both models denoise video and actions with one transformer, but the work moves. Cosmos Policy encodes and decodes dozens of images every step, while Edge encodes one frame and decodes nothing, so the VAE work almost disappears. The transformer work grows instead, because each pass reads twice the tokens and guidance doubles the passes.

| | Cosmos Policy | Cosmos 3 Edge |
|---|---|---|
| Backbone | Cosmos-Predict2, a video model | Cosmos 3, two towers for text, video and actions |
| Instruction | T5-XXL, encoded ahead of time | the reasoner tower, every call |
| Cameras | 2 at 224 × 224 | 3 in one 540 × 640 frame |
| Video VAE | Wan2.1, 8× smaller, 16 channels | Wan2.2, 16× smaller, 48 channels |
| Actions | written into a latent frame | one token each |
| Tokens per pass | 1,764 | 3,552, and 156 of text |
| Passes per call | 5 | 8, 4 steps with guidance |
| VAE per call | encode 33 images, decode 33 | encode 1 frame |
| Chunk | 16 actions at 20 Hz | 32 actions at 15 Hz |

### 1.6 On Thor

NVIDIA reports the time per chunk in PyTorch on four Jetson Thor modules, with 4 steps, guidance 3.0 and one request at a time, in the [model card](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID). The real-time ratio is the time per chunk over the 2.13 s the chunk lasts, so below 1 the next chunk can be ready before the current one ends. **Only the AGX Thor keeps up at 15 Hz.** It is the T5000, the Thor this note uses.

| Jetson Thor module | Memory | Time per chunk | Real-time ratio |
|---|---|---|---|
| AGX Thor T5000 | 128 GB | 1.53 s | 0.72 |
| T4000 | 64 GB | 2.21 s | 1.04 |
| T3000, emulated | 32 GB | 2.63 s | 1.23 |
| T2000 | 16 GB | 5.20 s | 2.44 |



## 2. Theoretical cost

### 2.1 FLOPs

The released server on one GPU, with its defaults of 4 steps and guidance 3.0:

| Stage | FLOPs per call |
|---|---|
| Video VAE encode, 1 frame | 1.9 T |
| Reasoner tower, instruction and empty prompt | 0.5 T |
| Generator tower, 8 passes | 103.9 T |
| Total per call | 106.2 T |
| Per action | 3.3 T |

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and only the convolutions in the VAE
    - One tower, per layer and token: attention projections $2 \times 2048^2 + 2 \times 2048 \times 1024 \approx 12.6$M, MLP $2 \times 2048 \times 9216 \approx 37.7$M, 50.3M multiply-adds in all
    - One generator pass over 3,552 tokens and 28 layers: linear layers $2 \times 50.3\text{M} \times 3552 \times 28 \approx 10.01$ TFLOPs, attention $4 \times 3552 \times K \times 2048 \times 28$ for $K$ keys, the patch and action projections 0.01
    - Keys: with the instruction $K = 3552 + 156 = 3708$, attention 3.02 TFLOPs and a pass 13.04. With the empty prompt $K = 3552 + 17 = 3569$, attention 2.91 and a pass 12.92
    - Eight passes, 4 of each: $4 \times (13.04 + 12.92) \approx 103.9$ TFLOPs
    - Reasoner tower, once per prompt of $T$ tokens: $2 \times 50.3\text{M} \times T \times 28$ plus causal attention $2 \times T^2 \times 2048 \times 28$, 0.44 TFLOPs for $T = 156$ and 0.05 for $T = 17$
    - VAE encode of one 544 × 736 frame, counting all 27 taps of each 3D kernel, as the causal convolutions run them on zero padding. By level: 272 × 368 with 160 channels 564 GFLOPs with the first convolution, 136 × 184 with 320 channels 498, 68 × 92 with 640 channels 498, 34 × 46 with 640 channels 150, and the middle blocks, attention and output 155. That is 1,866 in all
    - Total: $1.87 + 0.49 + 103.9 \approx 106.2$ TFLOPs. Per action, divided by 32
    - Parameters from the checkpoint: reasoner and generator layers 1.41B each, input embedding and output head 0.27B each, the other transformer weights 0.01B, vision encoder and its projector 0.49B, VAE 0.70B, of which the encoder is 0.15B. That is 4.56B in all

### 2.2 Bytes and intensity

The released server runs in BF16. Its weights are 9.1 GB, so it fits all three GPUs. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does. Thor's ridge point is above every part, so its bandwidth sets the pace.

| | AI | A100 (153) | RTX 4090 (164) | Thor (945) |
|---|---|---|---|---|
| Video VAE encode | 671 | compute-bound | compute-bound | memory-bound |
| Reasoner tower | 75 | memory-bound | memory-bound | memory-bound |
| Generator pass | 616 | compute-bound | compute-bound | memory-bound |
| **Whole call** | **595** | **compute-bound** | **compute-bound** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Generator weights in BF16: $1.41\text{B} \times 2 \approx 2.82$ GB, read once per pass
    - Generator activations, counted as unfused PyTorch moves them: about 27 reads or writes of $3552 \times 2048$ (14.5 MB) and 4 of $3552 \times 9216$ (65.5 MB) per layer, 655 MB, and 18.33 GB over 28 layers. The cached text keys and values add 0.02 GB
    - One pass: $2.82 + 18.33 + 0.02 \approx 21.17$ GB, and $13.04 \div 21.17 \approx 616$ FLOP/byte
    - Reasoner tower: its weights, 2.82 GB, read once per prompt, and the activations of 173 text tokens, 6.55 GB for both prompts, and $0.49 \div 6.55 \approx 75$ FLOP/byte
    - VAE: about 19 reads or writes of a residual block's activations per block, counting the padded copy each causal convolution makes. An activation of 160 channels at 272 × 368 is 32 MB. With the encoder's weights, 0.30 GB, that is 2.78 GB, and $1{,}866 \div 2.78 \approx 671$ FLOP/byte
    - Whole call: $4 \times (21.17 + 21.15) + 6.55 + 2.78 \approx 178.6$ GB, and $106.2 \div 178.6 \approx 595$ FLOP/byte
    - BF16 peaks: A100 312 TFLOPS and 2,039 GB/s, RTX 4090 165.2 and 1,008, Thor 258 and 273. Ridge points 153, 164 and 945
    - Roofline time per call, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for the VAE, the reasoner and each pass, added up: A100 $6.0 + 3.2 + 332.9 \approx 342$ ms, RTX 4090 $11.3 + 6.5 + 628.6 \approx 646$ ms, Thor $10.2 + 24.0 + 620.1 \approx 654$ ms
    - A chunk of 32 actions at 15 Hz lasts 2.13 s. Roofline time over chunk time: A100 0.16, RTX 4090 0.30, Thor 0.31
