---
title: "Cosmos 3 Edge"
---

# Cosmos 3 Edge { .note-title }

## Foreword

[Cosmos 3](https://arxiv.org/pdf/2606.02800) is NVIDIA's family of world models that read and write text, video, audio and actions. Its smallest size, Edge, has 4B parameters and is made to run on a Jetson Thor. This note uses its robot policy, the [checkpoint](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID) Cosmos3-Edge-Policy-DROID, post-trained on [DROID](https://arxiv.org/pdf/2403.12945), a single-arm robot dataset. Like Cosmos Policy, it denoises future video and actions together. On Thor, one call takes 1.07 s and on the RTX 4090 0.80 s, well inside the 2.13 s its 32 actions last, and the generator's 8 passes take most of that time. This note covers how one call runs, what changed from Cosmos Policy, what a call should cost, and how fast it runs on the RTX 4090 and Thor.



## 1. Background

### 1.1 One step

Every call, Cosmos 3 Edge reads three cameras put together in one 540 × 640 frame, the instruction and the robot's joints and gripper, and outputs 32 actions, 2.13 s of motion at 15 Hz. Three stages do the work: the video VAE encodes the camera frame, the reasoner tower reads the instruction, and the generator tower denoises 8 future latent frames and the 32 actions together in 4 steps.

<figure markdown="span">
  ![Cosmos 3 Edge, 4B parameters. The reasoner tower reads the instruction, the Wan2.2 video VAE encodes one camera frame, and a linear layer turns the robot's joints and gripper into the first action row. The generator tower denoises video and actions together in 4 steps of 2 passes each, 8 latent frames of noisy video and 2.13 s of noisy actions. It outputs 32 actions at 15 Hz and a future video that is not decoded to act](../assets/cosmos-3-edge/cosmos-3-edge.svg){ width="100%" }
</figure>

### 1.2 What it sees

The robot has three cameras, and Cosmos 3 Edge puts them together in one frame, with the wrist view on top and the two exterior views below. The frame is padded to the 480p size closest to its shape. The VAE of [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) shrinks it 16× in space, and each 2 × 2 patch of latents becomes one token. Only the camera frame is encoded. The next 32 frames at 15 frames per second start as noise, so **most of the generator's tokens are future video**.

Each action is one token of 8 numbers, the 7 joints and the gripper, padded to 64. The instruction is followed by a description of the camera layout, the duration, the frame rate and the frame size before the reasoner reads it.

<figure markdown="span">
  ![Three camera images, a wrist view of 360 × 640 and a left and a right exterior view of 180 × 320, go into one frame of 540 × 640, with the wrist view on top and the two exterior views below, padded to 544 × 736. The video VAE makes it 16× smaller, one latent frame of 34 × 46 × 48, and 2 × 2 patches of 192 numbers give 17 × 23 = 391 tokens per latent frame. One pass reads 105 text tokens in the reasoner and 3,552 tokens in the generator: 391 for the camera frame, 8 × 391 for the future frames that start as noise, 1 state token and 32 action tokens. 105 + 9 × 391 + 1 + 32 = 3,657 tokens](../assets/cosmos-3-edge/frame.svg){ width="100%" }
</figure>

### 1.3 Two towers

Every layer has two sets of weights, 1.41B parameters per tower. Text goes through the reasoner's, video and actions through the generator's, and the two meet in one attention. Because text attends only to earlier text, its keys and values are the same at every step. The released code keeps them after the first pass, so the reasoner runs twice per call, once for the instruction and once for the empty prompt, while the generator runs in every pass. The noise level is added once, as an embedding on every noisy token before the first layer, so there are no adaptive norms. The checkpoint also holds a vision encoder of 0.49B and an output head over 131,072 words, which Cosmos 3 uses when it answers in text and which never run when acting.

<figure markdown="span">
  ![One layer of the transformer, repeated 28 times. It has two rows. The reasoner tower takes 105 text tokens and the generator tower 3,552 video and action tokens. Each row has its own RMSNorm, Q, K and V projections with 16 query heads and 8 key and value heads, an output projection to 2048, a residual add, a second RMSNorm, an MLP of 2048 to 9216 to 2048 with ReLU squared and a second residual add. The two rows share one joint attention with heads of 128. Text attends only to earlier text, video and actions attend to all the text and to each other. The reasoner's keys and values are cached, and the generator outputs the velocity of its 3,552 tokens](../assets/cosmos-3-edge/layer.svg){ width="100%" }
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
| Tokens per pass | 1,764 | 3,552, and 105 of text |
| Passes per call | 5 | 8, 4 steps with guidance |
| VAE per call | encode 33 images, decode 33 | encode 1 frame |
| Chunk | 16 actions at 20 Hz | 32 actions at 15 Hz |



## 2. Theoretical cost

### 2.1 FLOPs

The released server on one GPU, with its defaults of 4 steps and guidance 3.0:

| Stage | FLOPs per call |
|---|---|
| Video VAE encode, 1 frame | 1.9 T |
| Reasoner tower, instruction and empty prompt | 0.3 T |
| Generator tower, 8 passes | 103.7 T |
| Total per call | 105.9 T |
| Per action | 3.3 T |

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and only the convolutions in the VAE
    - One tower, per layer and token: attention projections $2 \times 2048^2 + 2 \times 2048 \times 1024 \approx 12.6$M, MLP $2 \times 2048 \times 9216 \approx 37.7$M, 50.3M multiply-adds in all
    - One generator pass over 3,552 tokens and 28 layers: linear layers $2 \times 50.3\text{M} \times 3552 \times 28 \approx 10.01$ TFLOPs, attention $4 \times 3552 \times K \times 2048 \times 28$ for $K$ keys, the patch and action projections 0.01
    - Keys: with the instruction $K = 3552 + 105 = 3657$, attention 2.98 TFLOPs and a pass 12.99. With the empty prompt $K = 3552 + 17 = 3569$, attention 2.91 and a pass 12.92
    - Eight passes, 4 of each: $4 \times (12.99 + 12.92) \approx 103.7$ TFLOPs
    - Reasoner tower, once per prompt of $T$ tokens: $2 \times 50.3\text{M} \times T \times 28$ plus causal attention $2 \times T^2 \times 2048 \times 28$, 0.30 TFLOPs for $T = 105$ and 0.05 for $T = 17$
    - VAE encode of one 544 × 736 frame, counting all 27 taps of each 3D kernel, as the causal convolutions run them on zero padding. By level: 272 × 368 with 160 channels 564 GFLOPs with the first convolution, 136 × 184 with 320 channels 498, 68 × 92 with 640 channels 498, 34 × 46 with 640 channels 150, and the middle blocks, attention and output 155. That is 1,866 in all
    - Total: $1.87 + 0.35 + 103.7 \approx 105.9$ TFLOPs. Per action, divided by 32
    - Parameters from the checkpoint: reasoner and generator layers 1.41B each, input embedding and output head 0.27B each, the other transformer weights 0.01B, vision encoder and its projector 0.49B, VAE 0.70B, of which the encoder is 0.15B. That is 4.56B in all

### 2.2 Bytes and intensity

The released server runs in BF16. The weights it loads are 8.1 GB, so it fits both GPUs. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does. Thor's ridge point is above every part, so its bandwidth sets the pace.

| | AI | RTX 4090 (164) | Thor (945) |
|---|---|---|---|
| Video VAE encode | 671 | compute-bound | memory-bound |
| Reasoner tower | 55 | memory-bound | memory-bound |
| Generator pass | 614 | compute-bound | memory-bound |
| **Whole call** | **594** | **compute-bound** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Generator weights in BF16: $1.41\text{B} \times 2 \approx 2.82$ GB, read once per pass
    - Generator activations, counted as unfused PyTorch moves them: about 27 reads or writes of $3552 \times 2048$ (14.5 MB) and 4 of $3552 \times 9216$ (65.5 MB) per layer, 655 MB, and 18.33 GB over 28 layers. The cached text keys and values add 0.01 GB
    - One pass: $2.82 + 18.33 + 0.01 \approx 21.16$ GB, and $12.99 \div 21.16 \approx 614$ FLOP/byte
    - Reasoner tower: its weights, 2.82 GB, read once per prompt, and the activations of 122 text tokens, 6.28 GB for both prompts, and $0.35 \div 6.28 \approx 55$ FLOP/byte
    - VAE: about 19 reads or writes of a residual block's activations per block, counting the padded copy each causal convolution makes. An activation of 160 channels at 272 × 368 is 32 MB. With the encoder's weights, 0.30 GB, that is 2.78 GB, and $1{,}866 \div 2.78 \approx 671$ FLOP/byte
    - Whole call: $4 \times (21.16 + 21.15) + 6.28 + 2.78 \approx 178.3$ GB, and $105.9 \div 178.3 \approx 594$ FLOP/byte
    - BF16 peaks: RTX 4090 165.2 TFLOPS and 1,008 GB/s, Thor 258 and 273. Ridge points 164 and 945
    - Roofline time per call, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for the VAE, the reasoner and each pass, added up: RTX 4090 $11.3 + 6.2 + 627.4 \approx 645$ ms, Thor $10.2 + 23.0 + 619.9 \approx 653$ ms
    - A chunk of 32 actions at 15 Hz lasts 2.13 s. Roofline time over chunk time: RTX 4090 0.30, Thor 0.31



## 3. Profiling

### 3.1 Setup

- **Inputs:** what a DROID client sends the released RoboLab policy server, a random wrist image of 360 × 640 and two random exterior images of 180 × 320, joint and gripper positions of zeros, and the instruction "pick up the cup and put it in the bowl". The server puts the three images together in one 540 × 640 frame.
- **One call:** the server's call from the observation to the 32 × 8 actions on the CPU, with its defaults: the VAE encode of the frame, 4 UniPC steps at guidance 3, so 8 transformer passes, and the video left undecoded. The reasoner fills its text cache inside the first pass with each prompt, so its time is estimated as the extra time of those two passes over the later ones. The released code picks the attention backend per GPU, cuDNN on Thor and FlashAttention-2 on the RTX 4090.
- **Timing:** batch 1, 5 warmup calls, then the median of 50, in BF16 with the transformer compiled by torch.compile as released, without CUDA graphs, and a fresh seed per call. The peak memory is 8.13 GiB on Thor and 8.23 GiB on the RTX 4090.

### 3.2 Time per call

One call's measured time on each GPU, split into the VAE encode, the reasoner, the generator's 8 passes and the rest of the call:

<figure markdown="span">
  ![Cosmos 3 Edge measured time per call, one horizontal bar per GPU, split into VAE encode, reasoner, generator and other. RTX 4090: 804 ms, of which 21.4 ms VAE encode, 12.8 ms reasoner, 628.8 ms generator and 140.7 ms other. Thor: 1069 ms, of which 50.2, 32.6, 947.1 and 39.0 ms](../assets/cosmos-3-edge/ideal-vs-measured.svg){ width="100%" }
</figure>

On both GPUs **the generator's passes take most of the call**, since each runs the generator tower over every video and action token, and guidance doubles the passes. The VAE encodes a single frame and the reasoner reads a short prompt twice, so both are small. The rest of the call takes longer on the RTX 4090 than on Thor, although its GPU is the faster one.

### 3.3 Utilization over time

One call on Thor, recorded under PyTorch's profiler. Each bar is a kernel, as wide as its run time and as tall as its estimated share of peak FLOP/s or DRAM bandwidth, hatched kernels have no estimate, and the numbers are averages over each section and the whole call.

<figure markdown="span">
  ![One Cosmos 3 Edge call on Thor, drawn as bars as long as each kernel ran, colored by part, in one strip of each kernel's share of peak FLOP/s and one of its share of peak DRAM bandwidth, with kernels that have no estimate hatched. The VAE encode comes first, then passes 1 and 2, in which the reasoner also runs, then the 6 other generator passes. 1103.2 ms under the profiler, peak FLOP/s 35% in the VAE encode, 57% in passes 1 and 2 and 51% in the generator passes, 44% on average, and peak DRAM bandwidth 54%, 64% and 60%, 52% on average](../assets/cosmos-3-edge/timeline.svg){ width="100%" }
</figure>

Thor uses more of its bandwidth than of its FLOP/s in every part, as section 2.2 predicts, though the generator's large matrices keep both shares high. The reasoner runs inside the first pass with each prompt, so **the first two passes run longest**, each reading the reasoner's weights as well as the generator's. The RTX 4090 is the other way round, with its generator's kernels far closer to peak FLOP/s than to peak bandwidth.

### 3.4 Before the action

Everything above has to finish before the robot gets its 32 actions, which last 2.13 s at 15 Hz. The real-time ratio is the time a call takes divided by those 2.13 s. Below 1, the next call could be ready before the current chunk ends, if it were computed while the robot moves.

<figure markdown="span">
  ![Time per call on each GPU, stacked by VAE encode, reasoner, generator and other, against a dashed line at 2133 ms, the time 32 actions last at 15 Hz. RTX 4090: 804 ms, ratio 0.38. Thor: 1069 ms, ratio 0.50](../assets/cosmos-3-edge/before-the-action.svg){ width="100%" }
</figure>

**Both GPUs keep up.** A call on either finishes well before the robot runs out of actions, Thor included, although it is the slower of the two. The generator's passes take most of each call on both, so the number of steps and the guidance set how much of the chunk is left over.
