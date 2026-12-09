---
title: "Cosmos Policy"
---

# Cosmos Policy { .note-title }

## Foreword

[Cosmos Policy](https://arxiv.org/pdf/2601.16163) turns [Cosmos-Predict2-2B](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World), a video generation model, into a robot policy without changing its architecture. The robot's state, the actions and a value become extra frames of a video, and the model denoises them together with the future camera images. This note uses the checkpoint fine-tuned on LIBERO, which scores 98.5% without any search. It covers how one step runs, what it should cost, and how fast it runs on the A100, RTX 4090 and Thor.



## 1. Background

### 1.1 One step

Every step, Cosmos Policy reads a workspace and a wrist camera at 224 × 224, the instruction and the robot's state, and outputs a chunk of 16 actions, a prediction of the future and its value. Three stages do the work: a video VAE on the images, a diffusion transformer that denoises the whole latent video 5 times, and the VAE again to decode the future images.

<figure markdown="span">
  ![Cosmos Policy, 2B parameters. T5-XXL encodes the instruction, a video VAE encodes the camera images, and the robot state is rescaled to a latent frame. Cosmos-Predict2 takes 5 denoising steps on LIBERO over the actions, the future state and its value, which are all frames of one latent video. It outputs the future state and value, and a chunk of 16 actions on LIBERO](../assets/history-of-wams/cosmos-policy.svg){ width="100%" }
</figure>

### 1.2 The latent video

<figure markdown="span">
  ![Nine columns, the first four given and the last five predicted: blank, state, wrist, workspace, actions, future state, future wrist, future workspace and value. The video is 1 + 8 × 4 = 33 images of 224 × 224: one blank image, then four copies of each camera image and four blank images for each of the others. The video VAE turns them into latent frames of 28 × 28 × 16. The robot state's 9 numbers are written into its frame, and the five predicted frames start as noise. After the diffusion transformer denoises them, 16 actions of 7 numbers, the future state's 9 numbers, two future images and the value's 1 number are read out of the five predicted frames](../assets/cosmos-policy/latent-video.svg){ width="100%" }
</figure>

- **33 images make 9 frames.** The VAE encodes the first image on its own, then every 4 images as 1 latent frame, so 9 frames take 1 + 8 × 4 = 33 images. Each camera image is copied 4 times to fill its group.
- **Blank images hold the places of the numbers.** The state, actions and value are not images, so they go in as blank ones. After the VAE, the state's 9 numbers are copied until they fill its 28 × 28 × 16 frame.
- **The 5 predicted frames start as noise.** When acting, the future slots hold copies of the current images, and all 5 predicted frames are replaced with noise. The transformer reads 196 tokens per frame, 1,764 in all, and the actions, the future and the value are read back out.

### 1.3 Video VAE

<figure markdown="span">
  ![The encoder, 54M parameters with 2 residual blocks per level, takes 33 images of 224 × 224 × 3 through four levels: 224 × 224 with 96 channels over 33 frames, 112 × 112 with 192 channels over 33 frames, 56 × 56 with 384 channels over 17 frames and 28 × 28 with 384 channels over 9 frames. Between levels a 3 × 3 convolution with stride 2 halves the height and width, and on the last two steps a 3 × 1 × 1 convolution in time with stride 2 halves the frames. An attention block within each frame and a latent head, a 3 × 3 × 3 convolution from 384 to 32 channels, give 9 latent frames of 28 × 28 × 16, the 16-channel mean used at inference. The decoder, 73M parameters with 3 residual blocks per level, starts with a 3 × 3 × 3 convolution from 16 to 384 channels and an attention block, then grows the frames back level by level with a 2× nearest upsample and a 3 × 3 convolution, and on the first two steps a 3 × 1 × 1 convolution in time that doubles the frames, ending at 33 frames of 224 × 224 × 3](../assets/cosmos-policy/vae.svg){ width="100%" }
</figure>

- **[Wan2.1](https://arxiv.org/pdf/2503.20314)'s VAE,** loaded from Cosmos-Predict2. It is almost all convolutions, 127M parameters, and works at full resolution in its first level.
- **Each frame sees only itself and earlier frames,** and the first is encoded on its own. Cosmos Policy keeps that first slot blank, so every camera image, now and in the future, is encoded the same way, in a group of 4.
- **The decoder turns all 9 frames back into 33 images,** so the released code can show the future. Acting needs none of them.

### 1.4 Diffusion transformer

<figure markdown="span">
  ![One block of the diffusion transformer, repeated 28 times over 1,764 tokens of width 2048. It has three parts, each after an adaptive norm and with a residual add: self-attention with 16 heads of 128, cross-attention that reads the instruction as 512 text tokens of width 1024, and an MLP of 2048 to 8192 to 2048. The noise level sets all three adaptive norms](../assets/cosmos-policy/transformer.svg){ width="100%" }
</figure>

| | Diffusion transformer |
|---|---|
| Blocks | 28 |
| Width | 2048 |
| Attention | 16 heads of 128 |
| MLP | 8192 |
| Tokens | 1,764, and 512 for the instruction |
| Parameters | 1.96B |
| Runs per step | 5 |

- **Every token sees every other,** so the actions are denoised while reading the camera images, the future and the value.
- **The noise level sets every norm,** as a scale, shift and gate.
- **There is no action head.** The same weights denoise images, state, actions and value. The instruction is encoded by T5-XXL ahead of time, and the [checkpoint](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B/tree/main) ships those encodings, so T5 never runs in a step.

### 1.5 Denoising

<figure markdown="span">
  ![Nine latent frames, the last 5 starting as noise, go into a loop of 4 solver steps followed by 1 clean pass, 5 passes in all. Each pass runs the diffusion transformer, 28 blocks over 1,764 tokens, and each solver step lowers the noise from 80 toward 4. The first 4 frames stay as they are. The denoised frames split three ways: the action frame becomes 16 actions of 7 numbers, the future images go to a VAE decode that acting does not need, and the future state and value are not needed to act either](../assets/cosmos-policy/denoising.svg){ width="100%" }
</figure>

- **Five steps take five passes.** The [solver](https://github.com/NVlabs/cosmos-policy/blob/main/cosmos_policy/modules/cosmos_sampler.py) takes 4 steps, one pass of the transformer each, and a fifth pass at the lowest noise level returns the clean result.
- **One pass per call.** The LIBERO checkpoint always reads the instruction, so guidance needs no second pass without it.
- **Only the actions are used to act.** The future images are still decoded and the value still computed.

### 1.6 Planning

<figure markdown="span">
  ![Best-of-N planning. From the current image, the policy samples N action chunks. For each chunk, the planning model predicts 3 futures, and the value of each future is predicted 5 times. Each chunk gets a score, and the chunk with the best score runs](../assets/cosmos-policy/planning.svg){ width="100%" }
</figure>

- **Best of N.** The paper samples N action chunks, predicts each one's future and its value, and runs the best.
- **A second checkpoint plans.** It is fine-tuned on the policy's own rollouts and predicts 3 futures per chunk and 5 values per future.
- **Planning is slow.** The paper's speeds: 0.61 s per chunk on one H100 without planning, and 4.9 s with N = 8 on 8 H100s, one chunk each.



## 2. Theoretical cost

### 2.1 FLOPs

The released code encodes 33 images, runs the diffusion transformer 5 times and decodes 33 images:

| Stage | FLOPs per step |
|---|---|
| VAE encode, 33 images | 8.4 T |
| Diffusion transformer, 5 passes | 34.2 T |
| VAE decode, 33 images | 14.1 T |
| Total per step | 56.7 T |
| Per action | 3.5 T |

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and only the convolutions in the VAE
    - Diffusion transformer, per block and token: self-attention $4 \times 2048^2 \approx 16.8$M, the query and output of cross-attention $2 \times 2048^2 \approx 8.4$M, MLP $2 \times 2048 \times 8192 \approx 33.6$M, 58.7M multiply-adds in all
    - One pass over 1,764 tokens and 28 blocks: linear layers $2 \times 58.7\text{M} \times 1764 \times 28 \approx 5{,}801$ GFLOPs, keys and values of the 512 text tokens $2 \times 512 \times 2 \times 1024 \times 2048 \times 28 \approx 120$, self-attention $4 \times 1764^2 \times 2048 \times 28 \approx 714$, cross-attention $4 \times 1764 \times 512 \times 2048 \times 28 \approx 207$. That is 6,842 GFLOPs per pass and $5 \times 6{,}842 \approx 34{,}210$ in all
    - VAE encode, by level: 224 × 224 over 33 frames 3,391 GFLOPs with the first convolution, 112 × 112 over 33 frames 2,980, 56 × 56 over 17 frames 1,535, 28 × 28 over 9 frames 225, the attention and blocks after it 242 and the output 5. That is 8,377 in all
    - VAE decode, by level: the input, attention and blocks around it 244 GFLOPs, 28 × 28 over 9 frames 420, 56 × 56 over 17 frames 2,986, 112 × 112 over 33 frames 5,494, 224 × 224 over 33 frames 4,970. That is 14,114 in all
    - Total: $8{,}377 + 34{,}210 + 14{,}114 \approx 56{,}701$ GFLOPs. Per action, divided by 16
    - Parameters from the same shapes: transformer 1,956M, of which the MLPs are 940M, self-attention 470M, cross-attention 352M and the adaptive norms 176M. VAE encoder 54M and decoder 73M

### 2.2 Bytes and intensity

The released policy runs in BF16. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does. Each of the transformer's weights is used by 1,764 tokens per pass, so the step is compute-bound on the A100 and RTX 4090.

| | AI | A100 (153) | RTX 4090 (164) | Thor (945) |
|---|---|---|---|---|
| VAE encode | 384 | compute-bound | compute-bound | memory-bound |
| Diffusion transformer | 414 | compute-bound | compute-bound | memory-bound |
| VAE decode | 407 | compute-bound | compute-bound | memory-bound |
| **Whole step** | **407** | **compute-bound** | **compute-bound** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Transformer weights in BF16: $1{,}956\text{M} \times 2 \approx 3.91$ GB, read once per pass
    - Transformer activations: 45 reads or writes of $1764 \times 2048$ (7.2 MB) and 4 of $1764 \times 8192$ (28.9 MB) per block, plus the text and its keys and values, 451 MB. Over 28 blocks 12.63 GB. With fused attention the attention scores never reach memory
    - One pass: $3.91 + 12.63 \approx 16.55$ GB, and five passes 82.8 GB
    - VAE: about 19 reads or writes of a residual block's activations per block, counting the padded copy each causal convolution makes. An activation of 96 channels at 224 × 224 over 33 frames is 318 MB. Encode 21.8 GB, decode 34.7 GB. The VAE's weights, 0.25 GB, are left out
    - Intensity: $8{,}377 \div 21.8 \approx 384$, $6{,}842 \div 16.55 \approx 414$, $14{,}114 \div 34.7 \approx 407$ and $56{,}701 \div 139.2 \approx 407$ FLOP/byte
    - BF16 peaks: A100 312 TFLOPS and 2,039 GB/s, RTX 4090 165.2 and 1,008, Thor 258 and 273. Ridge points 153, 164 and 945
    - Roofline time per step, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for the encode, the five passes and the decode, added up: A100 $26.8 + 109.6 + 45.2 \approx 182$ ms, RTX 4090 $50.7 + 207.1 + 85.4 \approx 343$ ms, Thor $80.0 + 303.1 + 127.0 \approx 510$ ms
    - A chunk of 16 actions at [LIBERO](https://arxiv.org/pdf/2306.03310)'s 20 Hz lasts 0.8 s. Roofline time over chunk time: A100 0.23, RTX 4090 0.43, Thor 0.64



## 3. Profiling

This section measures Cosmos Policy on the A100 and RTX 4090 in PyTorch 2.7.0. Thor is measured separately.

### 3.1 Setup

- **Model:** NVIDIA's released code with the checkpoint fine-tuned on LIBERO, in BF16 with Transformer Engine's fused attention.
- **Inputs:** a random wrist and workspace image at 224 × 224, a random robot state, and the instruction "open the middle drawer of the cabinet", whose T5 embedding comes from the checkpoint. The inputs are already on the GPU.
- **One step:** the VAE encode of 33 images, 5 passes of the diffusion transformer, the actions read out of their frame, and the VAE decode of the 33 future images. The actions match the released `get_action` exactly. The released function adds the work on the CPU before and after, 8 ms on the RTX 4090 and 27 ms on the A100.
- **Timing:** batch 1, 3 warmup steps, then the median of 30. The peak memory is 4.75 GiB on both.

The step runs without CUDA graphs, because the VAE and the sampler read values back to the CPU between kernels. That costs little on the RTX 4090 and more on the A100, whose CPU is slower per core.

### 3.2 Roofline vs measured

One step's roofline time from section 2.2, against its measured time, split into the VAE encode, the 5 transformer passes and the VAE decode:

<figure markdown="span">
  ![Cosmos Policy time per step, with the roofline next to the measured time per GPU. The measured bars are split into VAE encode, diffusion transformer, VAE decode and other. A100: roofline 182 ms, measured 638 ms, of which 129.8 ms VAE encode, 297.5 ms diffusion transformer, 197.0 ms VAE decode and 13.4 ms other. RTX 4090: roofline 343 ms, measured 599 ms, of which 113.9, 273.7, 204.7 and 7.1 ms](../assets/cosmos-policy/ideal-vs-measured.svg){ width="100%" }
</figure>

- **The VAE takes more time than the transformer.** It does less of the work, but its convolutions run further from peak.
- **The transformer runs close to its roofline on the RTX 4090.** Its matrices are large enough to keep the tensor cores busy.
- **The A100 is slower than the RTX 4090,** although its roofline is twice as fast.

### 3.3 Utilization over time

One step, recorded under PyTorch's profiler. Each bar is a kernel or a run of very short ones: width is its run time, height its estimated share of peak FLOPS or DRAM bandwidth, whichever is higher, and color its part. Gaps are time with no kernel running. The number above each section is its average, and the one on the right is the whole step's. The profiler slows the A100's CPU further, so its step is longer here than in the timed runs.

<figure markdown="span">
  ![One Cosmos Policy step per GPU, drawn as bars as long as each kernel ran and as tall as its share of peak FLOPS or DRAM bandwidth, colored by part, plus one enlarged transformer pass. The VAE encode comes first, then 5 transformer passes, then the VAE decode. A100: 825.1 ms under the profiler, 14,378 kernels, VAE encode 45%, diffusion transformer 48%, VAE decode 62%, 37% on average, and one pass of 88.7 ms with many gaps between kernels. RTX 4090: 607.7 ms, 14,367 kernels, 90%, 90% and 89%, 85% on average, and one pass of 55.5 ms with almost no gaps](../assets/cosmos-policy/timeline.svg){ width="100%" }
</figure>

- **Well used on the RTX 4090.** Every part keeps its GPU busy, and the matmuls run near peak.
- **Kernels too small on the A100.** Its matmuls fill only part of its larger GPU, and gaps open whenever the CPU falls behind in launching the next kernel.
- **Repeated work.** The VAE encodes every copied and blank image, though only the camera images are new, and decodes future images that acting never reads.

### 3.4 Before the action

Everything above has to finish before the robot gets its 16 actions, which last 0.8 s at 20 Hz. The real-time ratio is the time a chunk takes divided by those 0.8 s. Below 1, the next chunk could be ready before the current one ends, if it were computed while the robot moves. A step is one denoising pass over the chunk, so every row makes the same 16 actions. The released code runs the top row, 5 steps that also decode the future video. The other rows make the actions only.

<figure markdown="span">
  ![Time per chunk of 16 actions for four variants per GPU, stacked by part, against a dashed line at 800 ms, the time a chunk of 16 actions lasts. A100: 5 steps with the future video 638 ms, 1 step with actions only 199 ms, 5 steps with actions only 436 ms, 10 steps with actions only 777 ms. RTX 4090: 599 ms, 172 ms, 400 ms and 675 ms. The VAE encode takes the same time in every variant](../assets/cosmos-policy/before-the-action.svg){ width="100%" }
</figure>

- **Skipping the decode is free.** Acting never reads the future images, and the step gets a third shorter.
- **Fewer steps leave only the VAE.** With 1 step the encode takes most of the time, so the VAE becomes the part to speed up.
- **Two steps run as one.** The released sampler takes one step fewer than asked and treats a single step as a special case, so asking for two runs the same single pass as asking for one.
