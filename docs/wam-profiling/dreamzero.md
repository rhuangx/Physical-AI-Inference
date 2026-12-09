---
title: "DreamZero"
---

# DreamZero { .note-title }

## Foreword

[DreamZero](https://arxiv.org/pdf/2602.15922) is NVIDIA's 14B World Action Model, built on the [Wan2.1](https://arxiv.org/pdf/2503.20314) video model. It generates video and actions together, one chunk at a time, and after each chunk the real camera frames replace its predicted ones in a KV cache. This note uses the [checkpoint](https://huggingface.co/GEAR-Dreams/DreamZero-DROID) trained only on [DROID](https://arxiv.org/pdf/2403.12945), a single-arm robot dataset. It covers how one call runs, what it should cost, and how fast it runs on the A100 and Thor.



## 1. Background

### 1.1 One step

Every call, DreamZero reads three cameras at 176 × 320, the instruction and the robot's state, and outputs 24 actions, 1.6 s of motion at 15 Hz. Four stages do the work: umt5-xxl encodes the instruction, the video VAE encodes the newest camera frames, the transformer writes them into its KV cache, and then it denoises the next chunk of video and actions.

<figure markdown="span">
  ![DreamZero, 14B parameters. A text encoder, a video VAE and a state encoder read the instruction, the camera images and the robot state. The Wan2.1 diffusion transformer denoises video and actions together, chunk by chunk, in 16 steps, 4 with caching or 1 with Flash, and reads a KV cache of past camera frames. It outputs future video and 48 actions, or 24 on DROID](../assets/history-of-wams/dreamzero.svg){ width="100%" }
</figure>

### 1.2 What it sees

<figure markdown="span">
  ![Three camera images of 176 × 320, a wrist view and a left and a right exterior view, go into one frame of 352 × 640, with the wrist view stretched 2× across the top and the two exterior views below. The video VAE turns each chunk of frames into 2 latent frames of 44 × 80 × 16. A chunk is 880 + 880 video tokens, from 2 × 22 × 40 patches, plus 24 action tokens and 1 state token, 1,785 tokens](../assets/dreamzero/frame.svg){ width="100%" }
</figure>

- **Three cameras share one frame.** The wrist view is stretched across the top and the two exterior views sit below, 352 × 640 in all. The instruction is wrapped in text that says which view is where.
- **A chunk is 2 latent frames.** The VAE turns 4 frames into 1 and shrinks each 8× in height and width, so a latent frame is 22 × 40 = 880 tokens. The server sends the 4 newest camera frames and repeats each one, standing in for the 8 frames that 1.6 s spans at 5 frames per second.
- **A pass reads 1,785 tokens:** 1,760 of video, 24 actions and 1 state. The actions are padded to 32 numbers, of which the arm uses 8, its 7 joints and the gripper.

### 1.3 Chunk by chunk

<figure markdown="span">
  ![Four calls in a row. Call 1 starts over: the cache holds the first frame, 880 tokens, and the chunk being denoised attends to 2,665 tokens. Each later call adds 2 real camera frames, 1,760 tokens, so calls 2, 3 and 4 attend to 4,425, 6,185 and 7,945 tokens. After each chunk, the real frames go into the cache in place of the predicted ones](../assets/dreamzero/cache.svg){ width="100%" }
</figure>

- **The cache keeps the past.** Each call denoises only the new chunk, which attends to the frames before it through a KV cache.
- **Real frames replace predictions.** Before denoising, one pass writes the newest camera frames into the cache, so mistakes in its own predicted video do not build up.
- **The cache starts over every fourth call.** It holds at most 9 latent frames. The call that starts over also encodes the first image with CLIP and runs the VAE on a 33-frame video built around it.

### 1.4 Diffusion transformer

<figure markdown="span">
  ![One block of the diffusion transformer, repeated 40 times over 1,785 tokens of width 5120. It has three parts, each after an adaptive norm and with a residual add: self-attention with 40 heads of 128, which also reads the KV cache of earlier frames, cross-attention that reads 512 text tokens and 257 image tokens, and an MLP of 5120 to 13,824 to 5120. The noise level sets all three adaptive norms](../assets/dreamzero/transformer.svg){ width="100%" }
</figure>

| | Diffusion transformer |
|---|---|
| Blocks | 40 |
| Width | 5120 |
| Attention | 40 heads of 128 |
| MLP | 13,824 |
| Tokens | 1,785, attending to up to 7,945 |
| Cross-attention | 512 text and 257 image tokens |
| Parameters | 16.5B |
| Runs per call | 18 |

- **Wan2.1's 14B transformer with small additions.** An encoder for the actions, one for the state and a decoder for the actions add 89M parameters.
- **Cross-attention reads the instruction and the first image,** the 512 tokens of umt5-xxl and the 257 features CLIP takes from the first frame.
- **The text encoder runs on every call.** umt5-xxl, 5.7B parameters, encodes the same instruction and a fixed negative prompt again each time.

### 1.5 Denoising

<figure markdown="span">
  ![One call. A KV update of 2 passes writes the real frames into the cache. Then 16 sampler steps follow, and the transformer runs on 8 of them, steps 1, 2, 3, 7, 11, 14, 15 and 16. Each run is 2 passes, one with the instruction and one with a negative prompt. The video mixes both and the actions use the first. On the other steps the sampler reuses the last prediction. The result is 24 actions, 1.6 s at 15 Hz](../assets/dreamzero/denoising.svg){ width="100%" }
</figure>

- **16 steps, 8 runs.** The sampler takes 16 steps but runs the transformer on 8 of them, reusing the last prediction on the others.
- **Two passes per run.** One reads the instruction and one a negative prompt. The video mixes the two with a guidance scale of 5, but the actions use only the first, so half the action work is thrown away.
- **18 passes per call,** 2 to update the cache and 16 to denoise. On two GPUs each pass of a pair runs on its own GPU, which is why the released server asks for two.

### 1.6 Making it fast

On one GPU, the paper's first version took 5.7 s per chunk, over three times the 1.6 s a chunk lasts. Its speedups, each on top of the ones before:

| | H100 | GB200 |
|---|---|---|
| Baseline | 1× | 1.1× |
| + Two GPUs, one pass of each pair on each | 1.9× | 1.8× |
| + Transformer on fewer of the 16 steps | 5.5× | 5.4× |
| + torch.compile and CUDA graphs | 8.9× | 10.9× |
| + Kernel and scheduler work | 9.6× | 14.8× |
| + NVFP4 quantization | none | 16.6× |
| + DreamZero-Flash, 1 step | none | 38× |

- **38× brings a chunk to 150 ms** on two GB200s, 7 chunks a second.
- **DreamZero-Flash is trained to finish in one step.** It keeps 74% task progress at 150 ms, against 83% at 350 ms with 4 steps. Its weights are not released.
- **The released code runs the transformer on 8 of 16 steps,** where the paper's fastest version runs it on 4.



## 2. Theoretical cost

### 2.1 FLOPs

The released server on one GPU, averaged over the 4 calls of the cache's cycle:

| Stage | FLOPs per call |
|---|---|
| umt5-xxl, instruction and negative prompt | 9.7 T |
| VAE encode, and CLIP when the cache starts over | 17.4 T |
| Cache update, 2 passes | 92.8 T |
| Denoising, 16 passes | 885.5 T |
| Total per call | 1,005 T |
| Per action | 41.9 T |

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and only the convolutions in the VAE
    - Transformer, per block and token: self-attention $4 \times 5120^2 \approx 104.9$M, the query and output of cross-attention $2 \times 5120^2 \approx 52.4$M, MLP $2 \times 5120 \times 13{,}824 \approx 141.6$M, 298.9M multiply-adds in all
    - One denoising pass over 1,785 tokens and 40 blocks: linear layers $2 \times 298.9\text{M} \times 1785 \times 40 \approx 42.67$ TFLOPs, the time projection of 5120 → 30,720 on every token $2 \times 1785 \times 5120 \times 30{,}720 \approx 0.56$, keys and values of the 769 text and image tokens $2 \times 769 \times 2 \times 5120^2 \times 40 \approx 3.23$, cross-attention scores $4 \times 1785 \times 769 \times 5120 \times 40 \approx 1.12$, self-attention $4 \times 1785 \times K \times 5120 \times 40$ for $K$ keys
    - Keys per call: 2,665, 4,425, 6,185 and 7,945, 5,305 on average, so self-attention adds 7.76 TFLOPs and a pass 55.3 on average, from 51.5 to 59.2. Sixteen passes average 885.5
    - Cache update: 2 passes over the 1,760 new video tokens, or 880 when the cache starts over, attending to 880, 2,640, 4,400 and 6,160 keys, 92.8 TFLOPs on average
    - umt5-xxl, 24 layers of width 4096 and a gated MLP of 10,240, over 512 tokens: $2 \times 512 \times 24 \times (4 \times 4096^2 + 3 \times 4096 \times 10{,}240) + 4 \times 512^2 \times 4096 \times 24 \approx 4.84$ TFLOPs per prompt, 9.7 for two
    - VAE encode of 9 frames at 352 × 640 into 3 latent frames, 10.5 TFLOPs. When the cache starts over, 33 frames into 9, 37.7, and CLIP ViT-H on one image, $2 \times 632\text{M} \times 257 \approx 0.3$. Average $(3 \times 10.5 + 38.0) \div 4 \approx 17.4$
    - Total: $9.7 + 17.4 + 92.8 + 885.5 \approx 1{,}005$ TFLOPs. Per action, divided by 24
    - Parameters from the checkpoint: transformer 16.48B, of which the 40 blocks are 16.15B, umt5-xxl 5.68B, CLIP 0.63B and the VAE 0.13B, 22.92B in all

### 2.2 Bytes and intensity

The released server runs in BF16. Its weights are 45.8 GB, more than the RTX 4090's 24 GB, so it runs on the A100 and Thor only. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does.

| | AI | A100 (153) | Thor (945) |
|---|---|---|---|
| Text encoder | 339 | compute-bound | memory-bound |
| Diffusion transformer | 706 | compute-bound | memory-bound |
| **Whole call** | **about 700** | **compute-bound** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Transformer weights in BF16: $16.48\text{B} \times 2 \approx 33.0$ GB, read once per pass
    - KV cache: keys and values of 40 blocks of width 5120, $40 \times 2 \times 5120 \times 2 \approx 0.82$ MB per token. A pass reads the cache it attends to, 4.3 GB on average
    - Transformer activations: about 40 reads or writes of $1785 \times 5120$ and 6 of $1785 \times 13{,}824$ per block, 41.1 GB per pass
    - One denoising pass: $33.0 + 4.3 + 41.1 \approx 78.4$ GB, and $55.3 \div 78.4 \approx 706$ FLOP/byte
    - umt5-xxl: $4.63\text{B} \times 2 \approx 9.3$ GB of weights per prompt and its activations over 512 tokens, $4.84 \div 14.3 \approx 339$ FLOP/byte
    - Memory at the end of a cycle: 45.8 GB of weights and two KV caches of 6,160 tokens, $2 \times 6160 \times 0.82 \approx 10.1$ GB
    - BF16 peaks: A100 312 TFLOPS and 2,039 GB/s, Thor 258 and 273. Ridge points 153 and 945
    - Roofline time per call, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for each part, added up: A100 about 3.2 s, set by compute, and Thor about 5.3 s, set by bandwidth
    - A chunk of 24 actions at 15 Hz lasts 1.6 s. Roofline time over chunk time: A100 2.0, Thor 3.3
