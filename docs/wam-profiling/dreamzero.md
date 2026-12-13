---
title: "DreamZero"
---

# DreamZero { .note-title }

## Foreword

[DreamZero](https://arxiv.org/pdf/2602.15922) is NVIDIA's 14B World Action Model, built on the [Wan2.1](https://arxiv.org/pdf/2503.20314) video model. It generates video and actions together, one chunk at a time, and after each chunk the real camera frames replace its predicted ones in a KV cache. The [checkpoint](https://huggingface.co/GEAR-Dreams/DreamZero-DROID) used here is trained only on [DROID](https://arxiv.org/pdf/2403.12945), a single-arm robot dataset. On Thor, one call takes 21.6 s on average over the cache's cycle of 4 calls, more than 13 times the 1.6 s its 24 actions last. This note covers how one call runs, what it should cost, and how fast it runs on Thor.



## 1. Background

### 1.1 One step

Every call, DreamZero reads three cameras at 176 × 320, the instruction and the robot's state, and outputs 24 actions, 1.6 s of motion at 15 Hz. Four stages do the work: umt5-xxl encodes the instruction, the video VAE encodes the newest camera frames, the transformer writes them into its KV cache, and then it denoises the next chunk of video and actions.

### 1.2 What it sees

All three cameras share one frame, with the wrist view stretched across the top and the two exterior views below, and the instruction is wrapped in text that says which view is where. The VAE compresses the frames in time and space, so each chunk becomes 2 latent frames. The server sends only the 4 newest camera frames and repeats each one, standing in for the 8 frames that 1.6 s spans at 5 frames per second. Together with the actions and the state, those latent frames make up the sequence every pass of the transformer reads. The actions are padded to 32 numbers, of which the arm uses 8, its 7 joints and the gripper.

<figure markdown="span">
  ![Three camera images of 176 × 320, a wrist view and a left and a right exterior view, go into one frame of 352 × 640, with the wrist view stretched 2× across the top and the two exterior views below. The video VAE turns each chunk of frames into 2 latent frames of 44 × 80 × 16. A chunk is 880 + 880 video tokens, from 2 × 22 × 40 patches, plus 24 action tokens and 1 state token, 1,785 tokens](../assets/dreamzero/frame.svg){ width="100%" }
</figure>

### 1.3 Chunk by chunk

Each call denoises only the new chunk, which attends to the frames before it through a KV cache. Before denoising, a cache update writes the newest real camera frames into the cache in place of the predicted ones, so mistakes in its own predicted video do not build up. The cache holds at most 9 latent frames, so it starts over every fourth call, and until then each call attends to more tokens than the one before. The call that starts over also encodes the first image with CLIP and runs the VAE on a 33-frame video built around it.

<figure markdown="span">
  ![Four calls in a row. Call 1 starts over: the cache holds the first frame, 880 tokens, and the chunk being denoised attends to 2,665 tokens. Each later call adds 2 real camera frames, 1,760 tokens, so calls 2, 3 and 4 attend to 4,425, 6,185 and 7,945 tokens. After each chunk, the real frames go into the cache in place of the predicted ones](../assets/dreamzero/cache.svg){ width="100%" }
</figure>

### 1.4 Diffusion transformer

The transformer is Wan2.1's 14B transformer with an encoder for the actions, one for the state and a decoder for the actions, which add 89M parameters. Counted from the checkpoint, it holds 16.5B parameters in all. Cross-attention reads the instruction and the first image, through the tokens umt5-xxl writes and the features CLIP takes from the first frame. The text encoder, umt5-xxl with 5.7B parameters, runs on every call and encodes the same instruction and a fixed negative prompt again each time.

<figure markdown="span">
  ![One block of the diffusion transformer, repeated 40 times over 1,785 tokens of width 5120. It has three parts, each after an adaptive norm and with a residual add: self-attention with 40 heads of 128, which also reads the KV cache of earlier frames, cross-attention that reads 512 text tokens and 257 image tokens, and an MLP of 5120 to 13,824 to 5120. The noise level sets all three adaptive norms](../assets/dreamzero/transformer.svg){ width="100%" }
</figure>

### 1.5 Denoising

The sampler does not run the transformer on every step. On the steps it skips, it reuses the last prediction. Each run is two passes, one with the instruction and one with a negative prompt. The video mixes the two with a guidance scale of 5, but the actions use only the first, so **half the action work is thrown away**. With the cache update, a call makes 18 passes. On two GPUs each pass of a pair runs on its own GPU, which is why the released server asks for two.

<figure markdown="span">
  ![One call. A KV update of 2 passes writes the real frames into the cache. Then 16 sampler steps follow, and the transformer runs on 8 of them, steps 1, 2, 3, 7, 11, 14, 15 and 16. Each run is 2 passes, one with the instruction and one with a negative prompt. The video mixes both and the actions use the first. On the other steps the sampler reuses the last prediction. The result is 24 actions, 1.6 s at 15 Hz](../assets/dreamzero/denoising.svg){ width="100%" }
</figure>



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

The released server runs in BF16. Its weights are 45.8 GB, more than the RTX 4090's 24 GB, so it runs on Thor only. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does.

| | AI | Thor (945) |
|---|---|---|
| Text encoder | 339 | memory-bound |
| Diffusion transformer | 706 | memory-bound |
| **Whole call** | **about 700** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Transformer weights in BF16: $16.48\text{B} \times 2 \approx 33.0$ GB, read once per pass
    - KV cache: keys and values of 40 blocks of width 5120, $40 \times 2 \times 5120 \times 2 \approx 0.82$ MB per token. A pass reads the cache it attends to, 4.3 GB on average
    - Transformer activations: about 40 reads or writes of $1785 \times 5120$ and 6 of $1785 \times 13{,}824$ per block, 41.1 GB per pass
    - One denoising pass: $33.0 + 4.3 + 41.1 \approx 78.4$ GB, and $55.3 \div 78.4 \approx 706$ FLOP/byte
    - umt5-xxl: $4.63\text{B} \times 2 \approx 9.3$ GB of weights per prompt and its activations over 512 tokens, $4.84 \div 14.3 \approx 339$ FLOP/byte
    - Memory at the end of a cycle: 45.8 GB of weights and two KV caches of 6,160 tokens, $2 \times 6160 \times 0.82 \approx 10.1$ GB
    - BF16 peaks: Thor 258 TFLOPS and 273 GB/s. Ridge point 945
    - Roofline time per call, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for each part, added up: Thor about 5.3 s, set by bandwidth
    - A chunk of 24 actions at 15 Hz lasts 1.6 s. Roofline time over chunk time: Thor 3.3



## 3. Profiling

The weights are 45.8 GB, more than the RTX 4090's 24 GB, so this section covers Thor.

### 3.1 Setup

- **Inputs:** what the released test client sends, with random camera images of 180 × 320, which the model brings to 176 × 320. The session's first call sends one frame per camera and every later call the 4 newest. The joint, cartesian and gripper positions are zeros, and the instruction is "pick up the cup and put it in the bowl".
- **One call:** one message to the released server, from the observation to the 24 × 8 actions on the CPU. It runs umt5-xxl on the instruction and the negative prompt, the VAE encode, with CLIP when the cache starts over, the cache update and 8 transformer runs of 2 passes. On one GPU the two passes of each run go one after the other. A cycle of the KV cache is 4 calls, and call 1 starts the cache over.
- **Timing:** batch 1, 2 warmup cycles of 4 calls, then 5 cycles, with the median at each position in the cycle. BF16, with umt5-xxl, CLIP, the VAE encoder and the sampler's steps compiled with CUDA graphs and the transformer eager, as the released server runs them. The peak memory is 65.6 GiB. The run builds the model with BF16 as the default dtype, which gives the same weights the released server times, because the released FP32 build runs Thor's 122 GiB out of memory. It also adapts the fused-attention call to the container's newer Transformer Engine, which runs the same kernel.

### 3.2 Time per call

One call's measured time on Thor at each position in the cycle and on average, split into umt5-xxl, the VAE encode and CLIP, the cache update and the denoising passes:

<figure markdown="span">
  ![DreamZero measured time per call on Thor, one horizontal bar per position in the cache's cycle of 4 calls and one for the cycle's average, split into umt5-xxl, VAE encode and CLIP, cache update, denoising and other. Call 1: 20.0 s, of which 0.15 s umt5-xxl, 1.19 s VAE encode and CLIP, 0.99 s cache update, 17.65 s denoising and 0.02 s other. Call 2: 21.2 s, of which 0.15, 0.31, 2.28, 18.46 and 0.02 s. Call 3: 22.1 s, of which 0.15, 0.31, 2.37, 19.27 and 0.01 s. Call 4: 23.1 s, of which 0.15, 0.31, 2.48, 20.19 and 0.01 s. Cycle average: 21.6 s, of which 0.15 s umt5-xxl, 0.53 s VAE encode and CLIP, 2.03 s cache update, 18.90 s denoising and 0.02 s other](../assets/dreamzero/ideal-vs-measured.svg){ width="100%" }
</figure>

**The denoising passes take most of every call**, since each of them reads all of the transformer's weights again. Each call takes longer than the one before, because its chunk attends to more of the cache, in the cache update and in every denoising pass. The call that starts over spends more on the VAE and CLIP, which encode a whole video built around the first frame, and less on the cache update, which writes only that frame. umt5-xxl is repeated work, encoding the same instruction and negative prompt on every call.

### 3.3 Utilization over time

One whole cycle of 4 calls on Thor, recorded under PyTorch's profiler. Each bar is a kernel, as wide as its run time and as tall as its estimated share of peak FLOP/s or DRAM bandwidth, hatched kernels have no estimate, and the numbers are averages over each section and the whole cycle.

<figure markdown="span">
  ![One whole cycle of 4 DreamZero calls on Thor, drawn as bars as long as each kernel ran, colored by part, in one strip of each kernel's share of peak FLOP/s and one of its share of peak DRAM bandwidth, with kernels that have no estimate hatched. Each call runs umt5-xxl, the VAE encode and CLIP, the cache update and the denoising passes, and the calls start at 0, 20.8, 42.9 and 65.7 s. 88.9 s under the profiler. Peak FLOP/s 17% in the denoising of call 1, 17%, 17% and 18% in the cache updates of calls 2 to 4 and 18%, 18% and 19% in their denoising, 18% on average. Peak DRAM bandwidth 55% in the denoising of call 1, 52%, 53% and 54% in the cache updates of calls 2 to 4 and 56%, 57% and 60% in their denoising, 56% on average. umt5-xxl, the VAE encode and CLIP have no estimate, 3.1% of the kernel time](../assets/dreamzero/timeline.svg){ width="100%" }
</figure>

Thor is waiting on memory for the whole cycle, using far more of its bandwidth than of its FLOP/s, as section 2.2 predicts, and every call looks the same apart from the start of call 1. Inside the transformer's passes, **elementwise kernels take more time than the matrix multiplies**, because the transformer runs eager and every such op, every copy and every concatenation reads and writes its tensors in a kernel of its own. Attention takes only a small part, even in call 4, which attends to the most keys.

### 3.4 Before the action

Everything above has to finish before the robot gets its 24 actions, which last 1.6 s at 15 Hz. The real-time ratio is the time a call takes divided by those 1.6 s. Below 1, the next call could be ready before the robot runs out of actions, if it were computed while the robot moves.

<figure markdown="span">
  ![Time per call on Thor at each position in the cache's cycle and on average, stacked by part, against a dashed line at 1.6 s, the time 24 actions last at 15 Hz. Call 1 20.0 s, ratio 12.5, call 2 21.2 s, 13.3, call 3 22.1 s, 13.8, call 4 23.1 s, 14.5, and the cycle average 21.6 s, 13.5](../assets/dreamzero/before-the-action.svg){ width="100%" }
</figure>

No call keeps up on Thor. Even the call that starts over, the shortest of the cycle, takes many times longer than its actions last, and so do its denoising passes alone. The ratio grows over the cycle, since each call attends to more of the cache than the one before, so **the last call of the cycle is the furthest from real time**.
