---
title: "LingBot-VA"
---

# LingBot-VA { .note-title }

## Foreword

[LingBot-VA](https://arxiv.org/pdf/2601.21998) is Robbyant's World Action Model, built on the [Wan2.2](https://github.com/Wan-Video/Wan2.2) 5B video model. It takes turns: it predicts a short piece of video, then the actions that lead there, and keeps the real past in a KV cache. Video and actions run through one shared transformer. This note uses the [checkpoint](https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long) post-trained on LIBERO-Long, the ten long tasks of [LIBERO](https://arxiv.org/pdf/2306.03310), where the paper reports 98.5%. On Thor, a later chunk takes 15.5 s, about 19 times the 0.8 s its actions last, and the first chunk 12.5 s. This note covers how one chunk runs, how the first chunk differs from the rest, what a chunk should cost, and how fast it runs on Thor.



## 1. Background

### 1.1 One step

Every chunk, LingBot-VA reads a workspace and a wrist camera at 128 × 128 and the instruction, and outputs 16 actions, 0.8 s of motion at 20 Hz. Four stages do the work: the video VAE encodes the frames the robot just saw, the transformer writes them and the actions that ran into its KV cache, then it denoises the next 4 latent frames of video, and then the 16 actions that lead there. umt5-xxl encodes the instruction once per episode. In the [released code](https://github.com/Robbyant/lingbot-va), one transformer of 5.1B parameters denoises both the video and the actions.

### 1.2 What it sees

The VAE encodes the workspace and wrist views on their own and puts their latents side by side, so both cameras share one latent frame. Because it also folds time, a latent frame covers 0.2 s, and a chunk of 4 latent frames covers the 0.8 s its actions run. Each action is one token, and has 30 numbers, of which LIBERO uses 7, the arm's motion and the gripper.

<figure markdown="span">
  ![Two camera images of 128 × 128, a workspace and a wrist view, go through the video VAE one camera at a time. It shrinks them 16× in height and width and 4× in time, and puts the two latents side by side as one latent frame of 8 × 16 × 48. Patches of 2 × 2 turn it into 32 tokens, 4 × 8. A chunk is 4 latent frames, each with its 4 actions, drawn to scale: 32 + 4, four times, 4 × 32 video + 16 actions = 144 tokens. The instruction is 512 text tokens, read by cross-attention](../assets/lingbot-va/frame.svg){ width="100%" }
</figure>

### 1.3 Chunk by chunk

The first chunk starts from nothing. Before it, umt5-xxl encodes the instruction and an empty prompt, once per episode. The VAE encodes the first image alone, which becomes the chunk's first latent frame and stays fixed, and its 4 actions are held at zero, so only 12 actions run, 0.6 s. Every later chunk starts with a cache update, in which the VAE encodes the frames the robot saw and 2 passes write them and the actions that ran into the cache. The VAE keeps a cache of its own, so it encodes only the new frames. Once the cache is full it drops the oldest chunk, so **every chunk from the 15th on costs the same**.

<figure markdown="span">
  ![Five chunks of an episode, drawn to scale. Chunk 1 starts with an empty cache, and the first of its 4 latent frames is the real first image, so it attends to its own 144 tokens. Each later chunk adds 144 tokens of real camera frames and the actions that ran, so chunks 2 and 3 attend to 288 and 432 tokens. After each chunk, the real frames and the actions that ran go into the cache in place of the predicted ones. Chunk 15 fills the cache and attends to 2,160 tokens. From chunk 16 on, the oldest chunk is dropped and every chunk attends to 2,160 tokens. The cache holds 15 chunks, about 12 s, in each of the 30 blocks](../assets/lingbot-va/cache.svg){ width="100%" }
</figure>

### 1.4 Shared transformer

The transformer is Wan2.2's 5B transformer, 5.09B parameters, and video and actions share its 30 blocks. The actions get only their own input layer, output layer and noise-level embedder, 89M parameters in all. Training puts video and actions in one sequence under a causal mask, but when acting a pass carries either the video tokens or the action tokens, and the action passes read the predicted video through the KV cache. Cross-attention recomputes keys and values for every text token, padding included, in every block of every pass, which is more work than an action pass spends on its own tokens.

<figure markdown="span">
  ![One block of the transformer, repeated 30 times at width 3072, shared by video and actions. 128 video tokens come in through a patch embedding of 192 to 3072, or 16 action tokens through an action embedding of 30 to 3072. The block has three parts, each with a residual add: self-attention with 24 heads of 128 after an adaptive norm, which also reads the KV cache of up to 2,160 tokens, cross-attention after a plain norm, which reads 512 text tokens of width 4096, and an MLP of 3072 to 14,336 to 3072 after an adaptive norm. The noise level sets both adaptive norms. A video head of 3072 to 192 or an action head of 3072 to 30 gives the output. Every pass runs a batch of 2, one with the instruction and one with an empty prompt](../assets/lingbot-va/transformer.svg){ width="100%" }
</figure>

### 1.5 Denoising

A later chunk takes 74 passes of the transformer. The video runs 20 denoising steps and the actions 50, and each step is one pass. One more pass at zero noise after each writes the result into the cache. Every pass carries the instruction and an empty prompt as a batch of 2. The video mixes the two with a guidance scale of 5, but the actions use only the first, so **half the action work is thrown away**. An action pass carries only a few tokens per prompt, but it still reads all 30 blocks. The LIBERO client asks for a chunk, runs it on the robot and then sends the frames for the cache update, so the robot waits while the model computes.

<figure markdown="span">
  ![One later chunk. The video VAE encodes 16 new frames, and a cache update of 2 passes writes them and the actions that ran into the cache. Then come 21 video passes of 128 tokens, 20 steps and 1 more, and 51 action passes of 16 tokens, 50 steps and 1 more, each pass drawn as one bar. The last pass of each group, at zero noise, writes the predicted frames or actions into the cache. Every pass is a batch of 2, with the instruction and with an empty prompt. The video mixes the two with a guidance scale of 5 and the actions use only the first. The result is 16 actions, 0.8 s at 20 Hz](../assets/lingbot-va/denoising.svg){ width="100%" }
</figure>



## 2. Theoretical cost

### 2.1 FLOPs

The released LIBERO settings on one GPU, for the first chunk of an episode and for a later chunk once the cache is full:

| Stage | First chunk | Later chunk |
|---|---|---|
| umt5-xxl, instruction and empty prompt | 9.7 T | none |
| VAE encode | 0.2 T | 1.8 T |
| Cache update, 2 passes | none | 5.2 T |
| Video, 21 passes | 74.0 T | 78.0 T |
| Actions, 51 passes | 76.2 T | 77.4 T |
| Total per chunk | 160.0 T | 162.5 T |
| Per action | 13.3 T | 10.2 T |

More than half of a later chunk, 89 T, projects the same 512 text tokens again in every pass.

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and only the convolutions in the VAE. Every pass of the transformer is a batch of 2, so $n$ tokens per prompt make $2n$ in all
    - Transformer, per block and token: self-attention $4 \times 3072^2 \approx 37.7$M, the query and output of cross-attention $2 \times 3072^2 \approx 18.9$M, MLP $2 \times 3072 \times 14{,}336 \approx 88.1$M, 144.7M multiply-adds in all
    - Linear layers per pass: $2 \times 144.7\text{M} \times 2n \times 30$, 2.22 TFLOPs for 128 video tokens and 0.28 for 16 action tokens
    - Keys and values of the 512 text tokens in every block: $2 \times 2 \times 512 \times 2 \times 3072^2 \times 30 \approx 1.16$ TFLOPs, and the text projection of 4096 → 3072 → 3072, 0.05, the same in every pass
    - Noise-level embedding on every token, 256 → 3072 → 3072 → 18,432, 66.8M multiply-adds, 0.03 TFLOPs per video pass
    - Attention scores: cross-attention $4 \times 2n \times 512 \times 3072 \times 30$, 0.05 TFLOPs per video pass, and self-attention $4 \times 2n \times K \times 3072 \times 30$ for $K$ keys, 0.20 with a full cache of 2,160
    - One pass with a full cache: video 3.71 TFLOPs, actions 1.52. In the first chunk, with 128 and 144 keys: 3.52 and 1.50
    - VAE encode of 16 frames from 2 cameras into 4 latent frames, by level: 64 × 64 over 16 frames after a 2 × 2 pixel fold 753 GFLOPs, 32 × 32 over 16 frames 655, 16 × 16 over 8 frames 328, 8 × 8 over 4 frames with the middle block and the head 94. That is 1.83 TFLOPs, and 0.15 for the first image alone
    - umt5-xxl, 24 layers of width 4096 and a gated MLP of 10,240, over 512 tokens: $2 \times 512 \times 24 \times (4 \times 4096^2 + 3 \times 4096 \times 10{,}240) + 4 \times 512^2 \times 4096 \times 24 \approx 4.84$ TFLOPs per prompt, 9.7 for two
    - First chunk: $9.7 + 0.15 + 21 \times 3.52 + 51 \times 1.50 \approx 160.0$ TFLOPs. Later chunk: $1.83 + 3.71 + 1.52 + 21 \times 3.71 + 51 \times 1.52 \approx 162.5$. Per action, divided by the 12 and 16 actions that run
    - Text keys, values and projection: $74 \times 1.20 \approx 89$ TFLOPs of a later chunk
    - Parameters from the checkpoint: transformer 5.09B, of which the 30 blocks are 4.91B, umt5-xxl 5.68B and the VAE 0.70B, of which the encoder is 0.15B

### 2.2 Bytes and intensity

The released server runs in BF16. Its weights are 23.0 GB, and its peak memory on Thor is 23.5 GiB, within half a GiB of the RTX 4090's 24 GiB before the CUDA context takes its share, so it runs on Thor only. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to Thor is its ridge point. Below it memory limits the speed, and above it compute does. Every part reads its weights for few tokens next to Thor's ridge point, so every part is memory-bound.

| | AI | Thor (945) |
|---|---|---|
| umt5-xxl | 430 | memory-bound |
| VAE encode | 586 | memory-bound |
| Video pass | 233 | memory-bound |
| Action pass | 116 | memory-bound |
| **Later chunk** | **157** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Transformer weights in BF16: the 30 blocks and the embedders a pass uses, $5.0\text{B} \times 2 \approx 10.0$ GB, read once per pass
    - KV cache: keys and values of 30 blocks of width 3072 for 2 prompts, $30 \times 2 \times 2 \times 3072 \times 2 \approx 0.74$ MB per token. A full cache of 2,160 tokens is 1.59 GB, read once per pass
    - Text keys and values: 6 reads or writes of $2 \times 512 \times 3072$ per block, 1.13 GB per pass
    - Activations: about 40 reads or writes of $2n \times 3072$ and 6 of $2n \times 14{,}336$ per block, 3.21 GB per video pass and 0.40 per action pass
    - One pass with a full cache: video $10.0 + 1.59 + 1.13 + 3.21 \approx 15.9$ GB, and $3.71 \div 15.9 \approx 233$ FLOP/byte. Actions $10.0 + 1.59 + 1.13 + 0.40 \approx 13.1$ GB, and $1.52 \div 13.1 \approx 116$
    - VAE encode of 16 frames: 0.30 GB of weights and about 19 reads or writes of each residual block's activations, 3.1 GB, and $1.83 \div 3.1 \approx 586$ FLOP/byte
    - umt5-xxl: $4.63\text{B} \times 2 \approx 9.3$ GB of weights per prompt and its activations over 512 tokens, $4.84 \div 11.3 \approx 430$ FLOP/byte
    - Later chunk: 162.5 TFLOPs over 1,036 GB, 157 FLOP/byte
    - Memory: transformer 10.2 GB, umt5-xxl 11.4 GB and the VAE 1.4 GB, 23.0 GB of weights, and a full cache of 1.6 GB
    - BF16 peaks: Thor 258 TFLOPS and 273 GB/s. Ridge point 945
    - Roofline time per chunk, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for each part, added up, with everything on the GPU. Later chunk, for the VAE, the cache update, the video and the actions: Thor $11.4 + 106.5 + 1{,}225.7 + 2{,}452.1 \approx 3{,}796$ ms
    - First chunk, for umt5-xxl, the VAE, the video and the actions: Thor $82.6 + 1.8 + 1{,}110.4 + 2{,}174.4 \approx 3{,}369$ ms
    - A chunk of 16 actions at [LIBERO](https://arxiv.org/pdf/2306.03310)'s 20 Hz lasts 0.8 s, and the first chunk's 12 actions 0.6 s. Roofline time over chunk time on Thor: 4.74 for later chunks, 5.62 for the first chunk



## 3. Profiling

Its peak memory leaves almost none of the RTX 4090's free, as section 2.2 shows, so this section covers Thor.

### 3.1 Setup

- **Inputs:** a random workspace and wrist image at 128 × 128, the LIBERO-Long instruction "put both the alphabet soup and the tomato sauce in the basket", and as the robot's state the actions the server returned for the chunk before. The images start on the CPU, as the LIBERO client sends them.
- **One chunk:** what the released LIBERO client asks of the server between two stretches of motion, timed until the server returns. The first chunk is a reset, in which umt5-xxl encodes the instruction and an empty prompt, then the VAE encode of the first image, 21 video passes and 51 action passes. A later chunk is the VAE encode of the frames the robot saw and the 2 passes of the cache update, then the same 21 and 51 passes. The server's own saves of each chunk's latents, actions and frames are part of the chunk.
- **Timing:** batch 1, 3 warmup chunks, then 5 episodes of 20 chunks, with the median of 5 at each position and of 25 for chunks 16 to 20, whose cache is full. The released server's settings: BF16, 20 video steps and 50 action steps, a guidance scale of 5 for the video, and umt5-xxl and the VAE on the GPU with offloading off. It runs eagerly, without CUDA graphs or compilation, shards the transformer with FSDP2 even on one GPU and applies the rotary position embedding in float64, and all of this is part of what was timed. The run set the server's weights folder at runtime and told diffusers that torchao is absent, which switches off only diffusers' optional quantizer, unused here. The peak memory is 23.51 GiB.

### 3.2 Time per chunk

One chunk's measured time on Thor, the first chunk of an episode and a later chunk with a full cache, split into umt5-xxl, the VAE encode, the cache update, the 21 video passes and the 51 action passes:

<figure markdown="span">
  ![LingBot-VA measured time per chunk on Thor, one horizontal bar per chunk on the same axis, split into umt5-xxl, VAE encode, cache update, video, actions and other. First chunk: 12.5 s, of which 358.2 ms umt5-xxl, 9.5 ms VAE encode, 3841.2 ms video, 8252.1 ms actions and 34.1 ms other. Later chunk with a full cache: 15.5 s, of which 66.8 ms VAE encode, 406.8 ms cache update, 4725.6 ms video, 10255.5 ms actions and 30.6 ms other](../assets/lingbot-va/time-per-chunk.svg){ width="100%" }
</figure>

**The action passes take most of every chunk.** An action pass carries far fewer tokens than a video pass but takes nearly as long, because both read all of the transformer's weights, the text keys and values and the cache, and there are many more action passes. A later chunk takes longer than the first, since every pass reads a full cache and the cache update comes on top, which outweighs the umt5-xxl encode only the first chunk runs. The VAE encode is a small part of either.

### 3.3 Utilization over time

One chunk on Thor, recorded under PyTorch's profiler. Each bar is a kernel, as wide as its run time and as tall as its estimated share of peak FLOP/s or DRAM bandwidth, and the numbers are averages over each section and the whole chunk.

**The first chunk:** umt5-xxl on the instruction and the empty prompt, the VAE encode of the first image, 21 video passes and 51 action passes.

<figure markdown="span">
  ![The first chunk of an episode on Thor, drawn as bars as long as each kernel ran, colored by part, in one strip of each kernel's share of peak FLOP/s and one of its share of peak DRAM bandwidth. umt5-xxl comes first, then the VAE encode, too short to see, then 21 video passes and 51 action passes. 13.6 s under the profiler, with a kernel running for 40% of it, peak FLOP/s 10% in umt5-xxl, 16% in the video passes and 9% in the action passes, 5% on average, and peak DRAM bandwidth 58%, 86% and 80%, 32% on average](../assets/lingbot-va/timeline-first-chunk.svg){ width="100%" }
</figure>

While they run, the kernels of every part use far more of Thor's bandwidth than of its FLOP/s, as section 2.2 predicts. The whole chunk averages far less than its parts because the GPU sits idle between kernels for much of the chunk, and a pass is a long run of small kernels with gaps between them.

**A later chunk:** with a full cache, the VAE encode of the 16 new frames, the 2 passes of the cache update, 21 video passes and 51 action passes.

<figure markdown="span">
  ![A later chunk with a full cache on Thor, drawn the same way. The VAE encode and the cache update come first, then 21 video passes and 51 action passes. 16.7 s under the profiler, with a kernel running for 50% of it, peak FLOP/s 9% in the cache update, 11% in the video passes and 6% in the action passes, 4% on average, and peak DRAM bandwidth 69%, 68% and 61%, 32% on average](../assets/lingbot-va/timeline-later-chunk.svg){ width="100%" }
</figure>

With a full cache, indexing kernels grow from a small share of the kernel time to a large one, and the video and action passes reach a lower share of peak bandwidth than in the first chunk. The GPU still waits between kernels for much of the chunk.

### 3.4 Before the action

Everything above has to finish before the robot gets its actions. A later chunk's 16 actions last 0.8 s at 20 Hz, and the first chunk's 12 actions 0.6 s. The real-time ratio is the time a chunk takes divided by the time its actions last. Below 1, the next chunk could be ready before the current one ends, if it were computed while the robot moves.

<figure markdown="span">
  ![Time per chunk at each position of an episode on Thor, stacked by part, against a dashed mark at the time each chunk's actions last, 0.6 s for chunk 1 and 0.8 s for the rest. Chunk 1 12.5 s, 20.8, chunk 2 12.9 s, 16.1, chunk 3 13.0 s, 16.3, chunk 4 13.2 s, 16.6, chunk 5 13.4 s, 16.8, chunk 6 13.6 s, 17.0, chunk 7 13.8 s, 17.2, chunk 8 14.0 s, 17.5, chunk 9 14.2 s, 17.7, chunk 10 14.4 s, 18.0, chunk 11 14.6 s, 18.3, chunk 12 14.7 s, 18.4, chunk 13 15.1 s, 18.8, chunk 14 15.3 s, 19.1, chunk 15 15.5 s, 19.3, chunks 16 to 20 15.5 s, 19.4. The cache is full from chunk 15 on](../assets/lingbot-va/before-the-action.svg){ width="100%" }
</figure>

No chunk comes near the line on Thor, so **the robot waits far longer than it moves**. The ratio climbs with every chunk while the cache fills, as each pass reads more of it, and stays flat once the cache is full. The first chunk is the fastest but has the highest ratio, since fewer of its actions run.
