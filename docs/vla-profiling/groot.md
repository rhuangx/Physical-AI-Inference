---
title: "GR00T N1.7"
---

# GR00T N1.7 { .note-title }

## Foreword

GR00T is NVIDIA's open model family for humanoid and other robots. [GR00T N1](https://arxiv.org/pdf/2503.14734) paired a vision-language model with a diffusion transformer that turns its features into actions, and [GR00T N1.7](https://huggingface.co/blog/nvidia/gr00t-n1-7) keeps that design with a newer vision-language model, a larger diffusion transformer and 20,854 hours of human video from [EgoScale](https://arxiv.org/pdf/2602.16710) in its training data. This note uses the released checkpoint fine-tuned on the LIBERO benchmark. It covers how one step runs, what it should cost, and how fast it runs on the A100, RTX 4090 and Thor.



## 1. Background

### 1.1 One step

Every step, GR00T N1.7 reads a workspace and a wrist camera at 256 × 256, the instruction and the robot's state, and outputs a chunk of 40 actions. Three stages do the work: a ViT on each image, the language model of Cosmos-Reason2 once over the image and text tokens, and a diffusion transformer that runs 4 times.

<figure markdown="span">
  ![GR00T N1.7, 3.1B parameters. The instruction "pick up the apple" and two camera images of an open drawer with an apple go in, a workspace and a wrist view. Each image goes through a ViT, and Cosmos-Reason2 reads the image tokens with the instruction. Its output goes to a diffusion transformer, which reads the robot state and noise, runs 4 times and outputs a chunk of actions, and the robot reaches into the drawer for the apple](../assets/groot/architecture.svg){ width="100%" }
</figure>

### 1.2 Image tokens

<figure markdown="span">
  ![The instruction "pick up the apple" goes through a tokenizer that adds chat markers, 13 text tokens. The workspace and wrist images at 256 × 256 each go through a ViT of 24 layers into a 16 × 16 grid, and a merge step turns every 2 × 2 patches into one, giving an 8 × 8 grid, 64 tokens. One sequence of 2 × 64 + 13 = 141 tokens holds both images, with the text tokens before, between and after them](../assets/groot/tokens.svg){ width="100%" }
</figure>

- **A ViT of 24 layers** and width 1024 cuts each image into a 16 × 16 grid of 16-pixel patches, 256 in all. Each image attends only to itself.
- **Four patches become one token.** A small MLP merges every 2 × 2 patches, so an image costs the language model 64 tokens, a quarter of what it costs π0.
- **The language model reads 141 tokens:** 128 image tokens, then the instruction and the chat markers around it, 13 for "pick up the apple". Nothing is padded.

### 1.3 Vision-language model

<figure markdown="span">
  ![141 tokens of width 2048 go through the language model's layer, repeated 16 times: RMSNorm, attention with 16 heads of 128 and a residual add, then RMSNorm, an MLP of 2048 to 6144 to 2048 and another residual add. Four refining layers added by GR00T follow and give 141 features. Below, the first 16 of the language model's 28 layers are kept and the last 12 removed. In the language model each token attends only to itself and earlier tokens, and in the refining layers to every token](../assets/groot/backbone.svg){ width="100%" }
</figure>

- **Cosmos-Reason2-2B** is NVIDIA's reasoning model, built on Qwen3-VL. Its language model has 28 layers of width 2048, with 16 query heads, 8 key and value heads and a gated MLP of 6144.
- **GR00T keeps only the first 16 layers.** It needs features for the actions and never writes text, so the last 12 are removed.
- **Four more layers refine the output.** They belong to the action head, and every token in them sees every other. The result is 141 features, one per token, where π0 passes on a KV cache.

### 1.4 Diffusion transformer

<figure markdown="span">
  ![The diffusion transformer reads 41 tokens, 1 for the robot state and 40 for the actions. A cross-attention layer and a self-attention layer follow each other, and the pair repeats 16 times. Each layer has an adaptive norm set by the denoising step, attention with 32 heads of 48, a residual add, a LayerNorm, an MLP of 1536 to 6144 to 1536 and another residual add. The cross-attention layers read the 13 text features and the 128 image features in turn. The output goes to the decoder](../assets/groot/diffusion-transformer.svg){ width="100%" }
</figure>

- **32 layers of width 1536,** each with 32 heads of 48 and an MLP of 6144. At 1.08B parameters it is 3.5× the size of π0's action expert.
- **Its layers alternate.** Even layers use cross-attention to read the vision-language features, first the text and then the images. Odd layers use self-attention among the 41 state and action tokens.
- **The denoising step enters every layer** through an adaptive LayerNorm, which turns the step into a scale and a shift, much like π0.5's adaptive RMSNorm.

### 1.5 Robots and flow matching

<figure markdown="span">
  ![Noise goes through an encoder, a diffusion transformer and a decoder, repeated for 4 steps, and becomes 40 actions. The encoder and the decoder have one set of weights per robot, and the diffusion transformer is shared by all robots](../assets/groot/robots.svg){ width="100%" }
</figure>

- **Each robot type has its own encoders and decoder.** Small MLPs map its state and actions into the shared transformer and back. There are 32 sets, 326M parameters in all, and a step uses one.
- **The chunk has a fixed size:** 40 actions of 132 numbers, enough for a humanoid. The LIBERO checkpoint keeps the first 16 actions and 7 of the numbers, and the rest is computed and ignored.
- **Four flow-matching steps** turn noise into actions, against 10 in π0.



## 2. Theoretical cost

### 2.1 FLOPs

The released code runs the ViT on both images, the 16 language model layers over 141 tokens, the 4 refining layers once, and the diffusion transformer 4 times:

| Stage | FLOPs per step |
|---|---|
| ViT and mergers, 2 images | 350 G |
| Language model, 16 layers | 230 G |
| Language model, output layer | 88 G |
| Refining layers, 4 | 57 G |
| Diffusion transformer, 4 steps | 393 G |
| Total | 1.12 T |

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and computing masked attention in full
    - ViT, per image of 256 patches, 24 layers of width 1024 and MLP 4096: $24 \times (2 \times 256 \times (4 \times 1024^2 + 2 \times 1024 \times 4096) + 4 \times 256^2 \times 1024) \approx 161.1$ GFLOPs, and $2 \times 256 \times 1536 \times 1024 \approx 0.8$ for the patch embedding
    - Mergers: 4 of them, one for the ViT's output and one for each of 3 earlier layers whose features are added to the language model's first layers, $4 \times 2 \times 64 \times (4096^2 + 4096 \times 2048) \approx 12.9$ GFLOPs per image. Two images: $2 \times 174.8 \approx 349.5$
    - Language model, per layer: attention $2048 \times (2048 + 1024 + 1024) + 2048^2 \approx 12.6$M, gated MLP $3 \times 2048 \times 6144 \approx 37.7$M, 50.3M in all. 16 layers over 141 tokens: $2 \times 805.3\text{M} \times 141 + 4 \times 16 \times 141^2 \times 2048 \approx 229.7$ GFLOPs
    - Output layer: $2 \times 141 \times 2048 \times 151{,}936 \approx 87.7$ GFLOPs
    - Refining layers, 4 of width 2048 and MLP 8192: $2 \times 201.3\text{M} \times 141 + 4 \times 4 \times 141^2 \times 2048 \approx 57.4$ GFLOPs
    - Diffusion transformer, one step over 41 tokens. Self-attention, 16 layers: $16 \times (2 \times 41 \times 4 \times 1536^2 + 4 \times 41^2 \times 1536) \approx 12.5$. Cross-attention, 16 layers: $16 \times (2 \times 41 \times 2 \times 1536^2 + 2 \times 141 \times 2 \times 2048 \times 1536 + 4 \times 41 \times 141 \times 1536) \approx 35.1$. MLPs and adaptive norms, 32 layers: $32 \times (2 \times 41 \times 2 \times 1536 \times 6144 + 2 \times 1536 \times 3072) \approx 49.8$. The robot's encoder and decoder and the output projection: 0.8. That is 98.3 GFLOPs per step and $4 \times 98.3 \approx 393.4$ in all
    - Total: $349.5 + 229.7 + 87.7 + 57.4 + 393.4 \approx 1{,}118$ GFLOPs
    - Parameters from the same shapes: ViT and mergers 407M, language model layers 805M, its embedding table, shared with the output layer, $151{,}936 \times 2048 \approx 311$M, refining layers 201M, diffusion transformer 1,092M with its step and output layers, and the robots' encoders and decoders 326M, 3.14B in all

### 2.2 Bytes and intensity

The released policy runs in BF16. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does.

| | AI | A100 (153) | RTX 4090 (164) | Thor (945) |
|---|---|---|---|---|
| Vision encoder | 196 | compute-bound | compute-bound | memory-bound |
| Language model | 114 | memory-bound | memory-bound | memory-bound |
| Action | 44 | memory-bound | memory-bound | memory-bound |
| **Whole step** | **76** | **memory-bound** | **memory-bound** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Weights in BF16: ViT and mergers $405\text{M} \times 2 \approx 0.81$ GB, language model layers $805.3\text{M} \times 2 \approx 1.61$ GB, output layer $311.2\text{M} \times 2 \approx 0.62$ GB, refining layers $201.3\text{M} \times 2 \approx 0.40$ GB, diffusion transformer $1{,}091\text{M} \times 2 \approx 2.18$ GB
    - ViT activations: 22 reads or writes of $512 \times 1024$ and 4 of $512 \times 4096$ per layer for both images, $24 \times 39.8$ MB $\approx 0.96$ GB, and 0.02 GB in the mergers
    - Language model activations: 30 reads or writes of $141 \times 2048$ and 8 of $141 \times 6144$ per layer, $16 \times 31.2$ MB $\approx 0.50$ GB, and 0.04 GB for the output layer's scores. With fused attention the attention scores never reach memory
    - Refining layers: 22 reads or writes of $141 \times 2048$ and 4 of $141 \times 8192$ per layer, 0.09 GB
    - One diffusion transformer step: 2.18 GB of weights, 0.20 GB of activations, 22 reads or writes of $41 \times 1536$ and 4 of $41 \times 6144$ per layer plus the features, keys and values of the 16 cross-attention layers, and 0.05 GB to pick out and use the robot's own encoder and decoder weights, 2.43 GB. Four steps: $4 \times 2.43 \approx 9.73$ GB
    - Totals: vision encoder $0.81 + 0.97 \approx 1.78$ GB, language model $1.61 + 0.50 + 0.67 \approx 2.78$ GB, action $0.49 + 9.73 \approx 10.22$ GB, 14.8 GB in all
    - Intensity: $349.5 \div 1.78 \approx 196$, $317.5 \div 2.78 \approx 114$, $450.8 \div 10.22 \approx 44$ and $1{,}118 \div 14.8 \approx 76$ FLOP/byte
    - BF16 peaks: A100 312 TFLOPS and 2,039 GB/s, RTX 4090 165.2 and 1,008, Thor 258 and 273. Ridge points 153, 164 and 945
    - Roofline time per step, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for each of the three blocks, added up: A100 $1.1 + 1.4 + 5.0 \approx 7.5$ ms, RTX 4090 $2.1 + 2.8 + 10.1 \approx 15.0$ ms, Thor $6.5 + 10.2 + 37.4 \approx 54.1$ ms



## 3. Profiling

This section measures GR00T N1.7 on the A100, RTX 4090 and Thor in PyTorch, version 2.9.0 on the first two and 2.13 on Thor.

### 3.1 Setup

- **Model:** NVIDIA's released code with the checkpoint fine-tuned on LIBERO, in BF16 with fused attention.
- **Inputs:** two random camera frames at 256 × 256, a random robot state, and the prompt for "pick up the apple". The frames are already on the GPU, so preprocessing is not included.
- **One step:** the ViT on each frame, one pass of the language model over 141 tokens, the 4 refining layers, and 4 denoising steps for a chunk of 40 actions.
- **Timing:** batch 1, 20 warmup steps, then the median of 1,000, with the whole step captured as one CUDA graph.

CUDA graphs matter most on the 4090 and A100, because the diffusion transformer launches thousands of small kernels. Thor gains less, since each kernel runs longer there and hides the launch cost.

### 3.2 Roofline vs measured

One step's roofline time from section 2.2, against its measured time. The vision encoder is the ViT and its mergers, the language model is the 16 layers and the output layer, and the action part is the refining layers and the 4 denoising steps:

<figure markdown="span">
  ![GR00T N1.7 time per step, with the roofline next to the measured time per GPU. The measured bars are split into vision encoder, language model and action. A100: roofline 7.5 ms, measured 31.5 ms, of which 5.7 ms vision encoder, 5.8 ms language model and 20.0 ms action. RTX 4090: roofline 15.0 ms, measured 28.0 ms, of which 4.5, 5.3 and 18.3 ms. Thor: roofline 54.1 ms, measured 74.3 ms, of which 11.3, 14.1 and 48.9 ms](../assets/groot/ideal-vs-measured.svg){ width="100%" }
</figure>

- **The action part is the slowest, as the roofline predicts.** The diffusion transformer is large, and every denoising step reads all of its weights again.
- **A bigger GPU does not always help.** The 4090 beats the A100, which is the furthest from its roofline. Thor is the slowest but comes the closest to its own.

### 3.3 Utilization over time

One step with CUDA graphs. Each bar is a kernel or a run of very short ones: width is its run time, height its estimated share of peak FLOPS or DRAM bandwidth, whichever is higher, and color its block. Gaps are time with no kernel running. The number above each section is its average, and the one on the right is the whole step's.

<figure markdown="span">
  ![One GR00T N1.7 step per GPU, drawn as bars as long as each kernel ran and as tall as its share of peak FLOPS or DRAM bandwidth, colored by block, plus one enlarged denoising step. The vision encoder comes first, then the language model, which ends in one long kernel for the output layer, then the refining layers and 4 identical denoising steps. A100: 32.4 ms, 4,814 kernels, vision encoder 35%, language model 29%, action 26%, 28% on average. RTX 4090: 28.7 ms, 5,241 kernels, 72%, 63% and 57%, 59% on average. Thor: 75.6 ms, 4,790 kernels, 75%, 80% and 76%, 78% on average](../assets/groot/timeline-groot.svg){ width="100%" }
</figure>

- **Kernels too small.** Every block has few tokens, so the A100 finishes each kernel before it can fill up.
- **Waiting on memory.** Thor is well used in every block, and its memory bandwidth sets the pace. Fewer denoising steps would cut both the kernels and the bytes.
- **Repeated work.** Each denoising step computes the same cross-attention keys and values again, and the language model's output layer computes word scores that nothing uses. Dropping both would save a little on every GPU.
