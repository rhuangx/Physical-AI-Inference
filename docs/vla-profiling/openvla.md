---
title: "OpenVLA"
---

# OpenVLA { .note-title }

## Foreword

[OpenVLA](https://arxiv.org/pdf/2406.09246) brought RT-2's recipe into the open: a 7.5B VLA built on a pretrained vision-language model and trained on 970k episodes from the Open X-Embodiment datasets. Two vision encoders, DINOv2 and SigLIP, read the camera frame, and Llama 2 7B writes each action as 7 tokens, one at a time. [OpenVLA-OFT](https://arxiv.org/pdf/2502.19645) fine-tunes the same model to read two cameras and the robot's state and to output a chunk of 8 continuous actions in a single pass. Writing the action one token at a time is what makes OpenVLA slow, because every token means another pass through Llama 2, and OpenVLA-OFT's single pass returns 8 actions in less time than OpenVLA needs for one on every GPU. This note covers how one step of each runs, what it should cost, and how fast both run on the A100, RTX 4090 and Thor.



## 1. Background

### 1.1 One step

Every step, OpenVLA reads one camera frame at 224 × 224 together with the instruction, and outputs one action. Three stages do the work: DINOv2 and SigLIP side by side on the frame, an MLP projector, and Llama 2 7B, which reads the image tokens with the prompt and writes 7 action tokens.

<figure markdown="span">
  ![OpenVLA, 7B parameters. The camera frame goes through DINOv2 and SigLIP and an MLP projector into image tokens, and the instruction goes through the Llama tokenizer into text tokens. Llama 2 7B reads both and outputs action tokens, which a de-tokenizer turns into a 7D action: a change in position and rotation and a gripper command, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/openvla-architecture.svg){ width="100%" }
</figure>

### 1.2 Image tokens

OpenVLA reads the same frame with two encoders, DINOv2, whose features keep where things are, and SigLIP, whose features carry meaning tied to language. Both cut the frame into 14-pixel patches and hand over one feature per patch from their second-to-last layer. The two features of each patch are joined side by side, and a three-layer MLP projector maps them to Llama 2's width, so one frame becomes one image token per patch. Both encoders run in full on every frame, so seeing the scene costs two vision encoders rather than one.

<figure markdown="span">
  ![A 224 × 224 camera frame goes into two encoders side by side. DINOv2 ViT-L/14, 303M parameters, 24 layers of width 1024, gives a 16 × 16 grid of 256 features of 1024. SigLIP So400m/14, 428M parameters, 27 layers of width 1152, gives 256 features of 1152. Both come from the second-to-last layer. The two are concatenated per patch into 256 × 2176, and an MLP projector of 2176 to 8704 to 4096 to 4096, with GELU after the first two layers and 71M parameters, turns them into 256 tokens of width 4096 for Llama 2](../assets/openvla/tokens.svg){ width="100%" }
</figure>

### 1.3 Transformer

Llama 2 7B, with 6.74B parameters, reads a start token, the image tokens and the prompt as one sequence. Attention is causal everywhere, image tokens included, so each token sees only itself and the tokens before it. That is what lets Llama 2 keep the keys and values of earlier tokens in a KV cache and add new tokens one at a time.

<figure markdown="span">
  ![Llama 2 7B. 275 tokens of width 4096 go through 32 identical layers. Each layer applies RMSNorm and attention with 32 heads of 128, with rotary positions and a KV cache, and adds the result back, then applies RMSNorm and a gated MLP of 4096 to 11,008 to 4096 with SiLU and adds that back. An output layer gives 32,064 logits. Two grids show who attends to whom: in OpenVLA each token sees only itself and earlier tokens, and in OpenVLA-OFT every token sees every other](../assets/openvla/transformer.svg){ width="100%" }
</figure>

### 1.4 Action tokens

The action has 7 numbers, a change in position, a change in rotation and the gripper. Each is split into 256 bins, and the vocabulary's 256 least-used entries stand for the bins, so one action is 7 tokens. The prefill over the whole sequence gives the first, and each decode step feeds the newest token back in to give the next, always taking the most likely one. The image side runs only once, in the prefill, so the decode steps are Llama 2 alone reading its KV cache. **Each decode step still passes through all of Llama 2 for a single token**, which is what section 3 comes back to.

<figure markdown="span">
  ![Prefill: 275 tokens in one pass, a start token, 256 image tokens and 18 prompt tokens for "In: What action should the robot take to pick up the apple? Out:". Llama 2 7B, 32 layers, reads them and outputs action token 1. Six decode steps, each feeding the newest token back in and reading the KV cache, give tokens 2 to 7. De-tokenize: each token is one of 256 bins, drawn for Δx, Δy, Δz, Δroll, Δpitch, Δyaw and the gripper, and the bin's center, scaled to that dimension's range in the training data, becomes the command](../assets/openvla/action-tokens.svg){ width="100%" }
</figure>

### 1.5 OpenVLA-OFT

OpenVLA-OFT keeps OpenVLA's encoders, projector and Llama 2 7B and fine-tunes them with low-rank adapters, which are merged into the weights afterward, so the backbone keeps its shape and its cost per token. What changes is what goes in and what comes out. The released checkpoints are fine-tuned on the LIBERO simulation benchmark.

More goes in. A workspace camera and a wrist camera each go through both encoders and the projector, and an MLP turns the robot's state into one more token. After the prompt come empty action slots, one for each number of the chunk, with their embeddings set to zero. Attention runs both ways instead of causally, so every slot sees every other and all of them come out of a single pass, with no decoding. An MLP head with 151M parameters turns the slot outputs into continuous actions. It is trained with an L1 loss, so there are no bins and no denoising, and the robot runs the whole chunk before the next step. The new inputs and the head bring the model to 7.71B parameters, against OpenVLA's 7.54B.

<figure markdown="span">
  ![OpenVLA-OFT. A workspace camera and a wrist camera, both 224 × 224, each go through DINOv2, SigLIP and the projector on their own and give 256 tokens each. The robot state, 8 numbers, goes through an MLP of 8 to 4096 to 4096 into 1 token. One pass reads 589 tokens: a start token, 256 workspace and 256 wrist tokens, the state token, 18 prompt tokens, 56 empty action slots for 8 actions of 7, set to zero, and a stop token. Llama 2 7B attends both ways, and the 56 slot outputs, regrouped as 8 rows of 7 × 4096, go through an MLP head of 28,672 to 4096 to 7 with 2 residual blocks of 4096 and ReLU, giving 8 actions of 7 numbers](../assets/openvla/oft.svg){ width="100%" }
</figure>



## 2. Theoretical cost

### 2.1 FLOPs

The released code runs the image side once per step. Then OpenVLA runs Llama 2 over 275 tokens and 6 decode steps, and OpenVLA-OFT runs it once over 589 tokens:

| Stage | OpenVLA | OpenVLA-OFT |
|---|---|---|
| DINOv2 and SigLIP | 384 G | 767 G |
| Projector | 37 G | 73 G |
| Llama 2 7B, one pass | 3,674 G | 7,965 G |
| Llama 2 7B, 6 decode steps | 80 G | none |
| Action head | none | 2 G |
| Total per step | 4.17 T | 8.81 T |
| Per action | 4.17 T | 1.10 T |

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and computing masked attention in full
    - DINOv2 ViT-L/14 at 224, 261 tokens (256 patches, a class token and 4 registers), 24 layers of width 1024 and MLP 4096: $24 \times (2 \times 261 \times 12 \times 1024^2 + 4 \times 261^2 \times 1024) + 2 \times 256 \times 588 \times 1024 \approx 164.6$ GFLOPs
    - SigLIP So400m/14 at 224, 256 tokens, 27 layers of width 1152 and MLP 4304: $27 \times (2 \times 256 \times (4 \times 1152^2 + 2 \times 1152 \times 4304) + 4 \times 256^2 \times 1152) + 2 \times 256 \times 588 \times 1152 \approx 219.0$ GFLOPs
    - Projector, per camera: $2 \times 256 \times (2176 \times 8704 + 8704 \times 4096 + 4096^2) \approx 36.5$ GFLOPs. OpenVLA-OFT's state MLP adds 0.03
    - Llama 2 7B over $N$ tokens: $2 P_\text{blocks} N + 4LN^2D + 2N \times 4096 \times 32{,}064$, with $P_\text{blocks} \approx 6.48$B in the 32 layers, $L = 32$ and $D = 4096$. The last term is the output layer at every position
    - OpenVLA at $N = 275$: $3{,}561.8 + 39.7 + 72.2 \approx 3{,}673.7$ GFLOPs
    - OpenVLA-OFT at $N = 589$: $7{,}628.7 + 181.9 + 154.7 \approx 7{,}965.3$ GFLOPs
    - Decode step with $n$ tokens in view, 276 to 281: $2 \times 6.48\text{B} + 2 \times 4096 \times 32{,}064 + 4 \times 32 \times n \times 4096 \approx 13.36$ GFLOPs, $6 \times 13.36 \approx 80.2$ for all six
    - Action head over 8 rows: $2 \times 8 \times (28{,}672 \times 4096 + 2 \times 4096^2 + 4096 \times 7) \approx 2.4$ GFLOPs
    - Totals: OpenVLA $164.6 + 219.0 + 36.5 + 3{,}673.7 + 80.2 \approx 4{,}174$ GFLOPs. OpenVLA-OFT $2 \times (164.6 + 219.0 + 36.5) + 7{,}965.3 + 2.4 \approx 8{,}808$ GFLOPs, $8{,}808 \div 8 \approx 1{,}101$ per action
    - Parameters from the same shapes: DINOv2 303.2M, SigLIP 427.7M, 15.2M of it an attention-pooling head that never runs, projector 71.4M and Llama 2 7B 6,738.9M, 7.54B in all. OpenVLA-OFT adds 16.8M in the state MLP and 151.1M in the action head, 7.71B

### 2.2 Bytes and intensity

Both run in BF16. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does.

| | AI | A100 (153) | RTX 4090 (164) | Thor (945) |
|---|---|---|---|---|
| OpenVLA, encoders and prefill | 209 | compute-bound | compute-bound | memory-bound |
| OpenVLA, 6 decode steps | 1 | memory-bound | memory-bound | memory-bound |
| **OpenVLA, whole step** | **42** | **memory-bound** | **memory-bound** | **memory-bound** |
| **OpenVLA-OFT, whole step** | **330** | **compute-bound** | **compute-bound** | **memory-bound** |

??? note "Derivation: bytes and intensity"
    - Weights in BF16: the two encoders without SigLIP's unused pooling head, $715.6\text{M} \times 2 \approx 1.43$ GB, the projector 0.14 GB, and Llama 2's layers and output layer $6.61\text{B} \times 2 \approx 13.2$ GB. Only one row of the embedding table is read per token. OpenVLA-OFT adds 0.03 GB for the state MLP and 0.30 GB for the action head
    - OpenVLA weight traffic: $1.43 + 0.14 + 13.2 \approx 14.8$ GB for the encoders and prefill, then 13.2 GB per decode step, $14.8 + 6 \times 13.2 \approx 94$ GB per step
    - OpenVLA-OFT weight traffic: $2 \times 1.43 + 0.14 + 0.03 + 13.2 + 0.30 \approx 16.6$ GB
    - Llama 2 activations per layer over $N$ tokens: 29 reads or writes of $N \times 4096$ (the two RMSNorms' inputs and outputs, Q, K and V before and after the rotary embedding, the attention's inputs and output, the output projection and the two residual adds) and 8 of $N \times 11{,}008$ (the gate and up projections, SiLU, their product and the down projection's input). With fused attention the scores never reach memory. In BF16: 114 MB per layer and 3.64 GB in all at $N = 275$, 244 MB and 7.80 GB at $N = 589$
    - Encoder activations per camera: each layer's inputs and outputs read or written once, 22 reads or writes of $N \times$ width and 4 of $N \times$ MLP width, 0.49 GB in DINOv2 and 0.59 GB in SigLIP, 1.08 GB. The projector adds 0.03 GB per camera
    - Logits: 275 or 589 rows of 32,064, written in BF16 and copied to FP32, 0.07 and 0.15 GB
    - Decode step: 13.2 GB of weights, about 278 cached tokens of 524 KB, 0.15 GB, and a few MB of activations, 13.37 GB, $6 \times 13.37 \approx 80.2$ GB
    - Totals: OpenVLA encoders and prefill $14.79 + 1.08 + 0.03 + 3.64 + 0.07 \approx 19.6$ GB, whole step $19.6 + 80.2 = 99.8$ GB. OpenVLA-OFT $16.56 + 2.15 + 0.06 + 7.80 + 0.15 \approx 26.7$ GB
    - Intensity: $4{,}094 \div 19.6 \approx 209$, $80.2 \div 80.2 \approx 1$, $4{,}174 \div 99.8 \approx 42$ and $8{,}808 \div 26.7 \approx 330$ FLOP/byte. Per action, $99.8 \div (26.7 \div 8) \approx 30\times$
    - BF16 peaks: A100 312 TFLOPS and 2,039 GB/s, RTX 4090 165.2 and 1,008, Thor 258 and 273. Ridge points 153, 164 and 945
    - Roofline time per OpenVLA step, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for the encoders and prefill, plus the same for the decode steps: A100 $13.1 + 39.3 \approx 52$ ms, RTX 4090 $24.8 + 79.6 \approx 104$ ms, Thor $71.8 + 293.8 \approx 366$ ms. The encoders and prefill are set by compute on the A100 and 4090, everything else by bandwidth
    - Roofline time per OpenVLA-OFT step: A100 $8.81\text{ T} \div 312 \approx 28.2$ ms, RTX 4090 $8.81 \div 165.2 \approx 53.3$ ms, Thor $26.7\text{ GB} \div 273 \approx 97.9$ ms. Per action 3.5, 6.7 and 12.2 ms, against 52, 104 and 366



## 3. Profiling

### 3.1 Setup

- **Inputs:** random camera frames at 224 × 224, one for OpenVLA and two for OpenVLA-OFT, a random robot state for OpenVLA-OFT, and the prompt for "pick up the apple". The frames are already on the GPU, so preprocessing is not included.
- **One step:** for OpenVLA, both encoders, a prefill over 275 tokens and 6 decode steps. For OpenVLA-OFT, both encoders on both frames, one pass over 589 tokens and the action head.
- **Timing:** batch 1, 20 warmup steps, then the median of 1,000, with the whole step captured as one CUDA graph.

### 3.2 Roofline vs measured

One step's roofline time from section 2.2, against its measured time. The vision encoder is DINOv2, SigLIP and the projector, with the robot state's MLP in OpenVLA-OFT. The language model is every pass through Llama 2. The action part is the output layer that picks each token in OpenVLA, and the MLP head in OpenVLA-OFT:

<figure markdown="span">
  ![Time per step in two panels on the same axis, with the roofline next to the measured time per GPU. The measured bars are split into vision encoder, language model and action. OpenVLA, 1 action: A100 roofline 52.5 ms, measured 114 ms, of which 6.6 ms vision encoder, 106 ms language model and 1.5 ms action. RTX 4090 roofline 104 ms, measured 141 ms, of which 6.0, 133 and 2.4 ms. Thor roofline 366 ms, measured 457 ms, of which 13.1, 435 and 8.2 ms. OpenVLA-OFT, 8 actions: A100 roofline 28.2 ms, measured 61.0 ms, of which 13.5, 47.0 and 0.4 ms. RTX 4090 roofline 53.3 ms, measured 75.8 ms, of which 12.8, 62.5 and 0.5 ms. Thor roofline 97.8 ms, measured 180 ms, of which 25.3, 153 and 1.5 ms](../assets/openvla/ideal-vs-measured.svg){ width="100%" }
</figure>

Llama 2 takes almost all of OpenVLA's step, and the vision encoder and the action part are small beside it. Writing the action one token at a time is what makes it slow, because each decode step passes through all of Llama 2 again for a single token. OpenVLA-OFT removes that loop, so one pass and a small action head give a whole chunk of actions in less time than OpenVLA needs for one. **Thor gains the most**, because it has the least memory bandwidth, so decoding costs it more than the other GPUs.

### 3.3 Utilization over time

The first figure is one step of OpenVLA and the second one step of OpenVLA-OFT, both with CUDA graphs. Each bar is a kernel or a run of very short ones: width is its run time and color its block. Its height is its estimated share of peak FLOP/s in the top strip of each GPU and of peak DRAM bandwidth in the bottom one. Gaps are time with no kernel running. The number above each section is its average, and the one on the right is the whole step's.

**One OpenVLA step:** both encoders, the prefill and 6 decode steps, for 1 action.

<figure markdown="span">
  ![One OpenVLA step per GPU, drawn as bars as long as each kernel ran, colored by block, in one strip of each kernel's share of peak FLOP/s and one of its share of peak DRAM bandwidth. A short vision encoder section comes first, then the prefill, then 6 decode steps, each ending in a sliver of action kernels. A100: 116.8 ms, peak FLOP/s vision encoder 20%, language model 11%, 11% on average, and peak DRAM bandwidth 20%, 46%, 44% on average. RTX 4090: 142.7 ms, FLOP/s 42%, 17%, 18% on average, DRAM 44%, 74%, 72% on average. Thor: 460.9 ms, FLOP/s 12%, 3%, 4% on average, DRAM 74%, 81%, 82% on average](../assets/openvla/timeline-openvla.svg){ width="100%" }
</figure>

OpenVLA's step is **waiting on memory**, because each decode step reads all of Llama 2's weights to write one token, so bandwidth sets the speed. The A100 gets little out of its extra bandwidth, since between the weight reads it runs many kernels too small to fill it, which leave it mostly empty.

**One OpenVLA-OFT step:** both encoders on two cameras, one pass and the action head, for 8 actions.

<figure markdown="span">
  ![One OpenVLA-OFT step per GPU, drawn the same way. The vision encoder runs on both cameras, then Llama 2's single pass fills the rest, and the action head is a sliver at the end. A100: 61.8 ms, peak FLOP/s vision encoder 20%, language model 54%, 46% on average, and peak DRAM bandwidth 20%, 30%, 28% on average. RTX 4090: 75.6 ms, FLOP/s 41%, 79%, 71% on average, DRAM 42%, 37%, 37% on average. Thor: 181.5 ms, FLOP/s 13%, 20%, 19% on average, DRAM 74%, 61%, 63% on average](../assets/openvla/timeline-oft.svg){ width="100%" }
</figure>

Without decoding, compute matters more. A single pass over many tokens gives the GPU plenty to do at once, so the language model is well used. **The vision encoder is the weak spot on the A100 and 4090**, because each camera runs alone and its kernels are too small for a large GPU. On Thor it is the other way round, and the vision encoder moves data closer to Thor's limit than the language model does.
