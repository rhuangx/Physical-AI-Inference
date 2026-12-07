---
title: "OpenVLA"
---

# OpenVLA { .note-title }

## Foreword

[OpenVLA](https://arxiv.org/pdf/2406.09246) brought RT-2's recipe into the open: a 7.5B VLA built on a pretrained vision-language model and trained on 970k episodes from the Open X-Embodiment datasets. Two vision encoders, DINOv2 and SigLIP, read the camera frame, and Llama 2 7B writes each action as 7 tokens, one at a time. [OpenVLA-OFT](https://arxiv.org/pdf/2502.19645) fine-tunes the same model to read two cameras and the robot's state and to output a chunk of 8 continuous actions in a single pass. This note covers how one step of each runs, what it should cost, and how fast both run on the A100, RTX 4090 and Thor.

- **Result:** one OpenVLA step takes 114 ms on the A100, 141 ms on the RTX 4090 and 457 ms on Thor for 1 action, 2.2×, 1.4× and 1.2× its roofline time. The language model is over 90% of it, and its 6 decode steps alone are 65 to 78%. One OpenVLA-OFT step takes 61, 76 and 180 ms for 8 actions, so 15 to 20× less time per action.
- **What to do:** drop the decode steps. OpenVLA-OFT does it with a single pass and a small action head. For OpenVLA itself memory bandwidth matters most, so the A100 beats the 4090, but only by 1.24× with twice the bandwidth. Run the step as one CUDA graph: without one, OpenVLA is 1.6 to 1.8× slower on the A100 and 4090 and OpenVLA-OFT 1.3 to 1.4×. On Thor it makes almost no difference.



## 1. Background

### 1.1 One step

Every step, OpenVLA reads one camera frame at 224 × 224 together with the instruction, and outputs one action. Three stages do the work: DINOv2 and SigLIP side by side on the frame, an MLP projector, and Llama 2 7B, which reads the image tokens with the prompt and writes 7 action tokens.

<figure markdown="span">
  ![OpenVLA, 7B parameters. The camera frame goes through DINOv2 and SigLIP and an MLP projector into image tokens, and the instruction goes through the Llama tokenizer into text tokens. Llama 2 7B reads both and outputs action tokens, which a de-tokenizer turns into a 7D action: a change in position and rotation and a gripper command, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/openvla-architecture.svg){ width="100%" }
</figure>

### 1.2 Image tokens

<figure markdown="span">
  ![A 224 × 224 camera frame goes into two encoders side by side. DINOv2 ViT-L/14, 303M parameters, 24 layers of width 1024, gives a 16 × 16 grid of 256 features of 1024. SigLIP So400m/14, 428M parameters, 27 layers of width 1152, gives 256 features of 1152. Both come from the second-to-last layer. The two are concatenated per patch into 256 × 2176, and an MLP projector of 2176 to 8704 to 4096 to 4096, with GELU after the first two layers and 71M parameters, turns them into 256 tokens of width 4096 for Llama 2](../assets/openvla/tokens.svg){ width="100%" }
</figure>

- **Two encoders read the same frame:** DINOv2 ViT-L/14 with 303M parameters, whose features keep where things are, and SigLIP So400m/14 with 428M, whose features carry meaning tied to language. Each cuts the frame into a 16 × 16 grid of 14-pixel patches, 256 tokens. DINOv2 also carries a class token and 4 register tokens, which are dropped at the end.
- **The features come from the second-to-last layer** of each. DINOv2 gives 1024 numbers per patch and SigLIP 1152, concatenated into 2176 per patch.
- **A three-layer MLP** of 2176 → 8704 → 4096 → 4096 with GELU, 71M parameters, maps each patch to Llama 2's width. One frame becomes 256 image tokens.

### 1.3 Transformer

<figure markdown="span">
  ![Llama 2 7B. 275 tokens of width 4096 go through 32 identical layers. Each layer applies RMSNorm and attention with 32 heads of 128, with rotary positions and a KV cache, and adds the result back, then applies RMSNorm and a gated MLP of 4096 to 11,008 to 4096 with SiLU and adds that back. An output layer gives 32,064 logits. Two grids show who attends to whom: in OpenVLA each token sees only itself and earlier tokens, and in OpenVLA-OFT every token sees every other](../assets/openvla/transformer.svg){ width="100%" }
</figure>

- **Llama 2 7B** has 32 layers of width 4096, with 32 attention heads of 128 and a gated MLP of 11,008. Its vocabulary is padded to 32,064 entries, 6.74B parameters in all.
- **It reads 275 tokens:** a start token, the 256 image tokens and 18 prompt tokens. The prompt is "In: What action should the robot take to pick up the apple? Out:" with an empty token at the end.
- **Attention is causal everywhere,** so each token sees only itself and the tokens before it, image tokens included.

### 1.4 Action tokens

<figure markdown="span">
  ![Prefill: 275 tokens in one pass, a start token, 256 image tokens and 18 prompt tokens for "In: What action should the robot take to pick up the apple? Out:". Llama 2 7B, 32 layers, reads them and outputs action token 1. Six decode steps, each feeding the newest token back in and reading the KV cache, give tokens 2 to 7. De-tokenize: each token is one of 256 bins, drawn for Δx, Δy, Δz, Δroll, Δpitch, Δyaw and the gripper, and the bin's center, scaled to that dimension's range in the training data, becomes the command](../assets/openvla/action-tokens.svg){ width="100%" }
</figure>

- **One token per action dimension.** The 7 numbers are a change in position, a change in rotation and the gripper. Each is split into 256 bins, and the vocabulary's 256 least-used entries stand for the bins. The bin's center is then scaled to the dimension's 1st to 99th percentile in the training data, except for the gripper, which is used as it is.
- **The tokens come out one at a time.** The prefill gives the first, and 6 decode steps give the rest, each one feeding the newest token back in. Each takes the most likely token.
- **The image side runs once,** in the prefill. The decode steps run Llama 2 alone, with the KV cache holding the keys and values of every earlier token.

### 1.5 OpenVLA-OFT

OpenVLA-OFT keeps OpenVLA's encoders, projector and Llama 2 7B and fine-tunes them with low-rank adapters, which are merged into the weights afterward, so the backbone keeps its shape and its cost per token. What changes is what goes in and what comes out. The released checkpoints are fine-tuned on the LIBERO simulation benchmark.

<figure markdown="span">
  ![OpenVLA-OFT. A workspace camera and a wrist camera, both 224 × 224, each go through DINOv2, SigLIP and the projector on their own and give 256 tokens each. The robot state, 8 numbers, goes through an MLP of 8 to 4096 to 4096 into 1 token. One pass reads 589 tokens: a start token, 256 workspace and 256 wrist tokens, the state token, 18 prompt tokens, 56 empty action slots for 8 actions of 7, set to zero, and a stop token. Llama 2 7B attends both ways, and the 56 slot outputs, regrouped as 8 rows of 7 × 4096, go through an MLP head of 28,672 to 4096 to 7 with 2 residual blocks of 4096 and ReLU, giving 8 actions of 7 numbers](../assets/openvla/oft.svg){ width="100%" }
</figure>

- **More goes in.** A workspace camera and a wrist camera each go through both encoders and the projector, 512 image tokens, and an MLP of 8 → 4096 → 4096 turns the robot's state into 1 more. After the prompt come 56 empty action slots, 8 actions of 7 numbers with their embeddings set to zero, and a stop token, 589 tokens in all.
- **One pass, no decoding.** Attention runs both ways instead of causally, so every slot sees every other, and all 56 outputs come from a single pass.
- **An MLP head outputs continuous actions.** It reads the 56 outputs as 8 rows of 7 × 4096 = 28,672 numbers and turns each row into one action, through a layer to 4096, 2 residual blocks with ReLU and a final layer to 7. It has 151M parameters and is trained with an L1 loss, so there are no bins and no denoising. The robot runs all 8 actions before the next step.

| | OpenVLA | OpenVLA-OFT |
|---|---|---|
| Cameras | 1 | 2, plus the robot state |
| Tokens into Llama 2 | 275 | 589 |
| Passes through Llama 2 | 1 prefill and 6 decode steps | 1 |
| Output | 7 tokens of 256 bins | 8 × 7 continuous numbers |
| Actions per step | 1 | 8 |
| Parameters | 7.54B | 7.71B |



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

- **Llama 2's pass is 88% of OpenVLA's work and 90% of OpenVLA-OFT's.** The image side is about 10% in both.
- **The 6 decode steps are only 2% of OpenVLA's FLOPs,** but section 2.2 shows they move most of its bytes.
- **OpenVLA-OFT does 2.1× the work of an OpenVLA step,** but for 8 actions instead of 1, so 3.8× less per action.
- **Both pay for work the actions never use.** Llama 2's output layer turns every position into 32,064 logits, though OpenVLA uses only the last and OpenVLA-OFT none, 72 G and 155 G. And each encoder runs its last layer, whose output is dropped, 15 G per camera.

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and computing masked attention in full
    - DINOv2 ViT-L/14 at 224, 261 tokens (256 patches, a class token and 4 registers), 24 layers of width 1024 and MLP 4096: $24 \times (2 \times 261 \times 12 \times 1024^2 + 4 \times 261^2 \times 1024) + 2 \times 256 \times 588 \times 1024 \approx 164.6$ GFLOPs
    - SigLIP So400m/14 at 224, 256 tokens, 27 layers of width 1152 and MLP 4304: $27 \times (2 \times 256 \times (4 \times 1152^2 + 2 \times 1152 \times 4304) + 4 \times 256^2 \times 1152) + 2 \times 256 \times 588 \times 1152 \approx 219.0$ GFLOPs
    - Unused last layers: 6.8 GFLOPs in DINOv2 and 8.1 in SigLIP, 15 per camera
    - Projector, per camera: $2 \times 256 \times (2176 \times 8704 + 8704 \times 4096 + 4096^2) \approx 36.5$ GFLOPs. OpenVLA-OFT's state MLP adds 0.03
    - Llama 2 7B over $N$ tokens: $2 P_\text{blocks} N + 4LN^2D + 2N \times 4096 \times 32{,}064$, with $P_\text{blocks} \approx 6.48$B in the 32 layers, $L = 32$ and $D = 4096$. The last term is the output layer at every position
    - OpenVLA at $N = 275$: $3{,}561.8 + 39.7 + 72.2 \approx 3{,}673.7$ GFLOPs
    - OpenVLA-OFT at $N = 589$: $7{,}628.7 + 181.9 + 154.7 \approx 7{,}965.3$ GFLOPs
    - Decode step with $n$ tokens in view, 276 to 281: $2 \times 6.48\text{B} + 2 \times 4096 \times 32{,}064 + 4 \times 32 \times n \times 4096 \approx 13.36$ GFLOPs, $6 \times 13.36 \approx 80.2$ for all six
    - Action head over 8 rows: $2 \times 8 \times (28{,}672 \times 4096 + 2 \times 4096^2 + 4096 \times 7) \approx 2.4$ GFLOPs
    - Totals: OpenVLA $164.6 + 219.0 + 36.5 + 3{,}673.7 + 80.2 \approx 4{,}174$ GFLOPs. OpenVLA-OFT $2 \times (164.6 + 219.0 + 36.5) + 7{,}965.3 + 2.4 \approx 8{,}808$ GFLOPs, $8{,}808 \div 8 \approx 1{,}101$ per action, and $4{,}174 \div 1{,}101 \approx 3.8\times$
    - Parameters from the same shapes: DINOv2 303.2M, SigLIP 427.7M, 15.2M of it an attention-pooling head that never runs, projector 71.4M and Llama 2 7B 6,738.9M, 7.54B in all. OpenVLA-OFT adds 16.8M in the state MLP and 151.1M in the action head, 7.71B

### 2.2 Bytes and intensity

Both run in BF16. Every pass through Llama 2 reads its 13.2 GB of weights, so OpenVLA's prefill and 6 decode steps read 94 GB of weights per action. OpenVLA-OFT reads its 15.1 GB once, and the encoders' 1.4 GB a second time for its second camera. The activations add 4.8 GB in OpenVLA's prefill and 10.2 GB in OpenVLA-OFT's pass, most of it Llama 2's MLP and residual stream over 275 or 589 tokens.

$$
I_{\text{OpenVLA}} \approx \frac{4.17\text{ TFLOPs}}{99.8\text{ GB}} \approx 42 \text{ FLOP/byte} \qquad I_{\text{OFT}} \approx \frac{8.81\text{ TFLOPs}}{26.7\text{ GB}} \approx 330 \text{ FLOP/byte}
$$

OpenVLA is below the BF16 ridge point of the A100 (153), the RTX 4090 (164) and Thor (945), so **an OpenVLA step is memory-bound**. The decode steps make it so: they move 80% of the bytes for 2% of the FLOPs, at 1 FLOP/byte. The encoders and prefill alone reach 209 FLOP/byte, above the ridge on the A100 and 4090.

**An OpenVLA-OFT step is compute-bound on the A100 and 4090,** since it has no decode steps, and memory-bound on Thor. Per action it moves 30× fewer bytes than OpenVLA, 3.3 GB against 99.8 GB.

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

This section measures OpenVLA and OpenVLA-OFT on the A100, RTX 4090 and Thor in PyTorch, version 2.5.1 on the first two and 2.13 on Thor.

### 3.1 Setup

- **Models:** the released openvla-7b weights, and the OpenVLA-OFT checkpoint fine-tuned on all four LIBERO suites, both in BF16 with fused attention.
- **Inputs:** random camera frames at 224 × 224, one for OpenVLA and two for OpenVLA-OFT, a random robot state for OpenVLA-OFT, and the prompt for "pick up the apple". The frames are already on the GPU, so preprocessing is not included.
- **One step:** for OpenVLA, both encoders, a prefill over 275 tokens and 6 decode steps. For OpenVLA-OFT, both encoders on both frames, one pass over 589 tokens and the action head.
- **Timing:** batch 1, 20 warmup steps, then the median of 1,000, with the whole step captured as one CUDA graph.

Without CUDA graphs, an OpenVLA step took 210 ms on the A100 and 219 ms on the 4090, 1.8 and 1.6× slower, and an OpenVLA-OFT step 85 and 101 ms, 1.4 and 1.3× slower. On Thor they took 462 and 182 ms, about 1% slower.

### 3.2 Roofline vs measured

One step's roofline time from section 2.2, against its measured time. The vision encoder is DINOv2, SigLIP and the projector, with the robot state's MLP in OpenVLA-OFT. The language model is every pass through Llama 2. The action part is the output layer that picks each token in OpenVLA, and the MLP head in OpenVLA-OFT:

<figure markdown="span">
  ![Time per step in two panels on the same axis, with the roofline next to the measured time per GPU. The measured bars are split into vision encoder, language model and action. OpenVLA, 1 action: A100 roofline 52.5 ms, measured 114 ms, of which 6.6 ms vision encoder, 106 ms language model and 1.5 ms action. RTX 4090 roofline 104 ms, measured 141 ms, of which 6.0, 133 and 2.4 ms. Thor roofline 366 ms, measured 457 ms, of which 13.1, 435 and 8.2 ms. OpenVLA-OFT, 8 actions: A100 roofline 28.2 ms, measured 61.0 ms, of which 13.5, 47.0 and 0.4 ms. RTX 4090 roofline 53.3 ms, measured 75.8 ms, of which 12.8, 62.5 and 0.5 ms. Thor roofline 97.8 ms, measured 180 ms, of which 25.3, 153 and 1.5 ms](../assets/openvla/ideal-vs-measured.svg){ width="100%" }
</figure>

- **The language model takes most of both steps.** In OpenVLA it takes 106 ms on the A100, 133 ms on the 4090 and 435 ms on Thor, and in OpenVLA-OFT 47, 62 and 153 ms.
- **The vision encoder takes 6 to 7 ms per camera on the A100 and 4090 and 13 ms on Thor,** and twice that for OpenVLA-OFT's two. The action part takes at most 2% of a step.
- **The A100 is furthest from its roofline,** at 2.2× for both models, against 1.4× on the 4090. It is only 1.24× faster than the 4090, with twice the bandwidth and 1.9× the peak FLOPS. Thor is at 1.2× for OpenVLA and 1.8× for OpenVLA-OFT.
- **Per action, OpenVLA-OFT is 15× faster on the A100 and 4090 and 20× on Thor,** at 7.6, 9.5 and 22 ms. Thor's memory bandwidth is the lowest, so it gains the most from dropping the decode steps.

### 3.3 Utilization over time

One step with CUDA graphs. Each bar is a kernel or a run of very short ones: width is its run time, height its share of peak FLOPS or DRAM bandwidth, whichever is higher, and color its block. Gaps are time with no kernel running. The number above each section is its average, and the one on the right is the whole step's.

<figure markdown="span">
  ![One OpenVLA step per GPU, drawn as bars as long as each kernel ran and as tall as its share of peak FLOPS or DRAM bandwidth, colored by block, plus one enlarged decode step. A short vision encoder section comes first, then the prefill, then 6 decode steps, each ending in a sliver of action kernels. A100: 117.7 ms, 11,657 kernels, vision encoder 25%, language model 50%, 48% on average. RTX 4090: 142.8 ms, 11,693 kernels, vision encoder 51%, language model 79%, 77% on average. Thor: 460.9 ms, 12,766 kernels, vision encoder 74%, language model 81%, 82% on average](../assets/openvla/timeline-openvla.svg){ width="100%" }
</figure>

- **OpenVLA averages 48% of the A100's limit, 77% of the 4090's and 82% of Thor's.** Its decode steps read data at 55%, 83% and 85% of peak bandwidth.
- **A step is 11,700 to 12,800 kernels,** and more than 80% of them are in the decode steps. Between the matmuls that stream the weights run many tiny kernels that move almost nothing.

<figure markdown="span">
  ![One OpenVLA-OFT step per GPU, drawn the same way, plus one enlarged transformer layer. The vision encoder runs on both cameras, then Llama 2's single pass fills the rest with long, tall matmul bars, and the action head is a sliver at the end. A100: 63.2 ms, 2,853 kernels, vision encoder 25%, language model 67%, 55% on average. RTX 4090: 75.6 ms, 2,866 kernels, vision encoder 50%, language model 89%, 80% on average. Thor: 181.5 ms, 2,765 kernels, vision encoder 74%, language model 61%, 63% on average](../assets/openvla/timeline-oft.svg){ width="100%" }
</figure>

- **OpenVLA-OFT averages 55% on the A100, 80% on the 4090 and 63% on Thor,** with a quarter of the kernels. Llama 2's single pass over 589 tokens reaches 67%, 89% and 61%.
- **On the A100 and 4090 the vision encoder is the weakest large block in both models,** at 25% and about 50%. Its matmuls have only about 260 rows. Thor fills more of itself with them, 74%.

### 3.4 Where the time goes

<figure markdown="span">
  ![Time per step with CUDA graphs, split into vision encoder, language model, action and time with no kernel running. OpenVLA: A100 6.70, 108, 1.54 and 0 ms, 116 ms in all, RTX 4090 6.03, 133, 2.45 and 0.03 ms, 141 ms, Thor 13.2, 439, 8.27 and 0.77 ms, 461 ms. OpenVLA-OFT: A100 13.6, 47.3, 0.39 and 0 ms, 61.3 ms, RTX 4090 12.5, 60.9, 0.45 and 1.46 ms, 75.3 ms, Thor 25.6, 154, 1.51 and 0 ms, 181 ms](../assets/openvla/time-by-block.svg){ width="100%" }
</figure>

- **In OpenVLA the language model takes 93 to 95% of the step,** the vision encoder 3 to 6% and the action part 1 to 2%. The 6 decode steps take 65% of the A100's step, 71% of the 4090's and 78% of Thor's, for 2% of the FLOPs. The prefill takes 28%, 23% and 18%.
- **In OpenVLA-OFT the language model takes 77 to 85%,** the vision encoder 14 to 22% and the action head under 1%. The head replaces 6 decode steps of 75 ms on the A100 and 360 ms on Thor with 0.4 and 1.5 ms.
- **So decoding is what makes OpenVLA slow.** Once it is gone, Llama 2's single pass is the block to fix, and on the A100 and Thor it runs at about two thirds of the limit.
