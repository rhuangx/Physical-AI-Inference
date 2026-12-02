---
title: "Vision Encoders"
---

# Vision Encoders { .note-title }

## Foreword

A VLA's first job is to see. A vision encoder turns each camera image into tokens the language model can read. This note covers what a vision encoder is, how it runs in tensor shapes, and how fast it runs on the A100, RTX 4090 and Thor.



## 1. Background

### 1.1 ViT vs CNN

A CNN builds up its view of the image slowly: each layer looks at a small window, so two distant parts of the image only meet after many layers. A [vision transformer (ViT)](https://cameronrwolfe.substack.com/p/vision-transformers){ target="_blank" } lets every patch see the whole image from the first layer. When pretrained on very large datasets it beats CNNs on accuracy. With less data, CNNs still win.

<figure markdown="span">
  ![Left: a CNN passes the image through Conv 1, 2 and 3, each looking at a small window, then an MLP. Right: a Vision Transformer cuts the image into patches, projects each to a token, adds a summary token, runs L transformer blocks (LayerNorm, multi-head attention, LayerNorm, MLP, each with a skip connection), and an MLP head outputs the class](../assets/vision-encoders/cnn-vs-vit.svg){ width="85%" }
</figure>

### 1.2 Patchify

ViT-B/16 turns a 224 × 224 image into tokens with patch size $p = 16$ and width $D = 768$:

<figure markdown="span">
  ![Patchify in five steps: a [3, 224, 224] image is cut into 196 patches of [3, 16, 16], flattened to [196, 768], projected by a learned [768, 768] matrix to [196, 768] patch embeddings, given a class token to make [197, 768], and added to a learned [197, 768] position table to give the final [197, 768] tokens](../assets/vision-encoders/patchify.svg){ width="100%" }
</figure>

The class token is where the classifier reads its answer. The position table tells the model where each patch came from, since attention treats tokens as an unordered set. In general:

$$
N = \frac{H}{p} \cdot \frac{W}{p}
$$

### 1.3 The encoder block

Each block mixes information across tokens with attention, then processes each token on its own with an MLP:

<figure markdown="span">
  ![One ViT-B/16 encoder block. Attention: the [197, 768] block input is normalized and projected by W_Q, W_K and W_V into Q, K and V, each [197, 768]. Q times K transpose over the square root of 64, then softmax, gives [12, 197, 197] attention scores for 12 heads of 64. Weighting V and concatenating the heads gives [197, 768], and W_O [768, 768] projects it to the attention output, which a skip connection adds back to the input. MLP: the result is normalized and expanded to [197, 3072] with GELU, projected back down to [197, 768], and added to its input by a second skip connection, giving the [197, 768] block output. The block repeats 12 times](../assets/vision-encoders/encoder-block.svg){ width="100%" }
</figure>

In short:

$$
X \leftarrow X + \text{Attention}(\text{Norm}(X))
\qquad
X \leftarrow X + \text{MLP}(\text{Norm}(X))
$$

Every token sees every other token, so the encoder processes all 197 in a single pass, with no token-by-token loop.

### 1.4 ViT output

A classifier reads only the class token. A VLA keeps all 196 patch tokens, because grasping needs to know *where* things are, and a projector maps them to the language model's width $D_\text{LM}$:

<figure markdown="span">
  ![The [197, 768] encoder output splits two ways. An image classifier takes the [1, 768] class token and passes it through an MLP head to get a class label. A VLA drops the class token, projects the [196, 768] patch tokens to [196, D_LM] image tokens, and puts them in front of the M prompt tokens, giving a [196 + M, D_LM] language model input](../assets/vision-encoders/to-language-model.svg){ width="100%" }
</figure>

$M$ is the number of prompt tokens. The language model then reads the image tokens like any other tokens.

### 1.5 How they learn

[CLIP](https://openai.com/index/clip/){ target="_blank" } and [SigLIP](https://arxiv.org/pdf/2303.15343){ target="_blank" } learn from image–caption pairs. [DINOv2](https://ai.meta.com/blog/dino-v2-computer-vision-self-supervised-learning/){ target="_blank" } learns from images alone.

<figure markdown="span">
  ![CLIP and DINO training. CLIP: an image and its caption, A robot., are each tokenized and encoded, and a contrastive loss pulls the matching image and caption together. DINO: the full image goes to a teacher and a crop of it goes to a student, the teacher is an exponential moving average (e.m.a.) of the student, and a cross-entropy loss makes the student's output match the teacher's](../assets/vision-encoders/training-objectives.svg){ width="100%" }
</figure>

<div class="nowrap-second" markdown>

| Model | From | Training data and loss | Strengths |
|---|---|---|---|
| CLIP | OpenAI, 2021 | Image–caption pairs with bidirectional softmax loss | Zero-shot classification and image–text retrieval |
| SigLIP | Google, 2023 | Image–caption pairs with per-pair sigmoid loss | Image–text retrieval and scalable training |
| DINOv2 | Meta, 2023 | Images only, with teacher–student cross-entropy | Patch features for segmentation and depth estimation |

</div>

At inference all three are a plain ViT. The text encoder and the teacher are used only during training, so the cost depends on the encoder's size and the image resolution, not on how it was trained.



## 2. Theoretical cost

### 2.1 FLOPs per block

Multiplying an $[N, D]$ matrix by a $[D, F]$ matrix costs $2NDF$ FLOPs, as in the roofline note. With $N$ tokens, width $D$ and MLP width $F$, one encoder block does five matrix multiplies:

| Step | Shapes | FLOPs |
|---|---|---|
| Q, K, V projections | $[N, D] \times [D, 3D]$ | $6ND^2$ |
| Attention scores | $[N, D] \times [D, N]$ | $2N^2D$ |
| Weighted sum of V | $[N, N] \times [N, D]$ | $2N^2D$ |
| Output projection | $[N, D] \times [D, D]$ | $2ND^2$ |
| MLP up and down | $[N, D] \times [D, F]$, then $[N, F] \times [F, D]$ | $4NDF$ |

The heads split $D$ between them, so the two attention rows are summed over all heads. Adding the rows:

$$
\text{FLOPs per block} = 8ND^2 + 4NDF + 4N^2D
$$

For ViT-B/16 at 224 × 224 ($N = 197$, $D = 768$, $F = 3072$, 12 blocks), that is about **2.9 GFLOPs per block** and **35 GFLOPs per image**. Almost all of it is in the linear layers:

| Part | Share of FLOPs |
|---|---|
| MLP | 64% |
| Q, K, V and output projections | 32% |
| Attention scores and weighted sum | 4% |

??? note "Derivation: ViT-B/16 FLOPs"
    - $ND^2 = 197 \times 768^2 \approx 116.2$M
    - Projections: $8ND^2 \approx 929.6$M
    - MLP: $4NDF = 4 \times 197 \times 768 \times 3072 \approx 1{,}859.1$M
    - Attention: $4N^2D = 4 \times 197^2 \times 768 \approx 119.2$M
    - Per block: $929.6 + 1{,}859.1 + 119.2 \approx$ **2,908M**, so the shares are 64%, 32% and 4%
    - 12 blocks: $12 \times 2.908 \approx 34.9$G, plus the patch projection $2 \times 196 \times 768 \times 768 \approx 0.2$G, giving **≈ 35 GFLOPs**

### 2.2 Bytes per pass

Each block holds $4D^2$ attention weights and $2DF$ MLP weights, about 7.1M for ViT-B/16. Across 12 blocks, ViT-B/16 has about **86M parameters**, or **172 MB** in FP16, and every one is read once per image.

Each activation is much smaller: a $[197, 768]$ tensor is 0.3 MB and the $[197, 3072]$ MLP hidden layer is 1.2 MB. They are read and written many times per block, so 2.4 counts that traffic separately. For the weights alone:

$$
\text{Bytes} \approx 2 \cdot \text{Params}
$$

That gives an arithmetic intensity of about **205 FLOP/byte**: above the A100 and 4090 ridge points, below Thor's.

??? note "Derivation: ViT-B/16 bytes and intensity"
    - Per block: $4D^2 + 2DF = 4 \times 768^2 + 2 \times 768 \times 3072 \approx 7.08$M parameters
    - 12 blocks: $\approx 84.9$M, plus the patch projection ($768 \times 768 \approx 0.6$M), biases and position table, giving **≈ 86M**
    - FP16: $86\text{M} \times 2$ bytes $\approx$ **172 MB**
    - Activations: $197 \times 768 \times 2$ bytes $\approx 0.3$ MB and $197 \times 3072 \times 2$ bytes $\approx 1.2$ MB
    - Intensity: $35.1\text{G} \div 171\text{MB} \approx$ **205 FLOP/byte**, against ridge points of 153, 164 and 945

### 2.3 Resolution scaling

Doubling the resolution quadruples $N$. The linear layers grow with $N$ but attention grows with $N^2$, so its share rises with resolution. With $F = 4D$:

$$
\text{Attention share} = \frac{4N^2D}{24ND^2 + 4N^2D} = \frac{N}{6D + N}
$$

| Resolution | $N$ | GFLOPs | Attention share |
|---|---|---|---|
| 224 | 197 | 35 | 4% |
| 448 | 785 | 157 | 15% |
| 896 | 3,137 | 899 | 41% |

??? note "Derivation: resolution scaling"
    - Tokens: $(448 / 16)^2 + 1 = 785$ and $(896 / 16)^2 + 1 = 3{,}137$
    - Attention share: $N / (6 \times 768 + N)$ gives $197 / 4{,}805 \approx 4\%$, $785 / 5{,}393 \approx 15\%$ and $3{,}137 / 7{,}745 \approx 41\%$
    - GFLOPs: $12 \times (24ND^2 + 4N^2D)$ plus the patch projection gives ≈ **35**, **157** and **899**

### 2.4 Roofline estimate

ViT-B/16 was the teaching example. VLAs run larger encoders, so the rest of this note uses those. Recent VLAs have moved away from CLIP to SigLIP and DINOv2, so section 3 profiles the encoders they actually run, all with 14-pixel patches:

| Model | Resolution | GFLOPs | Weights (BF16) |
|---|---|---|---|
| SigLIP So400m/14 | 224 | 219 | 0.82 GB |
| SigLIP So400m/14 | 384 | 666 | 0.83 GB |
| DINOv2 ViT-L/14 | 224 | 162 | 0.61 GB |

SigLIP So400m at 224 is the encoder in π0, π0.5 and OpenVLA, and OpenVLA runs DINOv2 next to it. The 384 checkpoint, common in open VLMs, tests the resolution scaling from 2.3 on a real released encoder.

The GPU runs an encoder one kernel after another, and each kernel is limited by its own compute or bandwidth. So the estimate applies the roofline to each kind of work and adds the results:

- **Matmuls** are limited by their FLOPs or by reading the weights once.
- **Attention** reads $Q$, $K$ and $V$ and writes the output: 4 activations of $[N, D]$ per block.
- **Elementwise work** (two LayerNorms, the copies that reshape $Q$, $K$, $V$ and the attention output, two residual adds and GELU) does almost no math but reads and writes whole activations: about 18 tensors of $[N, D]$ and 2 of $[N, F]$ per block. DINOv2's layer scale adds 4 more of $[N, D]$.

$$
T \approx \underbrace{\max\!\left(\frac{\text{matmul FLOPs}}{P},\, \frac{\text{weights}}{B}\right)}_{\text{matmul}}
+ \underbrace{\max\!\left(\frac{\text{attention FLOPs}}{P},\, \frac{\text{attention bytes}}{B}\right)}_{\text{attention}}
+ \underbrace{\frac{\text{elementwise bytes}}{B}}_{\text{elementwise}}
$$

On the A100 and 4090 the matmuls are compute-bound and take most of the time. On Thor the matmul term is set by reading the weights, and the elementwise traffic adds a third to a half, because it meets the lowest bandwidth. The estimate uses the spec peaks. Section 3.2 sets it next to the measured time.

??? note "Derivation: estimates"
    Model shapes:

    | Model | $D$ | $F$ | Blocks | $N$ | Params |
    |---|---|---|---|---|---|
    | SigLIP So400m/14, 224 | 1152 | 4304 | 27 | 256 | 412M |
    | SigLIP So400m/14, 384 | 1152 | 4304 | 27 | 729 | 413M |
    | DINOv2 ViT-L/14, 224 | 1024 | 4096 | 24 | 257 | 304M |

    - Tokens: $(224 / 14)^2 = 256$, $\lfloor 384 / 14 \rfloor^2 = 27^2 = 729$ (the patch grid covers 378 × 378, and the last 6 pixel rows and columns are dropped), and DINOv2 adds 1 class token for 257
    - FLOPs: $L \times (8ND^2 + 4NDF + 4N^2D)$ plus the patch projection: 219, 666 and 162 GFLOPs. The attention part, $4LN^2D$, is 8, 66 and 6 GFLOPs
    - Bytes per block in BF16: elementwise $2 \times (18ND + 2NF)$, plus $2 \times 4ND$ for DINOv2's layer scale. Attention $2 \times 4ND$
    - Totals: elementwise 406, 1,155 and 379 MB. Attention 64, 181 and 51 MB. Weights 0.82, 0.83 and 0.61 GB

    Each term, in ms (A100 / 4090 / Thor):

    | | Matmul | Attention | Elementwise | Total |
    |---|---|---|---|---|
    | SigLIP, 224 | 0.68 / 1.28 / 3.02 | 0.03 / 0.06 / 0.23 | 0.20 / 0.40 / 1.49 | **0.91 / 1.74 / 4.74** |
    | SigLIP, 384 | 1.92 / 3.63 / 3.03 | 0.21 / 0.40 / 0.66 | 0.57 / 1.15 / 4.23 | **2.70 / 5.18 / 7.92** |
    | DINOv2, 224 | 0.50 / 0.94 / 2.22 | 0.02 / 0.05 / 0.19 | 0.19 / 0.38 / 1.39 | **0.71 / 1.37 / 3.79** |

    For example, the 4090's SigLIP 224 terms: matmul $\max(211\text{ G} \div 165\text{ T},\ 0.82\text{ GB} \div 1{,}008\text{ GB/s}) \approx 1.28$ ms, attention $\max(8\text{ G} \div 165\text{ T},\ 64\text{ MB} \div 1{,}008\text{ GB/s}) \approx 0.06$ ms, elementwise $406\text{ MB} \div 1{,}008\text{ GB/s} \approx 0.40$ ms.




## 3. Profiling

Section 2 predicted how fast each encoder should run. This section measures them on the A100, RTX 4090 and Thor.

### 3.1 Setup

- **Models:** SigLIP So400m/14 at 224 and 384, and DINOv2 ViT-L/14 at 224, in BF16. Each run returns all patch tokens, which is what a VLA uses.
- **Timing:** 20 warmup passes, then the median of 100 timed passes. The input is already on the GPU, so preprocessing and the copy from the CPU are not included.
- **CUDA graphs:** each pass is recorded once and replayed, so the timings measure the GPU, not the host CPU.
- **Batch sizes:** 1 to 64. Batch 1 is the robot case, and batch 3 is three cameras.

The estimates from 2.4 assume every kernel runs at peak compute or peak bandwidth, so they are usually faster than the measurement.

### 3.2 Batch 1

Every encoder runs well behind its estimate:

<figure markdown="span">
  ![Batch-1 time per image for each encoder on the A100, RTX 4090 and Thor, as pairs of stacked bars split into matmul, attention and elementwise. In each pair the estimate from 2.4 sits above the measurement, and is shorter for every model and GPU. Estimate then measured on A100, 4090 and Thor: SigLIP 224 0.9 and 3.4, 1.7 and 3.0, 4.7 and 7.4 ms. SigLIP 384 2.7 and 7.2, 5.2 and 9.2, 7.9 and 13.6 ms. DINOv2 0.7 and 2.9, 1.4 and 2.5, 3.8 and 4.8 ms. Matmul and attention take longer than estimated everywhere](../assets/vision-encoders/batch1-latency.svg){ width="100%" }
</figure>

- **The estimate accounts for part of the measured time:** 54 to 57% on the 4090, 25 to 38% on the A100 and 58 to 79% on Thor.
- **At batch 1 the A100 and 4090 are close.** The A100's 1.9× higher compute peak shows only at 384, where there is more work per pass.
- **Thor is 1.5 to 2.4× slower than the 4090.** SigLIP 224 takes 7.4 ms against 3.0 ms.

Without CUDA graphs, launching about 350 kernels per pass from Python added up to 5.6 ms on a machine with a slow host CPU, more than the GPU work itself. That is why every timing here uses CUDA graphs.

??? note "Derivation: batch-1 shares and launch overhead"
    Estimate ÷ measured time (SigLIP 224, SigLIP 384, DINOv2):

    - 4090 $1.74 \div 3.05 \approx 57\%$, $5.18 \div 9.21 \approx 56\%$, $1.37 \div 2.55 \approx 54\%$
    - A100 $0.91 \div 3.41 \approx 27\%$, $2.70 \div 7.16 \approx 38\%$, $0.71 \div 2.86 \approx 25\%$
    - Thor $4.74 \div 7.37 \approx 64\%$, $7.92 \div 13.62 \approx 58\%$, $3.79 \div 4.83 \approx 79\%$
    - Thor vs 4090: $7.37 \div 3.05 \approx 2.4\times$, $13.62 \div 9.21 \approx 1.5\times$, $4.83 \div 2.55 \approx 1.9\times$

    Launch overhead = time without CUDA graphs − time with them, SigLIP 224 on the A100: $8.98 - 3.41 \approx 5.6$ ms.

    The measured bars split the CUDA-graph time by each kernel type's share of GPU time in the batch-1 kernel profile, with LayerNorm counted as elementwise and the patch embedding as matmul, as in the estimate. SigLIP 224 on the A100: matmul $(57.4 + 1.2)\% \times 3.41 \approx 2.0$ ms, attention $14.0\% \times 3.41 \approx 0.5$ ms, elementwise $(18.5 + 8.9)\% \times 3.41 \approx 0.9$ ms.

### 3.3 Larger batches

<figure markdown="span">
  ![Estimate divided by measured time against batch size, one panel per encoder. On the RTX 4090 the estimate rises from about 55% at batch 1 to 86 to 103% at batch 64. On the A100 it rises from 25 to 38% to 57 to 70%. On Thor it stays between 52 and 90%](../assets/vision-encoders/estimate-share-vs-batch.svg){ width="100%" }
</figure>

- **At batch 64** the 4090 uses 67 to 74% of its peak compute, the A100 45 to 51% and Thor about 20%.
- **Three cameras are not free.** Batch 3 costs 2.6× batch 1 on the 4090, 1.9× on the A100 and 1.7× on Thor.

??? note "Derivation: peak compute and camera cost"
    - Share of peak = FLOPs ÷ (peak × time). SigLIP 224 at batch 64: 4090 $64 \times 219\text{ G} \div 124.9\text{ ms} \approx 112$ TFLOPS $\approx 68\%$ of 165, A100 $\approx 144$ TFLOPS $\approx 46\%$ of 312, Thor $\approx 49$ TFLOPS $\approx 19\%$ of 258
    - Batch 3 ÷ batch 1 (SigLIP 224): 4090 $8.00 \div 3.05 \approx 2.6\times$, A100 $6.61 \div 3.41 \approx 1.9\times$, Thor $12.74 \div 7.37 \approx 1.7\times$

### 3.4 Where the time goes

<figure markdown="span">
  ![Share of GPU time by kernel type for SigLIP 224 at batch 1. A100: matmul 59%, attention 14%, elementwise 18%, norm 9%, 4.5 ms busy. RTX 4090: matmul 72%, attention 9%, elementwise 13%, norm 6%, 3.3 ms busy. Thor: matmul 57%, attention 7%, elementwise 28%, norm 8%, 7.1 ms busy](../assets/vision-encoders/kernel-time-mix.svg){ width="100%" }
</figure>

- **Idle SMs.** At 256 tokens the main matmuls launch fewer thread blocks than the GPU has SMs.
- **Kernels below peak.** Attention is about 4% of the FLOPs but 7 to 14% of the time. On Thor, elementwise kernels reach 62% of the copy bandwidth, and a large matmul peaks at 136 of the 258 TFLOPS on the spec sheet.
- **The byte count holds up.** On the 4090 at batch 8, the elementwise kernels would need 928 GB/s, 92% of peak, to move the estimated bytes in the measured time, so the count cannot be much too high. The A100 and Thor run these kernels further below their bandwidth.

??? note "Derivation: Thor bandwidth and matmul peak"
    - Elementwise and norm time, SigLIP 224 at batch 1: $(28\% + 8\%) \times 7.12\text{ ms} \approx 2.57$ ms, so $406\text{ MB} \div 2.57\text{ ms} \approx 158$ GB/s, $158 \div 257 \approx 62\%$ of a plain copy
    - BF16 matmul: $2 \times 4096^3 \div 1.009\text{ ms} \approx 136$ TFLOPS

??? note "Derivation: checking the elementwise byte count"
    SigLIP 224 at batch 8 moves $8 \times 406\text{ MB} \approx 3.25$ GB of elementwise traffic. Implied bandwidth = bytes ÷ measured elementwise and norm time:

    | | Estimated time | Measured time | Implied bandwidth |
    |---|---|---|---|
    | RTX 4090 | $3.25\text{ GB} \div 1{,}008\text{ GB/s} \approx 3.22$ ms | 3.50 ms | $3.25 \div 3.50 \approx 928$ GB/s, 92% of 1,008 |
    | A100 | $3.25 \div 2{,}039 \approx 1.59$ ms | 4.58 ms | $\approx 710$ GB/s, 35% of 2,039 |
    | Thor | $3.25 \div 273 \approx 11.90$ ms | 15.94 ms | $\approx 204$ GB/s, 79% of the measured 257 |



## 4. Takeaways

- **One camera at 224 px** takes 2.5 to 3.4 ms on the A100 and RTX 4090, and 4.8 to 7.4 ms on Thor. At 384 px SigLIP takes 7.2 to 13.6 ms.
- **Three cameras cost 1.7 to 2.6× one**, not 3× and not 1×.
- **Use CUDA graphs** at batch 1. Without them, a slow host CPU added 5.6 ms per pass.
- **On Thor, peak FLOPS is not the limit.** Elementwise traffic and how well the matmul kernels use the Tensor Cores decide its speed.
- **The gap is fixable.** Fusing the elementwise kernels into the matmuls around them, for example with `torch.compile`, targets exactly the traffic this note measures. That is the next post.
