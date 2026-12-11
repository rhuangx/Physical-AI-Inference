---
title: "Vision Encoders"
---

# Vision Encoders { .note-title }

## Foreword

A VLA's first job is to see. A vision encoder turns each camera image into tokens the language model can read. Measured with one image, every encoder runs two to six times slower than its roofline, and on the 224-pixel encoders a desktop RTX 4090 beats the A100. This note covers what a vision encoder is, how it runs in tensor shapes, and how fast it runs on the A100, RTX 4090 and Thor.



## 1. Background

### 1.1 ViT vs CNN

A CNN builds up its view of the image slowly: each layer looks at a small window, so two distant parts of the image only meet after many layers. A [vision transformer (ViT)](https://cameronrwolfe.substack.com/p/vision-transformers){ target="_blank" } lets every patch see the whole image from the first layer. When pretrained on very large datasets it beats CNNs on accuracy. With less data, CNNs still win.

<figure markdown="span">
  ![Left: a CNN passes the image through Conv 1, 2 and 3, each looking at a small window, then an MLP. Right: a Vision Transformer cuts the image into patches, projects each to a token, adds a summary token, runs L transformer blocks (LayerNorm, multi-head attention, LayerNorm, MLP, each with a skip connection), and an MLP head outputs the class](../assets/vision-encoders/cnn-vs-vit.svg){ width="85%" }
</figure>

### 1.2 Patchify

ViT-B/16 turns a 224 × 224 image into tokens with patch size $p = 16$ and width $D = 768$. The class token is where the classifier reads its answer. The position table tells the model where each patch came from, since attention treats tokens as an unordered set. In general, an $H \times W$ image gives this many patch tokens:

$$
N = \frac{H}{p} \cdot \frac{W}{p}
$$

<figure markdown="span">
  ![Patchify in five steps: a [3, 224, 224] image is cut into 196 patches of [3, 16, 16], flattened to [196, 768], projected by a learned [768, 768] matrix to [196, 768] patch embeddings, given a class token to make [197, 768], and added to a learned [197, 768] position table to give the final [197, 768] tokens](../assets/vision-encoders/patchify.svg){ width="100%" }
</figure>

### 1.3 The encoder block

Each block mixes information across tokens with attention, then processes each token on its own with an MLP:

$$
X \leftarrow X + \text{Attention}(\text{Norm}(X))
\qquad
X \leftarrow X + \text{MLP}(\text{Norm}(X))
$$

Every token sees every other token, so the encoder processes all 197 in a single pass, with no token-by-token loop.

<figure markdown="span">
  ![One ViT-B/16 encoder block. Attention: the [197, 768] block input is normalized and projected by W_Q, W_K and W_V into Q, K and V, each [197, 768]. Q times K transpose over the square root of 64, then softmax, gives [12, 197, 197] attention scores for 12 heads of 64. Weighting V and concatenating the heads gives [197, 768], and W_O [768, 768] projects it to the attention output, which a skip connection adds back to the input. MLP: the result is normalized and expanded to [197, 3072] with GELU, projected back down to [197, 768], and added to its input by a second skip connection, giving the [197, 768] block output. The block repeats 12 times](../assets/vision-encoders/encoder-block.svg){ width="100%" }
</figure>

### 1.4 ViT output

A classifier reads only the class token. A VLA keeps all 196 patch tokens, because grasping needs to know *where* things are, and a projector maps them to the language model's width $D_\text{LM}$. They go in front of the $M$ prompt tokens, and the language model then reads the image tokens like any other tokens.

<figure markdown="span">
  ![The [197, 768] encoder output splits two ways. An image classifier takes the [1, 768] class token and passes it through an MLP head to get a class label. A VLA drops the class token, projects the [196, 768] patch tokens to [196, D_LM] image tokens, and puts them in front of the M prompt tokens, giving a [196 + M, D_LM] language model input](../assets/vision-encoders/to-language-model.svg){ width="100%" }
</figure>

### 1.5 How they learn

[CLIP](https://openai.com/index/clip/){ target="_blank" } and [SigLIP](https://arxiv.org/pdf/2303.15343){ target="_blank" } learn from image–caption pairs. [DINOv2](https://ai.meta.com/blog/dino-v2-computer-vision-self-supervised-learning/){ target="_blank" } learns from images alone. At inference all three are a plain ViT. A VLA leaves out the text encoder of CLIP and SigLIP, and DINOv2's released encoder is the averaged copy of the network, not the student. So **the cost depends on the encoder's size and the image resolution**, not on how it was trained.

<figure markdown="span">
  ![CLIP and DINO training. CLIP: an image and its caption, A robot., are each tokenized and encoded, and a contrastive loss pulls the matching image and caption together. DINO: a large crop of an image goes to a teacher and a small crop of the same image goes to a student, the teacher is an exponential moving average (e.m.a.) of the student, and a cross-entropy loss makes the student's output match the teacher's](../assets/vision-encoders/training-objectives.svg){ width="100%" }
</figure>

<div class="nowrap-second" markdown>

| Model | From | Training data and loss | Strengths |
|---|---|---|---|
| CLIP | OpenAI, 2021 | Image–caption pairs with bidirectional softmax loss | Zero-shot classification and image–text retrieval |
| SigLIP | Google, 2023 | Image–caption pairs with per-pair sigmoid loss | Image–text retrieval and scalable training |
| DINOv2 | Meta, 2023 | Images only, with teacher–student cross-entropy | Patch features for segmentation and depth estimation |

</div>



## 2. Theoretical cost

### 2.1 FLOPs

Multiplying an $[N, D]$ matrix by a $[D, F]$ matrix costs $2NDF$ FLOPs. With $N$ tokens, width $D$ and MLP width $F$, one encoder block does six matrix multiplies:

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

### 2.2 Bytes and intensity

Each block holds $4D^2$ attention weights and $2DF$ MLP weights, about 7.1M for ViT-B/16. Across 12 blocks, ViT-B/16 has about **86M parameters**, or **172 MB** in FP16, and every one is read once per image.

Each activation is much smaller: a $[197, 768]$ tensor is 0.3 MB and the $[197, 3072]$ MLP hidden layer is 1.2 MB. They are read and written many times per block, which adds traffic on top of the weights. For the weights alone:

$$
\text{Bytes} \approx 2 \cdot \text{Params}
$$

That gives an arithmetic intensity of about **204 FLOP/byte**: above the A100 and 4090 ridge points, below Thor's.

A pass can run no faster than its FLOPs at peak FLOP/s, or its bytes at peak bandwidth. The larger of the two is its **roofline time**, which section 3.2 compares with the measured times.

??? note "Derivation: ViT-B/16 bytes, intensity and roofline times"
    - Per block: $4D^2 + 2DF = 4 \times 768^2 + 2 \times 768 \times 3072 \approx 7.08$M parameters
    - 12 blocks: $\approx 84.9$M, plus the patch projection ($768 \times 768 \approx 0.6$M), biases and position table, giving **≈ 86M**
    - FP16: $86\text{M} \times 2$ bytes $\approx$ **172 MB**
    - Activations: $197 \times 768 \times 2$ bytes $\approx 0.3$ MB and $197 \times 3072 \times 2$ bytes $\approx 1.2$ MB
    - Intensity: $35.1\text{G} \div 172\text{MB} \approx$ **204 FLOP/byte**, against ridge points of 153, 164 and 945
    - Peaks, BF16 dense: A100 312 TFLOP/s and 2,039 GB/s, RTX 4090 165.2 TFLOP/s and 1,008 GB/s, Thor 258 TFLOP/s and 273 GB/s
    - Roofline time at batch 1, for the encoders of 2.4 and their weights: $\max(\text{FLOPs} \div \text{peak FLOP/s},\ \text{bytes} \div \text{peak bandwidth})$
    - SigLIP 224, 219 GFLOPs and 0.82 GB: $219\text{G} \div 312\text{T} \approx 0.70$ ms on the A100, $219\text{G} \div 165.2\text{T} \approx 1.33$ ms on the 4090, and $0.82\text{GB} \div 273\text{GB/s} \approx 3.0$ ms on Thor, where bandwidth sets it
    - SigLIP 384, 666 GFLOPs and 0.83 GB: 2.13, 4.03 and 3.04 ms
    - DINOv2 224, 162 GFLOPs and 0.61 GB: 0.52, 0.98 and 2.23 ms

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

### 2.4 VLA encoders

ViT-B/16 was the teaching example. VLAs run larger encoders, and recent ones have moved from CLIP to SigLIP and DINOv2, so section 3 profiles those, all with 14-pixel patches:

| Model | Resolution | GFLOPs | Weights (BF16) |
|---|---|---|---|
| SigLIP So400m/14 | 224 | 219 | 0.82 GB |
| SigLIP So400m/14 | 384 | 666 | 0.83 GB |
| DINOv2 ViT-L/14 | 224 | 162 | 0.61 GB |

SigLIP So400m at 224 is the encoder in π0, π0.5 and OpenVLA, and OpenVLA runs DINOv2 next to it. The 384 checkpoint, common in open VLMs, tests the resolution scaling from 2.3 on a real released encoder.




## 3. Profiling

### 3.1 Setup

- **Timing:** each pass returns all patch tokens, which is what a VLA uses. 20 warmup passes, then the median of 100 timed passes. The input is already on the GPU, so preprocessing and the copy from the CPU are not included.
- **CUDA graphs:** each pass is recorded once and replayed, so the timings measure the GPU, not the host CPU.
- **Batch sizes:** 1 to 64. Batch 1 is the robot case, and batch 3 is three cameras.

### 3.2 Roofline vs measured

Each encoder's roofline time at batch 1 from section 2.2, against its measured time:

<figure markdown="span">
  ![Time per image at batch 1, three panels side by side, one per encoder, with the roofline next to the measured time per GPU. The measured bars are split into matmul and vector. SigLIP 224: A100 0.7 and 3.4 ms, RTX 4090 1.3 and 3.0 ms, Thor 3.0 and 7.4 ms. SigLIP 384: A100 2.1 and 7.2 ms, RTX 4090 4.0 and 9.2 ms, Thor 3.0 and 13.6 ms. DINOv2 224: A100 0.5 and 2.9 ms, RTX 4090 1.0 and 2.5 ms, Thor 2.2 and 4.8 ms. Matmuls take the larger share of every bar, and vector kernels the most on Thor](../assets/vision-encoders/ideal-vs-measured.svg){ width="100%" }
</figure>

With one small image, each matmul has too little work to fill the A100, so its extra compute goes unused and **the RTX 4090 beats it at 224 pixels**. The larger 384-pixel images give the A100 enough work to pull ahead. The vector kernels between the matmuls, which the roofline leaves out, add real time on every GPU and the most on Thor.

### 3.3 Utilization over time

One SigLIP 224 pass at batch 1 with CUDA graphs. Each bar is a kernel: width is its run time. Its height is its estimated share of peak FLOP/s in the top strip of each GPU and of peak DRAM bandwidth in the bottom one. Each kernel is a matmul, which here includes fused attention, or a vector kernel: elementwise ops, norms, softmax and copies. Gaps are time with no kernel running. The numbers on the right are the whole step's averages.

<figure markdown="span">
  ![One SigLIP 224 pass at batch 1 per GPU, drawn as bars as long as each kernel ran, colored matmul or vector, in one strip of each kernel's share of peak FLOP/s and one of its share of peak DRAM bandwidth. There are few gaps with no kernel running. A100: 3.9 ms, 18% of peak FLOP/s and 19% of peak DRAM bandwidth on average. RTX 4090: 3.1 ms, 43% of peak FLOP/s and 46% of peak DRAM bandwidth on average. Thor: 7.5 ms, 11% of peak FLOP/s and 70% of peak DRAM bandwidth on average](../assets/vision-encoders/timeline.svg){ width="100%" }
</figure>

The GPU is almost always busy but rarely full. One image gives each matmul too little work to spread over a large GPU, so the kernels are too small, most of all on the A100. Thor has little bandwidth for its compute, so its matmuls spend their time waiting on memory even with one image.

### 3.4 Larger batches

<figure markdown="span">
  ![Achieved TFLOPS against batch size from 1 to 64, one panel per encoder. The A100 climbs from 57 to 93 TFLOPS at batch 1 to 141 to 160 at batch 64. The RTX 4090 climbs from 64 to 72 TFLOPS at batch 1 to 110 to 122 at batch 64. Thor stays between 30 and 67, peaking between batch 3 and 8](../assets/vision-encoders/tflops-vs-batch.svg){ width="100%" }
</figure>

More images in one pass give each matmul more work, so the A100 and the RTX 4090 climb steadily with batch size. Thor gains much less and peaks at a few images. Running all the cameras in one pass costs less than running them one by one, but how much less depends on the encoder and the GPU.
