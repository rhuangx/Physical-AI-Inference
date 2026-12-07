---
title: "Language Models"
---

# Language Models { .note-title }

## Foreword

The [language model](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison){ target="_blank" } reads the image tokens from the vision encoder together with the text prompt. Some VLAs hand its state to a separate action head, others decode the actions as tokens. This note covers how a language model runs, using the two that VLAs use most: Gemma 2B in π0 and π0.5, and Llama 2 7B in OpenVLA.

- **Result:** π0's prefill takes 22 to 27 ms on the A100 and RTX 4090 and 59 ms on Thor, but OpenVLA's six decode steps push its language model to 101 to 425 ms, with each step streaming every weight at 72 to 90% of peak bandwidth.
- **What to do:** for VLAs that decode, memory bandwidth sets the speed, so pick the GPU with the most of it and keep the decode steps few. CUDA graphs cut a Gemma decode step from 14.9 to 5.2 ms on the A100, and fusing the vector kernels would save up to 2.6 ms per token there.



## 1. Background

### 1.1 Encoder to decoder

The original [Transformer](https://jalammar.github.io/illustrated-transformer/){ target="_blank" } has two halves. The **encoder** reads the whole input at once, and every token sees every other token. A ViT is exactly this half. The **decoder** writes the output one token at a time. Its masked attention lets each token see only the tokens before it, and its cross-attention reads the encoder's output.

<figure markdown="span">
  ![The encoder–decoder Transformer. Encoder, left: input embedding plus positional encoding, then N blocks of multi-head attention, add and norm, feed forward, add and norm. A ViT is this half. Decoder, right: output embedding of the tokens so far plus positional encoding, then N blocks of masked attention with a causal mask, add and norm, cross-attention that reads the encoder, add and norm, feed forward, add and norm, followed by a linear layer and softmax that give next-token probabilities. Cross-attention is dashed: Gemma and Llama keep only the decoder and drop it, putting image and prompt tokens into the same sequence instead](../assets/language-models/encoder-decoder.svg){ width="85%" }
</figure>

The language models in VLAs are **decoder-only**. They drop the encoder and cross-attention, and put the image tokens and the prompt into the same sequence as the tokens they generate. Compared with the original decoder, Gemma and Llama also use RMSNorm instead of LayerNorm, rotary position embeddings (RoPE) on $Q$ and $K$ instead of an added positional encoding, and a gated feed forward with three matrices instead of two.

| Model | Used in | $D$ | $F$ | Layers | Query / KV heads | Vocabulary | Params |
|---|---|---|---|---|---|---|---|
| Gemma 2B | π0, π0.5 | 2048 | 16384 | 18 | 8 / 1 | 256,000 | 2.5B |
| Llama 2 7B | OpenVLA | 4096 | 11008 | 32 | 32 / 32 | 32,000 | 6.7B |

Gemma's 256,000-word vocabulary puts 0.5B of its 2.5B parameters in the embedding table, which is a lookup, not a matmul.

### 1.2 Tokens in a VLA

The language model's input is the image tokens followed by the prompt:

$$
N = \text{cameras} \times 256 + \text{prompt tokens}
$$

π0 with three cameras gives $N \approx 800$. OpenVLA with one camera gives $N \approx 280$.

<figure markdown="span">
  ![Left: a token sequence of image tokens (cameras × 256), prompt tokens and, when decoding, generated tokens. The image and prompt tokens form the prefix, processed in one pass. Right: an attention mask in which each prefix token sees every other prefix token, and each generated token sees only itself and the tokens before it](../assets/language-models/token-mask.svg){ width="100%" }
</figure>

Gemma in π0 lets the image and prompt tokens see each other both ways, and only generated tokens are causal. Llama 2 in OpenVLA is causal everywhere, including the prefix.

### 1.3 Prefill and decode

A language model runs in two phases:

- **Prefill** processes all $N$ prefix tokens in one pass, like the vision encoder. Every matmul has $N$ rows, a matrix–matrix multiply (GEMM).
- **Decode** makes one new token per step and runs the whole model again for it. Every matmul has a single row, a matrix–vector multiply (GEMV).

<figure markdown="span">
  ![Attention scores in prefill and decode for the prompt "The quick brown fox". Prefill, a GEMM: a 4 × d matrix Q times a d × 4 matrix K transpose gives a 4 × 4 score matrix, and the model predicts "jumps". Decode 1, a GEMV: "jumps" gives a 1 × d Q, times a d × 5 K transpose whose last column is new, gives 1 × 5 scores, and the model predicts "over". Decode 2: "over" gives 1 × d times d × 6, giving 1 × 6, and the model predicts "the". The KV cache holds The, quick, brown, fox after prefill, then reuses them and adds jumps, then adds over](../assets/language-models/prefill-decode.svg){ width="100%" }
</figure>

The last prefix token already gives the first new token, so generating $k$ tokens takes one prefill and $k - 1$ decode steps.

### 1.4 The KV cache

Each new token attends to every earlier token. Rather than recompute their keys and values at every step, the model keeps them in a KV cache. Its size per token is

$$
\text{KV bytes per token} = 2 \times L \times \text{KV heads} \times d_\text{head} \times 2
$$

for $K$ and $V$, in BF16:

| Model | Per token | At 800 tokens |
|---|---|---|
| Gemma 2B | 18.4 KB | 14.7 MB |
| Llama 2 7B | 524 KB | 419 MB |

Gemma shares one key and value head across all 8 query heads and has fewer layers, so even with wider heads its cache is 28× smaller than Llama 2's.

### 1.5 How VLAs use it

<figure markdown="span">
  ![Image and prompt tokens branch into two pipelines, with the steps that run the language model highlighted. π0 and π0.5: prefill with Gemma 2B (highlighted) writes the prefix KV cache, an action expert reads it in each of 10 flow-matching steps, and outputs a 50-step action chunk. OpenVLA: prefill with Llama 2 7B gives token 1 and decode × 6 gives tokens 2 to 7 (both highlighted), and the 7 action tokens of 256 bins each become one 7-DoF action](../assets/language-models/vla-usage.svg){ width="100%" }
</figure>

- **π0 and π0.5 only prefill.** A separate action expert reads the language model's KV cache in each flow-matching step, which the Diffusion & Flow Matching note covers.
- **OpenVLA generates 7 tokens,** one per action dimension, each picking one of 256 bins. Prefill gives the first, and 6 decode steps give the rest.

So π0's language model costs one prefill, and OpenVLA's costs one prefill and 6 decode steps.



## 2. Theoretical cost

### 2.1 FLOPs

Using the matmul FLOPs from the Vision Encoders note, with $P_\text{blocks}$ the parameters in the $L$ blocks:

$$
\text{Prefill} \approx 2 P_\text{blocks} N + 4LN^2D
\qquad
\text{Decode, per token} \approx 2 (P_\text{blocks} + P_\text{head}) + 4LnD
$$

where $n$ is the number of tokens already in the cache. At each VLA's own prompt length:

| | Prefill | Decode, per token |
|---|---|---|
| π0, Gemma 2B ($N = 800$) | 3.27 TFLOPs | not used |
| OpenVLA, Llama 2 7B ($N = 280$) | 3.67 TFLOPs | 13.2 GFLOPs |

The two prefills do about the same work: Gemma is 3.3× smaller but reads 2.9× more tokens.

??? note "Derivation: FLOPs"
    - $P_\text{blocks}$: Gemma $\approx 1.98$B, Llama 2 $\approx 6.48$B (all parameters minus the embedding table and the output head). Llama 2's output head adds $P_\text{head} = 4096 \times 32{,}000 \approx 131$M
    - π0 prefill: $2 \times 1.98\text{B} \times 800 \approx 3.17$ T, plus attention $4 \times 18 \times 800^2 \times 2048 \approx 94$ G, giving $\approx 3.27$ TFLOPs
    - OpenVLA prefill: $2 \times 6.48\text{B} \times 280 \approx 3.63$ T, plus attention $4 \times 32 \times 280^2 \times 4096 \approx 41$ G, giving $\approx 3.67$ TFLOPs
    - OpenVLA decode: $2 \times (6.48 + 0.13)\text{B} \approx 13.2$ G. Attention over about 280 cached tokens adds 0.15 G
    - Sizes: $6.48 \div 1.98 \approx 3.3\times$, $800 \div 280 \approx 2.9\times$

### 2.2 Bytes and intensity

Every pass reads all the weights once: 3.96 GB for Gemma's blocks, 13.2 GB for Llama 2's. Prefill spreads that read over $N$ tokens and decode spends it on one, so this is the linear layer from the roofline note again:

$$
I_\text{prefill} \approx N
\qquad
I_\text{decode} \approx 1
$$

| | $I$ (FLOP/byte) | A100 (153) | RTX 4090 (164) | Thor (945) |
|---|---|---|---|---|
| π0 prefill | ≈ 800 | compute-bound | compute-bound | memory-bound |
| OpenVLA prefill | ≈ 280 | compute-bound | compute-bound | memory-bound |
| OpenVLA decode | ≈ 1 | memory-bound | memory-bound | memory-bound |

Thor's ridge point is so high that even prefill is memory-bound there.

A pass can run no faster than its FLOPs at peak FLOP/s, or its bytes at peak bandwidth. The larger of the two is its **roofline time**, which section 3.2 compares with the measured times.

??? note "Derivation: weight bytes and roofline times"
    - Gemma 2B blocks: $1.98\text{B} \times 2$ bytes $\approx 3.96$ GB. π0 never computes logits, so the output head is not read
    - Llama 2 7B: $(6.48 + 0.13)\text{B} \times 2$ bytes $\approx 13.2$ GB
    - Peaks, BF16 dense: A100 312 TFLOP/s and 2,039 GB/s, RTX 4090 165.2 TFLOP/s and 1,008 GB/s, Thor 258 TFLOP/s and 273 GB/s
    - Roofline time per pass: $\max(\text{FLOPs} \div \text{peak FLOP/s},\ \text{bytes} \div \text{peak bandwidth})$, with the weights as the bytes
    - π0 prefill, 3.27 TFLOPs and 3.96 GB: $3.27\text{T} \div 312\text{T} \approx 10.5$ ms on the A100, $3.27\text{T} \div 165.2\text{T} \approx 19.8$ ms on the 4090, and $3.96\text{GB} \div 273\text{GB/s} \approx 14.5$ ms on Thor
    - OpenVLA prefill, 3.67 TFLOPs and 13.2 GB: 11.76, 22.22 and 48.35 ms, the last set by bandwidth
    - OpenVLA decode step, 13.2 GB: $13.2\text{GB} \div 2{,}039\text{GB/s} \approx 6.47$ ms, 13.10 ms and 48.35 ms
    - OpenVLA per action, one prefill and 6 decode steps: $11.76 + 6 \times 6.47 \approx 50.6$ ms on the A100, $22.22 + 6 \times 13.10 \approx 100.8$ ms on the 4090 and $7 \times 48.35 \approx 338.5$ ms on Thor

### 2.3 KV cache traffic

Each decode step also reads the whole KV cache. At VLA prompt lengths that is small next to the weights:

- **OpenVLA:** 147 MB of cache at 280 tokens, about 1% of the 13.2 GB of weights.
- **π0:** it never decodes, and its 14.7 MB cache at 800 tokens is below 0.4% of Gemma's weights anyway.

The cache would only match the weights at about 25,000 tokens for Llama 2 and over 200,000 for Gemma, far beyond what a VLA reads.



## 3. Profiling

This section measures both language models on the A100, RTX 4090 and Thor.

### 3.1 Setup

- **Models:** Gemma 2B and Llama 2 7B rebuilt from their shapes in plain PyTorch, in BF16 with random weights. The values of the weights do not change the timing.
- **Prefill:** prompt lengths from 64 to 2048 tokens, including each VLA's own 800 and 280.
- **Decode:** one token, with 64 to 2048 tokens already in the KV cache.
- **Timing:** batch 1, 20 warmup passes, then the median of 100, with CUDA graphs, which capture each pass once and replay it with a single launch.

Without CUDA graphs, a Gemma decode step took 14.9 ms instead of 5.2 ms on the A100, almost all of the difference spent launching kernels.

### 3.2 Roofline vs measured

Each VLA's language model work for one action, with its roofline time from section 2.2 against its measured time. π0 only runs a prefill. OpenVLA runs a prefill and then 6 decode steps:

<figure markdown="span">
  ![Time per action in three panels, each with its own axis, with the roofline next to the measured time per GPU. The measured bars are split into matmul and vector. π0's prefill of 800 tokens: A100 10.5 and 22.4 ms, RTX 4090 19.8 and 26.7 ms, Thor 14.5 and 58.8 ms. OpenVLA's prefill of 280 tokens: A100 11.8 and 32.4 ms, RTX 4090 22.2 and 34.8 ms, Thor 48.4 and 81.1 ms. OpenVLA's 6 decode steps: A100 38.8 and 68.7 ms, RTX 4090 78.6 and 96.5 ms, Thor 290 and 343 ms. Matmuls take the largest share everywhere](../assets/language-models/ideal-vs-measured.svg){ width="100%" }
</figure>

- **Matmuls take 69 to 95% of every pass.** In π0's prefill they take 18 ms on the A100, 24 ms on the 4090 and 41 ms on Thor. In OpenVLA's 6 decode steps they take 53, 89 and 327 ms.
- **Vector kernels cost the A100 and Thor the most.** They take 19% of both prefills and 23% of decode on the A100, against 8 to 11% on the 4090. On Thor they take 18 ms of π0's prefill, longer than its whole 14.5 ms roofline, but only 5% of decode.
- **Decode runs closest to its roofline,** 1.2× on the 4090 and Thor and 1.8× on the A100, because its matmuls mostly stream weights from memory.
- **In total, π0's language model takes 22 to 27 ms** on the A100 and 4090 and 59 ms on Thor. OpenVLA's takes 101 to 131 ms, and 425 ms on Thor, which caps it at about 2.4 actions per second. Decode is 68 to 81% of that.

### 3.3 Utilization over time

Each figure is one pass with CUDA graphs. Each bar is a kernel: width is its run time, height its share of peak FLOPS or DRAM bandwidth, whichever is higher. Each kernel is a matmul, which here includes fused attention, or a vector kernel: elementwise ops, norms, softmax and copies. Gaps are time with no kernel running.

<figure markdown="span">
  ![One π0 prefill of 800 tokens per GPU, with each kernel drawn as a bar as long as it ran and as tall as its share of peak FLOPS or DRAM bandwidth, plus one enlarged block. Long matmul bars fill most of each pass, with short vector kernels between them. A100: 22.5 ms, 59% on average. RTX 4090: 25.9 ms, 87%. Thor: 61.0 ms, 63%](../assets/language-models/timeline-prefill.svg){ width="100%" }
</figure>

- **π0's prefill is a train of long matmuls.** They average about 110 µs on the A100 and 4090 and 300 µs on Thor, so the GPU stays near one limit for most of the pass: 87% on average on the 4090, 59% on the A100 and 63% on Thor.
- **The A100's matmuls reach 59% of peak FLOPS,** against 87% on the 4090.

<figure markdown="span">
  ![One OpenVLA decode step with 280 cached tokens per GPU, drawn the same way. Tall matmul bars alternate with runs of tiny vector kernels near 0%. A100: 11.7 ms, matmuls at about 70 to 80%, 56% on average. RTX 4090: 16.1 ms, matmuls near 90%, 82%. Thor: 58.3 ms, 84%](../assets/language-models/timeline-decode.svg){ width="100%" }
</figure>

- **A decode step alternates.** A matmul streams a weight matrix at 72 to 90% of peak bandwidth, then a run of tiny vector kernels does almost nothing. The low stretches between the tall bars are those runs.
- **The 4090 and Thor average 82 and 84%,** and the A100 56%.
- **Neither pass leaves the GPU idle.** Time with no kernel running is at most 3.3% of a pass, on the A100's decode step, and under 1.5% elsewhere.

### 3.4 Prefill

<figure markdown="span">
  ![Achieved prefill TFLOPS against prompt length from 64 to 2048, one panel per model. Throughput rises with prompt length and levels off. At 2048 tokens: A100 173 and 181 TFLOPS, RTX 4090 137 and 143, Thor 68 and 64 for Gemma 2B and Llama 2 7B. The A100 and 4090 drop or stall at 280 and 800 tokens](../assets/language-models/prefill-tflops.svg){ width="100%" }
</figure>

- **Throughput rises with prompt length and levels off.** At 2048 tokens the 4090 reaches 83 to 87% of its peak, the A100 55 to 58% and Thor about 25%.
- **The VLA prompt lengths are slow spots.** On the A100 and 4090, throughput drops or stalls at 280 and 800 tokens but climbs at 256, 512 and 1024. Matmul kernels work on tiles of rows, so 280 rows likely need 3 tiles of 128 where 256 fill exactly 2. Llama on the A100 takes 34% longer at 280 tokens than at 256, for 9% more tokens.
- **Thor's prefill is not memory-bound in practice.** Section 2.2 put it below Thor's ridge point, but Gemma's matmuls take 39.5 ms, 2.7× as long as reading the weights. They run at about 80 TFLOPS, 59% of the 136 TFLOPS a large matmul reaches on Thor.

### 3.5 Decode

<figure markdown="span">
  ![Decode bandwidth as a share of peak against the number of tokens in the KV cache, from 64 to 2048, one panel per model. Every line is flat. Thor 84 to 86%, RTX 4090 78 to 83%, A100 46 to 58%](../assets/language-models/decode-bandwidth.svg){ width="100%" }
</figure>

- **The KV cache barely matters.** From 64 to 2048 cached tokens a decode step gets at most 7% slower, as section 2.3 predicted.
- **The 4090 and Thor read the weights at 78 to 86% of peak bandwidth.** The A100 reaches only 46 to 58%, so Gemma decodes just 1.2× faster on it than on the 4090, despite twice the bandwidth.

### 3.6 Where the time goes

<figure markdown="span">
  ![Time per pass with CUDA graphs, split into matmul, vector and time with no kernel running, for π0's prefill of 800 tokens and one OpenVLA decode step with 280 cached tokens. Prefill: A100 17.9, 4.41 and 0.12 ms, 22.4 ms in all, RTX 4090 22.6, 3.07 and 0.26 ms, 25.9 ms, Thor 42.5, 18.5 and 0 ms, 60.9 ms. Decode: A100 9.05, 2.56 and 0.40 ms, 12.0 ms, RTX 4090 14.7, 1.30 and 0.21 ms, 16.3 ms, Thor 56.0, 2.24 and 0 ms, 58.3 ms](../assets/language-models/lm-kernel-mix.svg){ width="100%" }
</figure>

- **A decode step launches 800 to 1,600 kernels.** Most are vector kernels that move almost no data, yet they take 2.6 ms per Llama token on the A100 and 1.3 ms on the 4090.
- **The A100's matmuls are slower too.** In Llama's decode they read the weights at 72% of peak bandwidth, against 90% on the 4090 and 87% on Thor.
- **Thor spends 30% of π0's prefill on vector kernels,** against 20% on the A100 and 12% on the 4090, as it did on the vision encoders.

<!-- TODO(run): run.sh timeline on A100, RTX 4090 and Thor for llama2_7b-prefill-280 → OpenVLA prefill matmul / vector / idle split -->
<!-- TODO(run): run.sh ncu on A100, RTX 4090 and Thor → per-op-class utilization (% of peak FLOP/s, % of peak DRAM bandwidth, SM busy for matmul and vector kernels), one panel per GPU -->
