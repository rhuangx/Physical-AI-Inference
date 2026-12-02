---
title: "Language Models"
---

# Language Models { .note-title }

## Foreword

The [language model](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison){ target="_blank" } reads the image tokens from the vision encoder together with the text prompt. Some VLAs hand its state to a separate action head, others decode the actions as tokens. This note covers how a language model runs, using the two that VLAs use most: Gemma 2B in π0 and π0.5, and Llama 2 7B in OpenVLA.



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

??? note "Derivation: parameter counts"
    - Gemma 2B, per layer: attention $2048 \times (2048 + 256 + 256 + 2048) \approx 9.4$M ($Q$ and the output projection are $8 \times 256 = 2048$ wide, $K$ and $V$ have one head of 256), MLP $3 \times 2048 \times 16384 \approx 100.7$M, total $\approx 110.1$M
    - Gemma 2B: $18 \times 110.1\text{M} \approx 1{,}982$M in the blocks, plus the embedding table $256{,}000 \times 2048 \approx 524$M, which the output head reuses, giving $\approx 2.5$B
    - Llama 2 7B, per layer: attention $4 \times 4096^2 \approx 67.1$M, MLP $3 \times 4096 \times 11008 \approx 135.3$M, total $\approx 202.4$M
    - Llama 2 7B: $32 \times 202.4\text{M} \approx 6{,}476$M, plus the embedding table and a separate output head, $2 \times 32{,}000 \times 4096 \approx 262$M, giving $\approx 6.7$B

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

??? note "Derivation: tokens per VLA"
    - π0: $3 \times 256 = 768$ image tokens, plus a prompt of up to about 48 tokens, so $N \approx 800$
    - OpenVLA: $1 \times 256 = 256$ image tokens, plus a prompt of about 25 tokens, so $N \approx 280$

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

Gemma shares one key and value head across all 8 query heads, so its cache is 28× smaller than Llama 2's.

??? note "Derivation: KV cache size"
    - Gemma 2B: $2 \times 18 \times 1 \times 256 \times 2 = 18{,}432$ bytes $\approx 18.4$ KB per token, $\times 800 \approx 14.7$ MB
    - Llama 2 7B: $2 \times 32 \times 32 \times 128 \times 2 = 524{,}288$ bytes $\approx 524$ KB per token, $\times 800 \approx 419$ MB
    - Ratio: $524{,}288 \div 18{,}432 \approx 28\times$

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
    - $P_\text{blocks}$: Gemma $\approx 1.98$B, Llama 2 $\approx 6.48$B (section 1.1). Llama 2's output head adds $P_\text{head} = 4096 \times 32{,}000 \approx 131$M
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

??? note "Derivation: weight bytes"
    - Gemma 2B blocks: $1.98\text{B} \times 2$ bytes $\approx 3.96$ GB. π0 never computes logits, so the output head is not read
    - Llama 2 7B: $(6.48 + 0.13)\text{B} \times 2$ bytes $\approx 13.2$ GB

### 2.3 KV cache traffic

Each decode step also reads the whole KV cache. At VLA prompt lengths that is small next to the weights:

- **OpenVLA:** 147 MB of cache at 280 tokens, about 1% of the 13.2 GB of weights.
- **π0:** 14.7 MB at 800 tokens, below 0.4% of Gemma's weights.

The cache would only match the weights at about 25,000 tokens for Llama 2 and 270,000 for Gemma, far beyond what a VLA reads.

??? note "Derivation: cache vs weights"
    - OpenVLA: $280 \times 524$ KB $\approx 147$ MB, $147\text{ MB} \div 13.2\text{ GB} \approx 1.1\%$
    - π0: $800 \times 18.4$ KB $\approx 14.7$ MB, $14.7\text{ MB} \div 3.96\text{ GB} \approx 0.4\%$
    - Break-even: Llama 2 $13.2\text{ GB} \div 524\text{ KB} \approx 25{,}000$ tokens. Gemma, if it decoded with its output head, $5.0\text{ GB} \div 18.4\text{ KB} \approx 270{,}000$ tokens

### 2.4 Roofline estimate

The same per-kernel estimate as the Vision Encoders note: matmuls, attention (including the KV cache in decode) and elementwise work, each limited by compute or bandwidth, added up. The gated feed forward adds 3 more $[N, F]$ tensors to the elementwise traffic, for about 18 of $[N, D]$ and 5 of $[N, F]$ per block.

On the A100, 4090 and Thor this gives π0's language model 12, 23 and 28 ms per action, and OpenVLA's 52, 104 and 352 ms. Section 3.2 sets these next to the measured time.

- **Decode dominates OpenVLA.** Its 6 decode steps take 3 to 5× as long as its prefill, because each one reads all 13.2 GB of weights to make a single token.
- **π0 avoids decode entirely,** so its language model costs only a compute-bound prefill on the A100 and 4090.
- **Thor pays most for reading weights.** At 273 GB/s, each OpenVLA decode step takes about 49 ms, which caps OpenVLA's language model near 3 actions per second.

??? note "Derivation: roofline estimate"
    Elementwise bytes: $L \times 2 \times (18ND + 5NF)$. π0 prefill $\approx 3.42$ GB, OpenVLA prefill $\approx 2.31$ GB, OpenVLA decode $\approx 8$ MB per token. Attention bytes: $Q$, $K$, $V$ and the output in prefill (π0 133 MB, OpenVLA 294 MB), the KV cache in decode (about 147 MB).

    Each term in ms (A100 / 4090 / Thor):

    | | Matmul | Attention | Elementwise | Total |
    |---|---|---|---|---|
    | π0 prefill | 10.2 / 19.2 / 14.5 | 0.3 / 0.6 / 0.5 | 1.7 / 3.4 / 12.5 | **12.1 / 23.2 / 27.5** |
    | OpenVLA prefill | 11.6 / 22.0 / 48.4 | 0.1 / 0.3 / 1.1 | 1.1 / 2.3 / 8.5 | **12.9 / 24.5 / 57.9** |
    | OpenVLA decode, per token | 6.5 / 13.1 / 48.4 | 0.1 / 0.1 / 0.5 | 0.0 / 0.0 / 0.0 | **6.6 / 13.3 / 49.0** |

    - OpenVLA total: prefill + 6 × decode = 52.2 / 104.1 / 351.8 ms
    - Decode ÷ prefill: $39.3 \div 12.9 \approx 3.0\times$, $79.6 \div 24.5 \approx 3.2\times$, $293.9 \div 57.9 \approx 5.1\times$
    - Thor: $1{,}000 \div 352 \approx 2.8$ actions per second



## 3. Profiling

Section 2 predicted how long each language model should take. This section measures both on the A100, RTX 4090 and Thor.

### 3.1 Setup

- **Models:** Gemma 2B and Llama 2 7B rebuilt from their shapes in plain PyTorch, in BF16 with random weights. The values of the weights do not change the timing.
- **Prefill:** prompt lengths from 64 to 2048 tokens, including each VLA's own 800 and 280.
- **Decode:** one token, with 64 to 2048 tokens already in the KV cache.
- **Timing:** batch 1, 20 warmup passes, then the median of 100, with CUDA graphs as in the Vision Encoders note.

Without CUDA graphs, a Gemma decode step took 14.9 ms instead of 5.2 ms on the A100, almost all of it spent launching kernels.

??? note "Derivation: launch overhead"
    Gemma decode with 280 cached tokens on the A100: $14.91 - 5.20 \approx 9.7$ ms of the eager step is launch overhead.

### 3.2 Per action

<figure markdown="span">
  ![Language model time per action at batch 1 on the A100, RTX 4090 and Thor, as pairs of stacked bars split into prefill and decode, with the section 2.4 estimate above the measurement. π0 with Gemma 2B, prefill only, estimate then measured: 12 and 22 ms, 23 and 27 ms, 28 and 59 ms. OpenVLA with Llama 2 7B, prefill plus 6 decode steps: 52 and 101 ms, 104 and 131 ms, 352 and 425 ms, with decode the larger part on every GPU](../assets/language-models/per-action.svg){ width="100%" }
</figure>

- **π0's language model takes 22 to 27 ms** on the A100 and 4090, and 59 ms on Thor.
- **OpenVLA's takes 101 to 131 ms, and 425 ms on Thor.** Decode is 68 to 81% of it. On Thor that caps OpenVLA at about 2.4 actions per second.
- **The estimate explains 79 to 87% of the time on the 4090** and 83% of OpenVLA on Thor, but only about half on the A100 and for π0 on Thor.

??? note "Derivation: time per action"
    - π0, Gemma prefill at $N = 800$: 22.38, 26.74 and 58.76 ms on A100, 4090 and Thor. Estimate ÷ measured: $12.1 \div 22.38 \approx 54\%$, $23.2 \div 26.74 \approx 87\%$, $27.5 \div 58.76 \approx 47\%$
    - OpenVLA, Llama prefill at $N = 280$ plus 6 decode steps: A100 $32.39 + 6 \times 11.45 \approx 101.1$ ms, 4090 $34.79 + 6 \times 16.08 \approx 131.3$ ms, Thor $81.06 + 6 \times 57.25 \approx 424.6$ ms. Estimate ÷ measured: $52.2 \div 101.1 \approx 52\%$, $104.1 \div 131.3 \approx 79\%$, $351.8 \div 424.6 \approx 83\%$
    - Decode share: $68.7 \div 101.1 \approx 68\%$, $96.5 \div 131.3 \approx 73\%$, $343.5 \div 424.6 \approx 81\%$
    - Thor: $1{,}000 \div 424.6 \approx 2.4$ actions per second
    - The measured prefill leaves out OpenVLA's output head, which reads 0.26 GB, about 1 ms on Thor and less elsewhere

### 3.3 Prefill

<figure markdown="span">
  ![Achieved prefill TFLOPS against prompt length from 64 to 2048, one panel per model. Throughput rises with prompt length and levels off. At 2048 tokens: A100 173 and 181 TFLOPS, RTX 4090 137 and 143, Thor 68 and 64 for Gemma 2B and Llama 2 7B. The A100 and 4090 drop or stall at 280 and 800 tokens](../assets/language-models/prefill-tflops.svg){ width="100%" }
</figure>

- **Throughput rises with prompt length and levels off.** At 2048 tokens the 4090 reaches 83 to 87% of its peak, the A100 55 to 58% and Thor about 25%.
- **The VLA prompt lengths are slow spots.** On the A100 and 4090, throughput drops or stalls at 280 and 800 tokens but climbs at 256, 512 and 1024. Matmul kernels work on tiles of rows, so 280 rows likely need 3 tiles of 128 where 256 fill exactly 2. Llama on the A100 takes 34% longer at 280 tokens than at 256, for 9% more tokens.
- **Thor's prefill is not memory-bound in practice.** Section 2.2 put it below Thor's ridge point, but Gemma's matmuls take 39.5 ms, 2.7× as long as reading the weights. They run at about 80 TFLOPS, 59% of what a large matmul reaches on Thor.

??? note "Derivation: prefill"
    - Share of peak at 2048 tokens (Gemma, Llama): 4090 $137 \div 165 \approx 83\%$, $143 \div 165 \approx 87\%$, A100 $173 \div 312 \approx 55\%$, $181 \div 312 \approx 58\%$, Thor $68 \div 258 \approx 26\%$, $64 \div 258 \approx 25\%$
    - Llama on the A100: $32.39 \div 24.24 \approx 1.34$, $280 \div 256 \approx 1.09$
    - Thor, Gemma at 800 tokens: weights $3.96\text{ GB} \div 273\text{ GB/s} \approx 14.5$ ms, matmul time from the kernel profile 39.5 ms, $39.5 \div 14.5 \approx 2.7\times$. $3.17\text{ TFLOPs} \div 39.5\text{ ms} \approx 80$ TFLOPS, $80 \div 136 \approx 59\%$ of the large-matmul peak in the Vision Encoders note

### 3.4 Decode

<figure markdown="span">
  ![Decode bandwidth as a share of peak against the number of tokens in the KV cache, from 64 to 2048, one panel per model. Every line is flat. Thor 84 to 86%, RTX 4090 78 to 83%, A100 46 to 58%](../assets/language-models/decode-bandwidth.svg){ width="100%" }
</figure>

- **The KV cache barely matters.** From 64 to 2048 cached tokens a decode step gets at most 7% slower, as section 2.3 predicted.
- **The 4090 and Thor read the weights at 78 to 86% of peak bandwidth.** The A100 reaches only 46 to 58%, so Gemma decodes just 1.2× faster on it than on the 4090, despite twice the bandwidth.

??? note "Derivation: decode"
    - Bandwidth = (weights + KV cache) ÷ time. Llama at 280 cached tokens on the A100: $(13.2 + 0.15)\text{ GB} \div 11.45\text{ ms} \approx 1{,}167$ GB/s $\approx 57\%$ of 2,039
    - 64 to 2048 cached tokens, Llama: A100 $12.10 \div 11.40 \approx 1.06$, 4090 $17.12 \div 15.95 \approx 1.07$, Thor $60.63 \div 56.83 \approx 1.07$. Gemma changes by 3% or less
    - Gemma at 280 cached tokens: $6.34 \div 5.20 \approx 1.2\times$

### 3.5 Where the time goes

<figure markdown="span">
  ![Share of GPU time by kernel type for the three VLA passes. π0 prefill: A100 matmul 74%, elementwise 21%, RTX 4090 84% and 12%, Thor 65% and 31%. OpenVLA prefill: A100 75% and 22%, 4090 86% and 12%, Thor 74% and 24%. OpenVLA decode per token: A100 70% and 26%, 4090 88% and 9%, Thor 94% and 5%. Attention is 1 to 5% everywhere](../assets/language-models/lm-kernel-mix.svg){ width="100%" }
</figure>

- **A decode step launches 800 to 1,600 kernels.** Most are elementwise kernels that move almost no data, which the estimate counts as free. They still take 3.2 ms per Llama token on the A100 and 1.5 ms on the 4090.
- **The A100's matmuls are slower too.** In Llama's decode they read the weights at 75% of peak bandwidth, against 91% on the 4090 and 88% on Thor.
- **Thor spends a quarter to a third of prefill on elementwise work,** as it did in its vision encoders.

??? note "Derivation: decode kernels"
    - Kernels per decode step: 787 to 877 for Gemma, 1,387 to 1,580 for Llama
    - Llama decode matmul time from the kernel profile, against 13.2 GB of weights: A100 $13.2 \div 8.62\text{ ms} \approx 1.53$ TB/s $\approx 75\%$, 4090 $13.2 \div 14.43 \approx 915$ GB/s $\approx 91\%$, Thor $13.2 \div 54.82 \approx 241$ GB/s $\approx 88\%$



## 4. Takeaways

- **π0's language model takes 22 to 27 ms** on the A100 and RTX 4090, and 59 ms on Thor.
- **OpenVLA's takes 101 to 425 ms, mostly in decode.** Each of its 6 decode steps reads all 13.2 GB of weights, which caps Thor at about 2.4 actions per second.
- **The KV cache does not matter at VLA prompt lengths.** Decode time is set by the weights, not the context.
- **Prompt length matters in steps.** On the A100 and 4090, 280 and 800 tokens run slower per token than the lengths around them.
- **Use CUDA graphs.** Without them a Gemma decode step on the A100 took 14.9 ms instead of 5.2 ms.
- **The A100 reaches only about half its peak at batch 1,** losing time to slower matmuls and hundreds of tiny elementwise kernels per token. Fusing those kernels is the same fix as for the vision encoders, and the topic of the next post.
