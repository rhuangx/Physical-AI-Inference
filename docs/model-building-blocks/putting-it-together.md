---
title: "Putting It Together"
---

# Putting It Together { .note-title }

## Foreword

A VLA like π0 runs three blocks for every chunk of actions: a vision encoder, a language model and an action expert. The previous notes measured each one alone. This page lines them up on the same three GPUs.



## 1. Side by side

<figure markdown="span">
  ![π0's three blocks. Three camera images of an open drawer with an apple, a workspace, an overhead and a wrist view, each pass through SigLIP into a column of tokens, and Gemma 2B reads them with the prompt tokens. The action expert reads a state token and the noisy actions, loops 10 times, and outputs actions a1 to a50](../assets/putting-it-together/pi0-architecture.svg){ width="100%" }
</figure>

| | Vision encoder | Language model | Action expert |
|---|---|---|---|
| Example | SigLIP at 224 px | Gemma 2B | π0's action expert |
| Tokens per pass | 256 per camera image | About 800, from the images and the prompt | 51, the robot state and 50 noisy actions |
| Passes per chunk | 1 per camera, 3 in all | 1 prefill | 10 denoising steps |
| In theory, without activations | Compute-bound, except on Thor | Compute-bound, except on Thor | Memory-bound on every GPU |
| What sets its cost | The number of cameras and the image resolution | The prompt length | The number of denoising steps |



## 2. One π0 chunk

π0 outputs a chunk of 50 actions at a time. These are the three blocks timed on their own and added up, with all three cameras in one batch:

<figure markdown="span">
  ![Time of π0's three blocks, each timed on its own, added up for one chunk of 50 actions as stacked bars split into vision encoder, language model and action expert. A100: 6.6 + 22.4 + 30.9, about 60 ms. RTX 4090: 8.0 + 26.7 + 22.3, about 57 ms. Thor: 12.7 + 58.8 + 49.4, about 121 ms](../assets/putting-it-together/pi0-per-action.svg){ width="100%" }
</figure>

- **The blocks add up to 57 to 60 ms on the A100 and RTX 4090, and 121 ms on Thor.** The language model and the action expert take most of it, and the vision encoder 11 to 14%.
- **The released π0 is slower.** Its full step takes 80 ms on the A100, 65 ms on the 4090 and 153 ms on Thor, as [π0 and π0.5](../vla-profiling/pi.md) measures. It runs the cameras one at a time, and its action expert does not use fused attention.
- **The 4090 keeps up with the A100** at half its peak FLOPS and bandwidth. In the full step it is ahead, because the A100 loses the most time in the action expert.



## 3. What limits each block

Each bar is one block's average utilization over a pass: every kernel's estimated share of peak FLOPS or DRAM bandwidth, whichever is higher, weighted by its run time, with idle gaps counted as 0.

<figure markdown="span">
  ![Average utilization over one pass as bars, one group per GPU with one bar per block. A100: vision encoder 23%, language model prefill 59%, action expert 11%. RTX 4090: 53%, 87%, 37%. Thor: 70%, 63%, 62%](../assets/putting-it-together/utilization.svg){ width="100%" }
</figure>

- **Large kernels use more of a large GPU.** The language model's prefill reaches 59% on the A100 and 87% on the 4090.
- **Small kernels use less.** The vision encoder at batch 1 and the action expert drop to 23% and 11% on the A100.
- **Thor is the most even,** at 62 to 70% for every block.

Each block's time per pass, split into matmuls, which include fused attention, vector kernels, which are elementwise ops, norms, softmax and copies, and time with no kernel running:

<figure markdown="span">
  ![Time per pass with CUDA graphs, split into matmul, vector and time with no kernel running, one panel per block. Vision encoder, SigLIP 224 at batch 1: A100 2.81, 1.04 and 0 ms, RTX 4090 2.34, 0.54 and 0.11 ms, Thor 4.95, 2.55 and 0.04 ms. Language model, π0's prefill of 800 tokens: A100 17.9, 4.41 and 0.12 ms, RTX 4090 22.6, 3.07 and 0.26 ms, Thor 42.5, 18.5 and 0 ms. Action expert, one denoising step: A100 1.95, 1.92 and 0 ms, RTX 4090 1.47, 0.88 and 0 ms, Thor 3.57, 1.49 and 0.10 ms](../assets/putting-it-together/op-split.svg){ width="100%" }
</figure>

- **Vector kernels take half of the action expert's step on the A100,** against 20% of the prefill and 27% of the vision encoder.
- **On Thor they take 29 to 34% of every block.**
- **Time with no kernel running stays under 4% of every pass,** so the time goes to kernels that run below their limit, not to gaps between them.



## 4. What it means

- **The smallest block is not the cheapest.** π0's 0.3B-parameter action expert takes about as long as its 2.5B-parameter language model, because it runs 10 times and each run is hundreds of tiny kernels.
- **At batch 1, a desktop GPU can beat a data-center one.** The released π0 takes 65 ms per chunk on the RTX 4090 against 80 ms on the A100.
- **Work per kernel decides how full a large GPU gets.** The prefill launches more than twice as many kernels as the vision encoder, but each does far more work, so it uses the A100 and 4090 best.
