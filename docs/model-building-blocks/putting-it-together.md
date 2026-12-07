---
title: "Putting It Together"
---

# Putting It Together { .note-title }

## Foreword

A VLA runs three blocks for every action: a vision encoder, a language model and an action head. The previous notes measured each one alone. This page lines them up on the same three GPUs.



## 1. Side by side

<figure markdown="span">
  ![π0's three blocks. Three camera images of two robot arms folding a red shirt, one overhead and two close-ups, each pass through SigLIP into a column of tokens, and Gemma 2B reads them with the prompt tokens. The action expert reads a state token and the noisy actions, loops 10 times, and outputs actions a1 to a50](../assets/putting-it-together/pi0-architecture.svg){ width="100%" }
</figure>

| | Vision encoder | Language model | Action expert |
|---|---|---|---|
| Example | SigLIP at 224 px | Gemma 2B | π0's action expert |
| Tokens per pass | 256 per camera image | About 800, from the images and the prompt | 51, the robot state and 50 noisy actions |
| Passes per action | 1, with all cameras in one batch | 1 prefill | 10 denoising steps |
| In theory | Compute-bound, except on Thor | Compute-bound, except on Thor | Memory-bound on every GPU |
| What sets its cost | The number of cameras and the image resolution | The prompt length | The number of denoising steps |



## 2. One π0 action

<figure markdown="span">
  ![Measured time for one π0 action, as stacked bars split into vision encoder, language model and action expert. A100: 6.6 + 22.4 + 30.9, about 60 ms. RTX 4090: 8.0 + 26.7 + 22.3, about 57 ms. Thor: 12.7 + 58.8 + 49.4, about 121 ms](../assets/putting-it-together/pi0-per-action.svg){ width="522" }
</figure>

- **A π0 action takes 57 to 60 ms on the A100 and RTX 4090, and 121 ms on Thor.**
- **The language model and the action expert split most of it.** The vision encoder takes 11 to 14%.
- **The 4090 keeps up with the A100** at half its peak FLOPS and bandwidth. The A100 is faster on the vision encoder and the prefill, the 4090 on the action expert.



## 3. What limits each block

Each bar is one block's average utilization over a pass: every kernel's share of peak FLOPS or DRAM bandwidth, whichever is higher, weighted by its run time, with idle gaps counted as 0.

<figure markdown="span">
  ![Average utilization over one pass as bars, one group per GPU with one bar per block. A100: vision encoder 23%, language model prefill 59%, action expert 11%. RTX 4090: 53%, 87%, 37%. Thor: 70%, 63%, 62%](../assets/putting-it-together/utilization.svg){ width="576" }
</figure>

- **Large kernels use more of the GPU.** The language model's prefill reaches 59 to 87%.
- **Small kernels use less.** The vision encoder at batch 1 and the action expert drop to 23% and 11% on the A100.
- **Thor is the most even,** at 62 to 70% for every block.

Each block's time per pass, split into matmul, attention, elementwise work, which includes norms, and time with no kernel running:

<figure markdown="span">
  ![Time per pass with CUDA graphs, split into matmul, attention, elementwise and time with no kernel running, one panel per block. Vision encoder, SigLIP 224 at batch 1: A100 2.30, 0.51, 1.04 and 0 ms, RTX 4090 2.08, 0.26, 0.54 and 0.11 ms, Thor 4.45, 0.50, 2.55 and 0.04 ms. Language model, π0's prefill of 800 tokens: A100 16.8, 1.11, 4.41 and 0.11 ms, RTX 4090 21.5, 1.11, 3.07 and 0.26 ms, Thor 39.8, 2.72, 18.5 and 0 ms. Action expert, one denoising step: A100 1.43, 0.52, 1.92 and 0 ms, RTX 4090 1.22, 0.25, 0.88 and 0 ms, Thor 3.15, 0.42, 1.49 and 0.10 ms](../assets/putting-it-together/op-split.svg){ width="100%" }
</figure>

- **Elementwise kernels take half of the action expert's step on the A100,** against 20% of the prefill and 27% of the vision encoder.
- **On Thor they take 29 to 34% of every block.**
- **Time with no kernel running stays under 4% of every pass,** so the time goes to kernels that run below their limit, not to gaps between them.



## 4. What it means

- **The smallest block is not the cheapest.** π0's 0.3B-parameter action expert takes about as long as its 2.5B-parameter language model, because it runs 10 times and each run is hundreds of tiny kernels.
- **At batch 1, a desktop GPU matches a data-center one.** The RTX 4090 runs a π0 action in 57 ms against the A100's 60.
- **Kernel count is the next bottleneck.** The blocks that run far below their limit are the ones built from many small kernels, so fusing kernels is the next step.
