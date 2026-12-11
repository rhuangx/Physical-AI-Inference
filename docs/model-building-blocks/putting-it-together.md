---
title: "Putting It Together"
---

# Putting It Together { .note-title }

## Foreword

A VLA like π0 runs three blocks for every chunk of actions: a vision encoder, a language model and an action expert. The previous notes measured each one alone, and this page lines them up on the same three GPUs to see where a chunk's time goes. The main point is that the smallest block, the action expert, costs about as much as the language model, because it runs again in every denoising step with kernels too small to fill a large GPU.



## 1. Side by side

π0 is the example throughout. Its three blocks differ less in size than in how often they run and how many tokens each pass reads, and those two things decide what limits each one.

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

π0 outputs a chunk of 50 actions at a time. The figure shows the three blocks timed on their own and added up, with all three cameras in one batch.

<figure markdown="span">
  ![Time of π0's three blocks, each timed on its own, added up for one chunk of 50 actions as stacked bars split into vision encoder, language model and action expert. A100: 6.6 + 22.4 + 30.9, about 60 ms. RTX 4090: 8.0 + 26.7 + 22.3, about 57 ms. Thor: 12.7 + 58.8 + 49.4, about 121 ms](../assets/putting-it-together/pi0-per-action.svg){ width="100%" }
</figure>

The language model and the action expert take most of each chunk, and the vision encoder only a small share. Thor takes about twice as long as the A100 or the RTX 4090, while the RTX 4090 keeps pace with the A100 at half its peak FLOPS and bandwidth.

The released π0 is slower than this sum. Its full step takes 80 ms on the A100, 65 ms on the RTX 4090 and 153 ms on Thor, as measured in the π0 and π0.5 note, because it runs the cameras one at a time and its action expert does not use fused attention. In that full step **the RTX 4090 is ahead of the A100**, since the A100 loses the most time in the action expert.



## 3. What limits each block

The first figure shows, for each block, the average over one pass of every kernel's estimated share of peak FLOP/s in the top panel, or of peak DRAM bandwidth in the bottom one, weighted by its run time, with idle gaps counted as 0.

<figure markdown="span">
  ![Average shares over one pass as bars, one group per GPU with one bar per block, in two panels on the same scale. Share of peak FLOP/s: A100 vision encoder 18%, language model prefill 47%, action expert 3%. RTX 4090: 43%, 76%, 10%. Thor: 11%, 21%, 3%. Share of peak DRAM bandwidth: A100 19%, 26%, 11%. RTX 4090: 46%, 34%, 36%. Thor: 70%, 63%, 62%](../assets/putting-it-together/utilization.svg){ width="100%" }
</figure>

**Large kernels use more of a large GPU's compute.** The language model's prefill, with its long sequence, is the only block that comes close to the compute peak of the A100 and RTX 4090. The vision encoder at batch 1 and the action expert launch kernels too small to fill the A100, so they stay low on both FLOP/s and bandwidth there. Thor is different, because its bandwidth is low enough that every block sits near its memory limit while using only a small part of its FLOP/s.

The second figure splits each block's time per pass into matmuls, which include fused attention, vector kernels, which are elementwise ops, norms, softmax and copies, and time with no kernel running.

<figure markdown="span">
  ![Time per pass with CUDA graphs, split into matmul, vector and time with no kernel running, one panel per block. Vision encoder, SigLIP 224 at batch 1: A100 2.81, 1.04 and 0 ms, RTX 4090 2.34, 0.54 and 0.11 ms, Thor 4.95, 2.55 and 0.04 ms. Language model, π0's prefill of 800 tokens: A100 17.9, 4.41 and 0.12 ms, RTX 4090 22.6, 3.07 and 0.26 ms, Thor 42.5, 18.5 and 0 ms. Action expert, one denoising step: A100 1.95, 1.92 and 0 ms, RTX 4090 1.47, 0.88 and 0 ms, Thor 3.57, 1.49 and 0.10 ms](../assets/putting-it-together/op-split.svg){ width="100%" }
</figure>

On the A100, vector kernels take about half of the action expert's step, against a fifth of the prefill and a little over a quarter of the vision encoder, because the expert's matmuls are so small that the norms and elementwise ops around them weigh almost as much. On Thor vector kernels take roughly a third of every block. Time with no kernel running stays under 4% of every pass, so the time goes to kernels that run below their limit, not to gaps between them.



## 4. What it means

The smallest block is not the cheapest. π0's 0.3B-parameter action expert takes about as long as its 2.5B-parameter language model, because it runs 10 times and each run is hundreds of tiny kernels. That is also why, at batch 1, **a desktop GPU can beat a data-center one**, and the released π0 finishes a chunk sooner on the RTX 4090 than on the A100. Work per kernel decides how full a large GPU gets. The prefill launches more than twice as many kernels as the vision encoder, but each does far more work, so it uses the A100 and RTX 4090 best.
