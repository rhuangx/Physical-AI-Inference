---
title: "Putting It Together"
---

# Putting It Together { .note-title }

## Foreword

A VLA like π0 runs three blocks for every chunk of actions: a vision encoder, a language model and an action expert. The previous notes measured each one alone, and this page lines them up on the RTX 4090 and Thor to see where a chunk's time goes. The main point is that the smallest block, the action expert, costs almost as much as the language model, because it runs again in every denoising step.



## 1. π0's three blocks

π0 is the example throughout. Its three blocks differ less in size than in how often they run and how many tokens each pass reads, and those two things decide what limits each one.

<figure markdown="span">
  ![π0's three blocks. Three camera images of an open drawer with an apple, a workspace, an overhead and a wrist view, each pass through SigLIP into a column of tokens, and Gemma 2B reads them with the prompt tokens. The action expert reads a state token and the noisy actions, loops 10 times, and outputs actions a1 to a50](../assets/putting-it-together/pi0-architecture.svg){ width="100%" }
</figure>

| | Vision encoder, SigLIP at 224 px | Language model, Gemma 2B | Action expert |
|---|---|---|---|
| Tokens per pass | 256 per camera image | About 800, from the images and the prompt | 51, the robot state and 50 noisy actions |
| Passes per chunk | 1, with the 3 cameras in one batch | 1 prefill | 10 denoising steps |
| Bytes moved per chunk | About 2.7 GB | 10 to 12 GB | 10 to 12 GB |
| What sets its cost | The number of cameras and the image resolution | The prompt length | The number of denoising steps |

Counting how often each block runs explains the main finding. The action expert has 0.31B parameters, a sixth of the language model's 1.98B, but it reads its weights 10 times per chunk, 6.2 GB against the language model's 3.96 GB, and moves about as many bytes in all. On Thor, which waits on memory, a block's time follows the bytes it moves, so the two cost almost the same. The token count also decides what limits each pass, because a matmul over more tokens does more work per weight it reads. The prefill's 800 tokens put it above the RTX 4090's ridge point of 164 FLOP/byte but below Thor's 945, and the action expert's 51 tokens put it below both.



## 2. One π0 chunk

π0 outputs a chunk of 50 actions at a time. The figure shows the three blocks timed on their own and added up, with all three cameras in one batch.

<figure markdown="span">
  ![Time of π0's three blocks, each timed on its own, added up for one chunk of 50 actions as horizontal stacked bars split into vision encoder, language model and action expert. RTX 4090: 8.0 + 26.7 + 22.3, about 57 ms. Thor: 12.7 + 58.8 + 49.4, about 121 ms](../assets/putting-it-together/pi0-per-action.svg){ width="100%" }
</figure>

The language model and the action expert take most of each chunk, and the vision encoder only a small share. Thor takes about twice as long as the RTX 4090.

The released π0 is slower than this sum, 153 ms on Thor against 121 ms, because it runs the cameras one at a time and its action expert does not use fused attention. How a model is run changes its time as well as what it is.



## 3. What limits each block

One pass of each block on Thor, coloured by operator: matmuls, fused attention, drawn apart from the matmuls here, and vector kernels, which are norms, elementwise ops and copies. Each bar is a kernel, as wide as its run time and as tall as its estimated share of peak FLOP/s or DRAM bandwidth, and the numbers on the right are the averages.

<figure markdown="span">
  ![Timelines of one pass on Thor, one panel per block with a FLOP/s strip and a DRAM strip, every kernel coloured as matmul, attention or vector and filled to its share of peak, with the pass average on the right. Vision encoder, SigLIP 224 at batch 1: 11% of FLOP/s and 70% of bandwidth over 7.5 ms, matmuls at 18% and 88%, vector kernels 34% of kernel time at 46% of bandwidth. Language model, π0's prefill of 800 tokens: 21% and 63% over 61.0 ms, matmuls at 31% and 54%, vector kernels 30% of kernel time at 90% of bandwidth. Action expert, one denoising step of 50 actions: 3% and 62% over 5.1 ms, matmuls at 4% and 77%, vector kernels 29% of kernel time at 40% of bandwidth. All three blocks are memory-bound](../assets/putting-it-together/operators.svg){ width="100%" }
</figure>

**Every block on Thor is limited by memory.** The DRAM strip is full of tall bars in all three blocks, while the FLOP/s strip stays low. Even the prefill's matmuls, which do the most work per kernel of anything here, use much more of Thor's bandwidth than of its compute.

Vector kernels do almost no arithmetic, so they show up only as spikes in the DRAM strip. In the prefill they move large tensors and run near the bandwidth peak. In the action expert each one touches only 51 tokens, so its matmuls stand out above them, but those matmuls are bound by reading the weights, not by arithmetic, and the expert barely registers in the FLOP/s strip.



## 4. Takeaways

1. **Count weight reads, not parameters.** A small block that runs many times can cost as much as a large one that runs once, as the action expert does next to the language model.
2. **Tokens per pass decide what limits a block.** A pass over many tokens reuses each weight many times, so it can keep compute busy. A pass over a few tokens mostly streams its weights from memory.
3. **On Thor, time follows the bytes moved.** Every block here waits on memory, so a step's time grows with how many passes it runs and how many bytes each pass reads.
