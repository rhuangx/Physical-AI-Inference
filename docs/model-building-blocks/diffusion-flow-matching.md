---
title: "Diffusion & Flow Matching"
---

# Diffusion & Flow Matching { .note-title }

## Foreword

A VLA ends by turning what it sees into motor commands. OpenVLA decodes them as tokens from its language model. π0 and π0.5 instead hand the language model's KV cache to a small **action expert**, which generates a whole chunk of actions with **flow matching**, a close relative of diffusion. Measured, ten denoising steps of π0's action expert take two to ten times their roofline on every GPU, because each step is a long chain of kernels too small to fill the GPU, and the RTX 4090 finishes a chunk before the A100. This note covers how diffusion and flow matching generate actions, and why the number of denoising steps sets the latency of the action head.



## 1. Background

### 1.1 Multimodal actions

Demonstrations rarely agree. To pass an obstacle, one operator goes left and another goes right. Both are good, but a network trained to regress the action minimizes the average error, so it learns the mean of the two, which drives straight into the obstacle.

A [generative model](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf) learns the whole distribution of actions instead and samples from it, so each sample commits to one way around. Diffusion and flow matching are the two that VLAs use. OpenVLA's tokens solve the same problem a different way: picking one of 256 bins per dimension is also sampling from a distribution.

<figure markdown="span">
  ![Two panels, each with a robot at the bottom, a goal at the top, an obstacle in between, and two demonstrated paths, one passing left of the obstacle and one passing right. Left, regression learns the average: a dashed path goes straight up from the robot and stops at the obstacle with a cross. Right, a generative model picks a side: its sampled paths follow either the left or the right demonstration](../assets/diffusion-flow-matching/multimodal.svg){ width="85%" }
</figure>

### 1.2 Diffusion

[Diffusion](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) learns to undo noise. The forward process defines $T$ noise levels for a clean action chunk $\mathbf{x}_0$, each step mixing in fresh Gaussian noise:

$$
\mathbf{x}_t = \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_{t-1}
$$

Each $\alpha_t$ is slightly below 1. The steps combine into one jump, $\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ with $\bar\alpha_t = \prod_{s=1}^{t} \alpha_s$. The noise schedule makes $\bar\alpha_T$ close to zero, so $\mathbf{x}_T$ is approximately Gaussian noise. During training, you pick a random $t$, create $\mathbf{x}_t$ directly and train a network $\boldsymbol{\epsilon}_\theta$ to predict $\boldsymbol{\epsilon}$ from $\mathbf{x}_t$, $t$ and the observation. Sampling runs this backwards: start from Gaussian noise and remove a little of the predicted noise at each step until clean actions remain.

**Each denoising step runs the denoising network once on the entire action chunk**, so a 10-step sampler uses 10 network passes to generate all 50 actions. DDPM, the original sampler, uses 1000 steps for images and about 100 for robot actions. DDIM skips steps and gets robot actions down to about 10.

<figure markdown="span">
  ![Four panels showing one action dimension across the 50 actions of a chunk. Noise: a jagged random line. Step 3 of 10: still jagged but smaller. Step 7 of 10: mostly smooth with some jitter. Action chunk, step 10 of 10: a smooth curve. The arrows between the panels are labelled 3 passes, 4 passes and 3 passes](../assets/diffusion-flow-matching/denoising.svg){ width="100%" }
</figure>

### 1.3 Flow matching

[Flow matching](https://diffusionflow.github.io/) connects the noise $\boldsymbol{\epsilon}$ and the action chunk $\mathbf{a}$ with a straight line instead:

$$
\mathbf{x}_\tau = (1 - \tau)\,\boldsymbol{\epsilon} + \tau\,\mathbf{a}, \qquad \tau \in [0, 1]
$$

The network $\mathbf{v}_\theta$ learns the velocity along that line, $\mathbf{a} - \boldsymbol{\epsilon}$. Sampling starts from noise at $\tau = 0$ and takes Euler steps of size $\Delta$ until $\tau = 1$:

$$
\mathbf{x}_{\tau + \Delta} = \mathbf{x}_\tau + \Delta \cdot \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \text{observation})
$$

Sampling follows a smooth, deterministic path with no fresh noise added along the way, so a few large steps track it well. π0 and π0.5 use 10 steps of $\Delta = 0.1$.

The cost structure is the same as diffusion, one network pass per step. Whether the path is random depends on the sampler, not on the choice between the two. DDPM adds fresh noise at every step, while DDIM and flow matching add none, which is why both work with few steps.

<figure markdown="span">
  ![Two rows, each taking one sample from a cloud of Gaussian noise on the left to a bean-shaped action distribution on the right. DDPM, which adds fresh noise at every step: the path is jagged. Flow matching or DDIM, which add none: the path is a smooth curve](../assets/diffusion-flow-matching/paths.svg){ width="100%" }
</figure>

### 1.4 Action chunks

π0 does not predict one action per pass. It predicts a **chunk** of $H = 50$ future actions, each a vector of joint targets. π0 controls robots at up to 50 Hz, so one 10-step sampling run covers up to 50 control ticks, a second of motion at the fastest rate.

The 50 actions are denoised together, which also keeps the motion smooth across the chunk.



## 2. Theoretical cost

### 2.1 FLOPs

π0's denoiser, its action expert, is a 311M-parameter transformer with 18 layers. Each step it reads 51 tokens, the robot state and the 50 noisy actions, and attends to the 800 tokens the language model left in its KV cache. With $P$ its matmul parameters and $N = 51$ its tokens, $L = 18$ its layers and $d_\text{attn} = 2048$ its query width:

$$
\text{FLOPs per step} \approx 2PN + 4L\,N\,(N + 800)\,d_\text{attn}
$$

That is about 38 GFLOPs per step and 0.38 TFLOPs for 10 steps, only 12% of the 3.27 TFLOPs of π0's language model prefill.

??? note "Derivation: FLOPs"
    - Per layer: attention $1024 \times (2048 + 256 + 256) + 2048 \times 1024 \approx 4.7$M ($Q$ and the output projection are $8 \times 256 = 2048$ wide, $K$ and $V$ have one head of 256), gated MLP $3 \times 1024 \times 4096 \approx 12.6$M, total $\approx 17.3$M
    - $P = 18 \times 17.3\text{M} \approx 311$M
    - Matmuls: $2 \times 311\text{M} \times 51 \approx 31.8$ G
    - Attention: $4 \times 18 \times 51 \times 851 \times 2048 \approx 6.4$ G, with $d_\text{attn} = 2048$ the query width
    - Per step $\approx 38.2$ G, 10 steps $\approx 382$ G, $382\text{ G} \div 3.27\text{ T} \approx 12\%$

### 2.2 Bytes and intensity

Every step reads all the expert's weights, 0.62 GB, plus the language model's 15 MB KV cache. Leaving out the activations and spreading that over 51 tokens gives

$$
I \approx 60 \text{ FLOP/byte}
$$

below the ridge point of all three GPUs (A100 153, RTX 4090 164, Thor 945), so **every step is memory-bound**. It behaves like the language model's decode, with 51 rows instead of 1.

Over 10 steps the expert reads 6.4 GB, 1.6× the 3.96 GB of π0's whole prefill. It does an eighth of the FLOPs but moves more bytes.

A chunk can run no faster than its FLOPs at peak FLOP/s, or its bytes at peak bandwidth. The larger of the two is its **roofline time**, which section 3.2 compares with the measured times.

??? note "Derivation: bytes, intensity and roofline times"
    - Weights: $311\text{M} \times 2$ bytes $\approx 0.62$ GB
    - KV cache: $800 \times 18.4$ KB $\approx 15$ MB (Language Models note, 1.4)
    - $I$: $38.2\text{ G} \div 0.638\text{ GB} \approx 60$ FLOP/byte
    - 10 steps: $10 \times 0.638 \approx 6.4$ GB, $6.4 \div 3.96 \approx 1.6\times$
    - Peaks, BF16 dense: A100 312 TFLOP/s and 2,039 GB/s, RTX 4090 165.2 TFLOP/s and 1,008 GB/s, Thor 258 TFLOP/s and 273 GB/s
    - Roofline time for one chunk, 10 steps of 50 actions: $\max(382\text{ G} \div \text{peak FLOP/s},\ 6.4\text{ GB} \div \text{peak bandwidth})$. Bandwidth sets it on every GPU: $6.4\text{ GB} \div 2{,}039\text{ GB/s} \approx 3.14$ ms on the A100, $6.4 \div 1{,}008 \approx 6.35$ ms on the 4090 and $6.4 \div 273 \approx 23.4$ ms on Thor, against 1.22, 2.31 and 1.48 ms for the FLOPs

### 2.3 Step and chunk scaling

Since each step is a full weight read, the head's time grows linearly with the number of steps $K$. Halving $K$ halves it.

The chunk length barely matters. Doubling the chunk to 100 actions doubles the FLOPs but not the weight read, and the intensity (≈ 120) stays below every ridge point. In theory, each step still costs about one read of the weights.



## 3. Profiling

### 3.1 Setup

- **Language model cache:** random keys and values for an 800-token prefix. Gemma itself never runs, since its prefill is measured in the Language Models note.
- **One chunk:** 10 Euler steps over a chunk of 50 actions, captured whole in one CUDA graph.
- **Sweeps:** 1 to 10 steps, and chunks of 10 to 200 actions.
- **Timing:** batch 1, 20 warmup runs, then the median of 100, with CUDA graphs, which capture the whole run once and replay it with a single launch.

### 3.2 Roofline vs measured

One chunk's roofline time from section 2.2, against its measured time:

<figure markdown="span">
  ![Time per chunk, 10 steps of 50 actions, with the roofline next to the measured time per GPU. The measured bars are split into matmul and vector. A100: 3.1 and 30.9 ms. RTX 4090: 6.3 and 22.3 ms. Thor: 23.4 and 49.4 ms. Vector kernels take about half of the A100's time, and matmuls the larger part on the RTX 4090 and Thor](../assets/diffusion-flow-matching/ideal-vs-measured.svg){ width="100%" }
</figure>

The action expert is small, but a chunk runs it ten times, and each run is a long chain of small kernels, so the measured time sits well above the roofline on every GPU. The gap is widest on the A100, which spends as long on the vector kernels as on the matmuls, because each of them is too small to use its compute or its bandwidth. **The RTX 4090 finishes first** despite having half the bandwidth, and most of its time goes to the matmuls rather than the vector kernels.

### 3.3 Utilization over time

One denoising step with CUDA graphs. Each bar is a kernel: width is its run time. Its height is its estimated share of peak FLOP/s in the top strip of each GPU and of peak DRAM bandwidth in the bottom one. Each kernel is a matmul, which here includes fused attention, or a vector kernel: elementwise ops, norms, softmax and copies. Gaps are time with no kernel running. The numbers on the right are the whole step's averages.

<figure markdown="span">
  ![One denoising step of 50 actions per GPU, drawn as bars as long as each kernel ran, colored matmul or vector, in one strip of each kernel's share of peak FLOP/s and one of its share of peak DRAM bandwidth. Many short kernels, mostly vector, sit low with a few taller matmuls between them. A100: 3.9 ms, 3% of peak FLOP/s and 11% of peak DRAM bandwidth on average. RTX 4090: 2.4 ms, 10% of peak FLOP/s and 36% of peak DRAM bandwidth on average. Thor: 5.1 ms, 3% of peak FLOP/s and 62% of peak DRAM bandwidth on average](../assets/diffusion-flow-matching/timeline.svg){ width="100%" }
</figure>

Each step is a long chain of tiny operations, mostly vector kernels, and **none of them can fill a large GPU**, so the A100 leaves most of its compute and bandwidth unused. Thor is small enough that the same step comes close to its memory limit instead. There most of the step goes to the matmuls, which wait on memory as they read all the weights again.

### 3.4 Steps and chunk length

<figure markdown="span">
  ![Two panels, one line per GPU. Left, time per chunk against denoising steps from 1 to 10 at 50 actions: straight lines through the origin, reaching 31 ms on A100, 22 ms on RTX 4090 and 49 ms on Thor. Right, time per chunk against chunk length from 10 to 200 actions at 10 steps: shallow lines, rising from 28 to 40 ms on A100, 21 to 30 ms on RTX 4090 and 43 to 72 ms on Thor](../assets/diffusion-flow-matching/steps-chunk.svg){ width="100%" }
</figure>

**Extra steps are expensive, and extra actions are cheap.** Time grows in a straight line with the number of denoising steps, because each step is repeated work that reads all the expert's weights again. A longer chunk adds much less, since the weights are read once per step however many actions the chunk holds, though the rise is steeper on Thor than on the other two.
