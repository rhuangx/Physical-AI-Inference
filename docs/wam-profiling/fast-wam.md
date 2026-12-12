---
title: "Fast-WAM"
---

# Fast-WAM { .note-title }

## Foreword

[Fast-WAM](https://arxiv.org/pdf/2603.16666) is a 6B World Action Model built on the Wan2.2 5B video model, with a 1B action expert next to it. It learns to predict future video in training but can skip it on the robot, reading only the current frame once before it denoises the actions. This note uses the Optional IDM [checkpoint](https://huggingface.co/yuanty/fastwam) trained on [LIBERO](https://arxiv.org/pdf/2306.03310), which runs either way: straight from the current frame, or by first imagining the future video. Measured, a first-frame call finishes inside the 0.5 s of actions the LIBERO evaluation runs between calls on both the A100 and Thor, an IDM call only on the A100, and the RTX 4090 cannot even load the model. This note covers what runs in each mode, what each should cost, and how fast each runs on the A100 and Thor.



## 1. Background

### 1.1 One step

Every call, Fast-WAM reads a workspace and a wrist camera at 224 × 224, the instruction and the robot's state, and outputs 32 actions, 1.6 s of motion at 20 Hz. The released LIBERO evaluation runs the first 10 and then calls again. Four stages do the work: T5 encodes the instruction, the video VAE encodes the current frame, the video expert reads it once into a KV cache, and the action expert denoises the actions in 10 steps.

<figure markdown="span">
  ![Fast-WAM, 6B parameters. T5 encodes the instruction, a video VAE encodes the current frame, and a linear layer encodes the robot state. The video model, Wan2.2 with 5B parameters, runs one pass, and its KV cache goes to a 1B action model, which also reads the text and state, reuses the cache at each of its 10 denoising steps and outputs 32 actions. Future video is predicted only in training](../assets/history-of-wams/fast-wam.svg){ width="100%" }
</figure>

### 1.2 What it sees

The workspace and wrist views are placed side by side as one frame, so the video model sees a single image. Wan2.2's VAE shrinks video 16× in height and width and 4× in time, so the current frame alone becomes one latent frame, and 2 × 2 patches cut it into the video expert's tokens. The robot's state, 8 numbers for the end-effector pose and the two gripper fingers, goes through a linear layer to the width of T5's output and becomes one more token next to the instruction, which is wrapped in a sentence about a robot's video. Each action is 7 numbers, a change of the end-effector pose and the gripper command.

<figure markdown="span">
  ![A workspace and a wrist camera image of 224 × 224 go side by side into one frame of 224 × 448. The Wan2.2 VAE shrinks it 16× in height and width into one latent frame of 14 × 28 × 48, and 2 × 2 patches make 98 tokens of width 3072. Tokens per pass, drawn to scale: the video expert reads 98 tokens of the current frame, or 294 in IDM mode with 196 more for the future frames. The action expert reads 32 action tokens, which also read the video's keys. Both experts read 128 text tokens and 1 state token, 129 in all, in cross-attention](../assets/fast-wam/frame.svg){ width="100%" }
</figure>

### 1.3 Two experts

Fast-WAM is a Mixture of Transformers. Each expert keeps its own weights, and the two meet only in self-attention, where the actions read the video's keys and values. The video expert is [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)'s transformer, 5.00B parameters, and its noise level is set per token, so the current frame can stay clean while the future is noisy. The action expert, 1.02B parameters, is the same transformer made narrower, with weights that start as Wan2.2's. Its attention keeps the video's heads, so its queries match the video's keys.

<figure markdown="span">
  ![One of 30 layers. The video expert works on 98 or 294 tokens of width 3072 and the action expert on 32 tokens of width 1024. Each has its own Q, K and V projections, 3072 to 3 × 3072 for video and 1024 to 3 × 3072 for actions, which meet in one shared self-attention with 24 heads of 128. After it, each expert has its own output projection, 3072 to 3072 and 3072 to 1024, its own cross-attention to the same 129 text and state tokens, and its own MLP, 3072 to 14,336 to 3072 for video and 1024 to 4096 to 1024 for actions](../assets/fast-wam/transformer.svg){ width="100%" }
</figure>

### 1.4 Who sees what

Video never reads the actions, so the video tokens can run once, ahead of the actions, and their keys and values serve every action step. The current frame reads only itself, so it is encoded the same way whether the future is imagined or not. In training, each sample lets the actions see either the whole video or only the current frame, with even odds, which is why one checkpoint runs in either mode.

<figure markdown="span">
  ![Two attention masks drawn to scale, queries in rows and keys in columns. First-frame mode, 130 tokens: the 98 tokens of the current frame attend only to themselves, and the 32 action tokens attend to the frame and to each other. IDM mode, 326 tokens: the current frame attends only to itself, the 196 future tokens attend to the current frame and the future, and the 32 actions attend to all 294 video tokens and to each other. No video token attends to the actions. Because the frame never reads the actions, its keys and values are computed once](../assets/fast-wam/mask.svg){ width="100%" }
</figure>

### 1.5 Three ways to run

In first-frame mode, which is Fast-WAM itself, the video expert runs once over the current frame and keeps its keys and values, and every action step reads that same cache. In IDM mode the video expert first denoises the future, 2 more latent frames, and one more pass then turns the clean video into the cache the action expert reads. The [released code](https://github.com/yuantianyuan01/FastWAM) skips the VAE decode, since acting needs only the actions. IDM with video adds that decode, which turns the 3 latent frames into images of 224 × 448, 1.6 s of future at 5 frames per second. T5 runs on every call in all three modes, and no mode uses guidance, so each step is a single pass.

<figure markdown="span">
  ![The passes one call makes in each mode. First frame, Fast-WAM: T5, the VAE encode, 1 pass of the video expert over 98 tokens that fills the KV cache, then 10 action expert passes, giving 32 actions. IDM, future video then actions: T5, the VAE encode, 10 video expert passes over 294 tokens, 1 cache pass, then 10 action expert passes, giving 32 actions. IDM with video: the same as IDM, then a VAE decode of 9 frames, giving 32 actions and 9 frames](../assets/fast-wam/modes.svg){ width="100%" }
</figure>

### 1.6 Speed and success

The model card reports scores on LIBERO, 40 tasks with 50 trials each, for both modes from this one checkpoint, and **imagining the future adds less than a point**. The reported times come from the paper, on an RTX 5090D, and from a later code update that compiles the first-frame mode, on an RTX 4090.

| Mode | LIBERO average | Reported time per call |
|---|---|---|
| First frame | 97.75% | 190 ms, later 110 ms |
| IDM | 98.55% | 810 ms |



## 2. Theoretical cost

### 2.1 FLOPs

One call in each mode, with 10 denoising steps:

| Stage | First frame | IDM | IDM with video |
|---|---|---|---|
| umt5-xxl, instruction | 1.19 T | 1.19 T | 1.19 T |
| VAE encode, 1 frame | 0.47 T | 0.47 T | 0.47 T |
| Video expert | 1.02 T, 1 pass | 30.69 T, 11 passes | 30.69 T, 11 passes |
| Action expert, 10 passes | 1.05 T | 1.08 T | 1.08 T |
| VAE decode, 9 frames | none | none | 17.06 T |
| Total per call | 3.74 T | 33.43 T | 50.48 T |
| Per action | 0.12 T | 1.04 T | 1.58 T |

??? note "Derivation: FLOPs"
    - Counting 2 FLOPs per multiply-add, and only the convolutions in the VAE
    - Video expert, per layer and token: Q, K, V and output $4 \times 3072^2 \approx 37.7$M, the query and output of cross-attention $2 \times 3072^2 \approx 18.9$M, MLP $2 \times 3072 \times 14{,}336 \approx 88.1$M, 144.7M multiply-adds in all
    - One video pass over $N$ tokens and 30 layers: linear layers $2 \times 144.7\text{M} \times N \times 30$, keys and values of the 129 context tokens $2 \times 129 \times 2 \times 3072^2 \times 30 \approx 0.146$ TFLOPs, the noise embedding of every token, 3072 → 18,432, $2 \times N \times 66.8\text{M}$, self-attention $4 \times N^2 \times 3072 \times 30$ and cross-attention $4 \times N \times 129 \times 3072 \times 30$
    - With $N = 98$ that is 1.02 TFLOPs, and with $N = 294$ it is 2.79. IDM runs 10 passes and a cache pass, $11 \times 2.79 \approx 30.69$
    - Action expert, per layer and token: Q, K, V and output $4 \times 1024 \times 3072 \approx 12.6$M, the query and output of cross-attention $2 \times 1024 \times 3072 \approx 6.3$M, MLP $2 \times 1024 \times 4096 \approx 8.4$M, 27.3M in all
    - One action pass over 32 tokens: linear layers $2 \times 27.3\text{M} \times 32 \times 30 \approx 52.3$ GFLOPs, keys and values of the 129 context tokens $2 \times 129 \times 2 \times 1024 \times 3072 \times 30 \approx 48.7$, attention to 130 or 326 keys and the text embedding 4.4 or 6.7. That is 105 or 108 GFLOPs per pass
    - umt5-xxl over 128 tokens: $2 \times 128 \times 24 \times (4 \times 4096^2 + 3 \times 4096 \times 10{,}240) + 4 \times 128^2 \times 4096 \times 24 \approx 1.19$ TFLOPs
    - VAE encode of one frame of 224 × 448, cut into 2 × 2 patches first: 0.47 TFLOPs, 0.14 at 112 × 224, 0.12 each at 56 × 112 and 28 × 56, and 0.07 at 14 × 28 and after
    - VAE decode of 3 latent frames into 9 images: 17.06 TFLOPs, 0.84 at 14 × 28, 3.81 at 28 × 56 over 5 frames, 6.72 at 56 × 112 over 9 frames and 5.69 at 112 × 224 over 9 frames
    - Totals: first frame $1.19 + 0.47 + 1.02 + 10 \times 0.105 \approx 3.74$ TFLOPs, IDM $1.19 + 0.47 + 30.69 + 10 \times 0.108 \approx 33.43$, and IDM with video $33.43 + 17.06 \approx 50.48$. Per action, divided by 32
    - Parameters from the shapes: video expert 5.00B, of which the 30 layers are 4.91B, action expert 1.02B and the state layer 0.04M. In BF16 that is 12.04 GB, the size of the checkpoint file. umt5-xxl 5.68B and the VAE 705M, 150M to encode and 555M to decode

### 2.2 Bytes and intensity

The released code runs in BF16. Its weights are 24.8 GB, 23.1 GiB, which leaves the RTX 4090's 23.5 GiB too little room for the workspace and CUDA context that loading also needs, so its column is only what the model would cost on it. AI is the arithmetic intensity, the FLOPs a part does per byte it moves. The number next to each GPU is its ridge point. Below it memory limits the speed, and above it compute does.

| | AI | A100 (153) | RTX 4090 (164) | Thor (945) |
|---|---|---|---|---|
| umt5-xxl | 119 | memory-bound | memory-bound | memory-bound |
| VAE encode | 400 | compute-bound | compute-bound | memory-bound |
| Video expert, 98 tokens | 90 | memory-bound | memory-bound | memory-bound |
| Video expert, 294 tokens | 197 | compute-bound | compute-bound | memory-bound |
| Action expert | 43 | memory-bound | memory-bound | memory-bound |
| VAE decode | 1,024 | compute-bound | compute-bound | compute-bound |
| **First frame, whole call** | **80** | **memory-bound** | **memory-bound** | **memory-bound** |
| **IDM, whole call** | **174** | **compute-bound** | **compute-bound** | **memory-bound** |
| **IDM with video, whole call** | **242** | **compute-bound** | **compute-bound** | **memory-bound** |

Each part's roofline time, added up for one call, and that time over the 1.6 s a chunk of 32 actions lasts:

| | A100 | RTX 4090 | Thor |
|---|---|---|---|
| First frame | 24 ms, 0.015 | 48 ms, 0.030 | 172 ms, 0.11 |
| IDM | 117 ms, 0.073 | 223 ms, 0.14 | 703 ms, 0.44 |
| IDM with video | 172 ms, 0.11 | 327 ms, 0.20 | 769 ms, 0.48 |

??? note "Derivation: bytes and intensity"
    - Weights in BF16: the video expert 10.0 GB, read once per pass, the action expert 2.04 GB per pass, and umt5-xxl 9.3 GB without its embedding table
    - All weights: video expert 10.0 GB, action expert 2.04, umt5-xxl 11.36 with its embedding table and the VAE 1.41, 24.8 GB or 23.1 GiB. The RTX 4090 has 23.5 GiB in all, so about 0.4 GiB would be left for the CUDA context and the workspace
    - Video pass activations: about 40 reads or writes of $N \times 3072$ and 6 of $N \times 14{,}336$ per layer, 1.4 GB at 98 tokens and 4.1 GB at 294. A pass moves 11.4 or 14.2 GB, and $1.02 \div 11.4 \approx 90$ and $2.79 \div 14.2 \approx 197$ FLOP/byte
    - Action pass: 2.04 GB of weights, the cache of 30 layers, $30 \times 2 \times 3072 \times 2$ bytes per video token, 36 MB at 98 tokens and 108 MB at 294, and 0.35 GB of activations. That is 2.43 or 2.50 GB, and $0.105 \div 2.43 \approx 43$ FLOP/byte
    - umt5-xxl: 9.3 GB of weights and 0.8 GB of activations over 128 tokens, $1.19 \div 10.0 \approx 119$ FLOP/byte
    - VAE: about 20 reads or writes of each residual block's activations, counting the padded copy each causal convolution makes, plus its weights. Encode 1.2 GB and $0.47 \div 1.2 \approx 400$, decode 16.7 GB and $17.06 \div 16.7 \approx 1{,}024$ FLOP/byte
    - Whole call: first frame 46.8 GB and $3.74 \div 46.8 \approx 80$, IDM 192.0 GB and 174, IDM with video 208.6 GB and 242 FLOP/byte
    - BF16 peaks: A100 312 TFLOPS and 2,039 GB/s, RTX 4090 165.2 and 1,008, Thor 258 and 273. Ridge points 153, 164 and 945
    - Roofline time per call, $\max(\text{FLOPs} \div \text{peak FLOP/s}, \text{bytes} \div \text{peak bandwidth})$ for each part, added up. First frame on the A100: T5 4.9 ms, VAE encode 1.5, video pass 5.6 and action passes 11.9, 23.9 ms in all. On Thor: 36.7, 4.3, 41.8 and 88.8, 171.6 ms
    - IDM on the A100: 4.9 + 1.5 + 89.4 for the 10 video passes + 8.9 for the cache pass + 12.2 for the action passes, 117.0 ms. On the RTX 4090 223.3 ms, and on Thor 703.2 ms, of which the 10 video passes take 518.9. The VAE decode adds 54.7, 103.2 and 66.1 ms
    - A chunk of 32 actions at LIBERO's 20 Hz lasts 1.6 s. The released LIBERO evaluation runs 10 of them, 0.5 s, before it calls again. Against those 0.5 s, IDM on Thor takes 1.41 and IDM with video 1.54



## 3. Profiling

The RTX 4090 runs out of memory while loading the model, with 23.51 of its 23.52 GiB in use, so this section covers the A100 and Thor.

### 3.1 Setup

- **Inputs:** a random workspace and wrist image at 224 × 224, placed side by side, a random robot state of 8 numbers inside the dataset's range, and the LIBERO instruction "pick up the black bowl between the plate and the ramekin and place it on the plate". The inputs are already on the GPU.
- **One call:** in first-frame mode T5, the VAE encode, 1 video pass that fills the KV cache and 10 action passes. IDM adds 10 video passes over 3 latent frames before the cache pass, and IDM with video adds the VAE decode of 9 frames. A call ends with the 32 actions on the CPU, and they match the released call exactly.
- **Timing:** batch 1, 3 warmup calls, then the median of 30, in BF16 with the video and action experts compiled as the released evaluation compiles them. The peak memory is 23.4 to 24.4 GiB on the A100 and 23.3 to 24.3 GiB on Thor.

### 3.2 Roofline vs measured

One call's roofline time from section 2.2 in each mode, against its measured time, split into T5, the VAE encode, the video expert's passes, the action expert's 10 passes and the VAE decode:

<figure markdown="span">
  ![Fast-WAM time per call in three panels on the same axis, with the roofline next to the measured time per GPU. The measured bars are split into T5, VAE encode, video expert, action expert, VAE decode and other. First frame: A100 roofline 23.9 ms, measured 114 ms, of which 26.3 ms T5, 8.0 ms VAE encode, 13.1 ms video expert, 55.7 ms action expert and 10.6 ms other. Thor roofline 172 ms, measured 265 ms, of which 54.2, 15.8, 49.8, 134.4 and 10.3 ms. IDM: A100 roofline 117 ms, measured 459 ms, of which 30.4, 10.0, 266.0, 139.5 and 13.2 ms. Thor roofline 703 ms, measured 931 ms, of which 53.9, 15.9, 702.5, 146.8 and 12.3 ms. IDM with video: A100 roofline 172 ms, measured 618 ms, of which 30.7 ms T5, 10.2 ms VAE encode, 266.7 ms video expert, 157.1 ms action expert, 121.2 ms VAE decode and 31.8 ms other. Thor roofline 769 ms, measured 1376 ms, of which 53.9, 15.8, 704.0, 146.8, 432.2 and 23.7 ms](../assets/fast-wam/ideal-vs-measured.svg){ width="100%" }
</figure>

In first-frame mode **the action expert takes the most time** on both GPUs, because it runs 10 times and each pass reads all of its weights for only 32 tokens. Thor is waiting on memory there, while on the A100 the kernels are too small to fill the GPU. In IDM the video expert's passes take most of the call instead, and Thor comes closest to its roofline. On the A100 the same action passes take far longer in IDM than in first-frame mode, because the GPU waits on the CPU between their kernels. T5 is repeated work, since it encodes the same instruction on every call, and on the A100 it also waits on the CPU. The VAE decode adds the most on Thor, where it runs far from both of its peaks to make images that acting never reads.

### 3.3 Utilization over time

One call, recorded under PyTorch's profiler, in two strips per GPU. Each bar is a kernel or a run of very short ones: width is its run time and color its part. Its height is its estimated share of peak FLOP/s in the top strip and of peak DRAM bandwidth in the bottom one, both from the shapes of its inputs. Hatched time is kernels with no estimate, and where most of a stretch has none it shows no average. Gaps are time with no kernel running. The number above each section is its average, and the one on the right is the whole call's. The profiler slows the A100's CPU further, so its call is longer here than in the timed runs.

**One first-frame call:** the VAE encode, T5, one video pass over the current frame and 10 action passes, for 32 actions.

<figure markdown="span">
  ![One first-frame call per GPU, drawn as bars as long as each kernel ran, colored by part, in one strip of each kernel's share of peak FLOP/s and one of its share of peak DRAM bandwidth, with kernels that have no estimate hatched. The VAE encode comes first, then T5, the video pass and 10 action passes. A100: 136.2 ms under the profiler, peak FLOP/s 60% in the VAE encode and 26% in T5, peak DRAM bandwidth 14% and 44%, and no estimate for 73% of the kernel time, nearly all of it in the video and action experts. Thor: 259.8 ms, peak FLOP/s 38% in the VAE encode, 9% in T5, 8% in the video expert and 4% in the action expert, 8% on average, and peak DRAM bandwidth 42%, 81%, 83% and 73%, 72% on average](../assets/fast-wam/timeline-first-frame.svg){ width="100%" }
</figure>

Thor is waiting on memory in T5 and both experts, which use far more of its bandwidth than of its FLOP/s, as section 2.2 predicts. Its longest stretch is the action expert, 10 passes of small kernels that each read the expert's weights again. On the A100 the VAE encode is well used, while T5 reaches neither peak, because the GPU waits on the CPU to launch its many small kernels.

**One IDM call:** the same, with 10 video passes over the current and future frames before the cache pass.

<figure markdown="span">
  ![One IDM call per GPU, drawn the same way. The VAE encode and T5 come first, then 10 video passes and the cache pass, then 10 action passes. A100: 636.0 ms under the profiler, peak FLOP/s 60% in the VAE encode and 26% in T5, peak DRAM bandwidth 14% and 44%, and no estimate for 88% of the kernel time, nearly all of it in the video and action experts. Thor: 1000.6 ms, peak FLOP/s 9% in T5, 20% in the video expert and 3% in the action expert, 15% on average, and peak DRAM bandwidth 80%, 80% and 69%, 71% on average](../assets/fast-wam/timeline-idm.svg){ width="100%" }
</figure>

The video expert's passes take most of the call, and on Thor they keep its memory busy almost the whole time, which is why Thor lands closest to its roofline in this mode. With the future frames each weight serves more tokens, so the video expert's share of peak FLOP/s on Thor rises above first-frame mode, but it is still waiting on memory.

### 3.4 Before the action

Everything above has to finish before the robot gets its 32 actions. The released LIBERO evaluation runs 10 of them, 0.5 s at 20 Hz, and then calls again. The real-time ratio is the time a call takes divided by those 0.5 s. Below 1, the next call could be ready before the robot runs out of actions, if it were computed while the robot moves.

<figure markdown="span">
  ![Time per call in each mode per GPU, stacked by part, against a dashed line at 500 ms, the 10 actions the evaluation runs between calls. A100: first frame 114 ms, real-time ratio 0.23, IDM 459 ms, 0.92, and IDM with video 618 ms, 1.24. Thor: first frame 265 ms, 0.53, IDM 931 ms, 1.86, and IDM with video 1376 ms, 2.75](../assets/fast-wam/before-the-action.svg){ width="100%" }
</figure>

The first-frame mode keeps up on both GPUs. IDM keeps up only on the A100, by a narrow margin, and on Thor its video passes alone take longer than the robot's actions last. The decode pushes both GPUs past the line, since **the future video is extra work** that acting never reads.
