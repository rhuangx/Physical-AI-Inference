---
title: "Putting It Together"
---

# Putting It Together { .note-title }

## Foreword

The previous notes profiled seven VLAs one at a time. This page compares them to answer one question: what should a VLA look like if it has to be accurate, run fast and make good use of the GPU? It covers how the designs changed, how accuracy relates to speed, what fills the GPU, and which design choices pay off.



## 1. How the designs changed

A **policy call** is one run of the whole model, from camera images to new actions. The other sections and notes call it a step. Each box on the left is one pass through a network, and each dot on the right is one future robot action. Box widths do not show time:

<figure markdown="span">
  ![One policy call of seven VLAs, drawn as one box per model pass and one dot per future action. RT-1, 2022: 1 vision encoder pass and 11 language model passes for 1 action, as bins. Octo, 2024: 1 vision, 1 language and 20 action passes for 4 actions, by diffusion. OpenVLA, 2024: 1 vision and 7 language passes for 1 action, as bins. π0, 2024: 1 vision, 1 language and 10 action passes for 50 actions, by flow matching. OpenVLA-OFT, 2025: 1 pass of each for 8 actions, by regression. π0.5, 2025: the same as π0. GR00T N1.7, 2026: 1 vision, 1 language and 4 action passes for 40 actions, by flow matching](../assets/vla-putting-it-together/steps.svg){ width="100%" }
</figure>

| | Parameters | Training data | FLOPs per step |
|---|---|---|---|
| [RT-1](rt-1.md) | 35M | 130k robot demonstrations | 57 G |
| [Octo-Base](octo.md) | 93M | 800k robot episodes | 141 G |
| [OpenVLA](openvla.md) | 7.5B | 970k robot episodes | 4.17 T |
| [π0](pi.md) | 3.2B | Over 10,000 hours of robot data, plus Open X-Embodiment | 4.38 T |
| [OpenVLA-OFT](openvla.md) | 7.7B | OpenVLA's, then LIBERO demonstrations | 8.81 T |
| [π0.5](pi.md) | 3.4B | Robot data that adds about 100 homes, plus web data | 5.02 T |
| [GR00T N1.7](groot.md) | 3.1B | Robot data and 20,854 hours of human video | 1.12 T |

- **From one action to a chunk.** RT-1 and OpenVLA output a single action per step. The others output several at once, up to 50.
- **From bins to continuous actions.** The repeated work moved out of the large language model and into a smaller action network.
- **The backbone got pretrained.** From OpenVLA on, the language model brings what it learned from the web.



## 2. Accuracy against speed

### 2.1 LIBERO

LIBERO is a simulated benchmark of robot arm tasks. Each point is a model's reported success rate, averaged over four task suites, against its step time measured on Thor. Up and to the left is better:

<figure markdown="span">
  ![LIBERO success rate against measured time per step on Thor. Octo 75.1% at 21.0 ms, OpenVLA 76.5% at 457 ms, π0 94.2% at 153 ms, π0.5 96.9% at 181 ms, GR00T N1.7 97.0% at 74.3 ms and OpenVLA-OFT 97.1% at 180 ms. GR00T N1.7 is the fastest of the accurate group](../assets/vla-putting-it-together/accuracy-vs-speed.svg){ width="100%" }
</figure>

- **Slower is not more accurate.** OpenVLA is the slowest model and scores about the same as Octo, the fastest here.
- **GR00T N1.7 has the best balance.** It is the fastest of the four accurate models, because it reads few tokens and takes few denoising steps.
- **The top scores are too close to rank.** They come from different teams with different training and numbers of trials.

### 2.2 What made actions better

These are four versions of OpenVLA that differ only in how they output actions, as reported in the OpenVLA-OFT paper. All use one camera:

<figure markdown="span">
  ![LIBERO success of OpenVLA as its action output changes. One token at a time in 256 bins: 76.5%. A chunk in one pass, still in 256 bins: 90.2%. A chunk in one pass by regression: 95.3%. A chunk by diffusion: 95.4%](../assets/vla-putting-it-together/openvla-actions.svg){ width="100%" }
</figure>

- **Action chunking helps most.** Predicting many actions in one pass gives the largest gain, even with the same bins, and it removes the decode steps too.
- **Continuous actions add a smaller gain.** Regression does as well as diffusion here and needs only one pass.
- **Flow matching earns its passes when there is more than one good answer.** Regression averages different demonstrations, while flow matching can pick one. LIBERO may not test that much.

### 2.3 Real robots

No real-robot test covers all seven models, so there is no chart. In the papers' own comparisons, OpenVLA clearly beats Octo and RT-1-X, an RT-1 trained on pooled data, and π0 beats OpenVLA and Octo, although those two were trained for fewer steps. Two things differ from LIBERO:

- **Pretraining matters more.** Real scenes have new objects, lighting and instructions, which is where web knowledge and varied data help.
- **Speed is part of accuracy.** The world keeps moving while the model runs. A long chunk hides a slow step, but the robot acts on an older image until the next one.



## 3. What fills the GPU

A GPU can be busy in two ways: doing math, or moving data. This chart shows how much of each peak a step uses on average, estimated from each kernel's tensor sizes and run time:

<figure markdown="span">
  ![Average share of peak compute and of peak memory bandwidth over one step, one panel per GPU, compute first. A100: RT-1 3 and 9%, Octo-Base 8 and 21%, OpenVLA 11 and 44%, OpenVLA-OFT 46 and 28%, π0 17 and 19%, π0.5 18 and 22%, GR00T N1.7 11 and 26%. RTX 4090: 7 and 27%, 19 and 41%, 18 and 72%, 71 and 37%, 40 and 40%, 40 and 45%, 24 and 56%. Thor: 2 and 63%, 2 and 69%, 4 and 82%, 19 and 63%, 11 and 66%, 10 and 72%, 6 and 78%](../assets/vla-putting-it-together/compute-vs-memory.svg){ width="100%" }
</figure>

- **A full GPU is not a fast model.** OpenVLA keeps the memory busy by reading all its weights again for every token. GR00T N1.7 uses less of the 4090 and is far faster.
- **Only OpenVLA-OFT uses more compute than memory bandwidth, and only on the A100 and 4090.** It does all its work in one pass over many tokens, so each weight it reads is used many times.
- **The A100 is the hardest to fill.** Small kernels finish before they can use it, so the 4090 is faster on every model except OpenVLA and OpenVLA-OFT.
- **Thor always waits on memory.** Its compute stays mostly idle with every design.



## 4. How to design a fast VLA

1. **Prefill once and do not decode actions.** Decoding reads every weight of the language model for a single token. Run it once over the whole prompt, then let a small head or action expert output the actions.
2. **Take few denoising steps.** Each step runs the whole action expert and reads all its weights again. Use as few steps as the accuracy allows, because the time grows with every one.
3. **Output a chunk of actions.** A pass over a few actions costs almost as much as a pass over many. Predict many at once, so they share the cost of the step.
4. **Invest in data before parameters.** π0, π0.5 and GR00T N1.7 score much higher at less than half OpenVLA's size, with larger and more varied data and action chunks. A smaller model also reads fewer weights, so it runs faster.
5. **Design for the GPU it will run on.** Small kernels leave a large GPU mostly empty, while Thor waits on memory. Batch the cameras on a large GPU, and use smaller weights, lower precision and fewer tokens on Thor.

A good starting point from these seven is a pretrained backbone that runs once over a short prompt, and an action network that outputs a chunk in a few steps or a single one. GR00T N1.7 and OpenVLA-OFT each get part of the way there.
