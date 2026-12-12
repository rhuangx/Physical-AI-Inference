---
title: "Putting It Together"
---

# Putting It Together { .note-title }

## Foreword

The previous notes profiled seven VLAs one at a time, and this page sets them side by side to see how accuracy, speed and use of the GPU relate. Over four years the designs moved from decoding one action at a time out of a language model to running a pretrained backbone once and handing the repeated work to a small action network, and that move made the models both more accurate and faster. The surprise is that a busy GPU says little about speed, because the slowest model keeps the memory busiest. This page covers how the designs changed, how accuracy relates to speed, what fills the GPU, and what sets the speed of a step.



## 1. How the designs changed

A **policy call** is one run of the whole model, from camera images to new actions. The other sections and notes call it a step. Each box on the left is one pass through a network, and each dot on the right is one future robot action. Box widths do not show time.

Three changes run through the seven designs. RT-1 and OpenVLA output a single action per step, while the later models output a chunk of several actions at once, so one step covers more of the robot's motion. The actions also stopped being bins decoded by the language model and became continuous values from a smaller action network, which moved the repeated work out of the largest part of the model. And from OpenVLA on, the backbone is a pretrained language model, so it brings what it learned from the web.

<figure markdown="span">
  ![One policy call of seven VLAs, drawn as one box per model pass and one dot per future action. RT-1, 2022: 1 vision encoder pass and 11 language model passes for 1 action, as bins. Octo, 2024: 1 vision, 1 language and 20 action passes for 4 actions, by diffusion. OpenVLA, 2024: 1 vision and 7 language passes for 1 action, as bins. π0, 2024: 1 vision, 1 language and 10 action passes for 50 actions, by flow matching. OpenVLA-OFT, 2025: 1 pass of each for 8 actions, by regression. π0.5, 2025: the same as π0. GR00T N1.7, 2026: 1 vision, 1 language and 4 action passes for 40 actions, by flow matching](../assets/vla-putting-it-together/steps.svg){ width="100%" }
</figure>

| | Parameters | Training data | FLOPs per step |
|---|---|---|---|
| RT-1 | 35M | 130k robot demonstrations | 57 G |
| Octo-Base | 93M | 800k robot episodes | 141 G |
| OpenVLA | 7.5B | 970k robot episodes | 4.17 T |
| π0 | 3.2B | Over 10,000 hours of robot data, plus Open X-Embodiment | 4.38 T |
| OpenVLA-OFT | 7.7B | OpenVLA's, then LIBERO demonstrations | 8.81 T |
| π0.5 | 3.4B | Robot data that adds about 100 homes, plus web data | 5.02 T |
| GR00T N1.7 | 3.1B | Robot data and 20,854 hours of human video | 1.12 T |



## 2. Accuracy against speed

### 2.1 LIBERO

LIBERO is a simulated benchmark of robot arm tasks. Each point is a model's reported success rate, averaged over four task suites, against its step time measured on Thor. Up and to the left is better.

A slower model is not a more accurate one. OpenVLA is the slowest here and scores about the same as Octo, the fastest. Among the four accurate models, **GR00T N1.7 has the best balance**, because it reads few tokens and takes few denoising steps, so it finishes well ahead of the others at the same score. The top scores themselves are too close to rank, since they come from different teams with different training and different numbers of trials.

<figure markdown="span">
  ![LIBERO success rate against measured time per step on Thor. Octo 75.1% at 21.0 ms, OpenVLA 76.5% at 457 ms, π0 94.2% at 153 ms, π0.5 96.9% at 181 ms, GR00T N1.7 97.0% at 74.3 ms and OpenVLA-OFT 97.1% at 180 ms. GR00T N1.7 is the fastest of the accurate group](../assets/vla-putting-it-together/accuracy-vs-speed.svg){ width="100%" }
</figure>

### 2.2 What made actions better

These are four versions of OpenVLA that differ only in how they output actions, as reported in the OpenVLA-OFT paper. All use one camera.

**Action chunking gives the largest gain.** Predicting many actions in one pass helps most, even with the same bins, and it removes the decode steps as well. Continuous actions add a smaller gain on top, and regression does as well as diffusion here while needing only one pass. Flow matching pays for its extra passes when a task has more than one good answer, because regression averages different demonstrations while flow matching can pick one of them. LIBERO may not test that much, which would explain why the two score alike.

<figure markdown="span">
  ![LIBERO success of OpenVLA as its action output changes. One token at a time in 256 bins: 76.5%. A chunk in one pass, still in 256 bins: 90.2%. A chunk in one pass by regression: 95.3%. A chunk by diffusion: 95.4%](../assets/vla-putting-it-together/openvla-actions.svg){ width="100%" }
</figure>

### 2.3 Real robots

No real-robot test covers all seven models, so there is no chart. In the papers' own comparisons, OpenVLA clearly beats Octo and RT-1-X, an RT-1 trained on pooled data, and π0 beats OpenVLA and Octo, although those two were trained for fewer steps.

Two things differ from LIBERO. Pretraining matters more, because real scenes bring new objects, lighting and instructions, which is where web knowledge and varied data help. Speed also becomes part of accuracy, because the world keeps moving while the model runs. A long chunk hides a slow step, but the robot then acts on an older image until the next one arrives.



## 3. What fills the GPU

A GPU can be busy in two ways: doing math, or moving data. The chart shows how much of each peak a step uses on average, estimated from each kernel's tensor sizes and run time, with the RTX 4090's bar next to Thor's for every model. Both panels use the same scale.

**A full GPU is not a fast model.** OpenVLA keeps the memory busy because it reads all its weights again for every token, while GR00T N1.7 uses less of the 4090 and is far faster. OpenVLA-OFT is the only model that uses more compute than memory bandwidth, and only on the 4090, because it does all its work in one pass over many tokens, so each weight it reads is used many times. Thor waits on memory with every design, so its compute stays mostly idle.

<figure markdown="span">
  ![Bars going up in two panels on one 0 to 100 scale, share of peak compute on top and share of peak memory bandwidth below, one group per model with the RTX 4090's bar next to Thor's. Compute, RTX 4090 then Thor: RT-1 7 and 2%, Octo-Base 19 and 2%, OpenVLA 18 and 4%, OpenVLA-OFT 71 and 19%, π0 40 and 11%, π0.5 40 and 10%, GR00T N1.7 24 and 6%. Memory bandwidth, RTX 4090 then Thor: RT-1 27 and 63%, Octo-Base 41 and 69%, OpenVLA 72 and 82%, OpenVLA-OFT 37 and 63%, π0 40 and 66%, π0.5 45 and 72%, GR00T N1.7 56 and 78%. Every model uses less of the compute peak and more of the bandwidth peak on Thor](../assets/vla-putting-it-together/compute-vs-memory.svg){ width="100%" }
</figure>



## 4. What sets the speed

The largest cost across the seven models is decoding actions from the language model. Each decoded token reads every weight of the language model for a single output, which is why RT-1 and OpenVLA spend their step in repeated passes. The models that run the language model once over the whole prompt and leave the actions to a small head or action expert avoid that cost.

Where an action network repeats, its denoising steps set much of the time. Each step runs the whole action expert and reads all its weights again, so the time grows with every step, and GR00T N1.7 takes fewer of them than π0 and π0.5. A chunk spreads that cost, because a pass over a few actions costs almost as much as a pass over many, so the models that predict many actions at once pay less per action.

**Data counted for more than size.** π0, π0.5 and GR00T N1.7 score much higher than OpenVLA at less than half its size, with larger and more varied data and action chunks. A smaller model also reads fewer weights, so it runs faster too.

The GPU changes which costs dominate. Small kernels leave a large GPU like the RTX 4090 mostly empty, while Thor waits on memory with every model, so the same design ranks differently from one GPU to the next. Of the seven, GR00T N1.7 and OpenVLA-OFT come closest to combining a pretrained backbone that runs once over the prompt with an action network that outputs a chunk in a few steps or a single one.
