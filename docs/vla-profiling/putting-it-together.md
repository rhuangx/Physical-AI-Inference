---
title: "Putting It Together"
---

# Putting It Together { .note-title }

## Foreword

The previous notes profiled seven VLAs one at a time, and this page sets them side by side on Thor to see where a step's time goes and how speed relates to accuracy. Most of a step goes to one of two costs: writing actions as tokens, or repeating an action network for every denoising step. The images and the backbone's single pass over them cost much less. On Thor the fastest step per action is GR00T N1.7's at 1.9 ms, against 457 ms for OpenVLA, which writes one action a token at a time. This page covers how the designs changed, where the time goes, what that implies for VLA design, and how speed relates to accuracy.



## 1. How the designs changed

A **policy call** is one run of the whole model, from camera images to new actions. The other sections and notes call it a step. Each box is one pass through a network, and each dot is one future robot action. Box widths do not show time.

<figure markdown="span">
  ![One policy call of seven VLAs, drawn as one box per model pass and one dot per future action. RT-1, 2022: 1 vision encoder pass and 11 language model passes for 1 action, as bins. Octo, 2024: 1 vision, 1 language and 20 action passes for 4 actions, by diffusion. OpenVLA, 2024: 1 vision and 7 language passes for 1 action, as bins. π0, 2024: 1 vision, 1 language and 10 action passes for 50 actions, by flow matching. OpenVLA-OFT, 2025: 1 pass of each for 8 actions, by regression. π0.5, 2025: the same as π0. GR00T N1.7, 2026: 1 vision, 1 language and 4 action passes for 40 actions, by flow matching](../assets/vla-putting-it-together/steps.svg){ width="100%" }
</figure>

Three changes run through the seven designs. The later models output a chunk of actions instead of one. The actions moved from bins decoded by the language model to continuous values from a smaller action network. And from OpenVLA on, the backbone is a pretrained vision-language model.

| | Parameters | Training data | FLOPs per step |
|---|---|---|---|
| RT-1 | 35M | 130k robot demonstrations | 57 G |
| Octo-Base | 93M | 800k robot episodes | 141 G |
| OpenVLA | 7.5B | 970k robot episodes | 4.17 T |
| π0 | 3.2B | Over 10,000 hours of robot data, plus Open X-Embodiment | 4.38 T |
| OpenVLA-OFT | 7.7B | OpenVLA's, then LIBERO demonstrations | 8.81 T |
| π0.5 | 3.4B | Robot data that adds about 100 homes, plus web data | 5.02 T |
| GR00T N1.7 | 3.1B | Robot data and 20,854 hours of human video | 1.12 T |



## 2. Where the time goes on Thor

On the left, one step of each model on Thor, split into the vision encoder, the language model and the action part. On the right, the time per action, the step's time divided by the actions it outputs, on a log scale because it spans more than two orders of magnitude:

<figure markdown="span">
  ![Two panels on the same rows, one row per VLA on Thor. Left, time per step as horizontal bars split into vision encoder, language model and action. Right, time per action on a log scale. RT-1 13.5 ms per step, of which 4.1 vision encoder, 9.3 language model and 0.1 action, 1 action so 13.5 ms per action. Octo-Base 21.0 ms, of which 1.0, 17.8 and 2.2, 4 actions, 5.3 ms per action. OpenVLA 457 ms, of which 13.1, 435 and 8.2, 1 action, 457 ms per action. OpenVLA-OFT 180 ms, of which 25.3, 153 and 1.5, 8 actions, 22.5 ms per action. π0 153 ms, of which 25.1, 58.8 and 69.4, 50 actions, 3.1 ms per action. π0.5 181 ms, of which 24.9, 72.2 and 83.5, 50 actions, 3.6 ms per action. GR00T N1.7 74.3 ms, of which 11.3, 14.1 and 48.9, 40 actions, 1.9 ms per action](../assets/vla-putting-it-together/thor-time-split.svg){ width="100%" }
</figure>



## 3. Architectural implications for VLA inference

1. **Run the VLM once and eliminate autoregressive action decoding.** OpenVLA generates a single action through one prefill and six sequential decode passes, and each decode pass reads all of Llama 2's weights again to generate a single token. OpenVLA-OFT eliminates the decoding and predicts eight actions in parallel from a single forward pass. Despite processing more input tokens, it generates a whole action chunk faster than OpenVLA generates a single action, and it is also more accurate, as section 4 shows.

2. **Reduce the visual token count to minimize prefill latency.** Visual tokens make up most of the VLM's input sequence, so each added camera or step up in image resolution increases both the vision encoding and the prefill. OpenVLA-OFT's two cameras more than double OpenVLA's input sequence and roughly double the prefill's time. On Thor, raising the image resolution from 224 × 224 to 384 × 384 nearly doubles the vision encoder's time. What fewer cameras or a lower resolution cost in accuracy was not measured here.

3. **Minimize denoising steps and maximize action chunk length.** In π0 and π0.5 the action expert is the largest block of the step, despite having far fewer parameters than the VLM backbone, and GR00T N1.7 spends two thirds of its step generating actions. Each additional denoising step is another forward pass through the action network, while a longer chunk adds relatively little, so longer chunks spread the cost of a step over more actions. What fewer steps or longer chunks cost in accuracy was not measured here.

4. **Optimize for memory bandwidth and weight reuse.** Every profiled model is memory-bound on Thor, and the repeated weight reads make autoregressive decoding and iterative denoising especially expensive. Lower weight precision, keeping frequently read weights on-chip and removing repeated forward passes all cut those reads, although only the last is measured on this page.



## 4. Accuracy against speed

**LIBERO.** A simulated benchmark of robot arm tasks. Each point is a model's reported success rate, averaged over four task suites, against its step time measured on Thor. Up and to the left is better.

<figure markdown="span">
  ![LIBERO success rate against measured time per step on Thor. Octo 75.1% at 21.0 ms, OpenVLA 76.5% at 457 ms, π0 94.2% at 153 ms, π0.5 96.9% at 181 ms, GR00T N1.7 97.0% at 74.3 ms and OpenVLA-OFT 97.1% at 180 ms. GR00T N1.7 is the fastest of the accurate group](../assets/vla-putting-it-together/accuracy-vs-speed.svg){ width="100%" }
</figure>

A slower model is not a more accurate one. OpenVLA is the slowest here and scores about the same as Octo, the fastest. Among the four accurate models, GR00T N1.7 has the best balance, finishing well ahead of the others at the same score. The top scores themselves are too close to rank, since they come from different teams with different training and different numbers of trials.

**What made actions better.** These are four versions of OpenVLA that differ only in how they output actions, as reported in the OpenVLA-OFT paper. All use one camera.

<figure markdown="span">
  ![LIBERO success of OpenVLA as its action output changes. One token at a time in 256 bins: 76.5%. A chunk in one pass, still in 256 bins: 90.2%. A chunk in one pass by regression: 95.3%. A chunk by diffusion: 95.4%](../assets/vla-putting-it-together/openvla-actions.svg){ width="100%" }
</figure>

Action chunking gives the largest gain, even with the same bins, and it removes the decode steps as well. Continuous actions add a smaller gain on top. The change that made OpenVLA faster also made it more accurate.

**Real robots.** No real-robot test covers all seven models, so there is no chart. In the papers' own comparisons, OpenVLA clearly beats Octo and RT-1-X, an RT-1 trained on pooled data, and π0 beats OpenVLA and Octo. On a real robot speed becomes part of accuracy, because the world keeps moving while the model runs. A long chunk hides a slow step, but the robot then acts on an older image until the next one arrives.
