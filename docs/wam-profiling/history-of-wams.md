---
title: "A History of WAMs"
---

# A History of WAMs { .note-title }

## Foreword

A vision-language-action model (VLA) goes from camera images and an instruction straight to actions. A World Action Model (WAM) also learns to predict what happens next, usually as video. This note traces how WAMs changed from 2023 to 2026, and it asks the same question of each one: what has to run before an action is ready?

<figure markdown="span">
  ![Timeline of twelve models from January 2023 to June 2026, colored by family. Cascaded, predicting the future and then the actions: UniPi in January 2023 generates video, then actions, AVDC in October 2023 recovers actions using optical flow, and VPP in December 2024 acts on the video model's features. Joint video-action training: GR-1 in December 2023 predicts a frame and an action in one pass, UVA in February 2025 can skip the video head, UWM in April 2025 has separate noise levels for video and action, LingBot-VA in January 2026 alternates video and actions, DreamZero in February 2026 puts real frames in its KV cache, Fast-WAM in March 2026 skips future video when acting, and Flash-WAM in June 2026 takes one denoising step per stream. Predicting embeddings instead of video: DINO-WM in November 2024 plans with predicted visual features, and V-JEPA 2-AC in June 2025 searches for actions with embeddings](../assets/history-of-wams/timeline.svg){ width="100%" }
</figure>



## 1. From VLAs to WAMs { data-toc-label="1. From VLAs to WAMs" }

### 1.1 Why look beyond VLAs?

A VLA starts from a model trained on images and text. It knows what an apple is, but still pictures teach it little about how things move. It has to learn that from robot demonstrations, which are slow and expensive to collect. A WAM usually starts from video instead:

- **Video shows how the world moves.** A model that predicts the next frames has to learn what happens when a hand pushes, lifts or drops something.
- **There is far more video than robot data.** People cooking and cleaning can teach a WAM, even though nobody recorded any robot actions.
- **It may help with new motions.** NVIDIA's [DreamZero](https://arxiv.org/pdf/2602.15922) paper reports over 2× the average task progress of the best VLA on new tasks and in new environments, on a real two-armed robot.

**The catch is speed.** Predicting video is much more work than predicting actions, so most of this history is about doing less of it. VLAs are not finished either. The best ones score about as well as WAMs on the LIBERO benchmark, and they are often faster.

### 1.2 World model or World Action Model?

A world model predicts or generates a world. It is only a WAM if robot actions come out of it. World Labs, for example, makes [3D worlds](https://worldlabs.ai/blog/announcing-the-world-api) from text, images and video that people can explore. A robot can be trained or tested inside such a world, but the model does not control the robot, so it is not part of this history.

### 1.3 Five branches

A [2026 survey](https://arxiv.org/pdf/2605.12090) sorts WAMs into two families with five branches:

<figure markdown="span">
  ![A tree of World Action Models from 2023 to 2026, growing from one root into two families. Joint WAMs split into an autoregressive branch, with models such as GR-1, GR-2 and WorldVLA, and a diffusion-based branch, which splits again into unified stream, with UWM, Cosmos Policy and DreamZero, and multi-stream, with UVA, Motus, LingBot-VA and Fast-WAM. Cascaded WAMs split into explicit, with UniPi, AVDC and π0.7, and implicit, with VPP and Video Policy. Most of the models are from 2025 and 2026](../assets/history-of-wams/survey-tree.webp){ width="100%" }
  <figcaption style="max-width: none">Figure from <a href="https://arxiv.org/pdf/2605.12090">World Action Models: The Next Frontier in Embodied AI</a></figcaption>
</figure>

The same five branches, with how each one gets from the prediction to the action:

<figure markdown="span">
  ![The five branches of World Action Models. Cascaded models predict the future, then derive the actions. Explicit ones generate future frames or motion before the actions, such as UniPi, and implicit ones use the video model's features, such as VPP. Joint models predict the future and the actions together. Autoregressive ones predict both in sequence with a transformer, such as GR-1. Unified-stream ones use one denoiser for both, such as UWM, Cosmos Policy and DreamZero. Multi-stream ones use separate video and action streams that share information, such as UVA, LingBot-VA and Fast-WAM](../assets/history-of-wams/taxonomy.svg){ width="100%" }
</figure>

- **Cascaded:** the action waits for the prediction. The two parts can be trained separately, but the slow one always runs first.
- **Joint:** one model learns both, so video can shape the actions during training even if it is never generated on the robot.



## 2. Cascaded, explicit: Generate the video first { data-toc-label="2. Cascaded, explicit" }

[UniPi](https://arxiv.org/pdf/2302.00111) (2023) turned control into video generation: imagine a video of the task being done, then work out the actions that would produce it.

<figure markdown="span">
  ![UniPi, 3.4B parameters. The instruction and a photo of a robot arm above an open drawer with an apple go into a video diffusion model. It generates a video of the task, shown as three frames: the arm reaches for the apple, grasps it and lifts it. An inverse dynamics model turns the frames into actions, one per frame, which the robot then carries out](../assets/history-of-wams/unipi.svg){ width="100%" }
</figure>

- **Architecture:** two video diffusion models of 1.7B parameters each in simulation. The first generates 10 frames from the image and the instruction, and the second raises that to 20. Real-world video uses more of these super-resolution models. A separate 4.6B T5-XXL encodes the instruction.
- **Actions:** a small inverse dynamics model turns the generated frames into actions. It gives one action per frame, 20 in simulation, and the simulated robot runs them all without replanning.
- **What it showed:** one video model can plan for many tasks, including ones it was not trained on. **What it lacked:** speed. The paper says a highly realistic video can take a minute, and [later work](https://arxiv.org/pdf/2503.00200) timed a reimplementation at 24 s for 16 actions.

**Also in this branch:** [AVDC](https://arxiv.org/pdf/2310.08576) (2023) needs no action labels. It reads the motion from the generated video with optical flow.



## 3. Cascaded, implicit: Use the video model's features { data-toc-label="3. Cascaded, implicit" }

[VPP](https://arxiv.org/pdf/2412.14803) (2024) kept the video model but stopped generating video.

<figure markdown="span">
  ![VPP, built on Stable Video Diffusion with 1.5B parameters. The instruction and the camera images of a robot arm above an open drawer with an apple go into the video diffusion model, which runs a single pass and gives predictive feature maps instead of a video. The Video Former compresses them, and a diffusion policy uses the result to denoise a chunk of 10 actions, which the robot then carries out](../assets/history-of-wams/vpp.svg){ width="100%" }
</figure>

- **Architecture:** Stable Video Diffusion, 1.5B parameters, fine-tuned on human and robot video. It runs one pass, and its features already hold a rough idea of the future.
- **Actions:** a Video Former compresses those features, and a diffusion policy turns them into a chunk of 10 actions.
- **What it showed:** the features are enough, and it runs at 7 to 10 Hz on an RTX 4090.

**Also in this branch:** [Video Policy](https://arxiv.org/pdf/2508.00795) (2025) reads the video model's features too, but denoises the whole video along with the actions.



## 4. Joint, autoregressive: Predict video and actions in sequence { data-toc-label="4. Joint, autoregressive" }

[GR-1](https://arxiv.org/pdf/2312.13139) (2023) showed that a small GPT-style model gets better at acting if it first learns to predict video.

<figure markdown="span">
  ![GR-1, 195M parameters. CLIP encodes the instruction, an MAE vision transformer and a resampler encode the past camera images, and linear layers encode the past robot states, the arm pose and the gripper. A GPT-style transformer with causal attention reads these tokens timestep by timestep. An image decoder turns its OBS tokens into a future frame, where the arm lifts the apple, which is skipped when acting. An action decoder turns its ACT token into the next action for the arm and the gripper](../assets/history-of-wams/gr1.svg){ width="100%" }
</figure>

- **Architecture:** a 195M-parameter model, 46M of them trainable. It is pretrained on 800,000 clips of 3 s from Ego4D, which films people's daily activities from their own view.
- **Actions:** it is trained to predict the next action and a future image in the same pass. The action does not depend on that image, and the released code skips it when acting.
- **What it showed:** on the first task of each CALVIN sequence, it scores 94.9% against 88.9% for the best earlier method, and 85.4% against 53.3% in an unseen scene. Video explains part of that. Without any video training, the same model gets 88.9% and 82.3%.

**Also in this branch:** [GR-2](https://arxiv.org/pdf/2410.06158) (2024) scales GR-1 to 38 million video clips and outputs a chunk of actions instead of one. [CoT-VLA](https://arxiv.org/pdf/2503.22020) (2025) is a 7B VLA that first generates an image of its next goal, token by token, and then a short chunk of actions to reach it.



## 5. Joint, unified stream: One denoiser for both { data-toc-label="5. Joint, unified stream" }

### 5.1 UWM

[UWM](https://arxiv.org/pdf/2504.02792) (2025) put future images and actions into one diffusion transformer, with a separate noise level for each.

<figure markdown="span">
  ![UWM, 396M parameters. A ResNet-18 encodes the camera images. A shared diffusion transformer with 12 layers takes 10 denoising steps over noisy video and noisy actions, each with its own noise level, so either one can be denoised without the other. It outputs 16 actions, of which the robot runs 8 before replanning. The future frames are optional](../assets/history-of-wams/uwm.svg){ width="100%" }
</figure>

- **Architecture:** a 12-layer transformer that denoises future image latents and actions together. With DROID's three cameras, the [released code](https://github.com/WEIRDLabUW/unified-world-model) builds a model of 396M parameters, not counting the frozen image VAE.
- **Actions:** setting the image's noise level to its maximum masks it out, so the model acts as a policy without generating the future. The noisy image tokens still go through the transformer at every step. Other settings make it predict the future or recover actions from video.
- **What it showed:** one model can train on robot data and on video that has no actions.

### 5.2 Cosmos Policy

[Cosmos Policy](https://arxiv.org/pdf/2601.16163) (2026) fine-tuned a large pretrained video model into a policy without changing its architecture.

<figure markdown="span">
  ![Cosmos Policy, 2B parameters. T5-XXL encodes the instruction, a video VAE encodes the camera images, and the robot state is rescaled to a latent frame. Cosmos-Predict2 takes 5 denoising steps on LIBERO over the actions, the future state and its value, which are all frames of one latent video. It outputs the future state and value, and a chunk of 16 actions on LIBERO](../assets/history-of-wams/cosmos-policy.svg){ width="100%" }
</figure>

- **Architecture:** NVIDIA's Cosmos-Predict2 2B. Actions, robot state and value are written as extra latent frames, so the video model denoises them like any other frame.
- **Actions:** a chunk of 16 on LIBERO, with 5 denoising steps. That takes 0.61 s on an H100. On RoboCasa, a single step takes 0.16 s with almost the same success.
- **What it showed:** 98.5% on [LIBERO](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B) without any search. It also predicts the value of its own plan, so it can search over several and keep the best. **What it costs:** on a real two-armed robot, searching over 8 plans takes 4.9 s on 8 H100s.

### 5.3 DreamZero

[DreamZero](https://arxiv.org/pdf/2602.15922) (2026) is NVIDIA's large WAM, and the paper argues that video models generalize to new motions better than VLAs.

<figure markdown="span">
  ![DreamZero, 14B parameters. A text encoder, a video VAE and a state encoder read the instruction, the camera images and the robot state. The Wan2.1 diffusion transformer denoises video and actions together, chunk by chunk, in 16 steps, 4 with caching or 1 with Flash, and reads a KV cache of past camera frames. It outputs future video and 48 actions, or 24 on DROID](../assets/history-of-wams/dreamzero.svg){ width="100%" }
</figure>

- **Architecture:** the Wan2.1 14B video model with small additions for actions. It generates chunk by chunk, and real camera frames replace its predicted ones in the KV cache, so errors do not build up.
- **Actions:** 48 per chunk at 30 Hz, or 24 at 15 Hz on DROID. Both are 1.6 s of motion.
- **What it showed:** over 2× the average task progress of the best VLA on new tasks and in new environments, on a two-armed AgiBot robot. The lead is smaller on DROID. **What it costs:** 5.7 s per chunk on one GPU at first. A second GPU, caching, compilation, kernel work, quantization and DreamZero-Flash, a version trained to act after one denoising step, bring that to 150 ms on two GB200s.



## 6. Joint, multi-stream: Separate parts that share information { data-toc-label="6. Joint, multi-stream" }

### 6.1 UVA

[UVA](https://arxiv.org/pdf/2503.00200) (2025) trained on video but made generating it optional.

<figure markdown="span">
  ![UVA, 0.5B parameters. CLIP encodes the instruction, a VAE encodes the past camera images, and a linear layer encodes the past actions, which are optional. A shared transformer turns them into one latent for both video and actions. A small action head takes 16 to 100 denoising steps and outputs 16 actions, of which 8 are run in simulation. The video head, which gives the future frames, is skipped when acting](../assets/history-of-wams/uva.svg){ width="100%" }
</figure>

- **Architecture:** about 0.5B parameters in all, with a shared transformer and one small diffusion head each for video and actions.
- **Actions:** 16 per pass. The shared transformer and the action head run on the robot, and the video head does not. On the real robot, 16 denoising steps take 95 ms on an RTX 3080. In simulation, 100 steps take 0.23 s on an L40, against 24 s for the paper's UniPi baseline.
- **What it showed:** skipping the video at run time works, a year before Fast-WAM tested it with a large video model.

### 6.2 LingBot-VA

[LingBot-VA](https://arxiv.org/pdf/2601.21998) (2026) takes turns. It predicts a short piece of video, then the actions that lead there, and then looks at the real world again.

<figure markdown="span">
  ![LingBot-VA as its paper describes it, 5.3B parameters. T5 encodes the instruction, a video VAE encodes the camera images, and a small MLP encodes the past actions. The video stream, Wan2.2 with 5B parameters, takes 3 denoising steps and gives a rough future video. The action stream, 350M parameters, uses it and takes 10 denoising steps to output an action chunk, with 4 actions per video frame. Both streams read a KV cache of real frames and past actions](../assets/history-of-wams/lingbot-va.svg){ width="100%" }
</figure>

- **Architecture:** the Wan2.2 5B video model and a 350M action stream, joined at every layer. The [released weights](https://github.com/Robbyant/lingbot-va) use one shared 5B transformer for both instead. A KV cache keeps the history, and after each chunk the real camera frames go into it instead of the predicted ones.
- **Actions:** 3 denoising steps for the video, which stop partway because the actions only need a rough future, then 10 for the actions. The robot keeps moving while the next chunk is computed. The released settings take 25 and 50 steps on RoboTwin, and 20 and 50 on LIBERO.
- **What it showed:** 98.5% on LIBERO, and a higher success rate than π0.5 on all six real-robot tasks in the paper. **What it costs:** [8.1 s per chunk](https://arxiv.org/pdf/2606.05254) on an L40S with the RoboTwin settings.

### 6.3 Fast-WAM

[Fast-WAM](https://arxiv.org/pdf/2603.16666) (2026) asked whether a WAM needs to imagine the future at all when it acts.

<figure markdown="span">
  ![Fast-WAM, 6B parameters. T5 encodes the instruction, a video VAE encodes the current frame, and a linear layer encodes the robot state. The video model, Wan2.2 with 5B parameters, runs one pass, and its KV cache goes to a 1B action model, which also reads the text and state, reuses the cache at each of its 10 denoising steps and outputs 32 actions. Future video is predicted only in training](../assets/history-of-wams/fast-wam.svg){ width="100%" }
</figure>

- **Architecture:** the Wan2.2 5B video model and a 1B action expert. The video model learns to predict the future in training, but on the robot it only reads the current frame, once.
- **Actions:** 32 per chunk, with 10 denoising steps in the action expert alone.
- **What it showed:** 97.6% on LIBERO, against 98.0% to 98.5% for versions that also generate the video and 93.5% for one that never trains on video. The video helps mostly during training.


**Also in this branch:** [Motus](https://arxiv.org/pdf/2512.13030) (2025) joins a language, a video and an action model, 8B parameters in all.



## 7. Making WAMs fast { data-toc-label="7. Making WAMs fast" }

WAMs can run faster by skipping future-video generation, taking fewer denoising steps or using a smaller backbone. The table compares five models that do this with the slower LingBot-VA. The [OSWAM](https://arxiv.org/pdf/2610.35850) authors timed all six on an NVIDIA H20 GPU:

| Main strategy | Model | What it does | Time per chunk | RoboTwin 2.0 success |
|---|---|---|---|---|
| None | [LingBot-VA](https://arxiv.org/pdf/2601.21998) | 25 video steps, then 50 action steps | 7,659 ms | 92.2% |
| Skip future-video generation | [Fast-WAM](https://arxiv.org/pdf/2603.16666) | Reads the current frame once, then takes 10 action steps | 397 ms | 91.8% |
| Take fewer steps | [Flash-WAM](https://arxiv.org/pdf/2606.05254) | LingBot-VA with 1 video step and 1 action step | 609 ms | 81.4% |
| Take fewer steps | [OSWAM](https://arxiv.org/pdf/2610.35850) | Skips the future video too, with 1 action step | 142 ms | 90.0% |
| Use a smaller backbone | [Efficient-WAM-RT](https://arxiv.org/pdf/2606.10040) | 1B parameters, coarse video in 2 steps, 10 action steps | 314 ms | 82.6% |
| Use a smaller backbone | [Light-WAM](https://arxiv.org/pdf/2606.08242) | Wan2.1 1.3B, skips the future video, actions in a single pass | 107 ms | 76.4% |

The models predict chunks of different lengths. LingBot-VA is pretrained on robot data, and Flash-WAM inherits that because it is distilled from it. The other four do not use it.

- **The fastest model is not the best one.** Light-WAM has the lowest latency and the lowest success. Fast-WAM and OSWAM stay close to LingBot-VA at a fraction of its time.
- **The action part can be the bottleneck too.** Huawei's [Faster-WAM](https://arxiv.org/pdf/2608.02365) shrinks Fast-WAM's action expert to a single layer, which helps cut 196 ms to 52 ms on a 24 GB consumer GPU.
- **The video model can go too.** [W2A](https://arxiv.org/pdf/2611.02600) drops it completely after training and takes 55 ms on an A100.
- **It is not settled whether predicting the future helps when the scene changes.** LIBERO-Plus changes things like the lighting and the camera. In one paper, Fast-WAM falls from 97.6% on LIBERO to 49.1% there, while Huazhong University's [Faster-WAM](https://arxiv.org/pdf/2608.04404), which computes the future in one pass, gets 73.6%. In another, Huawei's Faster-WAM gets 78.3% without predicting the future when it acts. The benchmark also garbles most of its instructions. With those corrected, the [La-JEPA](https://arxiv.org/pdf/2611.08156) paper measures 70.8% for Fast-WAM instead of 51.5%.



## 8. Predicting embeddings, not pixels { data-toc-label="8. Predicting embeddings" }

Pixels hold many details that do not matter for control. Another line of work predicts the future as embeddings, the features of a pretrained image or video encoder, and never draws a frame. These models are used in two ways:

<figure markdown="span">
  ![Two ways to use a model that predicts embeddings. A planner, such as DINO-WM, V-JEPA 2-AC and JEPA-WMs, encodes the current image and a goal image. Its predictor tries many action plans, the results are compared to the goal embedding, and the search repeats from the best plans. The robot runs some or all of the best plan. A policy, such as VLA-JEPA, V-JEPA Policy and La-JEPA, encodes the current image and the instruction, and outputs a whole action chunk directly, without a search](../assets/history-of-wams/embeddings.svg){ width="100%" }
</figure>

**Planners** search for actions, so they need a goal image and pay for every plan they try. Strictly, they are world models with a search on top, not WAMs:

- **[DINO-WM](https://arxiv.org/pdf/2411.04983) (2024):** predicts DINOv2 features. One search, with 100 plans refined 10 times, takes 53 s on an A6000.
- **[V-JEPA 2-AC](https://arxiv.org/pdf/2506.09985) (2025):** Meta's 300M predictor on a 1B video encoder, trained on less than 62 hours of robot data. It tries 800 candidates in each of 10 rounds to pick one action, which takes 16 s on an RTX 4090, against 4 minutes for a Cosmos video model with a tenth of the candidates.
- **[JEPA-WMs](https://arxiv.org/pdf/2512.24497) (2025):** a study of what makes these planners work, with a combination that beats both models above on most tasks.

**Policies** use the prediction to learn and output actions directly:

- **[VLA-JEPA](https://arxiv.org/pdf/2602.10098) (2026):** a VLA on Qwen3-VL that learns to predict future V-JEPA 2 features. The future is only a training target, and the action head needs none of it when acting. It scores 97.2% on LIBERO.
- **[V-JEPA Policy](https://arxiv.org/pdf/2609.37250) (2026):** 0.9B parameters, including a frozen V-JEPA 2.1 encoder. It still predicts the future when acting, but in one pass, and scores 97.25% on LIBERO.
- **[La-JEPA](https://arxiv.org/pdf/2611.08156) (2026):** a compact policy trained from scratch on V-JEPA 2.1 features. Like Fast-WAM, it predicts the future only in training. Its two smallest versions run 2 to 5× faster than Fast-WAM and the single-layer Faster-WAM when all of them are compiled.



## 9. WAMs on the robot { data-toc-label="9. WAMs on the robot" }

Most of the models above were timed on a desktop or data-center GPU. [Cosmos 3](https://arxiv.org/pdf/2606.02800) (2026), NVIDIA's family of world models, has an Edge version of about 4B parameters made to run on the device. Its policy, [Cosmos3-Edge-Policy-DROID](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID), came out in July 2026.

- **Architecture:** one transformer tower reasons over text and images, and a diffusion tower generates video and actions together.
- **Actions:** on a Jetson AGX Thor, NVIDIA reports 1.53 s for a chunk of 32 actions, with 4 denoising steps.
- **What it showed:** at 15 Hz those 32 actions last 2.13 s, so the next chunk is ready in time. **What it lacked:** a fast reaction. The robot acts on an image that is more than a second old.

That comparison is the **real-time ratio**: the time to compute a chunk divided by the time the chunk lasts. Below 1 the model keeps up. Here it is $1.53 \div 2.13 \approx 0.7$.



## 10. What changed

| Model | Year | Size | Backbone | Future when acting | Work per action chunk |
|---|---|---|---|---|---|
| UniPi | 2023 | 3.4B | Video diffusion | Full video | Whole video, then inverse dynamics |
| GR-1 | 2023 | 195M | GPT-style transformer | Skipped | 1 pass for 1 action |
| VPP | 2024 | 1.5B | Stable Video Diffusion | Features only | 1 video pass, then action steps |
| UVA | 2025 | 0.5B | Masked transformer | Skipped | 1 shared pass, then 16 to 100 small head steps |
| UWM | 2025 | 396M | Diffusion transformer | Not generated | 10 steps |
| V-JEPA 2-AC | 2025 | 1.3B | V-JEPA 2 | Embeddings | 10 rounds of 800 candidates for 1 action |
| Cosmos Policy | 2026 | 2B | Cosmos-Predict2 | Image and value | 5 steps |
| LingBot-VA | 2026 | 5.3B | Wan2.2 | Rough video | 3 video steps, then 10 action steps |
| DreamZero | 2026 | 14B | Wan2.1 | Video | 16 steps, or 1 with Flash |
| Fast-WAM | 2026 | 6B | Wan2.2 | Skipped | 1 video pass, then 10 action steps |
| Cosmos 3 Edge | 2026 | 4B | Cosmos 3 | Video | 4 steps |

Sizes are the ones reported for each model, except UWM's, which comes from its code. Most leave out the text encoder and the VAE, and VPP's counts only its video model.

- **Backbones:** from models built for each paper to openly released video models such as Stable Video Diffusion, Wan and Cosmos-Predict2.
- **Video:** from always generating the future before acting to a choice. Some models still generate it when they act, while others use it only in training.
- **Speed:** from tens of seconds per plan to under 100 ms per chunk.



## 11. What comes next

The next notes profile six models one at a time and measure what runs before each action. Each one adds a new idea:

1. **Cosmos Policy** denoises the future and the actions together in one transformer.
2. **DreamZero** does the same chunk by chunk, with a KV cache and 14B parameters.
3. **LingBot-VA** generates a rough video first, then the actions from it.
4. **Fast-WAM** gives actions their own small model and skips the future video.
5. **V-JEPA 2-AC** is a world model that generates no video and searches for actions instead.
6. **Cosmos 3 Edge** is made to run on the robot itself.
