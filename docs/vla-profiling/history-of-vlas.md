---
title: "A History of VLAs"
---

# A History of VLAs { .note-title }

## Foreword

A vision-language-action model (VLA) takes camera images and an instruction and outputs robot actions. RT-1 showed that a robot can learn from demonstrations but brought no knowledge from the web, RT-2 added that knowledge at the cost of a huge closed model, and the open models that followed kept the knowledge while shrinking the model and changing how actions come out. This note traces how their data, architecture and training changed from 2022 to 2026.

<figure markdown="span">
  ![Timeline of VLAs from late 2022 to late 2026, colored by how each outputs actions. Discrete action tokens: RT-1 (130k robot demos, actions as bins), RT-2 (adds knowledge from the web), OpenVLA (RT-2's recipe with open weights) and π0-FAST (compresses action tokens). Diffusion or flow matching: Octo (adapts to new robots), π0 (flow matching, chunks of 50), GR00T N1 (two-speed design for humanoids), π0.5 (works in homes it never saw), π0.6 and π*0.6 (learns from experience), π0.6-MEM (adds memory for long tasks), π0.7 (takes goal images as prompts) and GR00T N1.7 (learns from human video). Continuous regression: OpenVLA-OFT (a chunk in one pass). The Open X-Embodiment dataset, which pools robot data from 21 institutions, sits in late 2023, and Gemini Robotics 2.5 (inference-time reasoning steers around hazards) in late 2026 with its action output unmarked](../assets/history-of-vlas/timeline.svg){ width="100%" }
</figure>



## 1. RT-1: Learning robot control from demonstrations { data-toc-label="1. RT-1" }

[RT-1](https://arxiv.org/pdf/2212.06817) (2022) learned to act from robot demonstrations alone: over 130k of them across more than 700 tasks, collected by a fleet of 13 robots over 17 months. An ImageNet-pretrained EfficientNet-B3 reads each image, and FiLM layers condition it on the instruction. TokenLearner then compresses the image tokens to a few, so the 8-layer transformer that outputs the action stays small, at 35M parameters for the whole model.

<figure markdown="span">
  ![RT-1, 35M parameters. The instruction, as tokens, and a stack of camera frames of an open drawer with an apple go into a FiLM-conditioned EfficientNet, then TokenLearner reduces the image tokens to a few, and a transformer outputs action tokens: 1 for the mode, 7 for the arm and 3 for the base. The robot then reaches into the drawer for the apple](../assets/history-of-vlas/rt1-architecture.svg){ width="100%" }
</figure>

Each of the 11 action dimensions, 7 for the arm, 3 for the base and 1 to switch modes, is split into 256 bins and predicted as a token, and the robot acts at 3 Hz. RT-1 showed that **more varied robot data generalizes better**. What it lacked was knowledge from the web, because only its image and text encoders were pretrained, so everything it knew about acting came from the fleet's own demonstrations.



## 2. RT-2: Bringing web knowledge to robot control { data-toc-label="2. RT-2" }

[RT-2](https://arxiv.org/pdf/2307.15818) (2023) started from vision-language models already trained on web images and text, PaLI-X at 5B and 55B and PaLM-E at 12B, and fine-tuned them on RT-1's robot data together with their original web data.

<figure markdown="span">
  ![RT-2, 5B to 55B parameters. It is co-fine-tuned on web data, such as a photo of a dog on a beach described in words, and robot data, a camera frame of an open drawer answered with action tokens. Inside, a ViT reads the image and PaLI-X or PaLM-E reads the image and question tokens, then writes action tokens. Those tokens are converted back into a change in position and rotation, a gripper command and a stop flag, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/rt2-architecture.svg){ width="100%" }
</figure>

RT-2 writes actions as text, using the same 256 bins as RT-1 but as text tokens, and the paper named this kind of model a vision-language-action model. Because the model keeps training on web data while it learns to act, **web knowledge carries over**, so the robot can follow instructions about objects and concepts it never saw in robot data. The price is size. The 55B model runs at 1 to 3 Hz on a multi-TPU cloud service, and the 5B at about 5 Hz. RT-2 is also closed, so this series does not profile it.



## 3. Open X-Embodiment: Pooling robot demonstrations across labs { data-toc-label="3. Open X-Embodiment" }

In 2023, 21 institutions pooled 60 robot datasets into [Open X-Embodiment](https://arxiv.org/pdf/2310.08864): over 1M trajectories from 22 robot types, covering 527 skills.

Pooling helped both small and large models. RT-1-X beat models trained on each lab's own data by 50% on the smaller datasets, and RT-2-X tripled RT-2's success on emergent skills. Because it was open and large, Open X-Embodiment became the shared training set for the open models that followed.



## 4. Octo: Adapting one policy to new robots { data-toc-label="4. Octo" }

[Octo](https://arxiv.org/pdf/2405.12213) (2024) was one of the first open generalist robot policies, trained on 800k episodes from 25 Open X-Embodiment datasets. T5 encodes the instruction and a CNN encodes the images, and a transformer combines the camera observations with either a text instruction or a goal image. Instead of predicting action tokens, a diffusion head reads the transformer's readout tokens and generates a short sequence of continuous robot actions.

<figure markdown="span">
  ![Octo, 27M or 93M parameters. The instruction goes through a T5 encoder into task tokens, and the camera frames go through a CNN into observation tokens. A transformer runs over the task, observation and readout tokens, and the readout token feeds a diffusion head that outputs continuous actions, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/octo-architecture.svg){ width="100%" }
</figure>

Octo showed that **the same pretrained policy can be fine-tuned for new robots** with different sensors or action spaces. That matters because the pooled data comes from many robot types, so a policy trained on all of it has to adapt to whichever robot it ends up on.



## 5. OpenVLA: An open-weight VLA with discrete action tokens { data-toc-label="5. OpenVLA" }

[OpenVLA](https://arxiv.org/pdf/2406.09246) (2024) brought RT-2's recipe into the open: a 7B VLA trained on 970k Open X-Embodiment episodes on 64 A100s for 14 days. Prismatic fuses DINOv2 and SigLIP image features, and Llama 2 7B reads those features alongside the instruction. Each action dimension is quantized into 256 bins, and Llama 2 predicts one token per dimension using its 256 least-used vocabulary entries, so actions are written with the language model's own vocabulary.

<figure markdown="span">
  ![OpenVLA, 7B parameters. The camera frame goes through DINOv2 and SigLIP and an MLP projector into image tokens, and the instruction goes through the Llama tokenizer into text tokens. Llama 2 7B reads both and outputs action tokens, which a de-tokenizer turns into a 7D action: a change in position and rotation and a gripper command, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/openvla-architecture.svg){ width="100%" }
</figure>

Across 29 tasks on two robot platforms, OpenVLA achieved a 16.5 percentage point higher average success rate than RT-2-X, with 7B parameters against 55B. **A model eight times smaller, with open weights, beat the closed one.**



## 6. π0: Generating continuous action chunks with flow matching { data-toc-label="6. π0" }

[π0](https://arxiv.org/pdf/2410.24164) (2024) kept a VLM backbone but stopped predicting actions as tokens. It starts from PaliGemma, a 3B VLM made of SigLIP and Gemma 2B, and adds a 300M action expert, for 3.3B parameters in all. Instead of writing one action token at a time, **the action expert generates a chunk of 50 continuous actions with flow matching**, which lets π0 control robots at up to 50 Hz.

<figure markdown="span">
  ![π0, 3.3B parameters. The instruction "pick up the apple" and three camera images of an open drawer with an apple go in, a workspace, an overhead and a wrist view. Each image goes through SigLIP into tokens, and Gemma 2B reads them with the prompt. Its KV cache goes to the action expert, which reads the robot state and noise and loops 10 times to output a chunk of continuous actions, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/pi0-architecture.svg){ width="100%" }
</figure>

π0 is trained in two stages. Pretraining uses over 10,000 hours of robot data from 7 robot configurations and 68 tasks, plus part of Open X-Embodiment, and post-training then teaches harder tasks such as folding laundry.



## 7. GR00T N1: Two-speed control for humanoid robots { data-toc-label="7. GR00T N1" }

[GR00T N1](https://arxiv.org/pdf/2503.14734) (2025) is NVIDIA's open foundation model for humanoid robots, trained on a mixture of real robot trajectories, human videos and synthetic data. It splits the work into two systems. System 2, a vision-language module built on Eagle-2, reads the cameras and the instruction, and System 1, a diffusion transformer trained with flow matching, turns its output into motor actions. The model has 2.2B parameters, 1.34B of them in the VLM.

<figure markdown="span">
  ![GR00T N1, 2.2B parameters. The instruction "pick up the apple" and camera frames of an open drawer go into System 2, an Eagle-2 VLM, which reads image and text tokens with a transformer. Its output goes to System 1, a diffusion transformer that reads the robot state and noise and outputs a chunk of continuous actions, and the robot reaches into the drawer for the apple](../assets/history-of-vlas/groot-n1-architecture.svg){ width="100%" }
</figure>

System 1 generates chunks of 16 actions, and the two systems run at different speeds. On an L40 GPU, System 2 runs at 10 Hz and System 1 at 120 Hz, so the motor commands update far more often than the model rereads the scene. GR00T N1 showed that **one open model supports robots from tabletop arms to dexterous humanoids**, and NVIDIA released the checkpoint, the training data and the simulation benchmarks with it.



## 8. π0.5: Generalizing to new homes { data-toc-label="8. π0.5" }

[π0.5](https://arxiv.org/pdf/2504.16054) (2025) kept π0's design but trained it on far broader data, so it can clean a kitchen or a bedroom in homes it has never seen.

The data is what changed most. It includes about 400 hours of mobile manipulators doing household tasks in about 100 homes, plus data from other robots, Open X-Embodiment, web data such as image captions and questions, subtask labels on multi-step tasks, and verbal instructions from expert users. The architecture is the same 3B PaliGemma VLM as π0 with an action expert of 300M parameters, although in the released code its adaptive norms bring the expert to about 430M and the model to 3.35B parameters in all.

Training happens in two forms. Pretraining writes actions as FAST tokens, and post-training adds a flow-matching action expert. At run time π0.5 first predicts the next subtask as text, then the actions for it, which breaks a long chore into steps it can carry out one at a time. It was tested in **three real homes that were not in its training data**.



## 9. Faster and broader

After π0.5 the work split two ways. One line made VLAs faster to train or to run, and the other made them broader in what they can do.

Two models in 2025 attacked speed from opposite directions. [π0-FAST](https://arxiv.org/pdf/2501.09747) went back to tokens with a better tokenizer. FAST compresses an action chunk with a discrete cosine transform and byte-pair encoding, which trains up to 5× faster, but decoding the tokens one at a time makes inference slower than flow matching. [OpenVLA-OFT](https://arxiv.org/pdf/2502.19645) went the other way and fine-tuned OpenVLA to predict a chunk of continuous actions in one parallel pass, trained with an L1 loss. With one camera it generates actions 26× faster on the LIBERO benchmark and raises the success rate from 76.5% to 95.3%. With a wrist camera and the robot's state it reaches 97.1% and is about 17× faster.

The broader line started with [Gemini Robotics](https://arxiv.org/pdf/2503.20020) (2025), Google DeepMind's VLA built on Gemini 2.0. Its backbone runs in the cloud and a local action decoder runs on the robot. Separate On-Device versions run fully on the robot, and Gemini Robotics 2 controls whole humanoids. Every version is available only to partners, so this series does not profile it.

Physical Intelligence kept extending π0.5. [π0.6 and π*0.6](https://arxiv.org/pdf/2511.14759) (2025) moved to a Gemma 3 4B VLM and an 860M action expert, and π*0.6 adapts the model to learn from its own experience and corrections with reinforcement learning. [π0.6-MEM](https://arxiv.org/pdf/2603.03596) (2026) adds memory to π0.6, a short-term video memory and a long-term text memory, for tasks up to fifteen minutes long. [π0.7](https://arxiv.org/pdf/2604.15483) (2026) is a 5B model built on π0.6-MEM that can be prompted with goal images as well as language, and a lightweight world model produces those goal images at run time.

NVIDIA's GR00T line grew over the same period. [N1.5](https://research.nvidia.com/labs/gear/gr00t-n1_5/index.html) freezes its VLM and follows language better, [N1.6](https://research.nvidia.com/labs/gear/gr00t-n1_6/index.html) doubles the diffusion transformer and adds data for moving and manipulating with the whole body, and [N1.7](https://huggingface.co/blog/nvidia/gr00t-n1-7) adds finger-level control, trained on 20,854 hours of human egocentric video from [EgoScale](https://arxiv.org/pdf/2602.16710). These releases ran from 2025 to 2026.



## 10. What changed

| Model | Year | Size | Backbone | Actions |
|---|---|---|---|---|
| RT-1 | 2022 | 35M | EfficientNet-B3 and a transformer | 256-bin tokens |
| RT-2 | 2023 | 5B to 55B | PaLI-X or PaLM-E | 256-bin text tokens |
| Octo | 2024 | 27M, 93M | Transformer | Diffusion |
| OpenVLA | 2024 | 7B | SigLIP, DINOv2 and Llama 2 | 256-bin tokens |
| π0 | 2024 | 3.3B | PaliGemma and an action expert | Flow-matching chunks |
| GR00T N1 | 2025 | 2.2B | Eagle-2 and a diffusion transformer | Flow-matching chunks |
| π0.5 | 2025 | 3.35B | PaliGemma and an action expert | FAST tokens, then flow matching |
| OpenVLA-OFT | 2025 | 7B | OpenVLA | Continuous chunks |

Read down the table and three things move together. The backbone went from a small model that learned from one fleet's demonstrations to a pretrained vision-language model that brings web knowledge with it, which is why the sizes jump from millions to billions of parameters. The data went from one lab's 130k episodes to over 1M pooled across labs, then thousands of hours from many robot types, homes and the web. The actions went from one token per action dimension, a few times a second, to whole chunks of continuous actions at up to 50 Hz.



## 11. What comes next

The next notes profile seven VLAs on the A100, RTX 4090 and Thor, in the order their ideas appeared. RT-1 turns camera images and an instruction into action tokens with a small transformer. Octo replaces action tokens with a diffusion head that outputs a chunk of 4 actions. OpenVLA builds on a pretrained 7B language model and writes each action one token at a time, and OpenVLA-OFT keeps that model but outputs a chunk of 8 actions in a single pass. π0 runs the vision-language model once, and a small action expert generates 50 actions with flow matching. π0.5 keeps that design and trains on broader data, so it works in homes it never saw. GR00T N1.7 pairs a vision-language model with a large diffusion transformer shared by many robots.

RT-2 and Gemini Robotics are left out because they are closed.
