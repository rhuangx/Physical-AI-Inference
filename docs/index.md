# Physical AI Inference { .home-title }

Profiling vision-language-action model (VLA) and world-action model (WAM) inference on two GPUs: RTX 4090 and Jetson AGX Thor.

![A humanoid robot hand picks up a green cube, linked by a glowing green line to the GPU on a compute module](assets/home/hero.jpg){ .home-hero }

## Introduction { .box-heading }

This series documents my learning journey into Physical AI inference. After reading papers on VLA and WAM models, I couldn't find many write-ups comparing their latency and throughput across a range of models. So I started drafting my own analytical models of where the time goes, then profiling them on desktop and edge GPUs to see where my intuition held and where it broke. Each post is one step of that process, written to build a deeper understanding of AI inference and its bottlenecks.

## Notes { .box-heading }

<div class="notes-table" markdown>

| Section | Notes | Summary |
|---|---|---|
| GPU Fundamentals | [GPU Architecture](gpu-fundamentals/gpu-architecture.md) | SMs, Tensor Cores and memory hierarchy across 4090 and Thor |
|  | [Roofline at Batch Size 1](gpu-fundamentals/roofline-batch-1.md) | Ridge points on each GPU and when batch-1 inference is limited by memory |
| Model Building Blocks | [Vision Encoders](model-building-blocks/vision-encoders.md) | How ViT encoders turn images into tokens, and what they cost on each GPU |
|  | [Language Models](model-building-blocks/language-models.md) | Prefill, decode and the KV cache, and the weight reads behind each token |
|  | [Diffusion & Flow Matching](model-building-blocks/diffusion-flow-matching.md) | From DDPM to flow matching, and how denoising steps drive latency |
|  | [Putting It Together](model-building-blocks/putting-it-together.md) | How the three blocks compare, and where the time for a π0 chunk goes |
| VLA Profiling | [A History of VLAs](vla-profiling/history-of-vlas.md) | From RT-1 to π0.5: how VLA data, architecture and training changed |
|  | [RT-1](vla-profiling/rt-1.md) | An early large-scale robot transformer, profiled on RTX 4090 and Thor |
|  | [Octo](vla-profiling/octo.md) | An open generalist policy with a diffusion action head |
|  | [OpenVLA](vla-profiling/openvla.md) | A 7B VLA that decodes actions as tokens, and OFT, which needs one pass |
|  | [π0 and π0.5](vla-profiling/pi.md) | A vision-language model that runs once, and an action expert that runs 10 times |
|  | [GR00T N1.7](vla-profiling/groot.md) | A 16-layer vision-language model and a diffusion transformer for many robots |
|  | [Putting It Together](vla-profiling/putting-it-together.md) | Accuracy, speed and GPU use across seven VLAs, and how to design a fast one |
| WAM Profiling | [A History of WAMs](wam-profiling/history-of-wams.md) | How World Action Models went from generating whole videos to skipping them |
|  | [Cosmos Policy](wam-profiling/cosmos-policy.md) | A video model that denoises future images and actions together, then decodes the video |
|  | [DreamZero](wam-profiling/dreamzero.md) | A large video model that generates a video chunk and its actions on every call |
|  | [LingBot-VA](wam-profiling/lingbot-va.md) | A video model that takes turns between video and actions, chunk by chunk |
|  | [Fast-WAM](wam-profiling/fast-wam.md) | A WAM that can act from the current frame or imagine the future first |
|  | [V-JEPA 2-AC](wam-profiling/v-jepa-2-ac.md) | A predictor that plans each action by searching over hundreds of candidates |
|  | [Cosmos 3 Edge](wam-profiling/cosmos-3-edge.md) | A video model with a built-in reasoner, which denoises 32 actions in 8 passes |
|  | [Putting It Together](wam-profiling/putting-it-together.md) | Where the time goes across six WAMs on Thor, which keep up, and how accurate they are |

</div>

## About { .box-heading }

ECE undergrad @ UT Austin, class of 2028.

- **Intern**: ML for Physical Design @ Tenstorrent → Technology PPA @ Apple → AI Inference Co-Design @ Tesla
- **Research**: Laboratory for Computer Architecture (LCA), UT Austin
- **Building**: Co-founder of Longhorn Silicon, UT Austin's first student silicon design organization, taping out AI inference accelerators
