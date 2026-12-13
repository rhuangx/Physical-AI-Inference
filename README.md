# Physical AI Inference

![A humanoid robot hand picks up a green cube, linked by a glowing green line to the GPU on a compute module](docs/assets/home/hero.jpg)

Profiling vision-language-action model (VLA) and world-action model (WAM) inference on an RTX 4090 and a Jetson AGX Thor.

📖 **Website**: <https://rhuangx.github.io/Physical-AI-Inference/>

**[About Planning]**

- **GPU Fundamentals**: what's inside the two GPUs, and the roofline at batch size 1
- **Model Building Blocks**: vision encoders, language models and diffusion, each estimated and then measured
- **VLA Profiling**: from RT-1 to GR00T N1.7, where each model's time goes on Thor
- **WAM Profiling**: six World Action Models, what they generate before acting and whether they keep up with the robot

**[Why write this?]**

After reading papers on VLAs and WAMs, I couldn't find many write-ups that compare their latency across models, or that explain where the time goes. So I started estimating it from first principles, then profiling the released code kernel by kernel to see where my intuition held and where it broke.

**[About Me]**

ECE undergrad @ UT Austin, class of 2028.

- **Intern**: ML for Physical Design @ Tenstorrent → Technology PPA @ Apple → AI Inference Co-Design @ Tesla
- **Research**: Laboratory for Computer Architecture (LCA), UT Austin
- **Building**: Co-founder of Longhorn Silicon, UT Austin's first student silicon design organization

## Notes

| Topic | Note | Summary |
|---|---|---|
| GPU Fundamentals | [GPU Architecture](https://rhuangx.github.io/Physical-AI-Inference/gpu-fundamentals/gpu-architecture.html) | SMs, Tensor Cores and memory hierarchy across 4090 and Thor |
|  | [Roofline at Batch Size 1](https://rhuangx.github.io/Physical-AI-Inference/gpu-fundamentals/roofline-batch-1.html) | Ridge points on each GPU and when batch-1 inference is limited by memory |
| Model Building Blocks | [Vision Encoders](https://rhuangx.github.io/Physical-AI-Inference/model-building-blocks/vision-encoders.html) | How ViT encoders turn images into tokens, and what they cost on each GPU |
|  | [Language Models](https://rhuangx.github.io/Physical-AI-Inference/model-building-blocks/language-models.html) | Prefill, decode and the KV cache, and the weight reads behind each token |
|  | [Diffusion & Flow Matching](https://rhuangx.github.io/Physical-AI-Inference/model-building-blocks/diffusion-flow-matching.html) | From DDPM to flow matching, and how denoising steps drive latency |
|  | [Putting It Together](https://rhuangx.github.io/Physical-AI-Inference/model-building-blocks/putting-it-together.html) | How the three blocks compare, and where the time for a π0 chunk goes |
| VLA Profiling | [A History of VLAs](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/history-of-vlas.html) | From RT-1 to π0.5: how VLA data, architecture and training changed |
|  | [RT-1](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/rt-1.html) | An early large-scale robot transformer, profiled on RTX 4090 and Thor |
|  | [Octo](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/octo.html) | An open generalist policy with a diffusion action head |
|  | [OpenVLA](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/openvla.html) | A 7B VLA that decodes actions as tokens, and OFT, which needs one pass |
|  | [π0 and π0.5](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/pi.html) | A vision-language model that runs once, and an action expert that runs 10 times |
|  | [GR00T N1.7](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/groot.html) | A 16-layer vision-language model and a diffusion transformer for many robots |
|  | [Putting It Together](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/putting-it-together.html) | Accuracy, speed and GPU use across seven VLAs, and how to design a fast one |
| WAM Profiling | [A History of WAMs](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/history-of-wams.html) | How World Action Models went from generating whole videos to skipping them |
|  | [Cosmos Policy](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/cosmos-policy.html) | A video model that denoises future images and actions together, then decodes the video |
|  | [DreamZero](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/dreamzero.html) | A large video model that generates a video chunk and its actions on every call |
|  | [LingBot-VA](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/lingbot-va.html) | A video model and an action model that take turns, chunk by chunk |
|  | [Fast-WAM](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/fast-wam.html) | A WAM that can act from the current frame or imagine the future first |
|  | [V-JEPA 2-AC](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/v-jepa-2-ac.html) | A predictor that plans each action by searching over hundreds of candidates |
|  | [Cosmos 3 Edge](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/cosmos-3-edge.html) | A video model with a built-in reasoner that denoises 32 actions in 8 passes |
|  | [Putting It Together](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/putting-it-together.html) | Where the time goes across six WAMs on Thor, which keep up, and how accurate they are |
