# Physical AI Inference { .home-title }

Profiling vision-language-action model (VLA) and world-action model (WAM) inference on a Jetson AGX Thor.

## Introduction { .box-heading }

**Why write this?**

This series documents my learning journey into Physical AI inference. After reading papers on VLA and WAM models, I couldn't find many write-ups comparing their latency, throughput, and energy across a range of models. So I started drafting my own analytical models of where the time and energy go, then profiling them on edge hardware to see where my intuition held and where it broke. Each post is one step of that process, written to build a deeper understanding of edge AI inference and its bottlenecks.

## Notes { .box-heading }

| Section | Notes | Summary |
|---|---|---|
| Edge Hardware Fundamentals | [01 Thor Architecture](01_edge_hardware/01-01-thor-architecture.md) | GPU, unified CPU/GPU memory, bandwidth, power modes |
|  | 02 Roofline at Batch Size 1 | Ridge point on Thor, why edge inference is usually memory-bound |
|  | 03 Profiling Toolkit & Methodology | Clocks, power rails, warmup, p50/p95, what to trust |
| VLA Basics | 01 Anatomy of a VLA | Vision encoder, backbone, action head, cost of each |

## About { .box-heading }

ECE undergrad @ UT Austin, class of 2028.

- **Intern**: ML for Physical Design @ Tenstorrent → Technology PPA @ Apple → AI Inference Co-Design @ Tesla
- **Research**: Laboratory for Computer Architecture (LCA), UT Austin
- **Building**: Co-founder of Longhorn Silicon, UT Austin's first student silicon design organization, taping out AI inference accelerators
