"""Benchmark π0's action expert sampling one action chunk with flow matching, at batch 1.

The expert is rebuilt from its published shapes in plain PyTorch (BF16, random weights), using the
same transformer block as ../language_models/bench.py: width 1024, MLP 4096, 18 layers, 8 query
heads sharing 1 key/value head of 256. The language model's KV cache for an 800-token prefix is
filled with random values, so Gemma never runs (its prefill is in the Language Models note).

One step embeds the robot state and the noisy actions (with the flow-matching time), runs the 18
blocks over those H + 1 tokens while attending to the cached prefix, projects out a velocity and
takes an Euler step. All K steps are timed together, with CUDA-graph replay (and eager for reference):
  - steps K = 1..10 at a 50-action chunk
  - chunk length H = 10..200 at 10 steps
Optionally (--profile) records a torch.profiler trace of one 10-step sample and summarizes it with
../vision_encoders/kernel_profile.py. --timeline records a kernel-by-kernel timeline of one
denoising step (50 actions) with ../vision_encoders/timeline.py.

Usage (from the repo root):
    python profiling/diffusion_flow_matching/bench.py --quick
    python profiling/diffusion_flow_matching/bench.py
    python profiling/diffusion_flow_matching/bench.py --profile
    python profiling/diffusion_flow_matching/bench.py --timeline
"""

import argparse
import importlib
import importlib.util
import json
import math
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("lm_bench", ROOT / "profiling" / "language_models" / "bench.py")
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)  # reuse Block, RMSNorm and runner, and through lm.ve the timing and env helpers
ve = lm.ve

EXPERT = dict(label="π0 action expert", D=1024, F=4096, L=18, Hq=8, Hkv=1, dh=256,
              act="gelu_tanh", gemma_norm=True, eps=1e-6)
ACTION_DIM = 32           # π0 pads every robot's actions and state to 32 dimensions
PREFIX = 800              # language model tokens in the KV cache: 3 images x 256 + prompt
STEPS = [1, 2, 4, 6, 8, 10]
CHUNKS = [10, 25, 50, 100, 200]
MAX_LEN = 1024


def time_embedding(tau, d):
    """Sine-cosine embedding of the flow-matching time tau in [0, 1]."""
    half = d // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half) / half)
    ang = tau * 1000.0 * freqs
    return torch.cat((ang.sin(), ang.cos()))


class ActionExpert(nn.Module):
    def __init__(self, c, device, dtype):
        super().__init__()
        kw = dict(device=device, dtype=dtype)
        D = c["D"]
        self.c, self.kw = c, kw
        self.state_proj = nn.Linear(ACTION_DIM, D, **kw)
        self.action_in = nn.Linear(ACTION_DIM, D, **kw)
        self.time_in = nn.Linear(2 * D, D, **kw)
        self.time_out = nn.Linear(D, D, **kw)
        self.blocks = nn.ModuleList(lm.Block(c, **kw) for _ in range(c["L"]))
        self.norm = lm.RMSNorm(D, c["eps"], c["gemma_norm"], **kw)
        self.action_out = nn.Linear(D, ACTION_DIM, **kw)
        inv = 1.0 / (10000 ** (torch.arange(0, c["dh"], 2, device=device).float() / c["dh"]))
        ang = torch.outer(torch.arange(MAX_LEN, device=device).float(), inv)
        emb = torch.cat((ang, ang), dim=-1)
        self.register_buffer("cos", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin", emb.sin().to(dtype), persistent=False)
        # The language model's keys and values for the prefix: written once, read at every step.
        shape = (c["L"], 1, c["Hkv"], MAX_LEN, c["dh"])
        self.cache_k = torch.randn(shape, **kw)
        self.cache_v = torch.randn(shape, **kw)

    def velocity(self, x, temb, state):
        """One pass of the expert: x [1, H, 32] noisy actions -> velocity [1, H, 32]."""
        H = x.shape[1]
        a = self.action_in(x)
        a = self.time_out(Fn.silu(self.time_in(torch.cat((a, temb.expand(1, H, -1)), dim=-1))))
        h = torch.cat((self.state_proj(state), a), dim=1)           # [1, H + 1, D]
        T = H + 1
        cos, sin = self.cos[PREFIX:PREFIX + T], self.sin[PREFIX:PREFIX + T]
        for i, blk in enumerate(self.blocks):
            # Writes this step's keys and values after the prefix, then attends to prefix + own tokens.
            h = blk(h, cos, sin, self.cache_k[i], self.cache_v[i], PREFIX, False)
        return self.action_out(self.norm(h[:, 1:]))

    def sampler(self, steps, chunk):
        """Return fn() that runs one full sample: Euler steps of 1/steps from noise (tau = 0) to actions (tau = 1)."""
        noise = torch.randn(1, chunk, ACTION_DIM, **self.kw)
        state = torch.randn(1, 1, ACTION_DIM, **self.kw)
        temb = torch.stack([time_embedding(k / steps, self.c["D"]) for k in range(steps)]).to(**self.kw)
        out = torch.empty_like(noise)
        dt = 1.0 / steps

        def fn():
            x = noise
            for k in range(steps):
                x = x + dt * self.velocity(x, temb[k], state)
            out.copy_(x)
        return fn


def analytic(c, params, steps, chunk):
    """FLOPs and bytes for one sample (section 2 of the Diffusion & Flow Matching note)."""
    T = chunk + 1
    blocks = c["L"] * (2 * c["D"] * c["Hq"] * c["dh"] + 2 * c["D"] * c["Hkv"] * c["dh"] + 3 * c["D"] * c["F"])
    flops = 2 * blocks * T + 4 * c["L"] * T * (T + PREFIX) * c["Hq"] * c["dh"]
    cache = (PREFIX + T) * 2 * c["L"] * c["Hkv"] * c["dh"] * 2
    return steps * flops, steps * (2 * params + cache)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 and 10 steps at 50 actions, 3 warmup and 5 timed runs")
    ap.add_argument("--profile", action="store_true", help="kernel profile of one 10-step, 50-action sample instead")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one 50-action denoising step instead")
    ap.add_argument("--modes", nargs="+", default=["graph", "eager"], choices=["graph", "eager"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    dev, dt = torch.device("cuda"), torch.bfloat16
    torch.manual_seed(0)
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    gpu = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = args.out or ROOT / "results" / "diffusion-flow-matching" / slug
    out.mkdir(parents=True, exist_ok=True)
    peak_key, peaks = ve.gpu_peaks(gpu)
    record = {"gpu": gpu, "peaks": {"key": peak_key, "flops": peaks[0], "bandwidth": peaks[1]},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "timestamp": datetime.now(timezone.utc).isoformat(), "quick": args.quick, "dtype": "bfloat16",
                      "warmup": warmup, "iters": iters, "host_cpu": ve.host_cpu(), "git": ve.git_state(),
                      "weights": "random, shapes from the published config", "prefix_tokens": PREFIX},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu}  torch {torch.__version__}")

    expert = ActionExpert(EXPERT, dev, dt).eval()
    params = sum(p.numel() for p in expert.parameters())
    record["expert"] = {"label": EXPERT["label"], "params": params, "runs": []}
    print(f"{EXPERT['label']}: {params / 1e6:.1f}M params, {PREFIX}-token prefix")

    if args.timeline:
        tl = importlib.import_module("timeline")
        fn = expert.sampler(1, 50)
        record["timeline"] = tl.capture(fn, lm.runner(fn, "graph"), "expert-1step-50actions", out, gpu, peaks)
    elif args.profile:
        kp = importlib.import_module("kernel_profile")
        from torch.profiler import ProfilerActivity, profile, record_function
        steps, chunk = 10, 50
        fn = expert.sampler(steps, chunk)
        with torch.inference_mode():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(10):
                    with record_function("forward"):
                        fn()
                        torch.cuda.synchronize()
        trace = out / f"trace-expert-{steps}steps-{chunk}actions.json"
        prof.export_chrome_trace(str(trace))
        s = kp.summarize(trace, 10, 1, torch.cuda.get_device_properties(0).multi_processor_count)
        s.update(steps=steps, chunk=chunk)
        record["profile"] = s
        share = ", ".join(f"{a} {b:.0f}%" for a, b in s["share_by_category_pct"].items())
        print(f"  {steps} steps, {chunk} actions: GPU busy {s['gpu_busy_ms']:.2f} ms  {share}")
    else:
        step_list, chunk_list = ([1, 10], [50]) if args.quick else (STEPS, CHUNKS)
        configs = sorted({(k, 50) for k in step_list} | {(10, h) for h in chunk_list})
        for steps, chunk in configs:
            fn = expert.sampler(steps, chunk)
            fl, by = analytic(EXPERT, params, steps, chunk)
            for mode in args.modes:
                t = ve.time_batch(lm.runner(fn, mode), warmup, iters)
                bw = 100 * by / (t["median_ms"] / 1e3) / peaks[1] if peaks[1] else None
                record["expert"]["runs"].append({"mode": mode, "steps": steps, "chunk": chunk, **t,
                                                 "flops": fl, "bytes": by, "bandwidth_pct": bw})
                print(f"  {mode:>5} K={steps:>2} H={chunk:>3}: median {t['median_ms']:8.3f} ms  p95 {t['p95_ms']:8.3f} ms  "
                      f"{by / t['median_ms'] / 1e6:7.1f} GB/s" + (f" ({bw:.0f}% of peak)" if bw else ""))

    record["nvidia_smi_after"] = ve.nvidia_smi()
    name = "timeline-summary" if args.timeline else "profile-summary" if args.profile else f"{slug}{'-quick' if args.quick else ''}"
    (out / f"{name}.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved {out / (name + '.json')}")


if __name__ == "__main__":
    main()
