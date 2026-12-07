"""Benchmark the language models of two VLAs at batch 1: Gemma 2B (π0, π0.5) and Llama 2 7B (OpenVLA).

The models are rebuilt from their published shapes in plain PyTorch (BF16, random weights,
fused SDPA attention), so nothing needs downloading and every pass can be captured in a CUDA
graph. Weights do not change timing.

Measures, with CUDA-graph replay (and eager for reference):
  - prefill latency vs prompt length N (blocks only, no output head)
  - decode latency per token vs context length n (blocks, output head, KV cache read)
Optionally (--profile) records torch.profiler traces of one prefill and one decode step and
summarizes them with ../vision_encoders/kernel_profile.py. --timeline records a kernel-by-kernel
timeline of π0's prefill (Gemma, 800 tokens) and one OpenVLA decode step (Llama, 280 cached tokens)
with ../vision_encoders/timeline.py.

Usage (from the repo root):
    python profiling/language_models/bench.py --quick
    python profiling/language_models/bench.py
    python profiling/language_models/bench.py --profile
    python profiling/language_models/bench.py --timeline
"""

import argparse
import importlib.util
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
_spec = importlib.util.spec_from_file_location("ve_bench", ROOT / "profiling" / "vision_encoders" / "bench.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)  # reuse gpu_peaks, nvidia_smi, host_cpu, git_state, time_batch

MODELS = {
    "gemma2b": dict(label="Gemma 2B", vocab=256000, D=2048, F=16384, L=18, Hq=8, Hkv=1, dh=256,
                    act="gelu_tanh", tied=True, embed_scale=True, gemma_norm=True, eps=1e-6, prefix_bidirectional=True),
    "llama2_7b": dict(label="Llama 2 7B", vocab=32000, D=4096, F=11008, L=32, Hq=32, Hkv=32, dh=128,
                      act="silu", tied=False, embed_scale=False, gemma_norm=False, eps=1e-5, prefix_bidirectional=False),
}
PREFILL_N = [64, 128, 256, 280, 512, 800, 1024, 2048]
DECODE_CTX = [64, 280, 800, 2048]
MAX_LEN = 2048 + 8


class RMSNorm(nn.Module):
    def __init__(self, d, eps, gemma, **kw):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d, **kw) if gemma else torch.ones(d, **kw))
        self.eps, self.gemma = eps, gemma

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        w = (1.0 + self.weight.float()) if self.gemma else self.weight.float()
        return (xf * w).to(x.dtype)


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Block(nn.Module):
    def __init__(self, c, **kw):
        super().__init__()
        D, F, Hq, Hkv, dh = c["D"], c["F"], c["Hq"], c["Hkv"], c["dh"]
        lin = lambda i, o: nn.Linear(i, o, bias=False, **kw)
        self.c = c
        self.norm1, self.norm2 = RMSNorm(D, c["eps"], c["gemma_norm"], **kw), RMSNorm(D, c["eps"], c["gemma_norm"], **kw)
        self.q, self.k, self.v, self.o = lin(D, Hq * dh), lin(D, Hkv * dh), lin(D, Hkv * dh), lin(Hq * dh, D)
        self.gate, self.up, self.down = lin(D, F), lin(D, F), lin(F, D)

    def mlp(self, x):
        g = self.gate(x)
        g = Fn.gelu(g, approximate="tanh") if self.c["act"] == "gelu_tanh" else Fn.silu(g)
        return self.down(g * self.up(x))

    def forward(self, x, cos, sin, cache_k, cache_v, start, causal):
        c, (B, T, _) = self.c, x.shape
        h = self.norm1(x)
        q = self.q(h).view(B, T, c["Hq"], c["dh"]).transpose(1, 2)
        k = self.k(h).view(B, T, c["Hkv"], c["dh"]).transpose(1, 2)
        v = self.v(h).view(B, T, c["Hkv"], c["dh"]).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        cache_k[:, :, start:start + T] = k
        cache_v[:, :, start:start + T] = v
        keys, values = cache_k[:, :, :start + T], cache_v[:, :, :start + T]
        a = Fn.scaled_dot_product_attention(q, keys, values, is_causal=causal and T > 1, enable_gqa=c["Hkv"] != c["Hq"])
        x = x + self.o(a.transpose(1, 2).reshape(B, T, c["Hq"] * c["dh"]))
        return x + self.mlp(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, c, device, dtype):
        super().__init__()
        kw = dict(device=device, dtype=dtype)
        self.c = c
        self.embed = nn.Embedding(c["vocab"], c["D"], **kw)
        self.blocks = nn.ModuleList(Block(c, **kw) for _ in range(c["L"]))
        self.norm = RMSNorm(c["D"], c["eps"], c["gemma_norm"], **kw)
        self.head = None if c["tied"] else nn.Linear(c["D"], c["vocab"], bias=False, **kw)
        inv = 1.0 / (10000 ** (torch.arange(0, c["dh"], 2, device=device).float() / c["dh"]))
        ang = torch.outer(torch.arange(MAX_LEN, device=device).float(), inv)
        emb = torch.cat((ang, ang), dim=-1)
        self.register_buffer("cos", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin", emb.sin().to(dtype), persistent=False)
        shape = (c["L"], 1, c["Hkv"], MAX_LEN, c["dh"])
        self.cache_k = torch.zeros(shape, **kw)
        self.cache_v = torch.zeros(shape, **kw)

    def run(self, ids, start, causal, logits):
        """Run tokens ids[:, :T] at positions start..start+T. Returns last-token logits if asked."""
        T = ids.shape[1]
        x = self.embed(ids)
        if self.c["embed_scale"]:
            x = x * (self.c["D"] ** 0.5)
        cos, sin = self.cos[start:start + T], self.sin[start:start + T]
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, self.cache_k[i], self.cache_v[i], start, causal)
        if not logits:
            return x
        h = self.norm(x[:, -1:])
        w = self.embed.weight if self.head is None else self.head.weight
        return h @ w.t()


def runner(fn, mode):
    if mode == "eager":
        return fn
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode():
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
    torch.cuda.synchronize()
    return graph.replay


def analytic(c, kind, n):
    """Matmul + attention FLOPs (section 2.1 of the Language Models note)."""
    blocks = c["L"] * (2 * c["D"] * c["Hq"] * c["dh"] + 2 * c["D"] * c["Hkv"] * c["dh"] + 3 * c["D"] * c["F"])
    head = c["D"] * c["vocab"]
    if kind == "prefill":
        return 2 * blocks * n + 4 * c["L"] * n * n * c["Hq"] * c["dh"], 2 * blocks
    return 2 * (blocks + head) + 4 * c["L"] * n * c["Hq"] * c["dh"], 2 * (blocks + head) + n * 2 * c["L"] * c["Hkv"] * c["dh"] * 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--quick", action="store_true", help="smoke test: few sizes, 3 warmup and 5 timed runs")
    ap.add_argument("--profile", action="store_true", help="kernel profile of one prefill and one decode step instead")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of π0 prefill and one OpenVLA decode step instead")
    ap.add_argument("--modes", nargs="+", default=["graph", "eager"], choices=["graph", "eager"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    dev, dt = torch.device("cuda"), torch.bfloat16
    torch.manual_seed(0)
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    prefill_n = [280, 800] if args.quick else PREFILL_N
    decode_ctx = [280] if args.quick else DECODE_CTX
    gpu = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = args.out or ROOT / "results" / "language-models" / slug
    out.mkdir(parents=True, exist_ok=True)
    peak_key, peaks = ve.gpu_peaks(gpu)
    record = {"gpu": gpu, "peaks": {"key": peak_key, "flops": peaks[0], "bandwidth": peaks[1]},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "timestamp": datetime.now(timezone.utc).isoformat(), "quick": args.quick, "dtype": "bfloat16",
                      "warmup": warmup, "iters": iters, "host_cpu": ve.host_cpu(), "git": ve.git_state(),
                      "weights": "random, shapes from the published configs"},
              "nvidia_smi_before": ve.nvidia_smi(), "models": {}}
    print(f"GPU: {gpu}  torch {torch.__version__}")

    for key in args.models:
        c = MODELS[key]
        model = Decoder(c, dev, dt).eval()
        params = sum(p.numel() for p in model.parameters())
        print(f"\n{c['label']}: {params / 1e9:.2f}B params")
        res = {"label": c["label"], "params": params, "prefill": [], "decode": []}

        if args.timeline:
            tl = importlib.import_module("timeline")
            # π0: Gemma's 800-token prefill. OpenVLA: Llama's 280-token prefill and one decode step.
            cases = [("prefill", 800)] if key == "gemma2b" else [("prefill", 280), ("decode", 280)]
            res["timeline"] = {}
            for kind, n in cases:
                with torch.inference_mode():
                    if kind == "prefill":
                        ids = torch.randint(0, c["vocab"], (1, n), device=dev)
                        fn = lambda ids=ids: model.run(ids, 0, not c["prefix_bidirectional"], False)
                    else:
                        ids = torch.randint(0, c["vocab"], (1, 1), device=dev)
                        fn = lambda ids=ids, n=n: model.run(ids, n, True, True)
                res["timeline"][f"{kind}-{n}"] = tl.capture(fn, runner(fn, "graph"), f"{key}-{kind}-{n}", out, gpu, peaks)
        elif args.profile:
            kp = importlib.import_module("kernel_profile")
            from torch.profiler import ProfilerActivity, profile, record_function
            cases = [("prefill", 800 if key == "gemma2b" else 280), ("decode", 280)]
            res["profile"] = []
            for kind, n in cases:
                with torch.inference_mode():
                    if kind == "prefill":
                        ids = torch.randint(0, c["vocab"], (1, n), device=dev)
                        fn = lambda: model.run(ids, 0, not c["prefix_bidirectional"], False)
                    else:
                        ids = torch.randint(0, c["vocab"], (1, 1), device=dev)
                        fn = lambda: model.run(ids, n, True, True)
                    for _ in range(warmup):
                        fn()
                    torch.cuda.synchronize()
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        for _ in range(10):
                            with record_function("forward"):
                                fn()
                                torch.cuda.synchronize()
                trace = out / f"trace-{key}-{kind}-{n}.json"
                prof.export_chrome_trace(str(trace))
                s = kp.summarize(trace, 10, 1, torch.cuda.get_device_properties(0).multi_processor_count)
                s.update(kind=kind, n=n)
                res["profile"].append(s)
                share = ", ".join(f"{a} {b:.0f}%" for a, b in s["share_by_category_pct"].items())
                print(f"  {kind} n={n}: GPU busy {s['gpu_busy_ms']:.2f} ms  {share}")
        else:
            for n in prefill_n:
                ids = torch.randint(0, c["vocab"], (1, n), device=dev)
                fn = lambda: model.run(ids, 0, not c["prefix_bidirectional"], False)
                fl, by = analytic(c, "prefill", n)
                for mode in args.modes:
                    t = ve.time_batch(runner(fn, mode), warmup, iters)
                    res["prefill"].append({"mode": mode, "n": n, **t, "flops": fl, "weight_bytes": by})
                    print(f"  prefill {mode:>5} N={n:>5}: median {t['median_ms']:8.3f} ms  p95 {t['p95_ms']:8.3f} ms  "
                          f"{fl / t['median_ms'] / 1e9:6.1f} TFLOPS")
            for n in decode_ctx:
                ids = torch.randint(0, c["vocab"], (1, 1), device=dev)
                fn = lambda: model.run(ids, n, True, True)
                fl, by = analytic(c, "decode", n)
                for mode in args.modes:
                    t = ve.time_batch(runner(fn, mode), warmup, iters)
                    res["decode"].append({"mode": mode, "n": n, **t, "flops": fl, "bytes": by})
                    print(f"  decode  {mode:>5} n={n:>5}: median {t['median_ms']:8.3f} ms  p95 {t['p95_ms']:8.3f} ms  "
                          f"{by / t['median_ms'] / 1e6:6.1f} GB/s")
        record["models"][key] = res
        del model
        torch.cuda.empty_cache()

    record["nvidia_smi_after"] = ve.nvidia_smi()
    name = "timeline-summary" if args.timeline else "profile-summary" if args.profile else f"{slug}{'-quick' if args.quick else ''}"
    (out / f"{name}.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved {out / (name + '.json')}")


if __name__ == "__main__":
    main()
