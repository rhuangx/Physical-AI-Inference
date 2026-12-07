"""Benchmark VLA vision encoders against the roofline estimates in section 2.

Measures batch latency (CUDA events, median and p95) and throughput for
SigLIP So400m/14 at 224 and 384 and DINOv2 ViT-L/14 at 224, in BF16 with
fused SDPA attention. Each batch is timed two ways:

  eager  plain PyTorch, one Python-launched kernel at a time
  graph  the same kernels captured once in a CUDA graph and replayed,
         which removes CPU launch overhead

Each run is compared with the roofline prediction max(FLOPs / P, Bytes / B).

Usage:
    python bench.py                 # full sweep
    python bench.py --quick         # smoke test: batch 1, 5 timed runs
    python bench.py --configs siglip224 --pretrained
    python bench.py --modes graph   # CUDA graphs only
"""

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import measure  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode

# Section 2.4 analytic FLOPs per image (weight matmuls plus attention, no
# softmax, norms or GELU).
CONFIGS = {
    "siglip224": dict(
        label="SigLIP So400m/14, 224",
        timm_name="vit_so400m_patch14_siglip_224",
        img_size=224,
        kwargs={},
        analytic_gflops=219.0,
    ),
    "siglip384": dict(
        label="SigLIP So400m/14, 384",
        timm_name="vit_so400m_patch14_siglip_384",
        img_size=384,
        kwargs={},
        analytic_gflops=666.4,
    ),
    "dinov2_224": dict(
        label="DINOv2 ViT-L/14, 224",
        timm_name="vit_large_patch14_dinov2.lvd142m",
        img_size=224,
        kwargs={"img_size": 224},
        analytic_gflops=162.0,
    ),
}

# Dense BF16/FP16 Tensor Core peak (FLOP/s) and DRAM bandwidth (bytes/s),
# matching the GPU Architecture and Roofline notes.
GPU_PEAKS = {
    "A100-SXM4-80GB": (312e12, 2039e9),
    "RTX 4090": (165.2e12, 1008e9),
    "Thor": (258e12, 273e9),
}

SWEEP_BATCHES = [1, 2, 3, 4, 8, 16, 32, 64]
QUICK_BATCHES = [1]


def gpu_peaks(name):
    for key, peaks in GPU_PEAKS.items():
        if key in name:
            return key, peaks
    if "A100" in name:
        print(f"WARNING: {name} is not the A100 80GB SXM. Peaks and predictions assume SXM.")
        return "A100-SXM4-80GB", GPU_PEAKS["A100-SXM4-80GB"]
    print(f"WARNING: no peaks known for {name}. Roofline columns will be empty.")
    return None, (None, None)


def nvidia_smi():
    fields = "name,driver_version,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.draw,power.limit,temperature.gpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()[0]
        return dict(zip(fields.split(","), [v.strip() for v in out.split(",")]))
    except (OSError, subprocess.CalledProcessError, IndexError):
        return {}


def host_cpu():
    """CPU model and clock of the host, from lscpu (the eager timings depend on it)."""
    info = {}
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            key, _, value = line.partition(":")
            if key.strip() in ("Model name", "CPU max MHz", "CPU(s)", "Socket(s)"):
                info[key.strip()] = value.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def git_state():
    """Commit hash and whether the working tree had uncommitted changes."""
    repo = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "profiling"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "profiling_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {}


def build_model(cfg, pretrained, device):
    model = timm.create_model(cfg["timm_name"], pretrained=pretrained, num_classes=0, **cfg["kwargs"])
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    # forward_features never runs the pooling or classifier head, so leave
    # those weights out of the byte count (SigLIP's attention-pool head is ~16M).
    unused = ("attn_pool", "head", "fc_norm")
    attn = [m for n, m in model.named_modules() if hasattr(m, "fused_attn") and not n.startswith(unused)]
    fused = sum(bool(m.fused_attn) for m in attn)
    params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(unused))
    return model, params, fused, len(attn)


def count_gflops(model, x):
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        tokens = model.forward_features(x)
    return fc.get_total_flops() / 1e9, list(tokens.shape)


def make_runner(model, x, mode):
    """Return a zero-argument callable that runs one forward pass."""
    if mode == "eager":
        return lambda: model.forward_features(x)
    # CUDA graph: warm up on a side stream, capture once, then replay.
    static_x = x.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode():
        with torch.cuda.stream(side):
            for _ in range(3):
                model.forward_features(static_x)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            model.forward_features(static_x)
    torch.cuda.synchronize()
    return graph.replay


def time_batch(run, warmup, iters):
    """Warm up, then time `iters` runs with CUDA events. Keeps every run's latency, samples SM clock, memory clock and
    power during the timed loop (profiling/common/measure.py) and records peak allocated memory."""
    with torch.inference_mode():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        out = measure.timed_loop(run, warmup, iters, measure.cuda_timer(torch))
        torch.cuda.synchronize()
        out["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        out["reserved_bytes"] = torch.cuda.memory_reserved()
    return out


def predict_ms(batch, gflops, weight_bytes, peaks):
    p, b = peaks
    if p is None:
        return None, None, None
    t_math = batch * gflops * 1e9 / p * 1e3
    t_mem = weight_bytes / b * 1e3  # weights are read once per batch
    return t_math, t_mem, ("compute-bound" if t_math >= t_mem else "memory-bound")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--quick", action="store_true", help="smoke test: batch 1, 3 warmup and 5 timed runs")
    ap.add_argument("--pretrained", action="store_true", help="load real weights (timing should not change)")
    ap.add_argument("--modes", nargs="+", default=["eager", "graph"], choices=["eager", "graph"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "results" / "vision-encoders")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    batches = QUICK_BATCHES if args.quick else SWEEP_BATCHES

    gpu_name = torch.cuda.get_device_name(0)
    peak_key, peaks = gpu_peaks(gpu_name)
    record = {
        "gpu": gpu_name,
        "peaks": {"key": peak_key, "flops": peaks[0], "bandwidth": peaks[1]},
        "env": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "timm": timm.__version__,
            "python": platform.python_version(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "quick": args.quick,
            "pretrained": args.pretrained,
            "dtype": "bfloat16",
            "warmup": warmup,
            "iters": iters,
            "modes": args.modes,
            "host_cpu": host_cpu(),
            "git": git_state(),
        },
        "nvidia_smi_before": nvidia_smi(),
        "configs": {},
    }
    print(f"GPU: {gpu_name}  torch {torch.__version__}  CUDA {torch.version.cuda}  timm {timm.__version__}")

    for key in args.configs:
        cfg = CONFIGS[key]
        model, params, fused, n_attn = build_model(cfg, args.pretrained, device)
        weight_bytes = 2 * params
        x1 = torch.randn(1, 3, cfg["img_size"], cfg["img_size"], device=device, dtype=torch.bfloat16)
        counted_gflops, token_shape = count_gflops(model, x1)
        print(f"\n{cfg['label']}: {params / 1e6:.1f}M params, tokens {token_shape}, "
              f"fused attention {fused}/{n_attn} layers, "
              f"GFLOPs counted {counted_gflops:.1f} vs analytic {cfg['analytic_gflops']:.1f}")

        runs = []
        oom = set()
        for batch in batches:
            x = torch.randn(batch, 3, cfg["img_size"], cfg["img_size"], device=device, dtype=torch.bfloat16)
            for mode in args.modes:
                if mode in oom:
                    continue
                try:
                    t = time_batch(make_runner(model, x, mode), warmup, iters)
                except torch.cuda.OutOfMemoryError:
                    print(f"  {mode} batch {batch}: out of memory, stopping this mode")
                    oom.add(mode)
                    torch.cuda.empty_cache()
                    continue
                t_math, t_mem, bound = predict_ms(batch, cfg["analytic_gflops"], weight_bytes, peaks)
                pred = max(t_math, t_mem) if t_math is not None else None
                run = {
                    "mode": mode,
                    "batch": batch,
                    **t,
                    "images_per_s": batch / t["median_ms"] * 1e3,
                    "pred_t_math_ms": t_math,
                    "pred_t_mem_ms": t_mem,
                    "pred_ms": pred,
                    "pred_bound": bound,
                    "pct_of_roofline": (100 * pred / t["median_ms"]) if pred else None,
                }
                runs.append(run)
                pct = f"{run['pct_of_roofline']:.0f}%" if pred else "n/a"
                print(f"  {mode:>5} batch {batch:>3}: median {t['median_ms']:.3f} ms  p95 {t['p95_ms']:.3f} ms  "
                      f"{run['images_per_s']:.0f} img/s  predicted {pred or 0:.3f} ms ({bound})  roofline {pct}")
                torch.cuda.empty_cache()
            if len(oom) == len(args.modes):
                break

        # Re-run batch 1 in each mode to check run-to-run drift.
        x1 = torch.randn(1, 3, cfg["img_size"], cfg["img_size"], device=device, dtype=torch.bfloat16)
        repeat, drift = {}, {}
        for mode in args.modes:
            first = next((r for r in runs if r["mode"] == mode and r["batch"] == 1), None)
            if first is None:
                continue
            repeat[mode] = time_batch(make_runner(model, x1, mode), warmup, iters)
            drift[mode] = 100 * (repeat[mode]["median_ms"] / first["median_ms"] - 1)
            print(f"  {mode:>5} batch 1 repeat: median {repeat[mode]['median_ms']:.3f} ms (drift {drift[mode]:+.1f}%)")

        record["configs"][key] = {
            "label": cfg["label"],
            "timm_name": cfg["timm_name"],
            "img_size": cfg["img_size"],
            "params": params,
            "weight_bytes": weight_bytes,
            "token_shape": token_shape,
            "fused_attention_layers": fused,
            "attention_layers": n_attn,
            "gflops_counted": counted_gflops,
            "gflops_analytic": cfg["analytic_gflops"],
            "runs": runs,
            "batch1_repeat": repeat,
            "batch1_drift_pct": drift,
        }
        del model
        torch.cuda.empty_cache()
        time.sleep(2)

    record["nvidia_smi_after"] = nvidia_smi()

    args.out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-")
    path = args.out / f"{slug}{'-quick' if args.quick else ''}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"\nSaved {path}")

    print("\n| Model | Mode | Batch | Measured (median) | p95 | Predicted | % of roofline | Images/s |")
    print("|---|---|---|---|---|---|---|---|")
    for c in record["configs"].values():
        for r in c["runs"]:
            pred = f"{r['pred_ms']:.2f} ms, {r['pred_bound']}" if r["pred_ms"] else "n/a"
            pct = f"{r['pct_of_roofline']:.0f}%" if r["pct_of_roofline"] else "n/a"
            print(f"| {c['label']} | {r['mode']} | {r['batch']} | {r['median_ms']:.2f} ms | {r['p95_ms']:.2f} ms | "
                  f"{pred} | {pct} | {r['images_per_s']:.0f} |")


if __name__ == "__main__":
    main()
