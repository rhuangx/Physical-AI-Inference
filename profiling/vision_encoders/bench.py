"""Benchmark VLA vision encoders against the roofline estimates in section 2.

Measures batch latency (CUDA events, median and p95) and throughput for
SigLIP So400m/14 at 224 and 384 and DINOv2 ViT-L/14 at 224, in BF16 with
PyTorch eager and fused SDPA attention. Each run is compared with the
roofline prediction max(FLOPs / P, Bytes / B).

Usage:
    python bench.py                 # full sweep
    python bench.py --quick         # smoke test: batch 1, 5 timed runs
    python bench.py --configs siglip224 --pretrained
"""

import argparse
import json
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import timm
import torch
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


def time_batch(model, x, warmup, iters):
    with torch.inference_mode():
        for _ in range(warmup):
            model.forward_features(x)
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model.forward_features(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    times.sort()
    return {
        "median_ms": statistics.median(times),
        "p95_ms": times[min(len(times) - 1, int(round(0.95 * (len(times) - 1))))],
        "min_ms": times[0],
        "iters": iters,
    }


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
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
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
        for batch in batches:
            try:
                x = torch.randn(batch, 3, cfg["img_size"], cfg["img_size"], device=device, dtype=torch.bfloat16)
                t = time_batch(model, x, warmup, iters)
            except torch.cuda.OutOfMemoryError:
                print(f"  batch {batch}: out of memory, stopping sweep")
                torch.cuda.empty_cache()
                break
            t_math, t_mem, bound = predict_ms(batch, cfg["analytic_gflops"], weight_bytes, peaks)
            pred = max(t_math, t_mem) if t_math is not None else None
            run = {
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
            print(f"  batch {batch:>3}: median {t['median_ms']:.3f} ms  p95 {t['p95_ms']:.3f} ms  "
                  f"{run['images_per_s']:.0f} img/s  predicted {pred or 0:.3f} ms ({bound})  roofline {pct}")

        # Re-run batch 1 to check run-to-run drift.
        x1 = torch.randn(1, 3, cfg["img_size"], cfg["img_size"], device=device, dtype=torch.bfloat16)
        repeat = time_batch(model, x1, warmup, iters)
        drift = 100 * (repeat["median_ms"] / runs[0]["median_ms"] - 1) if runs else None
        print(f"  batch 1 repeat: median {repeat['median_ms']:.3f} ms (drift {drift:+.1f}%)")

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

    print("\n| Model | Batch | Measured (median) | p95 | Predicted | % of roofline | Images/s |")
    print("|---|---|---|---|---|---|---|")
    for c in record["configs"].values():
        for r in c["runs"]:
            pred = f"{r['pred_ms']:.2f} ms, {r['pred_bound']}" if r["pred_ms"] else "n/a"
            pct = f"{r['pct_of_roofline']:.0f}%" if r["pct_of_roofline"] else "n/a"
            print(f"| {c['label']} | {r['batch']} | {r['median_ms']:.2f} ms | {r['p95_ms']:.2f} ms | "
                  f"{pred} | {pct} | {r['images_per_s']:.0f} |")


if __name__ == "__main__":
    main()
