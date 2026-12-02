"""Kernel-level profile of the vision encoders, to explain the gap to the roofline.

For each config and batch size, runs eager forward passes under torch.profiler
and reports, per image pass:
  - GPU busy time (sum of kernel durations) vs wall time, so idle gaps from
    CPU launch overhead show up directly
  - time split by kernel type: matmul, attention, norm, elementwise, conv
  - for matmul kernels, how many thread blocks each launches compared with the
    number of SMs (a block count below the SM count leaves SMs idle)
  - the slowest kernels, with grid size and estimated occupancy

The raw Chrome traces are saved next to the summary for inspection in
chrome://tracing or Perfetto.

Usage:
    python kernel_profile.py --out results/vision-encoders/<gpu>/profile
    python kernel_profile.py --configs siglip224 --batches 1
    python kernel_profile.py --resummarize results/vision-encoders/<gpu>/profile
        # rebuild profile-summary.json from the saved traces (no GPU needed)
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

try:  # not needed for --resummarize
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    from bench import CONFIGS, build_model, git_state, host_cpu, nvidia_smi
except ImportError:
    torch, CONFIGS = None, {}

CATEGORIES = [
    ("attention", ("flash", "fmha", "attention", "attn")),
    # Not plain "conv": it would also match converting_copy, PyTorch's dtype-cast kernel.
    ("conv", ("convolve", "implicit_gemm")),
    # nvjet_* are cuBLAS's matmul kernels on Blackwell (e.g. nvjet_sm110_tst_... on Thor).
    ("matmul", ("gemm", "xmma", "cutlass", "matmul", "cublas", "nvjet", "sm80_", "sm86_", "sm89_", "sm90_", "ampere_", "ada_")),
    ("norm", ("layer_norm", "layernorm", "norm")),
]


def category(name):
    low = name.lower()
    for cat, keys in CATEGORIES:
        if any(k in low for k in keys):
            return cat
    return "elementwise"


def blocks(args):
    grid = args.get("grid")
    return math.prod(grid) if isinstance(grid, list) and grid else None


def summarize(trace_path, iters, batch, num_sms):
    events = json.loads(Path(trace_path).read_text())["traceEvents"]
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in events
                   if e.get("cat") == "user_annotation" and e.get("name") == "forward")
    kernels = [e for e in events if e.get("cat") == "kernel"]

    per_iter_busy, per_iter_wall = [], []
    for start, end in spans:
        ks = [k for k in kernels if start <= k["ts"] <= end]
        if ks:
            per_iter_busy.append(sum(k["dur"] for k in ks))
            per_iter_wall.append(end - start)

    by_cat = defaultdict(float)
    by_name = defaultdict(lambda: {"us": 0.0, "count": 0, "blocks": None, "occupancy": None, "category": None})
    mm_time = mm_time_underfilled = 0.0
    mm_blocks = []
    for k in kernels:
        cat = category(k["name"])
        by_cat[cat] += k["dur"]
        entry = by_name[k["name"]]
        entry["us"] += k["dur"]
        entry["count"] += 1
        entry["category"] = cat
        args = k.get("args", {})
        entry["blocks"] = blocks(args)
        entry["occupancy"] = args.get("est. achieved occupancy %")
        if cat == "matmul":
            b = blocks(args)
            mm_time += k["dur"]
            if b is not None:
                mm_blocks.append((b, k["dur"]))
                if b < num_sms:
                    mm_time_underfilled += k["dur"]

    n = max(len(per_iter_busy), 1)
    total = sum(by_cat.values())
    top = sorted(by_name.items(), key=lambda kv: -kv[1]["us"])[:15]
    weighted_blocks = (sum(b * d for b, d in mm_blocks) / sum(d for _, d in mm_blocks)) if mm_blocks else None
    return {
        "batch": batch,
        "iters_profiled": len(per_iter_busy),
        "kernels_per_pass": len(kernels) / n,
        "gpu_busy_ms": statistics.median(per_iter_busy) / 1e3 if per_iter_busy else None,
        "wall_ms": statistics.median(per_iter_wall) / 1e3 if per_iter_wall else None,
        "gpu_busy_pct": 100 * sum(per_iter_busy) / sum(per_iter_wall) if per_iter_wall else None,
        "time_by_category_ms": {c: v / n / 1e3 for c, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
        "share_by_category_pct": {c: 100 * v / total for c, v in sorted(by_cat.items(), key=lambda kv: -kv[1])} if total else {},
        "matmul_weighted_blocks": weighted_blocks,
        "matmul_time_below_sm_count_pct": 100 * mm_time_underfilled / mm_time if mm_time else None,
        "top_kernels": [
            {"name": name[:120], "category": v["category"], "ms_per_pass": v["us"] / n / 1e3,
             "calls_per_pass": v["count"] / n, "blocks": v["blocks"], "occupancy_pct": v["occupancy"]}
            for name, v in top
        ],
    }


def resummarize(folder):
    """Rebuild every run summary from the saved traces, keeping the recorded environment."""
    path = Path(folder) / "profile-summary.json"
    record = json.loads(path.read_text())
    for key, cfg in record["configs"].items():
        for i, old in enumerate(cfg["runs"]):
            trace = Path(folder) / f"trace-{key}-b{old['batch']}.json"
            new = summarize(trace, record["env"]["iters"], old["batch"], record["num_sms"])
            new["nvidia_smi_after_batch"] = old.get("nvidia_smi_after_batch")
            cfg["runs"][i] = new
            share = ", ".join(f"{c} {p:.0f}%" for c, p in new["share_by_category_pct"].items())
            print(f"{cfg['label']}, batch {old['batch']}: GPU busy {new['gpu_busy_ms']:.2f} ms  {share}")
    record["resummarized_with"] = "kernel_profile.py --resummarize (nvjet kernels counted as matmul)"
    path.write_text(json.dumps(record, indent=2))
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--resummarize", type=Path, help="profile folder to re-summarize from its saved traces")
    args = ap.parse_args()
    if args.resummarize:
        return resummarize(args.resummarize)
    assert args.out, "--out is required unless --resummarize is given"

    assert torch.cuda.is_available(), "This profile needs a CUDA GPU."
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    props = torch.cuda.get_device_properties(0)
    args.out.mkdir(parents=True, exist_ok=True)

    record = {
        "gpu": props.name,
        "num_sms": props.multi_processor_count,
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "host_cpu": host_cpu(), "git": git_state(),
                "warmup": args.warmup, "iters": args.iters, "mode": "eager, kernel times from torch.profiler"},
        "nvidia_smi_before": nvidia_smi(),
        "configs": {},
    }
    print(f"GPU: {props.name}  SMs: {props.multi_processor_count}")

    for key in args.configs:
        cfg = CONFIGS[key]
        model, params, fused, n_attn = build_model(cfg, False, device)
        results = []
        for batch in args.batches:
            x = torch.randn(batch, 3, cfg["img_size"], cfg["img_size"], device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                for _ in range(args.warmup):
                    model.forward_features(x)
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for _ in range(args.iters):
                        with record_function("forward"):
                            model.forward_features(x)
                            torch.cuda.synchronize()
            trace = args.out / f"trace-{key}-b{batch}.json"
            prof.export_chrome_trace(str(trace))
            s = summarize(trace, args.iters, batch, props.multi_processor_count)
            s["nvidia_smi_after_batch"] = nvidia_smi()
            results.append(s)
            share = ", ".join(f"{c} {p:.0f}%" for c, p in s["share_by_category_pct"].items())
            print(f"\n{cfg['label']}, batch {batch}: GPU busy {s['gpu_busy_ms']:.2f} ms of {s['wall_ms']:.2f} ms wall "
                  f"({s['gpu_busy_pct']:.0f}%), {s['kernels_per_pass']:.0f} kernels/pass")
            print(f"  time by type: {share}")
            if s["matmul_weighted_blocks"] is not None:
                print(f"  matmul blocks (time-weighted): {s['matmul_weighted_blocks']:.0f} vs {props.multi_processor_count} SMs, "
                      f"{s['matmul_time_below_sm_count_pct']:.0f}% of matmul time in kernels with fewer blocks than SMs")
            for t in s["top_kernels"][:6]:
                print(f"    {t['ms_per_pass']:.3f} ms  x{t['calls_per_pass']:.0f}  {t['category']:<11} blocks {t['blocks']}  "
                      f"occ {t['occupancy_pct']}  {t['name'][:70]}")
        record["configs"][key] = {"label": cfg["label"], "runs": results}
        del model
        torch.cuda.empty_cache()

    record["nvidia_smi_after"] = nvidia_smi()
    path = args.out / "profile-summary.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
