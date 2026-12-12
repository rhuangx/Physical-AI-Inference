"""Nsight Compute: per-kernel DRAM bytes, SM busy and Tensor Core activity, summed per component.

Each run.sh's `ncu` mode profiles one eager step per model block, filtered by the block's NVTX range, and saves the
raw CSV (ncu --csv --page raw) as ncu-<block>.csv. This module turns those CSVs into ncu-summary.json:

    per block and per op class: kernel time, DRAM bytes read + written, achieved DRAM bandwidth as % of peak,
    achieved FLOP/s as % of peak (FLOPs from the note's section 2, kernel time from ncu), SM busy %
    (sm__cycles_active.avg / sm__cycles_elapsed.avg, weighted by kernel time), and the Tensor Core check of
    profiling/common/op_class.py: matmul kernels should show tensor pipe activity, vector kernels ~0

ncu runs with --cache-control none and --clock-control none, so L2 keeps the state the previous kernel left (as in a
real step) and clocks are not locked to base.

Usage:
    python profiling/common/ncu.py metrics --gpu "NVIDIA GeForce RTX 4090"     # the --metrics argument for this GPU
    python profiling/common/ncu.py summarize --out DIR/ncu-summary.json --peaks FLOPS BYTES_PER_S \\
        --flops vision_encoder=3.39e9 --flops language_model=53.0e9 ... DIR/ncu-*.csv
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import op_class  # noqa: E402

BASE = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
        "sm__cycles_active.avg", "sm__cycles_elapsed.avg"]
# Tensor pipe utilization differs by architecture. Confirm Blackwell's name with `ncu --query-metrics --chip <chip>`.
TENSOR = {"ampere_ada": "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
          "blackwell": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"}
KNOWN_SIMT = ("sgemm", "gemv", "dot_kernel", "reduce_1Block_kernel")   # matmul by class, no Tensor Cores


def arch(gpu):
    return "blackwell" if "Thor" in gpu else "ampere_ada"


def metrics_arg(gpu):
    return ",".join(BASE + [TENSOR[arch(gpu)]])


def _num(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def parse(path):
    """[{name, dur_ns, dram_bytes, sm_active, sm_elapsed, tensor_pct}] from one ncu --csv --page raw file."""
    lines = Path(path).read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('"ID"'))
    rows = list(csv.DictReader(lines[start:]))
    out = []
    for r in rows:
        if not r.get("ID") or not r["ID"].strip().isdigit():
            continue                                           # the units row
        tensor = next((_num(r[k]) for k in TENSOR.values() if k in r), None)
        out.append({"name": r.get("Kernel Name", ""), "dur_ns": _num(r.get("gpu__time_duration.sum")) or 0,
                    "dram_bytes": (_num(r.get("dram__bytes_read.sum")) or 0) + (_num(r.get("dram__bytes_write.sum")) or 0),
                    "sm_active": _num(r.get("sm__cycles_active.avg")), "sm_elapsed": _num(r.get("sm__cycles_elapsed.avg")),
                    "tensor_pct": tensor})
    return out


def _agg(kernels, flops, peaks):
    t = sum(k["dur_ns"] for k in kernels) / 1e9
    by = sum(k["dram_bytes"] for k in kernels)
    busy_w = [(k["sm_active"] / k["sm_elapsed"], k["dur_ns"]) for k in kernels if k["sm_active"] and k["sm_elapsed"]]
    out = {"kernels": len(kernels), "time_ms": t * 1e3, "dram_bytes": by,
           "dram_pct": 100 * by / t / peaks[1] if t else None,
           "sm_busy_pct": 100 * sum(a * w for a, w in busy_w) / sum(w for _, w in busy_w) if busy_w else None}
    if flops is not None and t:
        out["flops"] = flops
        out["flops_pct"] = 100 * flops / t / peaks[0]
    return out


def summarize(files, peaks, flops_by_block):
    """files: {block: csv path}. FLOPs per block come from the note's section 2 (matmul carries them all)."""
    summary, check = {"blocks": {}, "op_classes": {}}, {"matmul_without_tensor": [], "vector_with_tensor": []}
    all_k = []
    for blk, path in files.items():
        ks = parse(path)
        for k in ks:
            k["class"] = op_class.classify(k["name"])
            k["block"] = blk
        all_k += ks
        summary["blocks"][blk] = _agg(ks, flops_by_block.get(blk), peaks)
        summary["blocks"][blk]["by_class"] = {c: _agg([k for k in ks if k["class"] == c],
                                                      flops_by_block.get(blk) if c == "matmul" else 0.0, peaks)
                                              for c in op_class.CLASSES}
    total_flops = sum(v for v in flops_by_block.values() if v)
    summary["step"] = _agg(all_k, total_flops, peaks)
    for c in op_class.CLASSES:
        summary["op_classes"][c] = _agg([k for k in all_k if k["class"] == c], total_flops if c == "matmul" else 0.0, peaks)
    for k in all_k:
        if k["tensor_pct"] is None:
            continue
        if k["class"] == "matmul" and k["tensor_pct"] < 1 and not any(s in k["name"] for s in KNOWN_SIMT):
            check["matmul_without_tensor"].append(k["name"][:120])
        if k["class"] == "vector" and k["tensor_pct"] > 5:
            check["vector_with_tensor"].append(k["name"][:120])
    check = {key: sorted(set(v)) for key, v in check.items()}
    check["ok"] = not check["matmul_without_tensor"] and not check["vector_with_tensor"]
    summary["tensor_core_check"] = check
    return summary


def panels(results, case, flops, gpus):
    """[(GPU label, {op class or "step": {flops_pct, dram_pct, sm_busy_pct}})] for charts.fig_util_panels, from each
    GPU's results/<post>/<gpu>/ncu/ncu-summary-<case>.json. FLOPs come from the note's section 2 and are carried by
    the matmul kernels. GPUs without a summary are left out, so an empty list means no figure yet."""
    out = []
    for slug, label, _ in gpus:
        f = Path(results) / slug / "ncu" / f"ncu-summary-{case}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        peak_flops = s.get("peaks", [None])[0]
        comp = {}
        for key, v in list(s["op_classes"].items()) + [("step", s["step"])]:
            t = v.get("time_ms")
            fl = flops if key in ("matmul", "step") else 0.0
            comp[key] = {"dram_pct": v.get("dram_pct"), "sm_busy_pct": v.get("sm_busy_pct"),
                         "flops_pct": 100 * fl / (t / 1e3) / peak_flops if t and peak_flops else None}
        out.append((label, comp))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("--gpu", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--peaks", nargs=2, type=float, required=True, metavar=("FLOPS", "BYTES_PER_S"))
    s.add_argument("--flops", action="append", default=[], help="block=FLOPs per step, repeatable")
    s.add_argument("csvs", nargs="+")
    args = ap.parse_args()
    if args.cmd == "metrics":
        print(metrics_arg(args.gpu))
        return
    files = {Path(p).stem.removeprefix("ncu-"): p for p in args.csvs}
    flops = {k: float(v) for k, v in (f.split("=") for f in args.flops)}
    out = summarize(files, args.peaks, flops)
    out["peaks"] = list(args.peaks)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"Saved {args.out}: step DRAM {out['step']['dram_bytes'] / 1e9:.2f} GB, "
          f"Tensor Core check {'ok' if out['tensor_core_check']['ok'] else 'FAILED'}")


if __name__ == "__main__":
    main()
