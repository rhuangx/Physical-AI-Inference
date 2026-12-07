"""Kernel-by-kernel timeline of one forward pass, for the "Utilization over time" sections.

capture() takes the same pass two ways:
  1. eager, under torch.profiler with record_shapes: the kernels in launch order, each tied to
     the PyTorch op that launched it, whose input shapes give its FLOPs and bytes
  2. CUDA-graph replay, under torch.profiler: the real start time and duration of every kernel,
     as in the timed runs (eager timings are skewed by launch gaps and lower clocks)
The two kernel lists are matched by name in order, and each kernel gets its op's FLOPs and
bytes (split by duration when one op launches several kernels).

Output, timeline-<case>.json: one row per kernel [start_us, dur_us, type, flops, bytes, name],
plus checks: matched kernels, and summed kernel time vs the timed CUDA-graph median.

FLOPs and bytes come from shapes, so they are estimates:
  - matmuls 2MKN, attention 4 x query elements x key length (the key length is the longest
    axis of K in every pass profiled here), patch-embedding conv 2 x B x C_out x C_in x H x W
  - every other op: no FLOPs, and bytes = its tensor inputs plus one output the size of the
    largest input (in-place ops: inputs only, cat: twice the inputs)

Used by vision_encoders (main() below), language_models/bench.py and
diffusion_flow_matching/bench.py with --timeline.
"""

import argparse
import difflib
import json
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from kernel_profile import category

DTYPE_BYTES = {"c10::BFloat16": 2, "c10::Half": 2, "float": 4, "double": 8, "long int": 8, "int": 4,
               "bool": 1, "unsigned char": 1, "signed char": 1, "short int": 2}
ATTENTION_OPS = ("flash_attention", "efficient_attention", "cudnn_attention", "scaled_dot_product")


def _tensors(dims, types):
    """(numel, bytes per element) for each tensor input. Tensor lists arrive as lists of shapes."""
    out = []
    for d, t in zip(dims, types):
        if not isinstance(d, list):
            continue
        if d and all(isinstance(x, list) for x in d):          # TensorList
            out += [(math.prod(x), DTYPE_BYTES.get(t, 2)) for x in d]
        elif t in DTYPE_BYTES or (d and t not in ("Scalar", "ScalarList", "")):
            out.append((math.prod(d) if d else 1, DTYPE_BYTES.get(t, 2)))
    return out


def op_cost(name, dims, types, concrete=None):
    """Estimated (FLOPs, bytes) of one PyTorch op from its input shapes (and, for convolutions, its stride and
    padding from the trace's concrete inputs, when recorded)."""
    ts = _tensors(dims, types)
    shapes = [d for d in dims if isinstance(d, list) and d and not isinstance(d[0], list)]
    size = ts[0][1] if ts else 2
    inputs = sum(n * s for n, s in ts)
    short = name.split("::")[-1]
    if short in ("mm", "addmm", "bmm", "baddbmm"):
        a, b = (shapes[-2], shapes[-1])
        batch = math.prod(a[:-2]) if len(a) > 2 else 1
        m, k, n = a[-2], a[-1], b[-1]
        return 2 * batch * m * k * n, inputs + batch * m * n * size
    if any(k in short for k in ATTENTION_OPS) and len(shapes) >= 3:
        q, k = shapes[0], shapes[1]
        return 4 * math.prod(q) * max(k[1:]), inputs + math.prod(q) * size
    if "convolution" in short and len(shapes) >= 2:
        # 2 x batch x output pixels x C_out x (C_in per group x kernel). Without a recorded stride and padding,
        # stride = kernel and no padding, as in a patch embedding.
        x, w = shapes[0], shapes[1]
        k = w[2:]
        stride, pad = list(k), [0] * len(k)
        try:
            stride = [int(v) for v in concrete[3].strip("[]").split(",")]
            pad = [int(v) for v in concrete[4].strip("[]").split(",")]
        except (TypeError, IndexError, ValueError):
            pass
        out = [(n + 2 * p - kk) // s + 1 for n, kk, s, p in zip(x[2:], k, stride, pad)]
        return 2 * x[0] * w[0] * math.prod(w[1:]) * math.prod(out), inputs + x[0] * w[0] * math.prod(out) * size
    if short in ("cat", "stack"):
        return 0, 2 * inputs
    if short.endswith("_"):
        return 0, inputs
    return 0, inputs + max((n * s for n, s in ts), default=0)


def _trace(fn, n, record_shapes):
    with tempfile.TemporaryDirectory() as tmp:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=record_shapes) as prof:
            for _ in range(n):
                with record_function("forward"):
                    fn()
                    torch.cuda.synchronize()
        path = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(path))
        return json.loads(path.read_text())["traceEvents"]


def _passes(events):
    """Kernels of each "forward" span, sorted by start time."""
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in events
                   if e.get("cat") == "user_annotation" and e.get("name") == "forward")
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    return [[k for k in kernels if a <= k["ts"] <= b] for a, b in spans]


def capture(eager_fn, graph_fn, case, out_dir, gpu, peaks, warmup=20, replays=5, blocks=False):
    """Write out_dir/timeline-<case>.json and return its checks.

    blocks=True also labels every kernel with the model block it ran in: the innermost profiler range named
    "block:<name>" around the op that launched it in the eager pass (the VLA benches open one per block). The labels
    carry over to the CUDA-graph kernels through the same eager-to-graph matching as the FLOPs."""
    from bench import time_batch  # the vision bench's timer, shared by all three notes

    # Under ncu or nsys (run.sh's ncu and nsys modes): warm up, then NV_PROFILE_STEPS eager steps inside one NVTX
    # range named "step", and no trace. NV_PROFILE_CASE limits this to one case so each gets its own report.
    nv_steps = int(os.environ.get("NV_PROFILE_STEPS", "0"))
    if nv_steps:
        if os.environ.get("NV_PROFILE_CASE") not in (None, "", case):
            return {"case": case, "skipped": True}
        with torch.inference_mode():
            for _ in range(warmup):
                eager_fn()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("step")
            for _ in range(nv_steps):
                eager_fn()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
        return {"case": case, "nvtx_steps": nv_steps}

    with torch.inference_mode():
        for _ in range(warmup):
            eager_fn()
        torch.cuda.synchronize()
        eager_events = _trace(eager_fn, 1, record_shapes=True)
        for _ in range(warmup):
            graph_fn()
        torch.cuda.synchronize()
        graph_events = _trace(graph_fn, replays, record_shapes=False)
    timed = time_batch(graph_fn, warmup, 50)

    ops = {e["args"]["External id"]: e for e in eager_events
           if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    eager = _passes(eager_events)[0]
    # FLOPs and bytes per eager kernel: its op's cost, split by duration among the op's kernels.
    op_time = defaultdict(float)
    for k in eager:
        op_time[k["args"].get("External id")] += k["dur"]
    costs = []
    for k in eager:
        op = ops.get(k["args"].get("External id"))
        if op is None:
            costs.append((None, None))
            continue
        fl, by = op_cost(op["name"], op["args"].get("Input Dims", []), op["args"].get("Input type", []),
                         op["args"].get("Concrete Inputs"))
        share = k["dur"] / op_time[k["args"]["External id"]] if op_time[k["args"]["External id"]] else 1.0
        costs.append((fl * share, by * share))

    eager_blocks = None
    if blocks:
        spans_b = [(e["ts"], e["ts"] + e["dur"], e["name"][len("block:"):]) for e in eager_events
                   if e.get("cat") == "user_annotation" and e.get("name", "").startswith("block:")]

        def block_at(ts):
            inside = [s for s in spans_b if s[0] <= ts <= s[1]]
            return min(inside, key=lambda s: s[1] - s[0])[2] if inside else None
        eager_blocks = []
        for k in eager:
            op = ops.get(k["args"].get("External id"))
            eager_blocks.append(block_at(op["ts"]) if op else None)

    graph_passes = [p for p in _passes(graph_events) if p]
    if not graph_passes:
        raise RuntimeError("The profiler recorded no kernels inside the CUDA-graph replays.")
    spans = [p[-1]["ts"] + p[-1]["dur"] - p[0]["ts"] for p in graph_passes]
    graph = graph_passes[sorted(range(len(spans)), key=spans.__getitem__)[len(spans) // 2]]

    e_names, g_names = [k["name"] for k in eager], [k["name"] for k in graph]
    match = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, e_names, g_names, autojunk=False).get_opcodes():
        if tag == "equal":
            match.update({j1 + t: i1 + t for t in range(i2 - i1)})

    t0 = graph[0]["ts"]
    rows = []
    for j, k in enumerate(graph):
        fl, by = costs[match[j]] if j in match else (None, None)
        name = re.sub(r"^void ", "", k["name"])[:90]
        rows.append([round(k["ts"] - t0, 3), round(k["dur"], 3), category(k["name"]),
                     None if fl is None else round(fl), None if by is None else round(by), name])

    busy = sum(k["dur"] for k in graph)
    span = graph[-1]["ts"] + graph[-1]["dur"] - t0
    checks = {"eager_kernels": len(eager), "graph_kernels": len(graph), "matched": len(match),
              "kernel_sum_ms": busy / 1e3, "span_ms": span / 1e3, "timed_graph_median_ms": timed["median_ms"],
              "kernel_sum_vs_timed_pct": 100 * busy / 1e3 / timed["median_ms"]}
    out = {"case": case, "gpu": gpu, "peaks": {"flops": peaks[0], "bandwidth": peaks[1]}, "checks": checks,
           "columns": ["start_us", "dur_us", "type", "flops", "bytes", "kernel"], "kernels": rows}
    if eager_blocks is not None:
        out["blocks"] = [eager_blocks[match[j]] if j in match else None for j in range(len(graph))]
        checks["kernels_with_block"] = sum(b is not None for b in out["blocks"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"timeline-{case}.json").write_text(json.dumps(out))
    print(f"  timeline {case}: {len(graph)} kernels, {len(match)} matched to eager ({len(eager)}), "
          f"kernel sum {busy / 1e3:.3f} ms, span {span / 1e3:.3f} ms, timed graph {timed['median_ms']:.3f} ms")
    return checks


def main():
    """Vision Encoders: SigLIP 224 at batch 1."""
    from datetime import datetime, timezone

    from bench import CONFIGS, build_model, git_state, gpu_peaks, make_runner, nvidia_smi

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["siglip224"], choices=list(CONFIGS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "This needs a CUDA GPU."
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    _, peaks = gpu_peaks(gpu)
    record = {"gpu": gpu, "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "git": git_state(),
                                  "timestamp": datetime.now(timezone.utc).isoformat()},
              "nvidia_smi_before": nvidia_smi(), "cases": {}}
    print(f"GPU: {gpu}  torch {torch.__version__}")
    for key in args.configs:
        cfg = CONFIGS[key]
        model, *_ = build_model(cfg, False, dev)
        x = torch.randn(1, 3, cfg["img_size"], cfg["img_size"], device=dev, dtype=torch.bfloat16)
        record["cases"][f"{key}-b1"] = capture(make_runner(model, x, "eager"), make_runner(model, x, "graph"),
                                               f"{key}-b1", args.out, gpu, peaks)
        del model
        torch.cuda.empty_cache()
    record["nvidia_smi_after"] = nvidia_smi()
    (args.out / "timeline-summary.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved {args.out / 'timeline-summary.json'}")


if __name__ == "__main__":
    main()
