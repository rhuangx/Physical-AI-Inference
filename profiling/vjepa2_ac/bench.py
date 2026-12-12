"""Time one V-JEPA 2-AC planning call at batch 1 on Thor or an RTX 4090 in PyTorch, and record every kernel of one call.

Runs the released code (facebookresearch/vjepa2, pinned by run.sh) with the released V-JEPA 2-AC checkpoint
(vjepa2-ac-vitg.pt), loaded the way the released notebook loads it (notebooks/energy_landscape_example.ipynb):
torch.hub.load(..., "vjepa2_ac_vit_giant") for the ViT-g encoder and the action-conditioned predictor, the notebook's
make_transforms for 256 x 256 crops, tokens_per_frame = (256 // 16)^2 = 256, and the planner
notebooks/utils/world_model_wrapper.WorldModel with its own defaults: CEM with 400 samples, a rollout horizon of 2, the
top 10, 10 CEM steps, momentum 0.15 on the mean and the spread, maxnorm 0.05, normalize_reps, device cuda:0. FP32, as
released: nothing casts, and the run checks that TF32 is off for matrix multiplies (PyTorch's default). The hub is
loaded from the pinned local clone (source="local") and the checkpoint from the torch hub cache, so nothing is fetched.
The models stay as torch.hub returns them, as in the notebook (no .eval(): drop path and dropout are 0).

One planning call is what the page's section 2 describes, timed from the camera image to the plan back on the CPU, with
a sync before and after, under torch.no_grad() as in the notebook:
    rep = world_model.encode(image)                              # the ViT-g encoder on the current image
    plan = world_model.infer_next_action(rep, pose, goal_rep)    # 10 CEM rounds of 400 candidates rolled out 2 steps
The inputs are a random 256 x 256 camera image, a zero robot state (7 numbers) and a goal embedding. The goal image is
encoded once per goal, outside the timing. The plan is 2 actions of 7 numbers, the first of which the robot runs.

Each timed call also times its parts with CUDA events, and counts them. The parts are wrapped at runtime, so the released
code calls the wrappers and is itself unchanged:
    ViT-g encoder        world_model.encode: the transform, the encoder and the layer norm, once per call
    predictor step 1     world_model.predictor on 1 action, 400 x 258 tokens, once per CEM round
    predictor step 2     world_model.predictor on 2 actions, 400 x 516 tokens, once per CEM round
    pose update          world_model_wrapper.compute_new_pose, the SciPy rotations on the CPU after each predictor pass
    other                the rest: CEM sampling, the L1 scores, the top 10 and the mean and spread update, the layer
                         norms after each predictor pass
Each wrapper also opens a profiler range "block:<part>" so the timeline can label its kernels.

A call takes minutes on Thor (FP32 on the CUDA cores only), so the counts are small: 1 warm-up call, then 1 timed call
(--quick) or 5. There is no torch.compile and no CUDA graph, so one warm-up call settles the cuBLAS and attention
kernel choices.

When loading or a call runs out of GPU memory, the JSON records {"oom": true} and the run stops there.

Modes (run.sh runs them inside NVIDIA's PyTorch container on Thor, in a venv on a pod):
    python profiling/vjepa2_ac/bench.py --repo DIR --checkpoint FILE [--quick]   # timing
    python profiling/vjepa2_ac/bench.py --repo DIR --checkpoint FILE --timeline  # kernel timeline of one call
"""

import argparse
import importlib
import importlib.util
import json
import os
import platform
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.profiler import record_function

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
_spec = importlib.util.spec_from_file_location("ve_bench", ROOT / "profiling" / "vision_encoders" / "bench.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
import measure  # noqa: E402 (profiling/common is on the path once the vision bench is loaded)

CROP = 256                      # crop_size in the notebook
PARTS = ("ViT-g encoder", "predictor step 1", "predictor step 2", "pose update")
PLAN = (2, 7)                   # rollout x 7 numbers
# The released planner's defaults as the page states them (WorldModel.__init__'s mpc_args)
PAGE_MPC = {"rollout": 2, "samples": 400, "topk": 10, "cem_steps": 10, "momentum_mean": 0.15, "momentum_std": 0.15,
            "maxnorm": 0.05}
# Dense FP32 peak on the CUDA cores (FLOP/s) and DRAM bandwidth (bytes/s), as the page's section 2.2 uses them
FP32_PEAKS = {"RTX 4090": (82.6e12, 1008e9), "Thor": (8e12, 273e9)}


def fp32_peaks(name):
    for key, peaks in FP32_PEAKS.items():
        if key in name:
            return key, peaks
    print(f"WARNING: no FP32 peaks known for {name}. Roofline columns will be empty.")
    return None, (None, None)


class Stages:
    """CUDA events around each part, and a profiler range "block:<part>" around each so the timeline can label its
    kernels. A part is wrapped by setting an attribute on its owner, so the released code calls the wrapper. Counts the
    calls too. `name` is a string or a function of the call's positional arguments."""

    def __init__(self):
        self.on, self.events = False, []

    def wrap(self, owner, attr, name):
        fn = getattr(owner, attr)

        def wrapped(*a, **k):
            part = name(a) if callable(name) else name
            with record_function(f"block:{part}"):
                if not self.on:
                    return fn(*a, **k)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                out = fn(*a, **k)
                end.record()
                self.events.append((part, start, end))
                return out
        setattr(owner, attr, wrapped)

    def wrap_all(self, wm, wmw):
        self.wrap(wm, "encode", "ViT-g encoder")
        # step_predictor calls self.predictor(reps, actions, poses), with one action per step so far
        self.wrap(wm, "predictor", lambda a: f"predictor step {a[1].shape[1]}")
        self.wrap(wmw, "compute_new_pose", "pose update")     # step_predictor looks it up in its module each call

    def collect(self):
        """{part: (calls, ms)} for the calls since the last collect."""
        torch.cuda.synchronize()
        out = {}
        for name, start, end in self.events:
            n, ms = out.get(name, (0, 0.0))
            out[name] = (n + 1, ms + start.elapsed_time(end))
        self.events = []
        return out


def is_oom(e):
    for _ in range(10):
        if e is None:
            return False
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            return True
        e = e.__cause__ or e.__context__
    return False


def build(args):
    """The notebook's loading, then WorldModel with its defaults on the GPU."""
    expected = Path(torch.hub.get_dir()) / "checkpoints" / "vjepa2-ac-vitg.pt"
    assert expected.resolve() == args.checkpoint, (expected, args.checkpoint)
    assert expected.is_file(), f"{expected} is missing: run.sh setup places it"

    def no_download(url, *a, **k):            # the hub's URL at the pinned commit is a local test server
        raise RuntimeError(f"torch.hub tried to download {url}: the checkpoint must come from {expected}")
    torch.hub.download_url_to_file = no_download
    encoder, predictor = torch.hub.load(str(args.repo), "vjepa2_ac_vit_giant", source="local")
    sys.path.insert(0, str(args.repo))
    from app.vjepa_droid.transforms import make_transforms
    wmw = importlib.import_module("notebooks.utils.world_model_wrapper")
    tokens_per_frame = int((CROP // encoder.patch_size) ** 2)
    transform = make_transforms(random_horizontal_flip=False, random_resize_aspect_ratio=(1., 1.),
                                random_resize_scale=(1., 1.), reprob=0., auto_augment=False, motion_shift=False,
                                crop_size=CROP)
    encoder, predictor = encoder.to("cuda:0"), predictor.to("cuda:0")
    wm = wmw.WorldModel(encoder=encoder, predictor=predictor, tokens_per_frame=tokens_per_frame, transform=transform)
    return wmw, wm, encoder, predictor


def settings(wm, encoder, predictor):
    """The released settings the timed call runs with, read from the loaded objects, checked against the page."""
    dtypes = sorted({str(p.dtype) for m in (encoder, predictor) for p in m.parameters()})
    out = {"mpc_args": dict(wm.mpc_args), "normalize_reps": wm.normalize_reps, "tokens_per_frame": wm.tokens_per_frame,
           "device": wm.device, "crop_size": CROP, "dtypes": dtypes,
           "encoder": {"embed_dim": encoder.embed_dim, "depth": len(encoder.blocks), "num_heads": encoder.num_heads,
                       "patch_size": encoder.patch_size, "tubelet_size": encoder.tubelet_size,
                       "use_rope": encoder.use_rope, "training": encoder.training,
                       "params": sum(p.numel() for p in encoder.parameters())},
           "predictor": {"embed_dim": predictor.predictor_embed.out_features, "depth": len(predictor.predictor_blocks),
                         "num_heads": predictor.predictor_blocks[0].attn.num_heads,
                         "is_frame_causal": predictor.is_frame_causal, "use_extrinsics": predictor.use_extrinsics,
                         "training": predictor.training, "params": sum(p.numel() for p in predictor.parameters())},
           "tf32": {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "float32_matmul_precision": torch.get_float32_matmul_precision(),
                    "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
                    "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE")},
           "grad_enabled_in_call": False}
    for k, v in PAGE_MPC.items():
        assert wm.mpc_args[k] == v, (k, wm.mpc_args[k], v)
    e, p = out["encoder"], out["predictor"]
    assert (e["embed_dim"], e["depth"], e["num_heads"]) == (1408, 40, 22), e
    assert (p["embed_dim"], p["depth"], p["num_heads"]) == (1024, 24, 16), p
    assert abs(e["params"] / 1012e6 - 1) < 0.01 and abs(p["params"] / 305e6 - 1) < 0.01, (e["params"], p["params"])
    assert out["tokens_per_frame"] == 256 and out["normalize_reps"] and dtypes == ["torch.float32"], out
    assert not out["tf32"]["matmul_allow_tf32"] and out["tf32"]["float32_matmul_precision"] == "highest", out["tf32"]
    assert out["tf32"]["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] in (None, "", "0"), out["tf32"]
    return out


class Planner:
    """Planning calls: a random camera image from a pool made beforehand, a zero state, one goal embedding."""

    def __init__(self, wm):
        rng = np.random.default_rng(0)
        self.wm = wm
        self.images = [rng.integers(0, 256, (CROP, CROP, 3), dtype=np.uint8) for _ in range(4)]
        self.pose = torch.zeros(1, 1, 7, device=wm.device)
        with torch.no_grad():
            self.goal = wm.encode(rng.integers(0, 256, (CROP, CROP, 3), dtype=np.uint8))   # once per goal
        self.n = 0

    def call(self):
        """One planning call, timed after a sync. Returns its ms."""
        image = self.images[self.n % len(self.images)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            rep = self.wm.encode(image)
            plan = self.wm.infer_next_action(rep, self.pose, self.goal).cpu().numpy()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        self.n += 1
        assert plan.shape == PLAN and np.isfinite(plan).all(), (plan.shape, plan)
        return {"ms": ms, "action": [round(float(v), 5) for v in plan[0]]}


def stats(times):
    s = sorted(times)
    return {"median_ms": statistics.median(s), "p95_ms": measure.pct(s, 0.95), "min_ms": s[0], "mean_ms": statistics.mean(s),
            "times_ms": [round(v, 3) for v in times]}


def timed_run(planner, stages, n):
    """n planning calls, each with its parts."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stages.collect()
    stages.on = True
    calls = []
    with measure.ClockSampler() as sampler:
        for i in range(n):
            c = planner.call()                  # the part events are read after each call, outside its timing
            c["stages"] = {k: {"calls": v[0], "ms": v[1]} for k, v in stages.collect().items()}
            calls.append(c)
            print(f"  timed call {i + 1}: {c['ms'] / 1e3:.1f} s")
    stages.on = False
    r = {"case": "planning-call", "actions_per_call": 1, "iters": n, **stats([c["ms"] for c in calls])}
    r["stages"] = {k: {"calls": calls[0]["stages"].get(k, {"calls": 0})["calls"],
                       "median_ms": statistics.median(c["stages"].get(k, {"ms": 0.0})["ms"] for c in calls)}
                   for k in PARTS}
    for v in r["stages"].values():
        v["per_call_ms"] = v["median_ms"] / v["calls"] if v["calls"] else None
    r["other_ms"] = r["median_ms"] - sum(v["median_ms"] for v in r["stages"].values())
    r["samples"] = sampler.summary()
    pw = r["samples"].get("power_w")
    if pw:
        r["energy_per_call_mj"] = pw["mean"] * r["median_ms"]
    r["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    r["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return [r], calls


# ---- timeline ---------------------------------------------------------------------------------------------------------

def kernels_of(events):
    """The kernels of the "forward" span in start order, and for each kernel the part it was launched in, the innermost
    "block:" range around the CPU call that launched it, found through the kernel's correlation id."""
    (a, b), = sorted((e["ts"], e["ts"] + e["dur"]) for e in events
                     if e.get("cat") == "user_annotation" and e.get("name") == "forward")
    ks = sorted((e for e in events if e.get("cat") == "kernel" and a <= e["ts"] <= b), key=lambda e: e["ts"])
    bs = [(e["ts"], e["ts"] + e["dur"], e["name"][len("block:"):]) for e in events
          if e.get("cat") == "user_annotation" and e.get("name", "").startswith("block:") and a <= e["ts"] <= b]
    launch = {e["args"]["correlation"]: e["ts"] for e in events
              if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    labels = []
    for k in ks:
        t = launch.get(k.get("args", {}).get("correlation"))
        inside = [] if t is None else [s for s in bs if s[0] <= t <= s[1]]
        labels.append(min(inside, key=lambda s: s[1] - s[0])[2] if inside else None)
    return ks, labels


def build_timeline(events, case, gpu, peaks, timed_ms):
    """Rows [start_us, dur_us, type, flops, bytes, name] of every kernel of the traced call, as the vision timeline
    writes them, with the part of every kernel. FLOPs and bytes come from the shapes of the PyTorch op that launched the
    kernel, split by duration when one op launches several kernels."""
    tl = importlib.import_module("timeline")
    ops = {e["args"]["External id"]: e for e in events
           if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    ks, labels = kernels_of(events)
    srcs = [k.get("args", {}).get("External id") if k.get("args", {}).get("External id") in ops else None for k in ks]
    total = defaultdict(float)
    for k, s in zip(ks, srcs):
        if s is not None:
            total[s] += k["dur"]
    cost = {}
    for s in total:
        op = ops[s]
        cost[s] = tl.op_cost(op["name"], op["args"].get("Input Dims", []), op["args"].get("Input type", []),
                             op["args"].get("Concrete Inputs"))
    t0 = ks[0]["ts"]
    rows, per_block = [], defaultdict(float)
    for k, s, lab in zip(ks, srcs, labels):
        fl, by = cost.get(s, (None, None))
        share = k["dur"] / total[s] if s is not None and total[s] else 1.0
        rows.append([round(k["ts"] - t0, 3), round(k["dur"], 3), tl.category(k["name"]),
                     None if fl is None else round(fl * share), None if by is None else round(by * share),
                     re.sub(r"^void ", "", k["name"])[:90]])
        per_block[lab or "other"] += k["dur"] / 1e3
    busy = sum(r[1] for r in rows)
    last = ks[-1]
    checks = {"kernels": len(rows), "kernels_with_flops": sum(r[3] is not None for r in rows),
              "time_with_flops_pct": 100 * sum(r[1] for r in rows if r[3] is not None) / busy if busy else None,
              "kernel_sum_ms": busy / 1e3, "span_ms": (last["ts"] + last["dur"] - t0) / 1e3, "timed_call_ms": timed_ms,
              "kernel_sum_vs_timed_pct": 100 * busy / 1e3 / timed_ms,
              "kernels_with_block": sum(b is not None for b in labels), "block_kernel_ms": dict(per_block)}
    return {"case": case, "gpu": gpu, "peaks": {"flops": peaks[0], "bandwidth": peaks[1]}, "checks": checks,
            "columns": ["start_us", "dur_us", "type", "flops", "bytes", "kernel"], "kernels": rows, "blocks": labels,
            "calls": [{"first_kernel": 0, "start_us": 0.0}]}


def timeline(planner, out, gpu_name, peaks):
    """One planning call under the profiler with shapes, in a "forward" range, then one timed without the profiler for
    the check."""
    tl = importlib.import_module("timeline")
    events = tl._trace(planner.call, 1, record_shapes=True)
    timed = planner.call()["ms"]
    case = "vjepa2-ac-b1"
    tline = build_timeline(events, case, gpu_name, peaks, timed)
    (out / f"timeline-{case}.json").write_text(json.dumps(tline))
    c = tline["checks"]
    print(f"  timeline {case}: {c['kernels']} kernels, {c['time_with_flops_pct']:.0f}% of kernel time with FLOPs, "
          f"kernel sum {c['kernel_sum_ms'] / 1e3:.1f} s, span {c['span_ms'] / 1e3:.1f} s, timed {timed / 1e3:.1f} s")
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, type=Path, help="facebookresearch/vjepa2 checkout at the pinned commit")
    ap.add_argument("--checkpoint", required=True, type=Path, help="the torch hub cache's vjepa2-ac-vitg.pt")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 timed call after the warm-up")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one call instead")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--calls", type=int, default=5)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.repo, args.checkpoint = args.repo.resolve(), args.checkpoint.resolve()

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    assert args.warmup >= 1
    n = 1 if args.quick else args.calls
    gpu_name = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-")
    out = (args.out or ROOT / "results" / "v-jepa-2-ac" / slug).resolve()
    out.mkdir(parents=True, exist_ok=True)
    key, peaks = fp32_peaks(gpu_name)
    torch.manual_seed(0)                        # CEM's samples, for repeatable runs
    record = {"gpu": gpu_name, "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense FP32, CUDA cores"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                      "python": platform.python_version(), "timestamp": datetime.now(timezone.utc).isoformat(),
                      "quick": args.quick, "dtype": "float32", "warmup_calls": args.warmup, "calls": n,
                      "host_cpu": ve.host_cpu(), "git": ve.git_state()},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu_name}  torch {torch.__version__}")
    name = "timeline-summary" if args.timeline else f"{slug}{'-quick' if args.quick else ''}"

    def save():
        record["nvidia_smi_after"] = ve.nvidia_smi()
        (out / f"{name}.json").write_text(json.dumps(record, indent=2))
        print(f"\nSaved {out / (name + '.json')}")

    t0 = time.perf_counter()
    try:
        wmw, wm, encoder, predictor = build(args)
    except Exception as e:
        if not is_oom(e):
            raise
        oom = f"{type(e).__name__}: {str(e)[:400]}"
        print(f"vjepa2-ac: out of memory while loading ({oom})")
        record["load"] = {"oom": True, "error": oom, "allocated_bytes": torch.cuda.memory_allocated()}
        record["timeline" if args.timeline else "runs"] = [{"case": "load", "oom": True, "stage": "load"}]
        save()
        return
    record["settings"] = settings(wm, encoder, predictor)
    record["model"] = {"params": {"encoder": record["settings"]["encoder"]["params"],
                                  "predictor": record["settings"]["predictor"]["params"]},
                       "weight_bytes": sum(p.numel() * p.element_size() for m in (encoder, predictor) for p in m.parameters()),
                       "allocated_after_load_bytes": torch.cuda.memory_allocated(), "load_s": time.perf_counter() - t0}
    print(f"vjepa2-ac: {record['model']['weight_bytes'] / 2**30:.2f} GiB of weights, "
          f"{record['model']['allocated_after_load_bytes'] / 2**30:.2f} GiB allocated after loading in "
          f"{record['model']['load_s']:.0f} s, encoder {record['model']['params']['encoder'] / 1e6:.0f}M, "
          f"predictor {record['model']['params']['predictor'] / 1e6:.0f}M")

    stages = Stages()
    planner = Planner(wm)                       # the goal is encoded here, before the wrappers
    stages.wrap_all(wm, wmw)
    err = None
    try:
        warm = []
        for i in range(args.warmup):
            warm.append(planner.call())
            print(f"  warm-up call {i + 1}: {warm[-1]['ms'] / 1e3:.1f} s")
        record["first_call_s"] = warm[0]["ms"] / 1e3
        record["warmup_calls"] = warm
        if args.timeline:
            record["timeline"] = timeline(planner, out, gpu_name, peaks)
        else:
            record["runs"], record["calls"] = timed_run(planner, stages, n)
    except Exception as e:
        if not is_oom(e):
            raise
        err = f"{type(e).__name__}: {str(e)[:400]}"
    if err:
        print(f"vjepa2-ac: out of memory after {planner.n} calls ({err[:120]})")
        record["timeline" if args.timeline else "runs"] = [{"case": "calls", "oom": True, "after_calls": planner.n,
                                                            "error": err}]
    elif not args.timeline:
        r = record["runs"][0]
        parts_s = "  ".join(f"{k} {v['calls']}x {v['median_ms'] / 1e3:.2f} s" for k, v in r["stages"].items())
        print(f"  {r['case']}  median {r['median_ms'] / 1e3:.1f} s  p95 {r['p95_ms'] / 1e3:.1f} s  "
              f"peak {r['peak_allocated_bytes'] / 2**30:.2f} GiB\n      {parts_s}  other {r['other_ms'] / 1e3:.2f} s")
    save()


if __name__ == "__main__":
    main()
