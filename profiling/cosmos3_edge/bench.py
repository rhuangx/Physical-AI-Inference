"""Time Cosmos 3 Edge at batch 1 on Thor or an RTX 4090 in PyTorch, and record every kernel of one call.

Runs the released RoboLab policy server (cosmos_framework/scripts/action_policy_server_robolab.py, pinned by run.sh)
with the released DROID checkpoint (nvidia/Cosmos3-Edge-Policy-DROID), built the way its serve() builds it for
    python -m cosmos_framework.scripts.action_policy_server_robolab --checkpoint-path nvidia/Cosmos3-Edge-Policy-DROID
in one process: importing the module runs init_script(), and RobolabPolicyService(RobolabServerArgs(...)) starts a
one-rank process group, resolves the checkpoint at revision "main", loads it through OmniInference.create with the
server's setup (guardrails off, the UniPC sampler, deterministic cuDNN, no CFG parallelism) and builds the action
transform. The websocket server is left out. Everything else is the released defaults: BF16, 4 sampler steps with a
shift of 5, guidance 3.0 with the empty prompt (two passes per step, 8 per call), the video not decoded, torch.compile
on each transformer block as OmniInference sets it up, and a fresh seed per call from the server's RNG.

One call is RobolabPolicyService.infer(obs), as the server makes it for each message, timed from the observation dict
to the 32 x 8 actions back on the CPU, with a sync before and after. The inputs are what a RoboLab DROID client sends,
with random camera images: a wrist view of 360 x 640 and two exterior views of 180 x 320, which the server puts
together in one frame of 540 x 640, joint and gripper positions of zeros and a fixed instruction.

The released layout moved generate_samples_from_batch from the pipeline (OmniInference.model) to its executor
(MoTPipelineExecutor, OmniInference.executor), and the server still calls it on the pipeline. When the loaded pipeline
has no such method, bench.py gives it the executor's bound method, so the server's call runs the executor's code with
the server's arguments. The released code is not edited.

Each timed call also times its parts with CUDA events. The parts are methods of the loaded pipeline, wrapped at runtime
so the released code calls the wrappers and is itself unchanged. The wrappers sit outside the compiled blocks.
    VAE encode   the pipeline's encode (the Wan2.2 VAE on the camera frame)
    generator    the pipeline's _get_velocity, one per pass, 8 per call
    reasoner     the reasoner tower's share of the passes, estimated as below
    other        the rest: building the sample and the prompt, packing, the sampler's steps, the actions to the CPU
The reasoner tower writes the text keys and values inside the first pass with each prompt (the released code fills its
text cache in that forward, layer by layer, in the same compiled blocks as the generator), so it cannot be timed on its
own without editing them. The first pass with the instruction and the first with the empty prompt are the passes whose
text cache is still empty (InferenceTextKVMemoryState.is_gen_only() is False). The reasoner's time is the excess of
each of those passes over the median of the later passes with the same prompt, and the generator's time is all passes
minus that. Each wrapper also opens a profiler range "block:<part>" so the timeline can label its kernels.

When loading or a call runs out of GPU memory, the JSON records {"oom": true} and the run stops there.

Modes:
    python profiling/cosmos3_edge/bench.py --code DIR --checkpoint REPO [--quick]   # timing
    python profiling/cosmos3_edge/bench.py --code DIR --checkpoint REPO --timeline  # kernel timeline of one call
"""

import argparse
import importlib
import importlib.util
import json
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

PROMPT = "pick up the cup and put it in the bowl"
WRIST, EXTERIOR = (360, 640), (180, 320)
ACTIONS = (32, 8)
PARTS = ("VAE encode", "reasoner", "generator")
WITH_TEXT, GEN_ONLY = "generator pass, text cache empty", "generator pass"


class Parts:
    """CUDA events around each wrapped method, and a profiler range "block:<part>" around each so the timeline can label
    its kernels. A method is wrapped by setting an attribute on its owner, so the released code calls the wrapper. A
    method called inside another wrapped one (the tokenizer's encode inside the pipeline's) is counted in the outer."""

    def __init__(self):
        self.on, self.events, self.depth = False, [], 0

    def wrap(self, owner, attr, name):
        fn = getattr(owner, attr)

        def wrapped(*a, **k):
            if self.depth:
                return fn(*a, **k)
            part = name(k) if callable(name) else name
            self.depth += 1
            try:
                with record_function(f"block:{part}"):
                    if not self.on:
                        return fn(*a, **k)
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    out = fn(*a, **k)
                    end.record()
                    self.events.append((part, start, end))
                    return out
            finally:
                self.depth -= 1
        setattr(owner, attr, wrapped)

    def wrap_all(self, pipeline):
        self.wrap(pipeline, "encode", "VAE encode")
        self.wrap(pipeline.tokenizer_vision_gen, "encode", "VAE encode")
        self.wrap(pipeline, "_get_velocity",                 # always called with keywords, memory=None without text reuse
                  lambda k: GEN_ONLY if k.get("memory") is not None and k["memory"].is_gen_only() else WITH_TEXT)

    def collect(self):
        """[(part, ms)] in call order since the last collect."""
        torch.cuda.synchronize()
        out = [(name, start.elapsed_time(end)) for name, start, end in self.events]
        self.events = []
        return out


def split(events):
    """One call's parts from its wrapped events. Passes alternate instruction, empty prompt (sequential guidance)."""
    vae = [ms for name, ms in events if name == "VAE encode"]
    passes = [(name, ms) for name, ms in events if name in (WITH_TEXT, GEN_ONLY)]
    reasoner = 0.0
    for branch in (0, 1):
        mine = passes[branch::2]
        later = [ms for name, ms in mine if name == GEN_ONLY]
        reasoner += sum(ms - statistics.median(later) for name, ms in mine if name == WITH_TEXT) if later else 0.0
    total = sum(ms for _, ms in passes)
    stages = {"VAE encode": {"calls": len(vae), "ms": sum(vae)},
              "reasoner": {"calls": sum(name == WITH_TEXT for name, _ in passes), "ms": reasoner},
              "generator": {"calls": len(passes), "ms": total - reasoner}}
    per_pass = [{"pass": i + 1, "prompt": "instruction" if i % 2 == 0 else "empty", "text_cache_empty": name == WITH_TEXT,
                 "ms": ms} for i, (name, ms) in enumerate(passes)]
    return stages, per_pass


def is_oom(e):
    for _ in range(10):                         # compile errors wrap the OOM, so follow the chain
        if e is None:
            return False
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            return True
        e = e.__cause__ or e.__context__
    return False


def build(args):
    """serve() of action_policy_server_robolab.py up to the websocket server, with the documented command's flags."""
    sys.path.insert(0, str(args.code))
    import cosmos_framework.scripts.action_policy_server_robolab as server   # runs init_script()
    sargs = server.RobolabServerArgs(checkpoint_path=args.checkpoint, port=8000)
    service = server.RobolabPolicyService(sargs)
    adapted = False
    if not hasattr(service.model, "generate_samples_from_batch"):
        executor = service.pipe.executor
        assert executor is not None and executor.pipeline is service.model, "no executor for this pipeline"
        service.model.generate_samples_from_batch = executor.generate_samples_from_batch
        adapted = True
        print("generate_samples_from_batch: the server's call on the pipeline runs the executor's method")
    return server, sargs, service, adapted


def settings(sargs, service, adapted):
    """The released settings the timed call runs with, read from the loaded objects."""
    from cosmos_framework.model.attention import backends
    from cosmos_framework.model.attention.cudnn import CUDNN_SUPPORTED
    from cosmos_framework.model.attention.flash2 import FLASH2_SUPPORTED
    try:                                       # moved by the framework's December 9 layout sync
        from cosmos_framework.model.attention.support import get_arch_tag
    except ImportError:
        from cosmos_framework.model.attention.utils import get_arch_tag
    cfg, model = service.cfg, service.model
    comp = model.config.compile
    read = (lambda n: comp[n]) if isinstance(comp, dict) else (lambda n: getattr(comp, n))
    out = {"checkpoint_arg": sargs.checkpoint_path, "checkpoint_path": cfg.checkpoint_path, "hf_revision": sargs.hf_revision,
           "domain_name": cfg.domain_name, "decode_video": cfg.decode_video, "seed": cfg.seed,
           "deterministic_seed": cfg.deterministic_seed, "guidance": cfg.guidance,
           "guidance_interval": cfg.guidance_interval, "num_steps": cfg.num_steps, "shift": cfg.shift,
           "conditioning_fps": cfg.conditioning_fps, "resolution": cfg.resolution,
           "action_chunk_size": cfg.action_chunk_size, "action_dim": cfg.action_dim,
           "image_size": [cfg.image_height, cfg.image_width], "action_space": cfg.action_space,
           "use_state": cfg.use_state, "history_length": cfg.history_length,
           "cudnn_deterministic": cfg.cudnn_deterministic, "cudnn_benchmark": cfg.cudnn_benchmark,
           "sampler": model.config.rectified_flow_inference_config.scheduler_type,
           "guardrails": getattr(service.setup_args, "guardrails", None), "cfg_parallel": sargs.cfg_parallel,
           "compile": {n: read(n) for n in ("enabled", "use_cuda_graphs", "compiled_region", "compile_dynamic")},
           "precision": str(model.precision), "joint_attn_implementation": model.config.joint_attn_implementation,
           "arch_tag": get_arch_tag(), "attention_backends": backends.get_backend_list(get_arch_tag()),
           "cudnn_attention_supported": CUDNN_SUPPORTED, "flash2_supported": FLASH2_SUPPORTED,
           "transform": type(service._transform).__name__, "generate_adapter": adapted,
           "chunk_ms": 1e3 * cfg.action_chunk_size / cfg.conditioning_fps, "prompt": PROMPT,
           "wrist": list(WRIST), "exterior": list(EXTERIOR)}
    sample = service._build_sample(make_obs(np.random.default_rng(0)))     # the request as the model gets it, untimed
    out["caption"] = sample["ai_caption"]
    out["video_shape"] = list(sample["video"].shape)
    assert (out["num_steps"], out["guidance"], out["shift"], out["action_chunk_size"], out["action_dim"],
            out["image_size"], out["sampler"], out["decode_video"]) == (4, 3.0, 5.0, 32, 8, [540, 640], "unipc", False), out
    return out


def make_obs(rng):
    """One message as a RoboLab DROID client sends it."""
    return {"observation/wrist_image_left": rng.integers(0, 256, (*WRIST, 3), dtype=np.uint8),
            "observation/exterior_image_1_left": rng.integers(0, 256, (*EXTERIOR, 3), dtype=np.uint8),
            "observation/exterior_image_2_left": rng.integers(0, 256, (*EXTERIOR, 3), dtype=np.uint8),
            "observation/joint_position": np.zeros(7, dtype=np.float32),
            "observation/gripper_position": np.zeros(1, dtype=np.float32),
            "prompt": PROMPT}


class Session:
    """Calls to the service, from a pool of observations made beforehand."""

    def __init__(self, service):
        rng = np.random.default_rng(1)
        self.service, self.pool, self.n = service, [make_obs(rng) for _ in range(8)], 0

    def call(self):
        """One infer(), timed after a sync. Returns its ms."""
        obs = self.pool[self.n % len(self.pool)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.service.infer(obs)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        self.n += 1
        action = out["action"]
        assert action.shape == ACTIONS and np.isfinite(action).all(), (action.shape, action)
        return ms


def stats(times):
    s = sorted(times)
    return {"median_ms": statistics.median(s), "p95_ms": measure.pct(s, 0.95), "min_ms": s[0], "mean_ms": statistics.mean(s),
            "times_ms": [round(v, 3) for v in times]}


def warm_up(sess, n):
    """The first call compiles the blocks for the passes with and without text, the rest settle."""
    times = []
    for i in range(n):
        times.append(sess.call())
        print(f"  warm-up call {i + 1}: {times[-1] / 1e3:.2f} s")
    return times


def timed_run(sess, parts, n, chunk_ms):
    """n calls, each with its parts."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    parts.collect()
    parts.on = True
    calls = []
    with measure.ClockSampler() as sampler:
        for _ in range(n):
            ms = sess.call()                    # the part events are read after each call, outside its timing
            stages, passes = split(parts.collect())
            calls.append({"ms": ms, "stages": stages, "passes": passes})
    parts.on = False
    for c in calls:
        assert c["stages"]["generator"]["calls"] == 8, c["passes"]
    if any(c["stages"]["reasoner"]["calls"] != 2 for c in calls):
        print("WARNING: the text cache was not filled in exactly two passes per call, so the reasoner split is off")
    r = {"case": "call", "iters": n, **stats([c["ms"] for c in calls])}
    r["stages"] = {p: {"calls": calls[0]["stages"][p]["calls"],
                       "median_ms": statistics.median(c["stages"][p]["ms"] for c in calls)} for p in PARTS}
    r["other_ms"] = r["median_ms"] - sum(v["median_ms"] for v in r["stages"].values())
    r["pass_median_ms"] = [statistics.median(c["passes"][i]["ms"] for c in calls) for i in range(8)]
    r["chunk_ms"] = chunk_ms
    r["real_time_ratio"] = r["median_ms"] / chunk_ms
    r["samples"] = sampler.summary()
    pw = r["samples"].get("power_w")
    if pw:
        r["energy_per_call_mj"] = pw["mean"] * r["median_ms"]
    r.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return [r], calls


# ---- timeline ---------------------------------------------------------------------------------------------------------

def label_kernels(events):
    """The kernels of the "forward" span (one call) in start order, and for each kernel the part it was launched in:
    the innermost "block:" range around the CPU call that launched it, found through the kernel's correlation id."""
    (a, b), = [(e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") == "user_annotation" and e.get("name") == "forward"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel" and a <= e["ts"] <= b), key=lambda e: e["ts"])
    blocks = [(e["ts"], e["ts"] + e["dur"], e["name"][len("block:"):]) for e in events
              if e.get("cat") == "user_annotation" and e.get("name", "").startswith("block:") and a <= e["ts"] <= b]
    launch = {e["args"]["correlation"]: e["ts"] for e in events
              if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    labels = []
    for k in kernels:
        t = launch.get(k.get("args", {}).get("correlation"))
        inside = [] if t is None else [s for s in blocks if s[0] <= t <= s[1]]
        labels.append(min(inside, key=lambda s: s[1] - s[0])[2] if inside else None)
    return kernels, labels


def build_timeline(events, case, gpu, peaks, timed_ms):
    """Rows [start_us, dur_us, type, flops, bytes, name] of every kernel of the traced call, as the vision timeline
    writes them, with the part of every kernel. FLOPs and bytes come from the shapes of the PyTorch op that launched the
    kernel, split by duration when one op launches several. Kernels of the compiled blocks that Inductor generated have
    no recorded op shapes, so no FLOPs or bytes."""
    tl = importlib.import_module("timeline")
    ops = {e["args"]["External id"]: e for e in events
           if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    kernels, labels = label_kernels(events)
    src = [k.get("args", {}).get("External id") if k.get("args", {}).get("External id") in ops else None for k in kernels]
    total = defaultdict(float)
    for k, s in zip(kernels, src):
        if s is not None:
            total[s] += k["dur"]
    t0 = kernels[0]["ts"]
    rows, per_block = [], defaultdict(float)
    for k, s, lab in zip(kernels, src, labels):
        fl = by = None
        if s is not None and ops[s]["name"].startswith("aten::"):
            op = ops[s]
            fl, by = tl.op_cost(op["name"], op["args"].get("Input Dims", []), op["args"].get("Input type", []),
                                op["args"].get("Concrete Inputs"))
            share = k["dur"] / total[s] if total[s] else 1.0
            fl, by = (None if fl is None else fl * share), (None if by is None else by * share)
        rows.append([round(k["ts"] - t0, 3), round(k["dur"], 3), tl.category(k["name"]),
                     None if fl is None else round(fl), None if by is None else round(by),
                     re.sub(r"^void ", "", k["name"])[:90]])
        per_block[lab or "other"] += k["dur"] / 1e3
    busy = sum(r[1] for r in rows)
    last = kernels[-1]
    checks = {"kernels": len(rows), "kernels_with_flops": sum(r[3] is not None for r in rows),
              "time_with_flops_pct": 100 * sum(r[1] for r in rows if r[3] is not None) / busy if busy else None,
              "kernel_sum_ms": busy / 1e3, "span_ms": (last["ts"] + last["dur"] - t0) / 1e3, "timed_call_ms": timed_ms,
              "kernel_sum_vs_timed_pct": 100 * busy / 1e3 / timed_ms, "kernels_with_block": sum(b is not None for b in labels),
              "block_kernel_ms": dict(per_block)}
    return {"case": case, "gpu": gpu, "peaks": {"flops": peaks[0], "bandwidth": peaks[1]}, "checks": checks,
            "columns": ["start_us", "dur_us", "type", "flops", "bytes", "kernel"], "kernels": rows, "blocks": labels}


def timeline(sess, out, gpu_name, peaks):
    """One call under the profiler with shapes, in a "forward" range, then one call timed without the profiler for the
    check."""
    tl = importlib.import_module("timeline")
    events = tl._trace(sess.call, 1, record_shapes=True)
    timed = sess.call()
    case = "cosmos3-edge-b1"
    tline = build_timeline(events, case, gpu_name, peaks, timed)
    (out / f"timeline-{case}.json").write_text(json.dumps(tline))
    c = tline["checks"]
    print(f"  timeline {case}: {c['kernels']} kernels, {c['time_with_flops_pct']:.0f}% of kernel time with FLOPs, "
          f"kernel sum {c['kernel_sum_ms']:.0f} ms, span {c['span_ms']:.0f} ms, timed {c['timed_call_ms']:.0f} ms")
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, type=Path, help="NVIDIA/cosmos-framework checkout")
    ap.add_argument("--checkpoint", default="nvidia/Cosmos3-Edge-Policy-DROID", help="the server's --checkpoint-path")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 warm-up calls, 3 timed calls")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one call instead")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.code = args.code.resolve()

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    warmup, iters = (3, 3) if args.quick else (args.warmup, args.iters)
    gpu_name = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-")
    out = (args.out or ROOT / "results" / "cosmos-3-edge" / slug).resolve()
    out.mkdir(parents=True, exist_ok=True)
    key, peaks = ve.gpu_peaks(gpu_name)
    try:
        import transformer_engine
        te = transformer_engine.__version__
    except ImportError:
        te = None
    record = {"gpu": gpu_name, "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense BF16"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "transformer_engine": te,
                      "python": platform.python_version(), "timestamp": datetime.now(timezone.utc).isoformat(),
                      "quick": args.quick, "dtype": "bfloat16", "warmup": warmup, "iters": iters,
                      "host_cpu": ve.host_cpu(), "git": ve.git_state()},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu_name}  torch {torch.__version__}  transformer_engine {te}")
    name = "timeline-summary" if args.timeline else f"{slug}{'-quick' if args.quick else ''}"

    def save():
        record["nvidia_smi_after"] = ve.nvidia_smi()
        (out / f"{name}.json").write_text(json.dumps(record, indent=2))
        print(f"\nSaved {out / (name + '.json')}")

    oom = None
    t0 = time.perf_counter()
    try:
        server, sargs, service, adapted = build(args)
    except Exception as e:
        if not is_oom(e):
            raise
        oom = f"{type(e).__name__}: {str(e)[:400]}"
    if oom:
        print(f"cosmos3-edge: out of memory while loading ({oom})")
        record["load"] = {"oom": True, "error": oom, "allocated_bytes": torch.cuda.memory_allocated()}
        record["timeline" if args.timeline else "runs"] = [{"case": "load", "oom": True, "stage": "load"}]
        save()
        return
    load_s = time.perf_counter() - t0
    s = settings(sargs, service, adapted)
    record["settings"] = s
    pipeline = service.model
    record["model"] = {"params": {"net": sum(p.numel() for p in pipeline.net.parameters()),
                                  "pipeline": sum(p.numel() for p in pipeline.parameters())},
                       "weight_bytes": sum(p.numel() * p.element_size() for p in pipeline.parameters()),
                       "allocated_after_load_bytes": torch.cuda.memory_allocated(), "load_s": load_s}
    print(f"cosmos3-edge: {record['model']['weight_bytes'] / 2**30:.2f} GiB of weights, "
          f"{record['model']['allocated_after_load_bytes'] / 2**30:.2f} GiB allocated after loading in {load_s:.0f} s, "
          f"compile {s['compile']}, attention backends {s['attention_backends']}")

    parts = Parts()
    parts.wrap_all(pipeline)
    sess = Session(service)
    err = None
    try:
        warm = warm_up(sess, warmup)
        record["first_call_s"] = warm[0] / 1e3
        record["warmup_ms"] = warm
        if args.timeline:
            record["timeline"] = timeline(sess, out, gpu_name, peaks)
        else:
            record["runs"], record["calls"] = timed_run(sess, parts, iters, s["chunk_ms"])
    except Exception as e:
        if not is_oom(e):
            raise
        err = f"{type(e).__name__}: {str(e)[:400]}"
    if err:
        print(f"cosmos3-edge: out of memory after {sess.n} calls ({err[:120]})")
        record["timeline" if args.timeline else "runs"] = [{"case": "calls", "oom": True, "after_calls": sess.n,
                                                            "error": err}]
    elif not args.timeline:
        r = record["runs"][0]
        parts_s = "  ".join(f"{n} {v['calls']}x {v['median_ms']:.0f} ms" for n, v in r["stages"].items())
        print(f"  {r['case']}  median {r['median_ms']:.1f} ms  p95 {r['p95_ms']:.1f} ms  ratio {r['real_time_ratio']:.2f}  "
              f"peak {r['peak_allocated_bytes'] / 2**30:.2f} GiB\n      {parts_s}  other {r['other_ms']:.0f} ms\n"
              f"      passes {' '.join(f'{v:.0f}' for v in r['pass_median_ms'])} ms")
    save()


if __name__ == "__main__":
    main()
