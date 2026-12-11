"""Time Fast-WAM at batch 1 in PyTorch, and record every kernel of one call in each mode.

Runs the released code (pinned by run.sh) with the released Optional IDM checkpoint trained on LIBERO, loaded and called
the way its LIBERO evaluation does (experiments/libero/eval_libero_single.py with configs/sim_libero.yaml and
task=libero_optional_idm_2cam224_1e-4, as the README runs it): BF16, 10 denoising steps, no guidance (text_cfg_scale 1),
sigma_shift 1.0, seed 42 with the noise drawn on the CPU, no tiling, and torch.compile on (compile_action_infer). T5
encodes the instruction on every call.

Inputs are a random workspace and wrist image of 224 x 224 placed side by side, a LIBERO instruction, and a random robot
state of 8 numbers inside the dataset's range, normalized with the checkpoint's statistics as the evaluation does. One
call of each mode is timed, from these inputs on the GPU to the 32 actions back on the CPU:
    first_frame  infer_action(action_infer_mode="first_frame"): T5, the VAE encode, 1 video pass that fills the KV cache,
                 10 action passes
    idm          infer_action(action_infer_mode="idm"): T5, the VAE encode, 10 video passes over 3 latent frames, 1 cache
                 pass, 10 action passes
    idm_video    infer_joint, what the evaluation calls with visualize_future_video: idm, then the VAE decode of 9 frames
Each mode starts from a fresh compile, as in its own evaluation process (the modes share the names of the compiled
functions but not their options). Every run checks the timed call's actions against the plain released call, and records
their difference from the same call with compile off.

Each timed call also times its parts with CUDA events, and counts them: t5 (encode_prompt), vae_encode, video_denoise (the
video expert's denoising passes, IDM only), video_cache (the video expert's pass that fills the KV cache), action (the
action expert's passes) and vae_decode. The wrappers sit outside the compiled functions, so the compiled code is unchanged.

The weights are 23.1 GiB. When loading or a mode runs out of GPU memory, the JSON records {"oom": true} for it and the
run goes on.

Modes:
    python profiling/fast_wam/bench.py --code DIR --checkpoint FILE --stats FILE --models DIR [--quick]   # timing
    python profiling/fast_wam/bench.py --code DIR --checkpoint FILE --stats FILE --models DIR --timeline   # kernel timelines
"""

import argparse
import difflib
import gc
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
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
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

TASK_CONFIG = "libero_optional_idm_2cam224_1e-4"
SIGMA_SHIFT = 1.0        # README.md:110, the evaluation command for this checkpoint (sim_libero.yaml:33 leaves it null)
INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"   # libero_spatial task 0
MODES = ("first_frame", "idm", "idm_video")
CHUNK = 32
# The compiled functions infer_action creates on its first call (fastwam.py:1100-1114, fastwam_idm.py:477-551), and the
# part each one is. The plain functions behind them, labelled only for the eager pass of the timeline.
COMPILED = {"_denoise_video_compiled": "video_denoise", "_prefill_video_cache_compiled": "video_cache",
            "_denoise_action_with_video_cache_compiled": "action"}
EAGER = ((lambda m: m, "_denoise_video", "video_denoise"), (lambda m: m.mot, "prefill_video_cache_tensor", "video_cache"),
         (lambda m: m, "_denoise_action_with_video_cache", "action"))
FIXED = ((lambda m: m, "encode_prompt", "t5"), (lambda m: m, "_encode_input_image_latents_tensor", "vae_encode"),
         (lambda m: m.vae, "decode", "vae_decode"))


class Stages:
    """CUDA events around each part, and a profiler range "block:<part>" around each so the timeline can label its
    kernels. A part is wrapped by setting an attribute on its owner, so the released code calls the wrapper. Counts the
    calls too."""

    def __init__(self):
        self.on, self.events, self.installed = False, [], []

    def wrap(self, owner, attr, name):
        fn = getattr(owner, attr)

        def wrapped(*a, **k):
            with record_function(f"block:{name}"):
                if not self.on:
                    return fn(*a, **k)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                out = fn(*a, **k)
                end.record()
                self.events.append((name, start, end))
                return out
        setattr(owner, attr, wrapped)
        self.installed.append((owner, attr))

    def unwrap(self, owner, attr):
        """Take the wrapper off. For a method this brings back the class's method. For a compiled function, which was
        an instance attribute, this removes it, so the next call compiles afresh."""
        delattr(owner, attr)
        self.installed = [(o, a) for o, a in self.installed if not (o is owner and a == attr)]

    def wrap_all(self, model):
        for get, attr, name in FIXED:
            self.wrap(get(model), attr, name)
        for attr, name in COMPILED.items():
            if attr in vars(model):
                self.wrap(model, attr, name)

    def unwrap_all(self):
        for owner, attr in list(self.installed):
            self.unwrap(owner, attr)

    def collect(self):
        """{part: (calls, ms)} for the calls since the last collect."""
        torch.cuda.synchronize()
        out = {}
        for name, start, end in self.events:
            n, ms = out.get(name, (0, 0.0))
            out[name] = (n + 1, ms + start.elapsed_time(end))
        self.events = []
        return out


@contextmanager
def eager_labels(model, stages):
    """Label the plain functions the call runs with compile off, for the timeline's eager pass."""
    added = []
    for get, attr, name in EAGER:
        stages.wrap(get(model), attr, name)
        added.append((get(model), attr))
    try:
        yield
    finally:
        for owner, attr in added:
            stages.unwrap(owner, attr)


def fresh_compile(model, stages):
    """Drop the wrappers and the compiled functions, as a new evaluation process would start."""
    stages.on, stages.events = False, []
    stages.unwrap_all()
    for attr in COMPILED:
        if attr in vars(model):
            delattr(model, attr)
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()


def is_oom(e):
    for _ in range(10):                         # compile errors wrap the OOM, so follow the chain
        if e is None:
            return False
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            return True
        e = e.__cause__ or e.__context__
    return False


def load(args):
    """The model, the processor and the config, as eval_libero_single.py:865-891 builds them."""
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.models)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"      # run.sh downloaded the pinned files, nothing is fetched here
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(args.code / "src"))
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from fastwam.utils.pytorch_utils import set_global_seed
    for name, fn in (("eval", eval), ("max", lambda x: max(x)), ("split", lambda s, idx: s.split("/")[int(idx)])):
        if not OmegaConf.has_resolver(name):           # eval_libero_single.py:45-47
            OmegaConf.register_new_resolver(name, fn)
    with initialize_config_dir(config_dir=str(args.code / "configs"), version_base="1.3"):
        cfg = compose(config_name="sim_libero", overrides=[f"task={TASK_CONFIG}", f"ckpt={args.checkpoint}",
                                                           f"EVALUATION.dataset_stats_path={args.stats}",
                                                           f"EVALUATION.sigma_shift={SIGMA_SHIFT}"])
    set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    assert cfg.mixed_precision == "bf16", cfg.mixed_precision
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    model.load_checkpoint(str(args.checkpoint))
    model = model.to("cuda").eval()
    processor = instantiate(cfg.data.train.processor).eval()
    stats = load_dataset_stats_from_json(str(args.stats))
    processor.set_normalizer_from_stats(stats)
    return cfg, model, processor, stats


def settings(cfg):
    """The released evaluation's settings that the call reads, from the composed config."""
    ev, data = cfg.EVALUATION, cfg.data.train
    out = {"num_inference_steps": int(ev.num_inference_steps), "text_cfg_scale": float(ev.text_cfg_scale),
           "negative_prompt": str(ev.negative_prompt), "sigma_shift": float(ev.sigma_shift), "seed": int(cfg.seed),
           "rand_device": str(ev.rand_device), "tiled": bool(ev.tiled), "compile_action_infer": bool(ev.compile_action_infer),
           "replan_steps": int(ev.replan_steps), "action_horizon": int(data.num_frames) - 1,
           "num_video_frames": (int(data.num_frames) - 1) // int(data.action_video_freq_ratio) + 1,
           "video_size": list(data.video_size), "cameras": [m["key"] for m in data.shape_meta.images],
           "camera_shape": list(data.shape_meta.images[0].shape), "concat_multi_camera": str(data.concat_multi_camera),
           "tokenizer_max_len": int(cfg.model.tokenizer_max_len), "mixed_precision": str(cfg.mixed_precision)}
    assert out["num_inference_steps"] == 10 and out["text_cfg_scale"] == 1.0 and out["compile_action_infer"], out
    assert out["action_horizon"] == CHUNK and out["num_video_frames"] == 9 and out["video_size"] == [224, 448], out
    return out


def make_inputs(cfg, processor, stats, s):
    """infer_kwargs as eval_libero_single.py:376-418 builds them, from random cameras and a random state."""
    from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
    rng = np.random.default_rng(0)
    h, w = s["camera_shape"][1:]
    primary = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    wrist = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    rgb = np.concatenate([primary, wrist], axis=1)                                       # horizontal, :217-218
    image = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
    image = image * (2.0 / 255.0) - 1.0                                                  # :236-237
    assert tuple(image.shape) == (1, 3, *s["video_size"]), image.shape

    key = processor.shape_meta["state"][0]["key"]                                        # _normalize_proprio, :167-181
    st = stats.get("state", {}).get(key, {})
    lo, hi = st.get("global_min", st.get("min")), st.get("global_max", st.get("max"))
    dim = int(cfg.data.train.processor.proprio_output_dim)
    if lo is not None and hi is not None and np.asarray(lo).size == dim:
        raw = rng.uniform(np.asarray(lo, dtype=np.float64).reshape(-1), np.asarray(hi, dtype=np.float64).reshape(-1))
    else:
        raw = rng.normal(size=dim)
    batch = {"state": {key: torch.as_tensor(raw, dtype=torch.float32).unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    proprio = processor.normalizer.forward(batch)["state"][key]
    assert tuple(proprio.shape) == (1, dim), proprio.shape

    return {"prompt": DEFAULT_PROMPT.format(task=INSTRUCTION), "input_image": image, "action_horizon": s["action_horizon"],
            "negative_prompt": s["negative_prompt"], "text_cfg_scale": s["text_cfg_scale"],
            "num_inference_steps": s["num_inference_steps"], "proprio": proprio, "sigma_shift": s["sigma_shift"],
            "seed": s["seed"], "rand_device": s["rand_device"], "tiled": s["tiled"],
            "num_video_frames": s["num_video_frames"]}


def call(model, kw, mode, compile=True):
    """One released call, as eval_libero_single.py:426-438 makes it. Returns the normalized actions on the CPU."""
    with torch.no_grad():
        if mode == "idm_video":
            pred = model.infer_joint(**kw, compile_action_infer=compile)
        else:
            pred = model.infer_action(**kw, action_infer_mode=mode, compile_action_infer=compile)
    return pred["action"]


def prepare(model, stages, step):
    """A fresh compile of the mode, its first calls, then the wrappers. Returns the first call's seconds (the compile)
    and the actions of the last plain call."""
    fresh_compile(model, stages)
    t0 = time.perf_counter()
    step()
    first_s = time.perf_counter() - t0
    for _ in range(2):                          # reduce-overhead records its CUDA graphs over the first calls
        step()
    plain = step()
    stages.wrap_all(model)
    return first_s, plain


def check(model, kw, mode, step, plain):
    """The timed call against the plain released call, and against the same call with compile off."""
    mine = step()
    info = {"actions_shape": list(mine.shape), "max_abs_action": float(mine.abs().max()),
            "max_abs_diff_vs_released": float((mine - plain).abs().max())}
    try:
        eager = call(model, kw, mode, compile=False)
        info["max_abs_diff_vs_compile_off"] = float((mine - eager).abs().max())
    except Exception as e:                      # compile off may need more memory than the timed call
        if not is_oom(e):
            raise
        info["compile_off"] = {"oom": True}
    if info.get("compile_off"):
        gc.collect()
        torch.cuda.empty_cache()
    assert tuple(mine.shape) == (CHUNK, 7), mine.shape
    assert info["max_abs_diff_vs_released"] < 1e-3, info
    return mine, info


def timed_run(stages, step, warmup, iters):
    """Wall time of each call after a sync, as the evaluation sees it (the call ends with the actions on the CPU), with
    each part's median time per call and its number of calls."""
    for _ in range(warmup):
        step()
    stages.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stages.on = True
    times, per_call = [], []
    with measure.ClockSampler() as sampler:
        for _ in range(iters):                  # the part events are read after each call, outside its timing
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
            per_call.append(stages.collect())
    stages.on = False
    s = sorted(times)
    names = sorted({n for p in per_call for n in p})
    parts = {n: {"calls": per_call[0].get(n, (0, 0.0))[0], "median_ms": statistics.median(p.get(n, (0, 0.0))[1] for p in per_call)}
             for n in names}
    out = {"median_ms": statistics.median(times), "p95_ms": measure.pct(s, 0.95), "p99_ms": measure.pct(s, 0.99),
           "min_ms": s[0], "iters": iters, "warmup": warmup, "times_ms": [round(v, 3) for v in times],
           "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
           "stages": parts, "other_ms": statistics.median(times) - sum(v["median_ms"] for v in parts.values()),
           "samples": sampler.summary()}
    p = out["samples"].get("power_w")
    if p:
        out["energy_per_call_mj"] = p["mean"] * out["median_ms"]
    return out


# ---- timeline ---------------------------------------------------------------------------------------------------------

def passes(events):
    """Each "forward" span of a trace: its kernels in start order, and for each kernel the part it was launched in and a
    segment key. The part is the innermost "block:" range around the CPU call that launched the kernel (a CUDA graph's
    kernels share its launch), found through the kernel's correlation id. The segment is that range's index in the pass,
    or the gap between ranges, so the eager and compiled passes can be matched one segment at a time."""
    fwd = sorted((e["ts"], e["ts"] + e["dur"]) for e in events
                 if e.get("cat") == "user_annotation" and e.get("name") == "forward")
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    blocks = sorted((e["ts"], e["ts"] + e["dur"], e["name"][len("block:"):]) for e in events
                    if e.get("cat") == "user_annotation" and e.get("name", "").startswith("block:"))
    launch = {e["args"]["correlation"]: e["ts"] for e in events
              if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    out = []
    for a, b in fwd:
        bs = [s for s in blocks if a <= s[0] <= b]
        ks = [k for k in kernels if a <= k["ts"] <= b]
        labels, segs = [], []
        for k in ks:
            t = launch.get(k.get("args", {}).get("correlation"))
            inside = [] if t is None else [(i, s) for i, s in enumerate(bs) if s[0] <= t <= s[1]]
            if inside:
                i, s = min(inside, key=lambda x: x[1][1] - x[1][0])
                labels.append(s[2])
                segs.append(("block", i))
            else:
                labels.append(None)
                segs.append(("gap", None if t is None else sum(1 for s in bs if s[0] <= t)))
        out.append({"kernels": ks, "labels": labels, "segments": segs})
    return out


def build_timeline(eager_events, graph_events, case, gpu, peaks, timed_ms):
    """Rows [start_us, dur_us, type, flops, bytes, name] of the compiled call's kernels, as the vision timeline writes
    them, with FLOPs and bytes from the eager pass's op shapes where a kernel matches one by name, and the part of every
    kernel from its own launch."""
    tl = importlib.import_module("timeline")
    ops = {e["args"]["External id"]: e for e in eager_events
           if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    eager = passes(eager_events)[0]
    op_time = defaultdict(float)
    for k in eager["kernels"]:
        op_time[k["args"].get("External id")] += k["dur"]
    costs = []
    for k in eager["kernels"]:
        op = ops.get(k["args"].get("External id"))
        if op is None:
            costs.append((None, None))
            continue
        fl, by = tl.op_cost(op["name"], op["args"].get("Input Dims", []), op["args"].get("Input type", []),
                            op["args"].get("Concrete Inputs"))
        total = op_time[k["args"]["External id"]]
        share = k["dur"] / total if total else 1.0
        costs.append((fl * share, by * share))

    graph_passes = [p for p in passes(graph_events) if p["kernels"]]
    if not graph_passes:
        raise RuntimeError("The profiler recorded no kernels in the compiled calls.")
    spans = [p["kernels"][-1]["ts"] + p["kernels"][-1]["dur"] - p["kernels"][0]["ts"] for p in graph_passes]
    graph = graph_passes[sorted(range(len(spans)), key=spans.__getitem__)[len(spans) // 2]]

    # Match by kernel name inside each segment: a part's call against the same call, a gap against the same gap.
    e_names, g_names = [k["name"] for k in eager["kernels"]], [k["name"] for k in graph["kernels"]]
    e_seg, g_seg = defaultdict(list), defaultdict(list)
    for i, s in enumerate(eager["segments"]):
        e_seg[s].append(i)
    for j, s in enumerate(graph["segments"]):
        g_seg[s].append(j)
    match = {}
    for s, js in g_seg.items():
        is_ = e_seg.get(s, [])
        sm = difflib.SequenceMatcher(None, [e_names[i] for i in is_], [g_names[j] for j in js], autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                match.update({js[j1 + t]: is_[i1 + t] for t in range(i2 - i1)})

    ks = graph["kernels"]
    t0 = ks[0]["ts"]
    rows, blocks = [], []
    for j, k in enumerate(ks):
        fl, by = costs[match[j]] if j in match else (None, None)
        name = re.sub(r"^void ", "", k["name"])[:90]
        rows.append([round(k["ts"] - t0, 3), round(k["dur"], 3), tl.category(k["name"]),
                     None if fl is None else round(fl), None if by is None else round(by), name])
        lab = graph["labels"][j]
        if lab is None and j in match:
            lab = eager["labels"][match[j]]
        blocks.append(lab)
    busy = sum(k["dur"] for k in ks)
    span = ks[-1]["ts"] + ks[-1]["dur"] - t0
    per_block = defaultdict(float)
    for k, lab in zip(ks, blocks):
        per_block[lab or "other"] += k["dur"] / 1e3
    checks = {"eager_kernels": len(eager["kernels"]), "graph_kernels": len(ks), "matched": len(match),
              "matched_time_pct": 100 * sum(ks[j]["dur"] for j in match) / busy if busy else None,
              "kernel_sum_ms": busy / 1e3, "span_ms": span / 1e3, "timed_graph_median_ms": timed_ms,
              "kernel_sum_vs_timed_pct": 100 * busy / 1e3 / timed_ms, "kernels_with_block": sum(b is not None for b in blocks),
              "block_kernel_ms": dict(per_block)}
    return {"case": case, "gpu": gpu, "peaks": {"flops": peaks[0], "bandwidth": peaks[1]}, "checks": checks,
            "columns": ["start_us", "dur_us", "type", "flops", "bytes", "kernel"], "kernels": rows, "blocks": blocks}


def timeline(model, stages, kw, mode, step, out, gpu_name, peaks, warmup):
    """One compiled call under the profiler (the median of 3), labelled by part, with the costs of an eager call."""
    tl = importlib.import_module("timeline")
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    with eager_labels(model, stages):
        eager_events = tl._trace(partial(call, model, kw, mode, False), 1, record_shapes=True)
    graph_events = tl._trace(step, 3, record_shapes=False)
    times = []
    for _ in range(10):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    case = f"fast-wam-{mode.replace('_', '-')}-b1"
    tline = build_timeline(eager_events, graph_events, case, gpu_name, peaks, statistics.median(times))
    (out / f"timeline-{case}.json").write_text(json.dumps(tline))
    c = tline["checks"]
    print(f"  timeline {case}: {c['graph_kernels']} kernels, {c['matched']} matched to eager ({c['eager_kernels']}, "
          f"{c['matched_time_pct']:.0f}% of kernel time), kernel sum {c['kernel_sum_ms']:.2f} ms, span {c['span_ms']:.2f} ms, "
          f"timed {c['timed_graph_median_ms']:.2f} ms")
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, type=Path, help="yuantianyuan01/FastWAM checkout")
    ap.add_argument("--checkpoint", required=True, type=Path, help="libero_optional_idm_2cam224.pt")
    ap.add_argument("--stats", required=True, type=Path, help="libero_optional_idm_2cam224_dataset_stats.json")
    ap.add_argument("--models", required=True, type=Path, help="folder with the converted umt5-xxl, VAE and tokenizer")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 warmup and 3 timed calls per mode")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one call per mode instead")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.code, args.checkpoint, args.stats, args.models = (p.resolve() for p in (args.code, args.checkpoint, args.stats, args.models))

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    warmup, iters = (1, 3) if args.quick else (args.warmup, args.iters)
    gpu_name = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-")
    out = (args.out or ROOT / "results" / "fast-wam" / slug).resolve()
    out.mkdir(parents=True, exist_ok=True)
    key, peaks = ve.gpu_peaks(gpu_name)
    record = {"gpu": gpu_name, "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense BF16"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "timestamp": datetime.now(timezone.utc).isoformat(), "quick": args.quick, "dtype": "bfloat16",
                      "warmup": warmup, "iters": iters, "host_cpu": ve.host_cpu(), "git": ve.git_state()},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu_name}  torch {torch.__version__}")
    name = "timeline-summary" if args.timeline else f"{slug}{'-quick' if args.quick else ''}"

    def save():
        record["nvidia_smi_after"] = ve.nvidia_smi()
        (out / f"{name}.json").write_text(json.dumps(record, indent=2))
        print(f"\nSaved {out / (name + '.json')}")

    oom = None
    try:
        cfg, model, processor, stats = load(args)
    except Exception as e:
        if not is_oom(e):
            raise
        oom = f"{type(e).__name__}: {str(e)[:400]}"
    if oom:
        print(f"fast-wam: out of memory while loading ({oom})")
        record["load"] = {"oom": True, "error": oom, "allocated_bytes": torch.cuda.memory_allocated()}
        if args.timeline:
            record["timeline"] = {m: {"oom": True, "stage": "load"} for m in MODES}
        else:
            record["runs"] = [{"case": m, "mode": m, "oom": True, "stage": "load"} for m in MODES]
        save()
        return

    s = settings(cfg)
    kw = make_inputs(cfg, processor, stats, s)
    parts = {"video_expert": model.video_expert, "action_expert": model.action_expert, "text_encoder": model.text_encoder,
             "vae": model.vae, "proprio_encoder": model.proprio_encoder}
    record["settings"] = s
    record["model"] = {"params": {n: sum(p.numel() for p in m.parameters()) for n, m in parts.items()},
                       "weight_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                       "allocated_after_load_bytes": torch.cuda.memory_allocated(), "instruction": INSTRUCTION}
    print(f"fast-wam: {record['model']['weight_bytes'] / 2**30:.2f} GiB of weights, "
          f"{record['model']['allocated_after_load_bytes'] / 2**30:.2f} GiB allocated after loading, "
          + ", ".join(f"{n} {v / 1e9:.3f}B" for n, v in record["model"]["params"].items()))

    stages = Stages()
    results, actions = [], {}
    for mode in MODES:
        step = partial(call, model, kw, mode)
        res, err = {"case": mode, "mode": mode, "steps": s["num_inference_steps"]}, None
        try:
            first_s, plain = prepare(model, stages, step)
            res["first_call_s"] = first_s
            mine, res["check"] = check(model, kw, mode, step, plain)
            actions[mode] = mine
            if mode == "idm_video" and "idm" in actions:
                res["check"]["max_abs_diff_vs_idm"] = float((mine - actions["idm"]).abs().max())
            if args.timeline:
                res.update(timeline(model, stages, kw, mode, step, out, gpu_name, peaks, warmup))
            else:
                res.update(timed_run(stages, step, warmup, iters))
        except Exception as e:
            if not is_oom(e):
                raise
            err = f"{type(e).__name__}: {str(e)[:400]}"
        if err:
            res = {"case": mode, "mode": mode, "steps": s["num_inference_steps"], "oom": True, "error": err}
            print(f"  {mode:<12} out of memory ({err[:120]})")
        elif args.timeline:
            pass
        else:
            parts_s = "  ".join(f"{n} {v['calls']}x {v['median_ms']:.2f} ms" for n, v in res["stages"].items())
            print(f"  {mode:<12} median {res['median_ms']:9.2f} ms  p95 {res['p95_ms']:9.2f} ms  "
                  f"peak {res['peak_allocated_bytes'] / 2**30:.2f} GiB  first call {res['first_call_s']:.0f} s  "
                  f"diff vs released {res['check']['max_abs_diff_vs_released']:.1e}, vs compile off "
                  f"{res['check'].get('max_abs_diff_vs_compile_off', float('nan')):.1e}\n      {parts_s}")
        results.append(res)
        fresh_compile(model, stages)
    if args.timeline:
        record["timeline"] = {r["mode"]: r for r in results}
    else:
        record["runs"] = results
    save()


if __name__ == "__main__":
    main()
