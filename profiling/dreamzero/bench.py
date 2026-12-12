"""Time DreamZero at batch 1 on Thor in PyTorch, and record every kernel of one cycle of calls.

Runs the released inference server (socket_test_optimized_AR.py, pinned by run.sh) with the released DROID checkpoint
(GEAR-Dreams/DreamZero-DROID), built the way its main() builds it with the README's flags and one process
(torchrun --standalone --nproc_per_node=1 ... --enable-dit-cache): ENABLE_DIT_CACHE=true, ATTENTION_BACKEND=TE, a dynamo
recompile limit of 800, init_mesh() (an NCCL process group and a 1-D device mesh of one GPU), a gloo signal group,
GrootSimPolicy for the oxe_droid embodiment and ARDroidRoboarenaPolicy around it. The websocket server is left out and no
video is saved (output_dir=None). Everything else is the released code's defaults: BF16, 16 sampler steps with the
transformer on 8 of them, guidance scale 5 with a negative prompt, seed 1140, torch.compile with reduce-overhead on
umt5-xxl, the CLIP vision tower, the VAE encoder and the sampler's step functions, the transformer eager.

One call is ARDroidRoboarenaPolicy.infer(obs), as the server makes it for each message, timed from the observation dict to
the 24 x 8 actions back on the CPU, with a sync before and after. The inputs are what the released test client
(test_client_AR.py) sends, with random camera images: the first call of the session sends one frame of 180 x 320 per
camera (PolicyServerConfig image_resolution in main()), every later call four frames, plus joint, cartesian and gripper
positions of zeros, a fixed instruction and a fixed session id. After each call the predicted video the wrapper keeps
(video_across_time) is dropped, outside the timing.

The KV cache runs in cycles of 4 calls. The action head starts the cache over when current_start_frame reaches the
transformer's local_attn_size, max_chunk_size x num_frame_per_block + 1 = 4 x 2 + 1 = 9 latent frames
(WANPolicyHead.lazy_joint_video_action and CausalWanModel.__init__ in the released code). Call 1 of a cycle starts over:
CLIP on the newest frame, the VAE on 33 frames built around it, and a cache pass over that frame. Calls 2 to 4 each encode
the 4 newest frames (repeated to 8, plus the first) into latent frames, write 2 of them into the cache and denoise the next
chunk, attending to more keys each time. Every call's position in its cycle is read from current_start_frame after it.

Each timed call also times its parts with CUDA events, and counts them. The parts are methods of the loaded action head,
wrapped at runtime so the released code calls the wrappers and is itself unchanged:
    umt5-xxl             encode_prompt, the instruction and the negative prompt
    VAE encode and CLIP  encode_image (CLIP and the VAE on 33 frames) when the cache starts over, vae.encode (the newest
                         camera frames) on the other calls
    cache update         _run_diffusion_steps with update_kv_cache, 2 passes per call
    denoising            _run_diffusion_steps without, 2 passes per transformer run
    other                the rest: the observation transforms, the broadcast, noise, the sampler steps, unnormalizing
Each wrapper also opens a profiler range "block:<part>" so the timeline can label its kernels.

The weights are 45.8 GB in BF16. When loading or a call runs out of GPU memory, the JSON records {"oom": true} and the run
stops there.

Modes (run.sh launches them under torchrun with one process, as the README launches the server):
    python profiling/dreamzero/bench.py --code DIR --checkpoint DIR [--quick]   # timing
    python profiling/dreamzero/bench.py --code DIR --checkpoint DIR --timeline  # kernel timeline of one cycle
"""

import argparse
import bisect
import importlib
import importlib.util
import json
import logging
import os
import platform
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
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
SESSION = "dreamzero-bench"
H, W = 180, 320                 # PolicyServerConfig(image_resolution=(180, 320)) in main()
CAMERAS = ("observation/exterior_image_0_left", "observation/exterior_image_1_left", "observation/wrist_image_left")
PARTS = ("umt5-xxl", "VAE encode and CLIP", "cache update", "denoising")
ACTIONS = (24, 8)


class Stages:
    """CUDA events around each part, and a profiler range "block:<part>" around each so the timeline can label its
    kernels. A part is wrapped by setting an attribute on its owner, so the released code calls the wrapper. A part
    called inside another (vae.encode inside encode_image) is counted in the outer one. Counts the calls too."""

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

    def wrap_all(self, head):
        self.wrap(head, "encode_prompt", "umt5-xxl")
        self.wrap(head, "encode_image", "VAE encode and CLIP")
        self.wrap(head.vae, "encode", "VAE encode and CLIP")
        self.wrap(head, "_run_diffusion_steps",       # always called with keywords in lazy_joint_video_action
                  lambda k: "cache update" if k["kv_cache_metadata"]["update_kv_cache"] else "denoising")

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
    for _ in range(10):                         # compile errors wrap the OOM, so follow the chain
        if e is None:
            return False
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            return True
        e = e.__cause__ or e.__context__
    return False


TE_COMPAT = {"adapter": False}


def te_compat():
    """The released cudnn_attention.py calls transformer_engine_torch.fused_attn_fwd with the argument list of
    Transformer Engine 2.10 and older (29 arguments). TE 2.11 and newer add three: the output and the FP8 scale formats
    after the layout, and bottom_right_diagonal after window_size. This fills them the way TE's own wrapper does
    (transformer_engine/pytorch/cpp_extensions/fused_attn.py) for the released call, BF16 in the bshd layout, so the same
    cuDNN fused-attention kernel runs on the same inputs. The released code is not edited."""
    import transformer_engine
    import transformer_engine_torch as tex
    ver = tuple(int(x) for x in transformer_engine.__version__.split(".")[:2])
    if ver <= (2, 10):
        return
    from transformer_engine.pytorch.cpp_extensions.fused_attn import QKVFormat, AttnMaskType
    from groot.vla.model.dreamzero.modules import cudnn_attention as ca
    bottom_right = {AttnMaskType["causal_bottom_right"], AttnMaskType["padding_causal_bottom_right"]}
    fwd = tex.fused_attn_fwd

    def fused_attn_fwd(*a):
        if len(a) != 29:                       # not the released 2.10 argument list, pass it through
            return fwd(*a)
        layout = str(a[6]).split(".")[-1]      # NVTE_BSHD_BSHD_BSHD -> the output takes q's format, bshd
        o_format = QKVFormat[layout.removeprefix("NVTE_").split("_")[0].lower()]
        return fwd(*a[:7], o_format, QKVFormat[None], *a[7:11], a[8] in bottom_right, *a[11:])

    class Tex:                                 # the module's tex with fused_attn_fwd adapted, everything else unchanged
        def __getattr__(self, name):
            return fused_attn_fwd if name == "fused_attn_fwd" else getattr(tex, name)

    ca.tex = Tex()
    TE_COMPAT.update(adapter=True, transformer_engine=transformer_engine.__version__)
    print(f"Transformer Engine {transformer_engine.__version__}: the released fused_attn_fwd call is adapted to its "
          "argument list (three added arguments filled as TE's own wrapper does)")


def build(args):
    """main() of socket_test_optimized_AR.py up to the websocket server, with the README's flags."""
    for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"), ("MASTER_ADDR", "127.0.0.1"),
                 ("MASTER_PORT", "29500")):
        os.environ.setdefault(k, v)            # torchrun sets these. Without it, one process of its own
    sys.path.insert(0, str(args.code))
    logging.basicConfig(level=logging.INFO, force=True)
    import socket_test_optimized_AR as server
    te_compat()
    sargs = server.Args(port=5000, enable_dit_cache=True, model_path=str(args.checkpoint))
    os.environ["ENABLE_DIT_CACHE"] = "true" if sargs.enable_dit_cache else "false"
    os.environ["ATTENTION_BACKEND"] = "TE"
    torch._dynamo.config.recompile_limit = 800
    mesh = server.init_mesh()
    signal_group = server.dist.new_group(backend="gloo", timeout=timedelta(seconds=sargs.timeout_seconds))
    # The released loader builds the model in FP32, about 92 GB on Thor's 122 GB of shared memory, then casts it to BF16
    # (eval_bf16), and the cast runs memory out before the FP32 copy is freed. Building it in BF16 from the start skips
    # the FP32 copy. The checkpoint is BF16 and the released cast turns every floating parameter and buffer to BF16
    # anyway, so the model that is timed has the same weights. The default dtype is restored before anything is timed.
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        policy = server.GrootSimPolicy(embodiment_tag=server.EmbodimentTag("oxe_droid"), model_path=sargs.model_path,
                                       device="cuda" if torch.cuda.is_available() else "cpu", device_mesh=mesh)
    finally:
        torch.set_default_dtype(prev)
    wrapper = server.ARDroidRoboarenaPolicy(groot_policy=policy, signal_group=signal_group, output_dir=None)
    return server, sargs, policy, wrapper


def settings(server, sargs, policy, wrapper):
    """The released settings the timed call runs with, read from the loaded objects."""
    from groot.vla.model.dreamzero.modules import wan2_1_attention as attn
    head = policy.trained_model.action_head
    dit = head.model
    backends = sorted({m.backend for m in dit.modules() if isinstance(m, attn.AttentionModule)})
    cycle = (dit.local_attn_size - 1) // head.num_frame_per_block
    out = {"enable_dit_cache": os.environ["ENABLE_DIT_CACHE"], "attention_backend_env": os.environ["ATTENTION_BACKEND"],
           "attention_backends": backends, "transformer_engine_available": attn.TRANSFORMER_ENGINE_AVAILABLE,
           "flash_attn_2_available": attn.FLASH_ATTN_2_AVAILABLE,
           "recompile_limit": torch._dynamo.config.recompile_limit, "world_size": server.dist.get_world_size(),
           "ip_size": head.ip_size, "eval_bf16": bool(policy.eval_bf16), "dtype": str(head.dtype),
           "num_inference_steps": head.num_inference_steps, "dit_step_mask": list(head.dit_step_mask),
           "transformer_runs": sum(head.dit_step_mask), "dynamic_cache_schedule": head.dynamic_cache_schedule,
           "cfg_scale": head.cfg_scale, "sigma_shift": head.sigma_shift, "seed": head.seed,
           "num_frames": head.num_frames, "num_frame_per_block": head.num_frame_per_block,
           "local_attn_size": dit.local_attn_size, "cycle_calls": cycle, "action_horizon": head.action_horizon,
           "tiled": head.tiled, "trt_engine": head.trt_engine is not None, "frames_per_chunk": wrapper.FRAMES_PER_CHUNK,
           "image_resolution": [H, W], "prompt": PROMPT, "port": sargs.port, "model_path": sargs.model_path,
           "te_compat": dict(TE_COMPAT), "built_in": "bfloat16"}
    if out["attention_backends"] != ["TE"]:                 # the released code falls back to FA2 without TE
        print(f"WARNING: attention runs on {out['attention_backends']}, not TE as main() asks")
    assert out["cycle_calls"] == 4 and out["transformer_runs"] == 8 and out["cfg_scale"] == 5.0, out
    return out


def make_obs(rng, frames):
    """One message as test_client_AR.py builds it: (H, W, 3) per camera for one frame, (T, H, W, 3) for more."""
    obs = {}
    for cam in CAMERAS:
        img = rng.integers(0, 256, (frames, H, W, 3), dtype=np.uint8)
        obs[cam] = img[0] if frames == 1 else img
    obs["observation/joint_position"] = np.zeros(7, dtype=np.float32)
    obs["observation/cartesian_position"] = np.zeros(6, dtype=np.float32)
    obs["observation/gripper_position"] = np.zeros(1, dtype=np.float32)
    obs["prompt"] = PROMPT
    obs["session_id"] = SESSION
    return obs


class Session:
    """The calls of one client session: the first sends one frame, the rest four, from a pool made beforehand."""

    def __init__(self, wrapper, head):
        rng = np.random.default_rng(0)
        self.wrapper, self.head = wrapper, head
        self.first, self.later, self.n = make_obs(rng, 1), [make_obs(rng, wrapper.FRAMES_PER_CHUNK) for _ in range(8)], 0

    def call(self):
        """One infer(), timed after a sync. Returns its ms, its position in the cache cycle and the cache's frame
        counter before and after."""
        obs = self.first if self.n == 0 else self.later[self.n % len(self.later)]
        before = self.head.current_start_frame
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        action = self.wrapper.infer(obs)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        self.wrapper.video_across_time.clear()
        self.n += 1
        after = self.head.current_start_frame
        assert action.shape == ACTIONS and np.isfinite(action).all(), (action.shape, action)
        return {"ms": ms, "position": (after - 1) // self.head.num_frame_per_block, "start_frame_before": before,
                "start_frame_after": after}


def stats(times):
    s = sorted(times)
    return {"median_ms": statistics.median(s), "p95_ms": measure.pct(s, 0.95), "min_ms": s[0], "mean_ms": statistics.mean(s),
            "times_ms": [round(v, 3) for v in times]}


def warm_up(sess, cycle, cycles):
    """The session's first call (it compiles), then calls until `cycles` whole cycles are done, so every shape the
    compiled functions see has been compiled. Ends before a call that starts the cache over."""
    calls = []
    for i in range(cycle * cycles):
        c = sess.call()
        c["phase"] = "first" if i == 0 else "warmup"
        calls.append(c)
        print(f"  warm-up call {i + 1}: position {c['position']}, {c['ms'] / 1e3:.1f} s")
    assert calls[0]["position"] == 1 and calls[-1]["position"] == cycle, calls
    return calls


def timed_run(sess, stages, cycle, cycles):
    """Every call of `cycles` cycles, each with its parts, then per position in the cycle and per cycle."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stages.collect()
    stages.on = True
    calls = []
    with measure.ClockSampler() as sampler:
        for _ in range(cycles * cycle):
            c = sess.call()                     # the part events are read after each call, outside its timing
            c["phase"], c["stages"] = "timed", {n: {"calls": v[0], "ms": v[1]} for n, v in stages.collect().items()}
            calls.append(c)
    stages.on = False
    peak = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    runs = []
    for p in range(1, cycle + 1):
        cs = [c for c in calls if c["position"] == p]
        assert len(cs) == cycles, (p, [c["position"] for c in calls])
        r = {"case": f"call-{p}", "position": p, "starts_over": p == 1, "iters": len(cs), **stats([c["ms"] for c in cs])}
        r["stages"] = {n: {"calls": cs[0]["stages"].get(n, {"calls": 0})["calls"],
                           "median_ms": statistics.median(c["stages"].get(n, {"ms": 0.0})["ms"] for c in cs)}
                       for n in PARTS}
        r["other_ms"] = r["median_ms"] - sum(v["median_ms"] for v in r["stages"].values())
        r.update(peak)
        runs.append(r)
    per_cycle = [statistics.mean(c["ms"] for c in calls[i * cycle:(i + 1) * cycle]) for i in range(cycles)]
    r = {"case": "cycle-average", "calls_per_cycle": cycle, "iters": cycles, **stats(per_cycle)}
    r["stages"] = {n: {"median_ms": statistics.median(
        statistics.mean(c["stages"].get(n, {"ms": 0.0})["ms"] for c in calls[i * cycle:(i + 1) * cycle])
        for i in range(cycles))} for n in PARTS}
    r["other_ms"] = r["median_ms"] - sum(v["median_ms"] for v in r["stages"].values())
    r["samples"] = sampler.summary()
    pw = r["samples"].get("power_w")
    if pw:
        r["energy_per_call_mj"] = pw["mean"] * r["median_ms"]
    r.update(peak)
    runs.append(r)
    return runs, calls


# ---- timeline ---------------------------------------------------------------------------------------------------------

def label_attention(head):
    """A profiler range "attention:<FLOPs>:<bytes>" around every attention call of the transformer, with its cost from
    the shapes it gets (4 x query elements x key length, and q, k, v and the output once each): the self-attention
    modules (AttentionModule, on TE) and the cross-attention function (flash_attention, as wan2_1_submodule calls it).
    Their kernels come from TE or flash-attn, not from a PyTorch op whose shapes the trace records. Returns a function
    that removes the ranges."""
    from groot.vla.model.dreamzero.modules import wan2_1_submodule as sub
    from groot.vla.model.dreamzero.modules.wan2_1_attention import AttentionModule
    mods = [m for m in head.model.modules() if isinstance(m, AttentionModule)]

    def labelled(fn):
        def run(q, k, v, *a, **kw):
            fl = 4 * q.numel() * k.shape[1]                     # q, k, v are (batch, sequence, heads, head dim)
            by = (2 * q.numel() + k.numel() + v.numel()) * q.element_size()
            with record_function(f"attention:{fl}:{by}"):
                return fn(q, k, v, *a, **kw)
        return run
    for m in mods:
        m.forward = labelled(m.forward)
    cross = sub.flash_attention
    sub.flash_attention = labelled(cross)

    def remove():
        for m in mods:
            del m.forward
        sub.flash_attention = cross
    return remove


def passes(events):
    """Each "forward" span of a trace (one call): its kernels in start order, and for each kernel the part it was
    launched in, the innermost "block:" range around the CPU call that launched it (a CUDA graph's kernels share its
    launch), found through the kernel's correlation id."""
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
        labels = []
        for k in ks:
            t = launch.get(k.get("args", {}).get("correlation"))
            inside = [] if t is None else [s for s in bs if s[0] <= t <= s[1]]
            labels.append(min(inside, key=lambda s: s[1] - s[0])[2] if inside else None)
        out.append({"kernels": ks, "labels": labels, "launch": [launch.get(k.get("args", {}).get("correlation")) for k in ks]})
    return out


def build_timeline(events, positions, case, gpu, peaks, timed_ms):
    """Rows [start_us, dur_us, type, flops, bytes, name] of every kernel of the traced cycle, as the vision timeline
    writes them, with the part of every kernel. FLOPs and bytes come from the shapes of the PyTorch op that launched the
    kernel, or of the attention call around it, split by duration when one launches several kernels. Kernels replayed
    from a CUDA graph (the compiled umt5-xxl, CLIP, VAE encoder and sampler steps) have no recorded shapes, so no FLOPs
    or bytes."""
    tl = importlib.import_module("timeline")
    ops = {e["args"]["External id"]: e for e in events
           if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    attn = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in events
                  if e.get("cat") == "user_annotation" and e.get("name", "").startswith("attention:"))
    attn_starts = [a[0] for a in attn]
    calls = [p for p in passes(events) if p["kernels"]]
    assert len(calls) == len(positions), (len(calls), positions)

    def source(k, t):
        """("op", External id) for a kernel of a PyTorch op, ("attn", index) for one inside an attention call that no
        PyTorch op launched, else None."""
        op = ops.get(k.get("args", {}).get("External id"))
        if op is not None and op["name"].startswith("aten::"):
            return ("op", op["args"]["External id"])
        i = bisect.bisect_right(attn_starts, t) - 1 if t is not None else -1
        if i >= 0 and attn[i][1] >= t:
            return ("attn", i)
        return None if op is None else ("op", op["args"]["External id"])

    srcs = [[source(k, t) for k, t in zip(p["kernels"], p["launch"])] for p in calls]
    total = defaultdict(float)
    for p, ss in zip(calls, srcs):
        for k, s in zip(p["kernels"], ss):
            if s is not None:
                total[s] += k["dur"]

    def cost(s):
        if s is None:
            return None, None
        if s[0] == "attn":
            _, fl, by = attn[s[1]][2].split(":")
            return float(fl), float(by)
        op = ops[s[1]]
        return tl.op_cost(op["name"], op["args"].get("Input Dims", []), op["args"].get("Input type", []),
                          op["args"].get("Concrete Inputs"))

    t0 = calls[0]["kernels"][0]["ts"]
    rows, blocks, starts = [], [], []
    per_block, per_call = defaultdict(float), []
    for p, ss, pos in zip(calls, srcs, positions):
        starts.append({"position": pos, "first_kernel": len(rows), "start_us": round(p["kernels"][0]["ts"] - t0, 3)})
        for k, s, lab in zip(p["kernels"], ss, p["labels"]):
            fl, by = cost(s)
            share = k["dur"] / total[s] if s is not None and total[s] else 1.0
            name = re.sub(r"^void ", "", k["name"])[:90]
            rows.append([round(k["ts"] - t0, 3), round(k["dur"], 3), tl.category(k["name"]),
                         None if fl is None else round(fl * share), None if by is None else round(by * share), name])
            blocks.append(lab)
            per_block[lab or "other"] += k["dur"] / 1e3
        per_call.append(sum(k["dur"] for k in p["kernels"]) / 1e3)
    busy = sum(r[1] for r in rows)
    last = calls[-1]["kernels"][-1]
    checks = {"kernels": len(rows), "kernels_with_flops": sum(r[3] is not None for r in rows),
              "time_with_flops_pct": 100 * sum(r[1] for r in rows if r[3] is not None) / busy if busy else None,
              "kernel_sum_ms": busy / 1e3, "span_ms": (last["ts"] + last["dur"] - t0) / 1e3,
              "kernel_sum_per_call_ms": per_call, "timed_cycle_ms": timed_ms,
              "kernel_sum_vs_timed_pct": 100 * busy / 1e3 / timed_ms, "kernels_with_block": sum(b is not None for b in blocks),
              "block_kernel_ms": dict(per_block)}
    return {"case": case, "gpu": gpu, "peaks": {"flops": peaks[0], "bandwidth": peaks[1]}, "checks": checks,
            "columns": ["start_us", "dur_us", "type", "flops", "bytes", "kernel"], "kernels": rows, "blocks": blocks,
            "calls": starts}


def timeline(sess, head, out, gpu_name, peaks, cycle):
    """One whole cycle under the profiler with shapes, each call in a "forward" range, then the same cycle timed
    without the profiler for the check."""
    tl = importlib.import_module("timeline")
    positions = []

    def one():
        positions.append(sess.call()["position"])
    remove = label_attention(head)
    try:
        events = tl._trace(one, cycle, record_shapes=True)
    finally:
        remove()
    assert positions == list(range(1, cycle + 1)), positions
    timed = sum(sess.call()["ms"] for _ in range(cycle))
    case = "dreamzero-b1"
    tline = build_timeline(events, positions, case, gpu_name, peaks, timed)
    (out / f"timeline-{case}.json").write_text(json.dumps(tline))
    c = tline["checks"]
    print(f"  timeline {case}: {c['kernels']} kernels over {cycle} calls, {c['time_with_flops_pct']:.0f}% of kernel time "
          f"with FLOPs, kernel sum {c['kernel_sum_ms']:.0f} ms, span {c['span_ms']:.0f} ms, timed {c['timed_cycle_ms']:.0f} ms")
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, type=Path, help="dreamzero0/dreamzero checkout")
    ap.add_argument("--checkpoint", required=True, type=Path, help="GEAR-Dreams/DreamZero-DROID folder")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 timed cycle after the warm-up")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one cycle instead")
    ap.add_argument("--warmup-cycles", type=int, default=2)
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.code, args.checkpoint = args.code.resolve(), args.checkpoint.resolve()

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    assert args.warmup_cycles >= 2, "two whole cycles compile every shape the compiled functions see"
    cycles = 1 if args.quick else args.cycles
    gpu_name = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-")
    out = (args.out or ROOT / "results" / "dreamzero" / slug).resolve()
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
                      "quick": args.quick, "dtype": "bfloat16", "warmup_cycles": args.warmup_cycles, "cycles": cycles,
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
        server, sargs, policy, wrapper = build(args)
    except Exception as e:
        if not is_oom(e):
            raise
        oom = f"{type(e).__name__}: {str(e)[:400]}"
    if oom:
        print(f"dreamzero: out of memory while loading ({oom})")
        record["load"] = {"oom": True, "error": oom, "allocated_bytes": torch.cuda.memory_allocated()}
        record["timeline" if args.timeline else "runs"] = [{"case": "load", "oom": True, "stage": "load"}]
        save()
        return
    head = policy.trained_model.action_head
    s = settings(server, sargs, policy, wrapper)
    cycle = s["cycle_calls"]
    parts = {"transformer": head.model, "text_encoder": head.text_encoder, "image_encoder": head.image_encoder,
             "vae": head.vae}
    record["settings"] = s
    record["model"] = {"params": {n: sum(p.numel() for p in m.parameters()) for n, m in parts.items()},
                       "weight_bytes": sum(p.numel() * p.element_size() for p in policy.trained_model.parameters()),
                       "allocated_after_load_bytes": torch.cuda.memory_allocated(), "load_s": time.perf_counter() - t0}
    print(f"dreamzero: {record['model']['weight_bytes'] / 2**30:.2f} GiB of weights, "
          f"{record['model']['allocated_after_load_bytes'] / 2**30:.2f} GiB allocated after loading in "
          f"{record['model']['load_s']:.0f} s, " + ", ".join(f"{n} {v / 1e9:.3f}B" for n, v in record["model"]["params"].items()))

    stages = Stages()
    stages.wrap_all(head)
    sess = Session(wrapper, head)
    err = None
    try:
        warm = warm_up(sess, cycle, args.warmup_cycles)
        record["first_call_s"] = warm[0]["ms"] / 1e3
        record["warmup_calls"] = warm
        if args.timeline:
            record["timeline"] = timeline(sess, head, out, gpu_name, peaks, cycle)
        else:
            record["runs"], record["calls"] = timed_run(sess, stages, cycle, cycles)
    except Exception as e:
        if not is_oom(e):
            raise
        err = f"{type(e).__name__}: {str(e)[:400]}"
    if err:
        print(f"dreamzero: out of memory after {sess.n} calls ({err[:120]})")
        record["timeline" if args.timeline else "runs"] = [{"case": "calls", "oom": True, "after_calls": sess.n,
                                                            "error": err}]
    elif not args.timeline:
        for r in record["runs"]:
            parts_s = "  ".join(f"{n} {v.get('calls', '')}{'x ' if 'calls' in v else ''}{v['median_ms']:.0f} ms"
                                for n, v in r["stages"].items())
            print(f"  {r['case']:<14} median {r['median_ms']:9.1f} ms  p95 {r['p95_ms']:9.1f} ms  "
                  f"peak {r['peak_allocated_bytes'] / 2**30:.2f} GiB\n      {parts_s}  other {r['other_ms']:.0f} ms")
    save()
    server.dist.destroy_process_group()


if __name__ == "__main__":
    main()
