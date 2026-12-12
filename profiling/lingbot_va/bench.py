"""Time LingBot-VA at batch 1 on Thor in PyTorch, chunk by chunk, and record every kernel of a first and a later chunk.

Runs the released inference server (wan_va/wan_va_server.py, pinned by run.sh) with the released LIBERO-Long checkpoint
(robbyant/lingbot-va-posttrain-libero-long), built the way its run() builds it with evaluation/libero/launch_server.sh's
flags and one process (torch.distributed.run --nproc_per_node 1 ... --config-name libero --port 29056): init_logger(), an
NCCL process group of one GPU, the libero config (wan_va/configs/va_libero_cfg.py) and VA_Server(config), which loads
the VAE, the umt5-xxl tokenizer and encoder and the transformer with attn_mode="torch", and shards the transformer with
FSDP2 (fully_shard on each block's attention, cross-attention and MLP, each block and the whole model), as it does
whenever a process group exists. The websocket server is left out. The config's weights folder is hard-coded as
"/path/to/pretrained/model" with no flag, so it is set on the loaded config before VA_Server is built, as is
launch_server.sh's --save_root. Everything else is the released config: BF16, enable_offload=False (umt5-xxl and the VAE
on the GPU), 20 video steps and 50 action steps, each with one more pass at zero noise that writes the cache, guidance
scale 5 for the video and 1 for the actions (both run as a batch of 2), a KV cache of attn_window 30, 128 x 128 cameras.

One chunk is what the released LIBERO client (evaluation/libero/client.py) asks of the server between two stretches of
robot motion, each call timed from the message dict to the server's return, with a sync before and after:
    first chunk   infer({"reset": True, "prompt"}): umt5-xxl on the instruction and the empty prompt, a fresh cache
                  infer({"obs", "prompt"}): the VAE on the first image, 21 video passes, 51 action passes, 12 actions run
    later chunk   infer({"obs": frames, "compute_kv_cache": True, "state": actions}): the VAE on the frames the robot
                  saw (12 after the first chunk, 16 after the others), 2 passes that write them and the actions that ran
                  into the cache
                  infer({"obs", "prompt"}): 21 video passes, 51 action passes, 16 actions
The inputs are random camera images of 128 x 128 for the two LIBERO cameras, a fixed LIBERO-Long instruction, and as the
state the actions the server returned for the chunk before, as the client sends them. The server's own per-chunk saves
(save_async of the latents, the actions and the frames) stay in the timed path, as released.

The cache holds attn_window // 2 = 15 chunks of 128 video and 16 action tokens, 2,160 tokens. Each later chunk adds 144,
and from the 16th chunk on it is full before the chunk's denoising starts, so every chunk from there costs the same. Each
episode runs a fixed number of chunks from a reset, and every chunk records how many tokens the cache holds before its
denoising. "later-chunk" pools the chunks with a full cache, "chunk-<n>" is each position in the episode.

Each timed chunk also times its parts with CUDA events, and counts them. The parts are methods of the loaded server,
wrapped at runtime so the released code calls the wrappers and is itself unchanged:
    umt5-xxl      encode_prompt, the instruction and the empty prompt
    VAE encode    streaming_vae.encode_chunk
    cache update  transformer calls with update_cache=2, 2 per later chunk
    video         transformer calls with action_mode=False otherwise, 21 per chunk
    actions       transformer calls with action_mode=True otherwise, 51 per chunk
    other         the rest: the cache bookkeeping, the frames' resize on the CPU, noise, the scheduler steps, the saves
Each wrapper also opens a profiler range "block:<part>" so the timeline can label its kernels.

The weights are 23 GB in BF16. When loading or a chunk runs out of GPU memory, the JSON records {"oom": true} and the run
stops there.

Modes (run.sh launches them under torch.distributed.run with one process, as launch_server.sh launches the server):
    python profiling/lingbot_va/bench.py --code DIR --checkpoint DIR --save-root DIR [--quick]   # timing
    python profiling/lingbot_va/bench.py --code DIR --checkpoint DIR --save-root DIR --timeline  # kernel timelines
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
import types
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

CONFIG, PORT = "libero", 29056               # launch_server.sh: --config-name libero --port 29056
PROMPT = "put both the alphabet soup and the tomato sauce in the basket"   # LIBERO-Long (libero_10) task 0
PARTS = ("umt5-xxl", "VAE encode", "cache update", "video", "actions")
ACTIONS = (7, 4, 4)                          # the 7 used channels x 4 latent frames x 4 actions per frame
FLASH = {}


def flash_attn_or_stub():
    """model.py imports flash_attn_func at module level, from flash_attn_interface or else flash_attn, and calls it only
    with attn_mode="flashattn". The released server builds the transformer with attn_mode="torch" (scaled_dot_product_
    attention), so when the container has neither module, a stub module flash_attn stands in for the import and raises if
    it is ever called. Records which one the import found."""
    for name in ("flash_attn_interface", "flash_attn"):
        try:
            mod = importlib.import_module(name)
            FLASH.update(module=name, version=getattr(mod, "__version__", None))
            return
        except Exception as e:
            FLASH.setdefault("import_errors", {})[name] = f"{type(e).__name__}: {str(e)[:200]}"
    stub = types.ModuleType("flash_attn")

    def flash_attn_func(*a, **k):
        raise RuntimeError("flash-attn is not installed. The released LIBERO server runs attn_mode='torch'.")
    stub.flash_attn_func = flash_attn_func
    sys.modules["flash_attn"] = stub
    FLASH["module"] = "stub"
    print("flash-attn is not in the container: a stub stands in for model.py's import (attn_mode='torch' never calls it)")


class Stages:
    """CUDA events around each part, and a profiler range "block:<part>" around each so the timeline can label its
    kernels. A part is wrapped by setting an attribute on its owner, so the released code calls the wrapper. A part
    called inside another is counted in the outer one. Counts the calls too."""

    def __init__(self):
        self.on, self.events, self.depth = False, [], 0

    def timed(self, fn, name):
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
        return wrapped

    def wrap(self, owner, attr, name):
        setattr(owner, attr, self.timed(getattr(owner, attr), name))

    def wrap_all(self, model):
        self.wrap(model, "encode_prompt", "umt5-xxl")
        self.wrap(model.streaming_vae, "encode_chunk", "VAE encode")
        tr = model.transformer                   # always called with keywords in wan_va_server.py
        model.transformer = Proxy(tr, self.timed(
            tr, lambda k: "cache update" if k["update_cache"] == 2 else "actions" if k["action_mode"] else "video"))

    def collect(self):
        """{part: (calls, ms)} for the calls since the last collect."""
        torch.cuda.synchronize()
        out = {}
        for name, start, end in self.events:
            n, ms = out.get(name, (0, 0.0))
            out[name] = (n + 1, ms + start.elapsed_time(end))
        self.events = []
        return out


class Proxy:
    """Stands in for the loaded transformer on the server: a call goes through the timing wrapper (and then the module's
    own __call__ with its FSDP hooks), anything else (the cache methods, the blocks) to the module itself."""

    def __init__(self, module, call):
        self.__dict__.update(module=module, call=call)

    def __call__(self, *a, **k):
        return self.call(*a, **k)

    def __getattr__(self, name):
        return getattr(self.module, name)


def is_oom(e):
    for _ in range(10):
        if e is None:
            return False
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower():
            return True
        e = e.__cause__ or e.__context__
    return False


TORCHAO_HIDDEN = {"hidden": False}


def hide_torchao():
    """diffusers 0.36 imports its torchao quantizer whenever a torchao is installed, and that quantizer imports
    torchao.dtypes.floatx.float8_layout, which the container's newer torchao no longer has. LingBot-VA never quantizes,
    so diffusers is told torchao is not there: only its optional torchao quantization is switched off, nothing that runs."""
    if importlib.util.find_spec("torchao") is None or importlib.util.find_spec("torchao.dtypes.floatx.float8_layout"):
        return
    import diffusers.utils.import_utils as iu
    iu._torchao_available = False
    TORCHAO_HIDDEN["hidden"] = True
    print("diffusers' optional torchao quantizer switched off: the container's torchao lacks the module it imports")


def build(args):
    """run() of wan_va_server.py with launch_server.sh's flags, up to the websocket server."""
    for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"), ("MASTER_ADDR", "127.0.0.1"),
                 ("MASTER_PORT", "29061")):
        os.environ.setdefault(k, v)            # torch.distributed.run sets these. Without it, one process of its own
    sys.path.insert(0, str(args.code / "wan_va"))   # `python wan_va/wan_va_server.py` puts the script's folder first
    flash_attn_or_stub()
    hide_torchao()
    import wan_va_server as server
    server.init_logger()
    config = server.VA_CONFIGS[CONFIG]
    config.wan22_pretrained_model_name_or_path = str(args.checkpoint)   # the released value is /path/to/pretrained/model
    config.save_root = str(args.save_root)
    rank, local_rank = int(os.getenv("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    server.init_distributed(world_size, local_rank, rank)
    config.rank, config.local_rank, config.world_size = rank, local_rank, world_size
    model = server.VA_Server(config)
    return server, config, model


def settings(server, config, model):
    """The released settings the timed chunks run with, read from the loaded objects after a reset."""
    import modules.model as mm                 # the module the server imported the transformer from
    from torch.distributed.fsdp import FSDPModule
    tr = model.transformer.module if isinstance(model.transformer, Proxy) else model.transformer
    attn = [m for b in tr.blocks for m in (b.attn1, b.attn2)]
    cache = tr.blocks[0].attn1.attn_caches[model.cache_name]
    te_param = next(model.text_encoder.parameters())
    vae_param = next(model.vae.parameters())
    out = {"config_name": CONFIG, "port": PORT, "infer_mode": config.get("infer_mode"),
           "model_path": config.wan22_pretrained_model_name_or_path, "save_root": config.save_root,
           "param_dtype": str(config.param_dtype), "enable_offload": bool(model.enable_offload),
           "num_inference_steps": config.num_inference_steps, "action_num_inference_steps": config.action_num_inference_steps,
           "video_exec_step": config.video_exec_step, "guidance_scale": config.guidance_scale,
           "action_guidance_scale": config.action_guidance_scale, "use_cfg": bool(model.use_cfg),
           "snr_shift": config.snr_shift, "action_snr_shift": config.action_snr_shift, "attn_window": config.attn_window,
           "frame_chunk_size": config.frame_chunk_size, "height": config.height, "width": config.width,
           "action_dim": config.action_dim, "action_per_frame": config.action_per_frame,
           "used_action_channel_ids": list(config.used_action_channel_ids), "obs_cam_keys": list(config.obs_cam_keys),
           "env_type": config.env_type, "patch_size": list(config.patch_size),
           "latent_hw": [model.latent_height, model.latent_width],
           "attn_mode_config": tr.config.get("attn_mode"), "attn_ops": sorted({getattr(m.attn_op, "__name__", type(m.attn_op).__name__) for m in attn}),
           "fsdp": isinstance(tr, FSDPModule), "world_size": torch.distributed.get_world_size(),
           "transformer_param_dtypes": sorted({str(p.dtype) for p in tr.parameters()}),
           "text_encoder": {"dtype": str(te_param.dtype), "device": str(te_param.device)},
           "vae": {"dtype": str(vae_param.dtype), "device": str(vae_param.device)},
           "cache_shape": list(cache["k"].shape), "cache_tokens": cache["mask"].numel(),
           "flash_attn": dict(FLASH), "torchao_hidden_from_diffusers": TORCHAO_HIDDEN["hidden"], "prompt": PROMPT,
           "sdpa_backends_enabled": {"flash": torch.backends.cuda.flash_sdp_enabled(),
                                     "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                                     "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
                                     "math": torch.backends.cuda.math_sdp_enabled()}}
    assert all(m.attn_op is mm.custom_sdpa for m in attn), out["attn_ops"]
    assert (out["num_inference_steps"], out["action_num_inference_steps"], out["video_exec_step"]) == (20, 50, -1), out
    assert (out["guidance_scale"], out["action_guidance_scale"], out["use_cfg"]) == (5, 1, True), out
    assert out["param_dtype"] == "torch.bfloat16" and not out["enable_offload"], out
    assert out["text_encoder"]["device"].startswith("cuda") and out["vae"]["device"].startswith("cuda"), out
    assert out["cache_tokens"] == 2160 and out["cache_shape"][0] == 2, out
    return out


def frame(rng, cams):
    """One camera reading as the client's _extract_obs gives it: uint8 (128, 128, 3) per camera."""
    return {k: rng.integers(0, 256, (128, 128, 3), dtype=np.uint8) for k in cams}


class Episode:
    """The chunks of one LIBERO episode, as the released client asks for them, from a pool of frames made beforehand."""

    def __init__(self, model, cams, rng):
        self.model = model
        self.frames = [frame(rng, cams) for _ in range(32)]
        self.k, self.action = 0, None

    def call(self, name, obs):
        """One server call, timed after a sync. Returns its result and its ms."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with record_function(f"call:{name}"):
            ret = self.model.infer(obs)
        torch.cuda.synchronize()
        return ret, (time.perf_counter() - t0) * 1e3

    def cache_tokens(self):
        return int(self.model.transformer.blocks[0].attn1.attn_caches[self.model.cache_name]["mask"].sum())

    def chunk(self):
        """The calls of the next chunk, each timed. A later chunk first writes the frames the robot saw during the chunk
        before (one per action, the first chunk's first latent frame being the fixed first image) into the cache."""
        c = {"position": self.k + 1}
        if self.k == 0:
            _, c["reset_ms"] = self.call("reset", {"reset": True, "prompt": PROMPT})
        else:
            n = 12 if self.k == 1 else 16
            obs = [self.frames[(16 * self.k + i) % len(self.frames)] for i in range(n)]
            _, c["kv_cache_ms"] = self.call("kv_cache", {"obs": obs, "compute_kv_cache": True, "imagine": False,
                                                         "state": self.action})
        c["cache_tokens_before_infer"] = self.cache_tokens()
        ret, c["infer_ms"] = self.call("infer", {"obs": self.frames[0], "prompt": PROMPT})
        self.action = ret["action"]
        assert self.action.shape == ACTIONS and np.isfinite(self.action).all(), (self.action.shape, self.action)
        c["ms"] = c.get("reset_ms", 0.0) + c.get("kv_cache_ms", 0.0) + c["infer_ms"]
        c["frame_st_id_after"] = int(self.model.frame_st_id)
        self.k += 1
        return c


def stats(times):
    s = sorted(times)
    return {"median_ms": statistics.median(s), "p95_ms": measure.pct(s, 0.95), "min_ms": s[0], "mean_ms": statistics.mean(s),
            "times_ms": [round(v, 3) for v in times]}


def warm_up(model, cams, rng, chunks):
    """An episode of `chunks` chunks: the first loads every kernel and the FSDP state, the rest the cache update."""
    ep, out = Episode(model, cams, rng), []
    for _ in range(chunks):
        c = ep.chunk()
        c["phase"] = "warmup"
        out.append(c)
        print(f"  warm-up chunk {c['position']}: {c['ms'] / 1e3:.1f} s")
    return out


def summary(case, cs, peak, **extra):
    r = {"case": case, **extra, "iters": len(cs), **stats([c["ms"] for c in cs])}
    for key in ("reset_ms", "kv_cache_ms", "infer_ms"):
        v = [c[key] for c in cs if key in c]
        if v:
            r[key[:-3] + "_median_ms"] = statistics.median(v)
    r["stages"] = {n: {"calls": cs[0]["stages"].get(n, {"calls": 0})["calls"],
                       "median_ms": statistics.median(c["stages"].get(n, {"ms": 0.0})["ms"] for c in cs)}
                   for n in PARTS}
    r["other_ms"] = r["median_ms"] - sum(v["median_ms"] for v in r["stages"].values())
    r["cache_tokens_before_infer"] = sorted({c["cache_tokens_before_infer"] for c in cs})
    r.update(peak)
    return r


def timed_run(model, stages, cams, rng, s, episodes, chunks):
    """Every chunk of `episodes` episodes of `chunks` chunks, each with its parts, then the first chunk, the later chunks
    with a full cache, and each position in the episode."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stages.collect()
    stages.on = True
    calls = []
    with measure.ClockSampler() as sampler:
        for e in range(episodes):
            ep = Episode(model, cams, rng)
            for _ in range(chunks):
                c = ep.chunk()                  # the part events are read after each chunk, outside its timing
                c["phase"], c["episode"] = "timed", e
                c["stages"] = {n: {"calls": v[0], "ms": v[1]} for n, v in stages.collect().items()}
                calls.append(c)
                print(f"  episode {e + 1} chunk {c['position']}: {c['ms'] / 1e3:.2f} s, cache {c['cache_tokens_before_infer']}")
    stages.on = False
    peak = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    video, act = s["num_inference_steps"] + 1, s["action_num_inference_steps"] + 1
    for c in calls:                             # the passes the page counts, in every chunk
        n = {k: v["calls"] for k, v in c["stages"].items()}
        want = ({"umt5-xxl": 1, "VAE encode": 1, "video": video, "actions": act} if c["position"] == 1 else
                {"VAE encode": 1, "cache update": 2, "video": video, "actions": act})
        assert n == want, (c["position"], n, want)
    first = [c for c in calls if c["position"] == 1]
    steady = [c for c in calls if c["position"] > 1 and c["cache_tokens_before_infer"] == s["cache_tokens"]]
    assert steady, "no chunk reached a full cache: run more chunks per episode"
    runs = [summary("first-chunk", first, peak, position=1)]
    r = summary("later-chunk", steady, peak, positions=sorted({c["position"] for c in steady}), cache_full=True)
    r["samples"] = sampler.summary()
    pw = r["samples"].get("power_w")
    if pw:
        r["energy_per_chunk_mj"] = pw["mean"] * r["median_ms"]
    runs.append(r)
    for p in range(2, chunks + 1):
        runs.append(summary(f"chunk-{p}", [c for c in calls if c["position"] == p], peak, position=p))
    return runs, calls


# ---- timeline ---------------------------------------------------------------------------------------------------------

def build_timeline(events, case, gpu, peaks, timed_ms):
    """Rows [start_us, dur_us, type, flops, bytes, name] of every kernel of the traced chunk, as the vision timeline
    writes them, with the part of every kernel and the server call it belongs to. The part is the innermost "block:" range
    around the CPU call that launched the kernel, found through its correlation id. FLOPs and bytes come from the shapes
    of the PyTorch op that launched the kernel, split by duration when one launches several. Everything runs eagerly."""
    tl = importlib.import_module("timeline")
    ops = {e["args"]["External id"]: e for e in events
           if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    fwd = [(e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") == "user_annotation" and e.get("name") == "forward"]
    assert len(fwd) == 1, fwd
    a, b = fwd[0]
    kernels = sorted((e for e in events if e.get("cat") == "kernel" and a <= e["ts"] <= b), key=lambda e: e["ts"])

    def ranges(prefix):
        return sorted((e["ts"], e["ts"] + e["dur"], e["name"][len(prefix):]) for e in events
                      if e.get("cat") == "user_annotation" and e.get("name", "").startswith(prefix) and a <= e["ts"] <= b)
    blocks, calls = ranges("block:"), ranges("call:")
    launch = {e["args"]["correlation"]: e["ts"] for e in events
              if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}

    def inside(rs, t):
        hit = [] if t is None else [r for r in rs if r[0] <= t <= r[1]]
        return min(hit, key=lambda r: r[1] - r[0])[2] if hit else None

    total = defaultdict(float)
    for k in kernels:
        total[k.get("args", {}).get("External id")] += k["dur"]
    t0 = kernels[0]["ts"]
    rows, labels, call_of = [], [], []
    per_block, per_call = defaultdict(float), defaultdict(float)
    for k in kernels:
        t = launch.get(k.get("args", {}).get("correlation"))
        xid = k.get("args", {}).get("External id")
        op = ops.get(xid)
        fl = by = None
        if op is not None:
            fl, by = tl.op_cost(op["name"], op["args"].get("Input Dims", []), op["args"].get("Input type", []),
                                op["args"].get("Concrete Inputs"))
            share = k["dur"] / total[xid] if total[xid] else 1.0
            fl, by = fl * share, by * share
        lab, cl = inside(blocks, t), inside(calls, t)
        name = re.sub(r"^void ", "", k["name"])[:90]
        rows.append([round(k["ts"] - t0, 3), round(k["dur"], 3), tl.category(k["name"]),
                     None if fl is None else round(fl), None if by is None else round(by), name])
        labels.append(lab)
        call_of.append(cl)
        per_block[lab or "other"] += k["dur"] / 1e3
        per_call[cl or "none"] += k["dur"] / 1e3
    starts = []
    for c in calls:
        first = next((i for i, cl in enumerate(call_of) if cl == c[2]), None)
        starts.append({"call": c[2], "first_kernel": first, "start_us": None if first is None else rows[first][0]})
    busy = sum(r[1] for r in rows)
    last = kernels[-1]
    checks = {"kernels": len(rows), "kernels_with_flops": sum(r[3] is not None for r in rows),
              "time_with_flops_pct": 100 * sum(r[1] for r in rows if r[3] is not None) / busy if busy else None,
              "kernel_sum_ms": busy / 1e3, "span_ms": (last["ts"] + last["dur"] - t0) / 1e3, "timed_chunk_ms": timed_ms,
              "kernel_sum_vs_timed_pct": 100 * busy / 1e3 / timed_ms, "kernels_with_block": sum(x is not None for x in labels),
              "block_kernel_ms": dict(per_block), "call_kernel_ms": dict(per_call)}
    return {"case": case, "gpu": gpu, "peaks": {"flops": peaks[0], "bandwidth": peaks[1]}, "checks": checks,
            "columns": ["start_us", "dur_us", "type", "flops", "bytes", "kernel"], "kernels": rows, "blocks": labels,
            "calls": starts}


def timeline(model, cams, rng, out, gpu_name, peaks, s):
    """A first chunk and a later chunk with a full cache (the 16th), each under the profiler with shapes, then the same
    chunks timed without the profiler for the check: the 17th chunk, and the first chunk of a new episode."""
    tl = importlib.import_module("timeline")
    ep = Episode(model, cams, rng)

    def traced():
        got = {}

        def one():
            got["c"] = ep.chunk()
        return tl._trace(one, 1, record_shapes=True), got["c"]
    ev_first, c_first = traced()
    while ep.k < 15:                            # chunks 2 to 15 fill the cache
        ep.chunk()
    ev_later, c_later = traced()
    assert c_later["cache_tokens_before_infer"] == s["cache_tokens"], c_later
    timed_later = ep.chunk()["ms"]
    timed_first = Episode(model, cams, rng).chunk()["ms"]
    res = {}
    for case, ev, c, ms in (("lingbot-va-first-b1", ev_first, c_first, timed_first),
                            ("lingbot-va-later-b1", ev_later, c_later, timed_later)):
        tline = build_timeline(ev, case, gpu_name, peaks, ms)
        tline["chunk"] = {"position": c["position"], "cache_tokens_before_infer": c["cache_tokens_before_infer"]}
        (out / f"timeline-{case}.json").write_text(json.dumps(tline))
        k = tline["checks"]
        print(f"  timeline {case}: {k['kernels']} kernels, {k['time_with_flops_pct']:.0f}% of kernel time with FLOPs, "
              f"kernel sum {k['kernel_sum_ms']:.0f} ms, span {k['span_ms']:.0f} ms, timed {k['timed_chunk_ms']:.0f} ms")
        res[case] = k
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, type=Path, help="Robbyant/lingbot-va checkout")
    ap.add_argument("--checkpoint", required=True, type=Path, help="robbyant/lingbot-va-posttrain-libero-long folder")
    ap.add_argument("--save-root", required=True, type=Path, help="the server's --save_root, for its per-chunk saves")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 timed episode of 17 chunks after the warm-up")
    ap.add_argument("--timeline", action="store_true", help="kernel timelines of a first and a later chunk instead")
    ap.add_argument("--warmup-chunks", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--chunks", type=int, default=20)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.code, args.checkpoint, args.save_root = args.code.resolve(), args.checkpoint.resolve(), args.save_root.resolve()

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    warmup, episodes, chunks = (2, 1, 17) if args.quick else (args.warmup_chunks, args.episodes, args.chunks)
    assert warmup >= 2 and chunks >= 17, "a warm-up with a cache update, and episodes long enough to fill the cache"
    gpu_name = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-")
    out = (args.out or ROOT / "results" / "lingbot-va" / slug).resolve()
    out.mkdir(parents=True, exist_ok=True)
    key, peaks = ve.gpu_peaks(gpu_name)
    record = {"gpu": gpu_name, "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
              "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense BF16"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "timestamp": datetime.now(timezone.utc).isoformat(), "quick": args.quick, "dtype": "bfloat16",
                      "warmup_chunks": warmup, "episodes": episodes, "chunks_per_episode": chunks,
                      "host_cpu": ve.host_cpu(), "git": ve.git_state()},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu_name}  torch {torch.__version__}")
    name = "timeline-summary" if args.timeline else f"{slug}{'-quick' if args.quick else ''}"

    def save():
        record["nvidia_smi_after"] = ve.nvidia_smi()
        (out / f"{name}.json").write_text(json.dumps(record, indent=2))
        print(f"\nSaved {out / (name + '.json')}")

    oom = None
    t0 = time.perf_counter()
    try:
        server, config, model = build(args)
    except Exception as e:
        if not is_oom(e):
            raise
        oom = f"{type(e).__name__}: {str(e)[:400]}"
    if oom:
        print(f"lingbot-va: out of memory while loading ({oom})")
        record["load"] = {"oom": True, "error": oom, "allocated_bytes": torch.cuda.memory_allocated()}
        record["timeline" if args.timeline else "runs"] = [{"case": "load", "oom": True, "stage": "load"}]
        save()
        return
    parts = {"transformer": model.transformer, "text_encoder": model.text_encoder, "vae": model.vae}
    record["model"] = {"params": {n: sum(p.numel() for p in m.parameters()) for n, m in parts.items()},
                       "weight_bytes": {n: sum(p.numel() * p.dtype.itemsize for p in m.parameters()) for n, m in parts.items()},
                       "allocated_after_load_bytes": torch.cuda.memory_allocated(),
                       "peak_allocated_during_load_bytes": torch.cuda.max_memory_allocated(), "load_s": time.perf_counter() - t0}
    print(f"lingbot-va: {sum(record['model']['weight_bytes'].values()) / 2**30:.2f} GiB of weights, "
          f"{record['model']['allocated_after_load_bytes'] / 2**30:.2f} GiB allocated after loading in "
          f"{record['model']['load_s']:.0f} s, " + ", ".join(f"{n} {v / 1e9:.3f}B" for n, v in record["model"]["params"].items()))

    stages = Stages()
    stages.wrap_all(model)
    cams = list(config.obs_cam_keys)
    rng = np.random.default_rng(0)
    err = None
    try:
        warm = warm_up(model, cams, rng, warmup)
        record["first_chunk_s"] = warm[0]["ms"] / 1e3
        record["warmup_chunks"] = warm
        s = record["settings"] = settings(server, config, model)
        if args.timeline:
            record["timeline"] = timeline(model, cams, rng, out, gpu_name, peaks, s)
        else:
            record["runs"], record["chunks"] = timed_run(model, stages, cams, rng, s, episodes, chunks)
    except Exception as e:
        if not is_oom(e):
            raise
        err = f"{type(e).__name__}: {str(e)[:400]}"
    if err:
        print(f"lingbot-va: out of memory ({err[:120]})")
        record["timeline" if args.timeline else "runs"] = [{"case": "chunks", "oom": True, "error": err}]
    elif not args.timeline:
        for r in record["runs"][:2]:
            parts_s = "  ".join(f"{n} {v['calls']}x {v['median_ms']:.0f} ms" for n, v in r["stages"].items())
            print(f"  {r['case']:<12} median {r['median_ms']:9.1f} ms  p95 {r['p95_ms']:9.1f} ms  "
                  f"peak {r['peak_allocated_bytes'] / 2**30:.2f} GiB\n      {parts_s}  other {r['other_ms']:.0f} ms")
    save()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
