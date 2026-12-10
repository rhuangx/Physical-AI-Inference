"""Time Cosmos Policy at batch 1 in PyTorch, and record every kernel of one step.

Runs NVIDIA's released code (pinned by run.sh) with the released checkpoint fine-tuned on LIBERO, in BF16 as the released
policy does, with the settings of its LIBERO evaluation: 5 denoising steps, actions, future state and value generated in
parallel, and the predicted future images decoded. The VAE weights come from a local copy of Cosmos-Predict2-2B's
tokenizer.pth instead of a download during the run. The instruction's T5-XXL embedding comes from the checkpoint's cache.

Inputs are a random wrist and workspace image at 224 x 224 and a random robot state inside the dataset's range. Two ways
of running one step are timed:
    released   the released get_action, from the images on the CPU to the actions and future images back on the CPU
    gpu        the same step from its inputs already on the GPU: the VAE encode of 33 images, the denoising passes of
               the diffusion transformer, the actions read out of their latent frame, and the VAE decode of the 33
               future images. Every run checks its actions against the released get_action
Each gpu run also times the VAE encode, every transformer pass and the VAE decode with CUDA events, and counts the
passes. Section 3.4's variants: without the decode, and with 1, 2, 5 and 10 denoising steps. Eager only: the VAE's
frame-by-frame cache and the sampler read values back to the CPU, which a CUDA graph cannot capture. torch.compile is off.

Modes:
    python profiling/cosmos_policy/bench.py --code DIR --checkpoint DIR --vae FILE [--quick]   # timing
    python profiling/cosmos_policy/bench.py --code DIR --checkpoint DIR --vae FILE --timeline   # kernel timeline of one step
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

VAE_URI = "hf://nvidia/Cosmos-Predict2-2B-Video2World/tokenizer/tokenizer.pth"
CONFIG = "cosmos_predict2_2b_480p_libero__inference_only"
STEPS, CHUNK = 5, 16
# LIBERO's latent frames: 0 blank, 1 state, 2 wrist, 3 workspace, 4 actions, 5 future state, 6 future wrist,
# 7 future workspace, 8 value. Before decoding, the released code puts back the encoded blank frames where numbers were
# written in (get_action's INDICES_TO_REPLACE for LIBERO).
REPLACE = [0, 1, 4, 5]


def libero_cfg(ckpt):
    """The released LIBERO evaluation's settings that get_action reads (run_libero_eval.py and LIBERO.md)."""
    from types import SimpleNamespace
    return SimpleNamespace(
        suite="libero", model_family="cosmos", config=CONFIG, ckpt_path=str(ckpt / "Cosmos-Policy-LIBERO-Predict2-2B.pt"),
        config_file="cosmos_policy/config/config.py", use_third_person_image=True, num_third_person_images=1,
        use_wrist_image=True, num_wrist_images=1, use_proprio=True, flip_images=True, use_variance_scale=False,
        use_jpeg_compression=True, unnormalize_actions=True, normalize_proprio=True, trained_with_image_aug=True,
        chunk_size=CHUNK, dataset_stats_path=str(ckpt / "libero_dataset_statistics.json"),
        t5_text_embeddings_path=str(ckpt / "libero_t5_embeddings.pkl"))


class Stages:
    """CUDA events around the VAE encode, every transformer pass and the VAE decode, and a profiler range around each so
    the timeline can label its kernels. Counts the calls too."""

    def __init__(self, model):
        self.on, self.events = False, []
        for name, owner, attr in (("vae_encode", model, "encode"), ("dit", model.net, "forward"), ("vae_decode", model, "decode")):
            setattr(owner, attr, self._wrap(name, getattr(owner, attr)))

    def _wrap(self, name, fn):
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
        return wrapped

    def collect(self):
        """{stage: (calls, ms)} for the steps since the last collect."""
        torch.cuda.synchronize()
        out = {}
        for name, start, end in self.events:
            n, ms = out.get(name, (0, 0.0))
            out[name] = (n + 1, ms + start.elapsed_time(end))
        self.events = []
        return out


def load(args):
    os.environ["DETERMINISTIC"] = "True"            # as the released LIBERO evaluation sets it: the VAE encodes its mean
    os.chdir(args.code)
    sys.path.insert(0, str(args.code))
    if importlib.util.find_spec("decord") is None:  # Thor: decord has no ARM build. Only the dataset loaders use it,
        import types                                # but the configs import them, so a stand-in that fails if called
        from importlib.machinery import ModuleSpec
        def no_decord(*_, **__):
            raise RuntimeError("decord is not installed: video decoding is not part of inference")
        stub = types.ModuleType("decord")
        stub.__spec__ = ModuleSpec("decord", None)
        stub.VideoReader = stub.cpu = no_decord
        sys.modules["decord"] = stub
    from cosmos_policy._src.imaginaire.utils import checkpoint_db
    original = checkpoint_db.get_checkpoint_path
    checkpoint_db.get_checkpoint_path = lambda uri: str(args.vae) if uri.rstrip("/") == VAE_URI else original(uri)
    cu = importlib.import_module("cosmos_policy.experiments.robot.cosmos_utils")
    from cosmos_policy.constants import ACTION_DIM
    assert ACTION_DIM == 7, ACTION_DIM
    cfg = libero_cfg(args.checkpoint)
    model, config = cu.get_model(cfg)
    assert config.dataloader_train.dataset.chunk_size == CHUNK
    cu.init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    stats = cu.load_dataset_stats(cfg.dataset_stats_path)
    return cu, cfg, model, stats


def make_inputs(cu, stats):
    rng = np.random.default_rng(0)
    obs = {"wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
           "primary_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
           "proprio": rng.uniform(stats["proprio_min"], stats["proprio_max"]).astype(np.float32)}
    task = sorted(cu.t5_text_embeddings_cache)[0]
    return obs, task


def make_steps(cu, cfg, model, stats, obs, task):
    """released(steps, decode) and gpu(steps, decode), plus the check of gpu against released."""
    def released(steps=STEPS, decode=True):
        return cu.get_action(cfg, model, stats, obs, task, seed=1, num_denoising_steps_action=steps,
                             generate_future_state_and_value_in_parallel=decode)

    ref = released()
    batch, action_idx = ref["data_batch"], ref["latent_indices"]["action_latent_idx"]
    index = torch.full((1,), action_idx, dtype=torch.int64, device="cuda")

    def gpu(steps=STEPS, decode=True):
        sample, clean = model.generate_samples_from_batch(batch, n_sample=1, num_steps=steps, seed=1, is_negative_prompt=False,
                                                          use_variance_scale=cfg.use_variance_scale,
                                                          return_orig_clean_latent_frames=True)
        actions = cu.extract_action_chunk_from_latent_sequence(sample, action_shape=(CHUNK, 7), action_indices=index)
        if decode:
            images = model.decode(cu.undo_latent_injection(sample.clone(), clean, REPLACE))
            images = ((images + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
        return actions

    with torch.inference_mode():
        mine = cu.unnormalize_actions(gpu().to(torch.float32).cpu().numpy(), stats)[0]
    theirs = np.stack(ref["actions"])
    info = {"task": task, "actions_shape": list(theirs.shape), "max_abs_action": float(np.abs(theirs).max()),
            "max_abs_diff_vs_get_action": float(np.abs(mine - theirs).max()),
            "dit_params": sum(p.numel() for p in model.net.parameters()),
            "vae_params": sum(p.numel() for p in model.tokenizer.model.model.parameters())}
    return released, gpu, info


def timed(run, warmup, iters, cuda):
    """measure.timed_loop with CUDA events (gpu) or the wall clock after a sync (released), plus peak memory."""
    with torch.inference_mode():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timer = measure.cuda_timer(torch) if cuda else measure.wall_timer(lambda _: torch.cuda.synchronize())
        out = measure.timed_loop(run, warmup, iters, timer)
        out["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    return out


def gpu_run(stages, gpu, steps, decode, warmup, iters):
    """Time gpu(steps, decode), with each stage's median time per step and its number of calls."""
    with torch.inference_mode():
        for _ in range(warmup):
            gpu(steps, decode)
        stages.collect()
        torch.cuda.reset_peak_memory_stats()
        stages.on = True
        times, per_step = [], []
        for _ in range(iters):                      # the stage events are read after each step, outside its timing
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            gpu(steps, decode)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
            per_step.append(stages.collect())
        stages.on = False
    s = sorted(times)
    names = sorted({n for p in per_step for n in p})
    return {"median_ms": statistics.median(times), "p95_ms": measure.pct(s, 0.95), "min_ms": s[0], "iters": iters,
            "warmup": warmup, "times_ms": [round(v, 3) for v in times], "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "stages": {n: {"calls": per_step[0][n][0], "median_ms": statistics.median(p[n][1] for p in per_step)} for n in names}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, type=Path, help="NVlabs/cosmos-policy checkout")
    ap.add_argument("--checkpoint", required=True, type=Path, help="nvidia/Cosmos-Policy-LIBERO-Predict2-2B download")
    ap.add_argument("--vae", required=True, type=Path, help="Cosmos-Predict2-2B-Video2World's tokenizer/tokenizer.pth")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 warmup and 3 timed runs per case")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one step instead")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.code, args.checkpoint, args.vae = args.code.resolve(), args.checkpoint.resolve(), args.vae.resolve()

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    warmup, iters = (1, 3) if args.quick else (args.warmup, args.iters)
    gpu_name = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu_name.lower()).strip("-")
    out = (args.out or ROOT / "results" / "cosmos-policy" / slug).resolve()
    out.mkdir(parents=True, exist_ok=True)
    key, peaks = ve.gpu_peaks(gpu_name)
    record = {"gpu": gpu_name, "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense BF16"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "timestamp": datetime.now(timezone.utc).isoformat(), "quick": args.quick, "dtype": "bfloat16",
                      "warmup": warmup, "iters": iters, "host_cpu": ve.host_cpu(), "git": ve.git_state()},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu_name}  torch {torch.__version__}")

    cu, cfg, model, stats = load(args)
    obs, task = make_inputs(cu, stats)
    stages = Stages(model)
    released, gpu, info = make_steps(cu, cfg, model, stats, obs, task)
    print(f"cosmos-policy: transformer {info['dit_params'] / 1e9:.3f}B, VAE {info['vae_params'] / 1e6:.0f}M parameters, "
          f"actions {info['actions_shape']}, max difference from get_action {info['max_abs_diff_vs_get_action']:.1e} "
          f"(largest action {info['max_abs_action']:.2f}), task '{task}'")
    assert info["max_abs_diff_vs_get_action"] < 1e-3, info
    record["model"] = info

    if args.timeline:
        sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
        tl = importlib.import_module("timeline")

        def step():
            gpu(STEPS, True)
        # Eager for both passes: the step cannot be captured as a CUDA graph (see the docstring).
        record["timeline"] = tl.capture(step, step, "cosmos-policy-b1", out, gpu_name, peaks, warmup=warmup, replays=3, blocks=True)
        name = "timeline-summary"
    else:
        runs = []
        for label, decode in (("released", True), ("released, no decode", False)):
            t = timed(lambda d=decode: released(STEPS, d), warmup, iters, cuda=False)
            runs.append({"case": label, "steps": STEPS, "decode": decode, **t})
            print(f"  {label:<24} median {t['median_ms']:9.2f} ms  p95 {t['p95_ms']:9.2f} ms  "
                  f"peak {t['peak_allocated_bytes'] / 2**30:.2f} GiB")
        cases = [(STEPS, True), (STEPS, False)] + [(s, False) for s in (1, 2, 10)]
        for steps, decode in cases:
            t = gpu_run(stages, gpu, steps, decode, warmup, iters)
            label = f"gpu, {steps} steps{'' if decode else ', no decode'}"
            runs.append({"case": label, "steps": steps, "decode": decode, **t})
            parts = "  ".join(f"{n} {v['calls']}x {v['median_ms']:.2f} ms" for n, v in t["stages"].items())
            print(f"  {label:<24} median {t['median_ms']:9.2f} ms  p95 {t['p95_ms']:9.2f} ms  {parts}")
        record["runs"] = runs
        name = f"{slug}{'-quick' if args.quick else ''}"
    record["nvidia_smi_after"] = ve.nvidia_smi()
    (out / f"{name}.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved {out / (name + '.json')}")


if __name__ == "__main__":
    main()
