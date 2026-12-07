"""Time π0 and π0.5 at batch 1 in PyTorch, and record every kernel of one step.

Both run openpi's released PyTorch code (pinned by run.sh) with the released base weights, in BF16 with the norm layers and
the small action layers in FP32, as that code sets them. One step starts with three normalized 224 x 224 frames, the
tokenized prompt and the robot state on the GPU and is what sample_actions does: SigLIP on each frame, one Gemma 2B
prefill over 816 (π0) or 968 (π0.5) tokens, and 10 denoising steps of the action expert for a chunk of 50 actions.

sample_actions tests its loop variable on the CPU and rebuilds constant masks from Python lists, which a CUDA graph cannot
capture. So make_step() runs the same calls in the same order with the 10 times fixed, and cached_constants() keeps those
masks on the GPU. Every run checks its actions against the released sample_actions. torch.compile is off, as in the other
notes, so the kernels are the ones the code launches.

Each kernel is labelled with the part of the step it belongs to: vision (SigLIP and the projector), prefill, or action (the
denoising steps).

Modes:
    python profiling/pi/bench.py --openpi DIR --pi0 DIR --pi05 DIR --tokenizer FILE [--quick]     # eager and CUDA-graph timing
    python profiling/pi/bench.py --openpi DIR --pi0 DIR --pi05 DIR --tokenizer FILE --timeline    # kernel timeline of one step
"""

import argparse
import contextlib
import gc
import importlib
import importlib.util
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import sentencepiece
import torch
import transformers
from safetensors.torch import load_file
from torch.profiler import record_function

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
_spec = importlib.util.spec_from_file_location("ve_bench", ROOT / "profiling" / "vision_encoders" / "bench.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
_spec = importlib.util.spec_from_file_location("lm_bench", ROOT / "profiling" / "language_models" / "bench.py")
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)

STEPS, HORIZON, ACTION_DIM = 10, 50, 32
PROMPT_LEN = {"pi0": 48, "pi05": 200}
PREFIX = {"pi0": 816, "pi05": 968}                  # section 2's token counts
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def block(name):
    return record_function(f"block:{name}")


@contextlib.contextmanager
def cached_constants():
    """torch.tensor(list, device=cuda) copies from the CPU. Inside this, each distinct constant is copied once and reused."""
    make, cache = torch.tensor, {}

    def tensor(data, **kw):
        if kw.get("device") is None or isinstance(data, torch.Tensor):
            return make(data, **kw)
        key = (repr(data), str(kw.get("dtype")), str(kw["device"]))
        if key not in cache:
            cache[key] = make(data, **kw)
        return cache[key]

    torch.tensor = tensor
    try:
        yield
    finally:
        torch.tensor = make


def load(name, args, dev):
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    config = SimpleNamespace(pi05=name == "pi05", paligemma_variant="gemma_2b", action_expert_variant="gemma_300m", dtype="bfloat16",
                             action_dim=ACTION_DIM, action_horizon=HORIZON, pytorch_compile_mode=None)
    model = PI0Pytorch(config)
    missing, unexpected = model.load_state_dict(load_file(getattr(args, name) / "model.safetensors"), strict=False)
    # the checkpoint stores Gemma's embedding table once, under the output layer it is tied to
    gemma = model.paligemma_with_expert.paligemma
    assert not unexpected and all("embed_tokens" in k for k in missing), (missing, unexpected)
    assert gemma.model.language_model.embed_tokens.weight is gemma.lm_head.weight
    return model.to(dev).eval()


def prompt(tokenizer, name, dev):
    """The released PaligemmaTokenizer's prompt for each model, padded to its full length."""
    sp = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
    if name == "pi05":                              # the state of a 14-joint robot, each number as a bin from 0 to 255
        state = " ".join(str((37 * i + 11) % 256) for i in range(14))
        ids = sp.encode(f"Task: pick up the apple, State: {state};\nAction: ", add_bos=True)
    else:
        ids = sp.encode("pick up the apple", add_bos=True) + sp.encode("\n")
    pad = PROMPT_LEN[name] - len(ids)
    return (torch.tensor([ids + [0] * pad], device=dev), torch.tensor([[True] * len(ids) + [False] * pad], device=dev), len(ids))


def make_step(model, name, args, dev):
    g = torch.Generator().manual_seed(0)
    tokens, token_mask, used = prompt(args.tokenizer, name, dev)
    images = [torch.rand(1, 3, 224, 224, generator=g).to(dev) * 2 - 1 for _ in CAMERAS]
    masks = [torch.ones(1, dtype=torch.bool, device=dev) for _ in CAMERAS]
    state = (torch.rand(1, ACTION_DIM, generator=g) * 2 - 1).to(dev)
    fixed = torch.randn(1, HORIZON, ACTION_DIM, generator=g).to(dev)

    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    pg = model.paligemma_with_expert
    embed_image = pg.embed_image

    def labelled(image):
        with block("vision"):
            return embed_image(image)
    pg.embed_image = labelled

    dt = torch.tensor(-1.0 / STEPS, dtype=torch.float32)
    t, times = torch.tensor(1.0, dtype=torch.float32), []
    while t >= -dt / 2:                             # sample_actions' own loop, run once on the CPU for its times
        times.append(t.item())
        t = t + dt
    assert len(times) == STEPS
    dt = dt.item()

    def step(noise=None):
        x = model.sample_noise((1, HORIZON, ACTION_DIM), dev) if noise is None else noise
        with block("prefill"):
            embs, pad, att = model.embed_prefix(images, masks, tokens, token_mask)
            mask = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
            pg.paligemma.language_model.config._attn_implementation = "eager"
            _, cache = pg.forward(attention_mask=mask, position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                                  inputs_embeds=[embs, None], use_cache=True)
        with block("action"):
            for time in times:
                v = model.denoise_step(state, pad, cache, x, torch.full((1,), time, dtype=torch.float32, device=dev))
                x = x + dt * v
        return x

    obs = SimpleNamespace(images=dict(zip(CAMERAS, images)), image_masks=dict(zip(CAMERAS, masks)), state=state, tokenized_prompt=tokens,
                          tokenized_prompt_mask=token_mask, token_ar_mask=None, token_loss_mask=None)
    with torch.inference_mode():
        theirs = model.sample_actions(dev, obs, noise=fixed.clone(), num_steps=STEPS)
        with cached_constants():
            ours = step(fixed.clone())
    diff = float((ours - theirs).abs().max())
    n = tokens.shape[1] + 256 * len(CAMERAS)
    info = {"params": sum(p.numel() for p in model.parameters()), "prefix_tokens": n, "prompt_tokens_used": used,
            "max_abs_diff_vs_sample_actions": diff, "max_abs_action": float(theirs.abs().max())}
    assert n == PREFIX[name], f"{name} reads {n} prefix tokens, section 2 counts {PREFIX[name]}"
    assert math.isfinite(diff) and diff < 1e-3, info
    return step, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--openpi", required=True, type=Path, help="openpi checkout, with its transformers patches applied")
    ap.add_argument("--pi0", required=True, type=Path)
    ap.add_argument("--pi05", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path, help="PaliGemma's sentencepiece model")
    ap.add_argument("--models", nargs="+", default=["pi0", "pi05"], choices=["pi0", "pi05"])
    ap.add_argument("--modes", nargs="+", default=["graph", "eager"], choices=["graph", "eager"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 warmup and 5 timed runs")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one step instead")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.openpi / "src"))

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    dev = torch.device("cuda")
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    gpu = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = args.out or ROOT / "results" / "pi" / slug
    out.mkdir(parents=True, exist_ok=True)
    key, peaks = ve.gpu_peaks(gpu)
    record = {"gpu": gpu, "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense BF16"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "transformers": transformers.__version__, "timestamp": datetime.now(timezone.utc).isoformat(),
                      "quick": args.quick, "dtype": "bfloat16, norms and action layers float32", "warmup": warmup, "iters": iters,
                      "host_cpu": ve.host_cpu(), "git": ve.git_state()},
              "nvidia_smi_before": ve.nvidia_smi(), "models": {}}
    print(f"GPU: {gpu}  torch {torch.__version__}")
    name = "timeline-summary" if args.timeline else f"{slug}{'-quick' if args.quick else ''}"

    for m in args.models:
        model = load(m, args, dev)
        step, info = make_step(model, m, args, dev)
        record["models"][m] = {**info, "runs": []}
        print(f"{m}: {info['params'] / 1e9:.2f}B parameters, {info['prefix_tokens']} prefix tokens, "
              f"max difference from sample_actions {info['max_abs_diff_vs_sample_actions']:.1e}")
        with cached_constants():
            if args.timeline:
                tl = importlib.import_module("timeline")
                record["models"][m]["timeline"] = tl.capture(step, lm.runner(step, "graph"), f"{m}-b1", out, gpu, peaks, blocks=True)
            else:
                for mode in args.modes:
                    run = lm.runner(step, mode)
                    t = ve.time_batch(run, warmup, iters)
                    record["models"][m]["runs"].append({"mode": mode, "batch": 1, **t})
                    print(f"  {mode:>5}: median {t['median_ms']:8.3f} ms  p95 {t['p95_ms']:8.3f} ms  min {t['min_ms']:8.3f} ms")
                    del run
        record["nvidia_smi_after"] = ve.nvidia_smi()
        (out / f"{name}.json").write_text(json.dumps(record, indent=2))      # after each model, so a crash keeps the first
        del step, model
        gc.collect()
        torch.cuda.empty_cache()
    print(f"\nSaved {out / (name + '.json')}")


if __name__ == "__main__":
    main()
