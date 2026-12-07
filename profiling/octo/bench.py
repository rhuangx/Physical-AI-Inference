"""Time and profile Octo-Base at batch 1 in PyTorch.

Octo was released in JAX. This runs the unofficial PyTorch port emb-ai/octo-pytorch (pinned by run.sh), with the
released octo-base-1.5 weights loaded from the JAX checkpoint and T5-base from Hugging Face, in FP32 with TF32
matrix math, as the released checkpoint stores it. One step is what sample_actions does: T5 on the instruction, both
cameras' CNNs on two frames, one transformer pass over 690 tokens and 20 denoising steps of the diffusion head.

The port's denoising loop copies each step's index from the CPU, which a CUDA graph cannot capture, so the head runs
through sample_head() below: the same computation in the same order, with the index made on the GPU. The script checks
that it gives the same actions as the port's own predict_action.

Inputs: random frames from a 256 x 256 workspace camera and a 128 x 128 wrist camera, and "pick up the apple".

Modes (like the other notes' benches):
    python profiling/octo/bench.py --checkpoint DIR [--quick]     # eager and CUDA-graph timing
    python profiling/octo/bench.py --checkpoint DIR --profile     # kernel profile of one step (../vision_encoders/kernel_profile.py)
    python profiling/octo/bench.py --checkpoint DIR --timeline    # kernel timeline of one step (../vision_encoders/timeline.py)

Add --random-weights to build the model from config.json alone (Thor), or --dry-run to run one step on the CPU.
"""

import argparse
import importlib
import importlib.util
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from einops import rearrange

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
_spec = importlib.util.spec_from_file_location("ve_bench", ROOT / "profiling" / "vision_encoders" / "bench.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
_spec = importlib.util.spec_from_file_location("lm_bench", ROOT / "profiling" / "language_models" / "bench.py")
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)

# Dense TF32 Tensor Core peak (FLOP/s) and DRAM bandwidth (bytes/s): FP32 weights with TF32 matrix math.
# Thor has no published TF32 peak, so it uses the series' BF16 one, as in the RT-1 bench.
TF32_PEAKS = {"A100": (156e12, 2039e9), "RTX 4090": (82.6e12, 1008e9), "Thor": (258e12, 273e9)}


def sample_head(head, transformer_outputs):
    """DiffusionActionHeadPt.predict_action with the step index on the GPU, so the loop can be captured."""
    tokens = transformer_outputs[head.readout_key].tokens
    b, w = tokens.shape[:2]
    mask = rearrange(torch.ones(b, w, head.action_horizon, head.action_dim, dtype=torch.bool, device=tokens.device),
                     "... p a -> ... (p a)")
    x = torch.randn((b, w, head.action_horizon * head.action_dim), device=tokens.device)
    for t in range(head.diffusion_steps - 1, -1, -1):
        time = torch.full((b, w, 1), t, dtype=torch.long, device=tokens.device)
        eps = head(transformer_outputs, time=time, noisy_actions=x, train=False)
        a1 = 1 / torch.sqrt(head.alphas[t])
        a2 = (1 - head.alphas[t]) / torch.sqrt(1 - head.alpha_hats[t])
        x = a1 * (x - a2 * eps)
        z = torch.empty_like(x).normal_()
        x = x + (t > 0) * (torch.sqrt(head.betas[t]) * z)
        x = torch.clip(x, -head.max_action, head.max_action)
        x = torch.where(mask, x, torch.sqrt(1 - head.alpha_hats[t]) * z)
    return rearrange(x, "... (h a) -> ... h a", h=head.action_horizon, a=head.action_dim)[..., -1, :, :]


class FromConfig(torch.nn.Module):
    """Octo-Base built from the released config alone, with random weights and the real T5: the JAX and TensorFlow
    versions that read the checkpoint do not install on Thor. Same modules and shapes as OctoModelPt."""

    def __init__(self, checkpoint):
        super().__init__()
        import jax
        if not hasattr(jax.random, "KeyArray"):       # the port's type hints use a name newer JAX versions dropped
            jax.random.KeyArray = jax.Array
        from octo.model.octo_module_pt import OctoModulePt
        from octo.utils.train_utils_pt import _jax_config_to_pt_config
        self.config = json.loads((checkpoint / "config.json").read_text())
        self.module = OctoModulePt.create(**_jax_config_to_pt_config(self.config["model"]))

    def create_tasks(self, texts, device):
        from transformers import AutoTokenizer
        text = self.config["text_processor"]["kwargs"]
        ids = AutoTokenizer.from_pretrained("google-t5/t5-base")(texts, **{**text["tokenizer_kwargs"], "return_tensors": "pt"})
        n, no = len(texts), torch.zeros(len(texts), dtype=torch.bool, device=device)
        return {"image_primary": torch.zeros((n, 3, 256, 256), dtype=torch.uint8, device=device),       # no goal image
                "image_wrist": torch.zeros((n, 3, 128, 128), dtype=torch.uint8, device=device),
                "language_instruction": {k: v.to(device) for k, v in ids.items()},
                "pad_mask_dict": {"image_primary": no, "image_wrist": no, "language_instruction": ~no}}

    def forward(self, *args, **kw):
        return self.module(*args, **kw)


def load(checkpoint, dev, random_weights):
    if random_weights:
        torch.manual_seed(0)
        return FromConfig(checkpoint).to(dev).eval(), {"missing_keys": 0, "skipped_keys": 0, "weights": "random, T5 released"}
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")      # TensorFlow and JAX are only used on the CPU, to read the checkpoint
    from octo.model.octo_model_pt import OctoModelPt
    loaded = OctoModelPt.load_pretrained_from_jax(str(checkpoint), skip_keys_regex=".*hf_model")
    model = loaded["octo_model"].to(dev).eval()
    info = {"missing_keys": len(loaded["missing_keys"]), "skipped_keys": len(loaded["skipped_keys"]),
            "missing_examples": list(loaded["missing_keys"])[:5]}
    return model, info


def make_step(model, dev):
    """A zero-argument step on fixed inputs, plus a check of sample_head against the port's predict_action."""
    g = torch.Generator().manual_seed(0)
    obs = {"image_primary": torch.randint(0, 256, (1, 2, 3, 256, 256), dtype=torch.uint8, generator=g).to(dev),
           "image_wrist": torch.randint(0, 256, (1, 2, 3, 128, 128), dtype=torch.uint8, generator=g).to(dev),
           "timestep_pad_mask": torch.ones((1, 2), dtype=torch.bool, device=dev)}
    task = model.create_tasks(texts=["pick up the apple"], device=dev)
    head = model.module.heads["action"]

    def step():
        out, _ = model(obs, task, obs["timestep_pad_mask"], train=False, transformer_only=True, save_attention_mask=True)
        return sample_head(head, out)

    with torch.inference_mode():
        out, _ = model(obs, task, obs["timestep_pad_mask"], train=False, transformer_only=True, save_attention_mask=True)
        torch.manual_seed(1)
        ours = sample_head(head, out)
        torch.manual_seed(1)
        theirs = head.predict_action(out, train=False)
    check = {"max_abs_diff_vs_predict_action": float((ours - theirs).abs().max()), "actions_shape": list(ours.shape)}
    return step, check


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path, help="local octo-base-1.5 JAX checkpoint")
    ap.add_argument("--random-weights", action="store_true", help="build the model from the config, without reading the JAX weights")
    ap.add_argument("--dry-run", action="store_true", help="run one step on the CPU and check it, no timing")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 warmup and 5 timed runs")
    ap.add_argument("--profile", action="store_true", help="kernel profile of one step instead")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one step instead")
    ap.add_argument("--modes", nargs="+", default=["graph", "eager"], choices=["graph", "eager"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.dry_run:
        model, info = load(args.checkpoint, torch.device("cpu"), args.random_weights)
        print(sum(p.numel() for p in model.parameters()), "parameters", info, make_step(model, torch.device("cpu"))[1])
        return
    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    torch.backends.cuda.matmul.allow_tf32 = True      # FP32 weights, TF32 matrix math
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    gpu = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = args.out or ROOT / "results" / "octo" / slug
    out.mkdir(parents=True, exist_ok=True)
    key = next((k for k in TF32_PEAKS if k in gpu), None)
    peaks = TF32_PEAKS.get(key, (None, None))
    record = {"gpu": gpu, "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense TF32"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "timestamp": datetime.now(timezone.utc).isoformat(), "quick": args.quick, "dtype": "float32, TF32 matmul",
                      "warmup": warmup, "iters": iters, "host_cpu": ve.host_cpu(), "git": ve.git_state(),
                      "checkpoint": str(args.checkpoint)},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu}  torch {torch.__version__}")

    model, info = load(args.checkpoint, dev, args.random_weights)
    params = sum(p.numel() for p in model.parameters())
    t5 = sum(p.numel() for n, p in model.named_parameters() if "hf_model" in n)
    step, check = make_step(model, dev)
    record["model"] = {"params": params, "params_t5": t5, "params_without_t5": params - t5, **info, "check": check, "runs": []}
    print(f"Octo-Base: {(params - t5) / 1e6:.1f}M + T5 {t5 / 1e6:.1f}M parameters, "
          f"missing keys {info['missing_keys']}, skipped {info['skipped_keys']}, "
          f"sample_head vs predict_action max diff {check['max_abs_diff_vs_predict_action']:.2e}")

    if args.timeline:
        tl = importlib.import_module("timeline")
        record["timeline"] = tl.capture(step, lm.runner(step, "graph"), "octo-base-b1", out, gpu, peaks)
    elif args.profile:
        kp = importlib.import_module("kernel_profile")
        from torch.profiler import ProfilerActivity, profile, record_function
        fn = lm.runner(step, "graph")
        with torch.inference_mode():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(10):
                    with record_function("forward"):
                        fn()
                        torch.cuda.synchronize()
        trace = out / "trace-octo-base-b1.json"
        prof.export_chrome_trace(str(trace))
        s = kp.summarize(trace, 10, 1, torch.cuda.get_device_properties(0).multi_processor_count)
        record["profile"] = s
        share = ", ".join(f"{a} {b:.0f}%" for a, b in s["share_by_category_pct"].items())
        print(f"  one step: GPU busy {s['gpu_busy_ms']:.2f} ms  {share}")
    else:
        for mode in args.modes:
            t = ve.time_batch(lm.runner(step, mode), warmup, iters)
            record["model"]["runs"].append({"mode": mode, "batch": 1, **t})
            print(f"  {mode:>5}: median {t['median_ms']:8.3f} ms  p95 {t['p95_ms']:8.3f} ms  min {t['min_ms']:8.3f} ms")

    record["nvidia_smi_after"] = ve.nvidia_smi()
    name = "timeline-summary" if args.timeline else "profile-summary" if args.profile else f"{slug}{'-quick' if args.quick else ''}"
    (out / f"{name}.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved {out / (name + '.json')}")


if __name__ == "__main__":
    main()
