"""Time and profile RT-1 at batch 1 in PyTorch.

RT-1 was released in TensorFlow. This builds it with maruya24/pytorch_robotics_transformer (pinned by run_torch.sh),
a line-by-line PyTorch translation of Google's robotics_transformer code: FiLM EfficientNet-B3, TokenLearner and the
8-layer transformer, at rt1main's configuration (11 action tokens, six-frame history). The weights are random in the
real shapes, FP32 with TF32 matrix math, as the released checkpoint runs.

One step is what the released inference code does once the six-frame history is full: encode the newest camera frame
(resized from 256 x 320 to 300 x 300, as Google's encoder does), keep the other five frames' tokens from the policy
state, then run the transformer 11 times over 114 tokens, once per action token. The port's forward() decides on GPU
values in Python and keeps its attention mask in CPU memory, which a CUDA graph cannot capture, so the step runs
through steady_step() below: the port's own modules with the indices of the full-history case fixed. The script
checks that it predicts the same action tokens as the port's forward().

Modes (like the other notes' benches):
    python profiling/rt1/bench_torch.py --src DIR [--quick]     # eager and CUDA-graph timing
    python profiling/rt1/bench_torch.py --src DIR --profile     # kernel profile of one step (../vision_encoders/kernel_profile.py)
    python profiling/rt1/bench_torch.py --src DIR --timeline    # kernel timeline of one step (../vision_encoders/timeline.py)
DIR is the folder that holds the pytorch_robotics_transformer checkout.
"""

import argparse
import importlib
import importlib.util
import json
import platform
import re
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
_spec = importlib.util.spec_from_file_location("ve_bench", ROOT / "profiling" / "vision_encoders" / "bench.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
_spec = importlib.util.spec_from_file_location("lm_bench", ROOT / "profiling" / "language_models" / "bench.py")
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)

# Dense TF32 Tensor Core peak (FLOP/s) and DRAM bandwidth (bytes/s): FP32 weights with TF32 matrix math.
TF32_PEAKS = {"A100": (156e12, 2039e9), "RTX 4090": (82.6e12, 1008e9)}
T = 6                                                  # frames of history


def build(dev):
    """rt1main's configuration: 8 layers, 8 heads of 128, width 512, 256 bins, 11 action tokens."""
    from gym import spaces
    from pytorch_robotics_transformer import transformer_network as tn
    from pytorch_robotics_transformer.film_efficientnet import pretrained_efficientnet_encoder as pe

    init = pe.EfficientNetEncoder.__init__
    def random_weights(self, *a, **k):            # random weights in the real shapes, no ImageNet download
        k["weights"] = None
        init(self, *a, **k)
    pe.EfficientNetEncoder.__init__ = random_weights

    obs_space = spaces.Dict({"image": spaces.Box(0.0, 1.0, (3, 300, 300), np.float32),
                             "natural_language_embedding": spaces.Box(-np.inf, np.inf, (512,), np.float32)})
    box = lambda n: spaces.Box(-1.0, 1.0, (n,), np.float32)
    act_space = spaces.Dict(OrderedDict([("terminate_episode", spaces.Discrete(3)), ("world_vector", box(3)),
                                         ("rotation_delta", box(3)), ("gripper_closedness_action", box(1)),
                                         ("base_displacement_vertical_rotation", box(1)),
                                         ("base_displacement_vector", box(2))]))
    net = tn.TransformerNetwork(obs_space, act_space, vocab_size=256, token_embedding_size=512, num_layers=8,
                                layer_size=128, num_heads=8, feed_forward_size=512, dropout_rate=0.1,
                                time_sequence_length=T, crop_size=236, use_token_learner=True)
    net = net.to(dev).eval()
    net._default_attention_mask = net._default_attention_mask.to(dev)
    tn.preprocessors.convert_dtype_and_crop_images = lambda images: images   # inputs arrive preprocessed, no random crop
    return net


def preprocess(image):
    """uint8 [b, 3, 256, 320] -> float [b, 3, 300, 300] in [0, 1], the resize Google's encoder does first."""
    return F.interpolate(image.float() / 255.0, size=(300, 300), mode="bilinear", align_corners=False)


def steady_step(net, image, emb, state):
    """One inference step with a full six-frame history, using the port's modules with fixed indices."""
    n_img, n_act = net._tokens_per_context_image, net._tokens_per_action
    start = -1 + n_img + (T - 1) * (n_img + n_act)     # the transformer predicts the next token
    new = net._image_tokenizer(preprocess(image).unsqueeze(1), context=emb[:, None])
    ctx = torch.cat([state["context_image_tokens"][:, 1:], new], dim=1)
    act = torch.roll(state["action_tokens"], -1, 1)
    tokens = []
    for k in range(n_act):
        tok, _ = net._transformer_call_and_slice(ctx, act, attention_mask=net._default_attention_mask,
                                                 batch_size=image.shape[0], slice_start=start + k)
        tok = tok.to(act.dtype)
        tokens.append(tok)
        flat, i = act.reshape(act.shape[0], -1), (T - 1) * n_act + k
        act = torch.cat([flat[:, :i], tok, flat[:, i + 1:]], dim=1).view_as(act)
    return torch.cat(tokens, dim=1)


def make_step(net, dev):
    """A zero-argument step on a full history, plus a check against the port's forward()."""
    g = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (T + 1, 1, 3, 256, 320), dtype=torch.uint8, generator=g).to(dev)
    emb = torch.randn((1, 512), generator=g).to(dev)
    state = {"context_image_tokens": torch.zeros((1, T, net._tokens_per_context_image, 512), device=dev),
             "action_tokens": torch.zeros((1, T, net._tokens_per_action), dtype=torch.long, device=dev),
             "seq_idx": torch.zeros((1,), dtype=torch.long, device=dev)}
    with torch.inference_mode():
        for i in range(T):                              # fill the history with the port's own forward()
            _, state = net({"image": preprocess(frames[i]), "natural_language_embedding": emb}, network_state=state)
            state["seq_idx"] = state["seq_idx"].reshape(1)   # forward() returns it 0-dim, which its next call cannot index
        full = {k: v.clone() for k, v in state.items()}
        ours = steady_step(net, frames[T], emb, full)
        _, after = net({"image": preprocess(frames[T]), "natural_language_embedding": emb}, network_state=state)
        theirs = after["action_tokens"][:, T - 1]
    check = {"tokens_match": int((ours == theirs).sum()), "tokens": int(ours.numel()),
             "seq_idx_before": int(full["seq_idx"][0])}
    image = frames[T]
    return (lambda: steady_step(net, image, emb, full)), check


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder holding the pytorch_robotics_transformer checkout")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 warmup and 5 timed runs")
    ap.add_argument("--profile", action="store_true", help="kernel profile of one step instead")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one step instead")
    ap.add_argument("--modes", nargs="+", default=["graph", "eager"], choices=["graph", "eager"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.src))

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    torch.backends.cuda.matmul.allow_tf32 = True      # FP32 weights, TF32 matrix math
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    dev = torch.device("cuda")
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    gpu = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = args.out or ROOT / "results" / "rt-1" / "torch" / slug
    out.mkdir(parents=True, exist_ok=True)
    key = next((k for k in TF32_PEAKS if k in gpu), None)
    peaks = TF32_PEAKS.get(key, (None, None))
    record = {"gpu": gpu, "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense TF32"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "timestamp": datetime.now(timezone.utc).isoformat(), "quick": args.quick, "dtype": "float32, TF32 matmul",
                      "warmup": warmup, "iters": iters, "host_cpu": ve.host_cpu(), "git": ve.git_state(),
                      "weights": "random, rt1main's shapes"},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu}  torch {torch.__version__}")

    net = build(dev)
    params = sum(p.numel() for p in net.parameters())
    step, check = make_step(net, dev)
    record["model"] = {"params": params, "check": check, "runs": []}
    print(f"RT-1: {params / 1e6:.1f}M parameters, steady_step vs forward(): {check['tokens_match']} of {check['tokens']} tokens match")

    if args.timeline:
        tl = importlib.import_module("timeline")
        record["timeline"] = tl.capture(step, lm.runner(step, "graph"), "rt1-b1", out, gpu, peaks)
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
        trace = out / "trace-rt1-b1.json"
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
