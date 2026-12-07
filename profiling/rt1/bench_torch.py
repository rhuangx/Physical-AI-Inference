"""Time and profile RT-1 at batch 1 in PyTorch, split by model block.

RT-1 was released in TensorFlow. This builds it with maruya24/pytorch_robotics_transformer (pinned by run_torch.sh),
a line-by-line PyTorch translation of Google's robotics_transformer code: FiLM EfficientNet-B3, TokenLearner and the
8-layer transformer, at rt1main's configuration (11 action tokens, six-frame history). The weights are random in the
real shapes, FP32 with TF32 matrix math, as the released checkpoint runs.

One step is what the released inference code does once the six-frame history is full: encode the newest camera frame
(resized from 256 x 320 to 300 x 300, as Google's encoder does), keep the other five frames' tokens from the policy
state, then run the transformer 11 times over 114 tokens, once per action token, and detokenize. The port's forward()
decides on GPU values in Python and keeps its attention mask in CPU memory, which a CUDA graph cannot capture, so the
step runs through steady_step() below: the port's own modules with the indices of the full-history case fixed. The
script checks that it predicts the same action tokens as the port's forward().

Schedules:
    released     11 transformer passes over 114 tokens, one per action token (what the released code does)
    single-pass  one pass over the same 114 tokens. Every pass sees the same input, so it must give the same 11 tokens:
                 the script asserts it

Model blocks (BLOCKS below) are marked with NVTX ranges for Nsight and profiler ranges "block:<name>" for the
kernel timeline, so every kernel is attributed by where it ran, not by its name.

Modes:
    python profiling/rt1/bench_torch.py --src DIR [--quick]     # eager and CUDA-graph timing, both schedules, memory
    python profiling/rt1/bench_torch.py --src DIR --profile     # kernel profile of one step (../vision_encoders/kernel_profile.py)
    python profiling/rt1/bench_torch.py --src DIR --timeline    # kernel timeline of one step, with blocks (../vision_encoders/timeline.py)
    python profiling/rt1/bench_torch.py --src DIR --ncu-step    # under ncu: warm up, then one eager step with NVTX block ranges
    python profiling/rt1/bench_torch.py --src DIR --nsys-steps 20  # under nsys: eager steps with NVTX block ranges
    python profiling/rt1/bench_torch.py --src DIR --dry-run     # CPU: build, check tokens, single-pass assert, block ranges
DIR is the folder that holds the pytorch_robotics_transformer checkout.
"""

import argparse
import contextlib
import importlib
import importlib.util
import json
import platform
import re
import sys
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "common"))
import measure  # noqa: E402

# ---------------------------------------------------------------- model blocks
# Named as in the building-block notes. Every VLA note keeps all five legend entries, empty ones included.
BLOCKS = OrderedDict([
    ("vision_encoder", "resize of the new frame, FiLM EfficientNet-B3 and TokenLearner"),
    ("language_model", "the 8-layer transformer over 114 tokens in all 11 passes, with its token, position and "
                       "action-slot embeddings"),
    ("diffusion", "none: RT-1 has no diffusion or flow-matching action head"),
    ("other", "the 512 -> 256 output layer, argmax and slicing, state shifting and detokenizing"),
])
# FLOPs per step and block for the released schedule, from section 2.1 of the RT-1 note: 3.38 G EfficientNet and
# 0.006 G TokenLearner, 11 x (4.85 - 0.03) G transformer passes without the output layer, 11 x 0.03 G output layer.
# The port's symmetric padding gives a 10 x 10 last feature map (Google's: 9 x 9), slightly more encoder work.
BLOCK_FLOPS = {"vision_encoder": 3.39e9, "language_model": 53.0e9, "diffusion": 0.0, "other": 0.33e9}

# Peak FLOP/s and DRAM bandwidth per GPU, and the precision each peak assumes.
PEAKS = {"A100": (156e12, 2039e9, "dense TF32"), "RTX 4090": (82.6e12, 1008e9, "dense TF32"),
         "Thor": (258e12, 273e9, "dense BF16, the series' Thor entry (TF32 is lower)")}
T = 6                                                  # frames of history
NVTX = {"on": True}


@contextlib.contextmanager
def block(name):
    """NVTX range for Nsight and a profiler range for the timeline, both named after the model block."""
    pushed = False
    if NVTX["on"] and torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        pushed = True
    with torch.profiler.record_function(f"block:{name}"):
        yield
    if pushed:
        torch.cuda.nvtx.range_pop()


def hook_block(module, name, parent):
    """Put a submodule in its own block although its parent block calls it (the output layer inside the
    transformer). The profiler range nests, and the timeline takes the innermost. The NVTX range replaces the parent's
    for the submodule's duration, so each kernel has exactly one block on the NVTX stack, as ncu's --nvtx-include
    filters by any range on the stack."""
    stack = []

    def pre(_m, _inp):
        if NVTX["on"] and torch.cuda.is_available():
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push(name)
        rf = torch.profiler.record_function(f"block:{name}")
        rf.__enter__()
        stack.append(rf)

    def post(_m, _inp, _out):
        stack.pop().__exit__(None, None, None)
        if NVTX["on"] and torch.cuda.is_available():
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push(parent)
    module.register_forward_pre_hook(pre)
    module.register_forward_hook(post)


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
    hook_block(net._transformer._output_tokens, "other", parent="language_model")
    return net


def weight_bytes(net):
    """Parameter and buffer bytes per block."""
    nbytes = lambda m: sum(t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers()))
    out_layer = nbytes(net._transformer._output_tokens)
    vision = nbytes(net._image_tokenizer)
    total = nbytes(net)
    return {"vision_encoder": vision, "language_model": total - vision - out_layer, "other": out_layer, "total": total}


def preprocess(image):
    """uint8 [b, 3, 256, 320] -> float [b, 3, 300, 300] in [0, 1], the resize Google's encoder does first."""
    return F.interpolate(image.float() / 255.0, size=(300, 300), mode="bilinear", align_corners=False)


def steady_step(net, image, emb, state, single_pass=False):
    """One inference step with a full six-frame history, using the port's modules with fixed indices.
    Returns the 11 action tokens. single_pass runs the transformer once and reads all 11 logits from that pass."""
    n_img, n_act = net._tokens_per_context_image, net._tokens_per_action
    b = image.shape[0]
    start = -1 + n_img + (T - 1) * (n_img + n_act)     # the transformer predicts the next token
    with block("vision_encoder"):
        new = net._image_tokenizer(preprocess(image).unsqueeze(1), context=emb[:, None])
    with block("other"):
        ctx = torch.cat([state["context_image_tokens"][:, 1:], new], dim=1)
        act = torch.roll(state["action_tokens"], -1, 1)
    tokens = []
    for k in range(1 if single_pass else n_act):
        with block("language_model"):
            out = net._transformer_call(ctx, act, batch_size=b, attention_mask=net._default_attention_mask)
        with block("other"):
            if single_pass:
                tokens.append(torch.argmax(out[:, start:start + n_act, :], dim=-1).to(act.dtype))
            else:
                tok = torch.argmax(out[:, start + k:start + k + 1, :], dim=-1).to(act.dtype)
                tokens.append(tok)
                flat, i = act.reshape(b, -1), (T - 1) * n_act + k
                act = torch.cat([flat[:, :i], tok, flat[:, i + 1:]], dim=1).view_as(act)
    with block("other"):
        tokens = torch.cat(tokens, dim=1)
        net._action_tokenizer.detokenize(tokens)
    return tokens


def make_steps(net, dev):
    """Zero-argument steps for both schedules on a full history, plus checks against the port's forward()."""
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
        single = steady_step(net, frames[T], emb, full, single_pass=True)
        _, after = net({"image": preprocess(frames[T]), "natural_language_embedding": emb}, network_state=state)
        theirs = after["action_tokens"][:, T - 1]
    assert torch.equal(single, ours), f"single pass {single.tolist()} != 11 passes {ours.tolist()}"
    check = {"tokens_match_forward": int((ours == theirs).sum()), "tokens": int(ours.numel()),
             "single_pass_equals_11_passes": True, "seq_idx_before": int(full["seq_idx"][0])}
    image = frames[T]
    return {"released": lambda: steady_step(net, image, emb, full),
            "single-pass": lambda: steady_step(net, image, emb, full, single_pass=True)}, check


def block_cpu_ops(step):
    """Dry run: CPU ops recorded inside each block range, to check that every block range is opened."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        step()
    counts = defaultdict(int)
    for e in prof.events():
        if e.name.startswith("block:"):
            counts[e.name[len("block:"):]] += 1
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="folder holding the pytorch_robotics_transformer checkout")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 warmup and 5 timed runs")
    ap.add_argument("--profile", action="store_true", help="kernel profile of one released step instead")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one released step, with blocks, instead")
    ap.add_argument("--ncu-step", action="store_true", help="for ncu: warm up without NVTX, then one eager step with it")
    ap.add_argument("--nsys-steps", type=int, default=0, help="for nsys: this many eager steps with NVTX block ranges")
    ap.add_argument("--dry-run", action="store_true", help="CPU only: build, token checks, block ranges, a few timed steps")
    ap.add_argument("--modes", nargs="+", default=["graph", "eager"], choices=["graph", "eager"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.src))

    if args.dry_run:
        dev = torch.device("cpu")
        torch.manual_seed(0)
        net = build(dev)
        steps, check = make_steps(net, dev)
        print(f"RT-1: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, weights {weight_bytes(net)}")
        print(f"checks: {check}")
        with torch.inference_mode():
            for name, step in steps.items():
                print(f"  {name}: block ranges {block_cpu_ops(step)}")
                t = measure.timed_loop(step, 1, 3, measure.wall_timer(), sample=False)
                print(f"  {name}: CPU median {t['median_ms']:.0f} ms over {t['iters']} steps")
        return

    sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
    spec = importlib.util.spec_from_file_location("ve_bench", ROOT / "profiling" / "vision_encoders" / "bench.py")
    ve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ve)
    spec = importlib.util.spec_from_file_location("lm_bench", ROOT / "profiling" / "language_models" / "bench.py")
    lm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lm)

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU (or --dry-run)."
    torch.backends.cuda.matmul.allow_tf32 = True      # FP32 weights, TF32 matrix math
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    net = build(dev)
    steps, check = make_steps(net, dev)

    if args.ncu_step or args.nsys_steps:
        step = steps["released"]
        NVTX["on"] = False
        with torch.inference_mode():
            for _ in range(args.warmup):
                step()
            torch.cuda.synchronize()
            NVTX["on"] = True
            for _ in range(1 if args.ncu_step else args.nsys_steps):
                step()
            torch.cuda.synchronize()
        print("profiled step(s) done")
        return

    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = args.out or ROOT / "results" / "rt-1" / "torch" / slug
    out.mkdir(parents=True, exist_ok=True)
    key = next((k for k in PEAKS if k in gpu), None)
    peaks = PEAKS.get(key, (None, None, None))
    record = {"gpu": gpu, "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": peaks[2]},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "timestamp": datetime.now(timezone.utc).isoformat(), "quick": args.quick, "dtype": "float32, TF32 matmul",
                      "warmup": warmup, "iters": iters, "host_cpu": ve.host_cpu(), "git": ve.git_state(),
                      "weights": "random, rt1main's shapes"},
              "blocks": {"description": dict(BLOCKS), "flops": BLOCK_FLOPS},
              "nvidia_smi_before": ve.nvidia_smi()}
    print(f"GPU: {gpu}  torch {torch.__version__}")
    params = sum(p.numel() for p in net.parameters())
    record["model"] = {"params": params, "weight_bytes": weight_bytes(net), "check": check, "runs": []}
    print(f"RT-1: {params / 1e6:.1f}M parameters, steady_step vs forward(): {check['tokens_match_forward']} of "
          f"{check['tokens']} tokens match, single pass equals 11 passes")

    if args.timeline:
        tl = importlib.import_module("timeline")
        record["timeline"] = tl.capture(steps["released"], lm.runner(steps["released"], "graph"), "rt1-b1", out, gpu,
                                        peaks[:2], blocks=True)
    elif args.profile:
        kp = importlib.import_module("kernel_profile")
        from torch.profiler import ProfilerActivity, profile, record_function
        fn = lm.runner(steps["released"], "graph")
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
        for schedule, step in steps.items():
            for mode in args.modes:
                t = ve.time_batch(lm.runner(step, mode), warmup, iters)
                free, total = torch.cuda.mem_get_info()
                t["device_used_bytes"] = total - free          # includes the CUDA context and allocator cache
                record["model"]["runs"].append({"schedule": schedule, "mode": mode, "batch": 1, **t})
                print(f"  {schedule:>11} {mode:>5}: median {t['median_ms']:8.3f} ms  p95 {t['p95_ms']:8.3f}  "
                      f"p99 {t['p99_ms']:8.3f}  min {t['min_ms']:8.3f}  peak alloc {t['peak_allocated_bytes'] / 1e6:.0f} MB")

    record["nvidia_smi_after"] = ve.nvidia_smi()
    name = "timeline-summary" if args.timeline else "profile-summary" if args.profile else f"{slug}{'-quick' if args.quick else ''}"
    (out / f"{name}.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved {out / (name + '.json')}")


if __name__ == "__main__":
    main()
