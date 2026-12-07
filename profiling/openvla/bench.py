"""Time OpenVLA and OpenVLA-OFT at batch 1 in PyTorch, and record every kernel of one step.

Both run the released weights in BF16 through the released modeling code (openvla/openvla-7b's modeling_prismatic.py,
pinned by run.sh) and stock transformers. One step starts with the normalized frames and the prompt on the GPU:

    openvla  DINOv2, SigLIP and the projector on one frame, a Llama 2 prefill over 275 tokens, 6 decode steps
    oft      the same encoders on two frames, the robot state's MLP, one Llama 2 pass over 589 tokens with attention both
             ways, and the MLP action head, for 8 actions

generate() and predict_action() move data to the CPU between passes, which a CUDA graph cannot capture, so the steps
below call the same modules in the same order. No token is padded, so no attention mask is passed: the released code
drops it too, and attention runs as a fused kernel. OpenVLA's tokens are checked against generate() on every run.
OFT's fork of transformers differs from the stock one only in is_causal=False, which two_way() sets.

Each kernel is labelled with the part of the step it belongs to: vision (encoders and projectors), prefill, decode, and
action (the output layer and argmax that pick a token, or OFT's action head).

Modes:
    python profiling/openvla/bench.py --code DIR --openvla DIR --oft DIR [--quick]    # eager and CUDA-graph timing
    python profiling/openvla/bench.py --code DIR --openvla DIR --oft DIR --timeline   # kernel timeline of one step
    python profiling/openvla/bench.py --code DIR --dry-run                            # CPU, 2 Llama layers, random weights
"""

import argparse
import contextlib
import gc
import importlib
import importlib.util
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from torch.profiler import record_function
from transformers import AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
_spec = importlib.util.spec_from_file_location("ve_bench", ROOT / "profiling" / "vision_encoders" / "bench.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
_spec = importlib.util.spec_from_file_location("lm_bench", ROOT / "profiling" / "language_models" / "bench.py")
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)

PROMPT = "In: What action should the robot take to pick up the apple?\nOut:"
EMPTY, STOP = 29871, 2                              # the empty token the released code adds after the prompt, and </s>
ACTION_DIM, CHUNK, STATE_DIM, WIDTH = 7, 8, 8, 4096
TOKENS = {"openvla": 275, "oft": 589}


def block(name):
    return record_function(f"block:{name}")


@contextlib.contextmanager
def two_way():
    """Attention both ways: what OFT's fork of transformers changes in Llama's attention."""
    sdpa = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = lambda *a, **kw: sdpa(*a, **{**kw, "is_causal": False})
    try:
        yield
    finally:
        F.scaled_dot_product_attention = sdpa


class StateProjector(nn.Module):
    """OFT's ProprioProjector, with the released module names."""

    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(STATE_DIM, WIDTH), nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class ResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.ReLU())

    def forward(self, x):
        return self.ffn(x) + x


class ActionMLP(nn.Module):
    """The MLPResNet inside OFT's L1RegressionActionHead, with the released module names."""

    def __init__(self):
        super().__init__()
        self.layer_norm1, self.fc1 = nn.LayerNorm(WIDTH * ACTION_DIM), nn.Linear(WIDTH * ACTION_DIM, WIDTH)
        self.mlp_resnet_blocks = nn.ModuleList(ResBlock() for _ in range(2))
        self.layer_norm2, self.fc2 = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, ACTION_DIM)

    def forward(self, x):
        x = F.relu(self.fc1(self.layer_norm1(x)))
        for b in self.mlp_resnet_blocks:
            x = b(x)
        return self.fc2(self.layer_norm2(x))


class ActionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ActionMLP()

    def forward(self, x):
        return self.model(x.reshape(1, CHUNK, WIDTH * ACTION_DIM))


def load_part(module, checkpoint, pattern):
    """Load one of OFT's separate .pt files (saved from DDP, so its names start with "module."). Every name must match."""
    state = torch.load(next(Path(checkpoint).glob(pattern)), map_location="cpu", weights_only=True)
    module.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})


def load(name, args, dev, dtype):
    cls = get_class_from_dynamic_module("modeling_prismatic.OpenVLAForActionPrediction", str(args.code))
    if args.dry_run:
        config = cls.config_class.from_pretrained(args.code)
        config.text_config.num_hidden_layers = 2
        model = cls._from_config(config, attn_implementation="sdpa", torch_dtype=dtype)
    else:
        model = cls.from_pretrained(getattr(args, name), torch_dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True)
    assert model.language_model.config._attn_implementation == "sdpa"
    parts = []
    if name == "oft":
        parts = [StateProjector(), ActionHead()]
        if not args.dry_run:
            load_part(parts[0], args.oft, "proprio_projector--*.pt")
            load_part(parts[1], args.oft, "action_head--*.pt")
    return [m.to(dev, dtype).eval() for m in (model, *parts)]


def prompt_ids(code, dev):
    return torch.tensor([AutoTokenizer.from_pretrained(code)(PROMPT).input_ids + [EMPTY]], device=dev)


def frames(n, dev, dtype):
    """n camera frames, each normalized once for DINOv2 and once for SigLIP, as 6 channels."""
    g = torch.Generator().manual_seed(0)
    return [torch.randn(1, 6, 224, 224, generator=g).to(dev, dtype) for _ in range(n)]


def openvla_step(model, ids, frame):
    llama, head = model.language_model.model, model.language_model.lm_head

    def pick(hidden):                               # every position gets its logits in FP32, as in the released code
        with block("action"):
            return head(hidden).float()[:, -1].argmax(-1, keepdim=True)

    def step():
        with block("vision"):
            image = model.projector(model.vision_backbone(frame))
        with block("prefill"):
            text = llama.embed_tokens(ids)
            out = llama(inputs_embeds=torch.cat([text[:, :1], image, text[:, 1:]], 1), use_cache=True)
        tokens = [pick(out.last_hidden_state)]
        for _ in range(ACTION_DIM - 1):
            with block("decode"):
                out = llama(input_ids=tokens[-1], past_key_values=out.past_key_values, use_cache=True)
            tokens.append(pick(out.last_hidden_state))
        return torch.cat(tokens, 1)

    return step, ids.shape[1] + 256


def oft_step(model, state_mlp, action_head, ids, views, state):
    llama, head = model.language_model.model, model.language_model.lm_head
    n_prompt = ids.shape[1] - 1
    slots = torch.ones((1, ACTION_DIM * CHUNK), dtype=ids.dtype, device=ids.device)
    ids = torch.cat([ids, slots, torch.full((1, 1), STOP, dtype=ids.dtype, device=ids.device)], 1)
    keep = torch.ones_like(ids, dtype=torch.bool)   # the action slots' embeddings are set to zero
    keep[:, 1 + n_prompt:-1] = False
    keep = keep[..., None]
    first = 256 * len(views) + 1 + n_prompt         # the released code reads each slot's action one position early

    def step():
        with block("vision"):
            image = model.projector(torch.cat([model.vision_backbone(v) for v in views], 1))
            image = torch.cat([image, state_mlp(state)[:, None]], 1)
        with block("prefill"), two_way():
            text = llama.embed_tokens(ids) * keep
            hidden = llama(inputs_embeds=torch.cat([text[:, :1], image, text[:, 1:]], 1), use_cache=True).last_hidden_state
            head(hidden).float()                    # the released code computes these logits and never uses them
        with block("action"):
            return action_head(hidden[:, first:first + ACTION_DIM * CHUNK])

    return step, ids.shape[1] + 256 * len(views) + 1


def make_step(name, args, dev, dtype):
    model, *parts = load(name, args, dev, dtype)
    ids = prompt_ids(args.code, dev)
    info = {"params": sum(p.numel() for m in (model, *parts) for p in m.parameters())}
    with torch.inference_mode():
        if name == "openvla":
            frame = frames(1, dev, dtype)[0]
            step, info["tokens"] = openvla_step(model, ids, frame)
            ref = model.generate(ids, pixel_values=frame, attention_mask=torch.ones_like(ids), max_new_tokens=ACTION_DIM,
                                 do_sample=False)[:, ids.shape[1]:]
            ours = step()[:, :ref.shape[1]]         # generate() stops early if it picks </s>
            info.update(tokens_out=ours.tolist(), matches_generate=bool((ours == ref).all()))
            assert info["matches_generate"], f"step gives {ours.tolist()}, generate() {ref.tolist()}"
        else:
            g = torch.Generator().manual_seed(1)
            state = torch.rand(1, STATE_DIM, generator=g).to(dev, dtype)
            step, info["tokens"] = oft_step(model, *parts, ids, frames(2, dev, dtype), state)
            out = step()
            assert out.shape == (1, CHUNK, ACTION_DIM) and out.isfinite().all()
    assert info["tokens"] == TOKENS[name], f"{name} reads {info['tokens']} tokens, section 2 counts {TOKENS[name]}"
    return step, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, type=Path, help="openvla-7b's modeling code, config and tokenizer")
    ap.add_argument("--openvla", type=Path, help="openvla-7b checkpoint")
    ap.add_argument("--oft", type=Path, help="OpenVLA-OFT checkpoint")
    ap.add_argument("--models", nargs="+", default=["openvla", "oft"], choices=["openvla", "oft"])
    ap.add_argument("--modes", nargs="+", default=["graph", "eager"], choices=["graph", "eager"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 warmup and 5 timed runs")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one step instead")
    ap.add_argument("--dry-run", action="store_true", help="CPU check of both steps, no timing")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.dry_run:
        for name in args.models:
            torch.manual_seed(0)
            print(name, make_step(name, args, torch.device("cpu"), torch.float32)[1])
        return

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    dev = torch.device("cuda")
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    gpu = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = args.out or ROOT / "results" / "openvla" / slug
    out.mkdir(parents=True, exist_ok=True)
    key, peaks = ve.gpu_peaks(gpu)
    record = {"gpu": gpu, "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense BF16"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "transformers": transformers.__version__, "timestamp": datetime.now(timezone.utc).isoformat(),
                      "quick": args.quick, "dtype": "bfloat16", "warmup": warmup, "iters": iters,
                      "host_cpu": ve.host_cpu(), "git": ve.git_state()},
              "nvidia_smi_before": ve.nvidia_smi(), "models": {}}
    print(f"GPU: {gpu}  torch {torch.__version__}")
    name = "timeline-summary" if args.timeline else f"{slug}{'-quick' if args.quick else ''}"

    for m in args.models:
        step, info = make_step(m, args, dev, torch.bfloat16)
        record["models"][m] = {**info, "runs": []}
        print(f"{m}: {info['params'] / 1e9:.2f}B parameters, {info['tokens']} tokens into Llama 2")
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
        del step                                                             # both models do not fit in 24 GB together
        gc.collect()
        torch.cuda.empty_cache()
    print(f"\nSaved {out / (name + '.json')}")


if __name__ == "__main__":
    main()
