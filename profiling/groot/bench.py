"""Time GR00T N1.7 at batch 1 in PyTorch, and record every kernel of one step.

Runs NVIDIA's released code (pinned by run.sh) with the released checkpoint fine-tuned on LIBERO, in BF16 as the released
policy does. One step starts with two normalized 256 x 256 images, the tokenized prompt and the robot state on the GPU: the
ViT on both images, 16 language model layers over 141 tokens, the 4 refining layers, and 4 denoising steps of the diffusion
transformer for a chunk of 40 actions.

The checkpoint holds all the weights. The released constructor still downloads the gated Cosmos-Reason2-2B first, only to
overwrite it, so load() builds the same model from Qwen3-VL-2B's open config, which is identical.

The released forward reads token counts, image sizes and masks back to the CPU, which a CUDA graph cannot capture. backbone()
calls the same modules in the same order with those fixed for the prompt. Every run checks its actions against the released
get_action. torch.compile is off, as in the other notes, and attention is PyTorch's fused one.

Each kernel is labelled with the part of the step it belongs to: vision (the ViT and its mergers), prefill (the language
model and its unused output layer), or action (the refining layers and the denoising steps).

Modes:
    python profiling/groot/bench.py --code DIR --checkpoint DIR --qwen DIR [--quick]     # eager and CUDA-graph timing
    python profiling/groot/bench.py --code DIR --checkpoint DIR --qwen DIR --timeline    # kernel timeline of one step
"""

import argparse
import importlib
import importlib.util
import json
import platform
import re
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file
from torch.profiler import record_function
from transformers import AutoConfig, AutoTokenizer, BatchFeature, Qwen3VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "vision_encoders"))
_spec = importlib.util.spec_from_file_location("ve_bench", ROOT / "profiling" / "vision_encoders" / "bench.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
_spec = importlib.util.spec_from_file_location("lm_bench", ROOT / "profiling" / "language_models" / "bench.py")
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)

IMAGES, GRID, TOKENS = 2, 16, 141                   # section 2 counts 141 tokens: 64 per image and 13 of text
IMAGE = "<|vision_start|>" + "<|image_pad|>" * (GRID // 2) ** 2 + "<|vision_end|>"


def block(name):
    return record_function(f"block:{name}")


class Model(torch.nn.Module):
    def __init__(self, backbone, action_head):
        super().__init__()
        self.backbone, self.action_head = backbone, action_head


def load(args, dev):
    for name in ("gr00t.model", "gr00t.model.gr00t_n1d7"):      # their __init__ files import the training pipeline
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [str(args.code / name.replace(".", "/"))]
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
    from gr00t.model.modules import qwen3_backbone
    config = Gr00tN1d7Config.from_pretrained(args.checkpoint)
    qwen = AutoConfig.from_pretrained(args.qwen)
    released = Qwen3VLForConditionalGeneration.from_pretrained
    Qwen3VLForConditionalGeneration.from_pretrained = classmethod(lambda cls, name, **kw: cls._from_config(qwen, attn_implementation="sdpa"))
    try:
        backbone = qwen3_backbone.Qwen3Backbone(model_name=config.model_name, select_layer=config.select_layer, use_flash_attention=False,
                                                reproject_vision=config.reproject_vision)
    finally:
        Qwen3VLForConditionalGeneration.from_pretrained = released
    model = Model(backbone, Gr00tN1d7ActionHead(config))
    state = {}
    for f in sorted(args.checkpoint.glob("*.safetensors")):
        state.update(load_file(f))
    model.load_state_dict(state)                    # every name must match
    return model.to(dev, torch.bfloat16).eval(), config


def make_step(model, config, args, dev):
    g = torch.Generator().manual_seed(0)
    qwen, visual, text = model.backbone.model, model.backbone.model.model.visual, model.backbone.model.model.language_model
    tok = AutoTokenizer.from_pretrained(args.qwen)
    ids = tok(f"<|im_start|>user\n{IMAGE * IMAGES}pick up the apple<|im_end|>\n", return_tensors="pt").input_ids
    assert ids.shape[1] == TOKENS, f"{ids.shape[1]} tokens, section 2 counts {TOKENS}"
    grid = torch.tensor([[1, GRID, GRID]] * IMAGES)
    pixels = (torch.rand(IMAGES * GRID * GRID, 3 * 2 * 16 * 16, generator=g) * 2 - 1).to(dev, torch.bfloat16)
    image_mask = ids == qwen.config.image_token_id
    inputs = {"input_ids": ids.to(dev), "attention_mask": torch.ones_like(ids).to(dev), "pixel_values": pixels, "image_grid_thw": grid.to(dev)}
    robot = json.loads((args.checkpoint / "embodiment_id.json").read_text())["libero_sim"]
    state = torch.zeros(1, config.state_history_length, config.max_state_dim)
    state[..., :8] = torch.rand(1, 1, 8, generator=g) * 2 - 1
    action_in = BatchFeature({"state": state.to(dev, torch.bfloat16), "embodiment_id": torch.tensor([robot], device=dev)})

    # fixed for this prompt and these image sizes
    with torch.inference_mode():
        where = image_mask[0].nonzero()[:, 0].to(dev)
        positions = qwen.model.get_rope_index(inputs["input_ids"], inputs["image_grid_thw"], None, attention_mask=inputs["attention_mask"])[0]
        patch_positions = visual.fast_pos_embed_interpolate(inputs["image_grid_thw"])
        rotary = visual.rot_pos_emb(inputs["image_grid_thw"])
        rotary = torch.cat((rotary, rotary), dim=-1)
        rotary = (rotary.cos(), rotary.sin())
        mask, image_mask = torch.ones_like(ids, dtype=torch.bool).to(dev), image_mask.to(dev)
    lengths = torch.arange(IMAGES + 1, dtype=torch.int32) * GRID * GRID                # on the CPU, where it is read

    def add_image_features(hidden, _, features):    # the released one finds the image positions from a mask
        return hidden.index_add(1, where, features[None].to(hidden.dtype))

    last = {}                                       # GR00T reads layer 16's output from before the final norm
    text.norm.register_forward_pre_hook(lambda _, x: last.update(hidden=x[0]))

    def backbone():
        with block("vision"):
            x, extra = visual.patch_embed(pixels) + patch_positions, []
            for i, layer in enumerate(visual.blocks):
                x = layer(x, cu_seqlens=lengths, position_embeddings=rotary)
                if i in visual.deepstack_visual_indexes:
                    extra.append(visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(i)](x))
            x = visual.merger(x)
        with block("prefill"):
            embeds = text.embed_tokens(inputs["input_ids"]).index_copy(1, where, x[None])
            normed = text(inputs_embeds=embeds, position_ids=positions, attention_mask=None, visual_pos_masks=image_mask,
                          deepstack_visual_embeds=extra).last_hidden_state
            qwen.lm_head(normed)                    # the released code computes these scores and never uses them
        return BatchFeature({"backbone_features": last["hidden"], "backbone_attention_mask": mask, "image_mask": image_mask})

    def step():
        features = backbone()
        with block("action"):
            return model.action_head.get_action(features, action_in)["action_pred"]

    with torch.inference_mode():
        torch.manual_seed(1)
        theirs = model.action_head.get_action(model.backbone(BatchFeature(dict(inputs))), action_in)["action_pred"]
        text._deepstack_process = add_image_features
        torch.manual_seed(1)
        ours = step()
    info = {"params": sum(p.numel() for p in model.parameters()), "tokens": ids.shape[1], "embodiment_id": robot,
            "actions_shape": list(ours.shape), "max_abs_diff_vs_get_action": float((ours - theirs).abs().max()),
            "max_abs_action": float(theirs.abs().max())}
    return step, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, type=Path, help="Isaac-GR00T checkout")
    ap.add_argument("--checkpoint", required=True, type=Path, help="GR00T-N1.7-LIBERO/libero_10")
    ap.add_argument("--qwen", required=True, type=Path, help="Qwen3-VL-2B's config and tokenizer")
    ap.add_argument("--modes", nargs="+", default=["graph", "eager"], choices=["graph", "eager"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 warmup and 5 timed runs")
    ap.add_argument("--timeline", action="store_true", help="kernel timeline of one step instead")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.code))

    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    dev = torch.device("cuda")
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    gpu = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    out = args.out or ROOT / "results" / "groot" / slug
    out.mkdir(parents=True, exist_ok=True)
    key, peaks = ve.gpu_peaks(gpu)
    record = {"gpu": gpu, "peaks": {"key": key, "flops": peaks[0], "bandwidth": peaks[1], "kind": "dense BF16"},
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                      "transformers": transformers.__version__, "timestamp": datetime.now(timezone.utc).isoformat(),
                      "quick": args.quick, "dtype": "bfloat16", "warmup": warmup, "iters": iters,
                      "host_cpu": ve.host_cpu(), "git": ve.git_state()},
              "nvidia_smi_before": ve.nvidia_smi(), "models": {}}
    print(f"GPU: {gpu}  torch {torch.__version__}")

    model, config = load(args, dev)
    step, info = make_step(model, config, args, dev)
    print(f"groot: {info['params'] / 1e9:.2f}B parameters, {info['tokens']} tokens, actions {info['actions_shape']}, "
          f"max difference from get_action {info['max_abs_diff_vs_get_action']:.1e} (largest action {info['max_abs_action']:.2f})")
    assert info["max_abs_diff_vs_get_action"] < 1e-3, info
    record["models"]["groot"] = {**info, "runs": []}
    if args.timeline:
        tl = importlib.import_module("timeline")
        record["models"]["groot"]["timeline"] = tl.capture(step, lm.runner(step, "graph"), "groot-b1", out, gpu, peaks, blocks=True)
    else:
        for mode in args.modes:
            t = ve.time_batch(lm.runner(step, mode), warmup, iters)
            record["models"]["groot"]["runs"].append({"mode": mode, "batch": 1, **t})
            print(f"  {mode:>5}: median {t['median_ms']:8.3f} ms  p95 {t['p95_ms']:8.3f} ms  min {t['min_ms']:8.3f} ms")
    record["nvidia_smi_after"] = ve.nvidia_smi()
    name = "timeline-summary" if args.timeline else f"{slug}{'-quick' if args.quick else ''}"
    (out / f"{name}.json").write_text(json.dumps(record, indent=2))
    print(f"\nSaved {out / (name + '.json')}")


if __name__ == "__main__":
    main()
