"""Count the text tokens Cosmos 3 Edge's reasoner reads in one call, with the released tokenizer path.

The released model builds its text tokenizer with build_processor(tokenizer_type=<checkpoint>, config_variant="hf"),
adds its vision boundary tokens (add_special_tokens) and wraps each caption in the chat template (tokenize_caption),
the path _get_inference_text_tokens takes. With guidance and no negative prompt, the unconditional caption is "".
This counts both for the caption the timed run logged. CPU only, no weights loaded.
"""
import argparse
import json
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)              # the cosmos-framework checkout, at the pinned commit
ap.add_argument("--checkpoint", required=True)        # the checkpoint snapshot folder
ap.add_argument("--results", required=True)           # a results JSON with settings.caption
ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, args.code)

from cosmos_framework.data.generator.processors import build_processor  # noqa: E402
from cosmos_framework.data.generator.sequence_packing.modality import add_special_tokens  # noqa: E402
from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import tokenize_caption  # noqa: E402

caption = json.load(open(args.results))["settings"]["caption"]
tokenizer, _ = add_special_tokens(build_processor(tokenizer_type=args.checkpoint, config_variant="hf").tokenizer)
cond = tokenize_caption(caption, tokenizer, is_video=False, use_system_prompt=False)
uncond = tokenize_caption("", tokenizer, is_video=False, use_system_prompt=False)
out = {"caption": caption, "text_tokens": len(cond), "empty_prompt_tokens": len(uncond),
       "text_token_ids": cond, "empty_prompt_token_ids": uncond}
json.dump(out, open(args.out, "w"), indent=1)
print(f"caption: {len(cond)} tokens, empty prompt: {len(uncond)} tokens -> {args.out}")
