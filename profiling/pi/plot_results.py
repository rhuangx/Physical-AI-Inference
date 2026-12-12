"""Draw the figures of the π0 and π0.5 note.

Writes SVGs to docs/assets/pi/. The token diagram embeds the camera images pi0-workspace.jpg, pi0-overhead.jpg
and pi0-wrist.jpg from docs/assets/history-of-vlas/. The section 3 charts read results/pi/<gpu>/ (<gpu>.json and
timeline/timeline-<model>-b1.json). The drawing helpers and colours come from the OpenVLA note's script.

Usage (from the repo root):  python profiling/pi/plot_results.py
"""

import base64
import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "pi"
CAMERAS = ROOT / "docs" / "assets" / "history-of-vlas"
_spec = importlib.util.spec_from_file_location("ov_plot", ROOT / "profiling" / "openvla" / "plot_results.py")
ov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ov)
svg, text, line, _arrow, _route, _box, TINT = ov.svg, ov.text, ov.line, ov._arrow, ov._route, ov._box, ov.TINT
INK, MUTED, LM, VIS, ACT, STATE, EXP = ov.INK, ov.MUTED, ov.LM, ov.VIS, ov.ACT, ov.STATE, ov.HEAD
from plot_style import HEADING, LABEL, LAYER_H, NAME, SMALL, STEP_H  # noqa: E402 (common/ is on the path once the script above is loaded)
EDGE = "#94a3b8"


def camera(name, x, y, w, h):
    data = base64.b64encode((CAMERAS / f"pi0-{name}.jpg").read_bytes()).decode()
    return (f'<clipPath id="pic-{name}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/></clipPath>'
            f'<image href="data:image/jpeg;base64,{data}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" '
            f'clip-path="url(#pic-{name})"/><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="none" stroke="#cbd5e1" stroke-width="1.4"/>')


def chunk(b, x, y, color, clean, cell=9, rows=8, cols=10):
    """An action chunk as a grid, smooth if clean, random if not."""
    for r in range(rows):
        for c in range(cols):
            v = 0.3 + 0.6 * (0.5 + 0.5 * math.sin(0.6 * c + 0.5 * r)) if clean else (math.sin(17 * (r * cols + c)) * 43758.5453) % 1
            b.append(f'<rect x="{x + c * cell}" y="{y + r * cell}" width="{cell - 2}" height="{cell - 2}" rx="1.5" fill="{color}" opacity="{0.15 + 0.85 * v:.2f}"/>')


def fig_tokens():
    """The prompt and three cameras, each through SigLIP, into π0's 816 and π0.5's 968 prefix tokens."""
    W, H = 1000, 412
    b = []
    b.append(f'<rect x="20" y="28" width="180" height="44" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(110, 55, "“pick up the apple”", SMALL, MUTED, anchor="middle"))
    _arrow(b, 200, 50, 226, 50)
    _box(b, 226, 24, 150, STEP_H, LM, "Tokenizer", "pads to a fixed length")
    _arrow(b, 376, 50, 412, 50)
    _box(b, 412, 24, 116, STEP_H, LM, "Prompt", "48 or 200 tokens")
    for k, lab in enumerate(("workspace", "overhead", "wrist")):
        cy = 134 + 104 * k
        b.append(camera(lab, 20, cy - 30, 120, 60))
        b.append(text(80, cy + 47, f"{lab}, 224 × 224", SMALL, MUTED, anchor="middle"))
        _arrow(b, 140, cy, 166, cy)
        _box(b, 166, cy - 26, 112, 52, VIS, "SigLIP", "27 layers")
        _arrow(b, 278, cy, 304, cy)
        ov._grid(b, 310, cy - 35, 16, 4.4, VIS)
        b.append(text(345, cy + 50, "16 × 16", SMALL, MUTED, anchor="middle"))
        _arrow(b, 386, cy, 412, cy)
        _box(b, 412, cy - 26, 116, STEP_H, VIS, "256 tokens")
        b.append(line(528, cy, 560, cy, INK, 1.6))
    b += [line(528, 50, 560, 50, INK, 1.6), line(560, 50, 560, 342, INK, 1.6)]           # both models read all four
    _arrow(b, 560, 113, 594, 113)
    _arrow(b, 560, 239, 594, 239)

    # the two prefixes, drawn to one scale
    b.append(text(790, 34, "What Gemma reads", HEADING, INK, 700, "middle"))
    scale = 380 / 968
    for y, name, n in ((98, "π0", 48), (224, "π0.5", 200)):
        x = 600
        b.append(text(600, y - 12, f"{name}: {768 + n} tokens", LABEL, INK, 700))
        for k in range(3):
            b.append(f'<rect x="{x:.1f}" y="{y}" width="{256 * scale:.1f}" height="30" fill="{TINT[VIS]}" stroke="{VIS}" stroke-width="1.2"/>')
            x += 256 * scale
        b.append(f'<rect x="{x:.1f}" y="{y}" width="{n * scale:.1f}" height="30" fill="{TINT[LM]}" stroke="{LM}" stroke-width="1.2"/>')
        b.append(text(600, y + 52, f"3 × 256 + {n} = {768 + n}", LABEL, INK, 700))
    for k, (color, lab) in enumerate(((VIS, "image tokens, 256 per camera"), (LM, "prompt with padding, and the robot state in π0.5"))):
        b.append(f'<rect x="600" y="{321 + 24 * k}" width="14" height="14" rx="3" fill="{TINT[color]}" stroke="{color}" stroke-width="1.2"/>')
        b.append(text(622, 333 + 24 * k, lab, SMALL, INK))
    return svg(W, H, b)


def fig_transformer():
    """Gemma 2B writes a KV cache per layer once, and the action expert's layer of the same number reads it in every step."""
    W = 1000
    b = []
    rows = [(44, LM, "Gemma 2B, runs once", "816 tokens", "width 2048", "8 heads × 256", "2048 → 16,384 → 2048"),
            (268, EXP, "Action expert, runs 10 times", "51 tokens", "width 1024", "8 heads × 256", "1024 → 4096 → 1024")]
    for y, color, name, toks, width, heads, mlp in rows:
        cy = y + 80
        for k in (2, 1):
            b.append(f'<rect x="{150 + 5 * k}" y="{y + 5 * k}" width="640" height="144" rx="14" fill="none" stroke="{color}" stroke-width="1" opacity="0.5"/>')
        b.append(f'<rect x="150" y="{y}" width="640" height="144" rx="14" fill="#ffffff" stroke="{color}" stroke-width="1.6"/>')
        b += [text(166 if color == LM else 322, y + 24, name, LABEL, INK, 700), text(776, y + 24, "× 18 layers", LABEL, INK, 700, "end"),
              text(70, cy - 4, toks, LABEL, INK, 700, "middle"), text(70, cy + 13, width, SMALL, MUTED, anchor="middle")]
        _arrow(b, 116, cy, 180, cy)
        for x in (180, 478):
            b.append(f'<rect x="{x}" y="{cy - 38}" width="26" height="76" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
            b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">RMSNorm</text>')
        _arrow(b, 206, cy, 224, cy)
        _box(b, 224, cy - 32, 170, LAYER_H, color, "Attention", heads)
        _arrow(b, 394, cy, 426, cy)
        _arrow(b, 446, cy, 478, cy)
        _arrow(b, 504, cy, 522, cy)
        _box(b, 522, cy - 32, 180, LAYER_H, color, "Gated MLP", mlp)
        _arrow(b, 702, cy, 734, cy)
        for x0, x1 in ((166, 436), (462, 744)):
            b.append(f'<path d="M{x0},{cy} L{x0},{cy - 46} L{x1},{cy - 46} L{x1},{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        for x in (436, 744):
            b += [f'<circle cx="{x}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>', text(x, cy + 5, "+", LABEL, INK, 700, "middle")]
    _box(b, 224, 206, 170, STEP_H, STATE, "KV cache, 15 MB")
    _arrow(b, 309, 156, 309, 206)
    _arrow(b, 309, 258, 309, 316)
    b += [text(408, 229, "one key and one value head per layer,", SMALL, MUTED), text(408, 246, "read by the expert’s layer of the same number", SMALL, MUTED)]
    b += [text(880, 120, "output not used,", SMALL, MUTED, anchor="middle"), text(880, 137, "only the cache", SMALL, MUTED, anchor="middle")]
    _arrow(b, 754, 348, 838, 348)
    _box(b, 838, 322, 130, STEP_H, ACT, "Velocity", "50 actions × 32")
    return svg(W, 432, b)


def fig_flow():
    """Flow matching: 10 passes of the action expert turn a noisy chunk into 50 actions."""
    W, cy = 1000, 118
    b = []
    chunk(b, 30, cy - 36, MUTED, False)
    b += [text(74, cy + 58, "noise", LABEL, INK, 700, "middle"), text(74, cy + 74, "50 actions × 32", SMALL, MUTED, anchor="middle")]
    _arrow(b, 126, cy, 176, cy)
    for k in (2, 1):
        b.append(f'<rect x="{176 + 5 * k}" y="{cy - 78 + 5 * k}" width="610" height="156" rx="14" fill="none" stroke="{EXP}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="176" y="{cy - 78}" width="610" height="156" rx="14" fill="#ffffff" stroke="{EXP}" stroke-width="1.6"/>')
    b.append(text(772, cy - 56, "× 10 steps", LABEL, INK, 700, "end"))
    _box(b, 196, cy - 26, 128, STEP_H, EXP, "MLP", "actions and step")
    _arrow(b, 324, cy, 348, cy)
    _box(b, 348, cy - 26, 154, STEP_H, EXP, "Action expert", "18 layers, 51 tokens")
    _arrow(b, 502, cy, 526, cy)
    _box(b, 526, cy - 26, 100, STEP_H, EXP, "Linear", "1024 → 32")
    _arrow(b, 626, cy, 650, cy)
    _box(b, 650, cy - 26, 120, STEP_H, ACT, "Euler step", "x + 0.1 × velocity")
    b.append(text(425, cy + 56, "also reads the robot state, 1 token, and Gemma’s KV cache", SMALL, MUTED, anchor="middle"))
    _arrow(b, 796, cy, 856, cy)
    chunk(b, 862, cy - 36, ACT, True)
    b += [text(906, cy + 58, "action chunk", LABEL, INK, 700, "middle"), text(906, cy + 74, "50 actions × 32", SMALL, MUTED, anchor="middle")]
    return svg(W, 226, b)


def fig_pi05():
    """π0 above π0.5 in the same layout. Only what differs is coloured: where the robot state goes in, and the expert's norms."""
    W = 1000
    STATE_C, NORM_C = ("#0e9aa7", "#d9f1f3"), ("#e5484d", "#fde3e4")
    b = []

    def chip(x, cy, w, label, mark=None, lines=None, h=38):
        color, fill = mark or (EDGE, "#ffffff")
        b.append(f'<rect x="{x}" y="{cy - h / 2}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{color}" stroke-width="{2 if mark else 1.4}"/>')
        for k, t in enumerate(lines or [label]):
            b.append(text(x + w / 2, cy + 5 + (k * 15 - 7.5 if lines else 0), t, LABEL, INK, 700 if mark else 500, "middle"))

    for y0, name in ((0, "π0"), (268, "π0.5")):
        new = name == "π0.5"
        c1, c2 = y0 + 44, y0 + 164                          # Gemma's lane and the action expert's lane
        b.append(text(20, y0 + 112, name, NAME, INK, 800))
        for x, w, lab in ((100, 84, "Images"), (192, 104, "Instruction")):
            chip(x, c1, w, lab)
        if new:
            chip(304, c1, 108, "Robot state", STATE_C)
        _arrow(b, 412 if new else 296, c1, 446, c1)
        _box(b, 446, c1 - 26, 360, 52, LM, "Gemma 2B")
        _arrow(b, 626, c1 + 26, 626, c2 - 58)
        b.append(text(637, c1 + 49, "KV cache", SMALL, MUTED))
        # the action expert: its token count and one of its 18 layers
        b.append(f'<rect x="446" y="{c2 - 58}" width="360" height="116" rx="10" fill="{TINT[EXP]}" stroke="{EXP}" stroke-width="1.6"/>')
        b += [text(462, c2 - 32, "Action expert", HEADING, INK, 700), text(790, c2 - 32, "50 tokens" if new else "51 tokens", LABEL, INK, 700, "end")]
        x = 454
        for part, w in (("norm", 84), ("Attention", 78), ("norm", 84), ("MLP", 42)):
            if part == "norm":
                chip(x, c2 + 14, w, "RMSNorm", NORM_C if new else None, ["Adaptive", "RMSNorm"] if new else None, 46)
            else:
                chip(x, c2 + 14, w, part, None, None, 46)
            x += w + 5
        b.append(text(801, c2 + 19, "× 18", LABEL, INK, 700, "end"))
        if not new:
            chip(174, c2, 108, "Robot state", STATE_C)
        chip(290, c2, 122, "Noisy actions")
        _arrow(b, 412, c2, 446, c2)
        _arrow(b, 806, c2, 846, c2)
        _box(b, 846, c2 - 26, 130, 52, ACT, "50 actions")
    b.append(line(20, 244, 976, 244, "#e2e8f0", 1.4))
    return svg(W, 506, b)


# ---------------------------------------------------------------- section 3

RESULTS = ROOT / "results" / "pi"


def one_denoising_step(tl):
    """Zoom window: the fifth of the 10 denoising steps. Each of the expert's 18 layers runs one softmax."""
    ks = tl["kernels"]
    idx = [i for i, (k, b) in enumerate(zip(ks, tl["blocks"])) if b == "action" and "softmax" in k[5].lower()]
    assert len(idx) == 180, f"expected 18 softmaxes in each of 10 steps, found {len(idx)}"
    return ks[idx[4 * 18]][0], ks[idx[5 * 18]][0], "one denoising step"


# Section 2's FLOPs and bytes per block: SigLIP, Gemma's prefill and the action expert's 10 steps.
MODELS = [("pi0", "π0, 50 actions", [(660.5e9, 4.355e9), (3332.5e9, 12.352e9), (386.1e9, 12.431e9)], one_denoising_step),
          ("pi05", "π0.5, 50 actions", [(660.5e9, 4.355e9), (3975.0e9, 14.518e9), (388.9e9, 17.828e9)], one_denoising_step)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tokens.svg", fig_tokens), ("transformer.svg", fig_transformer), ("flow-matching.svg", fig_flow), ("pi05.svg", fig_pi05)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    for name, chart in ov.vb.section3_pair(ov.ve, RESULTS, MODELS, timeline_gpus=("Thor",), roofline=False):
        (OUT / name).write_text(chart)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
