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
    """Three cameras through SigLIP and the projector, and the prompt, into π0's 816 and π0.5's 968 prefix tokens."""
    W = 1000
    b = []
    for i, lab in enumerate(("workspace", "overhead", "wrist")):
        y = 26 + i * 112
        b.append(camera(lab, 20, y + 17, 120, 44))
        b.append(text(80, y + 78, lab, 12, MUTED, anchor="middle"))
        _arrow(b, 140, y + 39, 170, y + 39)
        _arrow(b, 330, y + 39, 356, y + 39)
        _box(b, 356, y + 17, 96, 44, VIS, "256 tokens", size=13)
        b.append(line(452, y + 39, 472, y + 39, INK, 1.6))
    b.append(f'<rect x="170" y="26" width="160" height="302" rx="10" fill="{TINT[VIS]}" stroke="{VIS}" stroke-width="1.6"/>')
    b += [text(250, 174, "SigLIP", 17, INK, 700, "middle"), text(250, 195, "412M parameters", 12, MUTED, anchor="middle")]
    b.append(line(472, 65, 472, 289, INK, 1.6))
    _arrow(b, 472, 177, 500, 177)

    # the two prefixes, drawn to one scale
    scale = 470 / 968
    for y, name, n, lab in ((84, "π0: 816 tokens", 48, "48 prompt"), (214, "π0.5: 968 tokens", 200, "200 prompt and state")):
        b.append(text(510, y - 12, name, 15, INK, 700))
        x = 510
        for k in range(3):
            b.append(f'<rect x="{x:.1f}" y="{y}" width="{256 * scale:.1f}" height="34" fill="{TINT[VIS]}" stroke="{VIS}" stroke-width="1.2"/>')
            b.append(text(x + 128 * scale, y + 22, "256", 13, INK, 700, "middle"))
            x += 256 * scale
        b.append(f'<rect x="{x:.1f}" y="{y}" width="{n * scale:.1f}" height="34" fill="{TINT[LM]}" stroke="{LM}" stroke-width="1.2"/>')
        b.append(text(x + n * scale, y + 54, lab, 12, MUTED, anchor="end"))
    return svg(W, 344, b)


def fig_transformer():
    """Gemma 2B writes a KV cache per layer once, and the action expert's layer of the same number reads it in every step."""
    W = 1000
    b = []
    rows = [(44, LM, "Gemma 2B, runs once", "816 tokens", "width 2048", "8 heads × 256", "2048 → 16,384 → 2048"),
            (236, EXP, "Action expert, runs 10 times", "51 tokens", "width 1024", "8 heads × 256", "1024 → 4096 → 1024")]
    for y, color, name, toks, width, heads, mlp in rows:
        cy = y + 72
        for k in (2, 1):
            b.append(f'<rect x="{150 + 5 * k}" y="{y + 5 * k}" width="640" height="130" rx="14" fill="none" stroke="{color}" stroke-width="1" opacity="0.5"/>')
        b.append(f'<rect x="150" y="{y}" width="640" height="130" rx="14" fill="#ffffff" stroke="{color}" stroke-width="1.6"/>')
        b += [text(166 if color == LM else 322, y + 24, name, 14, INK, 700), text(776, y + 24, "× 18 layers", 13, INK, 700, "end"),
              text(70, cy - 4, toks, 14, INK, 700, "middle"), text(70, cy + 13, width, 12, MUTED, anchor="middle")]
        _arrow(b, 116, cy, 180, cy)
        for x in (180, 478):
            b.append(f'<rect x="{x}" y="{cy - 32}" width="26" height="64" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
            b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="11" fill="{MUTED}" text-anchor="middle">RMSNorm</text>')
        _arrow(b, 206, cy, 224, cy)
        _box(b, 224, cy - 28, 170, 56, color, "Attention", heads, size=14)
        _arrow(b, 394, cy, 426, cy)
        _arrow(b, 446, cy, 478, cy)
        _arrow(b, 504, cy, 522, cy)
        _box(b, 522, cy - 28, 180, 56, color, "Gated MLP", mlp, size=14)
        _arrow(b, 702, cy, 734, cy)
        for x0, x1 in ((166, 436), (462, 744)):
            b.append(f'<path d="M{x0},{cy} L{x0},{cy - 40} L{x1},{cy - 40} L{x1},{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        for x in (436, 744):
            b += [f'<circle cx="{x}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>', text(x, cy + 5, "+", 15, INK, 700, "middle")]
    _box(b, 224, 188, 170, 34, STATE, "KV cache, 15 MB", size=13)
    _arrow(b, 309, 144, 309, 188)
    _arrow(b, 309, 222, 309, 280)
    b += [text(408, 202, "one key and one value head per layer,", 12, MUTED), text(408, 218, "read by the expert’s layer of the same number", 12, MUTED)]
    b += [text(880, 112, "output not used,", 12, MUTED, anchor="middle"), text(880, 128, "only the cache", 12, MUTED, anchor="middle")]
    _arrow(b, 754, 308, 838, 308)
    _box(b, 838, 280, 130, 56, ACT, "Velocity", "50 actions × 32", size=14)
    return svg(W, 390, b)


def fig_flow():
    """Flow matching: 10 passes of the action expert turn a noisy chunk into 50 actions."""
    W, cy = 1000, 118
    b = []
    chunk(b, 30, cy - 36, MUTED, False)
    b += [text(74, cy + 58, "noise", 13, INK, 700, "middle"), text(74, cy + 74, "50 actions × 32", 12, MUTED, anchor="middle")]
    _arrow(b, 126, cy, 176, cy)
    for k in (2, 1):
        b.append(f'<rect x="{176 + 5 * k}" y="{cy - 78 + 5 * k}" width="610" height="156" rx="14" fill="none" stroke="{EXP}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="176" y="{cy - 78}" width="610" height="156" rx="14" fill="#ffffff" stroke="{EXP}" stroke-width="1.6"/>')
    b.append(text(772, cy - 56, "× 10 steps", 13, INK, 700, "end"))
    _box(b, 196, cy - 30, 128, 60, EXP, "MLP", "actions and step", size=14)
    _arrow(b, 324, cy, 348, cy)
    _box(b, 348, cy - 30, 154, 60, EXP, "Action expert", "18 layers, 51 tokens", size=14)
    _arrow(b, 502, cy, 526, cy)
    _box(b, 526, cy - 30, 100, 60, EXP, "Linear", "1024 → 32", size=14)
    _arrow(b, 626, cy, 650, cy)
    _box(b, 650, cy - 30, 120, 60, ACT, "Euler step", "x + 0.1 × velocity", size=13)
    b.append(text(425, cy + 56, "also reads the robot state, 1 token, and Gemma’s KV cache", 12, MUTED, anchor="middle"))
    _arrow(b, 796, cy, 856, cy)
    chunk(b, 862, cy - 36, ACT, True)
    b += [text(906, cy + 58, "action chunk", 13, INK, 700, "middle"), text(906, cy + 74, "50 actions × 32", 12, MUTED, anchor="middle")]
    return svg(W, 226, b)


def fig_pi05():
    """π0 above π0.5 in the same layout. Only what differs is coloured: where the robot state goes in, and the expert's norms."""
    W = 1000
    STATE_C, NORM_C = ("#0e9aa7", "#d9f1f3"), ("#e5484d", "#fde3e4")
    b = []

    def chip(x, cy, w, label, mark=None, lines=None, h=38, size=14):
        color, fill = mark or (EDGE, "#ffffff")
        b.append(f'<rect x="{x}" y="{cy - h / 2}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{color}" stroke-width="{2 if mark else 1.4}"/>')
        for k, t in enumerate(lines or [label]):
            b.append(text(x + w / 2, cy + 5 + (k * 15 - 7.5 if lines else 0), t, size, INK, 700 if mark else 500, "middle"))

    for y0, name in ((0, "π0"), (268, "π0.5")):
        new = name == "π0.5"
        c1, c2 = y0 + 44, y0 + 164                          # Gemma's lane and the action expert's lane
        b.append(text(20, y0 + 112, name, 24, INK, 800))
        for x, w, lab in ((100, 84, "Images"), (192, 104, "Instruction")):
            chip(x, c1, w, lab)
        if new:
            chip(304, c1, 108, "Robot state", STATE_C)
        _arrow(b, 412 if new else 296, c1, 446, c1)
        _box(b, 446, c1 - 26, 360, 52, LM, "Gemma 2B", size=17)
        _arrow(b, 626, c1 + 26, 626, c2 - 58)
        b.append(text(637, c1 + 49, "KV cache", 12, MUTED))
        # the action expert: its token count and one of its 18 layers
        b.append(f'<rect x="446" y="{c2 - 58}" width="360" height="116" rx="10" fill="{TINT[EXP]}" stroke="{EXP}" stroke-width="1.6"/>')
        b += [text(462, c2 - 32, "Action expert", 17, INK, 700), text(790, c2 - 32, "50 tokens" if new else "51 tokens", 15, INK, 700, "end")]
        x = 462
        for part, w in (("norm", 79), ("Attention", 72), ("norm", 79), ("MLP", 42)):
            if part == "norm":
                chip(x, c2 + 14, w, "RMSNorm", NORM_C if new else None, ["Adaptive", "RMSNorm"] if new else None, 46, 13)
            else:
                chip(x, c2 + 14, w, part, None, None, 46, 13)
            x += w + 5
        b.append(text(791, c2 + 19, "× 18", 13, INK, 700, "end"))
        if not new:
            chip(174, c2, 108, "Robot state", STATE_C)
        chip(290, c2, 122, "Noisy actions")
        _arrow(b, 412, c2, 446, c2)
        _arrow(b, 806, c2, 846, c2)
        _box(b, 846, c2 - 26, 130, 52, ACT, "50 actions", size=16)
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
    for name, chart in ov.vb.section3_pair(ov.ve, RESULTS, MODELS):
        (OUT / name).write_text(chart)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
