"""Draw the figures of the GR00T N1.7 note.

Writes SVGs to docs/assets/groot/. Section 3's charts read results/groot/. The diagrams embed pi0-workspace.jpg, pi0-wrist.jpg and rt1-robot.jpg from
docs/assets/history-of-vlas/. The drawing helpers and colours come from the OpenVLA note's script.

Usage (from the repo root):  python profiling/groot/plot_results.py
"""

import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "groot"
_spec = importlib.util.spec_from_file_location("ov_plot", ROOT / "profiling" / "openvla" / "plot_results.py")
ov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ov)
svg, text, line, photo, _arrow, _route, _box, TINT = ov.svg, ov.text, ov.line, ov.photo, ov._arrow, ov._route, ov._box, ov.TINT
INK, MUTED, LM, VIS, ACT, STATE, DIT = ov.INK, ov.MUTED, ov.LM, ov.VIS, ov.ACT, ov.STATE, ov.HEAD
from plot_style import HEADING, LABEL, LAYER_H, NAME, SMALL, STEP_H  # noqa: E402 (common/ is on the path once the script above is loaded)
EDGE = "#94a3b8"


def pills(b, x, y, n, color, step=27):
    for k in range(n):
        b.append(f'<rect x="{x + k * step}" y="{y}" width="22" height="12" rx="6" fill="none" stroke="{color}" stroke-width="1.6"/>')


def fig_architecture():
    """One step: two cameras and the instruction through the VLM, whose features the diffusion transformer reads 4 times."""
    W, H = 1000, 300
    b = [text(120, 22, "Instruction", HEADING, INK, 700, "middle"),
         f'<rect x="20" y="32" width="200" height="36" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>',
         text(120, 55, "“pick up the apple”", SMALL, MUTED, anchor="middle"), text(120, 96, "Images", HEADING, INK, 700, "middle"),
         f'<rect x="280" y="14" width="500" height="270" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
         text(530, 44, "GR00T N1.7", NAME, INK, 800, "middle"), text(530, 64, "3.1B parameters", SMALL, MUTED, anchor="middle")]
    _route(b, [(220, 50), (250, 50), (250, 106), (390, 106)])
    for k, name in enumerate(("workspace", "wrist")):
        cy = 146 + 84 * k
        b.append(photo(f"pi0-{name}.jpg", 20, cy - 36, 200, 72, f"gr{name}"))
        _arrow(b, 220, cy, 306, cy)
        b.append(f'<polygon points="298,{cy + 19} 366,{cy + 19} 356,{cy - 19} 308,{cy - 19}" fill="{TINT[VIS]}" stroke="{VIS}" stroke-width="1.6"/>')
        b.append(text(332, cy + 6, "ViT", LABEL, INK, 700, "middle"))
        _arrow(b, 362, cy, 390, cy)
    for x, w, color, l1, l2 in ((390, 160, LM, "Cosmos-", "Reason2"), (584, 150, DIT, "Diffusion", "transformer")):
        b.append(f'<rect x="{x}" y="84" width="{w}" height="180" rx="12" fill="{TINT[color]}" stroke="{color}" stroke-width="1.6"/>')
        b += [text(x + w / 2, 170, l1, HEADING, INK, 700, "middle"), text(x + w / 2, 190, l2, HEADING, INK, 700, "middle")]
        pills(b, x + w / 2 - 65, 104, 5, color)
        pills(b, x + w / 2 - 65, 232, 5, color)
    _arrow(b, 550, 180, 584, 180)
    b += [text(757, 185, "× 4", LABEL, DIT, 700, "middle"), text(659, 278, "state, noise", SMALL, MUTED, anchor="middle")]
    _arrow(b, 734, 118, 812, 118)
    b.append(text(901, 72, "Action chunk", HEADING, INK, 700, "middle"))
    b.append(f'<rect x="812" y="82" width="178" height="68" rx="10" fill="#ffffff" stroke="{ACT}" stroke-width="1.6"/>')
    for k, hgt in enumerate((20, 28, 34, 30, 24, 30, 36, 26, 20)):
        b.append(f'<rect x="{828 + k * 17}" y="{140 - hgt}" width="11" height="{hgt}" rx="2" fill="{TINT[ACT]}" stroke="{ACT}" stroke-width="1"/>')
    _arrow(b, 901, 150, 901, 168)
    b.append(photo("rt1-robot.jpg", 812, 168, 178, 112, "grbot"))
    return svg(W, H, b)


def fig_tokens():
    """The instruction and each camera through the ViT and the merger, then the 141-token sequence."""
    W, H = 1000, 336
    b = []
    b.append(f'<rect x="20" y="28" width="180" height="44" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(110, 55, "“pick up the apple”", SMALL, MUTED, anchor="middle"))
    _arrow(b, 200, 50, 226, 50)
    _box(b, 226, 24, 150, STEP_H, LM, "Tokenizer", "adds chat markers")
    _arrow(b, 376, 50, 402, 50)
    for k in range(13):
        b.append(f'<rect x="{404 + k * 13}" y="44" width="10" height="12" rx="3" fill="{TINT[LM]}" stroke="{LM}" stroke-width="1"/>')
    b.append(text(488, 80, "13 text tokens", SMALL, MUTED, anchor="middle"))
    for k, name in enumerate(("workspace", "wrist")):
        cy = 148 + 112 * k
        b.append(photo(f"pi0-{name}.jpg", 20, cy - 32, 120, 64, f"tk{name}"))
        b.append(text(80, cy + 50, f"{name}, 256 × 256", SMALL, MUTED, anchor="middle"))
        _arrow(b, 140, cy, 162, cy)
        _box(b, 162, cy - 26, 88, 52, VIS, "ViT", "24 layers")
        _arrow(b, 250, cy, 272, cy)
        ov._grid(b, 276, cy - 35, 16, 4.4, VIS)
        b.append(text(311, cy + 50, "16 × 16", SMALL, MUTED, anchor="middle"))
        _arrow(b, 350, cy, 372, cy)
        _box(b, 372, cy - 26, 92, 52, VIS, "Merge", "2 × 2 → 1")
        _arrow(b, 464, cy, 486, cy)
        ov._grid(b, 490, cy - 18, 8, 4.4, VIS)
        b.append(text(507, cy + 50, "8 × 8 = 64", SMALL, MUTED, anchor="middle"))

    # the sequence, in its real order: markers, an image, markers, an image, then markers and the instruction
    x0, y0, sh, scale = 610, 150, 30, 370 / 141
    b.append(text(795, 34, "One step: 141 tokens", HEADING, INK, 700, "middle"))
    x, pos = x0, []
    for n, color, lab in ((4, LM, ""), (64, VIS, "workspace 64"), (2, LM, ""), (64, VIS, "wrist 64"), (7, LM, "")):
        b.append(f'<rect x="{x:.1f}" y="{y0}" width="{n * scale:.1f}" height="{sh}" fill="{TINT[color]}" stroke="{color}" stroke-width="1.2"/>')
        if lab:
            b.append(text(x + n * scale / 2, y0 + 20, lab, LABEL, INK, 700, "middle"))
        pos.append(x)
        x += n * scale
    for k, (color, lab) in enumerate(((VIS, "image tokens, 64 per camera"), (LM, "instruction and chat markers, 13"))):
        b.append(f'<rect x="{x0}" y="{y0 + sh + 25 + 24 * k}" width="14" height="14" rx="3" fill="{TINT[color]}" stroke="{color}" stroke-width="1.2"/>')
        b.append(text(x0 + 22, y0 + sh + 37 + 24 * k, lab, SMALL, INK))
    b.append(text(795, y0 + sh + 98, "2 × 64 + 13 = 141", LABEL, INK, 700, "middle"))
    _route(b, [(576, 50), (592, 50), (592, 110), (x0 + 5, 110), (x0 + 5, y0)], LM)
    _arrow(b, 530, 148, 600, 148, VIS)
    _route(b, [(530, 260), (566, 260), (566, 172), (600, 172)], VIS)
    return svg(W, H, b)


def layer_row(b, x, cy, color, norm, attention, heads, mlp, aw=130, mw=156):
    """A pre-norm transformer layer from left to right, entering at x. Returns the centres of its first norm and attention, and its end."""
    def bar(x, label):
        b.append(f'<rect x="{x}" y="{cy - 48}" width="26" height="96" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">{label}</text>')

    def add(x):
        b.append(f'<circle cx="{x}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>')
        b.append(text(x, cy + 5, "+", LABEL, INK, 700, "middle"))

    n1, a = x + 18, x + 58
    p1 = a + aw + 28
    n2 = p1 + 30
    m = n2 + 40
    p2 = m + mw + 28
    b.append(line(x, cy, n1, cy, INK, 1.6))
    bar(n1, norm)
    _arrow(b, n1 + 26, cy, a, cy)
    _box(b, a, cy - 32, aw, 64, color, attention, heads)
    _arrow(b, a + aw, cy, p1 - 10, cy)
    _arrow(b, p1 + 10, cy, n2, cy)
    add(p1)
    bar(n2, "RMSNorm" if norm == "RMSNorm" else "LayerNorm")
    _arrow(b, n2 + 26, cy, m, cy)
    _box(b, m, cy - 32, mw, 64, color, "MLP", mlp)
    _arrow(b, m + mw, cy, p2 - 10, cy)
    add(p2)
    for s, e in ((x + 10, p1), (p1 + 20, p2)):
        b.append(f'<path d="M{s},{cy} L{s},{cy - 56} L{e},{cy - 56} L{e},{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
    return n1 + 13, a + aw / 2, p2 + 10


def fig_backbone():
    """One language model layer, repeated 16 times, the 4 refining layers, the layers GR00T removes and who attends to whom."""
    W, H, cy = 1000, 340, 104
    b = []
    for k in range(6):
        c = VIS if 0 < k < 5 else LM
        b.append(f'<rect x="24" y="{cy - 40 + k * 14}" width="40" height="10" rx="5" fill="{TINT[c]}" stroke="{c}" stroke-width="1"/>')
    b += [text(46, cy + 64, "141 tokens", LABEL, INK, 700, "middle"), text(46, cy + 80, "width 2048", SMALL, MUTED, anchor="middle")]
    _arrow(b, 72, cy, 104, cy)
    for k in (2, 1):
        b.append(f'<rect x="{104 + 5 * k}" y="{cy - 84 + 5 * k}" width="524" height="150" rx="14" fill="none" stroke="{LM}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="104" y="{cy - 84}" width="524" height="150" rx="14" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b += [text(120, cy - 63, "Language model", LABEL, INK, 700), text(614, cy - 63, "× 16 layers", LABEL, INK, 700, "end")]
    _, _, end = layer_row(b, 104, cy, LM, "RMSNorm", "Attention", "16 heads × 128", "2048 → 6144 → 2048")
    _arrow(b, end, cy, 664, cy)
    for k in (2, 1):
        b.append(f'<rect x="{664 + 4 * k}" y="{cy - 32 + 4 * k}" width="148" height="64" rx="10" fill="#ffffff" stroke="{DIT}" stroke-width="1" opacity="0.5"/>')
    _box(b, 664, cy - 32, 148, 64, DIT, "Refining layers", "× 4, added by GR00T")
    _arrow(b, 820, cy, 852, cy)
    _box(b, 852, cy - 32, 130, 64, STATE, "141 features", "width 2048")

    # the language model's 28 layers
    y = 226
    for k in range(28):
        on = k < 16
        b.append(f'<rect x="{104 + k * 17}" y="{y}" width="13" height="56" rx="3" fill="{TINT[LM] if on else "#ffffff"}" '
                 f'stroke="{LM if on else "#cbd5e1"}" stroke-width="1.4"{"" if on else " stroke-dasharray=" + chr(34) + "3 3" + chr(34)}/>')
    b += [text(238, y + 76, "first 16 layers kept", LABEL, INK, 700, "middle"), text(476, y + 76, "last 12 removed", LABEL, MUTED, 600, "middle")]

    # who attends to whom
    b += [text(745, 206, "Who attends to whom", HEADING, INK, 700, "middle"), text(745, 221, "rows attend to columns", SMALL, MUTED, anchor="middle")]
    for mx, color, name, kind, on in ((640, LM, "Language model", "causal", lambda r, c: c <= r), (784, DIT, "Refining layers", "both ways", lambda r, c: True)):
        for r in range(7):
            for c in range(7):
                f, st = (TINT[color], color) if on(r, c) else ("#f8fafc", "#e2e8f0")
                b.append(f'<rect x="{mx + c * 10}" y="{232 + r * 10}" width="9" height="9" fill="{f}" stroke="{st}" stroke-width="0.8"/>')
        b += [text(mx + 35, 320, name, SMALL, INK, 700, "middle"), text(mx + 35, 335, kind, SMALL, MUTED, anchor="middle")]
    return svg(W, H, b)


def fig_dit():
    """A cross-attention and a self-attention layer. The pair repeats 16 times, and the denoising step sets every adaptive norm."""
    W, H, c1, c2 = 1000, 420, 146, 292
    b = [text(58, c1 - 2, "41 tokens", LABEL, INK, 700, "middle"), text(58, c1 + 16, "1 state, 40 actions", SMALL, MUTED, anchor="middle")]
    for k in (2, 1):
        b.append(f'<rect x="{136 + 5 * k}" y="{66 + 5 * k}" width="690" height="296" rx="14" fill="none" stroke="{DIT}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="136" y="66" width="690" height="296" rx="14" fill="#ffffff" stroke="{DIT}" stroke-width="1.6"/>')
    b.append(text(812, 90, "× 16", LABEL, INK, 700, "end"))
    _arrow(b, 116, c1, 136, c1)
    b.append(line(136, c1, 176, c1, INK, 1.6))
    n1, a1, end = layer_row(b, 176, c1, DIT, "Adaptive norm", "Cross-attention", "32 heads × 48", "1536 → 6144 → 1536", 170, 170)
    b.append(f'<path d="M{end},{c1} H786 V219 H156 V{c2} H176" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    n2, _, end = layer_row(b, 176, c2, DIT, "Adaptive norm", "Self-attention", "32 heads × 48", "1536 → 6144 → 1536", 170, 170)
    _arrow(b, end, c2, 866, c2)
    _box(b, 866, c2 - 26, 116, STEP_H, ACT, "Output", "to the decoder")

    # side inputs
    _box(b, n1 - 63, 14, 126, 32, STATE, "Denoising step")
    _arrow(b, n1, 46, n1, c1 - 48)
    _box(b, n2 - 63, 380, 126, 32, STATE, "Denoising step")
    _arrow(b, n2, 380, n2, c2 + 48)
    _box(b, a1 - 34, 14, 130, 32, LM, "13 text features")
    _box(b, a1 + 104, 14, 162, 32, VIS, "128 image features")
    b.append(f'<path d="M{a1 + 185},46 L{a1 + 185},56 L{a1},56" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    _arrow(b, a1, 46, a1, c1 - 32)
    b.append(text(a1 + 278, 35, "one per layer, in turn", SMALL, MUTED))
    return svg(W, H, b)


def fig_robots():
    """Flow matching with per-robot layers: one shared diffusion transformer between encoders and decoders picked by robot."""
    W, cy = 1000, 112
    b = []

    def chunk(x, color, clean):
        for r in range(8):
            for c in range(10):
                v = 0.3 + 0.6 * (0.5 + 0.5 * math.sin(0.6 * c + 0.5 * r)) if clean else (math.sin(17 * (r * 10 + c)) * 43758.5453) % 1
                b.append(f'<rect x="{x + c * 9}" y="{cy - 36 + r * 9}" width="7" height="7" rx="1.5" fill="{color}" opacity="{0.15 + 0.85 * v:.2f}"/>')

    def stack(x, w, label):
        for k in (3, 2, 1):
            b.append(f'<rect x="{x + 6 * k}" y="{cy - 32 - 6 * k}" width="{w}" height="64" rx="10" fill="#ffffff" stroke="{STATE}" stroke-width="1.2" opacity="0.6"/>')
        _box(b, x, cy - 32, w, 64, STATE, label, "one set per robot")

    chunk(24, MUTED, False)
    b.append(text(68, cy + 60, "noise", LABEL, INK, 700, "middle"))
    _arrow(b, 120, cy, 176, cy)
    b.append(f'<rect x="160" y="20" width="650" height="166" rx="14" fill="none" stroke="{DIT}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    b.append(text(796, 174, "× 4 steps", LABEL, INK, 700, "end"))
    stack(178, 140, "Encoder")
    _arrow(b, 318, cy, 360, cy)
    _box(b, 360, cy - 32, 220, LAYER_H, DIT, "Diffusion transformer", "shared by all robots")
    _arrow(b, 580, cy, 622, cy)
    stack(622, 140, "Decoder")
    _arrow(b, 810, cy, 866, cy)
    chunk(872, ACT, True)
    b.append(text(916, cy + 60, "40 actions", LABEL, INK, 700, "middle"))
    return svg(W, 204, b)


# ---------------------------------------------------------------- section 3

RESULTS = ROOT / "results" / "groot"


def one_denoising_step(tl):
    """Zoom window: the second of the 4 denoising steps. Each step computes two sine encodings near its start."""
    ks = tl["kernels"]
    idx = [i for i, (k, b) in enumerate(zip(ks, tl["blocks"])) if b == "action" and "sin_kernel" in k[5]]
    assert len(idx) == 8, f"expected 2 sines in each of 4 steps, found {len(idx)}"
    return ks[idx[2]][0], ks[idx[4]][0], "one denoising step"


# Section 2's FLOPs and bytes per block: the ViT, the language model, and the refining layers with the 4 denoising steps.
MODELS = [("groot", "GR00T N1.7, 40 actions", [(349.5e9, 1.784e9), (317.45e9, 2.776e9), (450.8e9, 10.22e9)], one_denoising_step)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("architecture.svg", fig_architecture), ("tokens.svg", fig_tokens), ("backbone.svg", fig_backbone),
                     ("diffusion-transformer.svg", fig_dit), ("robots.svg", fig_robots)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    for name, chart in ov.vb.section3_pair(ov.ve, RESULTS, MODELS, timeline_gpus=("Thor",), roofline=False):
        (OUT / name).write_text(chart)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
