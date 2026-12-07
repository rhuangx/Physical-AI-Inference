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
EDGE = "#94a3b8"


def pills(b, x, y, n, color, step=27):
    for k in range(n):
        b.append(f'<rect x="{x + k * step}" y="{y}" width="22" height="12" rx="6" fill="none" stroke="{color}" stroke-width="1.6"/>')


def fig_architecture():
    """One step: two cameras and the instruction through the VLM, whose features the diffusion transformer reads 4 times."""
    W, H = 1000, 300
    b = [text(120, 22, "Instruction", 16, INK, 700, "middle"),
         f'<rect x="20" y="32" width="200" height="36" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>',
         text(120, 55, "“pick up the apple”", 13, MUTED, anchor="middle"), text(120, 96, "Images", 16, INK, 700, "middle"),
         f'<rect x="280" y="14" width="500" height="270" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
         text(530, 44, "GR00T N1.7", 22, INK, 800, "middle"), text(530, 64, "3.1B parameters", 13, MUTED, anchor="middle")]
    _route(b, [(220, 50), (250, 50), (250, 106), (390, 106)])
    for k, name in enumerate(("workspace", "wrist")):
        cy = 146 + 84 * k
        b.append(photo(f"pi0-{name}.jpg", 20, cy - 36, 200, 72, f"gr{name}"))
        _arrow(b, 220, cy, 306, cy)
        b.append(f'<polygon points="298,{cy + 19} 366,{cy + 19} 356,{cy - 19} 308,{cy - 19}" fill="{TINT[VIS]}" stroke="{VIS}" stroke-width="1.6"/>')
        b.append(text(332, cy + 6, "ViT", 13, INK, 700, "middle"))
        _arrow(b, 362, cy, 390, cy)
    for x, w, color, l1, l2 in ((390, 160, LM, "Cosmos-", "Reason2"), (584, 150, DIT, "Diffusion", "transformer")):
        b.append(f'<rect x="{x}" y="84" width="{w}" height="180" rx="12" fill="{TINT[color]}" stroke="{color}" stroke-width="1.6"/>')
        b += [text(x + w / 2, 170, l1, 16, INK, 700, "middle"), text(x + w / 2, 190, l2, 16, INK, 700, "middle")]
        pills(b, x + w / 2 - 65, 104, 5, color)
        pills(b, x + w / 2 - 65, 232, 5, color)
    _arrow(b, 550, 180, 584, 180)
    b += [text(757, 185, "× 4", 15, DIT, 700, "middle"), text(659, 278, "state, noise", 12, MUTED, anchor="middle")]
    _arrow(b, 734, 118, 812, 118)
    b.append(text(901, 72, "Action chunk", 16, INK, 700, "middle"))
    b.append(f'<rect x="812" y="82" width="178" height="68" rx="10" fill="#ffffff" stroke="{ACT}" stroke-width="1.6"/>')
    for k, hgt in enumerate((20, 28, 34, 30, 24, 30, 36, 26, 20)):
        b.append(f'<rect x="{828 + k * 17}" y="{140 - hgt}" width="11" height="{hgt}" rx="2" fill="{TINT[ACT]}" stroke="{ACT}" stroke-width="1"/>')
    _arrow(b, 901, 150, 901, 168)
    b.append(photo("rt1-robot.jpg", 812, 168, 178, 112, "grbot"))
    return svg(W, H, b)


def fig_tokens():
    """A 256 x 256 image as 256 patches, through the ViT, merged four to one into 64 tokens, and the 141-token sequence."""
    W = 1000
    b = []
    for k, name in enumerate(("workspace", "wrist")):
        cy = 66 + 112 * k
        b.append(photo(f"pi0-{name}.jpg", 20, cy - 24, 130, 48, f"tk{name}"))
        b.append(text(85, cy + 42, name, 12, MUTED, anchor="middle"))
        _arrow(b, 150, cy, 186, cy)
        ov._grid(b, 188, cy - 38, 16, 4.8, VIS)
        _arrow(b, 268, cy, 300, cy)
        _arrow(b, 430, cy, 462, cy)
        ov._grid(b, 464, cy - 38, 8, 9.6, VIS)
        b.append(line(544, cy, 576, cy, INK, 1.6))
    b += [text(226, 238, "256 patches", 13, INK, 700, "middle"), text(502, 238, "64 tokens", 13, INK, 700, "middle")]
    b.append(f'<rect x="300" y="20" width="130" height="204" rx="10" fill="{TINT[VIS]}" stroke="{VIS}" stroke-width="1.6"/>')
    b += [text(365, 118, "ViT", 17, INK, 700, "middle"), text(365, 138, "24 layers", 12, MUTED, anchor="middle")]
    b.append(line(576, 66, 576, 178, INK, 1.6))
    _arrow(b, 576, 122, 606, 122)
    scale, x = 370 / 141, 610
    b.append(text(610, 92, "141 tokens", 15, INK, 700))
    for n, color, lab in ((64, VIS, "64"), (64, VIS, "64"), (13, LM, "")):
        b.append(f'<rect x="{x:.1f}" y="104" width="{n * scale:.1f}" height="36" fill="{TINT[color]}" stroke="{color}" stroke-width="1.2"/>')
        if lab:
            b.append(text(x + n * scale / 2, 127, lab, 14, INK, 700, "middle"))
        x += n * scale
    b.append(text(980, 160, "13 text", 12, MUTED, anchor="end"))
    return svg(W, 252, b)


def fig_backbone():
    """The VLM keeps 16 of its 28 layers, and 4 extra layers refine its output before the diffusion transformer reads it."""
    W, cy = 1000, 92
    b = [text(58, cy - 2, "141 tokens", 14, INK, 700, "middle"), text(58, cy + 16, "width 2048", 12, MUTED, anchor="middle")]
    _arrow(b, 104, cy, 136, cy)
    for k in range(28):
        on = k < 16
        b.append(f'<rect x="{138 + k * 17}" y="{cy - 40}" width="13" height="80" rx="3" fill="{TINT[LM] if on else "#ffffff"}" '
                 f'stroke="{LM if on else "#cbd5e1"}" stroke-width="1.4"{"" if on else " stroke-dasharray=" + chr(34) + "3 3" + chr(34)}/>')
    b += [text(272, cy + 64, "16 layers kept", 13, INK, 700, "middle"), text(510, cy + 64, "12 removed", 13, MUTED, 600, "middle")]
    _route(b, [(402, cy - 40), (402, cy - 62), (640, cy - 62), (640, cy), (676, cy)])
    for k in range(4):
        b.append(f'<rect x="{678 + k * 22}" y="{cy - 40}" width="17" height="80" rx="3" fill="{TINT[DIT]}" stroke="{DIT}" stroke-width="1.4"/>')
    b.append(text(720, cy + 64, "4 more layers", 13, INK, 700, "middle"))
    _arrow(b, 764, cy, 800, cy)
    _box(b, 800, cy - 30, 180, 60, STATE, "141 features", "read in every denoising step", size=15)
    return svg(W, 172, b)


def fig_dit():
    """Four of the diffusion transformer's layers, repeated 8 times: cross-attention to the text, self, to the images, self."""
    W, cy = 1000, 150
    b = [text(62, cy - 2, "41 tokens", 14, INK, 700, "middle"), text(62, cy + 16, "1 state, 40 actions", 12, MUTED, anchor="middle")]
    _arrow(b, 122, cy, 150, cy)
    for k in (2, 1):
        b.append(f'<rect x="{150 + 5 * k}" y="{cy - 56 + 5 * k}" width="690" height="112" rx="14" fill="none" stroke="{DIT}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="150" y="{cy - 56}" width="690" height="112" rx="14" fill="#ffffff" stroke="{DIT}" stroke-width="1.6"/>')
    b.append(text(826, cy + 44, "× 8", 14, INK, 700, "end"))
    for k, (lab, src, color) in enumerate((("Cross-attention", "13 text features", LM), ("Self-attention", None, None),
                                           ("Cross-attention", "128 image features", VIS), ("Self-attention", None, None))):
        x = 168 + k * 166
        _box(b, x, cy - 28, 140, 56, DIT, lab, size=14)
        _arrow(b, x + 140, cy, x + 166 if k < 3 else 868, cy)
        if src:
            _box(b, x - 6, 20, 152, 38, color, src, size=13)
            _arrow(b, x + 70, 58, x + 70, cy - 28)
    _box(b, 868, cy - 28, 112, 56, ACT, "Velocity", "40 actions", size=14)
    return svg(W, 224, b)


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
        _box(b, x, cy - 32, w, 64, STATE, label, "one set per robot", size=14)

    chunk(24, MUTED, False)
    b.append(text(68, cy + 60, "noise", 13, INK, 700, "middle"))
    _arrow(b, 120, cy, 176, cy)
    b.append(f'<rect x="160" y="20" width="650" height="166" rx="14" fill="none" stroke="{DIT}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    b.append(text(796, 174, "× 4 steps", 14, INK, 700, "end"))
    stack(178, 140, "Encoder")
    _arrow(b, 318, cy, 360, cy)
    _box(b, 360, cy - 38, 220, 76, DIT, "Diffusion transformer", "shared by all robots", size=16)
    _arrow(b, 580, cy, 622, cy)
    stack(622, 140, "Decoder")
    _arrow(b, 810, cy, 866, cy)
    chunk(872, ACT, True)
    b.append(text(916, cy + 60, "40 actions", 13, INK, 700, "middle"))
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
    for name, chart in ov.vb.section3_pair(ov.ve, RESULTS, MODELS):
        (OUT / name).write_text(chart)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
