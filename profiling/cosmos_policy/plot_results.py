"""Draw the figures of the Cosmos Policy note.

Writes SVGs to docs/assets/cosmos-policy/. The diagrams embed the scene photos docs/assets/history-of-wams/scene-*.jpg
and the camera photos docs/assets/cosmos-policy/photo-*.jpg.
The drawing helpers and colours come from the OpenVLA and A History of WAMs notes' scripts.

Usage (from the repo root):  python profiling/cosmos_policy/plot_results.py
"""

import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "cosmos-policy"
SCENES = ROOT / "docs" / "assets" / "history-of-wams"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ov = _load("ov_plot", "profiling/openvla/plot_results.py")
wam = _load("wam_plot", "profiling/wam_history/plot_results.py")
svg, text, line, _arrow, _route, _box, TINT = ov.svg, ov.text, ov.line, ov._arrow, ov._route, ov._box, ov.TINT
INK, MUTED, LM, VAE, ACT, STATE, PINK = ov.INK, ov.MUTED, ov.LM, ov.VIS, ov.ACT, ov.STATE, ov.HEAD
VID = wam.VID                                                    # the video model, teal as in the history diagram
TINT[VID] = wam.TINT[VID]
from plot_style import HEADING, LABEL, SMALL, STEP_H  # noqa: E402 (common/ is on the path once the scripts above are loaded)
EDGE = "#94a3b8"

# The 9 latent frames on LIBERO: (name, second line, colour, images before the VAE, photo or None, what is written over it)
FRAMES = [("blank", "", EDGE, 1, None, "blank"), ("state", "", STATE, 4, None, "9 numbers"), ("wrist", "", VID, 4, "wrist", "image"),
          ("workspace", "", VID, 4, "workspace", "image"), ("actions", "", PINK, 4, None, "16 × 7 numbers"),
          ("future", "state", STATE, 4, None, "9 numbers"), ("future", "wrist", VID, 4, "future-wrist", "image"),
          ("future", "workspace", VID, 4, "future-workspace", "image"), ("value", "", LM, 4, None, "1 number")]


def photo(name, x, y, w, h, cid):
    return wam.photo(SCENES / f"scene-{name}.jpg", x, y, w, h, cid)


def frame(b, x, y, s, color, noisy=False, n=6):
    """A latent frame as a small grid of cells, plain for a clean frame and speckled for noise."""
    cell = s / n
    for r in range(n):
        for c in range(n):
            v = (math.sin(17 * (r * n + c) + 3 * x) * 43758.5453) % 1 if noisy else 0.55 + 0.35 * math.sin(0.9 * c + 0.7 * r)
            fill = color
            b.append(f'<rect x="{x + c * cell:.1f}" y="{y + r * cell:.1f}" width="{cell - 1.2:.1f}" height="{cell - 1.2:.1f}" rx="1" '
                     f'fill="{fill}" opacity="{0.15 + 0.75 * v:.2f}"/>')
    b.append(f'<rect x="{x - 2}" y="{y - 2}" width="{s + 2.8:.1f}" height="{s + 2.8:.1f}" rx="3" fill="none" stroke="{color}" stroke-width="1.4"/>')


def bars(b, x, y, n, w, h, color, filled=True):
    """An action chunk as a row of bars of different heights."""
    step = w / n
    for k in range(n):
        bh = h * (0.45 + 0.45 * (0.5 + 0.5 * math.sin(0.7 * k + 0.6)))
        b.append(f'<rect x="{x + k * step:.1f}" y="{y + h - bh:.1f}" width="{step - 2:.1f}" height="{bh:.1f}" rx="1.5" '
                 f'fill="{TINT[ACT] if filled else "#ffffff"}" stroke="{color}" stroke-width="1.2"/>')


def dashed_box(b, x, y, w, h, color, label, sub):
    wam.box(b, x, y, w, h, color if color in wam.TINT else wam.ENC, label, sub, dash=True)


def fig_latent():
    """At inference: 33 images go through the VAE into 9 latent frames. The state is written into its frame, the 5 predicted
    frames start as noise, and after denoising the actions, the future and the value are read out of their frames."""
    W, H = 1000, 528
    x0, cw = 156, 92
    cx = [x0 + cw * k + cw / 2 for k in range(9)]
    b = []

    # which frames are given and which are predicted
    for a, c, lab in ((0, 3, "given"), (4, 8, "predicted")):
        l, r = cx[a] - 42, cx[c] + 42
        b.append(f'<path d="M{l},36 L{l},30 L{r},30 L{r},36" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        b.append(text((l + r) / 2, 22, lab, LABEL, INK, 700, "middle"))
    for k, (n1, n2, *_rest) in enumerate(FRAMES):
        b.append(text(cx[k], 56, n1, SMALL, INK, 700, "middle"))
        if n2:
            b.append(text(cx[k], 71, n2, SMALL, INK, 700, "middle"))
    rows = ((126, "Video", "1 + 8 × 4 = 33 images"), (310, "Latent frames", "28 × 28 × 16 each"), (470, "Read out", "after denoising"))
    for y, t1, t2 in rows:
        b += [text(20, y, t1, LABEL, INK, 700), text(20, y + 17, t2, SMALL, MUTED)]

    # the video: a blank image first, then each of the other eight four times
    for k, (_, _, color, n, pic, _w) in enumerate(FRAMES):
        s, top = 52, 90
        x = cx[k] - s / 2 - 6
        for j in range(n - 1, -1, -1):
            xx, yy = x + 4 * j, top + 4 * j
            if j == 0 and pic:
                b.append(wam.photo(OUT / f"photo-{pic}.jpg", xx, yy, s, s, f"img-{k}"))
            else:
                b.append(f'<rect x="{xx}" y="{yy}" width="{s}" height="{s}" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.2"'
                         f'{"" if pic and j else " stroke-dasharray=" + chr(34) + "4 3" + chr(34)}/>')
        b.append(text(cx[k], 174, f"{n} {'copies' if pic else 'blank'}", SMALL, MUTED, anchor="middle"))
        _arrow(b, cx[k], 180, cx[k], 196)
    _box(b, x0 + 4, 196, cw * 9 - 8, 32, VAE, "Video VAE")

    # the transformer's input: the state written in, the predicted frames as noise
    for k, (name, _n2, color, _n, pic, _w) in enumerate(FRAMES):
        if k == 1:
            _arrow(b, cx[k], 228, cx[k], 240)
            b.append(f'<rect x="{cx[k] - 40}" y="240" width="80" height="24" rx="6" fill="{TINT[STATE]}" stroke="{STATE}" stroke-width="1.4"/>')
            b.append(text(cx[k], 257, "9 numbers", SMALL, INK, 700, "middle"))
            _arrow(b, cx[k], 264, cx[k], 284)
        else:
            _arrow(b, cx[k], 228, cx[k], 284)
        frame(b, cx[k] - 24, 288, 48, color, noisy=k >= 4)
        b.append(text(cx[k], 356, ("blank", "written in", "image", "image")[k] if k < 4 else "noise", SMALL, MUTED, anchor="middle"))
        _arrow(b, cx[k], 364, cx[k], 382)
    _box(b, x0 + 4, 382, cw * 9 - 8, 32, VID, "Diffusion transformer")

    # what is read out of the denoised frames
    for k in range(4, 9):
        _arrow(b, cx[k], 414, cx[k], 438)
    bars(b, cx[4] - 40, 446, 12, 80, 40, ACT)
    b.append(f'<rect x="{cx[5] - 40}" y="454" width="80" height="24" rx="6" fill="{TINT[STATE]}" stroke="{STATE}" stroke-width="1.4"/>')
    b.append(text(cx[5], 471, "9 numbers", SMALL, INK, 700, "middle"))
    for k in (6, 7):
        frame(b, cx[k] - 24, 442, 48, VID)
    b.append(f'<rect x="{cx[8] - 40}" y="454" width="80" height="24" rx="6" fill="{TINT[LM]}" stroke="{LM}" stroke-width="1.4"/>')
    b.append(text(cx[8], 471, "1 number", SMALL, INK, 700, "middle"))
    for k, lab in ((4, "16 actions × 7"), (5, "future state"), (6, "image"), (7, "image"), (8, "value")):
        b.append(text(cx[k], 512, lab, SMALL, MUTED, anchor="middle"))
    return svg(W, H, b)


def fig_vae():
    """The encoder shrinks 33 images to 9 latent frames in four levels, and the decoder grows them back."""
    W, H = 1000, 420
    b = []

    def level(x, cy, w, h, size, ch, t):
        _box(b, x, cy - h / 2, w, h, VAE, f"{size} × {size}", f"{ch} channels")
        b.append(text(x + w / 2, cy + h / 2 + 18, f"{t} frames", SMALL, MUTED, anchor="middle"))

    def gap(x, cy, words):
        b.append(text(x, cy - 10, words[0], SMALL, MUTED, anchor="middle"))
        if len(words) > 1:
            b.append(text(x, cy + 22, words[1], SMALL, MUTED, anchor="middle"))

    # encoder
    cy = 120
    b += [text(20, 30, "Encoder", HEADING, INK, 700), text(98, 30, "54M parameters, 2 residual blocks per level", SMALL, MUTED)]
    b.append(photo("start", 20, cy - 36, 72, 72, "enc-in"))
    b += [text(56, cy + 56, "33 images", SMALL, INK, 700, "middle"), text(56, cy + 72, "224 × 224 × 3", SMALL, MUTED, anchor="middle")]
    _arrow(b, 96, cy, 114, cy)
    for x, w, h, size, ch, t in ((114, 108, 104, 224, 96, 33), (290, 100, 84, 112, 192, 33), (458, 100, 64, 56, 384, 17), (626, 100, 56, 28, 384, 9)):
        level(x, cy, w, h, size, ch, t)
    for x0, x1, words in ((222, 290, ["H, W ÷ 2"]), (390, 458, ["H, W ÷ 2", "33 → 17"]), (558, 626, ["H, W ÷ 2", "17 → 9"])):
        _arrow(b, x0, cy, x1, cy)
        gap((x0 + x1) / 2, cy, words)
    _arrow(b, 726, cy, 746, cy)
    _box(b, 746, cy - 26, 84, STEP_H, VAE, "Attention", "per frame")
    _arrow(b, 830, cy, 852, cy)
    for j in (2, 1, 0):
        frame(b, 862 + 6 * j, cy - 34 + 6 * j, 46, VID) if j == 0 else b.append(
            f'<rect x="{862 + 6 * j - 2}" y="{cy - 34 + 6 * j - 2}" width="48.8" height="48.8" rx="3" fill="#ffffff" stroke="{VID}" stroke-width="1.2" opacity="0.6"/>')
    b += [text(900, cy + 56, "9 latent frames", SMALL, INK, 700, "middle"), text(900, cy + 72, "28 × 28 × 16", SMALL, MUTED, anchor="middle")]

    # decoder
    cy = 316
    b.append(line(20, 220, 980, 220, "#e2e8f0", 1.4))
    b += [text(20, 254, "Decoder", HEADING, INK, 700), text(98, 254, "73M parameters, 3 residual blocks per level", SMALL, MUTED)]
    frame(b, 38, cy - 23, 46, VID)
    b += [text(62, cy + 56, "9 latent frames", SMALL, INK, 700, "middle"), text(62, cy + 72, "28 × 28 × 16", SMALL, MUTED, anchor="middle")]
    _arrow(b, 96, cy, 116, cy)
    _box(b, 116, cy - 26, 84, STEP_H, VAE, "Attention", "per frame")
    _arrow(b, 200, cy, 220, cy)
    for x, w, h, size, ch, t in ((220, 100, 56, 28, 384, 9), (388, 100, 64, 56, 384, 17), (556, 100, 84, 112, 192, 33), (724, 108, 104, 224, 96, 33)):
        level(x, cy, w, h, size, ch, t)
    for x0, x1, words in ((320, 388, ["H, W × 2", "9 → 17"]), (488, 556, ["H, W × 2", "17 → 33"]), (656, 724, ["H, W × 2"])):
        _arrow(b, x0, cy, x1, cy)
        gap((x0 + x1) / 2, cy, words)
    _arrow(b, 832, cy, 862, cy)
    b.append(photo("lift", 870, cy - 36, 72, 72, "dec-out"))
    b += [text(906, cy + 56, "33 decoded frames", SMALL, INK, 700, "middle"), text(906, cy + 72, "224 × 224 × 3 each", SMALL, MUTED, anchor="middle")]
    return svg(W, H, b)


def fig_transformer():
    """One block: self-attention, cross-attention to the instruction and an MLP, each after an adaptive norm set by the noise level."""
    W, H, cy = 1000, 300, 190
    b = []

    def sub(x, label, note):
        b.append(f'<rect x="{x}" y="{cy - 48}" width="26" height="96" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">Adaptive norm</text>')
        _arrow(b, x + 26, cy, x + 40, cy)
        _box(b, x + 40, cy - 32, 150, 64, VID, label, note)
        add = x + 214
        _arrow(b, x + 190, cy, add - 10, cy)
        b.append(f'<circle cx="{add}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>')
        b.append(text(add, cy + 5, "+", LABEL, INK, 700, "middle"))
        b.append(f'<path d="M{x - 12},{cy} L{x - 12},{cy - 58} L{add},{cy - 58} L{add},{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        return add + 10

    b += [text(60, cy - 4, "1,764 tokens", LABEL, INK, 700, "middle"), text(60, cy + 13, "width 2048", SMALL, MUTED, anchor="middle")]
    for k in (2, 1):
        b.append(f'<rect x="{120 + 5 * k}" y="{100 + 5 * k}" width="730" height="170" rx="14" fill="none" stroke="{VID}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="120" y="100" width="730" height="170" rx="14" fill="#ffffff" stroke="{VID}" stroke-width="1.6"/>')
    b.append(text(836, 125, "× 28 blocks", LABEL, INK, 700, "end"))
    _arrow(b, 112, cy, 120, cy)
    b.append(line(120, cy, 150, cy, INK, 1.6))
    x = 150
    for label, note in (("Self-attention", "16 heads × 128"), ("Cross-attention", "reads the instruction"), ("MLP", "2048 → 8192 → 2048")):
        nxt = sub(x, label, note)
        if label != "MLP":
            _arrow(b, nxt, cy, nxt + 14, cy)
        x = nxt + 14
    _arrow(b, x - 14, cy, 888, cy)
    b += [text(940, cy - 4, "1,764 tokens", LABEL, INK, 700, "middle"), text(940, cy + 13, "denoised", SMALL, MUTED, anchor="middle")]

    # side inputs: the noise level to every norm, and the instruction to cross-attention
    _box(b, 120, 14, 140, 32, STATE, "Noise level")
    b.append(f'<path d="M190,46 L190,70" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    b.append(line(163, 70, 163 + 2 * 224, 70, INK, 1.6))
    for k in range(3):
        _arrow(b, 163 + 224 * k, 70, 163 + 224 * k, cy - 48)
    _box(b, 384, 14, 236, 32, LM, "512 text tokens, width 1024")
    _arrow(b, 502, 46, 502, cy - 32)
    return svg(W, H, b)


def fig_denoising():
    """Six passes of the transformer turn the five noisy frames into actions, a future and a value. Only the actions are used to act."""
    W, H, cy = 1000, 330, 160
    b = []
    for k in range(9):
        r, c = divmod(k, 3)
        frame(b, 24 + 36 * c, cy - 52 + 36 * r, 28, FRAMES[k][2], noisy=k >= 4, n=4)
    b += [text(74, cy + 80, "9 latent frames", LABEL, INK, 700, "middle"), text(74, cy + 96, "the last 5 start as noise", SMALL, MUTED, anchor="middle")]
    _arrow(b, 134, cy, 170, cy)
    for k in (2, 1):
        b.append(f'<rect x="{170 + 5 * k}" y="{cy - 78 + 5 * k}" width="400" height="156" rx="14" fill="none" stroke="{VID}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="170" y="{cy - 78}" width="400" height="156" rx="14" fill="#ffffff" stroke="{VID}" stroke-width="1.6"/>')
    b.append(text(556, cy - 51, "× 5 steps, then 1 clean pass", LABEL, INK, 700, "end"))
    _box(b, 190, cy - 26, 190, STEP_H, VID, "Diffusion transformer", "28 blocks, 1,764 tokens")
    _arrow(b, 380, cy, 410, cy)
    _box(b, 410, cy - 26, 140, STEP_H, STATE, "Solver step", "noise 80 → 4")
    b.append(text(370, cy + 58, "the first 4 frames stay as they are", SMALL, MUTED, anchor="middle"))

    # what each denoised frame is used for
    b.append(line(570, cy, 610, cy, INK, 1.6))
    b.append(line(610, cy - 100, 610, cy + 100, INK, 1.6))
    rows = ((cy - 100, PINK, "Action frame"), (cy, VID, "Future images"), (cy + 100, LM, "Future state, value"))
    for y, color, lab in rows:
        _arrow(b, 610, y, 636, y)
        _box(b, 636, y - 22, 150, 44, color, lab)
        _arrow(b, 786, y, 818, y)
    bars(b, 822, cy - 126, 16, 120, 44, ACT)
    b += [text(882, cy - 66, "16 actions × 7", SMALL, INK, 700, "middle")]
    dashed_box(b, 822, cy - 26, 158, STEP_H, VAE, "VAE decode", "not needed to act")
    b.append(text(822, cy + 105, "not needed to act", SMALL, MUTED))
    return svg(W, H, b)


def fig_planning():
    """Best of N: the policy proposes N chunks, the planning model predicts each one's future and its value, and the best chunk runs."""
    W, H = 1000, 344
    ys = (70, 170, 296)
    b = [photo("start", 20, 140, 100, 80, "now"), text(70, 240, "now", SMALL, MUTED, anchor="middle")]
    _arrow(b, 120, 180, 150, 180)
    _box(b, 150, 150, 120, 60, VID, "Policy", "N samples")
    b.append(line(270, 180, 290, 180, INK, 1.6))
    b.append(line(290, ys[0], 290, ys[2], INK, 1.6))
    b.append(text(560, 240, "⋮", HEADING, MUTED, 700, "middle"))
    scores = (0.55, 0.9, 0.35)
    for k, y in enumerate(ys):
        best = k == 1
        _arrow(b, 290, y, 310, y)
        bars(b, 314, y - 20, 8, 72, 38, ACT)
        b.append(text(350, y + 34, f"chunk {'N' if k == 2 else k + 1}", SMALL, MUTED, anchor="middle"))
        _arrow(b, 390, y, 414, y)
        _box(b, 414, y - 26, 130, STEP_H, VID, "Planning model", "3 futures")
        _arrow(b, 544, y, 568, y)
        for j, f in enumerate(("reach", "grasp", "lift")):
            b.append(photo(f, 572 + 42 * j, y - 19, 38, 38, f"f{k}{j}"))
        _arrow(b, 698, y, 722, y)
        _box(b, 722, y - 26, 110, STEP_H, LM, "Value", "5 per future")
        _arrow(b, 832, y, 856, y)
        b.append(f'<rect x="856" y="{y - 9}" width="90" height="18" rx="4" fill="#ffffff" stroke="{EDGE}" stroke-width="1.2"/>')
        b.append(f'<rect x="856" y="{y - 9}" width="{90 * scores[k]:.0f}" height="18" rx="4" fill="{TINT[LM]}" stroke="{LM}" stroke-width="1.2"/>')
        if best:
            b.append(f'<rect x="304" y="{y - 46}" width="684" height="92" rx="12" fill="none" stroke="{ACT}" stroke-width="2"/>')
            b.append(text(901, y + 32, "best, runs", SMALL, ACT, 700, "middle"))
    return svg(W, H, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("latent-video.svg", fig_latent), ("vae.svg", fig_vae), ("transformer.svg", fig_transformer),
                     ("denoising.svg", fig_denoising), ("planning.svg", fig_planning)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
