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
    """The encoder shrinks 33 images to 9 latent frames in four levels, and the decoder grows them back, one row each.
    Each arrow says what the layer does in space (above) and in time (below)."""
    W, H = 1000, 450
    b = []

    def level(x, cy, h, size, ch, t, w=90):
        _box(b, x, cy - h / 2, w, h, VAE, f"{size} × {size}", f"{ch} channels")
        b.append(text(x + w / 2, cy + h / 2 + 18, f"{t} frames", SMALL, MUTED, anchor="middle"))
        return x + w

    def ops(x0, x1, cy, above, below=()):
        _arrow(b, x0, cy, x1, cy)
        m = (x0 + x1) / 2
        for k, s_ in enumerate(above):
            b.append(text(m, cy - 10 - 15 * (len(above) - 1 - k), s_, SMALL, MUTED, anchor="middle"))
        for k, s_ in enumerate(below):
            b.append(text(m, cy + 22 + 15 * k, s_, SMALL, MUTED, anchor="middle"))

    def latent(x, y, stacked):
        for j in ((2, 1, 0) if stacked else (0,)):
            if j:
                b.append(f'<rect x="{x + 5 * j - 2}" y="{y + 5 * j - 2}" width="44.8" height="44.8" rx="3" fill="#ffffff" '
                         f'stroke="{VID}" stroke-width="1.2" opacity="0.6"/>')
            else:
                frame(b, x, y, 42, VID)

    G = 75                                                   # the gap between two encoder levels, where the layer is named
    space, time_down, time_up = ["3 × 3 conv,", "stride 2"], ["time conv,", "stride 2"], ["time conv,", "2× frames"]

    # encoder
    b += [text(16, 30, "Encoder", HEADING, INK, 700), text(94, 30, "54M parameters, 2 residual blocks per level", SMALL, MUTED)]
    cy = 120
    b.append(photo("start", 16, cy - 28, 56, 56, "enc-in"))
    b += [text(44, cy + 46, "33 images", SMALL, INK, 700, "middle"), text(44, cy + 62, "224 × 224 × 3", SMALL, MUTED, anchor="middle")]
    _arrow(b, 72, cy, 84, cy)
    x = level(84, cy, 104, 224, 96, 33)
    for h, size, ch, t, below in ((84, 112, 192, 33, ()), (64, 56, 384, 17, time_down), (56, 28, 384, 9, time_down)):
        ops(x, x + G, cy, space, below)
        x = level(x + G, cy, h, size, ch, t)
    _arrow(b, x, cy, x + 14, cy)
    _box(b, x + 14, cy - 26, 80, STEP_H, VAE, "Attention", "per frame")
    x += 94
    _arrow(b, x, cy, x + 14, cy)
    _box(b, x + 14, cy - 26, 96, STEP_H, VAE, "Latent head", "384 → 32")
    x += 110
    _arrow(b, x, cy, x + 14, cy)
    latent(x + 18, cy - 26, True)
    b += [text(x + 44, cy + 46, "9 latent frames", SMALL, INK, 700, "middle"), text(x + 44, cy + 62, "16-channel mean", SMALL, MUTED, anchor="middle")]

    # decoder
    b.append(line(16, 222, 984, 222, "#e2e8f0", 1.4))
    b += [text(16, 254, "Decoder", HEADING, INK, 700), text(94, 254, "73M parameters, 3 residual blocks per level", SMALL, MUTED)]
    cy = 350
    latent(16, cy - 21, False)
    b += [text(37, cy + 42, "9 latent", SMALL, INK, 700, "middle"), text(37, cy + 58, "frames", SMALL, INK, 700, "middle")]
    _arrow(b, 62, cy, 76, cy)
    _box(b, 76, cy - 26, 94, STEP_H, VAE, "Input conv", "16 → 384")
    _arrow(b, 170, cy, 184, cy)
    _box(b, 184, cy - 26, 80, STEP_H, VAE, "Attention", "per frame")
    _arrow(b, 264, cy, 278, cy)
    x = level(278, cy, 56, 28, 384, 9)
    for h, size, ch, t, below in ((64, 56, 384, 17, time_up), (84, 112, 192, 33, time_up), (104, 224, 96, 33, ())):
        ops(x, x + 80, cy, ["2× up,", "3 × 3 conv"], below)
        x = level(x + 80, cy, h, size, ch, t)
    _arrow(b, x, cy, x + 14, cy)
    b.append(photo("lift", x + 18, cy - 28, 56, 56, "dec-out"))
    b += [text(x + 46, cy + 46, "33 frames", SMALL, INK, 700, "middle"), text(x + 46, cy + 62, "224 × 224 × 3", SMALL, MUTED, anchor="middle")]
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
    b.append(text(556, cy - 51, "× 4 steps, then 1 clean pass", LABEL, INK, 700, "end"))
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


# ---------------------------------------------------------------- section 3

import json  # noqa: E402

import charts  # noqa: E402 (common/ is on the path once the scripts above are loaded)
import plot_style  # noqa: E402

RESULTS = ROOT / "results" / "cosmos-policy"
# The step's parts, coloured as in the diagrams: the VAE purple, the transformer teal, and the decode, which acting
# does not need, amber.
PARTS = [("vae_encode", "VAE encode", "#6250d6"), ("dit", "Diffusion transformer", "#0e9aa7"),
         ("vae_decode", "VAE decode", "#eda100"), ("other", "Other", "#94a3b8")]
plot_style.COLOR.update({k: c for k, _, c in PARTS})
# Section 2's FLOPs and bytes per part: the VAE encode, one transformer pass and the VAE decode.
COST = {"vae_encode": (8.377e12, 21.84e9), "dit": (6.842e12, 16.55e9), "vae_decode": (14.114e12, 34.66e9)}
CHUNK_MS = 800                                              # 16 actions at LIBERO's 20 Hz


def runs(slug):
    return {r["case"]: r for r in json.loads((RESULTS / slug / f"{slug}.json").read_text())["runs"]}


def split(run):
    """ms per part of one timed step: each part's CUDA-event time, and the rest of the step as other."""
    ms = {k: run["stages"].get(k, {}).get("median_ms", 0.0) for k, _, _ in PARTS[:3]}
    ms["other"] = max(run["median_ms"] - sum(ms.values()), 0.0)
    return ms


def roofline_ms(peaks, passes=5, decode=True):
    f = ov.ve.floor_ms
    return f(*COST["vae_encode"], peaks) + passes * f(*COST["dit"], peaks) + (f(*COST["vae_decode"], peaks) if decode else 0)


def labelled(tl):
    """The part of every kernel: the innermost bench.py label, and kernels without one go with the part before them."""
    out, cur = [], "vae_encode"
    for b in tl["blocks"]:
        cur = b or cur
        out.append(cur)
    return out


def one_pass(ks, blocks, which=2):
    """Zoom window: the third transformer pass, from its first kernel to its last. blocks are bench.py's own labels.
    A pass has a few unlabelled kernels inside it, one or two at a time, while the sampler's work between two passes is
    a run of 60 to 120, so a gap of more than 20 unlabelled kernels separates two passes."""
    idx = [i for i, b in enumerate(blocks) if b == "dit"]
    passes, start = [], idx[0]
    for i, j in zip(idx, idx[1:]):
        if j - i > 20:
            passes.append((start, i))
            start = j
    passes.append((start, idx[-1]))
    a, z = passes[which]
    return ks[a][0], ks[z][0] + ks[z][1], "one transformer pass"


def fig_section3():
    """3.2 roofline vs measured, 3.3 timelines, 3.4 what has to run before the actions."""
    tls = ov.ve.load_timelines(RESULTS, "cosmos-policy-b1")
    bars, rows = [], []
    for slug, label, _ in plot_style.GPUS:
        path = RESULTS / slug / f"{slug}.json"
        if not path.exists():
            continue
        peaks = json.loads(path.read_text())["peaks"]
        ms = split(runs(slug)["gpu, 5 steps"])
        roof = roofline_ms(peaks)
        bars.append((label, roof, [ms[k] for k, _, _ in PARTS]))
        print(f"{label}: roofline {roof:.0f} ms, measured {sum(ms.values()):.0f} ms ({sum(ms.values()) / roof:.2f}x),",
              {k: round(v, 1) for k, v in ms.items()})
    roofline = ov.ve.fig_roofline_bars([("Cosmos Policy, 16 actions", bars)], "Time per step (ms)", parts=[(l, c) for _, l, c in PARTS])
    timeline = charts.fig_timeline([(label, tl, labelled(tl)) for label, tl in tls], PARTS[:3],
                                   lambda ks, t={id(tl["kernels"]): tl["blocks"] for _, tl in tls}: one_pass(ks, t[id(ks)]),
                                   section_avg=True)
    return roofline, timeline, fig_before_action()


VARIANTS = [("gpu, 5 steps", "5 steps + future video"), ("gpu, 1 steps, no decode", "1 step, actions only"),
            ("gpu, 5 steps, no decode", "5 steps, actions only"), ("gpu, 10 steps, no decode", "10 steps, actions only")]


def fig_before_action():
    """Each GPU's step in four variants, stacked by part, against the time a chunk of 16 actions lasts."""
    groups = [(label, runs(slug)) for slug, label, _ in plot_style.GPUS if (RESULTS / slug / f"{slug}.json").exists()]
    left, right, top, bh, gap, w = 220, 140, 70, 24, 10, plot_style.WIDTH
    pw = w - left - right
    vmax = max(max(r[c]["median_ms"] for c, _ in VARIANTS) for _, r in groups)
    vmax = max(vmax, CHUNK_MS) * 1.04
    xs = lambda v: left + v / vmax * pw
    h = top + len(groups) * (28 + len(VARIANTS) * (bh + gap) + 14) + 40
    b = plot_style.legend([(lab, c) for _, lab, c in PARTS], left, 28)
    cx = xs(CHUNK_MS)
    gaps = []                                       # (top, bottom) of each label the chunk line must not cross
    y = top
    for label, r in groups:
        b.append(text(16, y + 14, label, HEADING, INK, 700))
        y += 28
        for case, name in VARIANTS:
            ms = split(r[case])
            b.append(text(left - 12, y + bh / 2 + 5, name, LABEL, INK, 600, "end"))
            x = left
            for k, _, color in PARTS:
                seg = xs(ms[k]) - left
                if seg > 0:
                    b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
                x += seg
            total = r[case]["median_ms"]
            note = f"{total:.0f} ms"
            b.append(text(x + 8, y + bh / 2 + 5, note, LABEL, INK, 700))
            if x - 4 <= cx <= x + 8 + 8.6 * len(note) + 4:
                gaps.append((y - 2, y + bh + 2))
            y += bh + gap
        y += 14
    y0 = top - 4                                    # the chunk line, broken wherever a label sits on it
    for g0, g1 in gaps + [(y - 14, y - 14)]:
        b.insert(0, line(cx, y0, cx, g0, MUTED, 1.4, "5 4"))
        y0 = g1
    b.append(text(cx, top - 10, "a chunk lasts 0.8 s", SMALL, MUTED, anchor="middle"))
    b += [line(left, y - 6, left + pw, y - 6, MUTED), text(left, y + 10, "0", SMALL, MUTED, anchor="middle"),
          text(left + pw / 2, y + 26, "Time per chunk of 16 actions (ms)", SMALL, MUTED, anchor="middle")]
    for v in range(200, int(vmax), 200):
        b.append(text(xs(v), y + 10, f"{v}", SMALL, MUTED, anchor="middle"))
    return svg(w, h + 10, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("latent-video.svg", fig_latent), ("vae.svg", fig_vae), ("transformer.svg", fig_transformer),
                     ("denoising.svg", fig_denoising), ("planning.svg", fig_planning)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    if RESULTS.exists():
        for name, chart in zip(("ideal-vs-measured.svg", "timeline.svg", "before-the-action.svg"), fig_section3()):
            (OUT / name).write_text(chart)
            print("wrote", OUT / name)


if __name__ == "__main__":
    main()
