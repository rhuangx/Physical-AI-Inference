"""Draw the figures of the Cosmos 3 Edge note.

Writes SVGs to docs/assets/cosmos-3-edge/. The model diagram is drawn with the A History of WAMs note's helper, and the
others reuse the DreamZero and Cosmos Policy notes' helpers, colours and camera photos. Sizes come from the
Cosmos3-Edge-Policy-DROID checkpoint and the released policy server.

Usage (from the repo root):  python profiling/cosmos3_edge/plot_results.py
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "cosmos-3-edge"
_spec = importlib.util.spec_from_file_location("dz_plot", ROOT / "profiling" / "dreamzero" / "plot_results.py")
dz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dz)
cp, wam = dz.cp, dz.cp.wam
svg, text, line, _arrow, _box, TINT = cp.svg, cp.text, cp.line, cp._arrow, cp._box, cp.TINT
INK, MUTED, LM, ENC, VID, PINK, STATE, ACT, EDGE = cp.INK, cp.MUTED, cp.LM, cp.VAE, cp.VID, cp.PINK, cp.STATE, cp.ACT, cp.EDGE
from plot_style import HEADING, LABEL, LAYER_H, SMALL, STEP_H  # noqa: E402 (common/ is on the path once the script above is loaded)

TEXT_TOKENS, EMPTY_TOKENS = 105, 17                 # the instruction and the empty prompt, as the released tokenizer counts them (results text-tokens.json)
FRAME_TOKENS, LATENT_FRAMES, ACTIONS = 17 * 23, 9, 32
GEN_TOKENS = FRAME_TOKENS * LATENT_FRAMES + 1 + ACTIONS
TIMESTEPS = (999, 937, 833, 624)                    # 4 UniPC steps, shift 5


def fig_model():
    """The model in the layout of the other WAM diagrams."""
    return wam.fig_unified(
        "Cosmos 3 Edge", "4B parameters",
        ((LM, "Reasoner", "tower, text only"), (ENC, "Video VAE", "Wan2.2, 1 frame"), (STATE, "Linear layer", "first action row")),
        "Generator tower", "4 steps, 2 passes each",
        [(VID, "Noisy video", "8 latent frames"), (PINK, "Noisy actions", "2.13 s of motion")],
        "Denoises video and actions together", ("Future video", ("reach", "grasp", "lift"), "not decoded to act"),
        ACTIONS, "at 15 Hz", views=3, state="joints and gripper")


def fig_frame():
    """Three cameras become one frame, padded to the 480p bucket, the VAE makes 34 x 46 latents and 2 x 2 patches make
    391 tokens. Below, every token of one pass drawn to scale."""
    W, H = 1000, 480
    b = []
    for k, (name, lab, size) in enumerate((("wrist", "wrist", "360 × 640"), ("left", "left exterior", "180 × 320"),
                                           ("right", "right exterior", "180 × 320"))):
        y = 34 + 72 * k
        b.append(dz.photo(name, 20, y, 84, 47, f"cam{k}"))
        b += [text(114, y + 20, lab, SMALL, INK, 700), text(114, y + 37, size, SMALL, MUTED)]
    _arrow(b, 214, 110, 240, 110)
    # the frame: the wrist view on top, the two exteriors below, then the padding to 544 x 736
    fx, fy, fw, fh = 246, 50, 160, 135
    b.append(f'<rect x="{fx}" y="{fy}" width="{fw * 736 / 640:.1f}" height="{fh * 544 / 540:.1f}" rx="4" fill="#f1f5f9" '
             f'stroke="{EDGE}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    b.append(dz.photo("wrist", fx, fy, fw, fh * 2 / 3, "f-top"))
    b.append(dz.photo("left", fx, fy + fh * 2 / 3, fw / 2, fh / 3, "f-l"))
    b.append(dz.photo("right", fx + fw / 2, fy + fh * 2 / 3, fw / 2, fh / 3, "f-r"))
    cx = fx + fw * 736 / 640 / 2
    b += [text(cx, fy - 26, "one frame, 540 × 640", SMALL, INK, 700, "middle"),
          text(cx, fy - 10, "padded to 544 × 736", SMALL, MUTED, anchor="middle")]
    _arrow(b, 434, 118, 458, 118)
    _box(b, 458, 92, 104, STEP_H, ENC, "Video VAE", "16× smaller")
    _arrow(b, 562, 118, 586, 118)
    cp.frame(b, 592, 88, 60, VID)
    b += [text(622, 172, "34 × 46 × 48", SMALL, INK, 700, "middle"), text(622, 188, "latent frame", SMALL, MUTED, anchor="middle")]
    _arrow(b, 662, 118, 686, 118)
    _box(b, 686, 92, 124, STEP_H, VID, "2 × 2 patches", "192 numbers each")
    _arrow(b, 810, 118, 830, 118)
    b += [text(910, 112, "17 × 23 =", LABEL, INK, 700, "middle"), text(910, 132, "391 tokens", LABEL, INK, 700, "middle"),
          text(910, 150, "per latent frame", SMALL, MUTED, anchor="middle")]

    # one pass, to scale: the text the reasoner reads, then the generator's 9 latent frames, the state and the 32 actions
    x0, y0, bh, full = 20, 318, 38, 960
    scale = full / (TEXT_TOKENS + GEN_TOKENS + 6)
    b.append(text(x0, y0 - 40, "Tokens of one pass", HEADING, INK, 700))
    b.append(text(x0, y0 - 18, "to scale", SMALL, MUTED))

    def block(x, n, color, fill, dash=False, lab=""):
        w = max(n * scale, 4)
        d = ' stroke-dasharray="4 3"' if dash else ""
        b.append(f'<rect x="{x:.1f}" y="{y0}" width="{w - 2:.1f}" height="{bh}" rx="3" fill="{fill}" stroke="{color}" stroke-width="1.3"{d}/>')
        if lab:
            b.append(text(x + w / 2 - 1, y0 + 24, lab, SMALL, INK, 700, "middle"))
        return x + w

    x = block(x0, TEXT_TOKENS, LM, TINT[LM], lab=str(TEXT_TOKENS))
    gx = x + 6
    x = block(gx, FRAME_TOKENS, VID, TINT[VID], lab="391")
    for _ in range(LATENT_FRAMES - 1):
        x = block(x, FRAME_TOKENS, VID, "#ffffff", dash=True, lab="391")
    x = block(x, 1, STATE, TINT[STATE])
    xe = block(x, ACTIONS, PINK, TINT[PINK])
    # braces: what each tower reads
    for l, r, lab in ((x0, gx - 6, "reasoner"), (gx, xe, f"generator, {GEN_TOKENS:,} tokens")):
        b.append(f'<path d="M{l + 1},{y0 + bh + 8} L{l + 1},{y0 + bh + 14} L{r - 2},{y0 + bh + 14} L{r - 2},{y0 + bh + 8}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        b.append(text((l + r) / 2, y0 + bh + 32, lab, SMALL, INK, 700, "middle"))
    legend = ((LM, TINT[LM], False, "text"), (VID, TINT[VID], False, "camera frame"), (VID, "#ffffff", True, "8 future frames, noise"),
              (STATE, TINT[STATE], False, "state"), (PINK, TINT[PINK], False, "32 actions, noise"))
    lx = x0
    for color, fill, dash, lab in legend:
        d = ' stroke-dasharray="3 2"' if dash else ""
        b.append(f'<rect x="{lx}" y="{y0 + 80}" width="14" height="14" rx="3" fill="{fill}" stroke="{color}" stroke-width="1.2"{d}/>')
        b.append(text(lx + 20, y0 + 92, lab, SMALL, INK))
        lx += 44 + 7.2 * len(lab)
    b.append(text(x0, y0 + 126, f"{TEXT_TOKENS} text + 9 × 391 video + 1 state + 32 actions = {TEXT_TOKENS + GEN_TOKENS:,} tokens", SMALL, INK, 700))
    return svg(W, H, b)


def fig_layer():
    """One of 28 layers, opened up: each tower has its own norms, projections and MLP, and the two meet in one attention."""
    W, H = 1000, 420
    yr, yg = 128, 272                                 # centres of the reasoner and generator rows
    b = []
    for k in (2, 1):
        b.append(f'<rect x="{128 + 5 * k}" y="{24 + 5 * k}" width="744" height="336" rx="14" fill="none" stroke="{EDGE}" stroke-width="1" opacity="0.6"/>')
    b.append(f'<rect x="128" y="24" width="744" height="336" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(858, 48, "× 28 layers", LABEL, INK, 700, "end"))
    b += [text(144, 48, "Reasoner tower", LABEL, LM, 700), text(144, 350, "Generator tower", LABEL, VID, 700)]

    def norm(x, y):
        b.append(f'<rect x="{x}" y="{y - LAYER_H / 2}" width="26" height="{LAYER_H}" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {y}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">RMSNorm</text>')

    def add(x, y):
        b.append(f'<circle cx="{x}" cy="{y}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>')
        b.append(text(x, y + 5, "+", LABEL, INK, 700, "middle"))

    for y, color, side in ((yr, LM, -1), (yg, VID, 1)):
        b.append(line(116, y, 146, y, INK, 1.6))
        norm(146, y)
        _arrow(b, 172, y, 188, y)
        _box(b, 188, y - LAYER_H / 2, 120, LAYER_H, color, "Q, K, V", "16, 8, 8 heads")
        _arrow(b, 308, y, 346, y)
        _arrow(b, 474, y, 494, y)
        _box(b, 494, y - LAYER_H / 2, 70, LAYER_H, color, "Out", "2048")
        _arrow(b, 564, y, 582, y)
        add(592, y)
        _arrow(b, 602, y, 616, y)
        norm(616, y)
        _arrow(b, 642, y, 656, y)
        _box(b, 656, y - LAYER_H / 2, 168, LAYER_H, color, "MLP, ReLU²", "2048 → 9216 → 2048")
        _arrow(b, 824, y, 838, y)
        add(848, y)
        _arrow(b, 858, y, 884, y)
        r = y + side * 50                             # the residual paths run outside the rows
        b.append(f'<path d="M134,{y} L134,{r} L592,{r} L592,{y + side * 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        b.append(f'<path d="M606,{y} L606,{r} L848,{r} L848,{y + side * 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
    # the joint attention both rows go through
    b.append(f'<rect x="346" y="{yr - LAYER_H / 2}" width="128" height="{yg - yr + LAYER_H}" rx="10" fill="#ffffff" stroke="{INK}" stroke-width="1.6"/>')
    b += [text(410, (yr + yg) / 2 - 22, "Joint", LABEL, INK, 700, "middle"), text(410, (yr + yg) / 2 - 4, "attention", LABEL, INK, 700, "middle"),
          text(410, (yr + yg) / 2 + 16, "heads of 128", SMALL, MUTED, anchor="middle")]
    b += [text(60, yr - 4, f"{TEXT_TOKENS} tokens", LABEL, INK, 700, "middle"), text(60, yr + 13, "text", SMALL, MUTED, anchor="middle"),
          text(60, yg - 4, "3,552 tokens", LABEL, INK, 700, "middle"), text(60, yg + 13, "video, actions", SMALL, MUTED, anchor="middle")]
    b += [text(940, yr - 4, "keys, values", LABEL, INK, 700, "middle"), text(940, yr + 13, "cached", SMALL, MUTED, anchor="middle"),
          text(940, yg - 4, "3,552 tokens", LABEL, INK, 700, "middle"), text(940, yg + 13, "velocity", SMALL, MUTED, anchor="middle")]
    b.append(text(500, 400, "Text attends only to earlier text. Video and actions attend to all the text and to each other.", SMALL, INK, anchor="middle"))
    return svg(W, H, b)


def fig_denoising():
    """One call: the VAE encodes the camera frame, then 4 sampler steps of 2 passes each, one with the instruction and one
    with an empty prompt."""
    W, H, cy = 1000, 230, 104
    b = []
    _box(b, 16, cy - 30, 140, 60, ENC, "VAE encode", "1 camera frame")
    _arrow(b, 156, cy, 186, cy)
    x0, cell = 190, 124
    b.append(text(x0 + 2 * cell, cy - 50, "4 sampler steps, noise level 1000 → 0", LABEL, INK, 700, "middle"))
    for i, t in enumerate(TIMESTEPS):
        x = x0 + i * cell
        for j in range(2):
            xx = x + j * 54
            b.append(f'<rect x="{xx}" y="{cy - 28}" width="48" height="56" rx="6" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.5"/>')
            b.append(text(xx + 24, cy + 5, ("c", "u")[j], LABEL, INK, 700, "middle"))
        b.append(text(x + 51, cy + 46, f"t = {t}", SMALL, MUTED, anchor="middle"))
    xe = x0 + 4 * cell
    _arrow(b, xe - 18, cy, xe + 20, cy)
    cp.bars(b, xe + 26, cy - 44, 16, 120, 36, ACT)
    b += [text(xe + 86, cy + 8, "32 actions", SMALL, INK, 700, "middle"), text(xe + 86, cy + 24, "2.13 s at 15 Hz", SMALL, MUTED, anchor="middle")]
    b.append(text(xe + 86, cy - 54, "8 passes", LABEL, INK, 700, "middle"))
    ly = 186
    for k, (lab, note) in enumerate((("c", "the instruction"), ("u", "an empty prompt"))):
        x = x0 + 230 * k
        b.append(f'<rect x="{x}" y="{ly}" width="26" height="22" rx="4" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.4"/>')
        b += [text(x + 13, ly + 16, lab, SMALL, INK, 700, "middle"), text(x + 34, ly + 16, f"pass with {note}", SMALL, INK)]
    b.append(text(x0 + 460, ly + 16, "Mixed: u + 3 × (c − u), for video and actions", SMALL, INK))
    return svg(W, H, b)


# ---------------------------------------------------------------- section 3

import json  # noqa: E402

import charts  # noqa: E402 (common/ is on the path once the script above is loaded)
import plot_style  # noqa: E402

ve = cp.ov.ve
RESULTS = ROOT / "results" / "cosmos-3-edge"
# A call's parts, coloured as in the diagrams: the VAE purple, the reasoner amber, the generator teal. Keys are bench.py's.
PARTS = [("VAE encode", "VAE encode", ENC), ("reasoner", "Reasoner", LM), ("generator", "Generator", VID), ("other", "Other", "#94a3b8")]
# The timeline cannot split the reasoner from the passes it runs in, so the first pass with each prompt is its own class.
TL_CLASSES = [("VAE encode", "VAE encode", ENC), ("cache", "Passes 1 and 2, with the reasoner", LM), ("generator", "Generator passes", VID)]
TL_LABELS = {"VAE encode": "VAE encode", "generator pass, text cache empty": "cache", "generator pass": "generator"}
plot_style.COLOR.update({k: c for k, _, c in PARTS + TL_CLASSES})


def results():
    """[(GPU label, the timed call)] for every GPU with results."""
    out = []
    for slug, label, _ in plot_style.GPUS:
        path = RESULTS / slug / f"{slug}.json"
        if path.exists():
            out.append((label, json.loads(path.read_text())["runs"][0]))
    return out


def split(run):
    """ms per part of the timed call: each part's median, and the rest of the call as other."""
    ms = {k: run["stages"][k]["median_ms"] for k, _, _ in PARTS[:-1]}
    ms["other"] = run["other_ms"]
    return ms


def fig_measured():
    """3.2: each GPU's call, stacked by part."""
    bars = []
    for label, r in results():
        ms = split(r)
        bars.append((label, None, [ms[k] for k, _, _ in PARTS]))
        print(f"{label}: {r['median_ms']:.1f} ms, p95 {r['p95_ms']:.1f}, peak {r['peak_allocated_bytes'] / 2**30:.2f} GiB,",
              {k: round(v, 1) for k, v in ms.items()}, "passes", [round(p, 1) for p in r["pass_median_ms"]])
    return ve.fig_measured([("Cosmos 3 Edge, 32 actions", bars)], "Time per call (ms)", parts=[(l, c) for _, l, c in PARTS])


def labelled(tl):
    """The class of every kernel from bench.py's labels. Kernels without a label go with the part before them."""
    out, cur = [], "VAE encode"
    for b in tl["blocks"]:
        cur = TL_LABELS.get(b, cur)
        out.append(cur)
    return out


def fig_timeline():
    """3.3: one call on Thor. The other GPUs' averages are printed for the text."""
    rows = [(label, tl, labelled(tl)) for label, tl in ve.load_timelines(RESULTS, "cosmos3-edge-b1")]
    for label, tl, cls in rows:                                      # the numbers for the alt text
        ks, span = tl["kernels"], tl["kernels"][-1][0] + tl["kernels"][-1][1]
        sh = [charts.kernel_shares(k, tl["peaks"]) for k in ks]
        for i, what in ((0, "FLOP/s"), (1, "DRAM")):
            secs, avg = charts._known(ks, [v[i] for v in sh], cls, span, 0.5)
            sec = ", ".join(f"{cls[next(j for j, k in enumerate(ks) if k[0] >= t0)]} {u:.0f}%" for t0, _, u in secs)
            print(f"{label}: {span / 1e3:.1f} ms, {what}: {sec}, whole call {'-' if avg is None else f'{avg:.0f}%'}")
        print(f"  estimate for {tl['checks']['time_with_flops_pct']:.0f}% of kernel time")
    return charts.fig_timeline_split([r for r in rows if r[0] == "Thor"], TL_CLASSES, unknown="No estimate")


def fig_before_action():
    """3.4: each GPU's call, stacked by part, against the time its 32 actions last."""
    groups = results()
    chunk = groups[0][1]["chunk_ms"]
    left, right, top, bh, gap, w = 220, 200, 70, 26, 10, plot_style.WIDTH
    pw = w - left - right
    vmax = max(max(r["median_ms"] for _, r in groups), chunk) * 1.04
    xs = lambda v: left + v / vmax * pw
    b = plot_style.legend([(lab, c) for _, lab, c in PARTS], left, 28)
    cx = xs(chunk)
    y = top
    for label, r in groups:
        ms = split(r)
        b.append(text(left - 12, y + bh / 2 + 5, label, HEADING, INK, 700, "end"))
        x = left
        for k, _, color in PARTS:
            seg = xs(ms[k]) - left
            if seg > 0:
                b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            x += seg
        b.append(text(x + 8, y + bh / 2 + 5, f"{r['median_ms']:.0f} ms, ratio {r['median_ms'] / chunk:.2f}", LABEL, INK, 700))
        y += bh + gap
    b.insert(0, line(cx, top - 4, cx, y, MUTED, 1.4, "5 4"))
    b.append(text(cx, top - 10, "32 actions last 2.13 s", SMALL, MUTED, anchor="middle"))
    b += [line(left, y, left + pw, y, MUTED), text(left, y + 16, "0", SMALL, MUTED, anchor="middle"),
          text(left + pw / 2, y + 34, "Time per call (ms)", SMALL, MUTED, anchor="middle")]
    for v in range(500, int(vmax), 500):
        b.append(text(xs(v), y + 16, f"{v}", SMALL, MUTED, anchor="middle"))
    return svg(w, y + 46, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("cosmos-3-edge.svg", fig_model), ("frame.svg", fig_frame), ("layer.svg", fig_layer), ("denoising.svg", fig_denoising)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    if RESULTS.exists():
        for name, fn in (("ideal-vs-measured.svg", fig_measured), ("timeline.svg", fig_timeline), ("before-the-action.svg", fig_before_action)):
            (OUT / name).write_text(fn())
            print("wrote", OUT / name)


if __name__ == "__main__":
    main()
