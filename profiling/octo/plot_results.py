"""Draw the figures of the Octo note.

Writes SVGs to docs/assets/octo/. The token diagram embeds the camera frames
docs/assets/history-of-vlas/rt1-camera.jpg and rt1-robot.jpg. The section 3 charts read results/octo/<gpu>/
(<gpu>.json, profile/profile-summary.json and timeline/timeline-octo-base-b1.json). The RT-1 note's plot script
reuses the section 3 helpers below.

Usage (from the repo root):  python profiling/octo/plot_results.py
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "octo"
_spec = importlib.util.spec_from_file_location("vla_plot", ROOT / "profiling" / "vla_history" / "plot_results.py")
vla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vla)
svg, text, line, photo = vla.svg, vla.text, vla.line, vla.photo
INK, MUTED = vla.INK, vla.MUTED
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
RESULTS = ROOT / "results" / "octo"

# Same colours as Octo's architecture diagram: task, observations, readout and head, actions.
LM, VIS, HEAD, ACT = "#eda100", "#6250d6", "#e87ba4", "#008300"
TINT = {LM: "#fdf1d6", VIS: "#ebe8fb", HEAD: "#fce8f0", ACT: "#e3f2e3"}
EDGE = "#94a3b8"


def _arrow(b, x1, y1, x2, y2, color=INK):
    if y1 == y2:
        d = 1 if x2 > x1 else -1
        b.append(line(x1, y1, x2 - 9 * d, y2, color, 1.6))
        b.append(f'<polygon points="{x2 - 10 * d},{y2 - 5} {x2},{y2} {x2 - 10 * d},{y2 + 5}" fill="{color}"/>')
    else:
        d = 1 if y2 > y1 else -1
        b.append(line(x1, y1, x2, y2 - 9 * d, color, 1.6))
        b.append(f'<polygon points="{x2 - 5},{y2 - 10 * d} {x2},{y2} {x2 + 5},{y2 - 10 * d}" fill="{color}"/>')


def _box(b, x, y, w, h, color, label, sub=None, size=15):
    b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{TINT[color]}" stroke="{color}" stroke-width="1.6"/>')
    b.append(text(x + w / 2, y + h / 2 + (-3 if sub else 5), label, size, INK, 700, "middle"))
    if sub:
        b.append(text(x + w / 2, y + h / 2 + 15, sub, 12, MUTED, anchor="middle"))


def _grid(b, x, y, n, cell, color):
    for r in range(n):
        for c in range(n):
            b.append(f'<rect x="{x + c * cell:.1f}" y="{y + r * cell:.1f}" width="{cell - 1:.1f}" height="{cell - 1:.1f}" rx="1" '
                     f'fill="{TINT[color]}" stroke="{color}" stroke-width="0.6"/>')


def fig_tokens():
    """The instruction through T5 and each camera through its CNN, then the 690-token sequence over two timesteps."""
    W, H = 1000, 336
    b = []
    # instruction -> T5 -> 16 tokens
    b.append(f'<rect x="20" y="28" width="180" height="44" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(110, 55, "“pick up the apple”", 13, MUTED, anchor="middle"))
    _arrow(b, 200, 50, 226, 50)
    _box(b, 226, 26, 150, 48, LM, "T5 encoder", "frozen, 110M")
    _arrow(b, 376, 50, 402, 50)
    for k in range(16):
        b.append(f'<rect x="{404 + k * 13}" y="44" width="10" height="12" rx="3" fill="{TINT[LM]}" stroke="{LM}" stroke-width="1"/>')
    b.append(text(507, 80, "16 instruction tokens", 12, MUTED, anchor="middle"))

    # workspace camera -> CNN -> 16 x 16 grid
    b.append(photo("rt1-camera.jpg", 20, 108, 120, 92, "octows"))
    b.append(text(80, 218, "workspace, 256 × 256", 12, MUTED, anchor="middle"))
    _arrow(b, 140, 154, 166, 154)
    _box(b, 166, 128, 112, 52, VIS, "CNN", "4 convs, stride 2")
    _arrow(b, 278, 154, 304, 154)
    _grid(b, 306, 116, 16, 4.8, VIS)
    b.append(text(344, 208, "16 × 16", 12, MUTED, anchor="middle"))
    _arrow(b, 386, 154, 412, 154)
    _box(b, 412, 130, 116, 48, VIS, "256 tokens")

    # wrist camera -> CNN -> 8 x 8 grid
    b.append(photo("rt1-robot.jpg", 44, 246, 72, 56, "octowr"))
    b.append(text(80, 320, "wrist, 128 × 128", 12, MUTED, anchor="middle"))
    _arrow(b, 140, 274, 166, 274)
    _box(b, 166, 248, 112, 52, VIS, "CNN", "4 convs, stride 2")
    _arrow(b, 278, 274, 304, 274)
    _grid(b, 324, 255, 8, 4.8, VIS)
    b.append(text(344, 312, "8 × 8", 12, MUTED, anchor="middle"))
    _arrow(b, 386, 274, 412, 274)
    _box(b, 412, 250, 116, 48, VIS, "64 tokens")

    # the sequence: 16 instruction tokens, then two timesteps of 16 + 256 + 64 + 1
    x0, y0, sh = 600, 150, 30
    b.append(text(790, 34, "One step: 690 tokens", 15, INK, 700, "middle"))
    scale = 340 / 690
    segs = [(16, LM, "")]
    for t in (1, 2):
        segs += [(16, LM, ""), (256, VIS, ""), (64, VIS, ""), (1, HEAD, "")]
    x = x0
    pos = []
    for n, color, _ in segs:
        w = max(n * scale, 3)
        b.append(f'<rect x="{x:.1f}" y="{y0}" width="{w:.1f}" height="{sh}" fill="{TINT[color]}" stroke="{color}" stroke-width="1.2"/>')
        pos.append((x, w))
        x += w
    # timestep brackets
    t1 = (pos[1][0], pos[4][0] + pos[4][1])
    t2 = (pos[5][0], pos[8][0] + pos[8][1])
    for (a, c), lab in ((t1, "timestep 1"), (t2, "timestep 2")):
        b.append(f'<path d="M{a:.1f},{y0 - 8} L{a:.1f},{y0 - 14} L{c:.1f},{y0 - 14} L{c:.1f},{y0 - 8}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        b.append(text((a + c) / 2, y0 - 20, lab, 12, MUTED, anchor="middle"))
    # legend under the bar
    ly = y0 + sh + 36
    for i, (color, lab) in enumerate(((LM, "instruction, 16 in front and 16 per timestep"), (VIS, "workspace 256 and wrist 64 per timestep"),
                                      (HEAD, "readout, 1 per timestep"))):
        b.append(f'<rect x="{x0}" y="{ly + i * 24 - 11}" width="14" height="14" rx="3" fill="{TINT[color]}" stroke="{color}" stroke-width="1.2"/>')
        b.append(text(x0 + 22, ly + i * 24 + 1, lab, 12.5, INK))
    b.append(text(790, ly + 86, "16 + 2 × (16 + 256 + 64 + 1) = 690", 13, INK, 700, "middle"))

    # feeds: instruction tokens and image tokens into the sequence
    b.append(f'<path d="M614,50 L632,50 L632,96 L604,96 L604,{y0 - 10}" fill="none" stroke="{LM}" stroke-width="1.4"/>')
    b.append(f'<polygon points="599,{y0 - 10} 604,{y0} 609,{y0 - 10}" fill="{LM}"/>')
    _arrow(b, 528, 154, 590, 154, VIS)
    b.append(f'<path d="M528,274 L560,274 L560,170 L590,170" fill="none" stroke="{VIS}" stroke-width="1.4"/>')
    b.append(f'<polygon points="580,165 590,170 580,175" fill="{VIS}"/>')
    return svg(W, H, b)


def fig_transformer():
    """One ViT layer, repeated 12 times, and the block-wise causal mask over the token groups."""
    W, H = 1000, 262
    b = []
    cy = 112

    def norm(x):
        b.append(f'<rect x="{x}" y="{cy - 26}" width="26" height="52" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="11" fill="{MUTED}" text-anchor="middle">Norm</text>')

    def add(x):
        b.append(f'<circle cx="{x}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>')
        b.append(text(x, cy + 5, "+", 15, INK, 700, "middle"))

    # input tokens
    for k in range(6):
        b.append(f'<rect x="24" y="{cy - 40 + k * 14}" width="40" height="10" rx="5" fill="{TINT[VIS if 0 < k < 5 else LM if k == 0 else HEAD]}" '
                 f'stroke="{VIS if 0 < k < 5 else LM if k == 0 else HEAD}" stroke-width="1"/>')
    b.append(text(44, cy + 64, "690 tokens", 13, INK, 700, "middle"))
    _arrow(b, 72, cy, 112, cy)

    # one layer, repeated 12 times
    b.append(f'<rect x="112" y="{cy - 78}" width="574" height="156" rx="14" fill="#ffffff" stroke="{HEAD}" stroke-width="1.6"/>')
    for k in (2, 1):
        b.append(f'<rect x="{112 + 5 * k}" y="{cy - 78 + 5 * k}" width="574" height="156" rx="14" fill="none" stroke="{HEAD}" stroke-width="1" opacity="0.5"/>')
    b.append(text(672, cy - 56, "× 12 layers", 13, HEAD, 700, "end"))
    b.append(line(112, cy, 128, cy, INK, 1.6))
    norm(128)
    _arrow(b, 154, cy, 168, cy)
    _box(b, 168, cy - 32, 150, 64, HEAD, "Attention", "12 heads × 64", size=14)
    _arrow(b, 318, cy, 338, cy)
    add(348)
    _arrow(b, 358, cy, 374, cy)
    norm(374)
    _arrow(b, 400, cy, 414, cy)
    _box(b, 414, cy - 32, 170, 64, HEAD, "MLP", "768 → 3072 → 768, GELU", size=14)
    _arrow(b, 584, cy, 602, cy)
    add(612)
    b.append(f'<path d="M122,{cy} L122,{cy - 50} L348,{cy - 50} L348,{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
    b.append(f'<path d="M362,{cy} L362,{cy - 50} L612,{cy - 50} L612,{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
    b.append(text(399, cy + 64, "Octo-Base: width 768. Octo-Small: width 384, 6 heads, MLP 1536", 12, MUTED, anchor="middle"))
    _arrow(b, 622, cy, 700, cy)
    _box(b, 700, cy - 28, 96, 56, HEAD, "Readout", "to the head", size=14)

    # block-wise causal mask: rows attend to columns
    groups = [("instr.", LM, 1), ("obs 1", VIS, 2), ("read 1", HEAD, 1), ("obs 2", VIS, 2), ("read 2", HEAD, 1)]
    # who attends to whom: instruction -> instruction, obs t -> instr + obs <= t, readout t -> instr + obs <= t + itself
    allow = {
        0: {0}, 1: {0, 1}, 2: {0, 1, 2}, 3: {0, 1, 3}, 4: {0, 1, 3, 4},
    }
    cell, mx, my = 17, 838, 60
    units = [g[2] for g in groups]
    offs = [sum(units[:i]) for i in range(len(units))]
    n = sum(units)
    b.append(text(mx + n * cell / 2, my - 30, "Who attends to whom", 13, INK, 700, "middle"))
    for i, (gl, gc, gu) in enumerate(groups):
        b.append(text(mx - 6, my + (offs[i] + gu / 2) * cell + 4, gl, 10.5, MUTED, anchor="end"))
        for j, (_, jc, ju) in enumerate(groups):
            on = j in allow[i]
            b.append(f'<rect x="{mx + offs[j] * cell}" y="{my + offs[i] * cell}" width="{ju * cell - 1}" height="{gu * cell - 1}" '
                     f'fill="{TINT[jc] if on else "#f8fafc"}" stroke="{jc if on else "#e2e8f0"}" stroke-width="1"/>')
    for j, (gl, gc, gu) in enumerate(groups):
        cx, cyl = mx + (offs[j] + gu / 2) * cell, my + n * cell + 8
        b.append(f'<text transform="translate({cx + 3} {cyl}) rotate(60)" font-size="10.5" fill="{MUTED}">{gl}</text>')
    b.append(text(mx + n * cell / 2, my - 14, "rows attend to columns", 11, MUTED, anchor="middle"))
    b.append(text(500, 246, "Nothing attends to a readout token, so it gathers what the actions need without changing the other tokens.", 13, INK, anchor="middle"))
    return svg(W, H, b)


def fig_diffusion_head():
    """The head starts from 28 random numbers and runs the same MLP 20 times, conditioned on the readout token and the step."""
    import math
    W, H = 1000, 260
    b = []
    cy = 128

    def chunk(x, y, vals, color, cell=13):
        for r in range(4):
            for c in range(7):
                v = vals[r * 7 + c]
                b.append(f'<rect x="{x + c * cell}" y="{y + r * cell}" width="{cell - 2}" height="{cell - 2}" rx="2" fill="{color}" opacity="{0.15 + 0.85 * v:.2f}"/>')

    noisy = [(math.sin(17 * i) * 43758.5453) % 1 for i in range(28)]
    clean = [0.25 + 0.6 * (0.5 + 0.5 * math.sin(0.9 * c + 0.7 * r)) for r in range(4) for c in range(7)]

    chunk(30, cy - 26, noisy, MUTED)
    b.append(text(75, cy + 48, "noise", 13, INK, 700, "middle"))
    b.append(text(75, cy + 64, "4 actions × 7", 12, MUTED, anchor="middle"))
    _arrow(b, 130, cy, 176, cy)

    # the MLP, run 20 times
    b.append(f'<rect x="176" y="{cy - 64}" width="470" height="128" rx="14" fill="#ffffff" stroke="{HEAD}" stroke-width="1.6"/>')
    for k in (2, 1):
        b.append(f'<rect x="{176 + 5 * k}" y="{cy - 64 + 5 * k}" width="470" height="128" rx="14" fill="none" stroke="{HEAD}" stroke-width="1" opacity="0.5"/>')
    b.append(text(632, cy - 44, "× 20 steps", 13, HEAD, 700, "end"))
    _box(b, 194, cy - 24, 84, 48, HEAD, "Linear", "→ 256", size=14)
    _arrow(b, 278, cy, 300, cy)
    _box(b, 300, cy - 24, 196, 48, HEAD, "3 residual blocks", "256 → 1024 → 256, swish", size=14)
    _arrow(b, 496, cy, 518, cy)
    _box(b, 518, cy - 24, 110, 48, HEAD, "Noise", "28 numbers", size=14)

    # conditioning: readout token and the step number
    _box(b, 150, 12, 130, 40, HEAD, "Readout token", size=13)
    _box(b, 300, 12, 130, 40, HEAD, "Step embedding", size=13)
    for x0, x1 in ((215, 215), (365, 262)):
        b.append(f'<path d="M{x0},52 L{x0},84 L{x1},84 L{x1},{cy - 24}" fill="none" stroke="{HEAD}" stroke-width="1.4"/>')
        b.append(f'<polygon points="{x1 - 5},{cy - 34} {x1},{cy - 24} {x1 + 5},{cy - 34}" fill="{HEAD}"/>')

    # loop back: subtract the predicted noise, then the next step
    b.append(f'<path d="M573,{cy + 24} L573,{cy + 92} L150,{cy + 92} L150,{cy}" fill="none" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="5 4"/>')
    b.append(text(362, cy + 110, "remove part of the predicted noise, then run the next step", 12, MUTED, anchor="middle"))

    _arrow(b, 646, cy, 722, cy)
    chunk(724, cy - 26, clean, ACT)
    b.append(text(769, cy + 48, "action chunk", 13, INK, 700, "middle"))
    b.append(text(769, cy + 64, "4 actions × 7", 12, MUTED, anchor="middle"))
    b.append(text(900, cy - 4, "Δ position, Δ rotation,", 12, MUTED, anchor="middle"))
    b.append(text(900, cy + 12, "gripper", 12, MUTED, anchor="middle"))
    return svg(W, H, b)


# ---------------------------------------------------------------- section 3, shared with the RT-1 note

# Neither model has fused attention kernels: attention is two matmuls and a softmax. So two kinds of GPU time:
# matmuls (with the convolutions, also implicit GEMMs) and everything else (elementwise, norms, softmax).
CATS = [("matmul", "Matmul and convolution", "#6250d6", ("matmul", "conv")),
        ("elementwise", "Elementwise, norm and softmax", "#e87ba4", ("elementwise", "norm", "attention"))]


def load_runs(results):
    """{slug: label, colour, CUDA-graph and eager medians, kernel-type shares} for every GPU with results."""
    data = {}
    for slug, label, color in ve.GPUS:
        f = results / slug / f"{slug}.json"
        if not f.exists():
            continue
        runs = {r["mode"]: r["median_ms"] for r in json.loads(f.read_text())["model"]["runs"]}
        prof = results / slug / "profile" / "profile-summary.json"
        share = json.loads(prof.read_text())["profile"]["share_by_category_pct"] if prof.exists() else {}
        data[slug] = {"label": label, "color": color, "graph": runs.get("graph"), "eager": runs.get("eager"),
                      "share": {key: sum(share.get(k, 0) for k in parts) for key, _, _, parts in CATS}}
    return data


def fig_per_step(data, title, tick):
    """Measured CUDA-graph time per step, split by kernel type."""
    bars = [(g["label"].replace("RTX ", ""), [(g["graph"] * g["share"][k] / 100, c) for k, _, c, _ in CATS], f"{g['graph']:.1f}")
            for g in data.values()]
    return ve.fig_vbars([(title, bars)], [(lab, c) for _, lab, c, _ in CATS], "Time per step (ms)", tick)


def fig_kernel_mix(data, title):
    """100% stacked bars: share of GPU time by kernel type for one step."""
    left, right, top, bh, gap, w = 200, 110, 70, 26, 10, 900
    pw = w - left - right
    h = top + len(data) * (bh + gap) + 24 + 10
    b, lx = [], left
    for _, lab, color, _ in CATS:
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, 13)]
        lx += 250
    y = top
    b.append(text(16, y + 4, title, 13, INK, 700))
    y += 14
    for g in data.values():
        b.append(text(left - 12, y + bh / 2 + 4.5, g["label"], 13, MUTED, anchor="end"))
        x = left
        for key, _, color, _ in CATS:
            seg = g["share"][key] / 100 * pw
            b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            if seg > 30:
                b.append(text(x + (seg - 2) / 2, y + bh / 2 + 4.5, f"{g['share'][key]:.0f}%", 12, "#ffffff", 600, "middle"))
            x += seg
        y += bh + gap
    return svg(w, h, b)


def layer_block(first_norm):
    """one_block() for ve.fig_timeline: one transformer layer, from its first LayerNorm to the next layer's.
    first_norm is the position of that LayerNorm among the step's LayerNorm kernels."""
    def block(kernels):
        idx = [i for i, k in enumerate(kernels) if "layer_norm" in k[5]]
        return kernels[idx[first_norm]][0], kernels[idx[first_norm + 2]][0]
    return block


def fig_layer_timeline(results, case, first_norm):
    """The other notes' utilization timeline, enlarged on one transformer layer instead of one attention block."""
    ve.one_block = layer_block(first_norm)
    ve.KERNELS = [k for k in ve.KERNELS if k[0] != "attention"]      # no fused attention kernels in these models
    return ve.fig_timeline(ve.load_timelines(results, case))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tokens.svg", fig_tokens), ("transformer.svg", fig_transformer), ("diffusion-head.svg", fig_diffusion_head)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    data = load_runs(RESULTS)
    if data:
        # Octo's LayerNorms: 24 in the transformer's 12 layers, then 60 in the head. Layer 6 starts at the 11th.
        for name, chart in (("per-step.svg", fig_per_step(data, "Octo-Base, one step", 2)),
                            ("kernel-time-mix.svg", fig_kernel_mix(data, "Octo-Base, one step")),
                            ("timeline.svg", fig_layer_timeline(RESULTS, "octo-base-b1", 10))):
            (OUT / name).write_text(chart)
            print("wrote", OUT / name)


if __name__ == "__main__":
    main()
