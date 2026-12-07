"""Draw the figures of the OpenVLA note.

Writes SVGs to docs/assets/openvla/. The diagrams embed the camera frames docs/assets/history-of-vlas/rt1-camera.jpg and
rt1-robot.jpg. The section 3 charts read results/openvla/<gpu>/ (<gpu>.json and timeline/timeline-<model>-b1.json).

Usage (from the repo root):  python profiling/openvla/plot_results.py
"""

import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "openvla"
_spec = importlib.util.spec_from_file_location("vla_plot", ROOT / "profiling" / "vla_history" / "plot_results.py")
vla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vla)
svg, text, line, photo = vla.svg, vla.text, vla.line, vla.photo
INK, MUTED = vla.INK, vla.MUTED
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
import vla_blocks as vb  # noqa: E402 (common/ is on the path once ve is loaded)
RESULTS = ROOT / "results" / "openvla"

# Same colours as OpenVLA's architecture diagram: language, vision and actions, plus the robot state and OFT's head.
LM, VIS, ACT, STATE, HEAD = "#eda100", "#6250d6", "#008300", "#64748b", "#e87ba4"
TINT = {LM: "#fdf1d6", VIS: "#ebe8fb", ACT: "#e3f2e3", STATE: "#f1f5f9", HEAD: "#fce8f0"}


def _arrow(b, x1, y1, x2, y2, color=INK):
    if y1 == y2:
        d = 1 if x2 > x1 else -1
        b.append(line(x1, y1, x2 - 9 * d, y2, color, 1.6))
        b.append(f'<polygon points="{x2 - 10 * d},{y2 - 5} {x2},{y2} {x2 - 10 * d},{y2 + 5}" fill="{color}"/>')
    else:
        d = 1 if y2 > y1 else -1
        b.append(line(x1, y1, x2, y2 - 9 * d, color, 1.6))
        b.append(f'<polygon points="{x2 - 5},{y2 - 10 * d} {x2},{y2} {x2 + 5},{y2 - 10 * d}" fill="{color}"/>')


def _route(b, pts, color=INK, dash=""):
    """A path through pts with an arrowhead on its last segment, which must be horizontal or vertical."""
    d = " L".join(f"{x},{y}" for x, y in pts[:-1])
    dd = f' stroke-dasharray="{dash}"' if dash else ""
    b.append(f'<path d="M{d}" fill="none" stroke="{color}" stroke-width="1.6"{dd}/>')
    _arrow(b, *pts[-2], *pts[-1], color)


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


def _bracket(b, a, c, y, label):
    b.append(f'<path d="M{a:.1f},{y + 6} L{a:.1f},{y} L{c:.1f},{y} L{c:.1f},{y + 6}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
    b.append(text((a + c) / 2, y - 6, label, 12, MUTED, anchor="middle"))


def fig_tokens():
    """One frame through DINOv2 and SigLIP, their patch features concatenated and projected to 256 tokens of width 4096."""
    W, H = 1000, 300
    b = []
    b.append(photo("rt1-camera.jpg", 20, 105, 120, 92, "vlaimg"))
    b.append(text(80, 216, "camera, 224 × 224", 12, MUTED, anchor="middle"))
    _route(b, [(140, 151), (158, 151), (158, 70), (180, 70)])
    _route(b, [(140, 151), (158, 151), (158, 232), (180, 232)])

    # the two encoders, each to a 16 x 16 grid of patch features
    _box(b, 180, 44, 190, 52, VIS, "DINOv2 ViT-L/14", "303M, 24 layers, width 1024", size=14)
    _box(b, 180, 206, 190, 52, VIS, "SigLIP So400m/14", "428M, 27 layers, width 1152", size=14)
    b.append(text(275, 140, "16 × 16 patches of 14 pixels", 12, MUTED, anchor="middle"))
    b.append(text(275, 157, "features from the second-to-last layer", 12, MUTED, anchor="middle"))
    _arrow(b, 370, 70, 392, 70)
    _grid(b, 394, 32, 16, 4.8, VIS)
    b.append(text(432, 126, "256 × 1024", 12, MUTED, anchor="middle"))
    _arrow(b, 370, 232, 392, 232)
    _grid(b, 394, 194, 16, 4.8, VIS)
    b.append(text(432, 288, "256 × 1152", 12, MUTED, anchor="middle"))

    # concatenate per patch, then the projector to Llama 2's width
    _route(b, [(472, 70), (492, 70), (492, 140), (512, 140)], VIS)
    _route(b, [(472, 232), (492, 232), (492, 164), (512, 164)], VIS)
    _box(b, 512, 120, 112, 64, VIS, "Concatenate", "256 × 2176", size=14)
    _arrow(b, 624, 152, 648, 152)
    _box(b, 648, 120, 200, 64, VIS, "MLP projector", "2176 → 8704 → 4096 → 4096", size=14)
    b.append(text(748, 204, "GELU after the first two, 71M", 12, MUTED, anchor="middle"))
    _arrow(b, 848, 152, 872, 152)
    _box(b, 872, 120, 112, 64, VIS, "256 tokens", "width 4096", size=14)
    b.append(text(928, 204, "to Llama 2", 12, MUTED, anchor="middle"))
    return svg(W, H, b)


def fig_transformer():
    """One Llama 2 layer, repeated 32 times, and who attends to whom in OpenVLA and in OpenVLA-OFT."""
    W, H = 1000, 220
    b = []
    cy, edge = 112, "#94a3b8"

    def norm(x):
        b.append(f'<rect x="{x}" y="{cy - 32}" width="26" height="64" rx="6" fill="#ffffff" stroke="{edge}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="11" fill="{MUTED}" text-anchor="middle">RMSNorm</text>')

    def add(x):
        b.append(f'<circle cx="{x}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>')
        b.append(text(x, cy + 5, "+", 15, INK, 700, "middle"))

    # input tokens: start, image, prompt
    for k in range(6):
        c = VIS if 0 < k < 4 else LM
        b.append(f'<rect x="24" y="{cy - 40 + k * 14}" width="40" height="10" rx="5" fill="{TINT[c]}" stroke="{c}" stroke-width="1"/>')
    b.append(text(44, cy + 64, "275 tokens", 13, INK, 700, "middle"))
    b.append(text(44, cy + 80, "width 4096", 12, MUTED, anchor="middle"))
    _arrow(b, 72, cy, 112, cy)

    # one layer, repeated 32 times
    for k in (2, 1):
        b.append(f'<rect x="{112 + 5 * k}" y="{cy - 78 + 5 * k}" width="548" height="156" rx="14" fill="none" stroke="{LM}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="112" y="{cy - 78}" width="548" height="156" rx="14" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(646, cy - 58, "× 32 layers", 13, INK, 700, "end"))
    b.append(line(112, cy, 130, cy, INK, 1.6))
    norm(130)
    _arrow(b, 156, cy, 170, cy)
    _box(b, 170, cy - 32, 140, 64, LM, "Attention", "32 heads × 128", size=14)
    b.append(text(240, cy + 52, "rotary positions, KV cache", 12, MUTED, anchor="middle"))
    _arrow(b, 310, cy, 328, cy)
    add(338)
    _arrow(b, 348, cy, 368, cy)
    norm(368)
    _arrow(b, 394, cy, 408, cy)
    _box(b, 408, cy - 32, 176, 64, LM, "MLP", "4096 → 11,008 → 4096", size=14)
    b.append(text(496, cy + 52, "gated, SiLU", 12, MUTED, anchor="middle"))
    _arrow(b, 584, cy, 602, cy)
    add(612)
    b.append(f'<path d="M122,{cy} L122,{cy - 48} L338,{cy - 48} L338,{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
    b.append(f'<path d="M358,{cy} L358,{cy - 48} L612,{cy - 48} L612,{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
    _arrow(b, 622, cy, 688, cy)
    _box(b, 688, cy - 28, 92, 56, LM, "Output", "32,064 logits", size=14)

    # who attends to whom: causal in OpenVLA, every token to every token in OpenVLA-OFT
    n, cell = 7, 11
    b.append(text(902, 40, "Who attends to whom", 13, INK, 700, "middle"))
    b.append(text(902, 56, "rows attend to columns", 11, MUTED, anchor="middle"))
    for mx, name, kind, on in ((812, "OpenVLA", "causal", lambda r, c: c <= r), (915, "OpenVLA-OFT", "both ways", lambda r, c: True)):
        for r in range(n):
            for c in range(n):
                f, s = (TINT[LM], LM) if on(r, c) else ("#f8fafc", "#e2e8f0")
                b.append(f'<rect x="{mx + c * cell}" y="{72 + r * cell}" width="{cell - 1}" height="{cell - 1}" fill="{f}" stroke="{s}" stroke-width="0.8"/>')
        b.append(text(mx + n * cell / 2, 168, name, 12, INK, 700, "middle"))
        b.append(text(mx + n * cell / 2, 184, kind, 12, MUTED, anchor="middle"))
    return svg(W, H, b)


def fig_action_tokens():
    """Prefill over 275 tokens gives the first action token, 6 decode steps give the rest, and each token is a bin."""
    W, H = 1000, 330
    b = []

    # the prefill sequence: start token, 256 image tokens, 18 prompt tokens
    x0, y0, sh, bw = 20, 64, 30, 500
    b.append(text(x0, 40, "Prefill: 275 tokens in one pass", 15, INK, 700))
    x, pos = x0, []
    for n, color in ((1, LM), (256, VIS), (18, LM)):
        w = max(n * bw / 275, 4)
        b.append(f'<rect x="{x:.1f}" y="{y0}" width="{w:.1f}" height="{sh}" fill="{TINT[color]}" stroke="{color}" stroke-width="1.2"/>')
        pos.append((x, w))
        x += w
    end = x
    b.append(text(pos[1][0] + pos[1][1] / 2, y0 + 20, "256 image tokens", 13, INK, 700, "middle"))
    b.append(text(x0, y0 + sh + 20, "start token", 12, MUTED))
    b.append(text(end, y0 + sh + 20, "18 prompt tokens", 12, MUTED, anchor="end"))
    b.append(text(x0, y0 + sh + 44, "“In: What action should the robot take to pick up the apple? Out:”", 12, MUTED))

    # Llama 2, then 7 action tokens: the first from prefill, the rest from 6 decode steps
    _arrow(b, end + 2, y0 + 15, 560, y0 + 15)
    _box(b, 560, y0 - 20, 140, 70, LM, "Llama 2 7B", "32 layers", size=15)
    tx, tw, tg = 726, 32, 4
    _arrow(b, 700, y0 + 15, tx - 2, y0 + 15)
    for k in range(7):
        x = tx + k * (tw + tg)
        b.append(f'<rect x="{x}" y="{y0}" width="{tw}" height="{sh}" rx="4" fill="{TINT[ACT]}" stroke="{ACT}" stroke-width="1.4"/>')
        b.append(text(x + tw / 2, y0 + 20, str(k + 1), 13, INK, 700, "middle"))
    _bracket(b, tx, tx + tw, y0 - 12, "prefill")
    _bracket(b, tx + tw + tg, tx + 6 * (tw + tg) + tw, y0 - 12, "6 decode steps")
    mid = tx + 3 * (tw + tg) + tw / 2
    _route(b, [(mid, y0 + sh + 2), (mid, 130), (630, 130), (630, y0 + 50)], MUTED, "5 4")
    b.append(text(760, 148, "each new token goes back in, reading the KV cache", 12, MUTED, anchor="middle"))

    # de-tokenize: each token picks one of 256 bins of its dimension
    b.append(text(20, 196, "De-tokenize: each token is one of 256 bins", 15, INK, 700))
    for k, dim in enumerate(("Δx", "Δy", "Δz", "Δroll", "Δpitch", "Δyaw", "gripper")):
        cx0 = 20 + k * 140
        hi = (3 + 5 * k) % 16
        for j in range(16):
            h = 10 + 30 * math.exp(-((j - hi) / 3.2) ** 2)
            on = j == hi
            b.append(f'<rect x="{cx0 + 4 + j * 7.5:.1f}" y="{262 - h:.1f}" width="6" height="{h:.1f}" rx="1" '
                     f'fill="{ACT if on else TINT[ACT]}" stroke="{ACT}" stroke-width="0.8"/>')
        b.append(text(cx0 + 64, 282, dim, 13, INK, 700, "middle"))
    b.append(text(500, 312, "The bin’s center, scaled to that dimension’s range in the training data, becomes the command", 12.5, MUTED, anchor="middle"))
    return svg(W, H, b)


def fig_oft():
    """OpenVLA-OFT: two cameras and the robot state, 56 empty action slots, one pass, and an MLP head to 8 actions."""
    W, H = 1000, 440
    b = []

    # inputs: two cameras and the robot state
    b.append(photo("rt1-camera.jpg", 20, 30, 100, 72, "oftws"))
    b.append(text(70, 118, "workspace, 224 × 224", 12, MUTED, anchor="middle"))
    b.append(photo("rt1-robot.jpg", 20, 140, 100, 72, "oftwr"))
    b.append(text(70, 228, "wrist, 224 × 224", 12, MUTED, anchor="middle"))
    b.append(f'<rect x="20" y="254" width="100" height="40" rx="10" fill="#ffffff" stroke="{STATE}" stroke-width="1.6"/>')
    b.append(text(70, 279, "robot state", 13, MUTED, anchor="middle"))
    b.append(text(70, 312, "8 numbers", 12, MUTED, anchor="middle"))

    # each camera through both encoders and the projector, the state through its own MLP
    b.append(f'<rect x="150" y="30" width="160" height="182" rx="10" fill="{TINT[VIS]}" stroke="{VIS}" stroke-width="1.6"/>')
    b.append(text(230, 108, "DINOv2 + SigLIP", 14, INK, 700, "middle"))
    b.append(text(230, 126, "and projector", 14, INK, 700, "middle"))
    b.append(text(230, 146, "each camera on its own", 12, MUTED, anchor="middle"))
    _arrow(b, 120, 66, 150, 66)
    _arrow(b, 120, 176, 150, 176)
    _arrow(b, 310, 66, 336, 66)
    _arrow(b, 310, 176, 336, 176)
    _box(b, 336, 44, 96, 44, VIS, "256 tokens", size=13)
    _box(b, 336, 154, 96, 44, VIS, "256 tokens", size=13)
    _arrow(b, 120, 274, 150, 274)
    _box(b, 150, 250, 160, 48, STATE, "MLP", "8 → 4096 → 4096", size=14)
    _arrow(b, 310, 274, 336, 274)
    _box(b, 336, 252, 96, 44, STATE, "1 token", size=13)
    for y in (66, 176, 274):
        b.append(line(432, y, 450, y, INK, 1.6))
    b.append(line(450, 66, 450, 274, INK, 1.6))
    _arrow(b, 450, 130, 476, 130)

    # the sequence: start, 2 x 256 image tokens, state, 18 prompt tokens, 56 empty action slots, stop
    x0, y0, sh, bw = 478, 115, 30, 490
    b.append(text(728, 72, "One pass: 589 tokens", 15, INK, 700, "middle"))
    x, pos = x0, []
    for n, color in ((1, LM), (256, VIS), (256, VIS), (1, STATE), (18, LM), (56, ACT), (1, LM)):
        w = max(n * bw / 589, 4)
        fill, dash = ("#ffffff", ' stroke-dasharray="3 2"') if color == ACT else (TINT[color], "")
        b.append(f'<rect x="{x:.1f}" y="{y0}" width="{w:.1f}" height="{sh}" fill="{fill}" stroke="{color}" stroke-width="1.2"{dash}/>')
        pos.append((x, w))
        x += w
    for i, lab in ((1, "workspace 256"), (2, "wrist 256")):
        b.append(text(pos[i][0] + pos[i][1] / 2, y0 + 20, lab, 12.5, INK, 700, "middle"))
    b.append(text(x, y0 - 10, "56 empty action slots", 12, MUTED, anchor="end"))
    ly = y0 + sh + 34
    for i, (color, lab) in enumerate(((VIS, "image tokens, 256 per camera"), (STATE, "robot state, 1 token"),
                                      (LM, "start token, 18 prompt tokens and a stop token"),
                                      (ACT, "56 empty action slots, 8 actions × 7, set to zero"))):
        fill, dash = ("#ffffff", ' stroke-dasharray="3 2"') if color == ACT else (TINT[color], "")
        b.append(f'<rect x="500" y="{ly + i * 24 - 11}" width="14" height="14" rx="3" fill="{fill}" stroke="{color}" stroke-width="1.2"{dash}/>')
        b.append(text(522, ly + i * 24 + 1, lab, 12.5, INK))
    b.append(text(728, ly + 4 * 24 + 6, "1 + 2 × 256 + 1 + 18 + 56 + 1 = 589", 13, INK, 700, "middle"))

    # one pass through Llama 2, the 56 slot outputs to the MLP head, 8 actions out
    _arrow(b, 486, y0 + sh + 2, 486, 330)
    _box(b, 460, 330, 160, 70, LM, "Llama 2 7B", "attention both ways", size=15)
    _arrow(b, 620, 365, 646, 365)
    b.append(text(736, 326, "56 outputs as 8 rows of 7 × 4096", 12, MUTED, anchor="middle"))
    _box(b, 646, 336, 180, 58, HEAD, "MLP head", "28,672 → 4096 → 7", size=15)
    b.append(text(736, 412, "2 residual blocks of 4096, ReLU", 12, MUTED, anchor="middle"))
    _arrow(b, 826, 365, 852, 365)
    cell = 11
    for r in range(8):
        for c in range(7):
            v = 0.25 + 0.6 * (0.5 + 0.5 * math.sin(0.9 * c + 0.5 * r))
            b.append(f'<rect x="{856 + c * cell}" y="{321 + r * cell}" width="{cell - 2}" height="{cell - 2}" rx="2" '
                     f'fill="{ACT}" opacity="{v:.2f}"/>')
    b.append(text(894, 428, "8 actions × 7", 13, INK, 700, "middle"))
    return svg(W, H, b)


# ---------------------------------------------------------------- section 3

# Section 2's FLOPs and bytes per phase. A step's roofline time is the sum over its phases.
MODELS = [("openvla", "OpenVLA, 1 action", [(4.094e12, 19.6e9), (80.2e9, 80.2e9)]),
          ("oft", "OpenVLA-OFT, 8 actions", [(8.808e12, 26.7e9)])]


def one_decode_step(tl):
    """Zoom window: the third of OpenVLA's 6 decode steps, with the output layer that picks its token."""
    def zoom(ks):
        starts = [i for i, b in enumerate(tl["blocks"]) if b == "decode" and tl["blocks"][i - 1] != "decode"]
        return ks[starts[2]][0], ks[starts[3]][0], "one decode step"
    return zoom


def one_layer(ks):
    """Zoom window: Llama 2's layer 16 in OFT's single pass, from one fused attention kernel to the next. The encoders'
    attention kernels come first, Llama 2's 32 last."""
    idx = [i for i, k in enumerate(ks) if ve.ATTENTION.search(k[5])][-32:]
    return ks[idx[15]][0], ks[idx[16]][0], "one transformer layer"


def section3():
    panels, figs, splits = [], [], []
    for key, title, phases in MODELS:
        tls, bars = ve.load_timelines(RESULTS, f"{key}-b1"), []
        split = {label: vb.block_ms(tl, vb.openvla, tl["checks"]["timed_graph_median_ms"]) for label, tl in tls}
        for slug, label, _ in ve.GPUS:
            if label not in split:
                continue
            runs = json.loads((RESULTS / slug / f"{slug}.json").read_text())["models"][key]["runs"]
            ms = next(r["median_ms"] for r in runs if r["mode"] == "graph")
            roof = sum(ve.floor_ms(f, b, dict(tls)[label]["peaks"]) for f, b in phases)
            bars.append((label, roof, vb.scaled(ms, split[label])))
            print(f"{title}, {label}: roofline {roof:.1f} ms, measured {ms:.1f} ms ({ms / roof:.2f}x),",
                  [round(v, 2) for v in bars[-1][2]], {k: round(v, 2) for k, v in split[label].items()})
        panels.append((title, bars))
        zoom = (lambda ks: next(one_decode_step(tl)(ks) for _, tl in tls if tl["kernels"] is ks)) if key == "openvla" else one_layer
        figs += [(f"timeline-{key}.svg", ve.charts.fig_timeline([(label, tl, vb.openvla(tl)) for label, tl in tls], vb.BLOCKS[:3], zoom, section_avg=True))]
        splits.append(list(split.items()))
    vmax = max(sum(r.values()) for rows in splits for _, r in rows)          # one time axis for both models
    stacked = ve.stack_panels([ve.charts.fig_stacked(rows, vb.BLOCKS, vmax=vmax) for rows in splits], [t for _, t, _ in MODELS])
    return [("ideal-vs-measured.svg", ve.fig_roofline_bars(panels, "Time per step (ms)", pw=380, parts=vb.PARTS)),
            *figs, ("time-by-block.svg", stacked)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tokens.svg", fig_tokens), ("transformer.svg", fig_transformer), ("action-tokens.svg", fig_action_tokens), ("oft.svg", fig_oft)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    for name, chart in section3():
        (OUT / name).write_text(chart)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
