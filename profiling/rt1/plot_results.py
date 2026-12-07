"""Draw the figures of the RT-1 note.

Writes SVGs to docs/assets/rt-1/. The FiLM EfficientNet diagram embeds the camera frame
docs/assets/history-of-vlas/rt1-camera.jpg. The section 3 charts read the PyTorch runs in results/rt-1/torch/<gpu>/.

Usage (from the repo root):  python profiling/rt1/plot_results.py
"""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "rt-1"
_spec = importlib.util.spec_from_file_location("vla_plot", ROOT / "profiling" / "vla_history" / "plot_results.py")
vla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vla)
svg, text, line, photo = vla.svg, vla.text, vla.line, vla.photo
INK, MUTED = vla.INK, vla.MUTED
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
TORCH = ROOT / "results" / "rt-1" / "torch"


def fig_film_efficientnet():
    """The instruction embedding scales and shifts every channel after each MBConv block, ending in 81 tokens per frame."""
    LM, VIS = "#eda100", "#6250d6"
    tint = {LM: "#fdf1d6", VIS: "#ebe8fb"}
    W, H = 1000, 300
    b = []

    def arrow(x1, y1, x2, y2, color=INK):
        if y1 == y2:
            b.append(line(x1, y1, x2 - 9, y2, color, 1.6))
            b.append(f'<polygon points="{x2 - 10},{y2 - 5} {x2},{y2} {x2 - 10},{y2 + 5}" fill="{color}"/>')
        else:
            b.append(line(x1, y1, x2, y2 - 9, color, 1.6))
            b.append(f'<polygon points="{x2 - 5},{y2 - 10} {x2},{y2} {x2 + 5},{y2 - 10}" fill="{color}"/>')

    def box(x, y, w, h, color, label, sub=None, size=15):
        b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{tint[color]}" stroke="{color}" stroke-width="1.6"/>')
        if sub:
            b.append(text(x + w / 2, y + h / 2 - 3, label, size, INK, 700, "middle"))
            b.append(text(x + w / 2, y + h / 2 + 15, sub, 12, MUTED, anchor="middle"))
        else:
            b.append(text(x + w / 2, y + h / 2 + 5, label, size, INK, 700, "middle"))

    # instruction -> sentence encoder -> embedding
    b.append(f'<rect x="20" y="30" width="190" height="44" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(115, 57, "“pick up the apple”", 13, MUTED, anchor="middle"))
    arrow(210, 52, 240, 52)
    box(240, 30, 230, 44, LM, "Universal Sentence Encoder", size=13.5)
    arrow(470, 52, 500, 52)
    box(500, 26, 150, 52, LM, "Embedding", "512 numbers")

    # frame -> MBConv -> FiLM -> ... -> MBConv -> FiLM -> 1x1 -> grid -> tokens
    y, h = 140, 48
    b.append(photo("rt1-camera.jpg", 20, 118, 140, 92, "filmcam"))
    b.append(text(90, 230, "camera frame", 12, MUTED, anchor="middle"))
    arrow(160, y + h / 2, 180, y + h / 2)
    box(180, y, 90, h, VIS, "MBConv")
    arrow(270, y + h / 2, 290, y + h / 2)
    box(290, y, 70, h, LM, "FiLM")
    b.append(text(392, y + h / 2 + 5, "…", 20, MUTED, 700, "middle"))
    arrow(360, y + h / 2, 376, y + h / 2)
    arrow(408, y + h / 2, 424, y + h / 2)
    box(424, y, 90, h, VIS, "MBConv")
    arrow(514, y + h / 2, 534, y + h / 2)
    box(534, y, 70, h, LM, "FiLM")
    arrow(604, y + h / 2, 624, y + h / 2)
    box(624, y, 104, h, VIS, "1 × 1 conv")
    arrow(728, y + h / 2, 748, y + h / 2)
    for r in range(9):
        for c in range(9):
            b.append(f'<rect x="{750 + c * 9}" y="{124 + r * 9}" width="8" height="8" rx="1.5" fill="{tint[VIS]}" stroke="{VIS}" stroke-width="0.8"/>')
    b.append(text(790, 222, "9 × 9 × 512", 12, MUTED, anchor="middle"))
    arrow(836, y + h / 2, 856, y + h / 2)
    box(856, y - 6, 124, h + 12, VIS, "81 tokens", "per frame")

    # the embedding feeds every FiLM layer
    b.append(line(569, 78, 569, 104, LM, 1.6))
    b.append(line(325, 104, 569, 104, LM, 1.6))
    arrow(325, 104, 325, y, LM)
    arrow(569, 104, 569, y, LM)

    # what FiLM does
    b.append(text(500, 272, "FiLM after each of the 26 MBConv blocks:  output = scale × input + shift, per channel", 13, INK, anchor="middle"))
    return svg(W, H, b)


def fig_tokenlearner():
    """TokenLearner: an MLP turns the 81 feature tokens into 8 attention maps, and each map's weighted average is one kept token."""
    import math
    TOK, VIS = "#eda100", "#6250d6"
    tint = {TOK: "#fdf1d6", VIS: "#ebe8fb"}
    W, H = 1000, 220
    b = []

    def arrow(x1, y, x2, color=INK):
        b.append(line(x1, y, x2 - 9, y, color, 1.6))
        b.append(f'<polygon points="{x2 - 10},{y - 5} {x2},{y} {x2 - 10},{y + 5}" fill="{color}"/>')

    def box(x, y, w, h, color, label, sub=None):
        b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{tint[color]}" stroke="{color}" stroke-width="1.6"/>')
        b.append(text(x + w / 2, y + h / 2 + (-3 if sub else 5), label, 15, INK, 700, "middle"))
        if sub:
            b.append(text(x + w / 2, y + h / 2 + 15, sub, 12, MUTED, anchor="middle"))

    cy = 100
    # 81 feature tokens
    for r in range(9):
        for c in range(9):
            b.append(f'<rect x="{30 + c * 10}" y="{cy - 45 + r * 10}" width="9" height="9" rx="1.5" fill="{tint[VIS]}" stroke="{VIS}" stroke-width="0.8"/>')
    b.append(text(74, cy + 66, "81 tokens", 13, INK, 700, "middle"))
    b.append(text(74, cy + 83, "9 × 9 × 512", 12, MUTED, anchor="middle"))
    arrow(124, cy, 150)
    box(150, cy - 28, 110, 56, TOK, "MLP", "512 → 64 → 8")
    arrow(260, cy, 284)

    # 8 attention maps (4 drawn), each a softmax over the 81 positions
    centers = [(2, 3), (6, 2), (4, 6), (7, 7)]
    for k, (pr, pc) in enumerate(centers):
        x0 = 288 + k * 62
        for r in range(9):
            for c in range(9):
                wgt = math.exp(-((r - pr) ** 2 + (c - pc) ** 2) / 4.0)
                op = 0.08 + 0.92 * wgt
                b.append(f'<rect x="{x0 + c * 5.6:.1f}" y="{cy - 25 + r * 5.6:.1f}" width="5" height="5" fill="{TOK}" opacity="{op:.2f}"/>')
        b.append(f'<rect x="{x0 - 2}" y="{cy - 27}" width="54" height="54" rx="4" fill="none" stroke="{TOK}" stroke-width="1.2"/>')
    b.append(text(553, cy + 5, "…", 20, MUTED, 700, "middle"))
    b.append(text(420, cy + 66, "8 attention maps", 13, INK, 700, "middle"))
    b.append(text(420, cy + 83, "one weight per position", 12, MUTED, anchor="middle"))
    arrow(572, cy, 596)
    box(596, cy - 28, 128, 56, TOK, "Weighted", "average per map")
    arrow(724, cy, 746)

    # the maps weight the original 81 features
    b.append(line(74, cy - 46, 74, cy - 68, VIS, 1.4))
    b.append(line(74, cy - 68, 660, cy - 68, VIS, 1.4))
    b.append(line(660, cy - 68, 660, cy - 38, VIS, 1.4))
    b.append(f'<polygon points="655,{cy - 38} 660,{cy - 28} 665,{cy - 38}" fill="{VIS}"/>')
    b.append(text(367, cy - 74, "features", 12, MUTED, anchor="middle"))

    # 8 kept tokens, then 48 over six frames
    for k in range(8):
        b.append(f'<rect x="748" y="{cy - 46 + k * 12}" width="28" height="9" rx="4.5" fill="{tint[TOK]}" stroke="{TOK}" stroke-width="1.2"/>')
    b.append(text(762, cy + 66, "8 tokens", 13, INK, 700, "middle"))
    b.append(text(762, cy + 83, "per frame", 12, MUTED, anchor="middle"))
    arrow(786, cy, 858)
    b.append(text(822, cy - 10, "× 6 frames", 12, MUTED, anchor="middle"))
    box(858, cy - 30, 122, 60, TOK, "48 tokens", "to the transformer")
    return svg(W, H, b)


def fig_transformer():
    """RT-1's transformer: 48 tokens, 8 pre-LayerNorm layers of causal attention and a single linear feed-forward, then 256 logits."""
    TOK, TRF, ACT = "#eda100", "#e87ba4", "#008300"
    tint = {TOK: "#fdf1d6", TRF: "#fce8f0", ACT: "#e3f2e3"}
    EDGE = "#94a3b8"
    W, H = 1000, 230
    b = []
    cy = 120

    def arrow(x1, x2, y=cy):
        b.append(line(x1, y, x2 - 9, y, INK, 1.6))
        b.append(f'<polygon points="{x2 - 10},{y - 5} {x2},{y} {x2 - 10},{y + 5}" fill="{INK}"/>')

    def box(x, w, color, label, sub=None, h=56, y=None):
        y = cy - h / 2 if y is None else y
        b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{tint[color]}" stroke="{color}" stroke-width="1.6"/>')
        b.append(text(x + w / 2, y + h / 2 + (-3 if sub else 5), label, 14, INK, 700, "middle"))
        if sub:
            b.append(text(x + w / 2, y + h / 2 + 15, sub, 12, MUTED, anchor="middle"))

    # 48 tokens: six frames of 8
    for f in range(6):
        for k in range(8):
            b.append(f'<rect x="{24 + f * 24}" y="{cy - 46 + k * 12}" width="18" height="8" rx="4" fill="{tint[TOK]}" stroke="{TOK}" stroke-width="1"/>')
    b.append(text(90, cy + 68, "48 tokens", 13, INK, 700, "middle"))
    b.append(text(90, cy + 85, "6 frames × 8, + position", 12, MUTED, anchor="middle"))
    arrow(170, 214)

    # one layer, repeated 8 times
    b.append(f'<rect x="214" y="{cy - 82}" width="560" height="164" rx="14" fill="#ffffff" stroke="{TRF}" stroke-width="1.6"/>')
    for k in (2, 1):
        b.append(f'<rect x="{214 + 5 * k}" y="{cy - 82 + 5 * k}" width="560" height="164" rx="14" fill="none" stroke="{TRF}" stroke-width="1" opacity="0.5"/>')
    b.append(text(760, cy - 60, "× 8 layers", 13, TRF, 700, "end"))

    def norm(x):
        b.append(f'<rect x="{x}" y="{cy - 26}" width="26" height="52" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="11" fill="{MUTED}" text-anchor="middle">Norm</text>')

    def add(x):
        b.append(f'<circle cx="{x}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>')
        b.append(text(x, cy + 5, "+", 15, INK, 700, "middle"))

    b.append(line(214, cy, 232, cy, INK, 1.6))
    norm(232)
    arrow(258, 272)
    box(272, 150, TRF, "Attention", "8 heads × 128", h=64)
    for r in range(5):
        for c in range(r + 1):
            b.append(f'<rect x="{392 + c * 5}" y="{cy + 34 + r * 5}" width="4" height="4" fill="{TRF}"/>')
    b.append(text(392, cy + 74, "causal", 10, MUTED))
    arrow(422, 442)
    add(452)
    arrow(462, 478)
    norm(478)
    arrow(504, 518)
    box(518, 150, TRF, "Linear", "512 → 512, no activation", h=64)
    arrow(668, 686)
    add(696)
    b.append(f'<path d="M226,{cy} L226,{cy - 50} L452,{cy - 50} L452,{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
    b.append(f'<path d="M466,{cy} L466,{cy - 50} L696,{cy - 50} L696,{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')

    # output head
    arrow(706, 790)
    box(790, 92, ACT, "Linear", "512 → 256")
    arrow(882, 900)
    box(900, 80, ACT, "Action", "tokens")
    return svg(W, H, b)


def fig_action_tokens():
    """RT-1's 11 action tokens: each is a distribution over 256 bins, and the most likely bin becomes that dimension's command."""
    import math
    ACT = "#008300"
    light, EDGE = "#e3f2e3", "#94a3b8"
    W, H = 1000, 210
    b = []
    groups = [("Mode", ["mode"]), ("Arm", ["x", "y", "z", "roll", "pitch", "yaw", "grip"]), ("Base", ["x", "y", "yaw"])]
    x = 97                                 # centres the 11 distributions
    for gi, (gname, dims) in enumerate(groups):
        gx0 = x
        for di, dname in enumerate(dims):
            peak = (3 + 5 * gi + 3 * di) % 11
            for k in range(12):
                hgt = 6 + 52 * math.exp(-((k - peak) ** 2) / 3.0)
                top = 140 - hgt
                fill = ACT if k == peak else light
                b.append(f'<rect x="{x + k * 5}" y="{top:.1f}" width="4" height="{hgt:.1f}" fill="{fill}" stroke="{ACT}" stroke-width="0.5"/>')
            b.append(line(x - 2, 141, x + 60, 141, EDGE, 1))
            b.append(text(x + 29, 162, dname, 12, MUTED, anchor="middle"))
            x += 70
        b.append(text((gx0 + x - 12) / 2, 50, gname, 15, INK, 700, "middle"))
        b.append(line(gx0, 60, x - 12, 60, ACT, 1.4))
        x += 24
    b.append(text(500, 196, "Each token is a choice among 256 bins over that dimension's range. The most likely bin becomes the command.", 13, INK, anchor="middle"))
    return svg(W, H, b)


# ---------------------------------------------------------------- section 3
# Each figure is drawn only when its data exists. The rest stay TODO placeholders in the note until RUNS.md fills them.

sys.path.insert(0, str(ROOT / "profiling" / "common"))
import charts  # noqa: E402
import op_class  # noqa: E402
import plot_style as ps  # noqa: E402

STEP_FLOPS, STEP_BYTES = 56.7e9, 1.94e9                   # section 2.1 and 2.2, released schedule, FP32
# Peak FLOP/s and DRAM bandwidth, and the precision each assumes.
PEAKS = {"nvidia-a100-sxm4-80gb": (156e12, 2039e9), "nvidia-geforce-rtx-4090": (82.6e12, 1008e9)}


def floor_ms(slug):
    f, b = PEAKS[slug]
    return max(STEP_FLOPS / f, STEP_BYTES / b) * 1e3


def _json(path):
    return json.loads(path.read_text()) if path.exists() else None


def torch_runs(slug):
    """{(schedule, mode): run} from the PyTorch results. Runs before the schedules existed are 'released'."""
    d = _json(TORCH / slug / f"{slug}.json")
    if not d:
        return {}
    return {(r.get("schedule", "released"), r["mode"]): r for r in d["model"]["runs"]}


def fig_ideal_vs_measured():
    """Roofline and measured (CUDA-graph) time per step, split by the kernel profile. RT-1 has no fused attention."""
    bars = []
    for slug, label, _ in ps.GPUS[:2]:
        run, prof = torch_runs(slug).get(("released", "graph")), _json(TORCH / slug / "profile" / "profile-summary.json")
        if run and prof:
            mm, att, el = ve.kernel_terms(run["median_ms"], prof["profile"]["share_by_category_pct"])
            bars.append((label, floor_ms(slug), [mm + att, el]))
    return ve.fig_roofline_bars([("RT-1, one step", bars)], "Time per step (ms)", parts=[("Matmul", ve.KERNELS[0][2]), ("Elementwise", ve.KERNELS[2][2])])


def timeline_with_blocks(slug):
    d = _json(TORCH / slug / "timeline" / "timeline-rt1-b1.json")
    return d if d and d.get("blocks") else None


def fig_blocks():
    """Stacked time per model block per GPU (blocks + time with no kernel running), from block-labelled timelines."""
    rows, inner = [], []
    for slug, label, _ in ps.GPUS[:2]:
        tl = timeline_with_blocks(slug)
        if not tl:
            continue
        ks, blk = tl["kernels"], tl["blocks"]
        t_ms = tl["checks"]["timed_graph_median_ms"]
        split = op_class.split_step(ks, t_ms)
        scale = split["busy_ms"] / (sum(k[1] for k in ks) / 1e3)
        per = {b: sum(k[1] for k, bb in zip(ks, blk) if (bb or "other") == b) / 1e3 * scale for b, _, _ in ps.BLOCKS[:4]}
        per["idle"] = split["idle"]
        rows.append((label, per))
        for b, blab, _ in ps.BLOCKS[:4]:
            cls = [op_class.classify(k[5]) for k, bb in zip(ks, blk) if (bb or "other") == b]
            tms = [k[1] for k, bb in zip(ks, blk) if (bb or "other") == b]
            if tms:
                inner.append((f"{label}, {blab}", {c: sum(t for t, cc in zip(tms, cls) if cc == c) / 1e3 * scale for c in ("matmul", "vector")}))
    if not rows:
        return None, None
    return (charts.fig_stacked(rows, [(k, lab, c) for k, lab, c in ps.BLOCKS], title="RT-1, one released step"),
            charts.fig_stacked(inner, [(k, lab, c) for k, lab, c in ps.OP_CLASSES[:2]], title="Inside each block"))


def fig_timeline_blocks():
    rows = []
    for slug, label, _ in ps.GPUS[:2]:
        tl = timeline_with_blocks(slug)
        if tl:
            rows.append((label, tl, op_class.classify_all([k[5] for k in tl["kernels"]]), [b or "other" for b in tl["blocks"]]))
    if not rows:
        return None

    def zoom(ks):          # pass 6 of 11, layer 4 of 8: RT-1's LayerNorms are 1 in TokenLearner, then 2 per layer
        idx = [i for i, k in enumerate(ks) if "layer_norm" in k[5]]
        i0 = 1 + (5 * 8 + 3) * 2
        return ks[idx[i0]][0], ks[idx[i0 + 2]][0], "one transformer layer"
    return charts.fig_timeline(rows, ps.OP_CLASSES[:2], zoom=zoom, block_items=ps.BLOCKS[:4])


def ncu_summary(slug):
    return _json(TORCH / slug / "ncu" / "ncu-summary.json")


def fig_util():
    panels = []
    for slug, label, _ in ps.GPUS[:2]:
        s = ncu_summary(slug)
        if s:
            comp = {b: {"flops_pct": v.get("flops_pct"), "dram_pct": v.get("dram_pct"), "sm_busy_pct": v.get("sm_busy_pct")}
                    for b, v in s["blocks"].items()}
            comp["step"] = {"flops_pct": s["step"].get("flops_pct"), "dram_pct": s["step"].get("dram_pct"), "sm_busy_pct": s["step"].get("sm_busy_pct")}
            panels.append((label, comp))
    comps = [(k, lab) for k, lab, _ in ps.BLOCKS[:4] if k != "diffusion"] + [("step", "Whole step")]
    return charts.fig_util_panels(panels, comps) if panels else None


def fig_rooflines():
    out = {}
    for slug, label, _ in ps.GPUS[:2]:
        s = ncu_summary(slug)
        if not s:
            continue
        pts = []
        for b, v in list(s["blocks"].items()) + [("step", s["step"])]:
            if v.get("flops") and v.get("dram_bytes") and v.get("time_ms"):
                color = ps.BLOCK_COLOR.get(b, ps.INK)
                pts.append((ps.BLOCK_LABEL.get(b, "Whole step"), v["flops"] / v["dram_bytes"], v["flops"] / (v["time_ms"] / 1e3), color, False))
        pts.append(("Section 2.2 prediction", STEP_FLOPS / STEP_BYTES, STEP_FLOPS / (floor_ms(slug) / 1e3), ps.INK, True))
        out[f"roofline-{slug.split('-')[-1] if 'thor' in slug else label.lower().replace(' ', '')}.svg"] = charts.fig_roofline(PEAKS[slug], pts)
    return out


def latency_plots():
    """Per-step latency of every timed run, written next to its results file."""
    for slug, label, _ in ps.GPUS[:2]:
        f = TORCH / slug / f"{slug}.json"
        d = _json(f)
        if not d:
            continue
        for r in d["model"]["runs"]:
            if r.get("times_ms"):
                name = f"{r.get('schedule', 'released')}-{r['mode']}-latency.svg"
                (f.parent / name).write_text(charts.fig_latency(r["times_ms"], f"RT-1 {label}, {r.get('schedule', 'released')}, {r['mode']}"))
                print("wrote", f.parent / name)


def section3():
    figs = {"ideal-vs-measured.svg": fig_ideal_vs_measured(),
            "timeline-blocks.svg": fig_timeline_blocks(), "utilization.svg": fig_util()}
    figs["time-by-block.svg"], figs["block-op-classes.svg"] = fig_blocks()
    figs.update(fig_rooflines())
    return {k: v for k, v in figs.items() if v}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("film-efficientnet.svg", fig_film_efficientnet), ("tokenlearner.svg", fig_tokenlearner),
                     ("transformer.svg", fig_transformer), ("action-tokens.svg", fig_action_tokens)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    for name, chart in section3().items():
        (OUT / name).write_text(chart)
        print("wrote", OUT / name)
    latency_plots()


if __name__ == "__main__":
    main()
