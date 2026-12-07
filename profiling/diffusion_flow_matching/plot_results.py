"""Draw the section 3 figures of the Diffusion & Flow Matching note from the benchmark results.

Reads results/diffusion-flow-matching/<gpu>/<gpu>.json, <gpu>/profile/profile-summary.json and
<gpu>/timeline/ and writes SVGs to docs/assets/diffusion-flow-matching/. Reuses the drawing helpers
and GPU colours of ../vision_encoders/plot_results.py and the shared charts in ../common so all
notes look the same.

Usage (from the repo root):  python profiling/diffusion_flow_matching/plot_results.py
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "diffusion-flow-matching"
OUT = ROOT / "docs" / "assets" / "diffusion-flow-matching"
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
svg, text, line = ve.svg, ve.text, ve.line
INK, MUTED, GRID = ve.INK, ve.MUTED, ve.GRID
KERNELS = ve.KERNELS[:3]                                   # matmul, attention, elementwise
STEPS, CHUNKS = [1, 2, 4, 6, 8, 10], [10, 25, 50, 100, 200]
charts, KERNEL_TYPES = ve.charts, ve.KERNEL_TYPES
# Section 2: one action is 10 steps of 50 actions, 382 GFLOPs, reading the 0.62 GB of weights and the 15 MB KV cache each step.
ACTION_FLOPS, ACTION_BYTES = 382e9, 6.4e9


def load():
    data = {}
    for slug, label, color in ve.GPUS:
        sweep = RESULTS / slug / f"{slug}.json"
        if not sweep.exists():
            continue
        prof = RESULTS / slug / "profile" / "profile-summary.json"
        data[slug] = {"label": label, "color": color, "sweep": json.loads(sweep.read_text()),
                      "profile": json.loads(prof.read_text())["profile"] if prof.exists() else None}
    return data


def measured(sweep, steps, chunk, mode="graph"):
    return next(r["median_ms"] for r in sweep["expert"]["runs"] if r["mode"] == mode and r["steps"] == steps and r["chunk"] == chunk)


def fig_steps_chunk(data):
    """Two panels, one line per GPU: time per action against denoising steps, and against chunk length."""
    gpus = list(data.values())
    pw, ph, gapx, left, top, ymax = 340, 210, 90, 64, 70, 80
    w = left + 2 * pw + gapx + 70
    h = top + ph + 60
    b = []
    ve_legend = left
    for g in gpus:
        b += [line(ve_legend, 24, ve_legend + 22, 24, g["color"], 2.5), text(ve_legend + 30, 28.5, g["label"], 13, INK, 600)]
        ve_legend += 120
    panels = [("Denoising steps, 50 actions", STEPS, lambda sw, v: measured(sw, v, 50), "Steps"),
              ("Chunk length, 10 steps", CHUNKS, lambda sw, v: measured(sw, 10, v), "Actions per chunk")]
    for p, (title, xvals, value, xlabel) in enumerate(panels):
        x0 = left + p * (pw + gapx)
        xs = lambda v: x0 + v / xvals[-1] * pw
        ys = lambda v: top + ph - v / ymax * ph
        b.append(text(x0, top - 18, title, 14, INK, 700))
        for v in range(0, ymax + 1, 20):
            b += [line(x0, ys(v), x0 + pw, ys(v)), text(x0 - 8, ys(v) + 4, str(v), 12, MUTED, anchor="end")]
        for v in (xvals if p == 0 else [0, 50, 100, 150, 200]):
            b.append(text(xs(v), top + ph + 18, str(v), 12, MUTED, anchor="middle"))
        b.append(text(x0 + pw / 2, top + ph + 38, xlabel, 12, MUTED, anchor="middle"))
        ends = []
        for g in gpus:
            vals = [value(g["sweep"], v) for v in xvals]
            pts = [(xs(v), ys(t)) for v, t in zip(xvals, vals)]
            b.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                     f'stroke="{g["color"]}" stroke-width="2" stroke-linejoin="round"/>')
            b += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{g["color"]}" stroke="#ffffff" stroke-width="1.5"/>' for x, y in pts]
            ends.append([pts[-1][1], vals[-1], g["color"]])
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
        for y, v, color in ends:
            b += [f'<circle cx="{x0 + pw + 12}" cy="{y:.1f}" r="3.5" fill="{color}"/>', text(x0 + pw + 19, y + 4, f"{v:.0f}", 12, INK, 600)]
    b.append(f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" font-size="12" fill="{MUTED}" text-anchor="middle">Time per action (ms)</text>')
    return svg(w, h, b)


def fig_ideal(data):
    """Roofline and measured (CUDA-graph) time per action, 10 steps of 50 actions, split by kernel type."""
    bars = [(g["label"], ve.floor_ms(ACTION_FLOPS, ACTION_BYTES, g["sweep"]["peaks"]),
             ve.kernel_terms(measured(g["sweep"], 10, 50), g["profile"]["share_by_category_pct"])) for g in data.values()]
    return ve.fig_roofline_bars([("π0 action expert, 10 steps of 50 actions", bars)], "Time per action (ms)")


def main():
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    case = "expert-1step-50actions"
    figs = (("steps-chunk.svg", fig_steps_chunk(data)),
            ("ideal-vs-measured.svg", fig_ideal(data)), ("kernel-time-mix.svg", ve.fig_op_split(RESULTS, case)),
            ("timeline.svg", charts.fig_timeline(ve.timeline_rows(RESULTS, case), KERNEL_TYPES[:3], ve.attention_block)))
    for name, body in figs:
        (OUT / name).write_text(body)
        print("wrote", OUT / name)
    for g in data.values():
        f, best = ve.floor_ms(ACTION_FLOPS, ACTION_BYTES, g["sweep"]["peaks"]), measured(g["sweep"], 10, 50)
        print(f"{g['label']}: roofline {f:.2f} ms, measured {best:.1f} ms ({best / f:.1f}x)")
    for label, tl in ve.load_timelines(RESULTS, case):
        print(label, {k: round(v, 3) for k, v in ve.op_split(tl).items()})



def fig_util():
    """Per-op-class utilization from Nsight Compute (section 2's FLOPs), drawn once run.sh ncu has run."""
    import ncu
    import plot_style
    panels = ncu.panels(RESULTS, "expert-1step-50actions", 38e9, plot_style.GPUS)
    return charts.fig_util_panels(panels, [("matmul", "Matmul"), ("vector", "Elementwise"), ("step", "Whole pass")]) if panels else None


def write_util():
    body = fig_util()
    if body:
        (OUT / "utilization.svg").write_text(body)
        print("wrote", OUT / "utilization.svg")


if __name__ == "__main__":
    main()
    write_util()
