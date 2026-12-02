"""Draw the section 3 figures of the Diffusion & Flow Matching note from the benchmark results.

Reads results/diffusion-flow-matching/<gpu>/<gpu>.json, <gpu>/profile/profile-summary.json and
<gpu>/timeline/ and writes SVGs to docs/assets/diffusion-flow-matching/. Reuses the drawing helpers
and GPU colours of ../vision_encoders/plot_results.py so all notes look the same.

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


def fig_per_action(data):
    """Measured time per action (10 steps of 50 actions, CUDA graphs), split by kernel type."""
    bars = []
    for g in data.values():
        t = measured(g["sweep"], 10, 50)
        sh = g["profile"]["share_by_category_pct"]
        bars.append((g["label"].replace("RTX ", ""), [(t * sh.get(k, 0) / 100, c) for k, _, c in KERNELS], f"{t:.1f}"))
    return ve.fig_vbars([("π0 action expert, 10 steps", bars)], [(lab, c) for _, lab, c in KERNELS], "Time per action (ms)", 10)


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


def fig_kernel_mix(data):
    """100% stacked bars: GPU time by kernel type for one action, as in the other notes."""
    left, right, top, bh, gap, w = 200, 110, 70, 26, 10, 900
    pw = w - left - right
    h = top + len(data) * (bh + gap) + 24 + 10
    b, lx = [], left
    for _, lab, color in KERNELS:
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, 13)]
        lx += 130
    y = top
    b.append(text(16, y + 4, "10 steps of 50 actions", 13, INK, 700))
    y += 14
    for g in data.values():
        prof = g["profile"]
        share = prof["share_by_category_pct"]
        b.append(text(left - 12, y + bh / 2 + 4.5, g["label"], 13, MUTED, anchor="end"))
        x = left
        for key, _, color in KERNELS:
            seg = share.get(key, 0) / 100 * pw
            b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            if seg > 30:
                b.append(text(x + (seg - 2) / 2, y + bh / 2 + 4.5, f"{share[key]:.0f}%", 12, "#ffffff" if key == "matmul" else INK, 600, "middle"))
            x += seg
        y += bh + gap
    return svg(w, h, b)


def main():
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("per-action.svg", fig_per_action), ("steps-chunk.svg", fig_steps_chunk),
                     ("kernel-time-mix.svg", fig_kernel_mix)):
        (OUT / name).write_text(fn(data))
        print("wrote", OUT / name)
    (OUT / "timeline.svg").write_text(ve.fig_timeline(ve.load_timelines(RESULTS, "expert-1step-50actions")))
    print("wrote", OUT / "timeline.svg")


if __name__ == "__main__":
    main()
