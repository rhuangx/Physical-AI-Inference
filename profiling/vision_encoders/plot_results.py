"""Draw the section 3 figures of the Vision Encoders note from the benchmark results.

Reads results/vision-encoders/<gpu>/<gpu>.json, <gpu>/profile/profile-summary.json and
<gpu>/timeline/ and writes SVGs to docs/assets/vision-encoders/. A GPU whose results are
missing is skipped, so Thor appears once its folder exists.

The other notes' plot scripts load the helpers below (fig_vbars, fig_roofline_bars, stack_panels
and so on), so they stay here.

Usage (from the repo root):  python profiling/vision_encoders/plot_results.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "vision-encoders"
OUT = ROOT / "docs" / "assets" / "vision-encoders"
sys.path.insert(0, str(ROOT / "profiling" / "common"))
import charts                                              # noqa: E402
from op_class import classify_all, split_step              # noqa: E402
import plot_style                                          # noqa: E402
from plot_style import HEADING, LABEL, OP_CLASSES, SMALL, svg       # noqa: E402

# Roofline times use section 2's FLOPs and weight bytes, and the sweep's BF16 dense peaks.
WORKLOADS = [("siglip224", "SigLIP So400m/14, 224", 219e9, 0.82e9), ("siglip384", "SigLIP So400m/14, 384", 666e9, 0.83e9),
             ("dinov2_224", "DINOv2 ViT-L/14, 224", 162e9, 0.61e9)]
ATTENTION = re.compile(r"flash_fwd|flash_bwd|fmha|efficient_attention|flash_attn")   # fused attention, as in op_class.py

# Fixed colour per GPU (validated categorical slots 2-3), used in every figure.
GPUS = [
    ("nvidia-geforce-rtx-4090", "RTX 4090", "#eb6834"),
    ("nvidia-thor", "Thor", "#1baf7a"),
]
MODELS = [("siglip224", "SigLIP, 224"), ("siglip384", "SigLIP, 384"), ("dinov2_224", "DINOv2, 224")]

INK, MUTED, GRID, FONT = "#0f172a", "#64748b", "#e2e8f0", "Inter, -apple-system, system-ui, Segoe UI, Roboto, Helvetica, Arial, sans-serif"


def load():
    data = {}
    for slug, label, color in GPUS:
        sweep = RESULTS / slug / f"{slug}.json"
        if not sweep.exists():
            continue
        prof = RESULTS / slug / "profile" / "profile-summary.json"
        data[slug] = {
            "label": label, "color": color,
            "sweep": json.loads(sweep.read_text()),
            "profile": json.loads(prof.read_text()) if prof.exists() else None,
        }
    return data


def run(sweep, model, mode, batch):
    for r in sweep["configs"][model]["runs"]:
        if r["mode"] == mode and r["batch"] == batch:
            return r
    return None


def text(x, y, s, size=13, color=INK, weight=400, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'


def line(x1, y1, x2, y2, color=GRID, width=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>'


def measured_terms(g, model):
    """Measured batch-1 CUDA-graph time, split by the kernel profile's shares into matmul and vector."""
    ms = run(g["sweep"], model, "graph", 1)["median_ms"]
    r = next(r for r in g["profile"]["configs"][model]["runs"] if r["batch"] == 1)
    return kernel_terms(ms, r["share_by_category_pct"])


def fig_vbars(groups, legend, ylabel, tick, ymax=None, spread=False):
    """Compact grouped bar chart with bars going up. groups: [(group label, [(bar label, [(value, colour)], top label)])],
    each bar's segments stacked from the bottom. legend: [(label, colour)]. ymax fixes the axis, so panels can share it.
    spread=True uses wider bars with the same fixed gaps in every chart, centred on the canvas."""
    bw, bgap, ggap, left, top, ph, right = 40, 12, 36, 56, 64, 200, 16
    if spread:
        bw, bgap, ggap = 64, 40, 100
    widths = [len(bars) * (bw + bgap) - bgap for _, bars in groups]
    w = max(left + sum(widths) + ggap * (len(groups) - 1) + right, left + sum(46 + 8 * len(lab) for lab, _ in legend))
    h = top + ph + 56
    longest = max(sum(v for v, _ in segs) for _, bars in groups for _, segs, _ in bars)
    ymax = ymax or int(-(-longest * 1.12 // tick) * tick)
    ys = lambda v: top + ph - v / ymax * ph
    b, lx = [], left
    for lab, color in legend:
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, SMALL)]
        lx += 20 + 8 * len(lab) + 26
    for v in range(0, ymax + 1, tick):
        b += [line(left, ys(v), w - right, ys(v)), text(left - 8, ys(v) + 4, str(v), SMALL, MUTED, anchor="end")]
    b.append(f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">{ylabel}</text>')
    content = sum(widths) + ggap * (len(groups) - 1)
    inner = sum(len(bars) - 1 for _, bars in groups)
    if inner and content < w - left - right - 16 and not spread:       # spare width (wide legend): spread the bars, up to 36 px apart
        bgap = min(36, bgap + (w - left - right - 16 - content) / inner)
        widths = [len(bars) * (bw + bgap) - bgap for _, bars in groups]
        content = sum(widths) + ggap * (len(groups) - 1)
    x = left + 8 + max(0, (w - left - right - 16 - content) / 2)
    for (glabel, bars), gw in zip(groups, widths):
        for blabel, segs, tlabel in bars:
            y = top + ph
            for v, color in segs:
                hh = v / ymax * ph
                b.append(f'<rect x="{x:.1f}" y="{y - hh:.1f}" width="{bw}" height="{max(hh - 1, 0.5):.1f}" rx="2" fill="{color}"/>')
                y -= hh
            b.append(text(x + bw / 2, y - 6, tlabel, LABEL, INK, 600, "middle"))
            b.append(text(x + bw / 2, top + ph + 16, blabel, SMALL, MUTED, anchor="middle"))
            x += bw + bgap
        b.append(text(x - bgap - gw / 2, top + ph + 36, glabel, HEADING, INK, 700, "middle"))
        x += ggap - bgap
    return svg(w, h, b)


def fig_tflops_vs_batch(data):
    """Small multiples: achieved TFLOPS (analytic FLOPs / measured time) vs batch size."""
    gpus = list(data.values())
    batches = [1, 2, 3, 4, 8, 16, 32, 64]
    pw, ph, gapx, left, top, ymax = 236, 210, 64, 56, 70, 180
    w = left + 3 * pw + 2 * gapx + 90
    h = top + ph + 60
    b = []
    lx = left
    for g in gpus:
        b += [line(lx, 24, lx + 22, 24, g["color"], 2.5), text(lx + 30, 28.5, g["label"], SMALL)]
        lx += 120
    pos = {bt: i for i, bt in enumerate(batches)}
    for p, (key, mlabel) in enumerate(MODELS):
        x0 = left + p * (pw + gapx)
        xs = lambda bt: x0 + pos[bt] / (len(batches) - 1) * pw
        ys = lambda v: top + ph - min(v, ymax) / ymax * ph
        b.append(text(x0, top - 18, mlabel, HEADING, INK, 700))
        for v in range(0, ymax + 1, 40):
            b.append(line(x0, ys(v), x0 + pw, ys(v)))
            if p == 0:
                b.append(text(x0 - 8, ys(v) + 4, str(v), SMALL, MUTED, anchor="end"))
        for bt in batches:
            b.append(text(xs(bt), top + ph + 18, str(bt), SMALL, MUTED, anchor="middle"))
        b.append(text(x0 + pw / 2, top + ph + 38, "Batch size", SMALL, MUTED, anchor="middle"))
        ends = []
        for g in gpus:
            gflops = g["sweep"]["configs"][key]["gflops_analytic"]
            runs = [(bt, r) for bt in batches if (r := run(g["sweep"], key, "graph", bt))]
            if not runs:
                continue
            vals = [bt * gflops / r["median_ms"] for bt, r in runs]
            pts = [(xs(bt), ys(v)) for (bt, _), v in zip(runs, vals)]
            b.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                     f'stroke="{g["color"]}" stroke-width="2" stroke-linejoin="round"/>')
            b += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{g["color"]}" stroke="#ffffff" stroke-width="1.5"/>' for x, y in pts]
            ends.append([pts[-1][1], vals[-1], g["color"]])
        ends.sort()                       # top to bottom, then push apart so labels never overlap
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
        for y, v, color in ends:
            b += [f'<circle cx="{x0 + pw + 12}" cy="{y:.1f}" r="3.5" fill="{color}"/>', text(x0 + pw + 19, y + 4, f"{v:.0f}", SMALL, INK, 600)]
    b.append(f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">Achieved TFLOPS</text>')
    return svg(w, h, b)


def close_start_gap(tl):
    """Remove the pause the profiler can leave after the first few kernels. The step timed without the profiler is
    shorter by about that pause, so it is not part of a normal step. Later kernels move forward, nothing else changes."""
    ks = tl["kernels"]
    gap, i = max((ks[i][0] - ks[i - 1][0] - ks[i - 1][1], i) for i in range(1, min(6, len(ks))))
    if gap > 20:                                             # µs, normal gaps between kernels are a few
        for k in ks[i:]:
            k[0] -= gap
    return tl


def load_timelines(results, case):
    """[(GPU label, timeline dict)] for every GPU with results/<note>/<gpu>/timeline/timeline-<case>.json, or .json.gz
    for the timelines too large to keep uncompressed."""
    import gzip
    rows = []
    for slug, label, _ in GPUS:
        path = results / slug / "timeline" / f"timeline-{case}.json"
        if path.exists():
            rows.append((label, close_start_gap(json.loads(path.read_text()))))
        elif path.with_suffix(".json.gz").exists():
            rows.append((label, close_start_gap(json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes())))))
    return rows


def kernel_util(k, peaks):
    """Share of peak FLOPS or DRAM bandwidth, whichever is higher, capped at 100%. None if unknown.
    Kernels whose tensors stay in L2 can exceed DRAM bandwidth, so they are capped. Embedding lookups
    (gather, index select) read a few rows, not the whole table their op receives, so they stay unknown."""
    start, dur, kind, flops, nbytes, name = k
    if flops is None or dur <= 0 or "gather" in name or "indexSelect" in name:
        return None
    s = dur * 1e-6
    return min(100.0, 100 * max(flops / s / peaks["flops"], nbytes / s / peaks["bandwidth"]))


def floor_ms(flops, nbytes, peaks):
    """Roofline time: the larger of compute time at peak FLOP/s and memory time at peak bandwidth."""
    return 1e3 * max(flops / peaks["flops"], nbytes / peaks["bandwidth"])


def stack_panels(panels, titles, crop=44):
    """Stack SVGs from charts.py top to bottom, each under a bold title (none if the title is empty). Panels after
    the first lose their top `crop` pixels, which hold the legend the first panel already shows."""
    parts, y, w = [], 0, 0
    for i, (s, title) in enumerate(zip(panels, titles)):
        pw, ph = (float(v) for v in re.search(r'width="([\d.]+)" height="([\d.]+)"', s).groups())
        top, strip = (crop if i else 0), (28 if title else 0)
        if title:
            parts.append(text(16, y + 22, title, HEADING, INK, 700))
        parts.append(f'<svg x="0" y="{y + strip}" width="{pw}" height="{ph - top}" viewBox="0 {top} {pw} {ph - top}">'
                     f'{s[s.index(">") + 1:s.rindex("</svg>")]}</svg>')
        y += strip + ph - top
        w = max(w, pw)
    return svg(w, y, parts)


def kernel_terms(ms, share):
    """ms split by a kernel profile's shares into matmul (with conv and fused attention) and vector (elementwise and norms)."""
    sh = [sum(share.get(k, 0) for k in ("matmul", "conv", "attention")), share.get("elementwise", 0) + share.get("norm", 0)]
    return [ms * v / sum(sh) for v in sh]


def fig_roofline_bars(panels, ylabel, pw=284, parts=None):
    """Panels side by side: each GPU's roofline time (grey) next to its measured time, stacked by part.
    panels: [(title, [(GPU label, roofline ms, [ms per part])])].
    parts: [(legend label, colour)] of a measured bar's segments, bottom up, matmul and vector by default.
    One linear time axis for every panel, so bars compare across panels. A bar of (GPU label, None, None) draws no bars,
    only "does not fit" over the GPU's label."""
    left, top, ph, bw, pair = 52, 72, 240, 34, 4
    parts = parts or [(lab, c) for _, lab, c in OP_CLASSES[:2]]
    pgap = 18
    pmax = 1.12 * max(max(roof, sum(terms)) for _, bars in panels for _, roof, terms in bars if terms is not None)
    w, h = plot_style.WIDTH, top + ph + 36             # one canvas width for every note, so the fonts match on the page
    left += max(0, (w - 8 - left - len(panels) * pw - (len(panels) - 1) * pgap) / 2)
    lx = (w - 162 - sum(44 + 7.5 * len(lab) for lab, _ in parts)) / 2 if len(panels) == 1 else left            # legend, centred over a single panel
    halo = lambda t: t.replace("<text ", '<text stroke="#ffffff" stroke-width="5" stroke-linejoin="round" paint-order="stroke" ', 1)
    num = lambda v: f"{v:.0f}" if v >= 99.5 else f"{v:.1f}"
    b = [f'<rect x="{lx}" y="13" width="16" height="14" rx="3" fill="#94a3b8"/>',
         text(lx + 23, 24.5, "Roofline", SMALL), text(lx + 112, 24.5, "Measured:", SMALL, MUTED),
         f'<text transform="translate({left - 38} {top + ph / 2}) rotate(-90)" font-size="{plot_style.SMALL}" fill="{MUTED}" text-anchor="middle">{ylabel}</text>']
    lx += 186
    for lab, color in parts:
        b += [f'<rect x="{lx}" y="13" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 24.5, lab, SMALL)]
        lx += 44 + 7.5 * len(lab)
    for i, (title, bars) in enumerate(panels):
        x0 = left + i * (pw + pgap)
        tick = next(t for t in (1, 2, 4, 5, 10, 20, 50, 100, 200, 500, 1000) if pmax / t <= 6)
        ys = lambda v: top + ph - v / pmax * ph
        b.append(text(x0 + pw / 2, 58, title, plot_style.HEADING, INK, 700, "middle"))
        for v in range(0, int(pmax) + 1, tick):
            b.append(line(x0, ys(v), x0 + pw, ys(v)))
            if i == 0:
                b.append(text(x0 - 8, ys(v) + 4, str(v), plot_style.SMALL, MUTED, anchor="end"))
        slot = pw / len(bars)
        for j, (glabel, roof, terms) in enumerate(bars):
            x = x0 + j * slot + (slot - 2 * bw - pair) / 2
            if terms is None:
                b += [text(x + bw + pair / 2, top + ph - 10, "does not fit", plot_style.SMALL, MUTED, 600, "middle"),
                      text(x + bw + pair / 2, top + ph + 24, glabel, plot_style.HEADING, INK, 700, "middle")]
                continue
            ms = sum(terms)
            b += [f'<rect x="{x:.1f}" y="{ys(roof):.1f}" width="{bw}" height="{top + ph - ys(roof):.1f}" rx="3" fill="#94a3b8"/>',
                  halo(text(x + bw / 2, ys(roof) - 6, num(roof), plot_style.LABEL, MUTED, 600, "middle"))]
            x += bw + pair
            y = top + ph
            for v, (_, color) in zip(terms, parts):
                hh = v / pmax * ph
                if not v:
                    continue
                b.append(f'<rect x="{x:.1f}" y="{y - hh:.1f}" width="{bw}" height="{max(hh - 1, 0.5):.1f}" rx="2" fill="{color}"/>')
                y -= hh
            b += [halo(text(x + bw / 2, y - 6, num(ms), plot_style.LABEL, INK, 700, "middle")),
                  text(x - pair / 2, top + ph + 24, glabel, plot_style.HEADING, INK, 700, "middle")]
    return svg(w, h, b)


def fig_measured(panels, ylabel, parts=None):
    """Measured times only, from fig_roofline_bars' panels, as horizontal bars stacked by part on one shared time axis:
    one row per GPU, under a heading per panel when there is more than one. Bars of a GPU the model does not fit are
    left out. ylabel names the time axis. Times are given in ms: when the longest bar is 10 s or more, the axis and the
    totals are written in seconds and a ylabel ending in "(ms)" ends in "(s)"."""
    parts = parts or [(lab, c) for _, lab, c in OP_CLASSES[:2]]
    panels = [(title, [(g, t) for g, _, t in bars if t is not None]) for title, bars in panels]
    unit = "s" if max(sum(t) for _, bars in panels for _, t in bars) >= 1e4 else "ms"
    if unit == "s":
        panels = [(title, [(g, [v / 1e3 for v in t]) for g, t in bars]) for title, bars in panels]
        ylabel = ylabel[:-4] + "(s)" if ylabel.endswith("(ms)") else ylabel
    if len(panels) > 1 and all(len(bars) == 1 for _, bars in panels):     # one GPU per panel: the panel names label the rows
        panels = [("", [(title, bars[0][1]) for title, bars in panels])]
    many = len(panels) > 1
    left, right, top, bh, gap, w = 220, 140, 64, 26, 10, plot_style.WIDTH
    pw = w - left - right
    vmax = max(sum(t) for _, bars in panels for _, t in bars) * 1.04
    tick = next(t for t in (0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000) if vmax / t <= 6)
    xs = lambda v: left + v / vmax * pw
    num = lambda v: f"{v:.0f}" if v >= 99.5 else f"{v:.1f}"
    b = plot_style.legend(parts, left, 28)
    y = top
    for title, bars in panels:
        if many:
            b.append(text(16, y + 14, title, plot_style.HEADING, INK, 700))
            y += 26
        for g, terms in bars:
            b.append(text(left - 12, y + bh / 2 + 5, g, plot_style.LABEL if many else plot_style.HEADING, INK, 600 if many else 700, "end"))
            x = left
            for v, (_, color) in zip(terms, parts):
                seg = xs(v) - left
                if seg > 0:
                    b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
                x += seg
            b.append(text(x + 8, y + bh / 2 + 5, f"{num(sum(terms))} {unit}", LABEL, INK, 700))
            y += bh + gap
        y += 10 if many else 0
    b += [line(left, y, left + pw, y, MUTED), text(left + pw / 2, y + 34, ylabel, SMALL, MUTED, anchor="middle")]
    v = 0
    while v <= vmax:
        b.append(text(xs(v), y + 16, f"{v:g}", SMALL, MUTED, anchor="middle"))
        v += tick
    return svg(w, y + 46, b)


def fig_ideal(data):
    """Measured (CUDA-graph) time per image at batch 1, split into matmul and vector, one group per encoder."""
    return fig_measured([(label, [(g["label"], floor_ms(flops, nbytes, g["sweep"]["peaks"]), measured_terms(g, key)) for g in data.values()])
                         for key, label, flops, nbytes in WORKLOADS], "Time per image (ms)")


def timeline_rows(results, case, gpus=None):
    """[(GPU label, timeline, op class per kernel)] for charts.fig_timeline_split. gpus, GPU labels, keeps only those."""
    return [(label, tl, classify_all([k[5] for k in tl["kernels"]])) for label, tl in load_timelines(results, case)
            if not gpus or label in gpus]


def op_split(tl):
    """Matmul, vector and idle ms for one CUDA-graph pass. Idle is the unprofiled step time minus kernel time."""
    s = split_step(tl["kernels"], tl["checks"]["timed_graph_median_ms"])
    return {k: s[k] for k, _, _ in OP_CLASSES}


def main():
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    figs = (("tflops-vs-batch.svg", fig_tflops_vs_batch(data)),
            ("ideal-vs-measured.svg", fig_ideal(data)),
            ("timeline.svg", charts.fig_timeline_split(timeline_rows(RESULTS, "siglip224-b1", ("Thor",)), OP_CLASSES[:2], section_avg=False)))
    for name, body in figs:
        (OUT / name).write_text(body)
        print("wrote", OUT / name)
    for key, label, flops, nbytes in WORKLOADS:
        for g in data.values():
            f, best = floor_ms(flops, nbytes, g["sweep"]["peaks"]), run(g["sweep"], key, "graph", 1)["median_ms"]
            print(f"{label}, {g['label']}: roofline {f:.2f} ms, measured {best:.2f} ms ({best / f:.1f}x)")
    for label, tl in load_timelines(RESULTS, "siglip224-b1"):
        print(label, {k: round(v, 3) for k, v in op_split(tl).items()})



def fig_util():
    """Per-op-class utilization from Nsight Compute (section 2's FLOPs), drawn once run.sh ncu has run."""
    import ncu
    import plot_style
    panels = ncu.panels(RESULTS, "siglip224-b1", 219e9, plot_style.GPUS)
    return charts.fig_util_panels(panels, [("matmul", "Matmul"), ("vector", "Vector"), ("step", "Whole pass")]) if panels else None


def write_util():
    body = fig_util()
    if body:
        (OUT / "utilization.svg").write_text(body)
        print("wrote", OUT / "utilization.svg")


if __name__ == "__main__":
    main()
    write_util()
