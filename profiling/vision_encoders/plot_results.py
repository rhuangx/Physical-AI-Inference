"""Draw the section 3 figures of the Vision Encoders note from the benchmark results.

Reads results/vision-encoders/<gpu>/<gpu>.json, <gpu>/profile/profile-summary.json and
<gpu>/timeline/ and writes SVGs to docs/assets/vision-encoders/. A GPU whose results are
missing is skipped, so Thor appears once its folder exists.

The helpers below fig_vbars, fig_timeline and one_block are also loaded by the other notes'
plot scripts, so they stay here. stack_panels and attention_block are shared the same way.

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
from op_class import classify, split_step                  # noqa: E402
from plot_style import KERNEL_TYPES                        # noqa: E402

# Roofline times use section 2's FLOPs and weight bytes, and the sweep's BF16 dense peaks.
WORKLOADS = [("siglip224", "SigLIP So400m/14, 224", 219e9, 0.82e9), ("siglip384", "SigLIP So400m/14, 384", 666e9, 0.83e9),
             ("dinov2_224", "DINOv2 ViT-L/14, 224", 162e9, 0.61e9)]
ATTENTION = re.compile(r"flash_fwd|flash_bwd|fmha|efficient_attention|flash_attn")   # fused attention, as in op_class.py

# Fixed colour per GPU (validated categorical slots 1-3), used in every figure.
GPUS = [
    ("nvidia-a100-sxm4-80gb", "A100", "#2a78d6"),
    ("nvidia-geforce-rtx-4090", "RTX 4090", "#eb6834"),
    ("nvidia-thor", "Thor", "#1baf7a"),
]
MODELS = [("siglip224", "SigLIP, 224"), ("siglip384", "SigLIP, 384"), ("dinov2_224", "DINOv2, 224")]
# Kernel types (validated categorical set, distinct from the GPU colours).
KERNELS = [("matmul", "Matmul", "#6250d6"), ("attention", "Attention", "#eda100"),
           ("elementwise", "Elementwise", "#e87ba4"), ("norm", "Norm", "#008300")]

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


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}"><rect width="{w}" height="{h}" fill="#ffffff"/>{"".join(body)}</svg>')


def text(x, y, s, size=13, color=INK, weight=400, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'


def line(x1, y1, x2, y2, color=GRID, width=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>'


def measured_terms(g, model):
    """Measured batch-1 CUDA-graph time, split by the kernel profile's shares into matmul, attention and elementwise."""
    ms = run(g["sweep"], model, "graph", 1)["median_ms"]
    r = next(r for r in g["profile"]["configs"][model]["runs"] if r["batch"] == 1)
    sh = r["share_by_category_pct"]
    mm = sh.get("matmul", 0) + sh.get("conv", 0)          # patch embedding is an implicit GEMM
    el = sh.get("elementwise", 0) + sh.get("norm", 0)     # LayerNorm counted with the elementwise work
    return tuple(ms * v / 100 for v in (mm, sh.get("attention", 0), el))


def fig_vbars(groups, legend, ylabel, tick):
    """Compact grouped bar chart with bars going up. groups: [(group label, [(bar label, [(value, colour)], top label)])],
    each bar's segments stacked from the bottom. legend: [(label, colour)]."""
    bw, bgap, ggap, left, top, ph, right = 40, 12, 36, 56, 64, 200, 16
    widths = [len(bars) * (bw + bgap) - bgap for _, bars in groups]
    w = max(left + sum(widths) + ggap * (len(groups) - 1) + right, left + sum(46 + 8 * len(lab) for lab, _ in legend))
    h = top + ph + 56
    longest = max(sum(v for v, _ in segs) for _, bars in groups for _, segs, _ in bars)
    ymax = int(-(-longest * 1.12 // tick) * tick)
    ys = lambda v: top + ph - v / ymax * ph
    b, lx = [], left
    for lab, color in legend:
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, 13)]
        lx += 20 + 8 * len(lab) + 26
    for v in range(0, ymax + 1, tick):
        b += [line(left, ys(v), w - right, ys(v)), text(left - 8, ys(v) + 4, str(v), 12, MUTED, anchor="end")]
    b.append(f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" font-size="12" fill="{MUTED}" text-anchor="middle">{ylabel}</text>')
    content = sum(widths) + ggap * (len(groups) - 1)
    inner = sum(len(bars) - 1 for _, bars in groups)
    if inner and content < w - left - right - 16:       # spare width (wide legend): spread the bars, up to 36 px apart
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
            b.append(text(x + bw / 2, y - 6, tlabel, 11.5, INK, 600, "middle"))
            b.append(text(x + bw / 2, top + ph + 16, blabel, 11, MUTED, anchor="middle"))
            x += bw + bgap
        b.append(text(x - bgap - gw / 2, top + ph + 36, glabel, 12.5, INK, 700, "middle"))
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
        b += [line(lx, 24, lx + 22, 24, g["color"], 2.5), text(lx + 30, 28.5, g["label"], 13, INK, 600)]
        lx += 120
    pos = {bt: i for i, bt in enumerate(batches)}
    for p, (key, mlabel) in enumerate(MODELS):
        x0 = left + p * (pw + gapx)
        xs = lambda bt: x0 + pos[bt] / (len(batches) - 1) * pw
        ys = lambda v: top + ph - min(v, ymax) / ymax * ph
        b.append(text(x0, top - 18, mlabel, 14, INK, 700))
        for v in range(0, ymax + 1, 40):
            b.append(line(x0, ys(v), x0 + pw, ys(v)))
            if p == 0:
                b.append(text(x0 - 8, ys(v) + 4, str(v), 12, MUTED, anchor="end"))
        for bt in batches:
            b.append(text(xs(bt), top + ph + 18, str(bt), 12, MUTED, anchor="middle"))
        b.append(text(x0 + pw / 2, top + ph + 38, "Batch size", 12, MUTED, anchor="middle"))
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
            b += [f'<circle cx="{x0 + pw + 12}" cy="{y:.1f}" r="3.5" fill="{color}"/>', text(x0 + pw + 19, y + 4, f"{v:.0f}", 12, INK, 600)]
    b.append(f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" font-size="12" fill="{MUTED}" text-anchor="middle">Achieved TFLOPS</text>')
    return svg(w, h, b)


def load_timelines(results, case):
    """[(GPU label, timeline dict)] for every GPU with results/<note>/<gpu>/timeline/timeline-<case>.json."""
    rows = []
    for slug, label, _ in GPUS:
        path = results / slug / "timeline" / f"timeline-{case}.json"
        if path.exists():
            rows.append((label, json.loads(path.read_text())))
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


def one_block(kernels):
    """(start, end) of one block in the middle of the pass: from one attention kernel to the next of the same name."""
    names = [k[5] for k in kernels if k[2] == "attention"]
    name = max(set(names), key=names.count)
    idx = [i for i, k in enumerate(kernels) if k[5] == name]
    m = len(idx) // 2
    return kernels[idx[m - 1]][0], kernels[idx[m]][0]


def fig_timeline(rows):
    """Per GPU: the whole pass as a thin strip and one block enlarged. Each kernel is a bar as long as it ran
    and as tall as its share of peak, coloured by type. Gaps between kernels are idle GPU time."""
    colors = {k: c for k, _, c in KERNELS}
    colors["conv"] = colors["matmul"]
    left, right, w = 150, 90, 900
    pw = w - left - right
    sh, zh, gap = 30, 110, 84
    top = 72
    h = top + len(rows) * (sh + 34 + zh + gap) - gap + 30
    b, lx = [], left
    for kind, lab, color in KERNELS:
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, 13)]
        lx += 130
    b.append(text(w - right + 14, top - 8, "Average", 12, MUTED))
    y = top
    for label, tl in rows:
        ks, peaks = tl["kernels"], tl["peaks"]
        span = ks[-1][0] + ks[-1][1]
        utils = [kernel_util(k, peaks) for k in ks]
        avg = sum((u or 0) * k[1] for u, k in zip(utils, ks)) / span
        b0, b1 = one_block(ks)
        xs = lambda t: left + t / span * pw
        # whole pass
        b.append(text(16, y + 12, label, 14, INK, 700))
        b.append(text(16, y + 30, f"{span / 1e3:.1f} ms, {len(ks)} kernels", 12, MUTED))
        b.append(f'<rect x="{xs(b0):.1f}" y="{y - 4}" width="{xs(b1) - xs(b0):.1f}" height="{sh + 8}" fill="#eef2f6"/>')
        b.append(line(left, y + sh, left + pw, y + sh, MUTED))
        for k, u in zip(ks, utils):
            x0, kw = xs(k[0]), max(xs(k[0] + k[1]) - xs(k[0]), 0.3)
            hh = sh * (u if u is not None else 6) / 100
            b.append(f'<rect x="{x0:.2f}" y="{y}" width="{kw:.2f}" height="{sh}" fill="{colors.get(k[2], MUTED)}" opacity="0.14"/>')
            b.append(f'<rect x="{x0:.2f}" y="{y + sh - hh:.2f}" width="{kw:.2f}" '
                     f'height="{hh:.2f}" fill="{colors.get(k[2], MUTED) if u is not None else GRID}"/>')
        b.append(text(left, y + sh + 14, "0", 11, MUTED, anchor="middle"))
        b.append(text(left + pw, y + sh + 14, f"{span / 1e3:.1f} ms", 11, MUTED, anchor="middle"))
        b.append(text(w - right + 14, y + sh, f"{avg:.0f}%", 15, INK, 700))
        # one block, enlarged
        zy = y + sh + 34
        zs = lambda t: left + (t - b0) / (b1 - b0) * pw
        b += [line(xs(b0), y + sh + 4, left, zy - 4, MUTED, 0.8, "3 3"), line(xs(b1), y + sh + 4, left + pw, zy - 4, MUTED, 0.8, "3 3")]
        for v in (0, 50, 100):
            yy = zy + zh - v / 100 * zh
            b += [line(left, yy, left + pw, yy, GRID), text(left - 8, yy + 4, f"{v}%", 11, MUTED, anchor="end")]
        for k, u in zip(ks, utils):
            if k[0] < b0 or k[0] >= b1:
                continue
            x0, kw = zs(k[0]), max(zs(min(k[0] + k[1], b1)) - zs(k[0]) - 0.4, 0.6)
            hh = zh * (u if u is not None else 6) / 100
            b.append(f'<rect x="{x0:.2f}" y="{zy}" width="{kw:.2f}" height="{zh}" fill="{colors.get(k[2], MUTED)}" opacity="0.14"/>')
            b.append(f'<rect x="{x0:.2f}" y="{zy + zh - hh:.2f}" width="{kw:.2f}" '
                     f'height="{hh:.2f}" fill="{colors.get(k[2], MUTED) if u is not None else GRID}"/>')
        b.append(text(left, zy + zh + 16, "0", 11, MUTED, anchor="middle"))
        b.append(text(left + pw, zy + zh + 16, f"{b1 - b0:.0f} µs, one block", 11, MUTED, anchor="end"))
        y = zy + zh + gap
    return svg(w, h, b)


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
            parts.append(text(16, y + 22, title, 14, INK, 700))
        parts.append(f'<svg x="0" y="{y + strip}" width="{pw}" height="{ph - top}" viewBox="0 {top} {pw} {ph - top}">'
                     f'{s[s.index(">") + 1:s.rindex("</svg>")]}</svg>')
        y += strip + ph - top
        w = max(w, pw)
    return svg(w, y, parts)


def kernel_terms(ms, share):
    """ms split by a kernel profile's shares into matmul (with conv), attention and elementwise (with norms)."""
    sh = [share.get("matmul", 0) + share.get("conv", 0), share.get("attention", 0), share.get("elementwise", 0) + share.get("norm", 0)]
    return [ms * v / sum(sh) for v in sh]


def fig_roofline_bars(panels, ylabel, ymax=None, pw=284, parts=None):
    """Panels side by side: each GPU's roofline time (grey) next to its measured time, stacked by kernel type.
    panels: [(title, [(GPU label, roofline ms, [ms per kernel type])])].
    parts: [(legend label, colour)] of a measured bar's segments, bottom up, the three kernel types by default.
    Linear axes: shared if ymax is given, else one per panel. Shared by the building-block notes."""
    left, top, ph, bw, pair = 52, 72, 240, 34, 4
    parts = parts or [(lab, c) for _, lab, c in KERNELS[:3]]
    pgap = 18 if ymax else 44
    w, h = 948, top + ph + 34                          # one canvas width for every note, so the fonts match on the page
    left += max(0, (w - 8 - left - len(panels) * pw - (len(panels) - 1) * pgap) / 2)
    lx = min(left, (w - 530) / 2) if len(panels) == 1 else left            # legend, centred over a single panel
    halo = lambda t: t.replace("<text ", '<text stroke="#ffffff" stroke-width="5" stroke-linejoin="round" paint-order="stroke" ', 1)
    num = lambda v: f"{v:.0f}" if v >= 99.5 else f"{v:.1f}"
    b = [f'<rect x="{lx}" y="13" width="16" height="14" rx="3" fill="#94a3b8"/>',
         text(lx + 23, 24.5, "Roofline", 13), text(lx + 112, 24.5, "Measured:", 13, MUTED),
         f'<text transform="translate({left - 38} {top + ph / 2}) rotate(-90)" font-size="12" fill="{MUTED}" text-anchor="middle">{ylabel}</text>']
    lx += 186
    for lab, color in parts:
        b += [f'<rect x="{lx}" y="13" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 24.5, lab, 13)]
        lx += 44 + 7.5 * len(lab)
    for i, (title, bars) in enumerate(panels):
        x0 = left + i * (pw + pgap)
        longest = max(max(roof, sum(terms)) for _, roof, terms in bars)
        pmax = ymax or longest * 1.12
        tick = next(t for t in (1, 2, 4, 5, 10, 20, 50, 100, 200) if pmax / t <= 6)
        ys = lambda v: top + ph - v / pmax * ph
        b.append(text(x0 + pw / 2, 58, title, 14, INK, 700, "middle"))
        for v in range(0, int(pmax) + 1, tick):
            b.append(line(x0, ys(v), x0 + pw, ys(v)))
            if i == 0 or not ymax:
                b.append(text(x0 - 8, ys(v) + 4, str(v), 12, MUTED, anchor="end"))
        slot = pw / len(bars)
        for j, (glabel, roof, terms) in enumerate(bars):
            ms = sum(terms)
            x = x0 + j * slot + (slot - 2 * bw - pair) / 2
            b += [f'<rect x="{x:.1f}" y="{ys(roof):.1f}" width="{bw}" height="{top + ph - ys(roof):.1f}" rx="3" fill="#94a3b8"/>',
                  halo(text(x + bw / 2, ys(roof) - 6, num(roof), 12, MUTED, 600, "middle"))]
            x += bw + pair
            y = top + ph
            for v, (_, color) in zip(terms, parts):
                hh = v / pmax * ph
                if not v:
                    continue
                b.append(f'<rect x="{x:.1f}" y="{y - hh:.1f}" width="{bw}" height="{max(hh - 1, 0.5):.1f}" rx="2" fill="{color}"/>')
                y -= hh
            b += [halo(text(x + bw / 2, y - 6, num(ms), 12.5, INK, 700, "middle")),
                  text(x - pair / 2, top + ph + 20, glabel, 12.5, INK, 600, "middle")]
    return svg(w, h, b)


def fig_ideal(data):
    """Roofline and measured (CUDA-graph) time per image at batch 1, one panel per encoder on a shared axis."""
    return fig_roofline_bars([(label, [(g["label"], floor_ms(flops, nbytes, g["sweep"]["peaks"]), measured_terms(g, key)) for g in data.values()])
                              for key, label, flops, nbytes in WORKLOADS], "Time per image (ms)", ymax=16.5)


def attention_block(kernels):
    """Zoom window for charts.fig_timeline: one block in the middle of the pass, from one fused attention kernel to
    the next of the same name."""
    names = [k[5] for k in kernels if ATTENTION.search(k[5])]
    name = max(set(names), key=names.count)
    idx = [i for i, k in enumerate(kernels) if k[5] == name]
    m = len(idx) // 2
    return kernels[idx[m - 1]][0], kernels[idx[m]][0], "one block"


def kernel_type(name):
    """'attention' for fused attention kernels, else 'matmul', or 'elementwise' for op_class's vector kernels."""
    if classify(name) == "vector":
        return "elementwise"
    return "attention" if any(k in name for k in ("flash_fwd", "fmha", "efficient_attention")) else "matmul"


def timeline_rows(results, case):
    """[(GPU label, timeline, op class per kernel, None)] for charts.fig_timeline."""
    return [(label, tl, [kernel_type(k[5]) for k in tl["kernels"]], None) for label, tl in load_timelines(results, case)]


def op_split(tl):
    """Matmul, attention, elementwise and idle ms for one CUDA-graph pass. Idle is the unprofiled step time minus kernel time."""
    s = split_step(tl["kernels"], tl["checks"]["timed_graph_median_ms"])
    t = {k: 0.0 for k, _, _ in KERNEL_TYPES}
    for k in tl["kernels"]:
        t[kernel_type(k[5])] += k[1]
    scale = s["busy_ms"] / sum(t.values())
    return {k: s["idle"] if k == "idle" else v * scale for k, v in t.items()}


def fig_op_split(results, case):
    return charts.fig_stacked([(label, op_split(tl)) for label, tl in load_timelines(results, case)], KERNEL_TYPES, "Time per pass (ms)")


def main():
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    figs = (("tflops-vs-batch.svg", fig_tflops_vs_batch(data)),
            ("ideal-vs-measured.svg", fig_ideal(data)), ("kernel-time-mix.svg", fig_op_split(RESULTS, "siglip224-b1")),
            ("timeline.svg", charts.fig_timeline(timeline_rows(RESULTS, "siglip224-b1"), KERNEL_TYPES[:3], attention_block)))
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
    return charts.fig_util_panels(panels, [("matmul", "Matmul"), ("vector", "Elementwise"), ("step", "Whole pass")]) if panels else None


def write_util():
    body = fig_util()
    if body:
        (OUT / "utilization.svg").write_text(body)
        print("wrote", OUT / "utilization.svg")


if __name__ == "__main__":
    main()
    write_util()
