"""Draw the section 3 figures of the Language Models note from the benchmark results.

Reads results/language-models/<gpu>/<gpu>.json and <gpu>/timeline/ and writes SVGs to
docs/assets/language-models/. Reuses the drawing helpers and GPU colours of
../vision_encoders/plot_results.py and the shared charts in ../common so all notes look the same.

Usage (from the repo root):  python profiling/language_models/plot_results.py
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "language-models"
OUT = ROOT / "docs" / "assets" / "language-models"
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
svg, text, line = ve.svg, ve.text, ve.line
INK, MUTED, GRID = ve.INK, ve.MUTED, ve.GRID
KERNELS = ve.KERNELS[:3]                                   # matmul, attention, elementwise

charts, KERNEL_TYPES = ve.charts, ve.KERNEL_TYPES

# The two VLA cases: π0 = Gemma prefill at N=800, OpenVLA = Llama prefill at N=280 + 6 decode steps.
CASES = [("π0, Gemma 2B", "gemma2b", 800, 0), ("OpenVLA, Llama 2 7B", "llama2_7b", 280, 6)]
MODEL_LABELS = [("gemma2b", "Gemma 2B"), ("llama2_7b", "Llama 2 7B")]
# Section 2: FLOPs and weight bytes per prefill and per decode step (decode reads the weights, the KV cache is ~1%).
COST = {"gemma2b": {"prefill": (3.27e12, 3.96e9)}, "llama2_7b": {"prefill": (3.67e12, 13.2e9), "decode": (13.2e9, 13.2e9)}}


def load():
    data = {}
    for slug, label, color in ve.GPUS:
        sweep = RESULTS / slug / f"{slug}.json"
        if not sweep.exists():
            continue
        prof = RESULTS / slug / "profile" / "profile-summary.json"
        data[slug] = {"label": label, "color": color, "sweep": json.loads(sweep.read_text()),
                      "profile": json.loads(prof.read_text()) if prof.exists() else None}
    return data


def measured(sweep, model, kind, n):
    return next(r["median_ms"] for r in sweep["models"][model][kind] if r["mode"] == "graph" and r["n"] == n)


def legend_gpus(b, gpus, x, y, swatch="line"):
    for g in gpus:
        if swatch == "line":
            b += [line(x, y, x + 22, y, g["color"], 2.5), text(x + 30, y + 4.5, g["label"], 13, INK, 600)]
        else:
            b += [f'<rect x="{x}" y="{y - 7}" width="14" height="14" rx="3" fill="{g["color"]}"/>', text(x + 20, y + 4.5, g["label"], 13, INK, 600)]
        x += 120


def small_multiples(data, xs_values, value, ymax, yticks, yfmt, ylabel, xlabel, end_fmt):
    """One panel per model, one line per GPU, x at evenly spaced positions."""
    gpus = list(data.values())
    pw, ph, gapx, left, top = 340, 210, 90, 64, 70
    w = left + 2 * pw + gapx + 60
    h = top + ph + 60
    b = []
    legend_gpus(b, gpus, left, 24)
    for p, (model, mlabel) in enumerate(MODEL_LABELS):
        x0 = left + p * (pw + gapx)
        xs = lambda i: x0 + i / (len(xs_values) - 1) * pw
        ys = lambda v: top + ph - min(v, ymax) / ymax * ph
        b.append(text(x0, top - 18, mlabel, 14, INK, 700))
        for v in yticks:
            b += [line(x0, ys(v), x0 + pw, ys(v)), text(x0 - 8, ys(v) + 4, yfmt(v), 12, MUTED, anchor="end")]
        for i, xv in enumerate(xs_values):
            b.append(text(xs(i), top + ph + 18, str(xv), 12, MUTED, anchor="middle"))
        b.append(text(x0 + pw / 2, top + ph + 38, xlabel, 12, MUTED, anchor="middle"))
        ends = []
        for g in gpus:
            vals = [value(g["sweep"], model, xv) for xv in xs_values]
            pts = [(xs(i), ys(v)) for i, v in enumerate(vals)]
            b.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                     f'stroke="{g["color"]}" stroke-width="2" stroke-linejoin="round"/>')
            b += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{g["color"]}" stroke="#ffffff" stroke-width="1.5"/>' for x, y in pts]
            ends.append([pts[-1][1], vals[-1], g["color"]])
        ends.sort()                       # push end labels apart so they never overlap
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
        for y, v, color in ends:
            b += [f'<circle cx="{x0 + pw + 12}" cy="{y:.1f}" r="3.5" fill="{color}"/>', text(x0 + pw + 19, y + 4, end_fmt(v), 12, INK, 600)]
    b.append(f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" font-size="12" fill="{MUTED}" text-anchor="middle">{ylabel}</text>')
    return svg(w, h, b)


def prefill_tflops(sweep, model, n):
    r = next(r for r in sweep["models"][model]["prefill"] if r["mode"] == "graph" and r["n"] == n)
    return r["flops"] / r["median_ms"] / 1e9


def decode_bw_pct(sweep, model, n):
    r = next(r for r in sweep["models"][model]["decode"] if r["mode"] == "graph" and r["n"] == n)
    return 100 * r["bytes"] / (r["median_ms"] / 1e3) / sweep["peaks"]["bandwidth"]


def fig_prefill(data):
    return small_multiples(data, [64, 128, 256, 280, 512, 800, 1024, 2048], prefill_tflops, 200,
                           [0, 50, 100, 150, 200], str, "Achieved TFLOPS", "Prompt length N", lambda v: f"{v:.0f}")


def fig_decode(data):
    return small_multiples(data, [64, 280, 800, 2048], decode_bw_pct, 100,
                           [0, 25, 50, 75, 100], lambda v: f"{v}%", "Share of peak bandwidth",
                           "Tokens in the KV cache", lambda v: f"{v:.0f}%")


def per_action(sweep, model, n, steps, mode):
    """Measured language model time per action: one prefill plus `steps` decode steps at n tokens."""
    pre = next(r["median_ms"] for r in sweep["models"][model]["prefill"] if r["mode"] == mode and r["n"] == n)
    dec = next(r["median_ms"] for r in sweep["models"][model]["decode"] if r["mode"] == mode and r["n"] == n) if steps else 0
    return pre + steps * dec


def floor_per_action(model, steps, peaks):
    f = ve.floor_ms(*COST[model]["prefill"], peaks)
    return f + steps * ve.floor_ms(*COST[model]["decode"], peaks) if steps else f


def fig_ideal(data):
    """Roofline and measured (CUDA-graph) time of each VLA's language model passes in one action, split by kernel type."""
    panels = []
    for title, model, kind, n, times in (("π0: prefill, 800 tokens", "gemma2b", "prefill", 800, 1),
                                         ("OpenVLA: prefill, 280 tokens", "llama2_7b", "prefill", 280, 1),
                                         ("OpenVLA: 6 decode steps", "llama2_7b", "decode", 280, 6)):
        bars = []
        for g in data.values():
            prof = next(r for r in g["profile"]["models"][model]["profile"] if r["kind"] == kind and r["n"] == n)
            bars.append((g["label"], times * ve.floor_ms(*COST[model][kind], g["sweep"]["peaks"]),
                         ve.kernel_terms(times * measured(g["sweep"], model, kind, n), prof["share_by_category_pct"])))
            print(title, g["label"], round(bars[-1][1], 1), [round(t, 1) for t in bars[-1][2]], round(sum(bars[-1][2]), 1), f"{sum(bars[-1][2]) / bars[-1][1]:.2f}x")
        panels.append((title, bars))
    return ve.fig_roofline_bars(panels, "Time per action (ms)", pw=264)


TIMELINES = [("π0 prefill", "gemma2b-prefill-800"), ("OpenVLA decode", "llama2_7b-decode-280")]


def fig_op_split():
    """Matmul, attention, elementwise and idle ms for π0's prefill and one OpenVLA decode step, per GPU."""
    rows = [(f"{label} {kind.split()[-1]}", ve.op_split(tl)) for kind, case in TIMELINES for label, tl in ve.load_timelines(RESULTS, case)]
    return charts.fig_stacked(rows, KERNEL_TYPES, "Time per pass (ms)")


def main():
    data = load()
    figs = (("prefill-tflops.svg", fig_prefill(data)),
            ("decode-bandwidth.svg", fig_decode(data)), ("ideal-vs-measured.svg", fig_ideal(data)),
            ("lm-kernel-mix.svg", fig_op_split()))
    for name, body in figs:
        (OUT / name).write_text(body)
        print("wrote", OUT / name)
    for name, case in (("timeline-prefill.svg", "gemma2b-prefill-800"), ("timeline-decode.svg", "llama2_7b-decode-280")):
        (OUT / name).write_text(charts.fig_timeline(ve.timeline_rows(RESULTS, case), KERNEL_TYPES[:3], ve.attention_block))
        print("wrote", OUT / name)
    for title, model, n, steps in CASES:
        for g in data.values():
            f = floor_per_action(model, steps, g["sweep"]["peaks"])
            best = per_action(g["sweep"], model, n, steps, "graph")
            print(f"{title}, {g['label']}: roofline {f:.1f} ms, measured {best:.1f} ms ({best / f:.2f}x)")
    for kind, case in TIMELINES:
        for label, tl in ve.load_timelines(RESULTS, case):
            print(kind, label, {k: round(v, 3) for k, v in ve.op_split(tl).items()})



def write_util():
    """Per-op-class utilization from Nsight Compute (section 2's FLOPs), drawn once run.sh ncu has run."""
    import ncu
    import plot_style
    for case, flops in (("gemma2b-prefill-800", 3.27e12), ("llama2_7b-prefill-280", 3.67e12), ("llama2_7b-decode-280", 13.2e9)):
        panels = ncu.panels(RESULTS, case, flops, plot_style.GPUS)
        if panels:
            body = charts.fig_util_panels(panels, [("matmul", "Matmul"), ("vector", "Elementwise"), ("step", "Whole pass")])
            (OUT / f"utilization-{case}.svg").write_text(body)
            print("wrote", OUT / f"utilization-{case}.svg")


if __name__ == "__main__":
    main()
    write_util()
