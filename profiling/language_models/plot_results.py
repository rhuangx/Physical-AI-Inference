"""Draw the section 3 figures of the Language Models note from the benchmark results.

Reads results/language-models/<gpu>/<gpu>.json and <gpu>/profile/profile-summary.json
and writes SVGs to docs/assets/language-models/. Reuses the drawing helpers and GPU
colours of ../vision_encoders/plot_results.py so both notes look the same.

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
PRE, DEC = KERNELS[0][2], KERNELS[1][2]                    # prefill and decode colours, as in 2.4

# Shapes from section 1.1 (same as bench.py, without needing torch).
SHAPES = {
    "gemma2b": dict(vocab=256000, D=2048, F=16384, L=18, Hq=8, Hkv=1, dh=256),
    "llama2_7b": dict(vocab=32000, D=4096, F=11008, L=32, Hq=32, Hkv=32, dh=128),
}
# The two VLA cases: π0 = Gemma prefill at N=800, OpenVLA = Llama prefill at N=280 + 6 decode steps.
CASES = [("π0, Gemma 2B", "gemma2b", 800, 0), ("OpenVLA, Llama 2 7B", "llama2_7b", 280, 6)]
MODEL_LABELS = [("gemma2b", "Gemma 2B"), ("llama2_7b", "Llama 2 7B")]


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


def estimate_ms(sweep, model, kind, n):
    """Estimate from section 2.4: roofline per kernel type (matmul, attention, elementwise), added up."""
    p, bw = sweep["peaks"]["flops"], sweep["peaks"]["bandwidth"]
    c = SHAPES[model]
    D, F, L, q, kv = c["D"], c["F"], c["L"], c["Hq"] * c["dh"], c["Hkv"] * c["dh"]
    blocks = L * (D * (2 * q + 2 * kv) + 3 * D * F)
    if kind == "prefill":                                  # OpenVLA's prefill also reads the head for token 1, π0's does not
        head = D * c["vocab"] if model == "llama2_7b" else 0
        t_mm = max(2 * blocks * n / p, 2 * (blocks + head) / bw)
        t_attn = max(4 * L * n * n * q / p, 2 * L * n * (2 * q + 2 * kv) / bw)
        t_elem = 2 * L * (18 * n * D + 5 * n * F) / bw
    else:
        params = blocks + D * c["vocab"]
        t_mm = max(2 * params / p, 2 * params / bw)
        t_attn = max(4 * L * n * q / p, 2 * 2 * L * n * kv / bw)   # read the KV cache
        t_elem = 2 * L * (18 * D + 5 * F) / bw
    return 1e3 * (t_mm + t_attn + t_elem)


def legend_gpus(b, gpus, x, y, swatch="line"):
    for g in gpus:
        if swatch == "line":
            b += [line(x, y, x + 22, y, g["color"], 2.5), text(x + 30, y + 4.5, g["label"], 13, INK, 600)]
        else:
            b += [f'<rect x="{x}" y="{y - 7}" width="14" height="14" rx="3" fill="{g["color"]}"/>', text(x + 20, y + 4.5, g["label"], 13, INK, 600)]
        x += 120


def fig_per_action(data):
    """Clustered stacked bars: section 2.4 estimate above the measured time per action, split into prefill and decode.
    Same layout as the Vision Encoders note's batch-1 chart."""
    left, right, top, bh, pair, gap, w = 230, 80, 70, 18, 4, 14, 900
    pw = w - left - right
    xmax, tick = 450, 50
    xs = lambda v: left + v / xmax * pw
    h = top + len(CASES) * (len(data) * (2 * bh + pair + gap) + 24) + 40
    b, lx = [], left
    for lab, color in (("Prefill", PRE), ("Decode (6 steps)", DEC)):
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, 13)]
        lx += 170
    y0, y1 = top - 8, h - 40
    for v in range(0, xmax + 1, tick):
        b += [line(xs(v), y0, xs(v), y1), text(xs(v), y1 + 18, str(v), 12, MUTED, anchor="middle")]
    b.append(text(left + pw / 2, y1 + 36, "Language model time per action (ms)", 13, MUTED, anchor="middle"))
    y = top
    for title, model, n, steps in CASES:
        b.append(text(16, y + 4, title, 13, INK, 700))
        y += 14
        for g in data.values():
            sw = g["sweep"]
            est = (estimate_ms(sw, model, "prefill", n), steps * estimate_ms(sw, model, "decode", n))
            meas = (measured(sw, model, "prefill", n), steps * measured(sw, model, "decode", n) if steps else 0)
            b.append(text(left - 96, y + bh + pair / 2 + 4.5, g["label"], 13, INK, 600, "end"))
            for lab, parts in (("Estimate", est), ("Measured", meas)):
                b.append(text(left - 12, y + bh / 2 + 4, lab, 12, MUTED, anchor="end"))
                x = left
                for color, v in zip((PRE, DEC), parts):
                    if v:
                        seg = xs(v) - left
                        b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1, 0.5):.1f}" height="{bh}" rx="2.5" fill="{color}"/>')
                        x += seg
                b.append(text(x + 8, y + bh / 2 + 4, f"{sum(parts):.0f} ms", 12, INK, 600))
                y += bh + pair
            y += gap - pair
        y += 10
    return svg(w, h, b)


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


def fig_kernel_mix(data):
    """100% stacked bars: GPU time by kernel type for the three VLA passes."""
    groups = [("π0 prefill, N = 800", "gemma2b", "prefill"), ("OpenVLA prefill, N = 280", "llama2_7b", "prefill"),
              ("OpenVLA decode, per token", "llama2_7b", "decode")]
    left, right, top, bh, gap, w = 200, 110, 70, 26, 10, 900
    pw = w - left - right
    h = top + len(groups) * (len(data) * (bh + gap) + 24) + 10
    b, lx = [], left
    for _, lab, color in KERNELS:
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, 13)]
        lx += 130
    b.append(text(w - right + 12, top - 12, "GPU busy", 12, MUTED))
    y = top
    for title, model, kind in groups:
        b.append(text(16, y + 4, title, 13, INK, 700))
        y += 14
        for g in data.values():
            r = next(r for r in g["profile"]["models"][model]["profile"] if r["kind"] == kind)
            share = dict(r["share_by_category_pct"])
            # Profiles taken before the classifier fix filed dtype casts (converting_copy) as conv.
            # These models have no convolutions, so all of it is elementwise.
            share["elementwise"] = share.get("elementwise", 0) + share.pop("conv", 0)
            b.append(text(left - 12, y + bh / 2 + 4.5, g["label"], 13, MUTED, anchor="end"))
            x = left
            for key, _, color in KERNELS:
                seg = share.get(key, 0) / 100 * pw
                b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
                if seg > 30:
                    b.append(text(x + (seg - 2) / 2, y + bh / 2 + 4.5, f"{share[key]:.0f}%", 12, "#ffffff" if key == "matmul" else INK, 600, "middle"))
                x += seg
            b.append(text(w - right + 12, y + bh / 2 + 4.5, f'{r["gpu_busy_ms"]:.1f} ms', 13, INK))
            y += bh + gap
        y += 14
    return svg(w, h, b)


def main():
    data = load()
    for name, fn in (("per-action.svg", fig_per_action), ("prefill-tflops.svg", fig_prefill),
                     ("decode-bandwidth.svg", fig_decode), ("lm-kernel-mix.svg", fig_kernel_mix)):
        (OUT / name).write_text(fn(data))
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
