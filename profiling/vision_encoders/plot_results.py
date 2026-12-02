"""Draw the section 3 figures of the Vision Encoders note from the benchmark results.

Reads results/vision-encoders/<gpu>/<gpu>.json and <gpu>/profile/profile-summary.json
and writes SVGs to docs/assets/vision-encoders/. A GPU whose results are missing is
skipped, so Thor appears once its folder exists.

Usage (from the repo root):  python profiling/vision_encoders/plot_results.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "vision-encoders"
OUT = ROOT / "docs" / "assets" / "vision-encoders"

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

# Shapes for the estimate in section 2.4: tokens N, width D, MLP width F, blocks, layer scale.
SHAPES = {
    "siglip224": dict(N=256, D=1152, F=4304, L=27, layer_scale=False),
    "siglip384": dict(N=729, D=1152, F=4304, L=27, layer_scale=False),
    "dinov2_224": dict(N=257, D=1024, F=4096, L=24, layer_scale=True),
}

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


def estimate_terms(sweep, model, batch):
    """Estimate from section 2.4: roofline per kernel type. Returns (matmul, attention, elementwise) in ms."""
    p, bw = sweep["peaks"]["flops"], sweep["peaks"]["bandwidth"]
    cfg, sh = sweep["configs"][model], SHAPES[model]
    n, d, f, layers = sh["N"], sh["D"], sh["F"], sh["L"]
    attn_flops = 4 * n * n * d * layers
    attn_bytes = 2 * 4 * n * d * layers                        # read Q, K, V, write the output
    elem_bytes = 2 * (18 * n * d + 2 * n * f + (4 * n * d if sh["layer_scale"] else 0)) * layers
    t_mm = max(batch * (cfg["gflops_analytic"] * 1e9 - attn_flops) / p, cfg["weight_bytes"] / bw)
    t_attn = max(batch * attn_flops / p, batch * attn_bytes / bw)
    t_elem = batch * elem_bytes / bw
    return 1e3 * t_mm, 1e3 * t_attn, 1e3 * t_elem


def estimate_ms(sweep, model, batch):
    return sum(estimate_terms(sweep, model, batch))


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}"><rect width="{w}" height="{h}" fill="#ffffff"/>{"".join(body)}</svg>')


def text(x, y, s, size=13, color=INK, weight=400, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'


def line(x1, y1, x2, y2, color=GRID, width=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>'


def measured_terms(g, model):
    """Measured batch-1 CUDA-graph time, split by the kernel profile's shares into the estimate's three terms."""
    ms = run(g["sweep"], model, "graph", 1)["median_ms"]
    r = next(r for r in g["profile"]["configs"][model]["runs"] if r["batch"] == 1)
    sh = r["share_by_category_pct"]
    mm = sh.get("matmul", 0) + sh.get("conv", 0)          # patch embedding is an implicit GEMM
    el = sh.get("elementwise", 0) + sh.get("norm", 0)     # the estimate counts LayerNorm as elementwise
    return tuple(ms * v / 100 for v in (mm, sh.get("attention", 0), el))


def fig_batch1(data):
    """Clustered stacked bars: section 2.4 estimate above the measured time, per encoder and GPU, at batch 1."""
    terms = KERNELS[:3]
    left, right, top, bh, pair, gap, w = 230, 80, 70, 18, 4, 14, 900
    pw = w - left - right
    longest = max(run(g["sweep"], k, "graph", 1)["median_ms"] for g in data.values() for k, _ in MODELS)
    tick = 2
    xmax = int(-(-longest * 1.1 // tick) * tick)
    xs = lambda v: left + v / xmax * pw
    h = top + len(MODELS) * (len(data) * (2 * bh + pair + gap) + 24) + 40
    b, lx = [], left
    for _, lab, color in terms:
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, 13)]
        lx += 130
    y0, y1 = top - 8, h - 40
    for v in range(0, xmax + 1, tick):
        b += [line(xs(v), y0, xs(v), y1), text(xs(v), y1 + 18, str(v), 12, MUTED, anchor="middle")]
    b.append(text(left + pw / 2, y1 + 36, "Encoder time per image at batch 1 (ms)", 13, MUTED, anchor="middle"))
    y = top
    for key, mlabel in MODELS:
        b.append(text(16, y + 4, mlabel, 13, INK, 700))
        y += 14
        for g in data.values():
            b.append(text(left - 96, y + bh + pair / 2 + 4.5, g["label"], 13, INK, 600, "end"))
            for lab, parts in (("Estimate", estimate_terms(g["sweep"], key, 1)), ("Measured", measured_terms(g, key))):
                b.append(text(left - 12, y + bh / 2 + 4, lab, 12, MUTED, anchor="end"))
                x = left
                for (_, _, color), v in zip(terms, parts):
                    seg = xs(v) - left
                    b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1, 0.5):.1f}" height="{bh}" rx="2.5" fill="{color}"/>')
                    x += seg
                b.append(text(x + 8, y + bh / 2 + 4, f"{sum(parts):.1f} ms", 12, INK, 600))
                y += bh + pair
            y += gap - pair
        y += 10
    return svg(w, h, b)


def fig_estimate_share(data):
    """Small multiples: the section 2.4 estimate as a share of measured time vs batch size."""
    gpus = list(data.values())
    batches = [1, 2, 3, 4, 8, 16, 32, 64]
    pw, ph, gapx, left, top, ymax = 236, 210, 64, 56, 70, 110
    w = left + 3 * pw + 2 * gapx + 56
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
        ys = lambda pct: top + ph - min(pct, ymax) / ymax * ph
        b.append(text(x0, top - 18, mlabel, 14, INK, 700))
        for pct in (0, 25, 50, 75, 100):
            b.append(line(x0, ys(pct), x0 + pw, ys(pct), "#cbd5e1" if pct == 100 else GRID))
            if p == 0:
                b.append(text(x0 - 8, ys(pct) + 4, f"{pct}%", 12, MUTED, anchor="end"))
        for bt in batches:
            b.append(text(xs(bt), top + ph + 18, str(bt), 12, MUTED, anchor="middle"))
        b.append(text(x0 + pw / 2, top + ph + 38, "Batch size", 12, MUTED, anchor="middle"))
        ends = []
        for g in gpus:
            runs = [(bt, r) for bt in batches if (r := run(g["sweep"], key, "graph", bt))]
            if not runs:
                continue
            pts = [(xs(bt), ys(100 * estimate_ms(g["sweep"], key, bt) / r["median_ms"])) for bt, r in runs]
            b.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" '
                     f'stroke="{g["color"]}" stroke-width="2" stroke-linejoin="round"/>')
            b += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{g["color"]}" stroke="#ffffff" stroke-width="1.5"/>' for x, y in pts]
            bt, r = runs[-1]
            ends.append([pts[-1][1], 100 * estimate_ms(g["sweep"], key, bt) / r["median_ms"], g["color"]])
        ends.sort()                       # top to bottom, then push apart so labels never overlap
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
        for y, v, color in ends:
            b += [f'<circle cx="{x0 + pw + 12}" cy="{y:.1f}" r="3.5" fill="{color}"/>', text(x0 + pw + 19, y + 4, f"{v:.0f}%", 12, INK, 600)]
    b.append(f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" font-size="12" fill="{MUTED}" text-anchor="middle">Estimate ÷ measured time</text>')
    return svg(w, h, b)


def fig_kernel_mix(data):
    """100% stacked bars: GPU time by kernel type, SigLIP 224 at batch 1 (the robot case)."""
    rows = []
    for g in data.values():
        prof = g["profile"]
        if not prof:
            continue
        for r in prof["configs"]["siglip224"]["runs"]:
            if r["batch"] != 1:
                continue
            share = dict(r["share_by_category_pct"])
            share["matmul"] = share.get("matmul", 0) + share.pop("conv", 0)  # patch embedding is an implicit GEMM
            rows.append((g["label"], share, r["gpu_busy_ms"]))
    left, right, top, bar_h, gap = 170, 120, 70, 30, 16
    w = 900
    plot_w = w - left - right
    h = top + len(rows) * (bar_h + gap) + 20
    b = []
    lx = left
    for _, lab, color in KERNELS:
        b += [f'<rect x="{lx}" y="20" width="14" height="14" rx="3" fill="{color}"/>', text(lx + 20, 31.5, lab, 13, INK)]
        lx += 130
    b.append(text(w - right + 12, top - 12, "GPU busy", 12, MUTED))
    y = top
    for label, share, busy in rows:
        b.append(text(left - 14, y + bar_h / 2 + 4.5, label, 13, INK, anchor="end"))
        x = left
        for key, _, color in KERNELS:
            seg = share.get(key, 0) / 100 * plot_w
            if seg <= 0:
                continue
            b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 2, 0.5):.1f}" height="{bar_h}" rx="3" fill="{color}"/>')
            if seg > 30:
                b.append(text(x + (seg - 2) / 2, y + bar_h / 2 + 4.5, f"{share[key]:.0f}%", 12, "#ffffff" if key in ("matmul", "norm") else INK, 600, "middle"))
            x += seg
        b.append(text(w - right + 12, y + bar_h / 2 + 4.5, f"{busy:.1f} ms", 13, INK))
        y += bar_h + gap
    return svg(w, h, b)


def main():
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("batch1-latency.svg", fig_batch1),
                     ("estimate-share-vs-batch.svg", fig_estimate_share), ("kernel-time-mix.svg", fig_kernel_mix)):
        (OUT / name).write_text(fn(data))
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
