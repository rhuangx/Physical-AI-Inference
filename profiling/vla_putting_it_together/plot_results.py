"""Draw the figures of the VLA section's Putting It Together page.

Timings and timelines come from the VLA notes' results. No new measurements. The LIBERO success rates are published ones, averages over the four suites:
    Octo, OpenVLA, OpenVLA-OFT, π0  OpenVLA-OFT paper (arXiv 2502.19645), Table I, OFT and π0 with a wrist camera and state
    π0.5                            openpi, examples/libero/README.md
    GR00T N1.7                      Isaac-GR00T, examples/LIBERO/README.md (97.65, 97.5, 98.45 and 94.35%)
Writes SVGs to docs/assets/vla-putting-it-together/ and prints the numbers the page uses.

Usage (from the repo root):  python profiling/vla_putting_it_together/plot_results.py
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "assets" / "vla-putting-it-together"
_spec = importlib.util.spec_from_file_location("ov_plot", ROOT / "profiling" / "openvla" / "plot_results.py")
ov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ov)
ve, vb = ov.ve, ov.vb
svg, text, line, legend, INK, MUTED, EDGE = ve.svg, ve.text, ve.line, ve.charts.legend, ve.INK, ve.MUTED, "#94a3b8"
from plot_style import HEADING, LABEL, SMALL  # noqa: E402 (common/ is on the path once the script above is loaded)
VIS, LM, ACT = (c for _, c in vb.PARTS)
COMPUTE, MEMORY = "#6250d6", "#2a9d8f"

# (label, results folder, timeline case, key in the results file, LIBERO %)
MODELS = [("RT-1", "rt-1/torch", "rt1-b1", None, None), ("Octo-Base", "octo", "octo-base-b1", None, 75.1),
          ("OpenVLA", "openvla", "openvla-b1", "openvla", 76.5), ("OpenVLA-OFT", "openvla", "oft-b1", "oft", 97.1),
          ("π0", "pi", "pi0-b1", "pi0", 94.2), ("π0.5", "pi", "pi05-b1", "pi05", 96.85), ("GR00T N1.7", "groot", "groot-b1", "groot", 97.0)]


def step_ms(folder, key, slug):
    data = json.loads((RESULTS / folder / slug / f"{slug}.json").read_text())
    runs = (data["models"][key] if key else data["model"])["runs"]
    return next(r["median_ms"] for r in runs if r["mode"] == "graph" and r.get("schedule", "released") == "released")


def limits(tl):
    """Average share of peak FLOPS and of peak DRAM bandwidth over one step, each kernel capped at 100%."""
    ks, peaks, used = tl["kernels"], tl["peaks"], [0, 0]
    for k in ks:
        if ve.kernel_util(k, peaks) is not None:
            used[0] += min(k[1], 1e6 * k[3] / peaks["flops"])
            used[1] += min(k[1], 1e6 * (k[4] or 0) / peaks["bandwidth"])
    return [100 * u / (ks[-1][0] + ks[-1][1]) for u in used]


def halo(t):
    return t.replace("<text ", '<text stroke="#ffffff" stroke-width="4" stroke-linejoin="round" paint-order="stroke" ', 1)


def fig_steps():
    """What runs in one policy call of each model, one box per pass, and the actions that come out."""
    rows = [("RT-1", "2022", [(VIS, 1), (LM, 11)], 1, "bins"), ("Octo", "2024", [(VIS, 1), (LM, 1), (ACT, 20)], 4, "diffusion"),
            ("OpenVLA", "2024", [(VIS, 1), (LM, 7)], 1, "bins"), ("π0", "2024", [(VIS, 1), (LM, 1), (ACT, 10)], 50, "flow matching"),
            ("OpenVLA-OFT", "2025", [(VIS, 1), (LM, 1), (ACT, 1)], 8, "regression"), ("π0.5", "2025", [(VIS, 1), (LM, 1), (ACT, 10)], 50, "flow matching"),
            ("GR00T N1.7", "2026", [(VIS, 1), (LM, 1), (ACT, 4)], 40, "flow matching")]
    top, rh = 70, 40
    b = legend(vb.PARTS, 150, 24)
    b += [text(150, 58, "Model passes per policy call", SMALL, MUTED), text(640, 58, "Future actions per call", SMALL, MUTED)]
    for i, (name, year, parts, n, how) in enumerate(rows):
        y = top + i * rh
        b += [text(16, y + 17, name, LABEL, INK, 700), text(16, y + 31, year, SMALL, MUTED)]
        x = 150
        for color, count in parts:
            w = 14 if color == ACT else 30
            for _ in range(count):
                b.append(f'<rect x="{x}" y="{y + 6}" width="{w}" height="22" rx="4" fill="{color}"/>')
                x += w + 4
            x += 6
        for k in range(n):
            b.append(f'<circle cx="{645 + 8 * (k % 25)}" cy="{y + (13 if n > 25 else 17) + 9 * (k // 25)}" r="3" fill="{INK}"/>')
        b.append(text(856, y + 21, f"{n}, {how}", LABEL, INK, 600))
    return svg(1000, top + len(rows) * rh + 6, b)


def fig_accuracy():
    """LIBERO success against step time on Thor."""
    slug, _, color = next(g for g in ve.GPUS if g[1] == "Thor")
    left, top, pw, ph = 60, 20, 620, 290
    xmax, y0, y1 = 500, 70, 100
    xs = lambda v: left + v / xmax * pw
    ys = lambda v: top + ph - (v - y0) / (y1 - y0) * ph
    b = [f'<text transform="translate(14 {top + ph / 2}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">LIBERO success (%)</text>',
         text(left + pw / 2, top + ph + 38, "Time per step on Thor (ms)", SMALL, MUTED, anchor="middle")]
    for v in range(70, 101, 10):
        b += [line(left, ys(v), left + pw, ys(v)), text(left - 8, ys(v) + 4, str(v), SMALL, MUTED, anchor="end")]
    for v in range(0, xmax + 1, 100):
        b += [line(xs(v), top, xs(v), top + ph), text(xs(v), top + ph + 18, str(v), SMALL, MUTED, anchor="middle")]
    # label offsets: (dx, dy, anchor)
    place = {"Octo-Base": (11, 4.5, "start"), "OpenVLA": (-11, 4.5, "end"), "OpenVLA-OFT": (6, -11, "start"), "π0": (-11, 4.5, "end"),
             "π0.5": (9, 16, "start"), "GR00T N1.7": (11, 4.5, "start")}
    for name, folder, _, key, libero in MODELS:
        if libero is None:
            continue
        x, y = xs(step_ms(folder, key, slug)), ys(libero)
        dx, dy, anchor = place[name]
        b += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>',
              halo(text(x + dx, y + dy, name, LABEL, INK, 600, anchor))]
    return svg(left + pw + 20, top + ph + 48, b)


def fig_openvla():
    """OpenVLA's LIBERO success as its action output changes, from the OpenVLA-OFT paper, one camera throughout."""
    rows = [("One token at a time, 256 bins", 76.5), ("A chunk in one pass, 256 bins", 90.2), ("A chunk in one pass, regression", 95.3),
            ("A chunk by diffusion", 95.4)]
    left, top, pw, rh = 250, 16, 560, 34
    xs = lambda v: left + v / 100 * pw
    b = []
    for v in range(0, 101, 25):
        b += [line(xs(v), top, xs(v), top + rh * len(rows)), text(xs(v), top + rh * len(rows) + 18, str(v), SMALL, MUTED, anchor="middle")]
    for i, (name, v) in enumerate(rows):
        y = top + i * rh
        b += [text(left - 12, y + 21.5, name, LABEL, INK, 600, "end"), f'<rect x="{left}" y="{y + 6}" width="{xs(v) - left:.1f}" height="22" rx="2" fill="{LM}"/>',
              halo(text(xs(v) + 8, y + 21.5, f"{v}%", LABEL, INK, 700))]
    b.append(text(left + pw / 2, top + rh * len(rows) + 38, "LIBERO success (%)", SMALL, MUTED, anchor="middle"))
    return svg(900, top + rh * len(rows) + 48, b)


def fig_hbars(names, panels, keys, xlabel, left):
    """One panel per GPU on one 0 to 100 axis. panels: [(GPU, [[(value, colour)] per name])], the bars of a name side by side."""
    pw, gap, bh, pad = (1000 - left - 2 * 46 - 46) / 3, 46, 17, 12
    top, rh = 76, len(panels[0][1][0]) * bh + pad
    ph = rh * len(names)
    b = legend(keys, left, 24)
    b += [text(left - 10, top + (i + 0.5) * rh + 4.5, n, LABEL, INK, 600, "end") for i, n in enumerate(names)]
    for p, (gpu, rows) in enumerate(panels):
        x0 = left + p * (pw + gap)
        b.append(text(x0, top - 14, gpu, HEADING, INK, 700))
        for v in (0, 50, 100):
            b += [line(x0 + v / 100 * pw, top, x0 + v / 100 * pw, top + ph), text(x0 + v / 100 * pw, top + ph + 18, str(v), SMALL, MUTED, anchor="middle")]
        b.append(text(x0 + pw / 2, top + ph + 38, xlabel, SMALL, MUTED, anchor="middle"))
        for i, bars in enumerate(rows):
            for j, (v, color) in enumerate(bars):
                y = top + i * rh + pad / 2 + j * bh
                b += [f'<rect x="{x0:.1f}" y="{y}" width="{v / 100 * pw:.1f}" height="{bh - 1}" rx="1.5" fill="{color}"/>',
                      halo(text(x0 + v / 100 * pw + 5, y + bh / 2 + 4, f"{v:.0f}%", SMALL, INK, 600))]
    return svg(1000, top + ph + 48, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    use = []
    for slug, gpu, _ in ve.GPUS:
        rows = []
        for name, folder, case, key, libero in MODELS:
            c, m = limits(dict(ve.load_timelines(RESULTS / folder, case))[gpu])
            rows.append([(c, COMPUTE), (m, MEMORY)])
            print(f"{gpu}, {name}: {step_ms(folder, key, slug):.1f} ms, LIBERO {libero}, compute {c:.0f}%, memory {m:.0f}%")
        use.append((gpu, rows))
    for name, chart in (("steps.svg", fig_steps()), ("accuracy-vs-speed.svg", fig_accuracy()), ("openvla-actions.svg", fig_openvla()),
                        ("compute-vs-memory.svg", fig_hbars([m[0] for m in MODELS], use, [("Compute", COMPUTE), ("Memory bandwidth", MEMORY)],
                                                            "Share of peak (%)", 120))):
        (OUT / name).write_text(chart)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
