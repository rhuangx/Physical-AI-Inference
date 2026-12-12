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

# (label, results folder, timeline case, key in the results file, LIBERO %)
MODELS = [("RT-1", "rt-1/torch", "rt1-b1", None, None), ("Octo-Base", "octo", "octo-base-b1", None, 75.1),
          ("OpenVLA", "openvla", "openvla-b1", "openvla", 76.5), ("OpenVLA-OFT", "openvla", "oft-b1", "oft", 97.1),
          ("π0", "pi", "pi0-b1", "pi0", 94.2), ("π0.5", "pi", "pi05-b1", "pi05", 96.85), ("GR00T N1.7", "groot", "groot-b1", "groot", 97.0)]


def step_ms(folder, key, slug):
    data = json.loads((RESULTS / folder / slug / f"{slug}.json").read_text())
    runs = (data["models"][key] if key else data["model"])["runs"]
    return next(r["median_ms"] for r in runs if r["mode"] == "graph" and r.get("schedule", "released") == "released")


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


ACTIONS = {"RT-1": 1, "Octo-Base": 4, "OpenVLA": 1, "OpenVLA-OFT": 8, "π0": 50, "π0.5": 50, "GR00T N1.7": 40}   # actions per step
FIND = {"rt-1/torch": vb.rt1, "octo": vb.octo}            # notes whose blocks are found by kernel name, the rest recorded


def fig_thor_split():
    """Two panels on the same rows, one per model on Thor: left, the step's time as a horizontal bar split into vision
    encoder, language model and action, on a linear axis. Right, the time per action, the step's time over the actions it
    outputs, on a log axis, since it spans more than two orders of magnitude."""
    import math
    slug, gpu, _ = next(g for g in ve.GPUS if g[1] == "Thor")
    rows = []
    for name, folder, case, key, _ in MODELS:
        ms = step_ms(folder, key, slug)
        tl = dict(ve.load_timelines(RESULTS / folder, case))[gpu]
        terms = vb.scaled(ms, vb.block_ms(tl, FIND.get(folder, vb.recorded), tl["checks"]["timed_graph_median_ms"]))
        rows.append((name, terms, ms / ACTIONS[name]))
        print(f"Thor, {name}: {ms:.1f} ms, vision {terms[0]:.1f}, language model {terms[1]:.1f}, action {terms[2]:.1f}, "
              f"{ACTIONS[name]} actions, {ms / ACTIONS[name]:.2f} ms per action")
    num = lambda v: f"{v:.0f}" if v >= 99.5 else f"{v:.1f}"
    left, top, bh, gap = 140, 92, 26, 12
    lw, mid, rw = 420, 90, 230                                 # left panel, gap with room for the left labels, right panel
    x1 = left + lw + mid
    vmax = max(sum(t) for _, t, _ in rows) * 1.04
    xs = lambda v: left + v / vmax * lw
    lo, hi = 1, 1000
    xr = lambda v: x1 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * rw
    b = legend(vb.PARTS, left, 26)
    b += [text(left, top - 16, "Time per step", HEADING, INK, 700), text(x1, top - 16, "Time per action", HEADING, INK, 700)]
    y = top
    for name, terms, per in rows:
        b.append(text(left - 12, y + bh / 2 + 5, name, LABEL, INK, 700, "end"))
        x = left
        for v, (_, color) in zip(terms, vb.PARTS):
            seg = xs(v) - left
            if seg > 0:
                b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            x += seg
        b.append(text(x + 8, y + bh / 2 + 5, f"{num(sum(terms))} ms", SMALL, INK, 700))
        b.append(f'<rect x="{x1}" y="{y}" width="{xr(per) - x1:.1f}" height="{bh}" rx="3" fill="{EDGE}"/>')
        b.append(text(xr(per) + 8, y + bh / 2 + 5, f"{num(per)} ms", SMALL, INK, 700))
        y += bh + gap
    b += [line(left, y, left + lw, y, MUTED), line(x1, y, x1 + rw, y, MUTED)]
    for v in range(0, int(vmax) + 1, 100):
        b.append(text(xs(v), y + 16, str(v), SMALL, MUTED, anchor="middle"))
    for v in (1, 10, 100, 1000):
        b.append(text(xr(v), y + 16, f"{v:,}", SMALL, MUTED, anchor="middle"))
    b += [text(left + lw / 2, y + 34, "ms per step", SMALL, MUTED, anchor="middle"),
          text(x1 + rw / 2, y + 34, "ms per action, log scale", SMALL, MUTED, anchor="middle")]
    return svg(1000, y + 46, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, chart in (("steps.svg", fig_steps()), ("accuracy-vs-speed.svg", fig_accuracy()), ("openvla-actions.svg", fig_openvla()),
                        ("thor-time-split.svg", fig_thor_split())):
        (OUT / name).write_text(chart)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
