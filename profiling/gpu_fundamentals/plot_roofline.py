"""Draw the Roofline at Batch 1 note's log-log roofline of the RTX 4090 and Thor (dense BF16 peaks).

Writes docs/assets/roofline-batch-1/roofline-gpus.svg. No measurements.

Usage (from the repo root):  python profiling/gpu_fundamentals/plot_roofline.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "common"))
from plot_style import GPUS, GRID, HEADING, INK, LABEL, MUTED, SMALL, WIDTH, line, svg, text  # noqa: E402

OUT = ROOT / "docs" / "assets" / "roofline-batch-1" / "roofline-gpus.svg"
PEAKS = {"RTX 4090": (165.2e12, 1008e9), "Thor": (258e12, 273e9)}      # FLOP/s, bytes/s


def main():
    left, top, pw, ph = 110, 70, 820, 420
    x0, x1, y0, y1 = 0, 4, -1, 3                                          # log10 of FLOP/byte and of TFLOPS
    xs = lambda i: left + (math.log10(i) - x0) / (x1 - x0) * pw
    ys = lambda t: top + ph - (math.log10(t) - y0) / (y1 - y0) * ph
    b = []
    for e in range(x0, x1 + 1):
        b += [line(xs(10 ** e), top, xs(10 ** e), top + ph), text(xs(10 ** e), top + ph + 24, f"{10 ** e:,}", SMALL, MUTED, anchor="middle")]
    for e in range(y0, y1 + 1):
        b += [line(left, ys(10 ** e), left + pw, ys(10 ** e)), text(left - 10, ys(10 ** e) + 4, f"{10 ** e:,g}", SMALL, MUTED, anchor="end")]
    b += [line(left, top, left, top + ph, INK, 1.5), line(left, top + ph, left + pw, top + ph, INK, 1.5),
          text(left + pw / 2, top + ph + 52, "Arithmetic intensity (FLOP/byte)", LABEL, INK, anchor="middle"),
          f'<text transform="translate({left - 62} {top + ph / 2}) rotate(-90)" font-size="{LABEL}" fill="{INK}" text-anchor="middle">Performance (TFLOPS)</text>']
    lx = left
    for slug, label, color in GPUS:
        flops, bw = PEAKS[label]
        ridge, peak = flops / bw, flops / 1e12
        b.append(f'<polyline points="{xs(1):.1f},{ys(bw / 1e12):.1f} {xs(ridge):.1f},{ys(peak):.1f} {xs(10 ** x1):.1f},{ys(peak):.1f}" '
                 f'fill="none" stroke="{color}" stroke-width="3.5" stroke-linejoin="round"/>')
        b.append(f'<circle cx="{xs(ridge):.1f}" cy="{ys(peak):.1f}" r="7" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        dy = 26 if label == "RTX 4090" else -16                          # the 4090's ridge label below its line, Thor's above
        b.append(text(xs(ridge) + 14, ys(peak) + dy, f"{ridge:.0f}", HEADING, INK, 700))
        b += [line(lx, 34, lx + 30, 34, color, 3.5), text(lx + 40, 39, label, LABEL)]
        lx += 60 + 9 * len(label) + 30
    OUT.write_text(svg(WIDTH, top + ph + 72, b))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
