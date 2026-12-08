"""One look for every post's charts: fonts, SVG helpers and one fixed colour per op class, model block and GPU.

The building-block notes split time by op class (common/op_class.py), the VLA notes by model block. The two palettes
are separate, and neither reuses a GPU colour.
"""

INK, MUTED, GRID = "#0f172a", "#64748b", "#e2e8f0"
FONT = "Inter, -apple-system, system-ui, Segoe UI, Roboto, Helvetica, Arial, sans-serif"

# Every figure is drawn WIDTH wide and shown at full page width, so one size looks the same everywhere. Each size has one job:
# a model's name, headings and GPU names, box names and bar values, and notes, axis numbers and captions.
WIDTH = 1000
NAME, HEADING, LABEL, SMALL = 20, 16, 15, 13
STEP_H, LAYER_H = 52, 64                                    # box heights: a normal step, and an attention or MLP block

OP_CLASSES = [("matmul", "Matmul", "#6250d6"), ("vector", "Vector", "#e87ba4"), ("idle", "No kernel running", "#cbd5e1")]
# Model blocks of the VLA notes (common/vla_blocks.py finds them in a timeline).
BLOCKS = [("vision", "Vision encoder", "#0e9aa7"), ("language", "Language model", "#eda100"), ("action", "Action", "#e5484d"),
          ("idle", "No kernel running", "#cbd5e1")]
COLOR = {k: c for k, _, c in OP_CLASSES + BLOCKS}

GPUS = [("nvidia-a100-sxm4-80gb", "A100", "#2a78d6"),
        ("nvidia-geforce-rtx-4090", "RTX 4090", "#eb6834"),
        ("nvidia-thor", "Thor", "#1baf7a")]

# Utilization metrics: % of peak FLOP/s, % of peak DRAM bandwidth, SM busy.
METRICS = [("flops_pct", "% of peak FLOP/s", "#6250d6"), ("dram_pct", "% of peak DRAM bandwidth", "#2a9d8f"),
           ("sm_busy_pct", "SM busy", "#94a3b8")]


def svg(w, h, body):
    """A figure on the shared canvas. A narrower chart is centred on it."""
    body = "".join(body)
    if w != WIDTH:
        body = f'<g transform="translate({(WIDTH - w) / 2:g} 0)">{body}</g>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {h}" width="{WIDTH}" height="{h}" '
            f'font-family="{FONT}"><rect width="{WIDTH}" height="{h}" fill="#ffffff"/>{body}</svg>')


def text(x, y, s, size=13, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{s}</text>')


def line(x1, y1, x2, y2, color=GRID, width=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>'


def years(xs, axis_y, stems):
    """Year marks of a history timeline, 2023 to 2026, xs in months after December 2022. stems: [(x, True if its dashed line goes up)].
    Each year is written next to its tick, below the axis if no dashed line runs through it there, else above."""
    b = []
    for m, year in ((1, "2023"), (13, "2024"), (25, "2025"), (37, "2026")):
        x = xs(m)
        b.append(line(x, axis_y - 6, x, axis_y + 6, INK, 1.5))
        spots = [(x0, up) for up in (False, True) for x0 in (x - 36, x + 5)]
        x0, up = next((s for s in spots if not any(s[0] - 4 < sx < s[0] + 35 and sup == s[1] for sx, sup in stems)), spots[0])
        b.append(text(x0, axis_y - 14 if up else axis_y + 22, year, SMALL, MUTED, 600))
    return b


def legend(items, x, y, step=None):
    """[(label, colour)] as swatches in one row. Returns the SVG parts."""
    b = []
    for lab, color in items:
        stroke = ' stroke="#94a3b8"' if color in ("#ffffff", "#cbd5e1") else ""
        b += [f'<rect x="{x}" y="{y - 11}" width="14" height="14" rx="3" fill="{color}"{stroke}/>', text(x + 20, y + 0.5, lab, 13)]
        x += step or 20 + 7.5 * len(lab) + 26
    return b
