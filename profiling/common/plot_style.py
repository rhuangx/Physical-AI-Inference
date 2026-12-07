"""One look for every post's charts: fonts, SVG helpers and one fixed colour per op class, model block and GPU.

Op classes (profiling/common/op_class.py) and model blocks get separate palettes, since a VLA chart can show both,
and neither reuses a GPU colour.
"""

INK, MUTED, GRID = "#0f172a", "#64748b", "#e2e8f0"
FONT = "Inter, -apple-system, system-ui, Segoe UI, Roboto, Helvetica, Arial, sans-serif"

OP_CLASSES = [("matmul", "Matmul", "#6250d6"), ("vector", "Elementwise", "#e87ba4"), ("idle", "No kernel running", "#cbd5e1")]
# The building-block notes split fused attention from the other matmuls.
KERNEL_TYPES = [("matmul", "Matmul", "#6250d6"), ("attention", "Attention", "#eda100"), ("elementwise", "Elementwise", "#e87ba4"),
                ("idle", "No kernel running", "#cbd5e1")]
OP_COLOR = {k: c for k, _, c in OP_CLASSES + KERNEL_TYPES}

# Named the way the building-block posts name them. Every VLA post shows all five, even when a block is empty.
BLOCKS = [("vision_encoder", "Vision encoder", "#0e7490"),
          ("language_model", "Language model", "#eda100"),
          ("diffusion", "Diffusion / flow matching", "#c2410c"),
          ("other", "Other", "#94a3b8"),
          ("idle", "No kernel running", "#cbd5e1")]
BLOCK_COLOR = {k: c for k, _, c in BLOCKS}
BLOCK_LABEL = {k: lab for k, lab, _ in BLOCKS}

GPUS = [("nvidia-a100-sxm4-80gb", "A100", "#2a78d6"),
        ("nvidia-geforce-rtx-4090", "RTX 4090", "#eb6834"),
        ("nvidia-thor", "Thor", "#1baf7a")]

# Utilization metrics: % of peak FLOP/s, % of peak DRAM bandwidth, SM busy.
METRICS = [("flops_pct", "% of peak FLOP/s", "#6250d6"), ("dram_pct", "% of peak DRAM bandwidth", "#2a9d8f"),
           ("sm_busy_pct", "SM busy", "#94a3b8")]


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}"><rect width="{w}" height="{h}" fill="#ffffff"/>{"".join(body)}</svg>')


def text(x, y, s, size=13, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{s}</text>')


def line(x1, y1, x2, y2, color=GRID, width=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>'


def legend(items, x, y, step=None):
    """[(label, colour)] as swatches in one row. Returns the SVG parts."""
    b = []
    for lab, color in items:
        stroke = ' stroke="#94a3b8"' if color in ("#ffffff", "#cbd5e1") else ""
        b += [f'<rect x="{x}" y="{y - 11}" width="14" height="14" rx="3" fill="{color}"{stroke}/>', text(x + 20, y + 0.5, lab, 13)]
        x += step or 20 + 7.5 * len(lab) + 26
    return b
