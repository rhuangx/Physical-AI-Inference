"""Draw the figures of the Putting It Together page from the three notes' results.

Reads results/vision-encoders/, results/language-models/ and results/diffusion-flow-matching/ (sweeps and
timelines) and writes SVGs to docs/assets/putting-it-together/. No new measurements. The π0 diagram embeds
the camera images pi0-workspace.jpg, pi0-overhead.jpg and pi0-wrist.jpg from docs/assets/history-of-vlas/.

Usage (from the repo root):  python profiling/putting_it_together/plot_results.py
"""

import base64
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "assets" / "putting-it-together"
CAMERAS = ROOT / "docs" / "assets" / "history-of-vlas"
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
charts = ve.charts
svg, text, line = ve.svg, ve.text, ve.line
INK, MUTED, GRID = ve.INK, ve.MUTED, ve.GRID
from plot_style import HEADING, LABEL, NAME  # noqa: E402 (common/ is on the path once the script above is loaded)
BLOCKS = [("Vision encoder", "#6250d6"), ("Language model", "#eda100"), ("Action expert", "#e87ba4")]
PASS_STYLE = [("Vision", "#6250d6"), ("Prefill", "#eda100"), ("Expert", "#e87ba4")]
PASSES = [("Vision encoder", "vision-encoders", "siglip224-b1"), ("Language model prefill", "language-models", "gemma2b-prefill-800"),
          ("Action expert step", "diffusion-flow-matching", "expert-1step-50actions")]


def sweep(note, slug):
    return json.loads((RESULTS / note / slug / f"{slug}.json").read_text())


def pi0_parts(slug):
    """π0 per chunk, the blocks timed separately: SigLIP 224 at batch 3, Gemma prefill at 800 tokens, 10 expert steps of 50 actions (CUDA graphs)."""
    vision = ve.run(sweep("vision-encoders", slug), "siglip224", "graph", 3)["median_ms"]
    prefill = next(r["median_ms"] for r in sweep("language-models", slug)["models"]["gemma2b"]["prefill"]
                   if r["mode"] == "graph" and r["n"] == 800)
    expert = next(r["median_ms"] for r in sweep("diffusion-flow-matching", slug)["expert"]["runs"]
                  if r["mode"] == "graph" and r["steps"] == 10 and r["chunk"] == 50)
    return vision, prefill, expert


def fig_pi0():
    bars = [(label.replace("RTX ", ""), list(zip(pi0_parts(slug), [c for _, c in BLOCKS])), f"{sum(pi0_parts(slug)):.0f}")
            for slug, label, _ in ve.GPUS]
    return ve.fig_vbars([("π0, one chunk of 50 actions", bars)], BLOCKS, "Time per chunk (ms)", 20)


def average_util(tl):
    ks = tl["kernels"]
    span = ks[-1][0] + ks[-1][1]
    return sum((ve.kernel_util(k, tl["peaks"]) or 0) * k[1] for k in ks) / span


def fig_utilization():
    """Bars going up: average utilization over one pass, one group per GPU, one bar per block."""
    utils = {(note, case): dict((g, average_util(tl)) for g, tl in ve.load_timelines(RESULTS / note, case)) for _, note, case in PASSES}
    groups = [(label, [(short, [(utils[(note, case)][label], color)], f"{utils[(note, case)][label]:.0f}%")
                       for (_, note, case), (short, color) in zip(PASSES, PASS_STYLE)])
              for _, label, _ in ve.GPUS]
    return ve.fig_vbars(groups, [], "Share of the GPU's limit (%)", 20)


def fig_block_split():
    """Matmul, vector and idle ms per GPU, one panel per block: SigLIP 224 at batch 1, π0's prefill, one expert step."""
    panels = [charts.fig_stacked([(label, ve.op_split(tl)) for label, tl in ve.load_timelines(RESULTS / note, case)],
                                 ve.OP_CLASSES, "Time per pass (ms)") for _, note, case in PASSES]
    return ve.stack_panels(panels, ["Vision encoder, SigLIP 224 at batch 1", "Language model, π0's prefill of 800 tokens",
                                    "Action expert, one denoising step of 50 actions"])


def camera_view(i, x, y, w, h):
    """Camera image i, the workspace, overhead or wrist view, embedded so the SVG stands alone."""
    data = base64.b64encode((CAMERAS / f"pi0-{('workspace', 'overhead', 'wrist')[i]}.jpg").read_bytes()).decode()
    cid = f"cam{i}"
    return (f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/></clipPath>'
            f'<image href="data:image/jpeg;base64,{data}" x="{x}" y="{y}" width="{w}" height="{h}" '
            f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="none" stroke="#cbd5e1" stroke-width="1.4"/>')


def fig_architecture():
    """π0 in the layout of its paper's figure: camera images through SigLIP into Gemma's token columns with the prompt,
    then the action expert over the state and noisy actions, looping 10 times, with the action chunk on top."""
    (_, VIS), (_, LM), (_, EXP) = BLOCKS
    tint = {VIS: "#ebe8fb", LM: "#fdf1d6", EXP: "#fce8f0"}
    EDGE = "#94a3b8"
    W, H, oy = 1000, 390, 62
    b = []

    def up(x, y1, y2):
        b.append(line(x, y1, x, y2 + 9, INK, 1.6))
        b.append(f'<polygon points="{x - 5},{y2 + 10} {x},{y2} {x + 5},{y2 + 10}" fill="{INK}"/>')

    def group(x, w, n, color, y0=oy + 10, y1=oy + 160):
        b.append(f'<rect x="{x}" y="{y0}" width="{w}" height="{y1 - y0}" rx="10" fill="{tint[color]}" stroke="{color}" stroke-width="1.6"/>')
        step = w / n
        for k in range(n):
            cx = x + step * (k + 0.5)
            for py in (y0 + 12, y1 - 28):
                b.append(f'<rect x="{cx - 17}" y="{py}" width="34" height="16" rx="8" fill="none" stroke="{color}" stroke-width="1.4"/>')
        return [x + step * (k + 0.5) for k in range(n)]

    def bar(x, w, title):
        b.append(f'<rect x="{x}" y="{oy + 50}" width="{w}" height="70" rx="12" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
        b.append(text(x + w / 2, oy + 91, title, NAME, INK, 700, "middle"))

    # Language model over three image groups and the prompt
    for i in range(3):
        x = 40 + i * 150
        group(x, 140, 3, LM)
        cx = x + 70
        b.append(f'<polygon points="{cx - 70},{oy + 245} {cx + 70},{oy + 245} {cx + 50},{oy + 185} {cx - 50},{oy + 185}" '
                 f'fill="{tint[VIS]}" stroke="{VIS}" stroke-width="1.8"/>')
        b.append(text(cx, oy + 222, "SigLIP", HEADING, INK, 700, "middle"))
        b.append(camera_view(i, cx - 70, oy + 258, 140, 50))
    group(490, 170, 4, LM)
    b.append(text(575, oy + 222, "“pick up the apple”", HEADING, INK, anchor="middle"))
    up(575, oy + 205, oy + 162)
    bar(28, 644, "Gemma 2B")

    # Action expert: one state token, then the noisy actions looping 10 times
    group(705, 60, 1, EXP)
    cols = group(780, 190, 4, EXP)
    for cx in cols:
        b.append(f'<rect x="{cx - 9}" y="{oy - 6}" width="18" height="{oy + 190 - (oy - 6)}" rx="9" fill="none" stroke="{EXP}" stroke-width="1.4" stroke-dasharray="4 4"/>')
        up(cx, oy - 6, oy - 30)
    for cx, lab in zip(cols, ("a₁", "a₂", "…", "a₅₀")):
        b.append(text(cx, oy - 38, lab, HEADING, INK, 600, "middle"))
    bar(695, 285, "Action expert")
    b.append(text(735, oy + 222, "state", LABEL, INK, anchor="middle"))
    up(735, oy + 205, oy + 162)
    b.append(text(875, oy + 232, "noise", LABEL, INK, anchor="middle"))
    up(875, oy + 215, oy + 194)
    b.append(text(875, oy + 262, "× 10 steps", LABEL, EXP, 700, "middle"))
    return svg(W, H, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("pi0-architecture.svg", fig_architecture), ("pi0-per-action.svg", fig_pi0), ("utilization.svg", fig_utilization),
                     ("op-split.svg", fig_block_split)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    for slug, label, _ in ve.GPUS:
        v, p, e = pi0_parts(slug)
        print(f"{label}: vision {v:.2f} + prefill {p:.2f} + expert {e:.2f} = {v + p + e:.2f} ms")
    for label, note, case in PASSES:
        print(label, [f"{g} {average_util(tl):.0f}%" for g, tl in ve.load_timelines(RESULTS / note, case)])
        for g, tl in ve.load_timelines(RESULTS / note, case):
            print("   ", g, {k: round(v, 3) for k, v in ve.op_split(tl).items()})


if __name__ == "__main__":
    main()
