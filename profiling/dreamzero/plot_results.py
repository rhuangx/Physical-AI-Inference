"""Draw the figures of the DreamZero note.

Writes SVGs to docs/assets/dreamzero/. The diagrams reuse the Cosmos Policy note's helpers and colours, and embed the
photos docs/assets/cosmos-policy/photo-wrist.jpg, docs/assets/history-of-wams/scene-start.jpg and
docs/assets/history-of-vlas/pi0-workspace.jpg as the three DROID cameras.
The section 3 charts read results/dreamzero/nvidia-thor/ (nvidia-thor.json and timeline/timeline-dreamzero-b1.json.gz).

Usage (from the repo root):  python profiling/dreamzero/plot_results.py
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "dreamzero"
_spec = importlib.util.spec_from_file_location("cp_plot", ROOT / "profiling" / "cosmos_policy" / "plot_results.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
svg, text, line, _arrow, _box, TINT = cp.svg, cp.text, cp.line, cp._arrow, cp._box, cp.TINT
INK, MUTED, LM, ENC, VID, PINK, STATE, ACT, EDGE = cp.INK, cp.MUTED, cp.LM, cp.VAE, cp.VID, cp.PINK, cp.STATE, cp.ACT, cp.EDGE
from plot_style import HEADING, LABEL, SMALL, STEP_H  # noqa: E402 (common/ is on the path once the script above is loaded)

PHOTOS = {"wrist": ROOT / "docs/assets/cosmos-policy/photo-wrist.jpg",
          "left": ROOT / "docs/assets/history-of-wams/scene-start.jpg",
          "right": ROOT / "docs/assets/history-of-vlas/pi0-workspace.jpg"}
# The steps of the 16 on which the released code runs the transformer (NUM_DIT_STEPS = 8)
STEP_MASK = [1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1]


def photo(name, x, y, w, h, cid, fit="xMidYMid slice"):
    import base64
    data = base64.b64encode(PHOTOS[name].read_bytes()).decode()
    return (f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4"/></clipPath>'
            f'<image href="data:image/jpeg;base64,{data}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="{fit}" '
            f'clip-path="url(#{cid})"/><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="none" stroke="{EDGE}" stroke-width="1.2"/>')


def fig_frame():
    """Three cameras become one frame, the VAE turns each chunk of it into 2 latent frames, and a chunk is 1,785 tokens."""
    W, H = 1000, 300
    b = []
    for k, (name, lab) in enumerate((("wrist", "wrist"), ("left", "left exterior"), ("right", "right exterior"))):
        y = 34 + 82 * k
        b.append(photo(name, 20, y, 100, 56, f"cam{k}"))
        b.append(text(70, y + 72, lab, SMALL, MUTED, anchor="middle"))
    b.append(text(70, 22, "176 × 320 each", SMALL, INK, 700, "middle"))
    _arrow(b, 128, 150, 168, 150)
    # the frame: the wrist view stretched across the top, the two exteriors below
    fx, fy, fw, fh = 172, 86, 232, 128
    b.append(photo("wrist", fx, fy, fw, fh / 2, "f-top", "none"))
    b.append(photo("left", fx, fy + fh / 2, fw / 2, fh / 2, "f-l"))
    b.append(photo("right", fx + fw / 2, fy + fh / 2, fw / 2, fh / 2, "f-r"))
    b += [text(fx + fw / 2, fy - 12, "one frame, 352 × 640", SMALL, INK, 700, "middle"),
          text(fx + fw / 2, fy + fh + 20, "wrist stretched 2× across the top", SMALL, MUTED, anchor="middle")]
    _arrow(b, 410, 150, 436, 150)
    _box(b, 436, 124, 92, STEP_H, ENC, "Video VAE", "4× in time")
    _arrow(b, 528, 150, 554, 150)
    for j in (1, 0):
        cp.frame(b, 562 + 8 * j, 112 + 8 * j, 60, VID) if j == 0 else b.append(
            f'<rect x="{560 + 8 * j}" y="{110 + 8 * j}" width="64" height="64" rx="3" fill="#ffffff" stroke="{VID}" stroke-width="1.2" opacity="0.6"/>')
    b += [text(600, 208, "2 latent frames", SMALL, INK, 700, "middle"), text(600, 224, "44 × 80 × 16 each", SMALL, MUTED, anchor="middle")]
    _arrow(b, 646, 150, 672, 150)
    # the chunk's tokens
    x0, y0, bw, bh = 680, 132, 300, 36
    scale = 260 / 1760
    b.append(text(x0, y0 - 14, "Tokens per chunk", LABEL, INK, 700))
    x = x0
    for n, color, lab in ((880, VID, "880"), (880, VID, "880")):
        b.append(f'<rect x="{x:.1f}" y="{y0}" width="{n * scale - 2:.1f}" height="{bh}" rx="4" fill="{TINT[color]}" stroke="{color}" stroke-width="1.4"/>')
        b.append(text(x + n * scale / 2, y0 + 23, lab, LABEL, INK, 700, "middle"))
        x += n * scale
    b.append(f'<rect x="{x:.1f}" y="{y0}" width="22" height="{bh}" rx="4" fill="{TINT[PINK]}" stroke="{PINK}" stroke-width="1.4"/>')
    b.append(f'<rect x="{x + 24:.1f}" y="{y0}" width="10" height="{bh}" rx="3" fill="{TINT[STATE]}" stroke="{STATE}" stroke-width="1.4"/>')
    b += [text(x0 + 130, y0 + bh + 20, "video, 2 × 22 × 40 patches", SMALL, MUTED, anchor="middle"),
          text(x0, y0 + bh + 44, "+ 24 actions and 1 state = 1,785 tokens", SMALL, INK, 700)]
    return svg(W, H, b)


def fig_cache():
    """The KV cache over the 4-call cycle: what each call's chunk attends to, until the cache starts over."""
    W, H = 1000, 332
    left, scale, bh = 150, 600 / 7945, 30
    b = []
    rows = (("Call 1", "starts over", 0), ("Call 2", "", 1), ("Call 3", "", 2), ("Call 4", "", 3))
    for k, (name, note, pairs) in enumerate(rows):
        y = 40 + 62 * k
        b.append(text(20, y + 20, name, LABEL, INK, 700))
        if note:
            b.append(text(20, y + 37, note, SMALL, MUTED))
        x = left
        w = 880 * scale
        b.append(f'<rect x="{x:.1f}" y="{y}" width="{w - 2:.1f}" height="{bh}" rx="4" fill="{TINT[STATE]}" stroke="{STATE}" stroke-width="1.3"/>')
        x += w
        for _ in range(pairs):
            w = 1760 * scale
            b.append(f'<rect x="{x:.1f}" y="{y}" width="{w - 2:.1f}" height="{bh}" rx="4" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.3"/>')
            x += w
        w = 1760 * scale
        b.append(f'<rect x="{x:.1f}" y="{y}" width="{w - 2:.1f}" height="{bh}" rx="4" fill="#ffffff" stroke="{VID}" stroke-width="1.6" stroke-dasharray="5 3"/>')
        x += w
        b.append(f'<rect x="{x:.1f}" y="{y}" width="{25 * scale + 6:.1f}" height="{bh}" rx="2" fill="{TINT[PINK]}" stroke="{PINK}" stroke-width="1.3"/>')
        x += 25 * scale + 8
        keys = 880 + 1760 * pairs + 1785
        b.append(text(x + 10, y + 20, f"attends to {keys:,} tokens", SMALL, INK, 700))
    legend = ((STATE, "first frame"), (VID, "real camera frames, 2 per call"), (None, "the chunk being denoised"), (PINK, "its 24 actions and state"))
    x = left
    for color, lab in legend:
        if color:
            b.append(f'<rect x="{x}" y="{302}" width="14" height="14" rx="3" fill="{TINT[color]}" stroke="{color}" stroke-width="1.2"/>')
        else:
            b.append(f'<rect x="{x}" y="{302}" width="14" height="14" rx="3" fill="#ffffff" stroke="{VID}" stroke-width="1.4" stroke-dasharray="3 2"/>')
        b.append(text(x + 20, 314, lab, SMALL, INK))
        x += 34 + 7.2 * len(lab)
    return svg(W, H, b)


def fig_transformer():
    """One of 40 blocks: self-attention over the chunk and the cache, cross-attention to the text and the first image, and
    an MLP, each after an adaptive norm set by the noise level."""
    W, H, cy = 1000, 300, 190
    b = []

    def sub(x, label, note):
        b.append(f'<rect x="{x}" y="{cy - 48}" width="26" height="96" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">Adaptive norm</text>')
        _arrow(b, x + 26, cy, x + 40, cy)
        _box(b, x + 40, cy - 32, 150, 64, VID, label, note)
        add = x + 214
        _arrow(b, x + 190, cy, add - 10, cy)
        b.append(f'<circle cx="{add}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>')
        b.append(text(add, cy + 5, "+", LABEL, INK, 700, "middle"))
        b.append(f'<path d="M{x - 12},{cy} L{x - 12},{cy - 58} L{add},{cy - 58} L{add},{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        return add + 10

    b += [text(60, cy - 4, "1,785 tokens", LABEL, INK, 700, "middle"), text(60, cy + 13, "width 5120", SMALL, MUTED, anchor="middle")]
    for k in (2, 1):
        b.append(f'<rect x="{120 + 5 * k}" y="{100 + 5 * k}" width="730" height="170" rx="14" fill="none" stroke="{VID}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="120" y="100" width="730" height="170" rx="14" fill="#ffffff" stroke="{VID}" stroke-width="1.6"/>')
    b.append(text(836, 125, "× 40 blocks", LABEL, INK, 700, "end"))
    _arrow(b, 112, cy, 120, cy)
    b.append(line(120, cy, 150, cy, INK, 1.6))
    x = 150
    for label, note in (("Self-attention", "40 heads × 128"), ("Cross-attention", None), ("MLP", "5120 → 13,824 → 5120")):
        nxt = sub(x, label, note)
        if label != "MLP":
            _arrow(b, nxt, cy, nxt + 14, cy)
        x = nxt + 14
    _arrow(b, x - 14, cy, 888, cy)
    b += [text(940, cy - 4, "1,785 tokens", LABEL, INK, 700, "middle"), text(940, cy + 13, "denoised", SMALL, MUTED, anchor="middle")]
    _box(b, 120, 14, 140, 32, STATE, "Noise level")
    b.append(f'<path d="M190,46 L190,70" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    b.append(line(163, 70, 163 + 2 * 224, 70, INK, 1.6))
    for k in range(3):
        _arrow(b, 163 + 224 * k, 70, 163 + 224 * k, cy - 48)
    _box(b, 276, 14, 204, 32, VID, "KV cache, earlier frames")
    b.append(f'<path d="M378,46 L378,58 L278,58" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    _arrow(b, 278, 58, 278, cy - 32)
    _box(b, 496, 14, 236, 32, LM, "512 text + 257 image tokens")
    _arrow(b, 503, 46, 503, cy - 32)
    return svg(W, H, b)


def fig_denoising():
    """One call: a pass that puts the real frames into the cache, then 16 sampler steps, the transformer running on 8 of
    them, each time once with the instruction and once with a negative prompt."""
    W, H, cy = 1000, 290, 130
    b = []
    _box(b, 16, cy - 30, 140, 60, VID, "KV update", "real frames, 2 passes")
    _arrow(b, 156, cy, 176, cy)
    x0, cell = 180, 40
    b.append(text(x0 + 8 * cell, cy - 52, "16 sampler steps, the transformer runs on 8", LABEL, INK, 700, "middle"))
    for i, on in enumerate(STEP_MASK):
        x = x0 + i * cell
        if on:
            b.append(f'<rect x="{x}" y="{cy - 30}" width="{cell - 6}" height="60" rx="6" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.5"/>')
            b.append(text(x + (cell - 6) / 2, cy + 6, "2×", SMALL, INK, 700, "middle"))
        else:
            b.append(f'<rect x="{x}" y="{cy - 30}" width="{cell - 6}" height="60" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.2" stroke-dasharray="4 3"/>')
        b.append(text(x + (cell - 6) / 2, cy + 48, f"{i + 1}", SMALL, MUTED, anchor="middle"))
    xe = x0 + 16 * cell
    _arrow(b, xe - 2, cy, xe + 24, cy)
    cp.bars(b, xe + 30, cy - 44, 12, 96, 36, ACT)
    b += [text(xe + 78, cy + 8, "24 actions", SMALL, INK, 700, "middle"), text(xe + 78, cy + 24, "1.6 s at 15 Hz", SMALL, MUTED, anchor="middle")]
    # what one run of the transformer is
    y = 214
    b.append(f'<rect x="{x0}" y="{y}" width="34" height="18" rx="4" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.4"/>')
    b.append(text(x0 + 17, y + 13, "2×", SMALL, INK, 700, "middle"))
    b.append(text(x0 + 44, y + 13, "one pass with the instruction, one with a negative prompt. The video mixes both, the actions use the first.", SMALL, INK))
    b.append(f'<rect x="{x0}" y="{y + 30}" width="34" height="18" rx="4" fill="#ffffff" stroke="{EDGE}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    b.append(text(x0 + 44, y + 43, "reuses the last prediction, no pass", SMALL, INK))
    return svg(W, H, b)


# ---------------------------------------------------------------- section 3

import json  # noqa: E402
import re  # noqa: E402

import charts  # noqa: E402 (common/ is on the path once the script above is loaded)
import plot_style  # noqa: E402

RESULTS = ROOT / "results" / "dreamzero"
# A call's parts, coloured as in the diagrams: umt5-xxl amber like the text tokens, the VAE and CLIP purple, the
# denoising passes teal like the transformer, and the cache update slate. Each is a part bench.py times.
PARTS = [("umt5-xxl", "umt5-xxl", LM), ("VAE encode and CLIP", "VAE encode and CLIP", ENC),
         ("cache update", "Cache update", STATE), ("denoising", "Denoising", VID), ("other", "Other", "#94a3b8")]
plot_style.COLOR.update({k: c for k, _, c in PARTS})
ROWS = [("call-1", "Call 1"), ("call-2", "Call 2"), ("call-3", "Call 3"), ("call-4", "Call 4"), ("cycle-average", "Cycle average")]
CHUNK_MS = 1600                                             # 24 actions at DROID's 15 Hz


def runs():
    """{case: run} of Thor's timing, the only GPU the 45.8 GB of weights fit."""
    return {r["case"]: r for r in json.loads((RESULTS / "nvidia-thor" / "nvidia-thor.json").read_text())["runs"]}


def split(run):
    """ms per part of one call: each part's CUDA-event time, and the rest of the call as other."""
    ms = {k: run["stages"].get(k, {}).get("median_ms", 0.0) for k, _, _ in PARTS[:-1]}
    ms["other"] = max(run["median_ms"] - sum(ms.values()), 0.0)
    return ms


def fig_measured():
    """3.2: Thor's call at each position of the cache's cycle and the cycle's average, stacked by part. The shared
    chart's axis is in ms with ticks up to 1000 ms, so it is given seconds and its value labels are renamed to s."""
    r = runs()
    panels = []
    for case, name in ROWS:
        ms = split(r[case])
        panels.append((name, [("Thor", None, [ms[k] / 1e3 for k, _, _ in PARTS])]))
        print(f"{name}: {r[case]['median_ms']:.0f} ms, p95 {r[case]['p95_ms']:.0f},", {k: round(v, 1) for k, v in ms.items()})
    print(f"peak allocated {r['cycle-average']['peak_allocated_bytes'] / 2**30:.1f} GiB")
    chart = cp.ov.ve.fig_measured(panels, "Time per call (s)", parts=[(lab, c) for _, lab, c in PARTS])
    return re.sub(r"(\d) ms</text>", r"\1 s</text>", chart)


def fig_timeline():
    """3.3: Thor's kernels over one whole cycle of 4 calls. Kernels replayed from a CUDA graph (the compiled umt5-xxl,
    CLIP and VAE encoder) were recorded with 0 FLOPs and 0 bytes, so they are drawn as having no estimate. Each call's
    number is written under the axis, and the axis end is given in seconds."""
    (label, tl), = [t for t in cp.ov.ve.load_timelines(RESULTS, "dreamzero-b1") if t[0] == "Thor"]
    for k in tl["kernels"]:
        if k[3] == 0 and k[4] == 0:
            k[3] = k[4] = None
    cls = [b or "other" for b in tl["blocks"]]
    for i in range(1, len(cls)):                    # kernels without a part go with the part before them
        if tl["blocks"][i] is None:
            cls[i] = cls[i - 1]
    classes = [(k, lab, c) for k, lab, c in PARTS[:-1]]
    chart = charts.fig_timeline_split([(label, tl, cls)], classes, unknown="No estimate")
    ks, peaks = tl["kernels"], tl["peaks"]
    span = ks[-1][0] + ks[-1][1]
    chart = chart.replace(f">{span / 1e3:.1f} ms<", f">{span / 1e6:.1f} s<")
    left, pw, y = 190, plot_style.WIDTH - 190 - 84, 70 + 2 * 42 + 34 + 16
    bounds = [ks[c["first_kernel"]][0] for c in tl["calls"]] + [span]
    marks = [text(left + (a + z) / 2 / span * pw, y, f"Call {c['position']}", SMALL, MUTED, 600, "middle")
             for c, a, z in zip(tl["calls"], bounds, bounds[1:])]
    chart = chart.replace("</svg>", "".join(marks) + "</svg>")
    sh = [charts.kernel_shares(k, peaks) for k in ks]           # the numbers for the alt text
    for i, what in ((0, "FLOP/s"), (1, "DRAM")):
        secs, avg = charts._known(ks, [v[i] for v in sh], cls, span, 0.5)
        print(f"timeline {what}: " + ", ".join(f"{cls[next(j for j, k in enumerate(ks) if k[0] >= t0)]} {t0 / 1e6:.1f}-{t1 / 1e6:.1f} s {u:.0f}%"
                                               for t0, t1, u in secs) + f", whole cycle {avg:.0f}%")
    print(f"timeline: {span / 1e6:.1f} s, calls start at", [round(b / 1e6, 1) for b in bounds],
          f"no estimate for {100 * sum(k[1] for k in ks if k[3] is None) / sum(k[1] for k in ks):.1f}% of kernel time")
    return chart


def fig_before_action():
    """3.4: Thor's call at each position of the cycle and the cycle's average, stacked by part, against the 1.6 s its 24
    actions last."""
    r = runs()
    left, right, top, bh, gap, w = 200, 190, 70, 24, 10, plot_style.WIDTH
    pw = w - left - right
    vmax = max(max(r[c]["median_ms"] for c, _ in ROWS), CHUNK_MS) * 1.04
    xs = lambda v: left + v / vmax * pw
    h = top + 28 + len(ROWS) * (bh + gap) + 14 + 40
    b = plot_style.legend([(lab, c) for _, lab, c in PARTS], left - 180, 28)
    cx = xs(CHUNK_MS)
    y = top
    b.append(text(16, y + 14, "Thor", HEADING, INK, 700))
    y += 28
    for case, name in ROWS:
        ms = split(r[case])
        b.append(text(left - 12, y + bh / 2 + 5, name, LABEL, INK, 600, "end"))
        x = left
        for k, _, color in PARTS:
            seg = xs(ms[k]) - left
            if seg > 0:
                b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            x += seg
        total = r[case]["median_ms"]
        b.append(text(x + 8, y + bh / 2 + 5, f"{total / 1e3:.1f} s, ratio {total / CHUNK_MS:.1f}", LABEL, INK, 700))
        print(f"{name}: {total / 1e3:.2f} s, ratio {total / CHUNK_MS:.2f}")
        y += bh + gap
    y += 14
    b.insert(0, line(cx, top - 4, cx, y - 14, MUTED, 1.4, "5 4"))        # every bar ends far past the line, so no label sits on it
    b.append(text(cx, top - 10, "a chunk lasts 1.6 s", SMALL, MUTED, anchor="middle"))
    b += [line(left, y - 6, left + pw, y - 6, MUTED), text(left, y + 10, "0", SMALL, MUTED, anchor="middle"),
          text(left + pw / 2, y + 26, "Time per call (s)", SMALL, MUTED, anchor="middle")]
    for v in range(5000, int(vmax), 5000):
        b.append(text(xs(v), y + 10, f"{v // 1000}", SMALL, MUTED, anchor="middle"))
    return svg(w, h + 10, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("frame.svg", fig_frame), ("cache.svg", fig_cache), ("transformer.svg", fig_transformer),
                     ("denoising.svg", fig_denoising)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    if RESULTS.exists():
        for name, fn in (("ideal-vs-measured.svg", fig_measured), ("timeline.svg", fig_timeline),
                         ("before-the-action.svg", fig_before_action)):
            (OUT / name).write_text(fn())
            print("wrote", OUT / name)


if __name__ == "__main__":
    main()
