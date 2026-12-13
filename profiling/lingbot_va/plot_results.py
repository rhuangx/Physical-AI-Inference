"""Draw the figures of the LingBot-VA note.

Writes SVGs to docs/assets/lingbot-va/. The diagrams reuse the Cosmos Policy note's helpers and colours, and embed the
photos docs/assets/cosmos-policy/photo-workspace.jpg and photo-wrist.jpg as LIBERO's two cameras.
The section 3 charts read results/lingbot-va/<gpu>/ (<gpu>.json and timeline/timeline-lingbot-va-<first|later>-b1.json.gz).

Usage (from the repo root):  python profiling/lingbot_va/plot_results.py
"""

import base64
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "lingbot-va"
_spec = importlib.util.spec_from_file_location("cp_plot", ROOT / "profiling" / "cosmos_policy" / "plot_results.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
svg, text, line, _arrow, _route, _box, TINT = cp.svg, cp.text, cp.line, cp._arrow, cp._route, cp._box, cp.TINT
INK, MUTED, LM, ENC, VID, PINK, STATE, ACT, EDGE = cp.INK, cp.MUTED, cp.LM, cp.VAE, cp.VID, cp.PINK, cp.STATE, cp.ACT, cp.EDGE
from plot_style import HEADING, LABEL, LAYER_H, SMALL, STEP_H  # noqa: E402 (common/ is on the path once the script above is loaded)

PHOTOS = {"workspace": ROOT / "docs/assets/cosmos-policy/photo-workspace.jpg", "wrist": ROOT / "docs/assets/cosmos-policy/photo-wrist.jpg"}
# The released LIBERO settings (wan_va/configs/va_libero_cfg.py)
VIDEO_TOKENS, ACTION_TOKENS, CACHE_CHUNKS = 128, 16, 15        # per chunk: 4 latent frames of 32 tokens, 4 actions per frame
VIDEO_PASSES, ACTION_PASSES = 21, 51                            # 20 and 50 steps, each with one more pass that writes the cache


def photo(name, x, y, w, h, cid):
    data = base64.b64encode(PHOTOS[name].read_bytes()).decode()
    return (f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4"/></clipPath>'
            f'<image href="data:image/jpeg;base64,{data}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" '
            f'clip-path="url(#{cid})"/><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="none" stroke="{EDGE}" stroke-width="1.2"/>')


def rect(b, x, y, w, h, color, fill=None, dash="", rx=4):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    b.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill or TINT[color]}" stroke="{color}" stroke-width="1.4"{d}/>')


def cells(b, x, y, rows, cols, cell, color):
    """A latent or token grid, one small square per cell."""
    for r in range(rows):
        for c in range(cols):
            v = 0.55 + 0.35 * ((r * 7 + c * 3) % 5) / 4
            b.append(f'<rect x="{x + c * cell:.1f}" y="{y + r * cell:.1f}" width="{cell - 1.2:.1f}" height="{cell - 1.2:.1f}" rx="1" '
                     f'fill="{color}" opacity="{0.15 + 0.6 * v:.2f}"/>')
    b.append(f'<rect x="{x - 2}" y="{y - 2}" width="{cols * cell + 2.8:.1f}" height="{rows * cell + 2.8:.1f}" rx="3" fill="none" stroke="{color}" stroke-width="1.4"/>')


def fig_frame():
    """Two cameras, each encoded alone by the VAE and put side by side, patchified into 32 tokens per latent frame, and one
    chunk of 4 latent frames and 16 actions drawn to scale."""
    W, H = 1000, 376
    b = []
    # the two cameras
    b.append(text(64, 22, "128 × 128 each", SMALL, INK, 700, "middle"))
    for k, (name, lab) in enumerate((("workspace", "workspace"), ("wrist", "wrist"))):
        y = 34 + 92 * k
        b.append(photo(name, 28, y, 72, 72, f"cam{k}"))
        b.append(text(64, y + 86, lab, SMALL, MUTED, anchor="middle"))
    _arrow(b, 110, 116, 150, 116)
    _box(b, 150, 90, 150, STEP_H, ENC, "Video VAE")
    b += [text(225, 162, "16× in height and width", SMALL, MUTED, anchor="middle"), text(225, 178, "4× in time", SMALL, MUTED, anchor="middle")]
    _arrow(b, 300, 116, 340, 116)
    # the latent frame: the two cameras' 8 × 8 latents side by side
    cells(b, 344, 84, 8, 8, 8, VID)
    cells(b, 412, 84, 8, 8, 8, VID)
    b += [text(410, 166, "1 latent frame", SMALL, INK, 700, "middle"), text(410, 182, "8 × 16 × 48", SMALL, MUTED, anchor="middle")]
    _arrow(b, 484, 116, 524, 116)
    _box(b, 524, 90, 130, STEP_H, VID, "Patchify", "2 × 2")
    _arrow(b, 654, 116, 694, 116)
    cells(b, 700, 98, 4, 8, 9, VID)
    b += [text(736, 166, "32 tokens", SMALL, INK, 700, "middle"), text(736, 182, "4 × 8 patches", SMALL, MUTED, anchor="middle")]
    b += [text(800, 108, "The instruction is", SMALL, MUTED), text(800, 124, "512 text tokens,", SMALL, MUTED),
          text(800, 140, "read by cross-attention", SMALL, MUTED)]

    # one chunk, to scale: each latent frame's 32 tokens followed by its 4 actions
    x0, y0, bh = 28, 262, 40
    scale = 944 / (VIDEO_TOKENS + ACTION_TOKENS)
    b.append(text(x0, y0 - 16, "Tokens per chunk, 4 latent frames, 0.8 s", LABEL, INK, 700))
    x = x0
    for f in range(4):
        rect(b, x, y0, 32 * scale - 2, bh, VID)
        b.append(text(x + 16 * scale, y0 + 25, "32", LABEL, INK, 700, "middle"))
        x += 32 * scale
        rect(b, x, y0, 4 * scale - 2, bh, PINK)
        b.append(text(x + 2 * scale - 1, y0 + 25, "4", LABEL, INK, 700, "middle"))
        x += 4 * scale
    ly = y0 + bh + 32
    for k, (color, lab) in enumerate(((VID, "video tokens, one latent frame of 4 camera frames"), (PINK, "action tokens, one per action"))):
        lx = x0 + 420 * k
        rect(b, lx, ly - 12, 14, 14, color, rx=3)
        b.append(text(lx + 20, ly, lab, SMALL, INK))
    b.append(text(x0, ly + 28, "4 × 32 video + 16 actions = 144 tokens", SMALL, INK, 700))
    return svg(W, H, b)


def fig_cache():
    """What each chunk attends to: the cache grows by one chunk of real frames and actions until it holds 15, then drops
    the oldest. The first chunk starts empty, with the first image as its first latent frame."""
    W, H = 1000, 470
    left, bh = 180, 30
    scale = 560 / (CACHE_CHUNKS * (VIDEO_TOKENS + ACTION_TOKENS))
    cw, vw, aw = (VIDEO_TOKENS + ACTION_TOKENS) * scale, VIDEO_TOKENS * scale, ACTION_TOKENS * scale
    b = []

    def chunk(x, y, first=False, live=False):
        """One chunk: 128 video tokens then 16 action tokens. The first chunk's first latent frame is the real first image."""
        if first:
            rect(b, x, y, vw / 4 - 1, bh, STATE, rx=3)
            x2 = x + vw / 4
            rect(b, x2, y, vw * 3 / 4 - 1.5, bh, VID, fill="#ffffff" if live else None, dash="4 3" if live else "", rx=3)
        else:
            rect(b, x, y, vw - 1.5, bh, VID, fill="#ffffff" if live else None, dash="4 3" if live else "", rx=3)
        rect(b, x + vw, y, aw - 1.5, bh, PINK, fill="#ffffff" if live else None, dash="3 2" if live else "", rx=2)

    rows = (("Chunk 1", "starts empty", 0), ("Chunk 2", "", 1), ("Chunk 3", "", 2), ("Chunk 15", "cache full", 14), ("Chunk 16", "and later", 14))
    y = 40
    for name, note, n in rows:
        if name == "Chunk 15":
            b.append(text(left + 3 * cw, y + 2, "⋮", HEADING, MUTED, 700, "middle"))
            y += 26
        b.append(text(20, y + 20, name, LABEL, INK, 700))
        if note:
            b.append(text(20, y + 37, note, SMALL, MUTED))
        x = left
        if name == "Chunk 16":
            b.append(f'<rect x="{left - cw - 6:.1f}" y="{y}" width="{cw - 1.5:.1f}" height="{bh}" rx="3" fill="#ffffff" stroke="{EDGE}" stroke-width="1.2" stroke-dasharray="3 3"/>')
            b.append(text(left - cw / 2 - 6, y + bh + 15, "dropped", SMALL, MUTED, anchor="middle"))
        for k in range(n):
            chunk(x, y, first=k == 0 and name != "Chunk 16")
            x += cw
        chunk(x, y, first=n == 0, live=True)
        x += cw
        keys = (n + 1) * (VIDEO_TOKENS + ACTION_TOKENS)
        b.append(text(x + 12, y + 20, f"attends to {keys:,} tokens", SMALL, INK, 700))
        y += 62
    legend = ((STATE, "", "first image"), (VID, "", "real camera frames"), (PINK, "", "actions that ran"),
              (VID, "4 3", "chunk being denoised"), (PINK, "3 2", "its 16 actions"))
    x, ly = 20, y + 26
    for color, dash, lab in legend:
        rect(b, x, ly - 12, 14, 14, color, fill="#ffffff" if dash else None, dash=dash, rx=3)
        b.append(text(x + 20, ly, lab, SMALL, INK))
        x += 44 + 7.0 * len(lab)
    b.append(text(20, ly + 28, "15 chunks, 12 s, in each of the 30 blocks", SMALL, MUTED))
    return svg(W, H, b)


def fig_transformer():
    """One of 30 blocks, shared by video and actions: self-attention over the chunk and the cache, cross-attention to the
    instruction and an MLP. Video and actions have their own input and output layers and noise-level embedder."""
    W, H, cy = 1000, 320, 214
    L, R = 156, 846                                           # the block's left and right edge
    b = []

    def sub(x, norm, label, note):
        b.append(f'<rect x="{x}" y="{cy - 48}" width="26" height="96" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">{norm}</text>')
        _arrow(b, x + 26, cy, x + 38, cy)
        _box(b, x + 38, cy - LAYER_H / 2, 140, LAYER_H, VID, label, note)
        add = x + 200
        _arrow(b, x + 178, cy, add - 10, cy)
        b.append(f'<circle cx="{add}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>')
        b.append(text(add, cy + 5, "+", LABEL, INK, 700, "middle"))
        b.append(f'<path d="M{x - 10},{cy} L{x - 10},{cy - 58} L{add},{cy - 58} L{add},{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        return add + 10

    # inputs: video or action tokens, each with its own embedding
    b.append(text(76, 112, "128 video tokens", SMALL, INK, 700, "middle"))
    _box(b, 16, 122, 120, STEP_H, VID, "Patch embed", "192 → 3072")
    b.append(text(76, 210, "or", SMALL, MUTED, anchor="middle"))
    b.append(text(76, 238, "16 action tokens", SMALL, INK, 700, "middle"))
    _box(b, 16, 248, 120, STEP_H, PINK, "Action embed", "30 → 3072")
    _route(b, [(136, 148), (146, 148), (146, cy), (L, cy)])
    b.append(line(136, 274, 146, 274, INK, 1.6))
    b.append(line(146, 274, 146, cy, INK, 1.6))

    for k in (2, 1):
        b.append(f'<rect x="{L + 5 * k}" y="{cy - 90 + 5 * k}" width="{R - L}" height="170" rx="14" fill="none" stroke="{VID}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="{L}" y="{cy - 90}" width="{R - L}" height="170" rx="14" fill="#ffffff" stroke="{VID}" stroke-width="1.6"/>')
    b.append(text(R - 14, cy - 65, "× 30 blocks", LABEL, INK, 700, "end"))
    b.append(line(L, cy, L + 20, cy, INK, 1.6))
    x = L + 20
    for norm, label, note in (("Adaptive norm", "Self-attention", "24 heads × 128"), ("Norm", "Cross-attention", None),
                              ("Adaptive norm", "MLP", "3072 → 14,336")):
        nxt = sub(x, norm, label, note)
        if label != "MLP":
            _arrow(b, nxt, cy, nxt + 10, cy)
        x = nxt + 10
    xs = [L + 20 + 220 * k for k in range(3)]                   # left edge of each part's norm

    # outputs: one head for video, one for actions
    _route(b, [(x - 10, cy), (R + 20, cy), (R + 20, 148), (874, 148)])
    _box(b, 874, 122, 116, STEP_H, VID, "Video head", "3072 → 192")
    b.append(line(R + 20, cy, R + 20, 274, INK, 1.6))
    _arrow(b, R + 20, 274, 874, 274)
    _box(b, 874, 248, 116, STEP_H, PINK, "Action head", "3072 → 30")

    # side inputs: the noise level to the two adaptive norms, the cache to self-attention, the text to cross-attention
    _box(b, L, 14, 150, 34, STATE, "Noise level")
    b.append(f'<path d="M{L + 75},48 L{L + 75},64" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    b.append(line(xs[0] + 13, 64, xs[2] + 13, 64, INK, 1.6))
    for k in (0, 2):
        _arrow(b, xs[0 + k] + 13, 64, xs[0 + k] + 13, cy - 48)
    _box(b, L + 170, 14, 196, 34, VID, "KV cache, ≤ 2,160 tokens")
    _route(b, [(L + 268, 48), (L + 268, 56), (xs[0] + 108, 56), (xs[0] + 108, cy - LAYER_H / 2)])
    _box(b, L + 386, 14, 236, 34, LM, "512 text tokens, width 4096")
    _route(b, [(L + 504, 48), (L + 504, 56), (xs[1] + 108, 56), (xs[1] + 108, cy - LAYER_H / 2)])
    return svg(W, H, b)


def fig_denoising():
    """One later chunk: the VAE encodes the frames the robot saw, two passes write them and the actions that ran into the
    cache, then 21 video passes and 51 action passes, each pass to scale."""
    W, H, cy = 1000, 278, 120
    b = []
    _box(b, 16, cy - 30, 108, 60, ENC, "Video VAE", "16 new frames")
    _arrow(b, 124, cy, 140, cy)
    _box(b, 140, cy - 30, 118, 60, STATE, "Cache update", "2 passes")
    _arrow(b, 258, cy, 276, cy)
    x0, pitch, cw = 280, 7.6, 5.6
    groups = ((VIDEO_PASSES, VID, "Video", "20 steps + 1", "128 tokens"), (ACTION_PASSES, PINK, "Actions", "50 steps + 1", "16 tokens"))
    x = x0
    for n, color, name, steps, toks in groups:
        gx = x
        for i in range(n):
            last = i == n - 1
            b.append(f'<rect x="{x:.1f}" y="{cy - 30}" width="{cw}" height="60" rx="1.5" fill="{color if last else TINT[color]}" stroke="{color}" stroke-width="1"/>')
            x += pitch
        gw = x - gx - (pitch - cw)
        b.append(f'<path d="M{gx},{cy - 40} L{gx},{cy - 46} L{gx + gw:.1f},{cy - 46} L{gx + gw:.1f},{cy - 40}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>')
        b += [text(gx + gw / 2, cy - 56, name, LABEL, INK, 700, "middle"),
              text(gx + gw / 2, cy + 50, f"{steps} = {n} passes, {toks} each", SMALL, MUTED, anchor="middle")]
        x += 6
    _arrow(b, x - 4, cy, x + 18, cy)
    cp.bars(b, x + 22, cy - 40, 12, 96, 36, ACT)
    b += [text(x + 70, cy + 12, "16 actions", SMALL, INK, 700, "middle"), text(x + 70, cy + 28, "0.8 s at 20 Hz", SMALL, MUTED, anchor="middle")]
    # what the marks mean
    y = 198
    rect(b, 16, y, 14, 16, VID, rx=2)
    b.append(text(38, y + 13, "one pass, a batch of 2: with the instruction and with an empty prompt", SMALL, INK))
    b.append(f'<rect x="16" y="{y + 28}" width="14" height="16" rx="2" fill="{VID}" stroke="{VID}"/>')
    b.append(text(38, y + 41, "the last pass, at zero noise, writes the predicted frames or actions into the cache", SMALL, INK))
    return svg(W, H, b)


# ---------------------------------------------------------------- section 3

import json  # noqa: E402

import charts  # noqa: E402 (common/ is on the path once the script above is loaded)
import plot_style  # noqa: E402

RESULTS = ROOT / "results" / "lingbot-va"
# A chunk's parts, coloured as in the diagrams above: umt5-xxl as the text, the VAE, the cache update, the video and the
# actions. Each key is bench.py's part name.
PARTS = [("umt5", "umt5-xxl", LM, "umt5-xxl"), ("vae", "VAE encode", ENC, "VAE encode"), ("cache", "Cache update", STATE, "cache update"),
         ("video", "Video", VID, "video"), ("actions", "Actions", PINK, "actions"), ("other", "Other", "#94a3b8", None)]
plot_style.COLOR.update({k: c for k, _, c, _ in PARTS})
CHUNK_MS = {"first-chunk": 600, "later": 800}               # the first chunk runs 12 actions at 20 Hz, every later one 16


def results(slug):
    path = RESULTS / slug / f"{slug}.json"
    return json.loads(path.read_text()) if path.exists() else None


def split(run):
    """ms per part of one timed chunk: each part's CUDA-event time per chunk, and the rest of the chunk as other."""
    ms = {k: run["stages"].get(n, {}).get("median_ms", 0.0) for k, _, _, n in PARTS[:-1]}
    ms["other"] = max(run["median_ms"] - sum(ms.values()), 0.0)
    return ms


def fig_measured_s(panels, ylabel):
    """ve.fig_measured in seconds: its tick steps stop at 1000, below a chunk's 12 to 16 s in ms."""
    s = cp.ov.ve.fig_measured([(t, [(g, None, [v / 1e3 for v in ms])]) for t, (g, ms) in panels], ylabel,
                              parts=[(lab, c) for _, lab, c, _ in PARTS])
    return s.replace(" ms</text>", " s</text>")


def fig_time_per_chunk():
    """3.2: Thor's first chunk and a later chunk with a full cache, stacked by part."""
    d = results("nvidia-thor")
    runs = {r["case"]: r for r in d["runs"]}
    panels = []
    for case, name in (("first-chunk", "First chunk"), ("later-chunk", "Later chunk")):
        r, ms = runs[case], split(runs[case])
        panels.append((name, ("Thor", [ms[k] for k, _, _, _ in PARTS])))
        print(f"Thor {name}: {r['median_ms']:.0f} ms, p95 {r['p95_ms']:.0f}, n {r['iters']}, peak {r['peak_allocated_bytes'] / 2**30:.2f} GiB,",
              {k: round(v, 1) for k, v in ms.items()})
    return fig_measured_s(panels, "Time per chunk (s)")


def labelled(tl):
    """The part of every kernel: its bench.py label, and kernels without one go with the part before them (the first
    ones with the first labelled part)."""
    key = {n: k for k, _, _, n in PARTS[:-1]}
    cur = key[next(b for b in tl["blocks"] if b)]
    out = []
    for b in tl["blocks"]:
        cur = key.get(b, cur)
        out.append(cur)
    return out


def fig_timelines():
    """3.3: Thor's first chunk and a later chunk with a full cache."""
    figs = []
    for case, name in (("first", "First chunk"), ("later", "Later chunk")):
        rows = [(label, tl, labelled(tl)) for label, tl in cp.ov.ve.load_timelines(RESULTS, f"lingbot-va-{case}-b1") if label == "Thor"]
        classes = [(k, lab, c) for k, lab, c, _ in PARTS[:-1] if any(k in r[2] for r in rows)]
        figs.append(charts.fig_timeline_split(rows, classes))
        for label, tl, cls in rows:                                  # the numbers for the alt text
            ks, span = tl["kernels"], tl["kernels"][-1][0] + tl["kernels"][-1][1]
            sh = [charts.kernel_shares(k, tl["peaks"]) for k in ks]
            for i, what in ((0, "FLOP/s"), (1, "DRAM")):
                vals = [v[i] for v in sh]
                secs = charts.sections(ks, vals, cls, span)
                sec = ", ".join(f"{cls[next(j for j, k in enumerate(ks) if k[0] >= t0)]} {u:.0f}%" for t0, _, u in secs)
                avg = sum((v or 0) * k[1] for v, k in zip(vals, ks)) / span
                print(f"{name} {label}: {span / 1e3:.1f} ms, {what}: {sec}, whole chunk {avg:.0f}%")
            print(f"  kernels busy {100 * sum(k[1] for k in ks) / span:.0f}% of the span")
    return figs


def fig_before_action():
    """3.4: Thor's time per chunk at each position of an episode, stacked by part, against the time the chunk's actions
    last: 0.6 s for the first chunk, 0.8 s for every later one."""
    d = results("nvidia-thor")
    runs = {r["case"]: r for r in d["runs"]}
    rows = [("Chunk 1", runs["first-chunk"], CHUNK_MS["first-chunk"])]
    rows += [(f"Chunk {n}", runs[f"chunk-{n}"], CHUNK_MS["later"]) for n in range(2, 16)]
    rows.append(("Chunk 16 to 20", runs["later-chunk"], CHUNK_MS["later"]))
    left, right, top, bh, gap, w = 200, 190, 70, 18, 6, plot_style.WIDTH
    pw = w - left - right
    vmax = max(r["median_ms"] for _, r, _ in rows) * 1.04
    xs = lambda v: left + v / vmax * pw
    h = top + len(rows) * (bh + gap) + 50
    b = plot_style.legend([(lab, c) for _, lab, c, _ in PARTS], 16, 28)
    y = top
    marks = []
    for name, r, chunk in rows:
        ms = split(r)
        b.append(text(left - 12, y + bh / 2 + 5, name, LABEL, INK, 600, "end"))
        x = left
        for k, _, color, _ in PARTS:
            seg = xs(ms[k]) - left
            if seg > 0:
                b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            x += seg
        total = r["median_ms"]
        b.append(text(x + 8, y + bh / 2 + 5, f"{total / 1e3:.1f} s, ratio {total / chunk:.1f}", LABEL, INK, 700))
        marks.append((xs(chunk), y - gap / 2, y + bh + gap / 2))
        print(f"{name}: {total:.0f} ms over {chunk} ms, ratio {total / chunk:.2f},", {k: round(v) for k, v in ms.items()})
        y += bh + gap
    for cx, y0, y1 in marks:                        # the time the chunk's actions last, drawn over the bars
        b.append(line(cx, y0, cx, y1, INK, 1.6, "4 3"))
    b.append(text(xs(CHUNK_MS["later"]), top - 10, "a chunk lasts 0.8 s, the first 0.6 s", SMALL, MUTED))
    y += 4
    b += [line(left, y, left + pw, y, MUTED), text(left + pw / 2, y + 34, "Time per chunk (s)", SMALL, MUTED, anchor="middle")]
    for v in range(0, int(vmax / 1e3) + 1, 2):
        b.append(text(xs(v * 1e3), y + 16, f"{v}", SMALL, MUTED, anchor="middle"))
    return svg(w, h, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("frame.svg", fig_frame), ("cache.svg", fig_cache), ("transformer.svg", fig_transformer),
                     ("denoising.svg", fig_denoising)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)
    if RESULTS.exists():
        first, later = fig_timelines()
        for name, chart in (("time-per-chunk.svg", fig_time_per_chunk()), ("timeline-first-chunk.svg", first),
                            ("timeline-later-chunk.svg", later), ("before-the-action.svg", fig_before_action())):
            (OUT / name).write_text(chart)
            print("wrote", OUT / name)

if __name__ == "__main__":
    main()
