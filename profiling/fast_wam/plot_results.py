"""Draw the figures of the Fast-WAM note.

Writes SVGs to docs/assets/fast-wam/. The diagrams reuse the Cosmos Policy note's helpers and colours, and embed the
photos docs/assets/cosmos-policy/photo-workspace.jpg and photo-wrist.jpg as the two LIBERO cameras.

Usage (from the repo root):  python profiling/fast_wam/plot_results.py
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "fast-wam"
_spec = importlib.util.spec_from_file_location("cp_plot", ROOT / "profiling" / "cosmos_policy" / "plot_results.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
svg, text, line, _arrow, _box, TINT = cp.svg, cp.text, cp.line, cp._arrow, cp._box, cp.TINT
INK, MUTED, LM, ENC, VID, PINK, STATE, ACT, EDGE = cp.INK, cp.MUTED, cp.LM, cp.VAE, cp.VID, cp.PINK, cp.STATE, cp.ACT, cp.EDGE
from plot_style import HEADING, LABEL, LAYER_H, SMALL, STEP_H  # noqa: E402 (common/ is on the path once the script above is loaded)

PHOTOS = ROOT / "docs" / "assets" / "cosmos-policy"


def photo(name, x, y, w, h, cid):
    return cp.wam.photo(PHOTOS / f"photo-{name}.jpg", x, y, w, h, cid)


def rect(x, y, w, h, color, dash=False, rx=4):
    fill = "#ffffff" if dash else TINT[color]
    d = ' stroke-dasharray="5 3"' if dash else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{color}" stroke-width="1.4"{d}/>'


def swatch(b, x, y, color, lab, dash=False):
    """One legend entry. Returns the x after it."""
    b.append(rect(x, y - 11, 14, 14, color, dash, 3))
    b.append(text(x + 20, y + 0.5, lab, SMALL, INK))
    return x + 34 + 7.2 * len(lab)


def fig_frame():
    """Two cameras become one frame, the VAE turns it into one latent frame of 98 tokens, and the tokens each expert reads."""
    W, H = 1000, 510
    b = []
    for k, (name, lab) in enumerate((("workspace", "workspace"), ("wrist", "wrist"))):
        y = 34 + 104 * k
        b.append(photo(name, 20, y, 80, 80, f"cam{k}"))
        b.append(text(60, y + 96, lab, SMALL, MUTED, anchor="middle"))
    b.append(text(60, 22, "224 × 224 each", SMALL, INK, 700, "middle"))
    _arrow(b, 108, 128, 148, 128)
    fx, fy = 154, 88
    b.append(photo("workspace", fx, fy, 80, 80, "f-l"))
    b.append(photo("wrist", fx + 80, fy, 80, 80, "f-r"))
    b += [text(fx + 80, fy - 12, "one frame, 224 × 448", SMALL, INK, 700, "middle"),
          text(fx + 80, fy + 100, "side by side", SMALL, MUTED, anchor="middle")]
    _arrow(b, 322, 128, 350, 128)
    _box(b, 350, 102, 132, STEP_H, ENC, "Wan2.2 VAE", "16× in space")
    _arrow(b, 482, 128, 510, 128)
    cp.frame(b, 518, 100, 56, VID)
    b += [text(546, 182, "1 latent frame", SMALL, INK, 700, "middle"), text(546, 198, "14 × 28 × 48", SMALL, MUTED, anchor="middle")]
    _arrow(b, 584, 128, 612, 128)
    _box(b, 612, 102, 132, STEP_H, VID, "2 × 2 patches", "of the video expert")
    _arrow(b, 744, 128, 772, 128)
    b += [text(780, 124, "98 tokens", LABEL, INK, 700), text(780, 142, "7 × 14, width 3072", SMALL, MUTED)]

    # the tokens each part reads, to one scale
    left, scale, bh = 250, 560 / 326, 34
    b.append(text(20, 292, "Tokens per pass", HEADING, INK, 700))
    rows = (("Video expert", "self-attention", 326), ("Action expert", "self-attention", 380), ("Both experts", "cross-attention", 434))
    for name, note, y in rows:
        b += [text(20, y + 15, name, LABEL, INK, 700), text(20, y + 31, note, SMALL, MUTED)]
    y = rows[0][2]
    b.append(rect(left, y, 98 * scale - 2, bh, VID))
    b.append(text(left + 49 * scale, y + 22, "98", LABEL, INK, 700, "middle"))
    b.append(rect(left + 98 * scale, y, 196 * scale - 2, bh, VID, dash=True))
    b.append(text(left + 196 * scale, y + 22, "196", LABEL, INK, 700, "middle"))
    b.append(text(left + 294 * scale + 12, y + 22, "98, or 294 in IDM", SMALL, INK, 700))
    y = rows[1][2]
    b.append(rect(left, y, 32 * scale - 2, bh, PINK))
    b.append(text(left + 32 * scale + 12, y + 22, "32 actions, which also read the video's keys", SMALL, INK, 700))
    y = rows[2][2]
    b.append(rect(left, y, 128 * scale - 2, bh, LM))
    b.append(text(left + 64 * scale, y + 22, "128", LABEL, INK, 700, "middle"))
    b.append(rect(left + 128 * scale, y, 6, bh, STATE, rx=2))
    b.append(text(left + 128 * scale + 18, y + 22, "128 text + 1 state = 129", SMALL, INK, 700))
    x = left
    for color, lab, dash in ((VID, "current frame", False), (VID, "future frames, IDM only", True), (PINK, "actions", False),
                             (LM, "instruction", False), (STATE, "robot state", False)):
        x = swatch(b, x, 496, color, lab, dash)
    return svg(W, H, b)


def fig_transformer():
    """One of 30 layers: a video and an action expert with their own weights, meeting only in self-attention."""
    W, H = 1000, 436
    rows = (("video", 150, VID, "98 or 294", "width 3072", "3072 → 3 × 3072", "3072 → 3072", "3072 → 14,336 → 3072"),
            ("action", 290, PINK, "32", "width 1024", "1024 → 3 × 3072", "3072 → 1024", "1024 → 4096 → 1024"))
    b = []
    for k in (2, 1):
        b.append(f'<rect x="{140 + 5 * k}" y="{96 + 5 * k}" width="760" height="274" rx="14" fill="none" stroke="{EDGE}" stroke-width="1" opacity="0.6"/>')
    b.append(f'<rect x="140" y="96" width="760" height="274" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(886, 121, "× 30 layers", LABEL, INK, 700, "end"))
    cyv, cya = rows[0][1] + LAYER_H / 2, rows[1][1] + LAYER_H / 2
    # the shared attention spans both rows
    ax, aw = 330, 130
    b.append(f'<rect x="{ax}" y="{rows[0][1]}" width="{aw}" height="{rows[1][1] + LAYER_H - rows[0][1]}" rx="10" fill="#f8fafc" stroke="{INK}" stroke-width="1.6"/>')
    b += [text(ax + aw / 2, (cyv + cya) / 2 - 12, "Shared", LABEL, INK, 700, "middle"),
          text(ax + aw / 2, (cyv + cya) / 2 + 6, "self-attention", LABEL, INK, 700, "middle"),
          text(ax + aw / 2, (cyv + cya) / 2 + 24, "24 heads × 128", SMALL, MUTED, anchor="middle")]
    for name, y, color, ntok, width, qkv, out, mlp in rows:
        cy = y + LAYER_H / 2
        b += [text(70, cy - 4, f"{ntok} tokens", LABEL, INK, 700, "middle"), text(70, cy + 13, width, SMALL, MUTED, anchor="middle")]
        _arrow(b, 124, cy, 160, cy)
        _box(b, 160, y, 150, LAYER_H, color, "Q, K, V", qkv)
        _arrow(b, 310, cy, ax, cy)
        _arrow(b, ax + aw, cy, 480, cy)
        _box(b, 480, y, 110, LAYER_H, color, "Out", out)
        _arrow(b, 590, cy, 610, cy)
        _box(b, 610, y, 110, LAYER_H, color, "Cross-attn", "129 tokens")
        _arrow(b, 720, cy, 734, cy)
        _box(b, 734, y, 156, LAYER_H, color, "MLP", mlp)
        _arrow(b, 890, cy, 916, cy)
        b.append(text(958, cy + 5, "video" if name == "video" else "actions", LABEL, INK, 700, "middle"))
    b += [text(ax + aw / 2, rows[0][1] - 10, "keys and values of both", SMALL, MUTED, anchor="middle")]
    # what feeds the layers from above
    _box(b, 560, 14, 210, 32, LM, "128 text + 1 state tokens")
    _arrow(b, 665, 46, 665, rows[0][1])
    b.append(text(20, 402, "Both rows read the same 129 tokens in cross-attention. Each part follows an adaptive norm set by the noise level", SMALL, MUTED))
    b.append(text(20, 420, "and adds back to its input.", SMALL, MUTED))
    return svg(W, H, b)


def fig_mask():
    """Who attends to whom, queries in rows and keys in columns, drawn to scale for the two modes."""
    W, H = 1000, 470
    b = []

    def matrix(x0, y0, parts, allowed, title, sub):
        s = 300 / 326
        b.extend([text(x0, y0 - 64, title, HEADING, INK, 700), text(x0, y0 - 44, sub, SMALL, MUTED)])
        edges, pos = [], 0
        for n, *_ in parts:
            edges.append(pos)
            pos += n
        for i, (ni, ci, li, di) in enumerate(parts):
            for j, (nj, cj, lj, dj) in enumerate(parts):
                x, y = x0 + edges[j] * s, y0 + edges[i] * s
                if allowed[i][j]:
                    b.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{nj * s - 2:.1f}" height="{ni * s - 2:.1f}" rx="2" fill="{TINT[ci]}" stroke="{ci}" stroke-width="1.2"/>')
                else:
                    b.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{nj * s - 2:.1f}" height="{ni * s - 2:.1f}" rx="2" fill="#ffffff" stroke="{EDGE}" stroke-width="1" stroke-dasharray="3 3"/>')
        for i, (n, c, lab, _d) in enumerate(parts):
            yc = y0 + (edges[i] + n / 2) * s
            b.append(text(x0 - 10, yc + 4, lab, SMALL, INK, 700, "end"))
            xc = x0 + (edges[i] + n / 2) * s
            b.append(f'<text transform="translate({xc:.1f} {y0 - 8}) rotate(-90)" font-size="{SMALL}" fill="{INK}" font-weight="700">{lab}</text>' if n < 40 else
                     text(xc, y0 - 10, lab, SMALL, INK, 700, "middle"))
        return pos * s

    first = ((98, VID, "current 98", ""), (32, PINK, "32", ""))
    matrix(130, 136, first, ((1, 0), (1, 1)), "First frame", "130 tokens")
    idm = ((98, VID, "current 98", ""), (196, VID, "future 196", ""), (32, PINK, "32", ""))
    matrix(590, 136, idm, ((1, 0, 0), (1, 1, 0), (1, 1, 1)), "IDM", "326 tokens")
    b.append(text(20, 30, "Queries in rows, keys in columns", LABEL, INK, 700))
    x = 130
    for color, lab in ((VID, "video attends"), (PINK, "actions attend")):
        x = swatch(b, x, 452, color, lab)
    b.append(f'<rect x="{x}" y="441" width="14" height="14" rx="3" fill="#ffffff" stroke="{EDGE}" stroke-dasharray="3 3"/>')
    b.append(text(x + 20, 452.5, "masked", SMALL, INK))
    b.append(text(130, 310, "The frame never reads the actions, so", SMALL, MUTED))
    b.append(text(130, 326, "its keys and values are computed once.", SMALL, MUTED))
    return svg(W, H, b)


def fig_modes():
    """The passes one call makes in each mode, one box per pass."""
    W, H = 1000, 452
    b = []
    rows = (("First frame", "Fast-WAM", 0, 1, False), ("IDM", "future video, then actions", 10, 1, False),
            ("IDM with video", "IDM, and the future decoded", 10, 1, True))
    for r, (name, note, vsteps, _c, dec) in enumerate(rows):
        y = 44 + 128 * r
        b += [text(20, y - 10, name, HEADING, INK, 700), text(20 + 9.5 * len(name) + 14, y - 10, note, SMALL, MUTED)]
        h = 48
        x = 20
        b.append(rect(x, y, 56, h, LM, rx=6))
        b.append(text(x + 28, y + 29, "T5", LABEL, INK, 700, "middle"))
        x += 64
        b.append(rect(x, y, 70, h, ENC, rx=6))
        b += [text(x + 35, y + 22, "VAE", LABEL, INK, 700, "middle"), text(x + 35, y + 38, "encode", SMALL, MUTED, anchor="middle")]
        x += 78
        if vsteps:
            x0 = x
            for k in range(vsteps):
                b.append(rect(x, y, 22, h, VID, rx=4))
                x += 26
            b.append(text((x0 + x - 4) / 2, y + h + 18, "10 video passes, 294 tokens", SMALL, INK, anchor="middle"))
            x += 4
            b.append(rect(x, y, 36, h, VID, rx=4))
            b.append(text(x + 18, y + 29, "KV", SMALL, INK, 700, "middle"))
            b.append(text(x + 18, y + h + 34, "cache pass", SMALL, MUTED, anchor="middle"))
            x += 44
        else:
            b.append(rect(x, y, 36, h, VID, rx=4))
            b.append(text(x + 18, y + 29, "KV", SMALL, INK, 700, "middle"))
            b.append(text(x + 18, y + h + 18, "1 pass, 98 tokens", SMALL, INK, anchor="middle"))
            x += 44
        x0 = x
        for k in range(10):
            b.append(rect(x, y + 8, 16, h - 16, PINK, rx=3))
            x += 20
        b.append(text((x0 + x - 4) / 2, y + h + 18, "10 action passes", SMALL, INK, anchor="middle"))
        x += 4
        if dec:
            b.append(rect(x, y, 80, h, ENC, rx=6))
            b += [text(x + 40, y + 22, "VAE", LABEL, INK, 700, "middle"), text(x + 40, y + 38, "decode", SMALL, MUTED, anchor="middle")]
            b.append(text(x + 40, y + h + 18, "9 frames", SMALL, INK, anchor="middle"))
            x += 88
        _arrow(b, x, y + h / 2, x + 24, y + h / 2)
        cp.bars(b, x + 32, y + 4, 12, 80, 40, ACT)
        b.append(text(x + 72, y + h + 18, "32 actions", SMALL, INK, 700, "middle"))
        if dec:
            b.append(text(x + 72, y + h + 34, "and 9 frames", SMALL, INK, 700, "middle"))
    x = 20
    for color, lab in ((LM, "text encoder"), (ENC, "video VAE"), (VID, "video expert pass"), (PINK, "action expert pass")):
        x = swatch(b, x, 432, color, lab)
    return svg(W, H, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("frame.svg", fig_frame), ("transformer.svg", fig_transformer), ("mask.svg", fig_mask), ("modes.svg", fig_modes)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
