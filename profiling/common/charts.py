"""Chart builders shared by every post's plot_results.py. Each returns an SVG string in the series' look.

    fig_stacked             horizontal stacked bars in ms (time per op class or per model block)
    fig_timeline            one step as kernel bars coloured by op class, optional shaded block regions and zoom
    fig_util_panels         grouped bars per component: % peak FLOP/s, % peak DRAM bandwidth, SM busy
    fig_roofline            log-log roofline with measured points and hollow predicted points
    fig_latency             every timed step's latency against its index
"""

import math
import statistics

from plot_style import (GRID, INK, METRICS, MUTED, OP_COLOR, legend, line, svg, text)


def _fmt(v, unit=""):
    if v >= 100:
        s = f"{v:.0f}"
    elif v >= 10:
        s = f"{v:.1f}".rstrip("0").rstrip(".")
    else:
        s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s + unit


def fig_stacked(rows, items, xlabel="Time per step (ms)", title=None):
    """rows: [(label, {key: ms})], items: [(key, legend label, colour)]. One horizontal stacked bar per row."""
    left, right, top, bh, gap, w = 150, 90, 66, 26, 12, 900
    pw = w - left - right
    vmax = max(sum(v for v in r.values()) for _, r in rows)
    h = top + len(rows) * (bh + gap) + 46 + (20 if title else 0)
    b = legend([(lab, c) for _, lab, c in items], left, 28)
    y = top
    if title:
        b.append(text(16, y + 4, title, 13, INK, 700))
        y += 20
    for lab, r in rows:
        b.append(text(left - 12, y + bh / 2 + 4.5, lab, 13, MUTED, anchor="end"))
        x = left
        for key, _, color in items:
            seg = r.get(key, 0) / vmax * pw
            if seg <= 0:
                continue
            b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.5, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            if seg > 38:
                b.append(text(x + seg / 2, y + bh / 2 + 4.5, _fmt(r[key]), 11.5, "#ffffff" if color not in ("#cbd5e1", "#94a3b8") else INK, 600, "middle"))
            x += seg
        b.append(text(x + 8, y + bh / 2 + 4.5, f"{_fmt(sum(r.values()))} ms", 12.5, INK, 700))
        y += bh + gap
    b += [line(left, y + 2, left + pw, y + 2, MUTED), text(left, y + 18, "0", 11, MUTED, anchor="middle"),
          text(left + pw, y + 18, _fmt(vmax), 11, MUTED, anchor="middle"), text(left + pw / 2, y + 34, xlabel, 12, MUTED, anchor="middle")]
    return svg(w, h, b)


def kernel_util(k, peaks):
    """Share of peak FLOP/s or DRAM bandwidth, whichever is higher, capped at 100%. None if unknown."""
    start, dur, kind, flops, nbytes, name = k[:6]
    if flops is None or dur <= 0 or "gather" in name or "indexSelect" in name:
        return None
    s = dur * 1e-6
    return min(100.0, 100 * max(flops / s / peaks["flops"], nbytes / s / peaks["bandwidth"]))


def fig_timeline(rows, classes, zoom=None, blocks=None, block_items=None):
    """rows: [(GPU label, timeline dict, [op class per kernel], [block per kernel] or None)].
    Each kernel is a bar as long as it ran and as tall as its share of peak, coloured by op class. Gaps are time
    with no kernel running. zoom(kernels) -> (start, end) enlarges one window under each strip. blocks shades the
    strip by model block when block lists are given."""
    left, right, w = 150, 90, 900
    pw = w - left - right
    sh, zh, gap, top = 30, 110, 84, 72
    h = top + len(rows) * (sh + 34 + (zh + 34 if zoom else 0) + gap) - gap + 30
    b = legend([(lab, c) for k, lab, c in classes], left, 28)
    if block_items:
        b += legend([(lab, c) for _, lab, c in block_items], left, 50)
        top += 22
        h += 22
    b.append(text(w - right + 14, top - 8, "Average", 12, MUTED))
    y = top
    for label, tl, cls, blk in rows:
        ks, peaks = tl["kernels"], tl["peaks"]
        span = ks[-1][0] + ks[-1][1]
        utils = [kernel_util(k, peaks) for k in ks]
        avg = sum((u or 0) * k[1] for u, k in zip(utils, ks)) / span
        xs = lambda t: left + t / span * pw
        b.append(text(16, y + 12, label, 14, INK, 700))
        b.append(text(16, y + 30, f"{span / 1e3:.1f} ms, {len(ks):,} kernels", 12, MUTED))
        if blk and block_items:
            colors = {k: c for k, _, c in block_items}
            i = 0
            while i < len(ks):
                j = i
                while j + 1 < len(ks) and blk[j + 1] == blk[i]:
                    j += 1
                x0, x1 = xs(ks[i][0]), xs(ks[j][0] + ks[j][1])
                b.append(f'<rect x="{x0:.2f}" y="{y - 8}" width="{max(x1 - x0, 0.5):.2f}" height="5" fill="{colors.get(blk[i], MUTED)}"/>')
                i = j + 1
        b.append(line(left, y + sh, left + pw, y + sh, MUTED))
        for k, u, c in zip(ks, utils, cls):
            x0, kw = xs(k[0]), max(xs(k[0] + k[1]) - xs(k[0]), 0.3)
            hh = sh * (u if u is not None else 6) / 100
            b.append(f'<rect x="{x0:.2f}" y="{y}" width="{kw:.2f}" height="{sh}" fill="{OP_COLOR[c]}" opacity="0.14"/>')
            b.append(f'<rect x="{x0:.2f}" y="{y + sh - hh:.2f}" width="{kw:.2f}" height="{hh:.2f}" fill="{OP_COLOR[c] if u is not None else GRID}"/>')
        b += [text(left, y + sh + 14, "0", 11, MUTED, anchor="middle"),
              text(left + pw, y + sh + 14, f"{span / 1e3:.1f} ms", 11, MUTED, anchor="middle"),
              text(w - right + 14, y + sh, f"{avg:.0f}%", 15, INK, 700)]
        y += sh + 34
        if zoom:
            b0, b1, zlabel = zoom(ks)
            zy = y
            zs = lambda t: left + (t - b0) / (b1 - b0) * pw
            b += [line(xs(b0), zy - 30, left, zy - 4, MUTED, 0.8, "3 3"), line(xs(b1), zy - 30, left + pw, zy - 4, MUTED, 0.8, "3 3")]
            for v in (0, 50, 100):
                yy = zy + zh - v / 100 * zh
                b += [line(left, yy, left + pw, yy, GRID), text(left - 8, yy + 4, f"{v}%", 11, MUTED, anchor="end")]
            for k, u, c in zip(ks, utils, cls):
                if k[0] < b0 or k[0] >= b1:
                    continue
                x0, kw = zs(k[0]), max(zs(min(k[0] + k[1], b1)) - zs(k[0]) - 0.4, 0.6)
                hh = zh * (u if u is not None else 6) / 100
                b.append(f'<rect x="{x0:.2f}" y="{zy}" width="{kw:.2f}" height="{zh}" fill="{OP_COLOR[c]}" opacity="0.14"/>')
                b.append(f'<rect x="{x0:.2f}" y="{zy + zh - hh:.2f}" width="{kw:.2f}" height="{hh:.2f}" fill="{OP_COLOR[c] if u is not None else GRID}"/>')
            b += [text(left, zy + zh + 16, "0", 11, MUTED, anchor="middle"),
                  text(left + pw, zy + zh + 16, f"{b1 - b0:.0f} µs, {zlabel}", 11, MUTED, anchor="end")]
            y = zy + zh + 34
        y += gap
    return svg(w, h, b)


def fig_util_panels(panels, components):
    """panels: [(GPU label, {component: {metric: pct}})], components: [(key, label)]. Grouped bars, one panel per GPU."""
    bw, inner, cgap, left, top, ph = 16, 3, 28, 56, 70, 180
    cw = len(METRICS) * (bw + inner) - inner
    pw = len(components) * (cw + cgap)
    pgap = 50
    w = left + len(panels) * pw + (len(panels) - 1) * pgap + 30
    h = top + ph + 74
    b = legend([(lab, c) for _, lab, c in METRICS], left, 28)
    ys = lambda v: top + ph - min(v, 100) / 100 * ph
    for p, (glab, comp) in enumerate(panels):
        x0 = left + p * (pw + pgap)
        for v in (0, 25, 50, 75, 100):
            b += [line(x0, ys(v), x0 + pw - cgap, ys(v))]
            if p == 0:
                b.append(text(x0 - 8, ys(v) + 4, f"{v}%", 11, MUTED, anchor="end"))
        for i, (ck, clab) in enumerate(components):
            cx = x0 + i * (cw + cgap)
            for j, (mk, _, color) in enumerate(METRICS):
                v = comp.get(ck, {}).get(mk)
                if v is None:
                    continue
                x = cx + j * (bw + inner)
                b.append(f'<rect x="{x}" y="{ys(v):.1f}" width="{bw}" height="{top + ph - ys(v):.1f}" rx="2" fill="{color}"/>')
                b.append(text(x + bw / 2, ys(v) - 4, f"{v:.0f}", 9.5, INK, 600, "middle"))
            b.append(text(cx + cw / 2, top + ph + 16, clab, 10.5, MUTED, anchor="middle"))
        b.append(text(x0 + (pw - cgap) / 2, top + ph + 40, glab, 12.5, INK, 700, "middle"))
    return svg(w, h, b)


def fig_roofline(peaks, points, xlabel="Arithmetic intensity (FLOP/byte)"):
    """peaks: (FLOP/s, bytes/s). points: [(label, intensity, FLOP/s, colour, hollow)]. Log-log, 0.1 to 1000 FLOP/byte."""
    left, top, pw, ph, w = 70, 40, 560, 300, 820
    h = top + ph + 60
    xlo, xhi = -1, 3
    fl = [p[2] for p in points] + [peaks[0]]
    ylo, yhi = math.floor(math.log10(min(fl) * 0.5)), math.ceil(math.log10(peaks[0] * 1.5))
    xs = lambda i: left + (math.log10(i) - xlo) / (xhi - xlo) * pw
    ys = lambda f: top + ph - (math.log10(f) - ylo) / (yhi - ylo) * ph
    b = []
    for e in range(xlo, xhi + 1):
        b += [line(xs(10 ** e), top, xs(10 ** e), top + ph), text(xs(10 ** e), top + ph + 16, _fmt(10 ** e), 11, MUTED, anchor="middle")]
    for e in range(ylo, yhi + 1):
        b += [line(left, ys(10 ** e), left + pw, ys(10 ** e)), text(left - 8, ys(10 ** e) + 4, _fmt(10 ** e / 1e12), 11, MUTED, anchor="end")]
    ridge = peaks[0] / peaks[1]
    pts = [(10 ** xlo, 10 ** xlo * peaks[1]), (ridge, peaks[0]), (10 ** xhi, peaks[0])]
    b.append('<polyline fill="none" stroke="#0f172a" stroke-width="2" points="' + " ".join(f"{xs(i):.1f},{ys(max(f, 10 ** ylo)):.1f}" for i, f in pts) + '"/>')
    b.append(text(xs(ridge) + 6, ys(peaks[0]) - 8, f"ridge {ridge:.0f} FLOP/byte", 11, MUTED))
    for lab, inten, f, color, hollow in points:
        fill = "#ffffff" if hollow else color
        b.append(f'<circle cx="{xs(inten):.1f}" cy="{ys(f):.1f}" r="6" fill="{fill}" stroke="{color}" stroke-width="2"/>')
        b.append(text(xs(inten) + 10, ys(f) + 4, lab, 11.5, INK))
    b += [text(left + pw / 2, top + ph + 38, xlabel, 12, MUTED, anchor="middle"),
          f'<text transform="translate(20 {top + ph / 2}) rotate(-90)" font-size="12" fill="{MUTED}" text-anchor="middle">TFLOP/s</text>']
    return svg(w, h, b)


def fig_latency(times_ms, title):
    """Every timed step's latency against its index, with the median as a line."""
    left, top, pw, ph, w = 64, 40, 760, 200, 860
    h = top + ph + 50
    lo, hi = min(times_ms) * 0.95, max(times_ms) * 1.05
    xs = lambda i: left + i / max(len(times_ms) - 1, 1) * pw
    ys = lambda v: top + ph - (v - lo) / (hi - lo) * ph
    med = statistics.median(times_ms)
    b = [text(left, 24, title, 13, INK, 700)]
    for v in (lo, med, hi):
        b += [line(left, ys(v), left + pw, ys(v)), text(left - 8, ys(v) + 4, _fmt(v), 11, MUTED, anchor="end")]
    b += [f'<circle cx="{xs(i):.1f}" cy="{ys(v):.1f}" r="1.4" fill="#334155"/>' for i, v in enumerate(times_ms)]
    b += [line(left, ys(med), left + pw, ys(med), "#eb6834", 1.4, "5 3"),
          text(left + pw, ys(med) - 5, f"median {_fmt(med)} ms", 11, "#eb6834", anchor="end"),
          text(left + pw / 2, top + ph + 30, "Timed step", 12, MUTED, anchor="middle")]
    return svg(w, h, b)
