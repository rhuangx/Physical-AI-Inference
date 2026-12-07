"""Chart builders shared by every post's plot_results.py. Each returns an SVG string in the series' look.

    fig_stacked             horizontal stacked bars in ms (time per op class or per model block)
    fig_timeline            one step as kernel bars coloured by op class or model block, optional zoom
    fig_util_panels         grouped bars per component: % peak FLOP/s, % peak DRAM bandwidth, SM busy
    fig_latency             every timed step's latency against its index
"""

import statistics

from plot_style import COLOR, GRID, INK, METRICS, MUTED, legend, line, svg, text


def _fmt(v, unit=""):
    if v >= 100:
        s = f"{v:.0f}"
    elif v >= 10:
        s = f"{v:.1f}".rstrip("0").rstrip(".")
    else:
        s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s + unit


def fig_stacked(rows, items, xlabel="Time per step (ms)", title=None, vmax=None):
    """rows: [(label, {key: ms})], items: [(key, legend label, colour)]. One horizontal stacked bar per row.
    vmax: the time at the right end of the axis, to share it between charts."""
    left, right, top, bh, gap, w = 150, 90, 66, 26, 12, 900
    pw = w - left - right
    vmax = vmax or max(sum(v for v in r.values()) for _, r in rows)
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


def merged(ks, utils, cls, min_us):
    """(start, duration, utilization, class) bars, with runs of one class shorter than min_us joined into one bar at their
    average. Keeps the file small when a step has far more kernels than the strip has pixels."""
    out = []
    for k, u, c in zip(ks, utils, cls):
        if out and out[-1][3] == c and k[0] + k[1] - out[-1][0] < min_us:
            t0, d, v, _ = out[-1]
            dur = k[0] + k[1] - t0
            out[-1] = (t0, dur, (v * d + (u or 0) * k[1]) / dur, c)
        else:
            out.append((k[0], k[1], u or 0, c))
    return out


def sections(ks, utils, cls, span):
    """[(start, end, average utilization)] of each stretch of one class. Interruptions under 3% of the step do not
    split a stretch, and stretches under 2% are left out, since a label would not fit."""
    out = []
    for c in set(cls):
        runs = []
        for k, u, cc in zip(ks, utils, cls):
            if cc != c:
                continue
            if not runs or k[0] - runs[-1][1] > 0.03 * span:
                runs.append([k[0], k[0], 0.0, 0.0])
            runs[-1][1] = k[0] + k[1]
            runs[-1][2] += (u or 0) * k[1]
            runs[-1][3] += k[1]
        out += [(t0, t1, ud / d) for t0, t1, ud, d in runs if t1 - t0 > 0.02 * span]
    return sorted(out)


def fig_timeline(rows, classes, zoom=None, section_avg=False):
    """rows: [(GPU label, timeline dict, [op class or model block per kernel])], classes: [(key, legend label, colour)].
    Each kernel is a bar as long as it ran and as tall as its share of peak, coloured by its class. Gaps are time
    with no kernel running. zoom(kernels) -> (start, end, label) enlarges one window under each strip.
    section_avg writes each section's average over its own kernels above the middle of the section."""
    left, right, w = 150, 90, 900
    pw = w - left - right
    sh, zh, gap, top = 30, 110, 84, 84 if section_avg else 72
    h = top + len(rows) * (sh + 34 + (zh + 34 if zoom else 0) + gap) - gap + 30
    b = legend([(lab, c) for k, lab, c in classes], left, 28)
    b.append(text(w - right + 14, top - 8, "Average", 12, MUTED))
    y = top
    for label, tl, cls in rows:
        ks, peaks = tl["kernels"], tl["peaks"]
        span = ks[-1][0] + ks[-1][1]
        utils = [kernel_util(k, peaks) for k in ks]
        avg = sum((u or 0) * k[1] for u, k in zip(utils, ks)) / span
        xs = lambda t: left + t / span * pw
        if section_avg:
            for t0, t1, u in sections(ks, utils, cls, span):
                b.append(text(xs((t0 + t1) / 2), y - 8, f"{u:.0f}%", 15, INK, 700, "middle"))
        b.append(text(16, y + 12, label, 14, INK, 700))
        b.append(text(16, y + 30, f"{span / 1e3:.1f} ms, {len(ks):,} kernels", 12 if len(ks) < 10000 else 10.5, MUTED))
        b.append(line(left, y + sh, left + pw, y + sh, MUTED))
        strip = merged(ks, utils, cls, 0.6 * span / pw) if len(ks) > 5000 else [(k[0], k[1], u, c) for k, u, c in zip(ks, utils, cls)]
        for t0, d, u, c in strip:
            x0, kw = xs(t0), max(xs(t0 + d) - xs(t0), 0.3)
            hh = sh * (u if u is not None else 6) / 100
            b.append(f'<rect x="{x0:.2f}" y="{y}" width="{kw:.2f}" height="{sh}" fill="{COLOR[c]}" opacity="0.14"/>')
            b.append(f'<rect x="{x0:.2f}" y="{y + sh - hh:.2f}" width="{kw:.2f}" height="{hh:.2f}" fill="{COLOR[c] if u is not None else GRID}"/>')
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
                b.append(f'<rect x="{x0:.2f}" y="{zy}" width="{kw:.2f}" height="{zh}" fill="{COLOR[c]}" opacity="0.14"/>')
                b.append(f'<rect x="{x0:.2f}" y="{zy + zh - hh:.2f}" width="{kw:.2f}" height="{hh:.2f}" fill="{COLOR[c] if u is not None else GRID}"/>')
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
