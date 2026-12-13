"""Chart builders shared by every post's plot_results.py. Each returns an SVG string in the series' look.

    fig_stacked             horizontal stacked bars in ms (time per op class or per model block)
    fig_timeline            one step as kernel bars coloured by op class or model block, optional zoom
    fig_util_panels         grouped bars per component: % peak FLOP/s, % peak DRAM bandwidth, SM busy
    fig_latency             every timed step's latency against its index
"""

import statistics

from plot_style import HEADING, LABEL, SMALL, WIDTH, COLOR, GRID, INK, METRICS, MUTED, legend, line, svg, text, years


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
    left, right, top, bh, gap, w = 170, 96, 66, 26, 12, WIDTH
    pw = w - left - right
    vmax = max(sum(v for v in r.values()) for _, r in rows)
    h = top + len(rows) * (bh + gap) + 46 + (20 if title else 0)
    b = legend([(lab, c) for _, lab, c in items], left, 28)
    y = top
    if title:
        b.append(text(16, y + 4, title, LABEL, INK, 700))
        y += 20
    for lab, r in rows:
        b.append(text(left - 12, y + bh / 2 + 4.5, lab, HEADING, INK, 700, "end"))
        x = left
        for key, _, color in items:
            seg = r.get(key, 0) / vmax * pw
            if seg <= 0:
                continue
            b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.5, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            if seg > 38:
                b.append(text(x + seg / 2, y + bh / 2 + 4.5, _fmt(r[key]), SMALL, "#ffffff" if color not in ("#cbd5e1", "#94a3b8") else INK, 600, "middle"))
            x += seg
        b.append(text(x + 8, y + bh / 2 + 4.5, f"{_fmt(sum(r.values()))} ms", LABEL, INK, 700))
        y += bh + gap
    b += [line(left, y + 2, left + pw, y + 2, MUTED), text(left, y + 18, "0", SMALL, MUTED, anchor="middle"),
          text(left + pw, y + 18, _fmt(vmax), SMALL, MUTED, anchor="middle"), text(left + pw / 2, y + 34, xlabel, SMALL, MUTED, anchor="middle")]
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
    left, right, w = 184, 96, WIDTH
    pw = w - left - right
    sh, zh, gap, top = 30, 110, 84, 84 if section_avg else 72
    h = top + len(rows) * (sh + 34 + (zh + 34 if zoom else 0) + gap) - gap + 30
    b = legend([(lab, c) for k, lab, c in classes], left, 28)
    b.append(text(w - right + 14, top - 8, "Average", SMALL, MUTED))
    y = top
    for label, tl, cls in rows:
        ks, peaks = tl["kernels"], tl["peaks"]
        span = ks[-1][0] + ks[-1][1]
        utils = [kernel_util(k, peaks) for k in ks]
        avg = sum((u or 0) * k[1] for u, k in zip(utils, ks)) / span
        xs = lambda t: left + t / span * pw
        if section_avg:
            for t0, t1, u in sections(ks, utils, cls, span):
                b.append(text(xs((t0 + t1) / 2), y - 8, f"{u:.0f}%", LABEL, INK, 700, "middle"))
        b.append(text(16, y + 12, label, HEADING, INK, 700))
        b.append(text(16, y + 31, f"{span / 1e3:.1f} ms, {len(ks):,} kernels", SMALL, MUTED))
        b.append(line(left, y + sh, left + pw, y + sh, MUTED))
        strip = merged(ks, utils, cls, 0.6 * span / pw) if len(ks) > 5000 else [(k[0], k[1], u, c) for k, u, c in zip(ks, utils, cls)]
        for t0, d, u, c in strip:
            x0, kw = xs(t0), max(xs(t0 + d) - xs(t0), 0.3)
            hh = sh * (u if u is not None else 6) / 100
            b.append(f'<rect x="{x0:.2f}" y="{y}" width="{kw:.2f}" height="{sh}" fill="{COLOR[c]}" opacity="0.14"/>')
            b.append(f'<rect x="{x0:.2f}" y="{y + sh - hh:.2f}" width="{kw:.2f}" height="{hh:.2f}" fill="{COLOR[c] if u is not None else GRID}"/>')
        b += [text(left, y + sh + 16, "0", SMALL, MUTED, anchor="middle"),
              text(left + pw, y + sh + 16, f"{span / 1e3:.1f} ms", SMALL, MUTED, anchor="middle"),
              text(w - right + 14, y + sh, f"{avg:.0f}%", LABEL, INK, 700)]
        y += sh + 34
        if zoom:
            b0, b1, zlabel = zoom(ks)
            zy = y
            zs = lambda t: left + (t - b0) / (b1 - b0) * pw
            b += [line(xs(b0), zy - 30, left, zy - 4, MUTED, 0.8, "3 3"), line(xs(b1), zy - 30, left + pw, zy - 4, MUTED, 0.8, "3 3")]
            for v in (0, 50, 100):
                yy = zy + zh - v / 100 * zh
                b += [line(left, yy, left + pw, yy, GRID), text(left - 8, yy + 4, f"{v}%", SMALL, MUTED, anchor="end")]
            for k, u, c in zip(ks, utils, cls):
                if k[0] < b0 or k[0] >= b1:
                    continue
                x0, kw = zs(k[0]), max(zs(min(k[0] + k[1], b1)) - zs(k[0]) - 0.4, 0.6)
                hh = zh * (u if u is not None else 6) / 100
                b.append(f'<rect x="{x0:.2f}" y="{zy}" width="{kw:.2f}" height="{zh}" fill="{COLOR[c]}" opacity="0.14"/>')
                b.append(f'<rect x="{x0:.2f}" y="{zy + zh - hh:.2f}" width="{kw:.2f}" height="{hh:.2f}" fill="{COLOR[c] if u is not None else GRID}"/>')
            b += [text(left, zy + zh + 18, "0", SMALL, MUTED, anchor="middle"),
                  text(left + pw, zy + zh + 18, f"{b1 - b0:.0f} µs, {zlabel}", SMALL, MUTED, anchor="end")]
            y = zy + zh + 34
        y += gap
    return svg(w, h, b)


def kernel_shares(k, peaks):
    """(% of peak FLOP/s, % of peak DRAM bandwidth) of one kernel, each capped at 100%. (None, None) if unknown."""
    start, dur, kind, flops, nbytes, name = k[:6]
    if flops is None or dur <= 0 or "gather" in name or "indexSelect" in name:
        return None, None
    s = dur * 1e-6
    return min(100.0, 100 * flops / s / peaks["flops"]), min(100.0, 100 * nbytes / s / peaks["bandwidth"])


def _known(ks, vals, cls, span, min_known):
    """For unknown=: the averages of fig_timeline_split over the kernels with an estimate only. Each section's average,
    and the whole step's, where gaps count as zero, are given only where at least min_known of the kernel time has one."""
    out = []
    for c in set(cls):
        runs = []
        for k, v, cc in zip(ks, vals, cls):
            if cc != c:
                continue
            if not runs or k[0] - runs[-1][1] > 0.03 * span:
                runs.append([k[0], k[0], 0.0, 0.0, 0.0])
            runs[-1][1] = k[0] + k[1]
            runs[-1][4] += k[1]
            if v is not None:
                runs[-1][2] += v * k[1]
                runs[-1][3] += k[1]
        out += [(t0, t1, ud / d) for t0, t1, ud, d, tot in runs if t1 - t0 > 0.02 * span and d >= min_known * tot]
    busy = sum(k[1] for k in ks)
    known = sum(k[1] for k, v in zip(ks, vals) if v is not None)
    avg = sum(v * k[1] for k, v in zip(ks, vals) if v is not None) / (span - busy + known) if known >= min_known * busy else None
    return sorted(out), avg


def _merged_known(ks, vals, cls, min_us):
    """For unknown=: (start, duration, average share of the kernels with an estimate, class, fraction of kernel time without
    one) bars, with runs of one class shorter than min_us joined into one bar."""
    out = []
    for k, v, c in zip(ks, vals, cls):
        if not (out and out[-1][3] == c and k[0] + k[1] - out[-1][0] < min_us):
            out.append([k[0], 0.0, 0.0, c, 0.0, 0.0])               # start, duration, share x known time, class, known, unknown
        o = out[-1]
        o[1] = k[0] + k[1] - o[0]
        if v is None:
            o[5] += k[1]
        else:
            o[2] += v * k[1]
            o[4] += k[1]
    return [(t0, d, vd / kn if kn else 0, c, un / (kn + un) if kn + un else 0) for t0, d, vd, c, kn, un in out]


def fig_timeline_split(rows, classes, section_avg=True, unknown=None, min_known=0.5):
    """fig_timeline with the two shares apart: for each GPU, one strip of every kernel's % of peak FLOP/s and, under it, one
    of its % of peak DRAM bandwidth, coloured by class. Each section shows its average above it, and the whole step's
    average is on the right. rows and classes as in fig_timeline. section_avg=False leaves out the section averages,
    for classes that alternate too often to have sections.
    unknown, a legend label, draws the kernels without an estimate as full-height grey hatching under that label instead
    of as zero, and takes every average over the kernels with an estimate only (see _known). None keeps the default look.
    The axis ends in ms, or in seconds for a span of 10 s or more."""
    left, right, w = 190, 84, WIDTH
    pw = w - left - right
    sh, inner, gap, top = 42, 34, 54, 70
    h = top + len(rows) * (2 * sh + inner + 36 + gap) - gap + 10
    b = legend([(lab, c) for k, lab, c in classes], left, 26)
    b.append(text(w - right + 14, top - 8, "Average", SMALL, MUTED))
    if unknown:
        lx = left + sum(20 + 7.5 * len(lab) + 26 for _, lab, _ in classes)
        b = [f'<defs><pattern id="no-estimate" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
             f'<rect width="6" height="6" fill="#f1f5f9"/><line x1="0" y1="0" x2="0" y2="6" stroke="#94a3b8" stroke-width="2"/></pattern></defs>'] + b
        b += [f'<rect x="{lx}" y="15" width="14" height="14" rx="3" fill="url(#no-estimate)" stroke="#94a3b8"/>', text(lx + 20, 26.5, unknown, 13)]

    def strip(ks, vals, cls, xs, y, span):
        known = _known(ks, vals, cls, span, min_known) if unknown else None
        for t0, t1, u in ((known[0] if unknown else sections(ks, vals, cls, span)) if section_avg else ()):
            b.append(text(xs((t0 + t1) / 2), y - 6, f"{u:.0f}%", LABEL, INK, 700, "middle"))
        if unknown:
            for t0, d, v, c, nf in _merged_known(ks, vals, cls, 0.6 * span / pw):
                x0, kw = xs(t0), max(xs(t0 + d) - xs(t0), 0.3)
                b.append(f'<rect x="{x0:.2f}" y="{y}" width="{kw:.2f}" height="{sh}" fill="{COLOR[c]}" opacity="0.14"/>')
                if nf:
                    b.append(f'<rect x="{x0:.2f}" y="{y}" width="{kw:.2f}" height="{sh}" fill="url(#no-estimate)" opacity="{nf:.2f}"/>')
                if v:
                    b.append(f'<rect x="{x0:.2f}" y="{y + sh - sh * v / 100:.2f}" width="{kw:.2f}" height="{sh * v / 100:.2f}" fill="{COLOR[c]}"/>')
            b.append(line(left, y + sh, left + pw, y + sh, MUTED))
            b.append(text(w - right + 14, y + sh - 6, "–" if known[1] is None else f"{known[1]:.0f}%", LABEL, INK, 700))
            return known[1]
        bars = merged(ks, vals, cls, 0.6 * span / pw) if len(ks) > 5000 else [(k[0], k[1], v or 0, c) for k, v, c in zip(ks, vals, cls)]
        for t0, d, v, c in bars:
            x0, kw = xs(t0), max(xs(t0 + d) - xs(t0), 0.3)
            b.append(f'<rect x="{x0:.2f}" y="{y}" width="{kw:.2f}" height="{sh}" fill="{COLOR[c]}" opacity="0.14"/>')
            b.append(f'<rect x="{x0:.2f}" y="{y + sh - sh * v / 100:.2f}" width="{kw:.2f}" height="{sh * v / 100:.2f}" fill="{COLOR[c]}"/>')
        b.append(line(left, y + sh, left + pw, y + sh, MUTED))
        avg = sum((v or 0) * k[1] for v, k in zip(vals, ks)) / span
        b.append(text(w - right + 14, y + sh - 6, f"{avg:.0f}%", LABEL, INK, 700))
        return avg

    y = top
    for label, tl, cls in rows:
        ks, peaks = tl["kernels"], tl["peaks"]
        span = ks[-1][0] + ks[-1][1]
        sh_ = [kernel_shares(k, peaks) for k in ks]
        xs = lambda t: left + t / span * pw
        b.append(text(4, y + sh + inner / 2 + 6, label, HEADING, INK, 700))
        b += [text(left - 10, y + sh - 8, "FLOP/s", SMALL, MUTED, 600, "end"), text(left - 10, y + sh + inner + sh - 8, "DRAM", SMALL, MUTED, 600, "end")]
        known = [strip(ks, [v[0] for v in sh_], cls, xs, y, span), strip(ks, [v[1] for v in sh_], cls, xs, y + sh + inner, span)]
        y2 = y + 2 * sh + inner
        avg = known if unknown else [sum((v[i] or 0) * k[1] for v, k in zip(sh_, ks)) for i in (0, 1)]   # the higher whole-step share names the bound
        b += [text(left, y2 + 16, "0", SMALL, MUTED, anchor="middle"), text(left + pw, y2 + 16, f"{span / 1e6:.1f} s" if span >= 1e7 else f"{span / 1e3:.1f} ms", SMALL, MUTED, anchor="middle")]
        if None not in avg:
            b.append(text(4, y + sh + inner / 2 + 28, "Compute-bound" if avg[0] >= avg[1] else "Memory-bound", SMALL, MUTED, 600))
        y = y2 + 36 + gap
    return svg(w, h, b)


def fig_history(kinds, models, first, last):
    """Timeline of the two history notes: dots to scale on one axis, in months after December 2022 from first to last, and a dashed line
    from each to its label, sideways where the labels need more room.
    kinds: {key: (legend label or None, colour, "dot", "square" or "ring")}.
    models: [(name, month, kind, centre of its label, True if above the axis, line 1, line 2)]."""
    h, side, axis = 330, 56, 178
    xs = lambda m: side + (m - first) / (last - first) * (WIDTH - 2 * side)

    def mark(x, y, kind, r):
        _, color, shape = kinds[kind]
        if shape == "square":
            return f'<rect x="{x - r + 1:.1f}" y="{y - r + 1}" width="{2 * r - 2}" height="{2 * r - 2}" rx="2" fill="{color}"/>'
        fill, stroke = ("#ffffff", color) if shape == "ring" else (color, "#ffffff")
        return f'<circle cx="{x:.1f}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'

    b, lx = [], side
    for kind, (lab, _, _) in kinds.items():
        if lab:
            b += [mark(lx + 7, 21, kind, 8), text(lx + 20, 25.5, lab, SMALL)]
            lx += 50 + 8 * len(lab)
    b.append(line(side - 30, axis, WIDTH - side + 10, axis, INK, 1.5))
    b += years(xs, axis, [(xs(m[1]), m[4]) for m in models])
    for name, m, kind, cx, up, *what in models:
        x, color, d = xs(m), kinds[kind][1], -1 if up else 1
        y = axis + (9 * d if sum(o[1] == m for o in models) > 1 else 0)              # two in one month sit above and below the axis
        b.append(f'<path d="M{x:.1f},{y + 10 * d} V{axis + 28 * d} L{cx},{axis + 42 * d} V{axis + 50 * d}" fill="none" stroke="{color}" stroke-width="1.4" stroke-dasharray="3 3"/>')
        b.append(mark(x, y, kind, 8))
        ty = axis - 95 if up else axis + 68
        b += [text(cx, ty, name, LABEL, INK, 700, "middle"), text(cx, ty + 18, what[0], SMALL, MUTED, anchor="middle"), text(cx, ty + 34, what[1], SMALL, MUTED, anchor="middle")]
    return svg(WIDTH, h, b)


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
                b.append(text(x0 - 8, ys(v) + 4, f"{v}%", SMALL, MUTED, anchor="end"))
        for i, (ck, clab) in enumerate(components):
            cx = x0 + i * (cw + cgap)
            for j, (mk, _, color) in enumerate(METRICS):
                v = comp.get(ck, {}).get(mk)
                if v is None:
                    continue
                x = cx + j * (bw + inner)
                b.append(f'<rect x="{x}" y="{ys(v):.1f}" width="{bw}" height="{top + ph - ys(v):.1f}" rx="2" fill="{color}"/>')
                b.append(text(x + bw / 2, ys(v) - 4, f"{v:.0f}", SMALL, INK, 600, "middle"))
            b.append(text(cx + cw / 2, top + ph + 16, clab, SMALL, MUTED, anchor="middle"))
        b.append(text(x0 + (pw - cgap) / 2, top + ph + 40, glab, HEADING, INK, 700, "middle"))
    return svg(w, h, b)


def fig_latency(times_ms, title):
    """Every timed step's latency against its index, with the median as a line."""
    left, top, pw, ph, w = 64, 40, 760, 200, 860
    h = top + ph + 50
    lo, hi = min(times_ms) * 0.95, max(times_ms) * 1.05
    xs = lambda i: left + i / max(len(times_ms) - 1, 1) * pw
    ys = lambda v: top + ph - (v - lo) / (hi - lo) * ph
    med = statistics.median(times_ms)
    b = [text(left, 24, title, LABEL, INK, 700)]
    for v in (lo, med, hi):
        b += [line(left, ys(v), left + pw, ys(v)), text(left - 8, ys(v) + 4, _fmt(v), SMALL, MUTED, anchor="end")]
    b += [f'<circle cx="{xs(i):.1f}" cy="{ys(v):.1f}" r="1.4" fill="#334155"/>' for i, v in enumerate(times_ms)]
    b += [line(left, ys(med), left + pw, ys(med), "#eb6834", 1.4, "5 3"),
          text(left + pw, ys(med) - 5, f"median {_fmt(med)} ms", SMALL, "#eb6834", anchor="end"),
          text(left + pw / 2, top + ph + 30, "Timed step", SMALL, MUTED, anchor="middle")]
    return svg(w, h, b)
