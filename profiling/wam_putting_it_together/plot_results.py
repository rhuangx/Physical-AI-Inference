"""Draw the figure of the WAM section's Putting It Together page from the WAM notes' Thor results.

Reads results/<note>/nvidia-thor/nvidia-thor.json for the six WAMs and writes docs/assets/wam-putting-it-together/.
No new measurements: each model's own parts are mapped onto shared categories, and its time per call is set against
how long the actions it returns last.

Usage (from the repo root):  python profiling/wam_putting_it_together/plot_results.py
"""

import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "assets" / "wam-putting-it-together"
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
svg, text, line, legend, INK, MUTED = ve.svg, ve.text, ve.line, ve.charts.legend, ve.INK, ve.MUTED
from plot_style import HEADING, LABEL, SMALL  # noqa: E402 (common/ is on the path once the script above is loaded)

# Shared categories, in stacking order, with the colours the WAM notes use for the same kind of part.
CATS = [("text", "Text encoder", "#eda100"), ("encode", "Image encode", "#6250d6"), ("world", "Video model", "#0e9aa7"),
        ("action", "Action model", "#e87ba4"), ("decode", "Video decode", "#e5484d"), ("search", "Planning search", "#475569"),
        ("other", "Other", "#cbd5e1")]

# (row label, results folder, run case, how long the call's actions last in ms, {stage name: category}).
# Cosmos Policy, DreamZero and Cosmos 3 Edge denoise video and actions in one transformer, so those passes count as
# the video model. Fast-WAM's chunk is the 10 actions the released LIBERO evaluation runs between calls.
MODELS = [
    ("Cosmos Policy", "cosmos-policy", "gpu, 5 steps", 800,
     {"vae_encode": "encode", "dit": "world", "vae_decode": "decode"}),
    ("DreamZero", "dreamzero", "cycle-average", 1600,
     {"umt5-xxl": "text", "VAE encode and CLIP": "encode", "cache update": "world", "denoising": "world"}),
    ("LingBot-VA", "lingbot-va", "later-chunk", 800,
     {"umt5-xxl": "text", "VAE encode": "encode", "cache update": "world", "video": "world", "actions": "action"}),
    ("Fast-WAM, first frame", "fast-wam", "first_frame", 500,
     {"t5": "text", "vae_encode": "encode", "video_cache": "world", "video_denoise": "world", "action": "action",
      "vae_decode": "decode"}),
    ("Fast-WAM, IDM", "fast-wam", "idm", 500,
     {"t5": "text", "vae_encode": "encode", "video_cache": "world", "video_denoise": "world", "action": "action",
      "vae_decode": "decode"}),
    ("V-JEPA 2-AC", "v-jepa-2-ac", "planning-call", 250,
     {"ViT-g encoder": "encode", "predictor step 1": "search", "predictor step 2": "search"}),
    ("Cosmos 3 Edge", "cosmos-3-edge", "call", 2133,
     {"reasoner": "text", "VAE encode": "encode", "generator": "world"}),
]


def thor_rows():
    """[(label, ms per call, {category: ms}, real-time ratio)] from each model's Thor results."""
    rows = []
    for label, note, case, chunk_ms, cats in MODELS:
        d = json.loads((RESULTS / note / "nvidia-thor" / "nvidia-thor.json").read_text())
        run = next(r for r in d["runs"] if r.get("case") == case)
        ms = {k: 0.0 for k, _, _ in CATS}
        for stage, cat in cats.items():
            ms[cat] += run.get("stages", {}).get(stage, {}).get("median_ms", 0.0)
        ms["other"] = max(run["median_ms"] - sum(ms.values()), 0.0)
        rows.append((label, run["median_ms"], ms, run["median_ms"] / chunk_ms))
    return rows


def fig_where_time_goes():
    """Two panels on the same rows, one per model on Thor: left, the call split by category as a share of the call,
    since the calls range over three orders of magnitude. Right, the real-time ratio on a log axis, with a dashed line
    at 1 where a call takes as long as its actions last."""
    rows = thor_rows()
    for label, total, ms, ratio in rows:
        print(f"Thor, {label}: {total:.1f} ms, ratio {ratio:.2f}, " + ", ".join(f"{k} {v:.1f}" for k, v in ms.items() if v))
    left, top, rh, gap = 196, 104, 34, 70
    lw, rw = 330, 300
    x1 = left + lw + gap
    lo, hi = -1, 4                                               # log10 of the ratio axis, 0.1 to 10,000
    xr = lambda v: x1 + (math.log10(v) - lo) / (hi - lo) * rw
    b = legend([(lab, c) for _, lab, c in CATS], 40, 26)
    b += [text(left, top - 18, "Share of the call", HEADING, INK, 700), text(x1, top - 18, "Real-time ratio", HEADING, INK, 700)]
    y = top
    for label, total, ms, ratio in rows:
        cy = y + rh / 2
        b.append(text(left - 12, cy + 5, label, LABEL, INK, 700, "end"))
        x = left
        for k, _, color in CATS:
            seg = ms[k] / total * lw
            if seg > 0.4:
                b.append(f'<rect x="{x:.1f}" y="{y + 6}" width="{max(seg - 1, 0.5):.1f}" height="{rh - 12}" rx="2" fill="{color}"/>')
            x += seg
        keeps = ratio < 1
        b.append(f'<rect x="{x1}" y="{y + 6}" width="{xr(ratio) - x1:.1f}" height="{rh - 12}" rx="2" '
                 f'fill="{"#1baf7a" if keeps else "#94a3b8"}"/>')
        val = f"{ratio:.2f}" if ratio < 10 else f"{ratio:.1f}" if ratio < 100 else f"{ratio:,.0f}"
        b.append(text(max(xr(ratio), xr(1)) + 8, cy + 5, val, SMALL, INK, 700))   # right of the dashed line at 1
        y += rh
    b += [line(left, y + 4, left + lw, y + 4, MUTED), line(x1, y + 4, x1 + rw, y + 4, MUTED)]
    for v in (0, 50, 100):
        b.append(text(left + v / 100 * lw, y + 22, f"{v}%", SMALL, MUTED, anchor="middle"))
    for e in range(lo, hi + 1):
        b.append(text(xr(10 ** e), y + 22, f"{10 ** e:,g}", SMALL, MUTED, anchor="middle"))
    b.append(line(xr(1), top - 4, xr(1), y + 4, INK, 1.2, "5 4"))
    b.append(text(xr(1), y + 42, "time per call / how long its actions last", SMALL, MUTED, anchor="middle"))
    return svg(1000, y + 56, b)


def fig_passes():
    """What one call of each model runs, one box per pass, and the actions that come out, as on the VLA page. Box widths
    count passes, not time: encoders and the video decode are drawn wide, video-model passes narrow and action passes
    thin, so LingBot-VA's 74 passes fit on one row."""
    color = {k: c for k, _, c in CATS}
    width = {"text": 22, "encode": 22, "decode": 22, "world": 7, "action": 2.5, "search": 9}
    # (row, [(category, passes)], note after the passes, actions per call, how long they last)
    rows = [("Cosmos Policy", [("encode", 1), ("world", 5), ("decode", 1)], "", 16, "0.8 s"),
            ("DreamZero", [("text", 1), ("encode", 1), ("world", 18)], "", 24, "1.6 s"),
            ("LingBot-VA", [("encode", 1), ("world", 23), ("action", 51)], "", 16, "0.8 s"),
            ("Fast-WAM, first frame", [("text", 1), ("encode", 1), ("world", 1), ("action", 10)], "", 10, "0.5 s"),
            ("Fast-WAM, IDM", [("text", 1), ("encode", 1), ("world", 11), ("action", 10)], "", 10, "0.5 s"),
            ("V-JEPA 2-AC", [("encode", 1), ("search", 20)], "each of 400 candidates", 1, "0.25 s"),
            ("Cosmos 3 Edge", [("encode", 1), ("world", 8)], "", 32, "2.13 s")]
    left, top, rh, xa = 196, 76, 40, 690
    used = [k for k, _, _ in CATS if any(k == c for _, parts, _, _, _ in rows for c, _ in parts)]
    b = legend([(lab, c) for k, lab, c in CATS if k in used], 40, 24)
    b += [text(left, 60, "Model passes per call", SMALL, MUTED), text(xa, 60, "Actions per call", SMALL, MUTED)]
    for i, (name, parts, note, n, lasts) in enumerate(rows):
        y = top + i * rh
        b.append(text(left - 12, y + 22, name, LABEL, INK, 700, "end"))
        x = left
        for cat, count in parts:
            w = width[cat]
            for _ in range(count):
                b.append(f'<rect x="{x:.1f}" y="{y + 7}" width="{w}" height="22" rx="{min(3, w / 2):.1f}" fill="{color[cat]}"/>')
                x += w + (1.5 if w < 5 else 2.5)
            x += 7
        if note:
            b.append(text(x + 2, y + 22, note, SMALL, MUTED))
        per_row = 16
        for k in range(n):
            b.append(f'<circle cx="{xa + 4 + 8 * (k % per_row):.1f}" cy="{y + (13 if n > per_row else 18) + 9 * (k // per_row)}" r="3" fill="{INK}"/>')
        b.append(text(xa + 8 * per_row + 14, y + 22, f"{n} {'action' if n == 1 else 'actions'}, {lasts}", LABEL, INK, 600))
    return svg(1000, top + len(rows) * rh + 6, b)


# Reported LIBERO success, averaged over its four suites (Spatial, Object, Goal, Long), for the WAMs that report it:
# Cosmos Policy from its checkpoint's card and paper, Fast-WAM's two modes from its checkpoint's card, LingBot-VA's
# reported average. Times per call are this page's Thor measurements.
LIBERO_WAMS = [("Cosmos Policy", "Cosmos Policy", 98.5), ("Fast-WAM, first frame", "Fast-WAM, first frame", 97.75),
               ("Fast-WAM, IDM", "Fast-WAM, IDM", 98.55), ("LingBot-VA", "LingBot-VA", 98.5)]
VLA_MIN_LIBERO = 94                                       # the VLAs that score this high or more on the same benchmark


def vla_points():
    """[(name, Thor ms per step, LIBERO %)] from the VLA summary script, so the points match that page."""
    spec = importlib.util.spec_from_file_location("vla_pit", ROOT / "profiling" / "vla_putting_it_together" / "plot_results.py")
    vp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vp)
    slug = next(g[0] for g in ve.GPUS if g[1] == "Thor")
    return [(name, vp.step_ms(folder, key, slug), lib) for name, folder, _, key, lib in vp.MODELS
            if lib is not None and lib >= VLA_MIN_LIBERO]


def fig_libero():
    """Reported LIBERO success against time per call on Thor, log axis, WAMs as diamonds and VLAs as circles."""
    thor = {label: total for label, total, _, _ in thor_rows()}
    wams = [(name, thor[row], lib) for name, row, lib in LIBERO_WAMS]
    vlas = vla_points()
    for name, ms, lib in wams + vlas:
        print(f"LIBERO {name}: {lib}% at {ms:.1f} ms")
    left, top, pw, ph = 90, 52, 760, 420
    lo, hi, y0, y1 = math.log10(50), math.log10(30000), 94, 99.5
    xs = lambda ms: left + (math.log10(ms) - lo) / (hi - lo) * pw
    ys = lambda v: top + ph - (v - y0) / (y1 - y0) * ph
    wam_c, vla_c = "#0e9aa7", "#94a3b8"
    b = [f'<rect x="{left}" y="18" width="12" height="12" rx="2" transform="rotate(45 {left + 6} 24)" fill="{wam_c}"/>',
         text(left + 20, 29, "WAM", SMALL), f'<circle cx="{left + 86}" cy="24" r="6" fill="{vla_c}"/>', text(left + 98, 29, "VLA", SMALL),
         f'<text transform="translate(28 {top + ph / 2}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">Reported LIBERO success (%)</text>',
         text(left + pw / 2, top + ph + 40, "Time per call on Thor (log scale)", SMALL, MUTED, anchor="middle")]
    for v in (94, 95, 96, 97, 98, 99):
        b += [line(left, ys(v), left + pw, ys(v)), text(left - 8, ys(v) + 4, str(v), SMALL, MUTED, anchor="end")]
    for ms, lab in ((50, "50 ms"), (100, "100 ms"), (300, "300 ms"), (1000, "1 s"), (3000, "3 s"), (10000, "10 s"), (30000, "30 s")):
        b += [line(xs(ms), top, xs(ms), top + ph), text(xs(ms), top + ph + 20, lab, SMALL, MUTED, anchor="middle")]
    place = {"Cosmos Policy": (12, -10, "start"), "Fast-WAM, first frame": (14, 5, "start"), "Fast-WAM, IDM": (-12, -10, "end"),
             "LingBot-VA": (-12, 18, "end"), "π0": (-12, 5, "end"), "π0.5": (12, 10, "start"),
             "OpenVLA-OFT": (0, -14, "middle"), "GR00T N1.7": (0, 26, "middle")}
    halo = lambda t: t.replace("<text ", '<text stroke="#ffffff" stroke-width="4" stroke-linejoin="round" paint-order="stroke" ', 1)
    for name, ms, lib in vlas:
        x, y = xs(ms), ys(lib)
        dx, dy, anc = place.get(name, (12, 5, "start"))
        b += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{vla_c}" stroke="#ffffff" stroke-width="1.5"/>',
              halo(text(x + dx, y + dy, name, LABEL, INK, 600, anc))]
    for name, ms, lib in wams:
        x, y = xs(ms), ys(lib)
        dx, dy, anc = place.get(name, (12, 5, "start"))
        b += [f'<rect x="{x - 6:.1f}" y="{y - 6:.1f}" width="12" height="12" rx="2" transform="rotate(45 {x:.1f} {y:.1f})" '
              f'fill="{wam_c}" stroke="#ffffff" stroke-width="1.5"/>', halo(text(x + dx, y + dy, name, LABEL, INK, 700, anc))]
    return svg(1000, top + ph + 52, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("passes.svg", fig_passes), ("where-time-goes.svg", fig_where_time_goes), ("libero.svg", fig_libero)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
