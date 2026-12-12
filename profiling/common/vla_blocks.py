"""Split one VLA step into vision encoder, language model and action, for the VLA notes.

Every step launches the same kernels in the same order, so the blocks are found by landmarks in that order, in the saved
timeline rows [start_us, dur_us, type, flops, bytes, name]:

    rt1   vision encoder  the new frame through EfficientNet and TokenLearner, up to the shift of the policy state (roll)
          language model  the 11 transformer passes
          action          the output layer, argmax and token write that end each pass
    octo  language model  T5 up to its projection and position embedding, and the transformer with the token assembly
          vision encoder  the CNNs of both cameras up to their last projection and position embedding
          action          the diffusion head, from its first random draw to the end

The OpenVLA and π benches label every kernel themselves, so recorded() only groups those labels.
"""

import json

import charts
from op_class import busy_union_us
from plot_style import BLOCKS, GPUS

PARTS = [(lab, c) for _, lab, c in BLOCKS[:3]]


def is_gemm(k):
    return k[2] == "matmul"


def rt1(tl):
    ks = tl["kernels"]
    norms = [i for i, k in enumerate(ks) if "layer_norm" in k[5]]
    assert len(norms) == 1 + 11 * 8 * 2, "expected TokenLearner's LayerNorm and 2 per layer in 11 passes of 8 layers"
    roll = next(i for i, k in enumerate(ks) if "roll_cuda" in k[5])
    out = ["vision" if i < roll else "language" for i in range(len(ks))]
    for p in range(11):
        i = norms[(p + 1) * 16] + 1                          # after the pass's last LayerNorm: feed-forward, residual add
        while is_gemm(ks[i]):
            i += 1
        while not is_gemm(ks[i]):
            i += 1
        j = next(n for n in range(i, len(ks)) if "ArgMax" in ks[n][5])
        assert j - i <= 4, "the output layer should run right before the argmax"
        out[i:j + 2] = ["action"] * len(out[i:j + 2])         # output layer, argmax and the write of the token
    return out


def octo(tl):
    ks = tl["kernels"]
    norms = [i for i, k in enumerate(ks) if "layer_norm" in k[5]]
    assert len(norms) == 85, "expected 25 LayerNorms in the transformer and 60 in the head"
    conv = next(i for i, k in enumerate(ks) if k[2] == "conv")
    t5 = max(i for i in range(conv) if is_gemm(ks[i])) + 2                  # T5's projection, then its position embedding
    cnn = max(i for i in range(norms[0]) if is_gemm(ks[i])) + 3             # the last camera's projection, then the same
    head = next(i for i, k in enumerate(ks) if i > norms[24] and "distribution" in k[5])
    return ["language" if i < t5 else "vision" if i < cnn else "language" if i < head else "action" for i in range(len(ks))]


def recorded(tl):
    """The labels bench.py recorded: the prefill and the decode steps are the language model, and the few kernels without a
    label go with the one before them."""
    group = {"vision": "vision", "prefill": "language", "decode": "language", "action": "action"}
    out = []
    for b in tl["blocks"]:
        out.append(group[b] if b else out[-1] if out else "vision")
    return out


def block_ms(tl, find, step_ms):
    """ms per block and with no kernel running: kernel time scaled to the union of kernel intervals, against step_ms."""
    ks, names = tl["kernels"], find(tl)
    busy = busy_union_us([(k[0], k[1]) for k in ks]) / 1e3
    scale = busy / sum(k[1] for k in ks)
    out = {b: scale * sum(k[1] for k, n in zip(ks, names) if n == b) for b, _, _ in BLOCKS[:3]}
    out["idle"] = max(step_ms - busy, 0)
    return out


def scaled(ms, split):
    """A measured step time split over the three blocks in proportion to their kernel time, for the roofline bars."""
    v = [split[b] for b, _, _ in BLOCKS[:3]]
    return [ms * x / sum(v) for x in v]


def section3(ve, results, case, find, title, flops, nbytes, zoom, timeline_gpus=None, roofline=True):
    """[(file name, SVG)]: the step's roofline against its measured time, and its timeline, both by block.
    ve is the Vision Encoders plot script, which holds the roofline bars every note shares. timeline_gpus and
    roofline as in section3_pair."""
    tls = ve.load_timelines(results, case)
    split = {label: block_ms(tl, find, tl["checks"]["timed_graph_median_ms"]) for label, tl in tls}
    bars = []
    for slug, label, _ in GPUS:
        if label not in split:
            continue
        runs = json.loads((results / slug / f"{slug}.json").read_text())["model"]["runs"]
        ms = next(r["median_ms"] for r in runs if r["mode"] == "graph" and r.get("schedule", "released") == "released")
        roof = ve.floor_ms(flops, nbytes, dict(tls)[label]["peaks"])
        bars.append((label, roof, scaled(ms, split[label])))
        print(f"{title}, {label}: roofline {roof:.2f} ms, measured {ms:.2f} ms ({ms / roof:.1f}x),",
              [round(v, 2) for v in bars[-1][2]], {k: round(v, 2) for k, v in split[label].items()})
    times = (ve.fig_roofline_bars([(title, bars)], "Time per step (ms)", parts=PARTS) if roofline else
             ve.fig_measured([(title, bars)], "Time per step (ms)", parts=PARTS))
    return [("ideal-vs-measured.svg", times),
            ("timeline.svg", charts.fig_timeline_split([(label, tl, find(tl)) for label, tl in tls
                                                        if not timeline_gpus or label in timeline_gpus], BLOCKS[:3]))]


def section3_pair(ve, results, models, timeline_gpus=None, roofline=True):
    """section3() for a note with two models, on one time axis: [(file name, SVG)].
    models: [(key, title, phases, zoom)]. phases are section 2's (FLOPs, bytes), and a step's roofline time is the sum over
    them. zoom(timeline) gives the enlarged window. timeline_gpus, GPU labels, limits the timelines to those GPUs.
    roofline=False draws only the measured times, one group per model."""
    panels, figs = [], []
    for key, title, phases, zoom in models:
        tls, bars = ve.load_timelines(results, f"{key}-b1"), []
        split = {label: block_ms(tl, recorded, tl["checks"]["timed_graph_median_ms"]) for label, tl in tls}
        for slug, label, _ in GPUS:
            if label not in split:
                continue
            runs = json.loads((results / slug / f"{slug}.json").read_text())["models"][key]["runs"]
            ms = next(r["median_ms"] for r in runs if r["mode"] == "graph")
            roof = sum(ve.floor_ms(f, b, dict(tls)[label]["peaks"]) for f, b in phases)
            bars.append((label, roof, scaled(ms, split[label])))
            print(f"{title}, {label}: roofline {roof:.1f} ms, measured {ms:.1f} ms ({ms / roof:.2f}x),",
                  [round(v, 2) for v in bars[-1][2]], {k: round(v, 2) for k, v in split[label].items()})
        panels.append((title, bars))
        figs.append((f"timeline-{key}.svg", charts.fig_timeline_split([(label, tl, recorded(tl)) for label, tl in tls
                                                                                if not timeline_gpus or label in timeline_gpus], BLOCKS[:3])))
    if roofline:
        times = ve.fig_roofline_bars(panels, "Time per step (ms)", pw=380, parts=PARTS)
    else:
        times = ve.fig_measured(panels, "Time per step (ms)", parts=PARTS)
    return [("ideal-vs-measured.svg", times), *figs]

