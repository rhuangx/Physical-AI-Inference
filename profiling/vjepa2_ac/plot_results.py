"""Draw the figures of the V-JEPA 2-AC note.

Writes SVGs to docs/assets/v-jepa-2-ac/. The diagrams reuse the A History of WAMs note's helpers and colours, and embed the
photos docs/assets/history-of-wams/scene-start.jpg and scene-lift.jpg as the current and the goal image.

Usage (from the repo root):  python profiling/vjepa2_ac/plot_results.py
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "v-jepa-2-ac"
SCENES = ROOT / "docs" / "assets" / "history-of-wams"
_spec = importlib.util.spec_from_file_location("wam_plot", ROOT / "profiling" / "wam_history" / "plot_results.py")
wam = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wam)
svg, text, line, box, path, TINT = wam.svg, wam.text, wam.line, wam.box, wam.path, wam.TINT
INK, MUTED, EDGE, ENC, VID, LM, PINK, STATE, GREEN = wam.INK, wam.MUTED, wam.EDGE, wam.ENC, wam.VID, wam.LM, wam.PINK, wam.STATE, wam.GREEN
from plot_style import HEADING, LABEL, LAYER_H, NAME, SMALL, STEP_H  # noqa: E402 (common/ is on the path once the script above is loaded)
TINT[GREEN] = "#e3f2e3"

# Released sizes (facebookresearch/vjepa2: src/hub/backbones.py, src/models/vision_transformer.py, src/models/ac_predictor.py)
ENC_W, ENC_DEPTH, ENC_HEADS, ENC_MLP = 1408, 40, 22, 6144
PRED_W, PRED_DEPTH, PRED_HEADS, PRED_MLP = 1024, 24, 16, 4096
FRAME_TOKENS = 256                                               # 256 × 256 pixels in patches of 16, one tubelet of 2 frames
STEP_TOKENS = FRAME_TOKENS + 2                                   # plus one action and one state token
SAMPLES, ROUNDS, ELITES, HORIZON = 400, 10, 10, 2                # the released planner's defaults (notebooks/utils/world_model_wrapper.py)


def photo(name, x, y, w, h, cid):
    return wam.photo(SCENES / f"scene-{name}.jpg", x, y, w, h, cid)


def rect(x, y, w, h, color, fill=None, rx=4, dash=False, width=1.4):
    d = ' stroke-dasharray="5 3"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill or TINT[color]}" '
            f'stroke="{color}" stroke-width="{width}"{d}/>')


def chips(b, cx, y, color, n=5):
    """A row of small squares, as in the history diagrams."""
    b += [f'<rect x="{cx - 10 * n + 3 + 20 * t:.1f}" y="{y}" width="14" height="14" rx="4" fill="{color}" '
          f'fill-opacity="{0.2 + 0.15 * t:.2f}" stroke="{color}"/>' for t in range(n)]


def action_bars(b, x, y, w, h):
    """One action of 7 numbers: 3 for the move, 3 for the rotation, held at zero, and 1 for the gripper."""
    heights = (0.7, 0.45, 0.85, 0, 0, 0, 0.6)
    step = w / 7
    for k, v in enumerate(heights):
        bx = x + k * step + 0.15 * step
        if v:
            b.append(rect(bx, y + h - v * h, 0.7 * step, v * h, GREEN, rx=2, width=1.2))
        else:
            b.append(line(bx, y + h, bx + 0.7 * step, y + h, GREEN, 2))


def fig_one_step():
    """Inputs, the frozen encoder, the CEM planner around the predictor, and the one action it returns."""
    b = [f'<rect x="222" y="14" width="558" height="352" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
         text(501, 42, "V-JEPA 2-AC", NAME, INK, 800, "middle"), text(501, 62, "1.3B parameters", SMALL, MUTED, anchor="middle")]
    b += [text(105, 40, "Current image", HEADING, INK, 700, "middle"), photo("start", 20, 50, 170, 86, "now"),
          text(105, 166, "Goal image", HEADING, INK, 700, "middle"), photo("lift", 20, 176, 170, 86, "goal"),
          text(105, 300, "Robot state", HEADING, INK, 700, "middle"),
          f'<rect x="20" y="310" width="170" height="36" rx="10" fill="#ffffff" stroke="{STATE}" stroke-width="1.6"/>',
          text(105, 332.5, "position, rotation, gripper", SMALL, MUTED, anchor="middle")]
    path(b, [(190, 93), (212, 93), (212, 175), (236, 175)])
    path(b, [(190, 219), (236, 219)])
    box(b, 236, 150, 110, 100, ENC, "ViT-g", "1.0B, frozen")
    # the goal's embedding goes over the top to the score
    path(b, [(291, 150), (291, 84), (701, 84), (701, 160)])
    b.append(text(640, 78, "goal embedding", SMALL, MUTED, anchor="middle"))
    path(b, [(346, 200), (380, 200)])
    b.append(f'<path d="M190,328 H364 V200" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    # the planner
    b += [f'<rect x="380" y="96" width="384" height="214" rx="10" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.6"/>',
          text(396, 122, "Cross-Entropy Method", HEADING, INK, 700), text(396, 142, f"{ROUNDS} rounds of {SAMPLES} candidates, {HORIZON} steps each", SMALL, MUTED)]
    parts = ((PINK, "Sample", ""), (VID, "Predictor", ""), (LM, "Score", "L1 to the goal"))
    w, gap, x0 = 108, 20, 392
    for k, (color, title, sub) in enumerate(parts):
        x = x0 + (w + gap) * k
        b += [f'<rect x="{x}" y="160" width="{w}" height="80" rx="8" fill="#ffffff" stroke="{color}" stroke-width="1.4"/>',
              text(x + w / 2, 182, title, LABEL, INK, 700, "middle")]
        if sub:
            b.append(text(x + w / 2, 230, sub, SMALL, MUTED, anchor="middle"))
        chips(b, x + w / 2, 193, color, 4)
        if k:
            path(b, [(x - gap, 200), (x, 200)])
    xs, xe = x0 + w / 2, x0 + 2 * (w + gap) + w / 2
    path(b, [(xe, 240), (xe, 264), (xs, 264), (xs, 240)], dash=True)
    b.append(text((xs + xe) / 2, 288, "keep the best 10, move the Gaussian, repeat", SMALL, INK, 600, "middle"))
    # the action
    path(b, [(764, 200), (812, 200)])
    b += [text(901, 150, "Next action", HEADING, INK, 700, "middle"),
          f'<rect x="812" y="166" width="178" height="68" rx="10" fill="#ffffff" stroke="{GREEN}" stroke-width="1.6"/>',
          text(901, 254, "the first of 2 planned", SMALL, MUTED, anchor="middle")]
    action_bars(b, 828, 178, 146, 42)
    return svg(1000, 380, b)


def grid(b, x, y, n, size, color):
    cell = size / n
    for r in range(n):
        for c in range(n):
            b.append(f'<rect x="{x + c * cell:.1f}" y="{y + r * cell:.1f}" width="{cell - 0.8:.1f}" height="{cell - 0.8:.1f}" '
                     f'fill="{color}" opacity="{0.25 + 0.5 * ((r * 7 + c * 3) % 5) / 4:.2f}"/>')
    b.append(f'<rect x="{x - 1}" y="{y - 1}" width="{size + 1.2:.1f}" height="{size + 1.2:.1f}" fill="none" stroke="{color}" stroke-width="1.2"/>')


def token_row(b, x, y, h, scale, frames, dash_from=None):
    """One step's tokens per frame, to scale: an action, a state and 256 frame tokens. The 1-token parts get a minimum width."""
    for f in range(frames):
        dash = dash_from is not None and f >= dash_from
        for n, color in ((1, PINK), (1, STATE), (FRAME_TOKENS, VID)):
            w = max(n * scale, 7)
            b.append(rect(x, y, w - 1.5, h, color, "#ffffff" if dash and color == VID else None, 2 if n == 1 else 4, dash and color == VID))
            if n == FRAME_TOKENS:
                b.append(text(x + w / 2, y + h / 2 + 5, "256" if not dash else "256, predicted", SMALL, INK, 700, "middle"))
            x += w
    return x


def fig_tokens():
    """An image becomes 256 embeddings, and one predictor step reads 258 tokens: an action, a state and the 256."""
    b = [photo("start", 20, 40, 110, 110, "cam"), text(75, 170, "256 × 256 pixels", SMALL, MUTED, anchor="middle"),
         text(75, 26, "Camera image", LABEL, INK, 700, "middle")]
    path(b, [(138, 95), (168, 95)])
    for k in (1, 0):
        b.append(photo("start", 176 + 10 * k, 46 + 10 * k, 92, 92, f"rep{k}"))
    b += [text(227, 26, "Repeated", LABEL, INK, 700, "middle"), text(227, 170, "2 frames, one tubelet", SMALL, MUTED, anchor="middle")]
    path(b, [(290, 95), (320, 95)])
    grid(b, 328, 41, 16, 108, ENC)
    b += [text(382, 26, "Patches", LABEL, INK, 700, "middle"), text(382, 170, "2 × 16 × 16 pixels each", SMALL, MUTED, anchor="middle")]
    path(b, [(444, 95), (474, 95)])
    box(b, 474, 66, 120, STEP_H + 6, ENC, "ViT-g", "40 blocks")
    path(b, [(594, 95), (624, 95)])
    for k in (2, 1, 0):
        b.append(rect(632 + 6 * k, 52 + 6 * k, 140, 78, VID, rx=6))
    b += [text(702, 88, "256 tokens", LABEL, INK, 700, "middle"), text(702, 106, "width 1408", SMALL, MUTED, anchor="middle"),
          text(800, 80, "the same for", SMALL, MUTED), text(800, 96, "the goal image", SMALL, MUTED)]
    # what one predictor step reads, to scale
    x0, scale, h = 20, 2.6, 34
    b.append(line(20, 196, 980, 196, "#e2e8f0"))
    b.append(text(x0, 228, "Step 1", LABEL, INK, 700))
    b.append(text(x0 + 56, 228, "per candidate, its first action", SMALL, MUTED))
    end = token_row(b, x0, 242, h, scale, 1)
    b.append(text(end + 12, 264, f"= {STEP_TOKENS} tokens of width 1024", SMALL, INK, 700))
    b.append(text(x0, 312, "Step 2", LABEL, INK, 700))
    b.append(text(x0 + 56, 312, "its second action, the whole sequence again", SMALL, MUTED))
    scale2 = 1.4
    end = token_row(b, x0, 326, h, scale2, 2, dash_from=1)
    b.append(text(end + 12, 348, f"= {2 * STEP_TOKENS} tokens", SMALL, INK, 700))
    x = x0
    for color, lab, dash in ((PINK, "action, 7 numbers", False), (STATE, "robot state, 7 numbers", False), (VID, "frame embedding", False),
                             (VID, "predicted embedding", True)):
        b.append(rect(x, 384, 14, 14, color, "#ffffff" if dash else None, 3, dash, 1.2))
        b.append(text(x + 20, 396, lab, SMALL, INK))
        x += 34 + 7.0 * len(lab)
    b.append(text(x0, 424, f"× {SAMPLES} candidates per batch: {SAMPLES * STEP_TOKENS:,}, then {SAMPLES * 2 * STEP_TOKENS:,} tokens", SMALL, MUTED))
    return svg(1000, 440, b)


def block_row(b, cy, x, parts, norm="LayerNorm"):
    """Pre-norm residual parts: a norm, the part, and an add with its skip line. parts: [(label, note, colour)]. Returns the x after."""
    for label, note, color in parts:
        b.append(f'<rect x="{x}" y="{cy - 44}" width="26" height="88" rx="6" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(f'<text transform="translate({x + 17} {cy}) rotate(-90)" font-size="{SMALL}" fill="{MUTED}" text-anchor="middle">{norm}</text>')
        path(b, [(x + 26, cy), (x + 42, cy)])
        box(b, x + 42, cy - LAYER_H / 2, 170, LAYER_H, color, label, note)
        add = x + 242
        path(b, [(x + 212, cy), (add - 10, cy)])
        b += [f'<circle cx="{add}" cy="{cy}" r="10" fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>', text(add, cy + 5, "+", LABEL, INK, 700, "middle"),
              f'<path d="M{x - 12},{cy} L{x - 12},{cy - 56} L{add},{cy - 56} L{add},{cy - 10}" fill="none" stroke="{MUTED}" stroke-width="1.2"/>']
        x = add + 10
        if label != parts[-1][0]:
            path(b, [(x, cy), (x + 26, cy)])
            x += 26
    return x


def fig_encoder():
    """ViT-g: a patch embedding, then 40 pre-norm blocks of attention and MLP, then a final norm."""
    W, H, cy = 1000, 270, 160
    b = [text(20, cy - 4, "Two frames", LABEL, INK, 700), text(20, cy + 13, "256 × 256", SMALL, MUTED)]
    path(b, [(108, cy), (126, cy)])
    box(b, 126, cy - LAYER_H / 2, 112, LAYER_H, ENC, "Patches", "→ 256 × 1408")
    path(b, [(238, cy), (268, cy)])
    for k in (2, 1):
        b.append(f'<rect x="{268 + 5 * k}" y="{70 + 5 * k}" width="570" height="170" rx="14" fill="none" stroke="{ENC}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="268" y="70" width="570" height="170" rx="14" fill="#ffffff" stroke="{ENC}" stroke-width="1.6"/>')
    b.append(text(824, 94, f"× {ENC_DEPTH} blocks", LABEL, INK, 700, "end"))
    b.append(line(268, cy, 296, cy, INK, 1.6))
    x = block_row(b, cy, 296, (("Self-attention", f"{ENC_HEADS} heads × 64, 3D RoPE", ENC), ("MLP", f"1408 → {ENC_MLP:,} → 1408", ENC)))
    path(b, [(x, cy), (876, cy)])
    b += [text(930, cy - 4, "256 tokens", LABEL, INK, 700, "middle"), text(930, cy + 13, "width 1408", SMALL, MUTED, anchor="middle"),
          text(930, cy + 30, "after a norm", SMALL, MUTED, anchor="middle")]
    b.append(text(268, 40, "every token attends to all 256", SMALL, MUTED))
    return svg(W, H, b)


def fig_predictor():
    """The predictor: three inputs mapped to width 1024, 24 blocks with a block-causal mask, then back to 1408."""
    W, H, cy = 1000, 330, 196
    b = []
    rows = ((92, PINK, "Action", "7 numbers", "7 → 1024"), (196, VID, "Frame", "256 × 1408", "1408 → 1024"), (300, STATE, "State", "7 numbers", "7 → 1024"))
    for y, color, title, note, lin in rows:
        b += [text(20, y - 4, title, LABEL, INK, 700), text(20, y + 13, note, SMALL, MUTED)]
        path(b, [(104, y), (120, y)])
        box(b, 120, y - 24, 106, 48, color if color != STATE else STATE, "Linear", lin)
        if y != cy:
            b.append(f'<path d="M226,{y} H246 V{cy + (-8 if y < cy else 8)}" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    path(b, [(226, cy), (262, cy)])
    # the blocks
    for k in (2, 1):
        b.append(f'<rect x="{262 + 5 * k}" y="{106 + 5 * k}" width="570" height="170" rx="14" fill="none" stroke="{VID}" stroke-width="1" opacity="0.5"/>')
    b.append(f'<rect x="262" y="106" width="570" height="170" rx="14" fill="#ffffff" stroke="{VID}" stroke-width="1.6"/>')
    b.append(text(818, 130, f"× {PRED_DEPTH} blocks", LABEL, INK, 700, "end"))
    b.append(line(262, cy, 290, cy, INK, 1.6))
    x = block_row(b, cy, 290, (("Self-attention", f"{PRED_HEADS} heads × 64", VID), ("MLP", f"1024 → {PRED_MLP:,} → 1024", VID)))
    path(b, [(x, cy), (852, cy)])
    box(b, 852, cy - 36, 134, 72, VID, "Keep 256", "norm, 1024 → 1408")
    b += [text(919, cy + 64, "next frame's", SMALL, INK, 700, "middle"), text(919, cy + 80, "embedding", SMALL, INK, 700, "middle")]
    path(b, [(919, cy + 36), (919, cy + 50)])
    b.append(text(262, 40, f"{STEP_TOKENS} tokens of width 1024, block-causal mask", SMALL, MUTED))
    return svg(W, H, b)


def fig_rollout():
    """Two steps of a rollout: each step runs the predictor over the whole sequence so far, with no cache, and the
    pose is updated on the CPU in between. On the right, the block-causal mask for two steps."""
    W, H = 1000, 240
    b = []
    scale, h = 0.95, 30
    for k, (y, frames) in enumerate(((60, 1), (170, 2))):
        b.append(text(20, y - 14, f"Step {k + 1}", LABEL, INK, 700))
        b.append(text(84, y - 14, f"{frames * STEP_TOKENS} tokens in, {'the first action' if frames == 1 else 'all of step 1 again plus the second action'}", SMALL, MUTED))
        end = token_row(b, 20, y, h, scale, frames, dash_from=1)
        path(b, [(end + 6, y + h / 2), (end + 30, y + h / 2)])
        box(b, end + 30, y - 4, 112, h + 8, VID, "Predictor")
        path(b, [(end + 142, y + h / 2), (end + 166, y + h / 2)])
        b.append(rect(end + 166, y, FRAME_TOKENS * scale * 0.5, h, VID, "#ffffff", 4, True))
        b.append(text(end + 166 + FRAME_TOKENS * scale * 0.25, y + h / 2 + 5, f"frame {k + 2}", SMALL, INK, 700, "middle"))
    # block-causal mask for two steps
    mx, my, ms = 846, 60, 120
    b.append(text(mx + ms / 2, 36, "Block-causal mask", LABEL, INK, 700, "middle"))
    for r in range(2):
        for c in range(2):
            on = c <= r
            b.append(rect(mx + c * ms / 2, my + r * ms / 2, ms / 2 - 3, ms / 2 - 3, VID, None if on else "#ffffff", 4, not on, 1.2))
    b += [text(mx + ms / 2, my + ms + 22, "each step sees itself", SMALL, MUTED, anchor="middle"),
          text(mx + ms / 2, my + ms + 38, "and the steps before", SMALL, MUTED, anchor="middle"),
          text(mx - 8, my + ms / 4 + 5, "1", SMALL, MUTED, anchor="end"), text(mx - 8, my + 3 * ms / 4 + 5, "2", SMALL, MUTED, anchor="end")]
    return svg(W, H, b)


def fig_cem():
    """One planning call: encode, then 10 rounds of sample, predict in one batch, score and refit, then act and plan again."""
    W, H = 1000, 334
    b = []
    box(b, 20, 60, 130, 60, ENC, "ViT-g", "current image, once")
    path(b, [(150, 90), (186, 90)])
    b += [f'<rect x="186" y="20" width="620" height="236" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
          text(206, 46, f"× {ROUNDS} rounds", HEADING, INK, 700)]
    # the Gaussian over the 4 sampled numbers
    gx, gy = 206, 66
    b.append(f'<rect x="{gx}" y="{gy}" width="150" height="104" rx="10" fill="{TINT[PINK]}" stroke="{PINK}" stroke-width="1.6"/>')
    b.append(text(gx + 75, gy + 22, "Gaussian", LABEL, INK, 700, "middle"))
    for k, lab in enumerate(("x", "y", "z", "grip")):
        cx = gx + 24 + 34 * k
        pts = " ".join(f"{cx - 14 + i * 2:.1f},{gy + 72 - 24 * 2.718 ** (-((i - 7) / 3) ** 2):.1f}" for i in range(15))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{PINK}" stroke-width="1.6"/>')
        b.append(text(cx, gy + 92, lab, SMALL, MUTED, anchor="middle"))
    path(b, [(356, 118), (384, 118)])
    # the candidates
    b.append(text(456, 66, f"{SAMPLES} × {HORIZON} actions", LABEL, INK, 700, "middle"))
    for k in range(10):
        y = 78 + 9 * k
        b.append(rect(392, y, 128, 6, PINK, rx=2, width=1))
    path(b, [(528, 118), (556, 118)])
    box(b, 556, 88, 108, 60, VID, "Predictor", f"{SAMPLES} at once")
    b.append(text(610, 166, f"{HORIZON} steps", SMALL, MUTED, anchor="middle"))
    path(b, [(664, 118), (692, 118)])
    box(b, 692, 88, 100, 60, LM, "L1 score", "to the goal")
    # refit and loop back
    path(b, [(742, 148), (742, 212), (281, 212), (281, 170)], dash=True)
    b.append(text(512, 236, f"the best {ELITES} pull the Gaussian's mean and spread toward them", SMALL, INK, 600, "middle"))
    # the result
    path(b, [(806, 118), (836, 118)])
    b += [text(912, 60, "The mean of step 1", LABEL, INK, 700, "middle"),
          f'<rect x="836" y="76" width="152" height="68" rx="10" fill="#ffffff" stroke="{GREEN}" stroke-width="1.6"/>']
    action_bars(b, 850, 88, 124, 44)
    b.append(text(912, 166, "the robot runs it", SMALL, MUTED, anchor="middle"))
    # what that adds up to
    y = 290
    b.append(text(20, y, "One planning call", LABEL, INK, 700))
    x = 170
    b.append(rect(x, y - 16, 14, 24, ENC, rx=3))
    x += 20
    step1 = 72 * 163.8 / (163.8 + 340.8)                         # each round's two steps, to scale (section 2.1)
    for k in range(ROUNDS):
        b.append(rect(x, y - 16, step1, 24, VID, rx=3))
        b.append(rect(x + step1, y - 16, 72 - step1, 24, VID, rx=3))
        x += 76
    b.append(text(170, y + 30, f"1 encoder pass, then {ROUNDS} rounds of 2 predictor passes, {SAMPLES} × {STEP_TOKENS} and {SAMPLES} × {2 * STEP_TOKENS} tokens.", SMALL, MUTED))
    return svg(W, H, b)


# ---------------------------------------------------------------- section 3

import json  # noqa: E402

_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
import charts  # noqa: E402 (common/ is on the path once the scripts above are loaded)
import plot_style  # noqa: E402

RESULTS = ROOT / "results" / "v-jepa-2-ac"
CASE = "vjepa2-ac-b1"
# A call's parts, coloured as in the diagrams: the encoder purple, the predictor's two steps teal, the second darker.
# Each key lists bench.py's parts it adds up. The pose update runs on the CPU and goes with the rest of the call.
PARTS = [("encoder", "ViT-g encoder", ENC, ("ViT-g encoder",)), ("step1", "Predictor step 1", VID, ("predictor step 1",)),
         ("step2", "Predictor step 2", "#0a5f66", ("predictor step 2",)), ("other", "Pose update and other", EDGE, ("pose update",))]
plot_style.COLOR.update({k: c for k, _, c, _ in PARTS})
ACTION_S = 0.25                                             # one action is the change between two frames at 4 frames per second


def results():
    """[(GPU label, the planning-call run)] for every GPU with results."""
    out = []
    for slug, label, _ in plot_style.GPUS:
        path = RESULTS / slug / f"{slug}.json"
        if path.exists():
            out.append((label, next(r for r in json.loads(path.read_text())["runs"] if r["case"] == "planning-call")))
    return out


def split(run):
    """s per part of one timed call: each part's CUDA-event time per call, and the rest of the call with the pose update."""
    ms = {k: sum(run["stages"].get(n, {}).get("median_ms", 0.0) for n in names) for k, _, _, names in PARTS[:-1]}
    ms["other"] = run["median_ms"] - sum(ms.values())
    return {k: v / 1e3 for k, v in ms.items()}


def in_seconds(chart):
    """The shared bar chart writes ms after each total. These bars are in seconds."""
    return chart.replace(" ms</text>", " s</text>")


def fig_measured():
    """3.2: each GPU's measured call, stacked by part."""
    bars = []
    for label, r in results():
        s = split(r)
        bars.append((label, None, [s[k] for k, _, _, _ in PARTS]))
        print(f"{label}: {r['median_ms'] / 1e3:.1f} s (p95 {r['p95_ms'] / 1e3:.1f}), peak {r['peak_allocated_bytes'] / 2**30:.2f} GiB,",
              {k: round(v, 2) for k, v in s.items()})
    return in_seconds(ve.fig_measured([("V-JEPA 2-AC, one planning call", bars)], "Time per planning call (s)",
                                      parts=[(lab, c) for _, lab, c, _ in PARTS]))


def labelled(tl):
    """The part of every kernel: the innermost bench.py label, and kernels without one go with the part before them."""
    merge = {n: k for k, _, _, names in PARTS for n in names}
    out, cur = [], "encoder"
    for b in tl["blocks"]:
        cur = merge.get(b, cur)
        out.append(cur)
    return out


def fig_timeline():
    """3.3: one call on Thor. The numbers for the alt text and the RTX 4090's averages are printed."""
    rows = []
    for label, tl in ve.load_timelines(RESULTS, CASE):
        cls = labelled(tl)
        ks, span = tl["kernels"], tl["kernels"][-1][0] + tl["kernels"][-1][1]
        for i, what in ((0, "FLOP/s"), (1, "DRAM")):
            vals = [charts.kernel_shares(k, tl["peaks"])[i] or 0 for k in ks]
            per = {c: sum(v * k[1] for v, k, cc in zip(vals, ks, cls) if cc == c) / sum(k[1] for k, cc in zip(ks, cls) if cc == c) for c in set(cls)}
            avg = sum(v * k[1] for v, k in zip(vals, ks)) / span
            print(f"{label} {span / 1e6:.1f} s, {len(ks):,} kernels, {what}:", {c: f"{u:.0f}%" for c, u in per.items()}, f"whole call {avg:.0f}%")
        if label == "Thor":
            rows.append((label, tl, cls, span))
    label, tl, cls, span = rows[0]
    # The 20 predictor sections all average the same, so only the whole call's average is written.
    chart = charts.fig_timeline_split([(label, tl, cls)], [(k, lab, c) for k, lab, c, _ in PARTS], section_avg=False)
    return chart.replace(f">{span / 1e3:.1f} ms<", f">{span / 1e6:.1f} s<")       # a call is minutes long


def fig_before_action():
    """3.4: each GPU's planning call, stacked by part, against the 0.25 s one action spans."""
    groups = results()
    left, right, top, bh, gap, w = 220, 190, 70, 26, 10, plot_style.WIDTH
    pw = w - left - right
    vmax = max(r["median_ms"] for _, r in groups) / 1e3 * 1.04
    xs = lambda v: left + v / vmax * pw
    b = plot_style.legend([(lab, c) for _, lab, c, _ in PARTS], left, 28)
    y = top
    for label, r in groups:
        s = split(r)
        b.append(text(left - 12, y + bh / 2 + 5, label, HEADING, INK, 700, "end"))
        x = left
        for k, _, color, _ in PARTS:
            seg = xs(s[k]) - left
            if seg > 0:
                b.append(f'<rect x="{x:.1f}" y="{y}" width="{max(seg - 1.2, 0.5):.1f}" height="{bh}" rx="3" fill="{color}"/>')
            x += seg
        total = r["median_ms"] / 1e3
        b.append(text(x + 8, y + bh / 2 + 5, f"{total:.{0 if total >= 99.5 else 1}f} s, ratio {total / ACTION_S:,.0f}", LABEL, INK, 700))
        print(f"{label}: {total:.1f} s per action, ratio {total / ACTION_S:.0f}")
        y += bh + gap
    cx = xs(ACTION_S)
    b += [line(cx, top - 24, cx, y, MUTED, 1.4, "5 4"), text(cx + 6, top - 10, "an action spans 0.25 s", SMALL, MUTED)]
    b += [line(left, y, left + pw, y, MUTED), text(left + pw / 2, y + 34, "Time per planning call, one action (s)", SMALL, MUTED, anchor="middle")]
    for v in range(0, int(vmax) + 1, 100):
        b.append(text(xs(v), y + 16, f"{v}", SMALL, MUTED, anchor="middle"))
    return svg(w, y + 46, b)


FIGS = [("one-step", fig_one_step), ("tokens", fig_tokens), ("encoder", fig_encoder), ("predictor", fig_predictor),
        ("rollout", fig_rollout), ("cem", fig_cem)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS:
        (OUT / f"{name}.svg").write_text(fn())
        print("wrote", OUT / f"{name}.svg")
    if RESULTS.exists():
        for name, fn in (("ideal-vs-measured", fig_measured), ("timeline", fig_timeline), ("before-the-action", fig_before_action)):
            (OUT / f"{name}.svg").write_text(fn())
            print("wrote", OUT / f"{name}.svg")


if __name__ == "__main__":
    main()
