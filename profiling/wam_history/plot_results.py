"""Draw the figures of the A History of WAMs note.

No measurements: release month, branch and structure of each model, from their papers. The branches follow the survey
World Action Models: The Next Frontier in Embodied AI (arXiv 2605.12090). Writes the taxonomy, the timeline, one diagram per
model and the embedding diagram to docs/assets/history-of-wams/. No paper figure is used. The photos are the scene-*.jpg files there.

Usage (from the repo root):  python profiling/wam_history/plot_results.py
"""

import base64
import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "history-of-wams"
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
svg, text, line, INK, MUTED, GRID = ve.svg, ve.text, ve.line, ve.INK, ve.MUTED, ve.GRID
from plot_style import HEADING, LABEL, NAME, SMALL  # noqa: E402 (common/ is on the path once the script above is loaded)
EDGE = "#94a3b8"
VID, LM, ENC = "#0e9aa7", "#eda100", "#6250d6"                              # video, language, encoders and glue
TINT = {VID: "#dff3f5", LM: "#fdf1d6", ENC: "#ebe8fb"}

FAMILIES = {"cascaded": ("Cascaded: future, then actions", "#6250d6", "dot"), "joint": ("Joint video-action training", "#e87ba4", "dot"),
            "embeddings": ("Predicts embeddings, not video", "#eda100", "dot")}
# (name, months after December 2022, family, centre of its label, above the axis, two lines on what it does)
MODELS = [("UniPi", 1, "cascaded", 84, True, "Generates video,", "then actions"), ("AVDC", 10, "cascaded", 246, False, "Recovers actions", "using optical flow"),
          ("GR-1", 12, "joint", 289, True, "Frame and action", "in one pass"), ("DINO-WM", 23, "embeddings", 436, False, "Plans with predicted", "visual features"),
          ("VPP", 24, "cascaded", 474, True, "Acts on the video", "model's features"), ("UVA", 26, "joint", 566, False, "Can skip the", "video head"),
          ("UWM", 28, "joint", 624, True, "Separate noise levels", "for video and action"), ("V-JEPA 2-AC", 30, "embeddings", 690, False, "Searches for actions", "with embeddings"),
          ("LingBot-VA", 37, "joint", 816, False, "Alternates video", "and actions"),
          ("DreamZero", 38, "joint", 780, True, "Puts real frames", "in its KV cache"), ("Fast-WAM", 39, "joint", 933, False, "Skips future video", "when acting"),
          ("Flash-WAM", 42, "joint", 924, True, "One denoising step", "per stream")]


def head(b, x, y, d, color=INK):
    """Arrow head with its tip at (x, y), pointing r, l, u or d."""
    pts = {"r": ((-10, -5), (0, 0), (-10, 5)), "l": ((10, -5), (0, 0), (10, 5)), "u": ((-5, 10), (0, 0), (5, 10)), "d": ((-5, -10), (0, 0), (5, -10))}[d]
    b.append(f'<polygon points="{" ".join(f"{x + px},{y + py}" for px, py in pts)}" fill="{color}"/>')


def path(b, pts, dash=False, both=False):
    """Arrow along right-angled points."""
    def way(p, q):
        return "r" if q[0] > p[0] else "l" if q[0] < p[0] else "d" if q[1] > p[1] else "u"
    color = EDGE if dash else INK
    d = " ".join(f"{'ML'[i > 0]}{x},{y}" for i, (x, y) in enumerate(pts))
    b.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"{" stroke-dasharray=" + chr(34) + "5 4" + chr(34) if dash else ""}/>')
    head(b, *pts[-1], way(pts[-2], pts[-1]), color)
    if both:
        head(b, *pts[0], way(pts[1], pts[0]), color)


def box(b, x, y, w, h, color, title, sub="", dash=False):
    b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{"#ffffff" if dash else TINT[color]}" stroke="{color}" stroke-width="1.6"'
             f'{" stroke-dasharray=" + chr(34) + "6 4" + chr(34) if dash else ""}/>')
    cy = y + h / 2
    b.append(text(x + w / 2, cy + (-2 if sub else 5), title, LABEL, INK, 700, "middle"))
    if sub:
        b.append(text(x + w / 2, cy + 16, sub, SMALL, MUTED, anchor="middle"))


def photo(path, x, y, w, h, cid, crop="xMidYMid"):
    """An image embedded and clipped to a rounded box, so the SVG stands alone."""
    data = base64.b64encode(path.read_bytes()).decode()
    return (f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/></clipPath>'
            f'<image href="data:image/jpeg;base64,{data}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="{crop} slice" clip-path="url(#{cid})"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="none" stroke="{EDGE}" stroke-width="1.2"/>')


PINK, GREEN = "#e87ba4", "#008300"                                        # the action model and the actions, as in the VLA diagrams
TINT[PINK] = "#fce8f0"


def photo_model(name, size, draw, acts="Actions", views=1):
    """A model laid out like the VLA diagrams: inputs, the model's box, then the actions and the robot carrying them out. draw(b) adds the inside."""
    b = [text(105, 32, "Instruction", HEADING, INK, 700, "middle"), f'<rect x="20" y="42" width="170" height="36" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>',
         text(105, 64.5, "“pick up the apple”", SMALL, MUTED, anchor="middle"), text(105, 118, "Image" if views == 1 else "Images", HEADING, INK, 700, "middle")]
    off = 6 * (views - 1)
    for k in range(views - 1, 0, -1):
        b.append(f'<rect x="{20 + 6 * k}" y="{128 + 6 * k}" width="{170 - off}" height="138" rx="8" fill="#f1f5f9" stroke="{EDGE}" stroke-width="1.2"/>')
    b += [photo(OUT / "scene-start.jpg", 20, 128, 170 - off, 138, "start"),
          f'<rect x="222" y="28" width="558" height="252" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
          text(501, 60, name, NAME, INK, 800, "middle"), text(501, 82, size, SMALL, MUTED, anchor="middle")]
    path(b, [(190, 60), (222, 60)])
    path(b, [(190, 188), (222, 188)])
    draw(b)
    b += [text(901, 40, acts, HEADING, INK, 700, "middle"), f'<rect x="812" y="50" width="178" height="66" rx="10" fill="#ffffff" stroke="{GREEN}" stroke-width="1.6"/>']
    for k, h in enumerate((22, 30, 36, 34, 28, 22, 18, 20, 26, 30)):
        b.append(f'<rect x="{826 + 15.5 * k}" y="{106 - h}" width="10" height="{h}" rx="2" fill="#e3f2e3" stroke="{GREEN}"/>')
    path(b, [(780, 83), (812, 83)])
    path(b, [(901, 116), (901, 134)])
    b.append(photo(ROOT / "docs/assets/history-of-vlas/rt1-robot.jpg", 812, 134, 178, 146, "robot"))
    return svg(1000, 300, b)


def part(b, x, w, color, words, note=""):
    """One part of the model, its name on two lines and a note below."""
    b.append(f'<rect x="{x}" y="140" width="{w}" height="96" rx="10" fill="{TINT[color]}" stroke="{color}" stroke-width="1.6"/>')
    b += [text(x + w / 2, 184 + 19 * k, word, LABEL, INK, 700, "middle") for k, word in enumerate(words)]
    if note:
        b.append(text(x + w / 2, 254, note, SMALL, MUTED, anchor="middle"))


def unipi(b):
    part(b, 238, 94, VID, ("Video", "diffusion"))
    b.append(text(501, 124, "Generated video", LABEL, INK, 700, "middle"))
    for k, step in enumerate(("Reach", "Grasp", "Lift")):
        b += [photo(OUT / f"scene-{step.lower()}.jpg", 364 + 93 * k, 144, 88, 88, step), text(408 + 93 * k, 254, step, SMALL, MUTED, anchor="middle")]
    part(b, 670, 94, PINK, ("Inverse", "dynamics"))
    for x1, x2 in ((332, 360), (642, 670)):
        path(b, [(x1, 188), (x2, 188)])


def vpp(b):
    part(b, 234, 84, VID, ("Video", "diffusion"), "1 pass")
    b.append(text(444, 124, "Predictive feature maps", LABEL, INK, 700, "middle"))
    for k, (cx, cy) in enumerate(((1.8, 4), (3.3, 3.8), (4.8, 3))):                     # a blob that moves from map to map
        x = 344 + 68 * k
        b += [f'<rect x="{x + 3 * d}" y="{157 - 3 * d}" width="60" height="62" rx="6" fill="{"#ffffff" if d == 0 else TINT[VID]}" stroke="{VID}" stroke-width="1.2"/>' for d in (2, 1, 0)]
        for r in range(7):
            for c in range(7):
                o = 0.1 + 0.8 * math.exp(-((c - cx) ** 2 + 0.7 * (r - cy) ** 2) / 2.6)
                b.append(f'<rect x="{x + 5 + 7.3 * c:.1f}" y="{162 + 7.5 * r:.1f}" width="6" height="6" rx="1.2" fill="{VID}" fill-opacity="{o:.2f}"/>')
    part(b, 576, 76, ENC, ("Video", "Former"), "compresses")
    part(b, 682, 84, PINK, ("Diffusion", "policy"), "denoises")
    for x1, x2 in ((318, 341), (549, 576), (652, 682)):
        path(b, [(x1, 188), (x2, 188)])


STATE = "#64748b"
TINT[STATE] = "#eef2f6"


def inputs(b, words, images, state, states="Robot state", views=2, what="arm pose and gripper"):
    """Up to three inputs, each with its encoder (colour, name, note), joined into one arrow. words and state can be None."""
    for y, enc, title, note in ((86, words, "Instruction", "“pick up the apple”"), (300, state, states, what)):
        if enc:
            b += [text(105, y - 28, title, HEADING, INK, 700, "middle"), f'<rect x="20" y="{y - 18}" width="170" height="36" rx="10" fill="#ffffff" stroke="{enc[0]}" stroke-width="1.6"/>',
                  text(105, y + 4.5, note, SMALL, MUTED, anchor="middle"), f'<path d="M354,{y} H374 V192" fill="none" stroke="{INK}" stroke-width="1.6"/>']
    b.append(text(105, 134, "Images", HEADING, INK, 700, "middle"))
    off = 6 * (views - 1)
    b += [f'<rect x="{20 + 6 * k}" y="{144 + 6 * k}" width="{170 - off}" height="90" rx="8" fill="#f1f5f9" stroke="{EDGE}" stroke-width="1.2"/>' for k in range(views - 1, 0, -1)]
    b.append(photo(OUT / "scene-start.jpg", 20, 144, 170 - off, 90, "start", "xMidYMax"))
    for y, enc in ((86, words), (192, images), (300, state)):
        if enc:
            path(b, [(190, y), (236, y)])
            box(b, 236, y - 25, 118, 50, *enc)
    path(b, [(354, 192), (394, 192)])


def fig_gr1():
    """GR-1: three encoders, one causal transformer over the history and two decoders, in the layout of photo_model."""
    b = [f'<rect x="222" y="14" width="558" height="328" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
         text(501, 46, "GR-1", NAME, INK, 800, "middle"), text(501, 68, "195M parameters", SMALL, MUTED, anchor="middle")]
    inputs(b, (LM, "CLIP", "text encoder"), (ENC, "MAE ViT", "and resampler"), (STATE, "Linear layers", "state encoder"), "Robot states", 3)
    b += [f'<rect x="394" y="126" width="184" height="132" rx="10" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.6"/>',
          text(486, 160, "GPT-style transformer", LABEL, INK, 700, "middle"), text(486, 180, "causal, over the history", SMALL, MUTED, anchor="middle")]
    for g in range(3):                                                                   # one group of tokens per timestep
        x = 402 + 53 * g
        b.append(f'<rect x="{x}" y="204" width="49" height="26" rx="6" fill="#ffffff" stroke="{VID}"/>')
        b += [f'<rect x="{x + 4 + 8.5 * k}" y="211" width="7" height="12" rx="2" fill="{c}"/>' for k, c in enumerate((LM, STATE, ENC, VID, PINK))]
    b.append(text(567, 221, "…", LABEL, INK, 700, "middle"))
    for y0, y, color, title, sub, dash in ((160, 122, VID, "Image decoder", "[OBS] tokens", True), (224, 262, PINK, "Action decoder", "[ACT] token", False)):
        path(b, [(578, y0), (598, y0), (598, y), (622, y)], dash)
        box(b, 622, y - 25, 140, 50, color, title, sub, dash)
        path(b, [(762, y), (812, y)], dash)
    b += [text(901, 52, "Future frame", HEADING, INK, 700, "middle"), photo(OUT / "scene-lift.jpg", 812, 62, 178, 110, "future"),
          text(901, 190, "skipped when acting", SMALL, MUTED, anchor="middle"), text(901, 218, "Next action", HEADING, INK, 700, "middle"), f'<rect x="812" y="228" width="178" height="68" rx="10" fill="#ffffff" stroke="{GREEN}" stroke-width="1.6"/>']
    for x, lab, n in ((834, "Arm", 6), (945, "Gripper", 1)):
        b.append(text(x + (14 * n - 4) / 2, 252, lab, SMALL, MUTED, anchor="middle"))
        b += [f'<rect x="{x + 14 * k}" y="263" width="10" height="20" rx="2" fill="#e3f2e3" stroke="{GREEN}"/>' for k in range(n)]
    return svg(1000, 356, b)


def outputs(b, future, n, note, heading=None):
    """The future at the top, as (heading, frames to show, note or None), and a chunk of n actions below."""
    title, frames, optional = future
    b.append(text(901, 52, title, HEADING, INK, 700, "middle"))
    fw = (178 - 6 * (len(frames) - 1)) / len(frames)
    for k, f in enumerate(frames):
        x = 812 + (fw + 6) * k
        if f == "value":
            b += [f'<rect x="{x:.1f}" y="62" width="{fw:.1f}" height="88" rx="8" fill="{TINT[LM]}" stroke="{LM}" stroke-width="1.4"/>',
                  text(x + fw / 2, 102, "Value", LABEL, INK, 700, "middle"), text(x + fw / 2, 121, "of the plan", SMALL, MUTED, anchor="middle")]
        else:
            b.append(photo(OUT / f"scene-{f}.jpg", round(x, 1), 62, round(fw, 1), 88, f))
    if optional:
        b.append(text(901, 170, optional, SMALL, MUTED, anchor="middle"))
    b += [text(901, 210, heading or f"{n} actions", HEADING, INK, 700, "middle"), f'<rect x="812" y="220" width="178" height="68" rx="10" fill="#ffffff" stroke="{GREEN}" stroke-width="1.6"/>',
          text(901, 308, note, SMALL, MUTED, anchor="middle")]
    step = 158 / n
    for k in range(n):
        h = 28 + 10 * math.sin(5.5 * k / n)
        b.append(f'<rect x="{822 + step * (k + 0.15):.1f}" y="{276 - h:.1f}" width="{0.7 * step:.1f}" height="{h:.1f}" rx="{min(2, 0.2 * step):.1f}" fill="{"#e3f2e3" if n < 30 else GREEN}" stroke="{GREEN}" stroke-width="{1 if n < 30 else 0}"/>')


def fig_unified(name, size, encoders, net, steps, parts, gist, future, n, note, views=2, cache=False, state="arm pose and gripper"):
    """One denoiser over several kinds of noisy latents. parts: [(colour, name, note)]. future: (heading, frames to show, note or None)."""
    tall = 14 if cache else 0
    b = [f'<rect x="222" y="14" width="558" height="{328 + tall}" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
         text(501, 46, name, NAME, INK, 800, "middle"), text(501, 68, size, SMALL, MUTED, anchor="middle")]
    inputs(b, *encoders, views=views, what=state)
    b += [f'<rect x="394" y="84" width="370" height="216" rx="10" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.6"/>',
          text(579, 112, net, HEADING, INK, 700, "middle"), text(579, 132, steps, SMALL, MUTED, anchor="middle"), text(579, 278, gist, SMALL, INK, 600, "middle")]
    w = (350 - 10 * (len(parts) - 1)) / len(parts)
    for k, (color, title, sub) in enumerate(parts):
        x = 404 + (w + 10) * k
        b += [f'<rect x="{x:.1f}" y="150" width="{w:.1f}" height="100" rx="8" fill="#ffffff" stroke="{color}" stroke-width="1.4"/>',
              text(x + w / 2, 176, title, LABEL, INK, 700, "middle"), text(x + w / 2, 232, sub, SMALL, MUTED, anchor="middle")]
        b += [f'<rect x="{x + w / 2 - 47 + 20 * t:.1f}" y="192" width="14" height="14" rx="4" fill="{color}" fill-opacity="{0.2 + 0.15 * t:.2f}" stroke="{color}"/>' for t in range(5)]
    if cache:
        b += [f'<rect x="474" y="318" width="210" height="28" rx="8" fill="#f8fafc" stroke="{EDGE}" stroke-width="1.4"/>', text(579, 336.5, "KV cache of past camera frames", SMALL, INK, anchor="middle")]
        path(b, [(579, 318), (579, 300)])
    path(b, [(764, 106), (812, 106)], dash=bool(future[2]))
    path(b, [(764, 254), (812, 254)])
    outputs(b, future, n, note)
    return svg(1000, 356 + tall, b)


UWM = ("UWM", "396M parameters", (None, (ENC, "ResNet-18", "image encoder"), None), "Shared diffusion transformer", "12 layers, 10 denoising steps",
       [(VID, "Noisy video", "its own noise level"), (PINK, "Noisy actions", "its own noise level")], "Either one can be denoised without the other",
       ("Future frames", ("grasp", "lift"), "optional"), 16, "runs 8, then replans")
COSMOS = ("Cosmos Policy", "2B parameters", ((LM, "T5-XXL", "text encoder"), (ENC, "Video VAE", "image encoder"), (STATE, "Rescaled", "to a latent frame")), "Cosmos-Predict2", "5 denoising steps on LIBERO",
          [(PINK, "Actions", "one chunk"), (VID, "Future state", "image, state"), (LM, "Value", "expected return")], "All three are frames of one latent video",
          ("Future state and value", ("lift", "value"), None), 16, "on LIBERO")
DREAMZERO = ("DreamZero", "14B parameters", ((LM, "Text encoder", "from Wan2.1"), (ENC, "Video VAE", "image encoder"), (STATE, "State encoder", "")), "Wan2.1 diffusion transformer", "16 steps, 4 with caching, 1 with Flash",
             [(VID, "Noisy video", "2 latent frames"), (PINK, "Noisy actions", "1.6 s of motion")], "Denoises video and actions together, chunk by chunk",
             ("Future video", ("reach", "grasp", "lift"), None), 48, "24 on DROID")


def fig_uva():
    """UVA: one shared transformer, then a small diffusion head each for video and actions."""
    b = [f'<rect x="222" y="14" width="558" height="328" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
         text(501, 46, "UVA", NAME, INK, 800, "middle"), text(501, 68, "0.5B parameters", SMALL, MUTED, anchor="middle")]
    inputs(b, (LM, "CLIP", "text encoder"), (ENC, "VAE", "image encoder"), (STATE, "Linear layer", "action encoder"), "Past actions", 3, "optional")
    b += [f'<rect x="394" y="126" width="184" height="132" rx="10" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.6"/>', text(486, 162, "Shared transformer", LABEL, INK, 700, "middle"),
          text(486, 230, "one latent for both", SMALL, MUTED, anchor="middle")]
    b += [f'<rect x="{418 + 20 * t}" y="184" width="16" height="16" rx="4" fill="{VID}" fill-opacity="{0.15 + 0.1 * t:.2f}" stroke="{VID}"/>' for t in range(7)]
    for y0, y, color, title, sub, dash in ((160, 106, VID, "Video head", "skipped when acting", True), (224, 254, PINK, "Action head", "16 to 100 steps", False)):
        path(b, [(578, y0), (598, y0), (598, y), (622, y)], dash)
        box(b, 622, y - 25, 142, 50, color, title, sub, dash)
        path(b, [(764, y), (812, y)], dash)
    outputs(b, ("Future frames", ("reach", "grasp", "lift"), "optional"), 16, "runs 8 in simulation")
    return svg(1000, 356, b)


def streams(b, video, action, between):
    """A video model and an action model side by side, each (name, size, work), and what the first gives the second."""
    for x, color, (title, sub, note) in ((394, VID, video), (630, PINK, action)):
        b += [f'<rect x="{x}" y="126" width="134" height="148" rx="10" fill="{TINT[color]}" stroke="{color}" stroke-width="1.6"/>', text(x + 67, 160, title, HEADING, INK, 700, "middle"),
              text(x + 67, 180, sub, SMALL, MUTED, anchor="middle"), text(x + 67, 248, note, SMALL, INK, 600, "middle")]
        b += [f'<rect x="{x + 20 + 20 * t}" y="202" width="14" height="14" rx="4" fill="{color}" fill-opacity="{0.2 + 0.15 * t:.2f}" stroke="{color}"/>' for t in range(5)]
    path(b, [(528, 200), (630, 200)])
    b.append(text(579, 190, between, SMALL, MUTED, anchor="middle"))


def fig_lingbot():
    """LingBot-VA: one shared transformer denoises a piece of future video first, then the actions for it, with the real history in a KV cache."""
    b = [f'<rect x="222" y="14" width="558" height="342" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
         text(501, 46, "LingBot-VA", NAME, INK, 800, "middle"), text(501, 68, "5.1B parameters", SMALL, MUTED, anchor="middle")]
    inputs(b, (LM, "T5", "text encoder"), (ENC, "Video VAE", "image encoder"), (STATE, "Linear layer", "action encoder"), "Past actions", 3, "earlier chunks")
    streams(b, ("Video passes", "shared, Wan2.2 5B", "20 denoising steps"), ("Action passes", "same transformer", "50 denoising steps"), "predicted video")
    b += [f'<rect x="439" y="312" width="280" height="28" rx="8" fill="#f8fafc" stroke="{EDGE}" stroke-width="1.4"/>', text(579, 330.5, "KV cache of real frames and past actions", SMALL, INK, anchor="middle")]
    for x in (461, 697):
        path(b, [(x, 312), (x, 274)])
    path(b, [(461, 126), (461, 106), (812, 106)])
    path(b, [(764, 254), (812, 254)])
    outputs(b, ("Future video", ("reach", "grasp", "lift"), "predicted"), 16, "4 per video frame", "Action chunk")
    return svg(1000, 370, b)


def fig_fastwam():
    """Fast-WAM: the video model reads the current frame once, and the action model reuses its KV cache at every step."""
    b = [f'<rect x="222" y="14" width="558" height="328" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
         text(501, 46, "Fast-WAM", NAME, INK, 800, "middle"), text(501, 68, "6B parameters", SMALL, MUTED, anchor="middle")]
    inputs(b, (LM, "T5", "text encoder"), (ENC, "Video VAE", "current frame"), (STATE, "Linear layer", "state encoder"))
    streams(b, ("Video DiT", "Wan2.2, 5B", "1 pass"), ("Action DiT", "1B", "10 denoising steps"), "KV cache")
    path(b, [(374, 300), (697, 300), (697, 274)])
    b += [text(535, 293, "text and state", SMALL, MUTED, anchor="middle"), text(579, 326, "Every denoising step reuses the same KV cache", SMALL, INK, 600, "middle")]
    path(b, [(461, 126), (461, 106), (812, 106)], dash=True)
    path(b, [(764, 254), (812, 254)])
    outputs(b, ("Future video", ("reach", "grasp", "lift"), "only in training"), 32, "per chunk")
    return svg(1000, 356, b)


def fig_taxonomy():
    """The survey's two families and five branches, each with what runs before the action."""
    W, H = 1000, 374
    dark = {VID: "#0b6670", PINK: "#9d2f5f"}
    b = [text(34, 34, "World Action Models", NAME, INK, 800)]
    for x, color, lab in ((724, VID, "Visual prediction"), (868, PINK, "Robot action")):
        b += [f'<rect x="{x}" y="22" width="14" height="14" rx="3" fill="{TINT[color]}" stroke="{color}"/>', text(x + 20, 33.5, lab, SMALL, MUTED)]
    for x, w, fill, color, title, sub in ((34, 356, "#ecf3fb", "#24476f", "Cascaded", "Predict the future, then derive actions"),
                                          (410, 556, "#f1effa", "#463773", "Joint", "Predict the future and actions together")):
        b += [f'<rect x="{x}" y="54" width="{w}" height="60" rx="8" fill="{fill}"/>', text(x + 14, 79, title, HEADING, color, 800), text(x + 14, 100, sub, SMALL, MUTED)]

    def part(x, y, w, h, color, lab=""):
        b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{TINT[color]}"/>')
        if lab:
            b.append(text(x + w / 2, y + h / 2 + 4.5, lab, SMALL, dark[color], 700, "middle"))

    cols = [(48, "Explicit", ("Generates future frames", "or motion before actions"), ("UniPi",)), (226, "Implicit", ("Uses video-model", "features to predict actions"), ("VPP",)),
            (424, "Autoregressive", ("One transformer predicts", "both in sequence"), ("GR-1",)), (609, "Unified stream", ("One denoiser handles", "video and actions"), ("UWM, Cosmos Policy,", "DreamZero")),
            (794, "Multi-stream", ("Separate video and action", "streams share information"), ("UVA, LingBot-VA,", "Fast-WAM"))]
    for x, title, what, names in cols:
        b += [text(x, 148, title, HEADING, INK, 800), *(text(x, 268 + 17 * k, ln, SMALL, MUTED) for k, ln in enumerate(what)),
              line(x, 302, x + 152, 302), *(text(x, 326 + 19 * k, ln, LABEL, INK, 700) for k, ln in enumerate(names))]
    b += [line(x, 132, x, 350) for x in (212, 595, 780)]

    for x, lab, w in ((48, "Video", 54), (226, "Features", 68)):                     # the future first, then the action
        part(x, 188, w, 32, VID, lab)
        path(b, [(x + w + 4, 204), (x + w + 26, 204)])
        part(x + w + 30, 188, 56, 32, PINK, "Action")
    for k in range(6):                                                               # one sequence
        part(424 + 25 * k, 193, 20, 22, PINK if k % 2 else VID)
        if k < 5:
            b.append(line(444 + 25 * k, 204, 449 + 25 * k, 204, EDGE, 1.5))
    b.append('<rect x="609" y="183" width="140" height="42" rx="9" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.4"/>')    # one denoiser around both
    part(614, 188, 63, 32, VID, "Video")
    part(681, 188, 63, 32, PINK, "Action")
    part(794, 166, 140, 22, VID, "Video stream")                                     # two streams that exchange information
    path(b, [(864, 191), (864, 217)], both=True)
    part(794, 220, 140, 22, PINK, "Action stream")
    return svg(W, H, b)


def fig_timeline():
    return ve.charts.fig_history(FAMILIES, MODELS, 1, 43)


def fig_embeddings():
    """Two ways to use a model that predicts embeddings: searching for actions with it, or learning a policy on it."""
    b = []
    for y, h, title, names in ((10, 226, "Planner", "DINO-WM, V-JEPA 2-AC, JEPA-WMs"), (250, 180, "Policy", "VLA-JEPA, V-JEPA Policy, La-JEPA")):
        b += [f'<rect x="10" y="{y}" width="980" height="{h}" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>',
              text(28, y + 30, title, NAME, INK, 800), text(116, y + 29, names, SMALL, MUTED)]

    def plan(y, title, run):
        """An action chunk around y, with its first run actions filled."""
        b.extend([text(881, y - 46, title, HEADING, INK, 700, "middle"), f'<rect x="792" y="{y - 34}" width="178" height="68" rx="10" fill="#ffffff" stroke="{GREEN}" stroke-width="1.6"/>'])
        for k, h in enumerate((22, 30, 36, 34, 28, 22, 18, 20, 26, 30)):
            b.append(f'<rect x="{806 + 15.5 * k}" y="{y + 22 - h}" width="10" height="{h}" rx="2" fill="{GREEN if k < run else "#e3f2e3"}" stroke="{GREEN}" stroke-opacity="{0.45 if 0 < run <= k else 1}"/>')

    # planner: encode the image and the goal, then search
    for x, f, lab in ((28, "start", "Now"), (118, "lift", "Goal")):
        b += [photo(OUT / f"scene-{f}.jpg", x, 88, 84, 80, f"plan-{f}"), text(x + 42, 187, lab, SMALL, MUTED, anchor="middle")]
    path(b, [(206, 128), (232, 128)])
    box(b, 232, 103, 122, 50, ENC, "Vision encoder", "both images")
    path(b, [(293, 103), (293, 66), (673, 66), (673, 103)])
    b.append(text(483, 59, "goal embedding", SMALL, MUTED, anchor="middle"))
    path(b, [(354, 128), (384, 128)])
    b += [f'<rect x="384" y="80" width="178" height="96" rx="10" fill="{TINT[VID]}" stroke="{VID}" stroke-width="1.6"/>', text(473, 101, "Predictor", LABEL, INK, 700, "middle"),
          text(473, 167, "tries many action plans", SMALL, MUTED, anchor="middle")]
    for dy in (-18, -11, 10, 17, -4):                                                    # imagined futures fanning out, the best one last
        best = dy == -4
        b += [f'<path d="M418,130 C450,130 480,{130 + dy} 526,{130 + dy}" fill="none" stroke="{VID}" stroke-width="{2.4 if best else 1.3}" stroke-opacity="{1 if best else 0.4}"/>',
              f'<circle cx="526" cy="{130 + dy}" r="{4 if best else 2.6}" fill="{VID}" fill-opacity="{1 if best else 0.4}"/>']
    b.append(f'<circle cx="418" cy="130" r="4" fill="{VID}"/>')
    path(b, [(562, 128), (598, 128)])
    box(b, 598, 103, 150, 50, LM, "Compare to goal", "keep the best plans")
    path(b, [(673, 153), (673, 212), (473, 212), (473, 176)], dash=True)
    b.append(text(573, 205, "repeat the search", SMALL, MUTED, anchor="middle"))
    path(b, [(748, 128), (792, 128)])
    plan(128, "Best plan", 5)
    b.append(text(881, 182, "run some or all of it", SMALL, MUTED, anchor="middle"))

    # policy: no goal image and no search
    b += [photo(OUT / "scene-start.jpg", 28, 306, 84, 80, "policy-start"), text(70, 405, "Now", SMALL, MUTED, anchor="middle"),
          f'<rect x="118" y="322" width="84" height="48" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>',
          text(160, 342, "“pick up", SMALL, MUTED, anchor="middle"), text(160, 358, "the apple”", SMALL, MUTED, anchor="middle"), text(160, 405, "Instruction", SMALL, MUTED, anchor="middle")]
    path(b, [(206, 346), (232, 346)])
    box(b, 232, 321, 122, 50, ENC, "Encoders", "image and text")
    path(b, [(354, 346), (384, 346)])
    box(b, 384, 321, 364, 50, PINK, "Learned policy", "outputs the actions directly, without a search")
    path(b, [(748, 346), (792, 346)])
    plan(346, "Action chunk", 0)
    return svg(1000, 440, b)


FIGS = [("taxonomy", fig_taxonomy), ("timeline", fig_timeline), ("embeddings", fig_embeddings),
        ("unipi", lambda: photo_model("UniPi", "3.4B parameters", unipi, "One action per frame")), ("vpp", lambda: photo_model("VPP", "1.5B parameters", vpp, "10 actions", views=2)),
        ("gr1", fig_gr1),
        ("uwm", lambda: fig_unified(*UWM)), ("cosmos-policy", lambda: fig_unified(*COSMOS)), ("dreamzero", lambda: fig_unified(*DREAMZERO, views=3, cache=True, state="joints and gripper")),
        ("uva", fig_uva), ("lingbot-va", fig_lingbot), ("fast-wam", fig_fastwam)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS:
        (OUT / f"{name}.svg").write_text(fn())
        print("wrote", OUT / f"{name}.svg")


if __name__ == "__main__":
    main()
