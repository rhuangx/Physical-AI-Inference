"""Draw the timeline figure of the A History of VLAs note.

No measurements: release month, size and action output of each model, from their papers.
Writes the timeline and the RT-1, RT-2, Octo, OpenVLA, π0 and GR00T N1 diagrams to docs/assets/history-of-vlas/. They embed the photos
rt1-camera.jpg, rt1-robot.jpg, rt2-web.jpg, rt2-robot.jpg, rt2-action.jpg, pi0-workspace.jpg, pi0-overhead.jpg and
pi0-wrist.jpg from that folder.

Usage (from the repo root):  python profiling/vla_history/plot_results.py
"""

import base64
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets" / "history-of-vlas"
_spec = importlib.util.spec_from_file_location("ve_plot", ROOT / "profiling" / "vision_encoders" / "plot_results.py")
ve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ve)
svg, text, line = ve.svg, ve.text, ve.line
INK, MUTED, GRID = ve.INK, ve.MUTED, ve.GRID

KINDS = {"tokens": ("Discrete action tokens", "#6250d6"), "generative": ("Diffusion or flow matching", "#e87ba4"),
         "regression": ("Continuous regression", "#eda100"), "data": ("Dataset", "#94a3b8")}
UNKNOWN = "#64748b"
# (name, months after Dec 2022, kind, label level: + above the axis, - below, dot offset from the axis)
MODELS = [("RT-1", 0, "tokens", 1, 0), ("RT-2", 7, "tokens", -1, 0), ("Open X-Embodiment", 10, "data", 1, 0),
          ("Octo", 17, "generative", -1, 0), ("OpenVLA", 18, "tokens", 1, 0), ("π0", 22, "generative", 1, 0),
          ("π0-FAST", 25, "tokens", -1, 0), ("OpenVLA-OFT", 26, "regression", 2, 0),
          ("GR00T N1", 27, "generative", -2, 0), ("π0.5", 28, "generative", 1, 0),
          ("π0.6 / π*0.6", 35, "generative", -1, 0), ("π0.6-MEM", 39, "generative", 2, 0),
          ("π0.7", 40, "generative", 1, -11), ("GR00T N1.7", 40, "generative", -1, 11),
          ("Gemini Robotics 2.5", 47, "unknown", 1, 0)]


def fig_timeline():
    W, H, left, right, axis_y = 1300, 380, 70, 110, 220
    pw = W - left - right
    xs = lambda m: left + m / 47 * pw
    b, lx = [], left
    for _, (lab, color) in KINDS.items():
        mark = (f'<rect x="{lx}" y="20" width="14" height="14" rx="2" fill="{color}"/>' if lab == "Dataset"
                else f'<circle cx="{lx + 7}" cy="27" r="7" fill="{color}"/>')
        b += [mark, text(lx + 20, 31.5, lab, 13)]
        lx += 50 + 8 * len(lab)
    b.append(line(left - 30, axis_y, W - right + 60, axis_y, INK, 1.5))
    for m, year in ((1, "2023"), (13, "2024"), (25, "2025"), (37, "2026")):
        b += [line(xs(m), axis_y - 6, xs(m), axis_y + 6, INK, 1.5), text(xs(m) - 5, axis_y + 20, year, 13, MUTED, 600, "end")]
    for name, m, kind, level, dy in MODELS:
        x, y = xs(m), axis_y + dy
        color = UNKNOWN if kind == "unknown" else KINDS[kind][1]
        ly = axis_y - 70 * level if level > 0 else axis_y - 70 * level + 14
        b.append(line(x, y, x, ly + (8 if level > 0 else -22), color, 1.4, "3 3"))
        if kind == "data":
            b.append(f'<rect x="{x - 7}" y="{y - 7}" width="14" height="14" rx="2" fill="{color}"/>')
        elif kind == "unknown":
            b.append(f'<circle cx="{x}" cy="{y}" r="8" fill="#ffffff" stroke="{color}" stroke-width="2"/>')
        else:
            b.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        b.append(text(x, ly, name, 15, INK, 700, "middle"))
    return svg(W, H, b)


def photo(name, x, y, w, h, cid):
    """An image from the assets folder, embedded and clipped to a rounded box so the SVG stands alone."""
    data = base64.b64encode((OUT / name).read_bytes()).decode()
    return (f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/></clipPath>'
            f'<image href="data:image/jpeg;base64,{data}" x="{x}" y="{y}" width="{w}" height="{h}" '
            f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')


def fig_rt1():
    """RT-1: the instruction and camera frames go through a FiLM EfficientNet, TokenLearner and a transformer to action tokens."""
    VIS, TOK, TRF, ACT = "#6250d6", "#eda100", "#e87ba4", "#008300"
    tint = {VIS: "#ebe8fb", TOK: "#fdf1d6", TRF: "#fce8f0", ACT: "#e3f2e3"}
    EDGE = "#94a3b8"
    W, H = 1000, 300
    b = []

    def arrow(x1, y1, x2, y2):
        b.append(line(x1, y1, x2 - 9, y2, INK, 1.6))
        b.append(f'<polygon points="{x2 - 10},{y2 - 5} {x2},{y2} {x2 - 10},{y2 + 5}" fill="{INK}"/>')

    # inputs
    b.append(text(135, 32, "Instruction", 16, INK, 700, "middle"))
    b.append(f'<rect x="20" y="42" width="230" height="64" rx="10" fill="#ffffff" stroke="{VIS}" stroke-width="1.6"/>')
    b.append(text(135, 66, "“pick apple from top drawer”", 13, MUTED, anchor="middle"))
    for k in range(8):
        b.append(f'<rect x="{52 + k * 22}" y="78" width="14" height="14" rx="3" fill="{tint[VIS]}" stroke="{VIS}" stroke-width="1"/>')
    b.append(text(135, 140, "Images", 16, INK, 700, "middle"))
    for k in range(3, 0, -1):
        b.append(f'<rect x="{26 + 6 * k}" y="{150 + 6 * k}" width="200" height="110" rx="8" fill="#f1f5f9" stroke="{EDGE}" stroke-width="1.2"/>')
    b.append(photo("rt1-camera.jpg", 26, 150, 200, 110, "rt1cam"))
    arrow(252, 74, 300, 120)
    arrow(250, 205, 300, 190)

    # RT-1
    b.append(f'<rect x="300" y="28" width="470" height="252" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(535, 60, "RT-1", 22, INK, 800, "middle"))
    b.append(text(535, 82, "35M parameters", 13, MUTED, anchor="middle"))
    b.append(text(392, 122, "FiLM EfficientNet", 15, INK, 700, "middle"))
    for k, hgt in enumerate((120, 104, 88, 72, 56)):
        b.append(f'<rect x="{326 + k * 28}" y="{200 - hgt / 2}" width="20" height="{hgt}" rx="4" fill="{tint[VIS]}" stroke="{VIS}" stroke-width="1.3"/>')
    arrow(470, 200, 500, 200)
    b.append(text(560, 122, "TokenLearner", 15, INK, 700, "middle"))
    b.append(f'<rect x="506" y="170" width="60" height="60" rx="6" fill="{tint[TOK]}" stroke="{TOK}" stroke-width="1.3"/>')
    for k in range(4):
        b.append(f'<rect x="590" y="{158 + k * 22}" width="18" height="16" rx="3" fill="{tint[TOK]}" stroke="{TOK}" stroke-width="1.3"/>')
    b.append(line(566, 200, 580, 200, TOK, 1.3))
    b.append(line(580, 166, 580, 232, TOK, 1.3))
    arrow(614, 200, 640, 200)
    b.append(text(700, 122, "Transformer", 15, INK, 700, "middle"))
    for k in range(3, -1, -1):
        b.append(f'<rect x="{648 + 5 * k}" y="{148 + 5 * k}" width="96" height="92" rx="8" fill="{tint[TRF] if k == 0 else "#ffffff"}" stroke="{TRF}" stroke-width="1.3"/>')
    arrow(770, 83, 812, 83)

    # action tokens, then the robot carrying them out
    b.append(text(901, 40, "Action", 16, INK, 700, "middle"))
    b.append(f'<rect x="812" y="50" width="178" height="66" rx="10" fill="#ffffff" stroke="{ACT}" stroke-width="1.6"/>')
    step, gap = 12, 10
    x = 834                                # leaves room for the "Mode" label over its single token
    for lab, n in (("Mode", 1), ("Arm", 7), ("Base", 3)):
        b.append(text(x + (n * step - 2) / 2, 74, lab, 12, MUTED, anchor="middle"))
        for k in range(n):
            b.append(f'<rect x="{x:.1f}" y="86" width="10" height="18" rx="2" fill="{tint[ACT]}" stroke="{ACT}" stroke-width="1"/>')
            x += step
        x += gap
    b.append(line(901, 116, 901, 125, INK, 1.6))
    b.append(f'<polygon points="896,124 901,134 906,124" fill="{INK}"/>')
    b.append(photo("rt1-robot.jpg", 812, 134, 178, 146, "rt1bot"))
    return svg(W, H, b)


def fig_rt2():
    """RT-2: co-fine-tuned on web and robot data, the VLM writes actions as text tokens that are turned back into motion."""
    VIS, LM, ACT = "#6250d6", "#eda100", "#008300"
    tint = {VIS: "#ebe8fb", LM: "#fdf1d6", ACT: "#e3f2e3"}
    EDGE = "#94a3b8"
    W, H = 1000, 300
    b = []

    def arrow(x1, y1, x2, y2):
        b.append(line(x1, y1, x2 - (9 if y1 == y2 else 0), y2 - (9 if x1 == x2 else 0), INK, 1.6))
        if y1 == y2:
            b.append(f'<polygon points="{x2 - 10},{y2 - 5} {x2},{y2} {x2 - 10},{y2 + 5}" fill="{INK}"/>')
        else:
            b.append(f'<polygon points="{x2 - 5},{y2 - 10} {x2},{y2} {x2 + 5},{y2 - 10}" fill="{INK}"/>')

    def card(y, picture, q, a, a_color):
        b.append(f'<rect x="20" y="{y}" width="270" height="112" rx="10" fill="#ffffff" stroke="{EDGE}" stroke-width="1.4"/>')
        b.append(photo(picture, 32, y + 14, 84, 84, picture.split(".")[0]))
        for k, ln in enumerate(q):
            b.append(text(128, y + 30 + 18 * k, ln, 13, INK))
        b.append(f'<rect x="126" y="{y + 70}" width="152" height="28" rx="6" fill="{tint[a_color]}" stroke="{a_color}" stroke-width="1.3"/>')
        b.append(text(136, y + 89, a, 13, INK))

    b.append(text(155, 30, "Web and robot data", 16, INK, 700, "middle"))
    card(44, "rt2-web.jpg", ["Q: What is in", "the image?"], "A: a dog on a beach", VIS)
    card(170, "rt2-robot.jpg", ["Q: What should the robot", "do to pick up the apple?"], "A: 1 128 91 241 …", ACT)
    b.append(text(330, 150, "co-fine-tune", 12, MUTED, anchor="middle"))
    arrow(290, 160, 370, 160)

    # RT-2
    b.append(f'<rect x="370" y="44" width="400" height="232" rx="14" fill="#f8fafc" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(570, 70, "RT-2", 22, INK, 800, "middle"))
    b.append(text(570, 90, "5B to 55B parameters", 13, MUTED, anchor="middle"))
    b.append(f'<rect x="392" y="125" width="80" height="70" rx="10" fill="{tint[VIS]}" stroke="{VIS}" stroke-width="1.6"/>')
    b.append(text(432, 166, "ViT", 18, INK, 700, "middle"))
    b.append(f'<rect x="492" y="102" width="262" height="160" rx="12" fill="{tint[LM]}" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(623, 124, "PaLI-X or PaLM-E", 15, INK, 700, "middle"))
    xs_tok = [512 + k * 29 for k in range(8)]
    for k, x in enumerate(xs_tok):
        c = VIS if k < 3 else LM
        b.append(f'<rect x="{x}" y="136" width="22" height="12" rx="6" fill="none" stroke="{c}" stroke-width="1.6"/>')
        b.append(f'<rect x="{x}" y="236" width="22" height="12" rx="6" fill="{tint[ACT] if k >= 4 else "none"}" stroke="{ACT if k >= 4 else EDGE}" stroke-width="1.6"/>')
    b.append(f'<rect x="508" y="162" width="232" height="56" rx="8" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(624, 195, "transformer", 13, MUTED, anchor="middle"))
    arrow(472, 160, 492, 160)

    # action tokens, de-tokenized into a movement, then the robot carrying it out
    arrow(770, 67, 812, 67)
    b.append(text(901, 40, "Action tokens", 15, INK, 700, "middle"))
    b.append(f'<rect x="812" y="50" width="178" height="34" rx="8" fill="{tint[ACT]}" stroke="{ACT}" stroke-width="1.6"/>')
    b.append(text(901, 72, "1 128 91 241 5 101 127 217", 12.5, INK, anchor="middle"))
    arrow(901, 84, 901, 104)
    b.append(text(910, 99, "de-tokenize", 12, MUTED))
    b.append(f'<rect x="812" y="104" width="178" height="46" rx="8" fill="#ffffff" stroke="{ACT}" stroke-width="1.6"/>')
    for k, ln in enumerate(("Δ position, Δ rotation", "gripper, stop")):
        b.append(text(901, 123 + 18 * k, ln, 12.5, INK, anchor="middle"))
    arrow(901, 150, 901, 166)
    b.append(photo("rt2-action.jpg", 812, 166, 178, 112, "rt2act"))
    return svg(W, H, b)


def fig_octo():
    """Octo: T5 task tokens and CNN observation tokens go through a transformer, and readout tokens feed a diffusion head."""
    LM, VIS, HEAD, ACT = "#eda100", "#6250d6", "#e87ba4", "#008300"
    tint = {LM: "#fdf1d6", VIS: "#ebe8fb", HEAD: "#fce8f0", ACT: "#e3f2e3"}
    EDGE = "#94a3b8"
    W, H = 1000, 300
    b = []

    def arrow(x1, y1, x2, y2):
        b.append(line(x1, y1, x2 - 9, y2, INK, 1.6))
        b.append(f'<polygon points="{x2 - 10},{y2 - 5} {x2},{y2} {x2 - 10},{y2 + 5}" fill="{INK}"/>')

    def group(x, n, color, y0=96, y1=256):
        w = 14 + 29 * n
        b.append(f'<rect x="{x}" y="{y0}" width="{w}" height="{y1 - y0}" rx="10" fill="{tint[color]}" stroke="{color}" stroke-width="1.5"/>')
        for k in range(n):
            for py in (y0 + 14, y1 - 28):
                b.append(f'<rect x="{x + 7 + 29 * k + 2}" y="{py}" width="22" height="12" rx="6" fill="none" stroke="{color}" stroke-width="1.5"/>')
        return x + w

    # inputs
    b.append(text(120, 32, "Instruction", 16, INK, 700, "middle"))
    b.append(f'<rect x="20" y="42" width="200" height="40" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(120, 67, "“pick up the apple”", 13, MUTED, anchor="middle"))
    arrow(220, 62, 240, 62)
    b.append(f'<rect x="240" y="44" width="56" height="36" rx="8" fill="{tint[LM]}" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(268, 67, "T5", 15, INK, 700, "middle"))
    b.append(text(110, 130, "Images", 16, INK, 700, "middle"))
    for k in range(3, 0, -1):
        b.append(f'<rect x="{20 + 6 * k}" y="{140 + 6 * k}" width="180" height="100" rx="8" fill="#f1f5f9" stroke="{EDGE}" stroke-width="1.2"/>')
    b.append(photo("rt1-camera.jpg", 20, 140, 180, 100, "octocam"))
    arrow(218, 190, 238, 190)
    b.append(f'<polygon points="238,172 296,172 286,208 248,208" fill="{tint[VIS]}" stroke="{VIS}" stroke-width="1.6"/>')
    b.append(text(267, 195, "CNN", 14, INK, 700, "middle"))
    arrow(296, 62, 330, 62)
    arrow(296, 190, 330, 190)

    # Octo
    b.append(f'<rect x="330" y="28" width="470" height="252" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(560, 58, "Octo", 22, INK, 800, "middle"))
    b.append(text(560, 80, "27M or 93M parameters", 13, MUTED, anchor="middle"))
    x = group(350, 3, LM)
    x = group(x + 10, 3, VIS)
    rx = x + 10
    group(rx, 1, HEAD)
    b.append(f'<rect x="342" y="150" width="{rx + 43 + 8 - 342}" height="52" rx="10" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text((342 + rx + 51) / 2, 182, "Transformer", 15, INK, 700, "middle"))
    for lab, cx, c in (("task", 350 + 50, LM), ("observation", 350 + 101 + 10 + 50, VIS), ("readout", rx + 21, HEAD)):
        b.append(text(cx, 272, lab, 12, MUTED, anchor="middle"))
    hx = rx + 60
    arrow(rx + 43, 116, hx, 116)
    b.append(f'<rect x="{hx}" y="94" width="{790 - hx}" height="44" rx="10" fill="{tint[HEAD]}" stroke="{HEAD}" stroke-width="1.6"/>')
    b.append(text((hx + 790) / 2, 113, "Diffusion", 13, INK, 700, "middle"))
    b.append(text((hx + 790) / 2, 129, "head", 13, INK, 700, "middle"))

    # actions, then the robot carrying them out
    arrow(800, 116, 830, 116)
    b.append(text(910, 72, "Actions", 16, INK, 700, "middle"))
    b.append(f'<rect x="830" y="82" width="160" height="68" rx="10" fill="#ffffff" stroke="{ACT}" stroke-width="1.6"/>')
    for k, hgt in enumerate((22, 36, 16, 30, 42, 20, 32)):
        b.append(f'<rect x="{848 + k * 19}" y="{140 - hgt}" width="12" height="{hgt}" rx="2" fill="{tint[ACT]}" stroke="{ACT}" stroke-width="1"/>')
    b.append(line(910, 150, 910, 159, INK, 1.6))
    b.append(f'<polygon points="905,158 910,168 915,158" fill="{INK}"/>')
    b.append(photo("rt1-robot.jpg", 830, 168, 160, 112, "octobot"))
    return svg(W, H, b)


def fig_openvla():
    """OpenVLA: DINOv2 and SigLIP features and the tokenized instruction go into Llama 2 7B, which writes action tokens."""
    LM, VIS, ACT = "#eda100", "#6250d6", "#008300"
    tint = {LM: "#fdf1d6", VIS: "#ebe8fb", ACT: "#e3f2e3"}
    EDGE = "#94a3b8"
    W, H = 1000, 300
    b = []

    def arrow(x1, y1, x2, y2):
        b.append(line(x1, y1, x2 - 9, y2, INK, 1.6))
        b.append(f'<polygon points="{x2 - 10},{y2 - 5} {x2},{y2} {x2 - 10},{y2 + 5}" fill="{INK}"/>')

    def box(x, y, w, h, color, lines, size=13):
        b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{tint[color]}" stroke="{color}" stroke-width="1.6"/>')
        y0 = y + h / 2 + 5 - 8 * (len(lines) - 1)
        for k, ln in enumerate(lines):
            b.append(text(x + w / 2, y0 + 16 * k, ln, size, INK, 700, "middle"))

    def pills(x, ys, color):
        for y in ys:
            b.append(f'<rect x="{x}" y="{y}" width="22" height="12" rx="6" fill="none" stroke="{color}" stroke-width="1.6"/>')

    # inputs
    b.append(text(120, 84, "Instruction", 16, INK, 700, "middle"))
    b.append(f'<rect x="20" y="94" width="200" height="38" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(120, 118, "“pick up the apple”", 13, MUTED, anchor="middle"))
    b.append(text(110, 162, "Images", 16, INK, 700, "middle"))
    for k in range(3, 0, -1):
        b.append(f'<rect x="{20 + 6 * k}" y="{172 + 6 * k}" width="180" height="90" rx="8" fill="#f1f5f9" stroke="{EDGE}" stroke-width="1.2"/>')
    b.append(photo("rt1-camera.jpg", 20, 172, 180, 90, "vlacam"))

    # OpenVLA
    b.append(f'<rect x="300" y="28" width="480" height="252" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    arrow(220, 113, 318, 113)
    arrow(218, 216, 318, 216)
    b.append(text(540, 56, "OpenVLA", 22, INK, 800, "middle"))
    b.append(text(540, 76, "7B parameters", 13, MUTED, anchor="middle"))
    box(318, 96, 150, 34, LM, ["Llama tokenizer"])
    box(318, 178, 72, 34, VIS, ["DINOv2"])
    box(318, 220, 72, 34, VIS, ["SigLIP"])
    box(400, 192, 68, 48, VIS, ["MLP"])
    b += [line(390, 195, 400, 205, VIS, 1.4), line(390, 237, 400, 227, VIS, 1.4)]
    arrow(468, 113, 488, 113)
    arrow(468, 216, 488, 216)
    pills(490, (100, 116), LM)
    pills(490, (196, 212, 228), VIS)
    b.append(f'<rect x="524" y="96" width="96" height="158" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.8"/>')
    b.append(text(572, 170, "Llama 2", 16, INK, 700, "middle"))
    b.append(text(572, 190, "7B", 16, INK, 700, "middle"))
    arrow(620, 117, 636, 117)
    pills(638, (96, 112, 128), ACT)
    arrow(662, 117, 674, 117)
    box(674, 90, 96, 54, ACT, ["Action", "de-tokenizer"], 12)

    # 7D action, then the robot carrying it out
    arrow(780, 117, 812, 117)
    b.append(text(901, 72, "7D action", 16, INK, 700, "middle"))
    b.append(f'<rect x="812" y="82" width="178" height="68" rx="10" fill="#ffffff" stroke="{ACT}" stroke-width="1.6"/>')
    for k, ln in enumerate(("Δ position, Δ rotation", "gripper")):
        b.append(text(901, 111 + 20 * k, ln, 13, INK, anchor="middle"))
    b.append(line(901, 150, 901, 159, INK, 1.6))
    b.append(f'<polygon points="896,158 901,168 906,158" fill="{INK}"/>')
    b.append(photo("rt1-robot.jpg", 812, 168, 178, 112, "vlabot"))
    return svg(W, H, b)


def fig_pi0():
    """π0: three camera images, each through SigLIP, and the prompt go through Gemma 2B, whose KV cache the action expert reads for
    10 flow-matching steps. SigLIP is drawn once per camera, as in the paper. It is one network with one set of weights."""
    LM, VIS, EXP, ACT = "#eda100", "#6250d6", "#e87ba4", "#008300"
    tint = {LM: "#fdf1d6", VIS: "#ebe8fb", EXP: "#fce8f0", ACT: "#e3f2e3"}
    EDGE = "#94a3b8"
    W, H = 1000, 366
    b = []

    def arrow(x1, y1, x2, y2):
        b.append(line(x1, y1, x2 - 9, y2, INK, 1.6))
        b.append(f'<polygon points="{x2 - 10},{y2 - 5} {x2},{y2} {x2 - 10},{y2 + 5}" fill="{INK}"/>')

    def group(x, n, color, y0=84, y1=326):
        w = 14 + 29 * n
        b.append(f'<rect x="{x}" y="{y0}" width="{w}" height="{y1 - y0}" rx="10" fill="{tint[color]}" stroke="{color}" stroke-width="1.5"/>')
        xs = [x + 9 + 29 * k for k in range(n)]
        for px in xs:
            for py in (y0 + 14, y1 - 28):
                b.append(f'<rect x="{px}" y="{py}" width="22" height="12" rx="6" fill="none" stroke="{color}" stroke-width="1.5"/>')
        return xs

    # inputs: the instruction, and three cameras that each go through SigLIP
    b.append(text(120, 20, "Instruction", 16, INK, 700, "middle"))
    b.append(f'<rect x="20" y="30" width="200" height="36" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(120, 53, "“pick up the apple”", 13, MUTED, anchor="middle"))
    b.append(text(120, 92, "Images", 16, INK, 700, "middle"))

    # π0
    b.append(f'<rect x="300" y="14" width="480" height="340" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(540, 44, "π0", 22, INK, 800, "middle"))
    b.append(text(540, 64, "3.3B parameters", 13, MUTED, anchor="middle"))
    b.append(f'<path d="M220,48 L262,48 L262,98 L396,98" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    b.append(f'<polygon points="394,93 404,98 394,103" fill="{INK}"/>')
    for k, name in enumerate(("workspace", "overhead", "wrist")):
        cy = 140 + 82 * k
        b.append(photo(f"pi0-{name}.jpg", 20, cy - 35, 200, 70, f"pi0{name}"))
        arrow(220, cy, 320, cy)
        b.append(f'<polygon points="314,{cy + 19} 382,{cy + 19} 372,{cy - 19} 324,{cy - 19}" fill="{tint[VIS]}" stroke="{VIS}" stroke-width="1.6"/>')
        b.append(text(348, cy + 6, "SigLIP", 12, INK, 700, "middle"))
        arrow(378, cy, 398 if k == 1 else 404, cy)
    group(404, 5, LM)
    b.append(f'<rect x="398" y="178" width="171" height="52" rx="10" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(483, 210, "Gemma 2B", 15, INK, 700, "middle"))
    cols = group(606, 4, EXP)
    for cx in cols:
        b.append(f'<rect x="{cx + 2}" y="88" width="18" height="234" rx="9" fill="none" stroke="{EXP}" stroke-width="1.3" stroke-dasharray="4 4"/>')
    b.append(f'<rect x="600" y="178" width="134" height="52" rx="10" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(667, 202, "Action", 14, INK, 700, "middle"))
    b.append(text(667, 219, "expert", 14, INK, 700, "middle"))
    arrow(569, 204, 600, 204)
    b.append(text(584, 196, "KV", 10, MUTED, anchor="middle"))
    b.append(text(667, 344, "state, noise", 12, MUTED, anchor="middle"))
    b.append(text(758, 209, "× 10", 14, EXP, 700, "middle"))

    # action chunk, then the robot carrying it out
    arrow(740, 136, 812, 136)
    b.append(text(901, 91, "Action chunk", 16, INK, 700, "middle"))
    b.append(f'<rect x="812" y="101" width="178" height="68" rx="10" fill="#ffffff" stroke="{ACT}" stroke-width="1.6"/>')
    for k, hgt in enumerate((22, 30, 36, 34, 28, 22, 18, 20, 26)):
        b.append(f'<rect x="{828 + k * 17}" y="{159 - hgt}" width="11" height="{hgt}" rx="2" fill="{tint[ACT]}" stroke="{ACT}" stroke-width="1"/>')
    b.append(line(901, 169, 901, 178, INK, 1.6))
    b.append(f'<polygon points="896,177 901,187 906,177" fill="{INK}"/>')
    b.append(photo("rt1-robot.jpg", 812, 187, 178, 112, "pi0bot"))
    return svg(W, H, b)


def fig_groot():
    """GR00T N1: System 2, an Eagle-2 VLM, reads the images and instruction, and System 1, a flow-matching diffusion transformer, outputs actions."""
    LM, VIS, EXP, ACT = "#eda100", "#6250d6", "#e87ba4", "#008300"
    tint = {LM: "#fdf1d6", VIS: "#ebe8fb", EXP: "#fce8f0", ACT: "#e3f2e3"}
    EDGE = "#94a3b8"
    W, H = 1000, 300
    b = []

    def arrow(x1, y1, x2, y2):
        b.append(line(x1, y1, x2 - 9, y2, INK, 1.6))
        b.append(f'<polygon points="{x2 - 10},{y2 - 5} {x2},{y2} {x2 - 10},{y2 + 5}" fill="{INK}"/>')

    # inputs
    b.append(text(120, 84, "Instruction", 16, INK, 700, "middle"))
    b.append(f'<rect x="20" y="94" width="200" height="38" rx="10" fill="#ffffff" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(120, 118, "“pick up the apple”", 13, MUTED, anchor="middle"))
    b.append(text(110, 162, "Images", 16, INK, 700, "middle"))
    for k in range(3, 0, -1):
        b.append(f'<rect x="{20 + 6 * k}" y="{172 + 6 * k}" width="180" height="90" rx="8" fill="#f1f5f9" stroke="{EDGE}" stroke-width="1.2"/>')
    b.append(photo("rt1-camera.jpg", 20, 172, 180, 90, "grootcam"))

    # GR00T N1
    b.append(f'<rect x="300" y="28" width="480" height="252" rx="14" fill="#ffffff" stroke="{EDGE}" stroke-width="1.6"/>')
    b.append(text(540, 56, "GR00T N1", 22, INK, 800, "middle"))
    b.append(text(540, 76, "2.2B parameters", 13, MUTED, anchor="middle"))
    arrow(220, 113, 330, 113)
    arrow(218, 216, 330, 216)
    # System 2: Eagle-2 VLM
    b.append(f'<rect x="330" y="96" width="190" height="160" rx="12" fill="{tint[LM]}" stroke="{LM}" stroke-width="1.6"/>')
    b.append(text(425, 120, "System 2", 13, MUTED, 600, "middle"))
    b.append(text(425, 142, "Eagle-2 VLM", 16, INK, 700, "middle"))
    for k in range(6):
        c = VIS if k < 3 else LM
        b.append(f'<rect x="{346 + k * 27}" y="168" width="22" height="12" rx="6" fill="none" stroke="{c}" stroke-width="1.6"/>')
        b.append(f'<rect x="{346 + k * 27}" y="224" width="22" height="12" rx="6" fill="none" stroke="{LM}" stroke-width="1.6"/>')
    b.append(f'<rect x="342" y="188" width="166" height="26" rx="6" fill="#ffffff" stroke="{LM}" stroke-width="1.4"/>')
    b.append(text(425, 206, "transformer", 12, MUTED, anchor="middle"))
    arrow(520, 176, 570, 176)
    # System 1: diffusion transformer
    b.append(f'<rect x="570" y="96" width="190" height="160" rx="12" fill="{tint[EXP]}" stroke="{EXP}" stroke-width="1.6"/>')
    b.append(text(665, 120, "System 1", 13, MUTED, 600, "middle"))
    b.append(text(665, 142, "Diffusion", 16, INK, 700, "middle"))
    b.append(text(665, 161, "transformer", 16, INK, 700, "middle"))
    for k in range(6):
        b.append(f'<rect x="{586 + k * 27}" y="190" width="22" height="12" rx="6" fill="none" stroke="{EXP}" stroke-width="1.6"/>')
    b.append(text(665, 236, "state, noise", 12, MUTED, anchor="middle"))

    # action chunk, then the robot carrying it out
    arrow(760, 117, 812, 117)
    b.append(text(901, 72, "Action chunk", 16, INK, 700, "middle"))
    b.append(f'<rect x="812" y="82" width="178" height="68" rx="10" fill="#ffffff" stroke="{ACT}" stroke-width="1.6"/>')
    for k, hgt in enumerate((20, 28, 34, 30, 24, 30, 36, 26, 20)):
        b.append(f'<rect x="{828 + k * 17}" y="{140 - hgt}" width="11" height="{hgt}" rx="2" fill="{tint[ACT]}" stroke="{ACT}" stroke-width="1"/>')
    b.append(line(901, 150, 901, 159, INK, 1.6))
    b.append(f'<polygon points="896,158 901,168 906,158" fill="{INK}"/>')
    b.append(photo("rt1-robot.jpg", 812, 168, 178, 112, "grootbot"))
    return svg(W, H, b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("timeline.svg", fig_timeline), ("rt1-architecture.svg", fig_rt1), ("rt2-architecture.svg", fig_rt2),
                     ("octo-architecture.svg", fig_octo), ("openvla-architecture.svg", fig_openvla),
                     ("pi0-architecture.svg", fig_pi0), ("groot-n1-architecture.svg", fig_groot)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
