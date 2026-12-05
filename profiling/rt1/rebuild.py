"""Rebuild RT-1 from Google's released code, load the rt1main weights into it, and profile three schedules with XLA.

The released SavedModel cannot be changed, so this script builds the same network from
google-research/robotics_transformer (pinned commit, cloned by run.sh), copies the checkpoint's
variables into it, and checks that it predicts the same action tokens as the SavedModel. Then it
times and traces one step of three schedules, each compiled whole with XLA (jit_compile=True):

  released   the released inference code: encode the newest frame, then 11 transformer passes over
             114 tokens (48 image tokens and 66 zeroed action slots), one pass per action token
  one-pass   the same network and the same actions from a single pass: the 11 passes see the same
             input, so one pass gives all 11 action logits
  tokens-48  a single pass over the 48 image tokens only, the sequence the RT-1 paper describes.
             The released weights were trained with the action slots, so its actions differ and
             only its time is meaningful

Each step feeds a full six-frame history in the policy state, as on the robot after the first five steps.

Trace: torch-free. tf.profiler records every GPU kernel with the XLA instruction that launched it,
and the optimized HLO of the same function gives that instruction's FLOPs (dots and convolutions,
from shapes) and bytes (its operands plus its outputs). One instruction's FLOPs and bytes are split
over its kernels by duration.

Output in --out: <gpu>-rebuild.json (check, timings, kernel summaries) and
timeline/timeline-<schedule>.json (one row per kernel of one step:
[start_us, dur_us, type, flops, bytes, kernel], plus the stage of each kernel).

Usage (inside the venv that run.sh builds, with the robotics_transformer checkout on PYTHONPATH):
    python profiling/rt1/rebuild.py --checkpoint /workspace/rt1main --out results/rt-1/<gpu>
"""

import argparse
import glob
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
import types
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
PEAKS = {"A100": (156e12, 2039e9), "4090": (82.6e12, 1008e9)}    # dense TF32 FLOPS, DRAM bytes/s
DTYPE_BYTES = {"pred": 1, "s8": 1, "u8": 1, "s16": 2, "u16": 2, "f16": 2, "bf16": 2, "s32": 4, "u32": 4,
               "f32": 4, "s64": 8, "u64": 8, "f64": 8}


def stub_tensor2robot():
    """robotics_transformer imports tensor2robot only for TensorSpecStruct, a dict with attribute access."""
    class TensorSpecStruct(dict):
        def __getattr__(self, k):
            try:
                return self[k]
            except KeyError as e:
                raise AttributeError(k) from e

        def __setattr__(self, k, v):
            self[k] = v
    mods = {n: types.ModuleType(n) for n in ("tensor2robot", "tensor2robot.utils", "tensor2robot.utils.tensorspec_utils")}
    mods["tensor2robot.utils.tensorspec_utils"].TensorSpecStruct = TensorSpecStruct
    mods["tensor2robot"].utils = mods["tensor2robot.utils"]
    mods["tensor2robot.utils"].tensorspec_utils = mods["tensor2robot.utils.tensorspec_utils"]
    sys.modules.update(mods)
    return TensorSpecStruct


def build(checkpoint):
    """The SavedModel policy and the rebuilt network with the checkpoint's weights copied in."""
    Struct = stub_tensor2robot()
    from robotics_transformer import transformer_network
    from robotics_transformer.film_efficientnet import pretrained_efficientnet_encoder as pe
    from tf_agents.policies import py_tf_eager_policy
    from tf_agents.specs import tensor_spec

    init = pe.EfficientNetEncoder.__init__
    def no_imagenet(self, *a, **k):          # the checkpoint holds every weight, so skip the ImageNet download
        k["weights"] = None
        init(self, *a, **k)
    pe.EfficientNetEncoder.__init__ = no_imagenet

    py_policy = py_tf_eager_policy.SavedModelPyTFEagerPolicy(str(checkpoint), load_specs_from_pbtxt=True,
                                                             use_tf_function=True)
    act_spec = Struct(tensor_spec.from_spec(py_policy.action_spec))
    obs_full = tensor_spec.from_spec(py_policy.time_step_spec).observation
    obs_spec = Struct(image=obs_full["image"], natural_language_embedding=obs_full["natural_language_embedding"])
    net = transformer_network.TransformerNetwork(
        input_tensor_spec=obs_spec, output_tensor_spec=act_spec, num_layers=8, layer_size=128, num_heads=8,
        feed_forward_size=512, dropout_rate=0.1, vocab_size=256, token_embedding_size=512,
        time_sequence_length=6, crop_size=236, use_token_learner=True)
    state = tensor_spec.zero_spec_nest(net.state_spec, outer_dims=(1,))
    obs = {"image": tf.zeros((1, 256, 320, 3), tf.uint8), "natural_language_embedding": tf.zeros((1, 512))}
    net(obs, network_state=state, training=False)

    # The checkpoint's network was the second one built in its process, so its scope is transformer_network_1.
    # Its one extra variable, the scalar Variable:0, is the training step counter.
    src = {v.name.replace("transformer_network_1/", "transformer_network/"): v
           for v in py_policy._policy.model_variables if v.name != "Variable:0"}
    dst = list(net.variables)
    missing = [v.name for v in dst if v.name not in src]
    assert not missing and len(src) == len(dst), f"unmatched variables: {missing[:5]}, {len(src)} vs {len(dst)}"
    bad = [(v.name, src[v.name].shape, v.shape) for v in dst if src[v.name].shape != v.shape]
    assert not bad, f"shape mismatches: {bad[:5]}"
    for v in dst:
        v.assign(src[v.name])
    n_params = int(sum(np.prod(v.shape) for v in net.trainable_variables))   # BatchNorm statistics excluded
    print(f"Copied {len(dst)} variables by name, {n_params / 1e6:.1f}M parameters")
    return py_policy, net, {"variables": len(dst), "parameters": n_params}


def schedules(net):
    """The three steps, each compiled whole with XLA. Each returns the 11 predicted action tokens."""
    tr = net._transformer
    per_step = net._single_time_step_num_tokens            # 8 image tokens + 11 action slots

    def image_tokens(obs, state):
        state = dict(state)
        ctx, state = net._tokenize_images(obs, state, False)
        return ctx, state

    @tf.function(jit_compile=True)
    def released(obs, state):
        _, new_state = net(obs, network_state=dict(state), training=False)
        seq_idx = tf.reshape(state["seq_idx"], [1])[0]
        t = tf.minimum(seq_idx, net._time_sequence_length - 1)
        return tf.reshape(tf.gather(new_state["action_tokens"], t, axis=1), [1, -1])

    @tf.function(jit_compile=True)
    def one_pass(obs, state):
        ctx, state = image_tokens(obs, state)
        act = net._tokenize_actions(obs, state)
        out = net._transformer_call(ctx, act, batch_size=1, training=False, attention_mask=net._default_attention_mask)
        seq_idx = tf.reshape(state["seq_idx"], [1])[0]
        t = tf.minimum(seq_idx, net._time_sequence_length - 1)
        start = net._tokens_per_context_image - 1 + t * per_step    # the transformer predicts the next token
        logits = tf.gather(out, start + tf.range(net._tokens_per_action), axis=1)
        return tf.argmax(logits, axis=-1, output_type=tf.int32)

    @tf.function(jit_compile=True)
    def tokens_48(obs, state):
        ctx, state = image_tokens(obs, state)
        n = net._time_sequence_length * net._tokens_per_context_image
        x = tf.reshape(ctx, [1, n, -1])
        x = tr._token_emb(x) + tr._position_emb(tf.one_hot(tf.range(n)[None], net._all_num_tokens))
        mask = tf.linalg.band_part(tf.ones((n, n)), -1, 0)
        for layer in tr._layers:
            x, _ = layer(x, attention_mask=mask, training=False)
        logits = tr._output_tokens(x[:, -net._tokens_per_action:])
        return tf.argmax(logits, axis=-1, output_type=tf.int32)

    return {"released": released, "one-pass": one_pass, "tokens-48": tokens_48}


def check(py_policy, net, fns, steps=8, seed=0):
    """Feed the SavedModel and the rebuilt network the same frames and compare their action tokens step by step."""
    from tf_agents.specs import tensor_spec
    policy = py_policy._policy
    rng = np.random.default_rng(seed)
    step = tensor_spec.zero_spec_nest(tensor_spec.from_spec(py_policy.time_step_spec), outer_dims=(1,))
    emb = rng.standard_normal((1, 512), dtype=np.float32)
    p_state = policy.get_initial_state(1)
    n_state = tensor_spec.zero_spec_nest(net.state_spec, outer_dims=(1,))
    rows = []
    for i in range(steps):
        img = rng.integers(0, 256, (1, 256, 320, 3), dtype=np.uint8)
        o = step.observation.copy()
        o["image"], o["natural_language_embedding"] = tf.constant(img), tf.constant(emb)
        out = policy.action(step._replace(observation=o, step_type=tf.ones((1,), tf.int32)), p_state)
        obs = {"image": tf.constant(img), "natural_language_embedding": tf.constant(emb)}
        t = min(i, 5)
        saved = out.state["action_tokens"].numpy().reshape(1, 6, 11)[:, t]
        got = {name: fn(obs, n_state).numpy().reshape(1, 11) for name, fn in fns.items() if name != "tokens-48"}
        _, n_state = net(obs, network_state=n_state, training=False)
        eager = n_state["action_tokens"].numpy().reshape(1, 6, 11)[:, t]
        rows.append({"step": i, "savedmodel": saved.tolist()[0], "rebuilt": eager.tolist()[0],
                     **{f"{k}_xla": v.tolist()[0] for k, v in got.items()}})
        p_state = out.state
    agree = lambda key: sum(int(a == b) for r in rows for a, b in zip(r["savedmodel"], r[key]))
    total = 11 * steps
    res = {"steps": steps, "tokens": total, "rebuilt_eager_match": agree("rebuilt"),
           "released_xla_match": agree("released_xla"), "one_pass_xla_match": agree("one-pass_xla"), "rows": rows}
    print(f"Action tokens matching the SavedModel, of {total}: rebuilt {res['rebuilt_eager_match']}, "
          f"released XLA {res['released_xla_match']}, one pass XLA {res['one_pass_xla_match']}")
    return res, n_state


def time_fn(fn, obs, state, warmup, iters):
    for _ in range(warmup):
        fn(obs, state).numpy()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(obs, state).numpy()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return {"median_ms": statistics.median(times), "p95_ms": times[int(round(0.95 * (len(times) - 1)))],
            "min_ms": times[0], "iters": iters}


# ---------------------------------------------------------------- HLO costs

SHAPE = re.compile(r"\b(pred|[suf]\d+|bf16)\[([0-9,]*)\]")
INSTR = re.compile(r"^\s*(?:ROOT\s+)?%?([\w.\-]+)\s*=\s*(.*)$")


def shapes(s):
    return [(t, [int(d) for d in dims.split(",") if d]) for t, dims in SHAPE.findall(s)]


def nbytes(shs, skip_u8=False):
    return sum(DTYPE_BYTES.get(t, 4) * math.prod(d) for t, d in shs if not (skip_u8 and t == "u8"))


def split_instr(rhs):
    """'f32[..]{..} opcode(operands), attrs' -> (result shape text, opcode, operand text, attrs)."""
    if rhs.startswith("("):                      # tuple result, e.g. a cuDNN call's (output, scratch)
        depth = 0
        for i, ch in enumerate(rhs):
            depth += (ch == "(") - (ch == ")")
            if depth == 0:
                break
        head, rest = rhs[:i + 1], rhs[i + 1:]
    else:
        head, rest = rhs.split(" ", 1)
    m = re.match(r"\s*([\w\-$]+)\(", rest)
    k, depth = m.end(), 1
    while depth and k < len(rest):
        depth += (rest[k] == "(") - (rest[k] == ")")
        k += 1
    return head, m.group(1), rest[m.end():k - 1], rest[k:]


def parse_hlo(text):
    """{instruction: {op, flops, bytes, type, op_name}} for every instruction of the entry computation.
    Dots and convolutions get 2 x output elements x reduction length, everything else no FLOPs.
    Bytes are the instruction's operands plus its outputs (cuDNN scratch buffers excluded)."""
    comps, cur, entry = {}, None, None
    for line in text.splitlines():
        if re.match(r"^(ENTRY\s+)?%?[\w.\-]+\s.*\{\s*$", line) and "=" not in line.split("(")[0]:
            cur = line.split()[1] if line.startswith("ENTRY") else line.split()[0]
            cur = cur.lstrip("%")
            comps[cur] = []
            if line.startswith("ENTRY"):
                entry = cur
            continue
        if line.strip() == "}":
            cur = None
            continue
        m = INSTR.match(line)
        if cur and m:
            comps[cur].append((m.group(1), m.group(2)))

    def dot_flops(head, operands, attrs):
        out = shapes(head)[0][1]
        lhs = shapes(operands)[0][1]
        cd = re.search(r"lhs_contracting_dims=\{([0-9,]*)\}", attrs)
        dims = [int(x) for x in cd.group(1).split(",") if x] if cd else []
        return 2 * math.prod(out) * math.prod(lhs[d] for d in dims)

    def conv_flops(head, operands, attrs):
        out = shapes(head)[0][1]
        ker = shapes(operands)[1][1]
        lab = re.search(r"dim_labels=\w+_(\w+)->", attrs)
        o = ker[lab.group(1).index("o")] if lab else ker[-1]
        return 2 * math.prod(out) * math.prod(ker) // o

    def comp_flops(name, seen=()):
        total, kind = 0, None
        for _, rhs in comps.get(name, []):
            try:
                head, op, operands, attrs = split_instr(rhs)
            except (AttributeError, IndexError):
                continue
            if op == "dot":
                total, kind = total + dot_flops(head, operands, attrs), kind or "matmul"
            elif op == "convolution":
                g = re.search(r"feature_group_count=(\d+)", attrs)
                total += conv_flops(head, operands, attrs)
                kind = kind or ("depthwise" if g and int(g.group(1)) > 1 else "conv")
            for c in re.findall(r"(?:calls|to_apply)=%?([\w.\-]+)", attrs):
                if c not in seen:
                    f, k = comp_flops(c, seen + (name,))
                    total, kind = total + f, kind or k
        return total, kind

    out = {}
    for name, rhs in comps.get(entry, []):
        try:
            head, op, operands, attrs = split_instr(rhs)
        except (AttributeError, IndexError):
            continue
        if op in ("parameter", "constant", "get-tuple-element", "tuple", "bitcast", "copy-start", "copy-done"):
            continue
        meta = re.search(r'op_name="([^"]*)"', attrs)
        flops, kind = 0, "elementwise"
        target = re.search(r'custom_call_target="([^"]*)"', attrs)
        if op == "custom-call" and target and ("gemm" in target.group(1) or "matmul" in target.group(1)):
            bc = re.search(r'lhs_contracting_dimensions[^0-9]*\[?"?(\d+)', attrs)
            lhs = shapes(operands)[0][1]
            outs = [s for t, s in shapes(head) if t != "u8"]
            flops, kind = 2 * math.prod(outs[0]) * (lhs[int(bc.group(1))] if bc else lhs[-1]), "matmul"
        elif op == "custom-call" and target and "conv" in target.group(1):
            g = re.search(r"feature_group_count=(\d+)", attrs)
            first = re.sub(r"^\(", "", head)
            flops = conv_flops(first, operands, attrs)
            kind = "depthwise" if g and int(g.group(1)) > 1 else "conv"
        elif op in ("fusion", "dot", "convolution"):
            if op == "dot":
                flops, kind = dot_flops(head, operands, attrs), "matmul"
            elif op == "convolution":
                flops, kind = conv_flops(head, operands, attrs), "conv"
            else:
                c = re.search(r"calls=%?([\w.\-]+)", attrs)
                f, k = comp_flops(c.group(1)) if c else (0, None)
                flops, kind = f, k or "elementwise"
        out[name] = {"op": op, "flops": flops, "bytes": nbytes(shapes(operands)) + nbytes(shapes(head), skip_u8=True),
                     "type": kind, "op_name": meta.group(1) if meta else ""}
    return out


def stage_of(op_name):
    s = op_name.lower()
    if "token_learner" in s:
        return "tokenlearner"
    if "efficientnet" in s or "image_tokenizer" in s or "film" in s:
        return "encoder"
    if "transformer" in s and ("_layer" in s or "mha" in s or "dense" in s or "token_emb" in s
                               or "position_emb" in s or "output_tokens" in s or "layer_norm" in s):
        return "transformer"
    return "other"


# ---------------------------------------------------------------- trace

def xplane_kernels(logdir):
    """GPU kernels from the profiler's XSpace: (start_ps, dur_ps, name, stats)."""
    try:
        from tsl.profiler.protobuf import xplane_pb2
    except ImportError:
        from tensorflow.tsl.profiler.protobuf import xplane_pb2
    path = sorted(glob.glob(f"{logdir}/**/*.xplane.pb", recursive=True))[-1]
    xs = xplane_pb2.XSpace()
    xs.ParseFromString(Path(path).read_bytes())
    kernels = []
    for plane in xs.planes:
        if not plane.name.startswith("/device:GPU:0"):
            continue
        sname = {k: v.name for k, v in plane.stat_metadata.items()}
        for line in plane.lines:
            if not line.name.startswith("Stream"):
                continue
            for ev in line.events:
                name = plane.event_metadata[ev.metadata_id].name
                if name.startswith(("Memcpy", "Memset")):
                    continue
                stats = {}
                for s in list(ev.stats) + list(plane.event_metadata[ev.metadata_id].stats):
                    v = (s.str_value or (sname.get(s.ref_value) if s.ref_value else None)
                         or s.int64_value or s.uint64_value or s.double_value)
                    stats[sname.get(s.metadata_id, str(s.metadata_id))] = v
                kernels.append((line.timestamp_ns * 1000 + ev.offset_ps, ev.duration_ps, name, stats))
    kernels.sort()
    return kernels


def trace(fn, obs, state, gpu_key, timed_ms, out_dir, schedule, steps=5):
    """Trace `steps` steps, keep the one with the median span, and tie each kernel to its HLO instruction."""
    hlo = fn.experimental_get_compiler_ir(obs, state)(stage="optimized_hlo")
    costs = parse_hlo(hlo)
    (out_dir / f"hlo-{schedule}.txt").write_text(hlo)
    for _ in range(3):
        fn(obs, state).numpy()
    with tempfile.TemporaryDirectory() as logdir:
        tf.profiler.experimental.start(logdir)
        for _ in range(steps):
            fn(obs, state).numpy()
            time.sleep(0.03)
        tf.profiler.experimental.stop()
        ks = xplane_kernels(logdir)
    groups, cur = [], [ks[0]]
    for k in ks[1:]:
        if k[0] - (cur[-1][0] + cur[-1][1]) > 10e9:            # 10 ms of silence separates two steps
            groups.append(cur)
            cur = []
        cur.append(k)
    groups.append(cur)
    span = lambda g: g[-1][0] + g[-1][1] - g[0][0]
    g = sorted(groups, key=span)[len(groups) // 2]
    hlo_of = []
    for start, dur, name, stats in g:
        op = str(stats.get("hlo_op") or "").split(":")[0].lstrip("%")
        hlo_of.append(op if op in costs else re.sub(r"_(\d+)$", r".\1", name))
    dur_by_op = defaultdict(float)
    for (start, dur, *_), op in zip(g, hlo_of):
        dur_by_op[op] += dur
    t0, rows, stages, matched = g[0][0], [], [], 0
    for (start, dur, name, stats), op in zip(g, hlo_of):
        c = costs.get(op)
        if c:
            matched += 1
            share = dur / dur_by_op[op] if dur_by_op[op] else 0
            row = [round((start - t0) / 1e6, 3), round(dur / 1e6, 3), c["type"], round(c["flops"] * share), round(c["bytes"] * share), name[:90]]
            stages.append(stage_of(c["op_name"]))
        else:
            row = [round((start - t0) / 1e6, 3), round(dur / 1e6, 3), "elementwise", None, None, name[:90]]
            stages.append("other")
        rows.append(row)
    busy = sum(r[1] for r in rows)
    s = span(g) / 1e6
    peaks = PEAKS[gpu_key]
    out = {"case": schedule, "gpu": gpu_key, "peaks": {"flops": peaks[0], "bandwidth": peaks[1]},
           "checks": {"kernels": len(rows), "matched_to_hlo": matched, "kernel_sum_ms": busy / 1e3, "span_ms": s / 1e3,
                      "timed_median_ms": timed_ms, "span_vs_timed_pct": 100 * s / 1e3 / timed_ms,
                      "sample_stats": {k: str(v)[:80] for k, v in g[len(g) // 2][3].items()}},
           "columns": ["start_us", "dur_us", "type", "flops", "bytes", "kernel"], "kernels": rows, "stages": stages}
    (out_dir / f"timeline-{schedule}.json").write_text(json.dumps(out))
    def share(keys):
        tot = defaultdict(float)
        for r, k in zip(rows, keys):
            tot[k] += r[1]
        return {k: round(100 * v / busy, 1) for k, v in sorted(tot.items())}
    summary = {"kernels": len(rows), "matched_to_hlo": matched, "span_ms": s / 1e3, "busy_ms": busy / 1e3,
               "share_by_type_pct": share([r[2] for r in rows]), "share_by_stage_pct": share(stages),
               "hlo_flops": sum(c["flops"] for c in costs.values())}
    print(f"  {schedule}: {len(rows)} kernels ({matched} tied to HLO), span {s / 1e3:.2f} ms, busy {busy / 1e3:.2f} ms")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    gpu = tf.config.experimental.get_device_details(tf.config.list_physical_devices("GPU")[0]).get("device_name", "unknown")
    gpu_key = "A100" if "A100" in gpu else "4090" if "4090" in gpu else None
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    print(f"GPU: {gpu}  TensorFlow {tf.__version__}")
    py_policy, net, weights = build(args.checkpoint)
    fns = schedules(net)
    chk, state = check(py_policy, net, fns)

    rng = np.random.default_rng(1)
    obs = {"image": tf.constant(rng.integers(0, 256, (1, 256, 320, 3), dtype=np.uint8)),
           "natural_language_embedding": tf.constant(rng.standard_normal((1, 512), dtype=np.float32))}
    record = {"gpu": gpu, "env": {"tensorflow": tf.__version__, "tf32": tf.config.experimental.tensor_float_32_execution_enabled(),
                                  "warmup": args.warmup, "iters": args.iters,
                                  "git": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                                  "timestamp": datetime.now(timezone.utc).isoformat()},
              "weights": weights, "check": chk, "schedules": {}}
    tl_dir = args.out / "timeline"
    tl_dir.mkdir(parents=True, exist_ok=True)
    for name, fn in fns.items():
        t = time_fn(fn, obs, state, args.warmup, args.iters)
        print(f"  {name}: median {t['median_ms']:.2f} ms  p95 {t['p95_ms']:.2f} ms  min {t['min_ms']:.2f} ms")
        record["schedules"][name] = {**t, "trace": trace(fn, obs, state, gpu_key, t["median_ms"], tl_dir, name)}
    path = args.out / f"{slug}-rebuild.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
