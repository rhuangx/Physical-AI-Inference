"""Time the released RT-1 checkpoint at batch 1, as Google shipped it.

Loads rt1main, the TF-Agents SavedModel in google-research/robotics_transformer (RT-1 trained on 700
tasks, FP32 weights), and times its action call. The policy state carries the 6-frame image history and
the action tokens between steps, so each timed step feeds the state returned by the previous one.
The inputs are random: a 256 x 320 uint8 camera image and a 512-d instruction embedding.

Usage (inside the Python 3.11 venv that run.sh builds):
    python profiling/rt1/bench.py --checkpoint /workspace/rt1main --quick
    python profiling/rt1/bench.py --checkpoint /workspace/rt1main
Set TF_XLA_FLAGS=--tf_xla_auto_jit=2 to time with XLA auto-clustering instead of the default executor.
"""

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf
from tf_agents.policies import py_tf_eager_policy
from tf_agents.specs import tensor_spec

ROOT = Path(__file__).resolve().parents[2]


def nvidia_smi():
    fields = "name,driver_version,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.draw,power.limit,temperature.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        return dict(zip(fields.split(","), [v.strip() for v in out.split(",")]))
    except (OSError, subprocess.CalledProcessError, IndexError):
        return {}


def git_state():
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "profiling"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "profiling_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {}


def time_steps(policy, step, state, warmup, iters):
    """Median of `iters` steps after `warmup`. Reading the action back to the host waits for the GPU."""
    for _ in range(warmup):
        out = policy.action(step, state)
        state = out.state
        tf.nest.map_structure(lambda t: t.numpy(), out.action)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = policy.action(step, state)
        tf.nest.map_structure(lambda t: t.numpy(), out.action)
        times.append((time.perf_counter() - t0) * 1e3)
        state = out.state
    times.sort()
    return {"median_ms": statistics.median(times), "p95_ms": times[int(round(0.95 * (len(times) - 1)))],
            "min_ms": times[0], "iters": iters}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--quick", action="store_true", help="smoke test: batch 1, 3 warmup and 5 timed steps")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    assert gpus, "TensorFlow sees no GPU."
    gpu = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "unknown")
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    mode = "xla-auto" if "auto_jit=2" in os.environ.get("TF_XLA_FLAGS", "") else "default"
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    batches = [1] if args.quick else args.batches
    print(f"GPU: {gpu}  TensorFlow {tf.__version__}  mode {mode}")

    py_policy = py_tf_eager_policy.SavedModelPyTFEagerPolicy(str(args.checkpoint), load_specs_from_pbtxt=True,
                                                             use_tf_function=True)
    policy = py_policy._policy                      # the loaded SavedModel, called with tensors
    rng = np.random.default_rng(0)
    record = {"gpu": gpu, "mode": mode,
              "env": {"tensorflow": tf.__version__, "python": platform.python_version(),
                      "tf32": tf.config.experimental.tensor_float_32_execution_enabled(),
                      "tf_xla_flags": os.environ.get("TF_XLA_FLAGS", ""), "quick": args.quick,
                      "warmup": warmup, "iters": iters, "git": git_state(),
                      "checkpoint": str(args.checkpoint), "timestamp": datetime.now(timezone.utc).isoformat()},
              "nvidia_smi_before": nvidia_smi(), "runs": []}
    for b in batches:
        step = tensor_spec.zero_spec_nest(tensor_spec.from_spec(py_policy.time_step_spec), outer_dims=(b,))
        obs = step.observation.copy()
        obs["image"] = tf.constant(rng.integers(0, 256, (b, 256, 320, 3), dtype=np.uint8))
        obs["natural_language_embedding"] = tf.constant(rng.standard_normal((b, 512), dtype=np.float32))
        step = step._replace(observation=obs, step_type=tf.ones((b,), tf.int32))   # MID steps
        state = policy.get_initial_state(b)
        t = time_steps(policy, step, state, warmup, iters)
        record["runs"].append({"batch": b, **t, "steps_per_s": b / t["median_ms"] * 1e3})
        print(f"  batch {b}: median {t['median_ms']:.2f} ms  p95 {t['p95_ms']:.2f} ms  min {t['min_ms']:.2f} ms")
    record["nvidia_smi_after"] = nvidia_smi()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{slug}-{mode}{'-quick' if args.quick else ''}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
