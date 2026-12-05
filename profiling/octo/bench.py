"""Time the released Octo checkpoints at batch 1, as the Octo code runs them.

Loads octo-small-1.5 and octo-base-1.5 (Hugging Face rail-berkeley, pinned revisions downloaded by run.sh) with
the released octo package and times one model.sample_actions call per step. sample_actions is a single
jax.jit-compiled XLA program: T5 on the instruction, both cameras' CNNs on both frames, one transformer pass over
690 tokens and 20 denoising steps of the diffusion head. The inputs are random: two frames from a 256 x 256
workspace camera and a 128 x 128 wrist camera, and the instruction "pick up the apple", all placed on the GPU once.

Usage (inside the venv that run.sh builds):
    python profiling/octo/bench.py --checkpoint octo-small-1.5=/workspace/octo-ckpt/octo-small-1.5 \
        --checkpoint octo-base-1.5=/workspace/octo-ckpt/octo-base-1.5 --out results/octo/<gpu> [--quick]
"""

import argparse
import json
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")              # TensorFlow is only imported by Octo's data utilities
import jax                                             # noqa: E402
import jaxlib                                          # noqa: E402
from octo.model.octo_model import OctoModel           # noqa: E402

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


def time_steps(step, warmup, iters):
    """Median of `iters` steps after `warmup`. block_until_ready waits for the GPU. The first call compiles."""
    t0 = time.perf_counter()
    jax.block_until_ready(step())
    compile_s = time.perf_counter() - t0
    for _ in range(warmup):
        jax.block_until_ready(step())
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        jax.block_until_ready(step())
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return {"median_ms": statistics.median(times), "p95_ms": times[int(round(0.95 * (len(times) - 1)))],
            "min_ms": times[0], "iters": iters, "first_call_s": compile_s}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--quick", action="store_true", help="smoke test: 3 warmup and 5 timed steps")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev = jax.devices()[0]
    assert dev.platform == "gpu", "JAX sees no GPU."
    gpu = dev.device_kind
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    warmup, iters = (3, 5) if args.quick else (args.warmup, args.iters)
    print(f"GPU: {gpu}  JAX {jax.__version__}  jaxlib {jaxlib.__version__}")

    record = {"gpu": gpu, "env": {"jax": jax.__version__, "jaxlib": jaxlib.__version__, "python": platform.python_version(),
                                  "default_matmul_precision": str(jax.config.jax_default_matmul_precision),
                                  "quick": args.quick, "warmup": warmup, "iters": iters, "git": git_state(),
                                  "timestamp": datetime.now(timezone.utc).isoformat()},
              "nvidia_smi_before": nvidia_smi(), "runs": []}
    rng = np.random.default_rng(0)
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        model = OctoModel.load_pretrained(path)
        leaves = jax.tree_util.tree_leaves_with_path(model.params)
        n_all = sum(int(np.prod(x.shape)) for _, x in leaves)
        n_t5 = sum(int(np.prod(x.shape)) for p, x in leaves if "hf_model" in jax.tree_util.keystr(p))
        obs = {"image_primary": rng.integers(0, 256, (1, 2, 256, 256, 3), dtype=np.uint8),
               "image_wrist": rng.integers(0, 256, (1, 2, 128, 128, 3), dtype=np.uint8),
               "timestep_pad_mask": np.ones((1, 2), dtype=bool)}
        task = model.create_tasks(texts=["pick up the apple"])
        obs, task = jax.device_put(obs), jax.device_put(task)
        key = jax.random.PRNGKey(0)
        step = lambda: model.sample_actions(obs, task, rng=key)
        actions = step()
        t = time_steps(step, warmup, iters)
        record["runs"].append({"model": name, "checkpoint": path, "params": n_all, "params_t5": n_t5,
                               "params_without_t5": n_all - n_t5, "actions_shape": list(actions.shape), **t,
                               "steps_per_s": 1e3 / t["median_ms"]})
        print(f"  {name}: {(n_all - n_t5) / 1e6:.1f}M + T5 {n_t5 / 1e6:.1f}M parameters, actions {tuple(actions.shape)}, "
              f"median {t['median_ms']:.2f} ms  p95 {t['p95_ms']:.2f} ms  min {t['min_ms']:.2f} ms  first call {t['first_call_s']:.1f} s")
    record["nvidia_smi_after"] = nvidia_smi()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{slug}{'-quick' if args.quick else ''}.json"
    path.write_text(json.dumps(record, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
