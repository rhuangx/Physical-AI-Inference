"""Measure the attainable BF16 matmul rate and memory bandwidth of this GPU.

The roofline in section 2 uses spec-sheet peaks. This script measures what the GPU
actually reaches with large, well-shaped work, so measured encoder times can also be
compared with attainable peaks:
  - matmul: square BF16 matmuls (4096, 8192, 16384), best TFLOPS
  - bandwidth: copying and adding large BF16 tensors, best GB/s

Usage (from the repo root):  python profiling/vision_encoders/peak_check.py
Writes results/vision-encoders/<gpu>/peak-check.json
"""

import json
import re
from pathlib import Path

import torch

from bench import git_state, host_cpu, nvidia_smi


def time_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def main():
    assert torch.cuda.is_available(), "This check needs a CUDA GPU."
    props = torch.cuda.get_device_properties(0)
    dev, dt = "cuda", torch.bfloat16
    out = {"gpu": props.name, "num_sms": props.multi_processor_count,
           "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "host_cpu": host_cpu(), "git": git_state()},
           "nvidia_smi_before": nvidia_smi(), "matmul": [], "bandwidth": []}
    print(f"GPU: {props.name}  SMs: {props.multi_processor_count}")

    with torch.inference_mode():
        for n in (4096, 8192, 16384):
            a, b = torch.randn(n, n, device=dev, dtype=dt), torch.randn(n, n, device=dev, dtype=dt)
            ms = time_ms(lambda: a @ b, iters=20 if n == 16384 else 50)
            tflops = 2 * n**3 / ms / 1e9
            out["matmul"].append({"n": n, "ms": ms, "tflops": tflops})
            print(f"  matmul {n:>5}^3 BF16: {ms:8.3f} ms  {tflops:7.1f} TFLOPS")
            del a, b

        numel = 512 * 2**20  # 1 GiB per BF16 tensor
        x, y, z = (torch.randn(numel, device=dev, dtype=dt) for _ in range(3))
        for name, fn, nbytes in (("copy", lambda: y.copy_(x), 2 * 2 * numel),     # read x, write y
                                 ("add", lambda: torch.add(x, y, out=z), 3 * 2 * numel)):  # read x, y, write z
            ms = time_ms(fn)
            gbs = nbytes / ms / 1e6
            out["bandwidth"].append({"op": name, "ms": ms, "gb_per_s": gbs})
            print(f"  {name:>4} 1 GiB BF16:  {ms:8.3f} ms  {gbs:7.1f} GB/s")

    out["nvidia_smi_after"] = nvidia_smi()
    out["best_tflops"] = max(m["tflops"] for m in out["matmul"])
    out["best_gb_per_s"] = max(b["gb_per_s"] for b in out["bandwidth"])
    slug = re.sub(r"[^a-z0-9]+", "-", props.name.lower()).strip("-")
    path = Path(__file__).resolve().parents[2] / "results" / "vision-encoders" / slug / "peak-check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"Best: {out['best_tflops']:.1f} TFLOPS, {out['best_gb_per_s']:.1f} GB/s\nSaved {path}")


if __name__ == "__main__":
    main()
