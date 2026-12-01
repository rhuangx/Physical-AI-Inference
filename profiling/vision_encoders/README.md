# Vision encoder benchmark

Measures SigLIP So400m/14 (224 and 384) and DINOv2 ViT-L/14 (224) in BF16, eager and CUDA-graph, against the roofline estimates in section 2 of the Vision Encoders note.

## Pods used

| GPU | RunPod GPU id | Cloud | Template |
|---|---|---|---|
| A100 SXM 80GB | `NVIDIA A100-SXM4-80GB` | Secure | `x9ybswpi6c` (`runpod/pytorch:2.2.0-cu1320-torch2150-ubuntu2404`) |
| RTX 4090 | `NVIDIA GeForce RTX 4090` | Secure | same |

GPU clocks are not locked (RunPod containers cannot). Each run records clocks, power, the host CPU and the git commit instead.

## Run

On the pod:

```bash
cd /workspace
git clone https://github.com/rhuangx/Physical-AI-Inference.git
cd Physical-AI-Inference
git checkout <commit>                      # the commit recorded in run-info.txt
bash profiling/vision_encoders/run.sh      # quick smoke test, then full sweep
bash profiling/vision_encoders/run.sh profile   # kernel-level profile (kernel_profile.py)
```

## Output

`results/vision-encoders/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json`, `<gpu>-quick.json` | Every timing, the roofline prediction, versions, host CPU, git commit, clocks before and after |
| `full.log`, `quick.log` | Console output, including the Markdown table |
| `run-info.txt` | Date, commit, pod id, data center |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
| `profile/` | Same env files as above, plus `profile-summary.json` and `profile.log`. Per pass: GPU busy vs wall time, time by kernel type, matmul blocks vs SM count, slowest kernels |
| `profile/trace-<config>-b<batch>.json` | Raw Chrome traces (open in Perfetto or chrome://tracing) |
