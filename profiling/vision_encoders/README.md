# Vision encoder benchmark

Measures SigLIP So400m/14 (224 and 384) and DINOv2 ViT-L/14 (224) in BF16, eager and CUDA-graph, against the roofline estimates in section 2 of the Vision Encoders note.

## Pods used

| GPU | RunPod GPU id | Cloud | Template |
|---|---|---|---|
| A100 SXM 80GB | `NVIDIA A100-SXM4-80GB` | Secure | `x9ybswpi6c` (`runpod/pytorch:2.2.0-cu1320-torch2150-ubuntu2404`) |
| RTX 4090 | `NVIDIA GeForce RTX 4090` | Secure | same |

GPU clocks are not locked (RunPod containers cannot). Each run records clocks, power, the host CPU and the git commit instead.

### Jetson AGX Thor

Run on the host, in a venv with PyTorch for Thor (the results so far used `torch 2.13.0+cu132`, recorded in `pip-freeze.txt`), with the board in its maximum power mode and clocks pinned:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks           # MAXN power mode, clocks pinned
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.get_device_properties(0).multi_processor_count, 'SMs')"   # 20 SMs in MAXN
```

`run.sh` then also saves `jetson.txt`: the L4T release, power mode, clock state and 5 s of `tegrastats`.

## Run

On the pod:

```bash
cd /workspace
git clone https://github.com/rhuangx/Physical-AI-Inference.git
cd Physical-AI-Inference
git checkout <commit>                      # the commit recorded in run-info.txt
bash profiling/vision_encoders/run.sh      # quick smoke test, then full sweep
bash profiling/vision_encoders/run.sh profile   # kernel-level profile (kernel_profile.py)
bash profiling/vision_encoders/run.sh timeline  # kernel-by-kernel timeline of SigLIP 224 at batch 1 (timeline.py)
python profiling/vision_encoders/peak_check.py  # attainable BF16 TFLOPS and GB/s
```

## Output

`results/vision-encoders/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json`, `<gpu>-quick.json` | Every timing, the roofline prediction, versions, host CPU, git commit, clocks before and after |
| `full.log`, `quick.log` | Console output, including the Markdown table |
| `run-info.txt` | Date, commit, pod id, data center, NGC container version |
| `jetson.txt` (Jetson only) | L4T release, `nvpmodel` power mode, `jetson_clocks` state, `tegrastats` sample |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
| `profile/` | Same env files as above, plus `profile-summary.json` and `profile.log`. Per pass: GPU busy vs wall time, time by kernel type, matmul blocks vs SM count, slowest kernels |
| `peak-check.json` | Attainable BF16 matmul TFLOPS and copy/add GB/s, with SM count and clocks |
| `profile/trace-<config>-b<batch>.json` | Raw Chrome traces (open in Perfetto or chrome://tracing) |
| `timeline/` | `timeline-siglip224-b1.json`: every kernel of one CUDA-graph pass with its start, duration, type, FLOPs and bytes, plus `timeline-summary.json` and `timeline.log` |
