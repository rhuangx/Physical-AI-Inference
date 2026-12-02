# Action expert benchmark

Measures π0's action expert sampling one action chunk with flow matching, at batch 1 in BF16, with CUDA graphs and eager. It sweeps the number of denoising steps (1 to 10, at 50 actions) and the chunk length (10 to 200 actions, at 10 steps), always attending to an 800-token language model prefix. The expert is rebuilt from its shapes with random weights, and the prefix KV cache is random, so nothing is downloaded and Gemma never runs.

## Pods used

Same pods and Thor setup as [`../vision_encoders/README.md`](../vision_encoders/README.md): RunPod A100 SXM 80GB and RTX 4090 on template `x9ybswpi6c`, and Jetson AGX Thor in MAXN with clocks pinned.

## Run

On the pod:

```bash
cd /workspace
git clone https://github.com/rhuangx/Physical-AI-Inference.git
cd Physical-AI-Inference
git checkout <commit>                                    # the commit recorded in run-info.txt
bash profiling/diffusion_flow_matching/run.sh            # quick smoke test, then full sweep
bash profiling/diffusion_flow_matching/run.sh profile    # kernel profile of one 10-step sample
bash profiling/diffusion_flow_matching/run.sh timeline   # kernel-by-kernel timeline of one denoising step
```

## Output

`results/diffusion-flow-matching/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json`, `<gpu>-quick.json` | Every timing with its FLOPs, bytes and share of peak bandwidth, versions, host CPU, git commit, clocks before and after |
| `full.log`, `quick.log` | Console output |
| `run-info.txt` | Date, commit, whether the profiling code had local changes |
| `jetson.txt` (Jetson only) | L4T release, `nvpmodel` power mode, `tegrastats` sample |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
| `profile/` | Same env files, plus `profile-summary.json` and `profile.log`: GPU busy time, time by kernel type and the slowest kernels for 10 steps at 50 actions |
| `profile/trace-*.json` | Raw Chrome traces, not committed |
| `timeline/` | `timeline-expert-1step-50actions.json`: every kernel of one CUDA-graph step with its start, duration, type, FLOPs and bytes (see `../vision_encoders/timeline.py`), plus `timeline-summary.json` and `timeline.log` |
