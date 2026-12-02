# Language model benchmark

Measures Gemma 2B (π0, π0.5) and Llama 2 7B (OpenVLA) at batch 1 in BF16, with CUDA graphs and eager: prefill against prompt length, and decode per token against KV-cache length. The models are rebuilt from their shapes with random weights, so nothing is downloaded. `plot_results.py` draws the section 3 figures of the Language Models note.

## Pods used

Same pods and Thor setup as [`../vision_encoders/README.md`](../vision_encoders/README.md): RunPod A100 SXM 80GB and RTX 4090 on template `x9ybswpi6c`, and Jetson AGX Thor in MAXN with clocks pinned.

## Run

On the pod:

```bash
cd /workspace
git clone https://github.com/rhuangx/Physical-AI-Inference.git
cd Physical-AI-Inference
git checkout <commit>                            # the commit recorded in run-info.txt
bash profiling/language_models/run.sh            # quick smoke test, then full sweep
bash profiling/language_models/run.sh profile    # kernel profile of one prefill and one decode step
bash profiling/language_models/run.sh timeline   # kernel-by-kernel timeline of π0 prefill and one OpenVLA decode step
```

Then, on any machine with the results:

```bash
python profiling/language_models/plot_results.py
```

## Output

`results/language-models/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json`, `<gpu>-quick.json` | Every timing with its FLOPs and bytes, versions, host CPU, git commit, clocks before and after |
| `full.log`, `quick.log` | Console output |
| `run-info.txt` | Date, commit, whether the profiling code had local changes |
| `jetson.txt` (Jetson only) | L4T release, `nvpmodel` power mode, `tegrastats` sample |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
| `profile/` | Same env files, plus `profile-summary.json` and `profile.log`: GPU busy time, time by kernel type and the slowest kernels for Gemma prefill at 800 tokens, Llama prefill at 280 and decode at 280 for both |
| `profile/trace-*.json` | Raw Chrome traces, not committed |
| `timeline/` | `timeline-gemma2b-prefill-800.json` and `timeline-llama2_7b-decode-280.json`: every kernel of one CUDA-graph pass with its start, duration, type, FLOPs and bytes (see `../vision_encoders/timeline.py`), plus `timeline-summary.json` and `timeline.log` |
