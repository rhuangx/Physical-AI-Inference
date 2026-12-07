# Octo benchmark

Times and profiles Octo-Base at batch 1 in PyTorch. Octo was released in JAX ([octo-models/octo](https://github.com/octo-models/octo)),
so this runs the unofficial PyTorch port [emb-ai/octo-pytorch](https://github.com/emb-ai/octo-pytorch) with the
released `octo-base-1.5` weights, read from the JAX checkpoint, and T5-base from Hugging Face. FP32 weights with TF32
matrix math. One step is T5 on the instruction, both cameras' CNNs on two frames, one transformer pass over 690 tokens
and 20 denoising steps, timed eager and as one CUDA graph. `plot_results.py` draws the Octo note's figures.

## Pods used

RunPod A100 SXM 80GB and RTX 4090 on template `x9ybswpi6c`. `run.sh` builds its own Python 3.10 venv: PyTorch, plus
the CPU-only JAX and TensorFlow stack the port needs to read the checkpoint. On Thor, `run.sh` uses the active venv's
PyTorch and builds the same model from its config with random weights and the released T5, since the JAX and TensorFlow
versions that read the checkpoint do not install there.

## Run

On the pod:

```bash
cd /workspace
git clone https://github.com/rhuangx/Physical-AI-Inference.git
cd Physical-AI-Inference
git checkout <commit>                 # the commit recorded in run-info.txt
bash profiling/octo/run.sh            # pinned port and checkpoint, venv, quick test, then eager and CUDA-graph timing
bash profiling/octo/run.sh profile    # kernel profile of one step
bash profiling/octo/run.sh timeline   # kernel-by-kernel timeline of one step
```

## Output

`results/octo/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json` | Median, p95 and min time per step, eager and CUDA graph, parameter counts, the head check, versions, git commit, clocks |
| `<gpu>-quick.json` | The smoke test |
| `profile/profile-summary.json` | Share of GPU time by kernel type for one step |
| `timeline/timeline-octo-base-b1.json` | Every kernel of one CUDA-graph step with its start, duration, type, FLOPs and bytes |
| `run-info.txt` | Date, commit, pinned port and checkpoint, pod |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
