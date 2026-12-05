# Octo benchmark

Times the released Octo checkpoints as the Octo code runs them: `octo-small-1.5` and `octo-base-1.5` from
Hugging Face `rail-berkeley`, loaded with [octo-models/octo](https://github.com/octo-models/octo) and run in JAX
0.4.20 at batch 1. Each step is one `sample_actions` call, a single XLA program compiled with `jax.jit`: T5 on the
instruction, both cameras' CNNs on two frames, one transformer pass over 690 tokens and 20 denoising steps.
`plot_results.py` draws the Octo note's figures.

## Pods used

RunPod A100 SXM 80GB and RTX 4090 on template `x9ybswpi6c`. `run.sh` builds its own Python 3.10 venv. Thor is
not covered: JAX 0.4.20 has no build for it.

## Run

On the pod:

```bash
cd /workspace
git clone https://github.com/rhuangx/Physical-AI-Inference.git
cd Physical-AI-Inference
git checkout <commit>                 # the commit recorded in run-info.txt
bash profiling/octo/run.sh            # pinned code and checkpoints, venv, quick test, then the timed run
```

## Output

`results/octo/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json` | Per model: median, p95 and min time per step at batch 1, first-call compile time, parameter counts, versions, git commit, clocks before and after |
| `<gpu>-quick.json` | The smoke test |
| `quick.log`, `full.log` | Console output |
| `run-info.txt` | Date, commit, pinned code and checkpoints, pod |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
