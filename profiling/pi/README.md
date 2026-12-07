# π0 and π0.5 benchmark

Times π0 and π0.5 at batch 1 in PyTorch, with [openpi](https://github.com/Physical-Intelligence/openpi)'s released code and the
released base weights in PyTorch format ([pi0_base](https://huggingface.co/lerobot/pi0_base),
[pi05_base](https://huggingface.co/lerobot/pi05_base)), eager and as one CUDA graph per step. `bench.py`'s docstring says what one
step is and how it differs from the released `sample_actions`. `plot_results.py` draws the note's figures.

## Run

On a RunPod A100 SXM 80GB or RTX 4090, template `x9ybswpi6c`, with a container disk of at least 60 GB, or on
Thor in the active venv with PyTorch for Thor, in the maximum power mode (`sudo nvpmodel -m 0 && sudo jetson_clocks`):

```bash
git checkout <commit>               # the commit recorded in run-info.txt
bash profiling/pi/run.sh            # quick test, then eager and CUDA-graph timing of both models
bash profiling/pi/run.sh timeline   # kernel-by-kernel timeline of one step of each
```

To use a π0.5 checkpoint that is already on the machine, set `PI05_DIR` to its folder for both commands. On Thor it defaults
to the LIBERO fine-tune in `~/vla-inference/models`, which has the same layers and sizes as `pi05_base`.

## Output

`results/pi/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json` | Every step's latency, median, p95 and min for each model, eager and CUDA graph, the check against `sample_actions`, clocks, power, peak memory, versions |
| `<gpu>-quick.json` | The smoke test |
| `timeline/timeline-pi0-b1.json`, `timeline/timeline-pi05-b1.json` | Every kernel of one CUDA-graph step with its start, duration, type, FLOPs, bytes and part of the step: vision, prefill or action |
| `run-info.txt` | Date, commit, pinned code and checkpoints, pod |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
