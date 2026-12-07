# GR00T N1.7 benchmark

Times GR00T N1.7 at batch 1 in PyTorch, with NVIDIA's released [code](https://github.com/NVIDIA/Isaac-GR00T) and the released
[LIBERO checkpoint](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) (`libero_10`) in BF16, eager and as one CUDA graph per step.
`bench.py`'s docstring says what one step is and how it differs from the released `get_action`. `plot_results.py` draws the note's
figures. No gated download is needed.

## Run

On a RunPod A100 SXM 80GB or RTX 4090, template `x9ybswpi6c`, or on Thor in the active venv with PyTorch for Thor, in the maximum
power mode (`sudo nvpmodel -m 0 && sudo jetson_clocks`) and with nothing else on the GPU:

```bash
git checkout <commit>                  # the commit recorded in run-info.txt
bash profiling/groot/run.sh            # quick test, then eager and CUDA-graph timing
bash profiling/groot/run.sh timeline   # kernel-by-kernel timeline of one step
```

## Output

`results/groot/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json` | Every step's latency, median, p95 and min, eager and CUDA graph, the check against `get_action`, clocks, power, peak memory, versions |
| `<gpu>-quick.json` | The smoke test |
| `timeline/timeline-groot-b1.json` | Every kernel of one CUDA-graph step with its start, duration, type, FLOPs, bytes and part of the step: vision, prefill or action |
| `run-info.txt` | Date, commit, pinned code and checkpoint, pod |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
