# OpenVLA benchmark

Times OpenVLA ([openvla/openvla-7b](https://huggingface.co/openvla/openvla-7b)) and OpenVLA-OFT
([the checkpoint fine-tuned on all four LIBERO suites](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10))
at batch 1 in PyTorch, with the released weights in BF16, eager and as one CUDA graph per step. `bench.py`'s docstring
says what one step is and how it differs from the released `predict_action`. `plot_results.py` draws the note's figures.

## Where it runs

- **RunPod A100 SXM 80GB and RTX 4090,** template `x9ybswpi6c`, with a container disk of at least 60 GB: the two
  checkpoints are 30.5 GB and do not fit in `/workspace`'s quota next to anything else. `run.sh` builds its own venv.
- **Thor,** in the active venv with PyTorch for Thor. `run.sh` installs the pinned packages into a separate folder.

## Run

```bash
git checkout <commit>                    # the commit recorded in run-info.txt
bash profiling/openvla/run.sh            # quick test, then eager and CUDA-graph timing of both models
bash profiling/openvla/run.sh timeline   # kernel-by-kernel timeline of one step of each
```

Without a GPU, `python profiling/openvla/bench.py --code DIR --dry-run` checks both steps with random weights and 2 Llama
layers. `DIR` needs openvla-7b's `.py`, config and tokenizer files, not its weights.

## Output

`results/openvla/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>.json` | Every step's latency, median, p95 and min for each model, eager and CUDA graph, the check against `generate()`, clocks, power, peak memory, versions |
| `<gpu>-quick.json` | The smoke test |
| `timeline/timeline-openvla-b1.json`, `timeline/timeline-oft-b1.json` | Every kernel of one CUDA-graph step with its start, duration, type, FLOPs, bytes and part of the step: vision, prefill, decode or action |
| `run-info.txt` | Date, commit, pinned checkpoints, pod |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
