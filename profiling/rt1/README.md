# RT-1 benchmark

Times the released RT-1 checkpoint as Google shipped it: `rt1main` from
[google-research/robotics_transformer](https://github.com/google-research/robotics_transformer) (RT-1 trained on
700 tasks), a TF-Agents SavedModel with FP32 weights, run in TensorFlow 2.15 at batch 1, the only batch size the SavedModel accepts. Each timed step feeds
the policy state (the 6-frame history and the action tokens) returned by the step before. `plot_results.py` draws
the RT-1 note's figures.

## Pods used

RunPod A100 SXM 80GB and RTX 4090 on template `x9ybswpi6c`. `run.sh` builds its own Python 3.11 venv for
TensorFlow 2.15. Thor is not covered yet: it has no working TensorFlow GPU build.

## Run

On the pod:

```bash
cd /workspace
git clone https://github.com/rhuangx/Physical-AI-Inference.git
cd Physical-AI-Inference
git checkout <commit>                 # the commit recorded in run-info.txt
bash profiling/rt1/run.sh             # downloads the pinned checkpoint, builds the venv, quick test, then default and XLA
```

## Output

`results/rt-1/<gpu>/`:

| File | Contents |
|---|---|
| `<gpu>-default.json`, `<gpu>-xla-auto.json` | Median, p95 and min time per step at batch 1, versions, git commit, clocks before and after |
| `<gpu>-default-quick.json` | The smoke test |
| `quick.log`, `full.log`, `xla.log` | Console output |
| `run-info.txt` | Date, commit, pinned checkpoint, pod |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
