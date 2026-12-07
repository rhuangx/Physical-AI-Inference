# RT-1 benchmark

Times and profiles RT-1 at batch 1 in PyTorch, with
[maruya24/pytorch_robotics_transformer](https://github.com/maruya24/pytorch_robotics_transformer), a translation of
Google's code, pinned by `run_torch.sh`. The weights are random in the released shapes, FP32 with TF32 matrix math. One
step encodes the newest frame and runs the transformer 11 times over 114 tokens. `bench_torch.py` checks that its step
predicts the same action tokens as the port's `forward()`. `plot_results.py` draws the RT-1 note's figures.

## Pods used

RunPod A100 SXM 80GB and RTX 4090 on template `x9ybswpi6c`. `run_torch.sh` builds its own Python 3.10 venv.

## Run

On the pod, from the repo root, at the commit recorded in `run-info.txt`:

```bash
bash profiling/rt1/run_torch.sh            # quick test, then eager and CUDA-graph timing
bash profiling/rt1/run_torch.sh profile    # kernel profile of one step
bash profiling/rt1/run_torch.sh timeline   # kernel-by-kernel timeline of one step
bash profiling/rt1/run_torch.sh ncu        # Nsight Compute per model block (slow)
bash profiling/rt1/run_torch.sh nsys       # Nsight Systems trace
```

Results go to `results/rt-1/torch/<gpu>/`. The runs still to do are listed in `RUNS.md`.
