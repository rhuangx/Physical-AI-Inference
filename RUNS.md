# Runs to fill the TODOs

Every `<!-- TODO(run): … -->` in the posts is filled by one of the commands below. Each command writes to
`results/<post>/<gpu>/...` with `run-info.txt`, `pip-freeze.txt` and `nvidia-smi.txt`. After the runs, copy the
results folders back, run the post's plot script, then replace each TODO with the numbers from the files.

Check the code first, without a GPU:

```bash
# RT-1, CPU dry run: builds the port, checks its tokens against forward(), asserts the single pass gives the same
# 11 tokens, checks every block range opens, times 3 steps per schedule. Needs a venv with requirements_torch.txt.
git clone https://github.com/maruya24/pytorch_robotics_transformer.git /tmp/rt1-src/pytorch_robotics_transformer
git -C /tmp/rt1-src/pytorch_robotics_transformer checkout 9c7057ac72cd652d93b465f9d7b76ec98a42473e
python profiling/rt1/bench_torch.py --src /tmp/rt1-src --dry-run

# Every saved kernel name has an op-class rule (exits nonzero otherwise)
python profiling/common/op_class.py results/*/*/timeline/timeline-*.json results/rt-1/torch/*/timeline/timeline-*.json
```

## Where to run

- **A100 SXM 80GB and RTX 4090:** RunPod, template `x9ybswpi6c`. On each pod:
  `cd /workspace && git clone https://github.com/rhuangx/Physical-AI-Inference.git && cd Physical-AI-Inference && git checkout <commit>`.
  `/workspace` has a 30 GB quota: `run_torch.sh` keeps its package cache on the container disk.
- **Thor:** on the host, in the venv with PyTorch for Thor, MAXN and clocks pinned, as for the other notes:
  `sudo nvpmodel -m 0 && sudo jetson_clocks && source .venv/bin/activate`. Restore `sudo nvpmodel -m 3` afterwards.
- Nsight Compute (`ncu`) and Nsight Systems (`nsys`) must be on the PATH for the `ncu` and `nsys` modes. On RunPod
  they come with the CUDA toolkit image, on Thor with JetPack.

## RT-1 (docs/vla-profiling/rt-1.md)

The default and `timeline` commands are done on all three GPUs. The single-pass schedule was only timed on Thor, so the A100 and the RTX 4090 need the default command again:

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/rt1/run_torch.sh` | `results/rt-1/torch/<gpu>/<gpu>.json`: released and single-pass schedules, eager and CUDA graph, 1,000 steps each, every step's latency, clocks and power, peak and reserved memory | 3.1 timing line, 3.2 (`ideal-vs-measured.svg`) and single-pass speedup, per-step latency plots in the results folder |
| `bash profiling/rt1/run_torch.sh timeline` | `results/rt-1/torch/<gpu>/timeline/timeline-rt1-b1.json` | 3.2 (block split) and 3.3 (`timeline.svg`) |
| `bash profiling/rt1/run_torch.sh ncu` | `results/rt-1/torch/<gpu>/ncu/ncu-<block>.csv` and `ncu-summary.json` | inspection only: measured DRAM bytes vs 1.94 GB, the Tensor Core check of the op-class table |
| `bash profiling/rt1/run_torch.sh nsys` | `results/rt-1/torch/<gpu>/nsys/nsys-rt1.nsys-rep` and its CSV reports | inspection only (block ranges on a timeline in the Nsight Systems GUI) |

Then on the Mac: `python3 profiling/rt1/plot_results.py` draws every figure whose data now exists.

Check after the `ncu` run: `ncu-summary.json`'s `tensor_core_check.ok` must be true. Matmul kernels without Tensor
Core activity other than the known SIMT ones (`sgemm`, `gemv`, `dot`) mean a rule in `profiling/common/op_class.py`
is wrong. On Thor, first confirm the tensor pipe metric's name with `ncu --query-metrics --chip <chip> | grep tensor`
and update `TENSOR["blackwell"]` in `profiling/common/ncu.py` if it differs.

## Octo (docs/vla-profiling/octo.md)

Done on all three GPUs with `bash profiling/octo/run.sh` and `bash profiling/octo/run.sh timeline`. Thor uses random weights
(see `profiling/octo/README.md`).

## OpenVLA (docs/vla-profiling/openvla.md)

Done on the A100, the RTX 4090 and Thor. Pods need a container disk of at least 60 GB for the two checkpoints.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/openvla/run.sh` | `results/openvla/<gpu>/<gpu>.json`: OpenVLA and OpenVLA-OFT, eager and CUDA graph, 1,000 steps each | 3.1 and 3.2 |
| `bash profiling/openvla/run.sh timeline` | `results/openvla/<gpu>/timeline/timeline-openvla-b1.json` and `timeline-oft-b1.json` | 3.2 (block split) and 3.3 |

## π0 and π0.5 (docs/vla-profiling/pi.md)

Done on the A100, the RTX 4090 and Thor. Pods need a container disk of at least 60 GB for the two checkpoints.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/pi/run.sh` | `results/pi/<gpu>/<gpu>.json`: π0 and π0.5, eager and CUDA graph, 1,000 steps each | 3.1 and 3.2 |
| `bash profiling/pi/run.sh timeline` | `results/pi/<gpu>/timeline/timeline-pi0-b1.json` and `timeline-pi05-b1.json` | 3.2 (block split) and 3.3 |

## GR00T N1.7 (docs/vla-profiling/groot.md)

Done on the A100, the RTX 4090 and Thor.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/groot/run.sh` | `results/groot/<gpu>/<gpu>.json`: eager and CUDA graph, 1,000 steps each | 3.1 and 3.2 |
| `bash profiling/groot/run.sh timeline` | `results/groot/<gpu>/timeline/timeline-groot-b1.json` | 3.2 (block split) and 3.3 |

## Building-block posts

Run on the A100, the RTX 4090 and Thor. On RunPod these use the pod's PyTorch (`profiling/vision_encoders/requirements.txt`
adds timm), on Thor the active venv.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/vision_encoders/run.sh` | `results/vision-encoders/<gpu>/<gpu>.json` with 1,000 steps per run, clocks, power and peak memory | refreshed timings in section 3 (no TODO needs this run) |
| `bash profiling/vision_encoders/run.sh ncu` | `results/vision-encoders/<gpu>/ncu/ncu-siglip224-b1.csv`, `ncu-summary-siglip224-b1.json` | Vision Encoders 3.3 `utilization.svg` (matmul, vector, whole pass: % of peak FLOP/s, % of peak DRAM bandwidth, SM busy) |
| `bash profiling/language_models/run.sh` | `results/language-models/<gpu>/<gpu>.json`, same additions | refreshed timings in section 3 (no TODO needs this run) |
| `bash profiling/language_models/run.sh timeline` | `results/language-models/<gpu>/timeline/timeline-llama2_7b-prefill-280.json` (new case), plus the existing two | Language Models 3.3 OpenVLA prefill matmul / vector / idle split |
| `bash profiling/language_models/run.sh ncu` | `results/language-models/<gpu>/ncu/ncu-summary-<case>.json` for `gemma2b-prefill-800`, `llama2_7b-prefill-280`, `llama2_7b-decode-280` | Language Models 3.3 `utilization-<case>.svg` |
| `bash profiling/diffusion_flow_matching/run.sh` | `results/diffusion-flow-matching/<gpu>/<gpu>.json`, same additions | refreshed timings in section 3 (no TODO needs this run) |
| `bash profiling/diffusion_flow_matching/run.sh ncu` | `results/diffusion-flow-matching/<gpu>/ncu/ncu-summary-expert-1step-50actions.json` | Diffusion & Flow Matching 3.3 `utilization.svg` |

`nsys` mode exists for each of the three (`run.sh nsys`) for inspection in the Nsight Systems GUI. It feeds no figure.

Then on the Mac: `python3 profiling/<post>/plot_results.py` for each post, and `python3 profiling/putting_it_together/plot_results.py`,
which reads the other three.
