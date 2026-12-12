# Runs

The commands behind the posts' numbers, and optional extra runs. Each command writes to
`results/<post>/<gpu>/...` with `run-info.txt`, `pip-freeze.txt` and `nvidia-smi.txt`. After the runs, copy the
results folders back, run the post's plot script, then update the post with the numbers from the files.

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

- **RTX 4090:** RunPod, template `x9ybswpi6c`. On each pod:
  `cd /workspace && git clone https://github.com/rhuangx/Physical-AI-Inference.git && cd Physical-AI-Inference && git checkout <commit>`.
  `/workspace` has a 30 GB quota: `run_torch.sh` keeps its package cache on the container disk.
- **Thor:** on the host, in the venv with PyTorch for Thor, MAXN and clocks pinned, as for the other notes:
  `sudo nvpmodel -m 0 && sudo jetson_clocks && source .venv/bin/activate`. Restore `sudo nvpmodel -m 3` afterwards.
- Nsight Compute (`ncu`) and Nsight Systems (`nsys`) must be on the PATH for the `ncu` and `nsys` modes. On RunPod
  they come with the CUDA toolkit image, on Thor with JetPack.

## RT-1 (docs/vla-profiling/rt-1.md)

The default and `timeline` commands are done on both GPUs. The single-pass schedule was only timed on Thor, so the RTX 4090 needs the default command again:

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

Done on both GPUs with `bash profiling/octo/run.sh` and `bash profiling/octo/run.sh timeline`. Thor uses random weights
(see `profiling/octo/README.md`).

## OpenVLA (docs/vla-profiling/openvla.md)

Done on the RTX 4090 and Thor. Pods need a container disk of at least 60 GB for the two checkpoints.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/openvla/run.sh` | `results/openvla/<gpu>/<gpu>.json`: OpenVLA and OpenVLA-OFT, eager and CUDA graph, 1,000 steps each | 3.1 and 3.2 |
| `bash profiling/openvla/run.sh timeline` | `results/openvla/<gpu>/timeline/timeline-openvla-b1.json` and `timeline-oft-b1.json` | 3.2 (block split) and 3.3 |

## π0 and π0.5 (docs/vla-profiling/pi.md)

Done on the RTX 4090 and Thor. Pods need a container disk of at least 60 GB for the two checkpoints.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/pi/run.sh` | `results/pi/<gpu>/<gpu>.json`: π0 and π0.5, eager and CUDA graph, 1,000 steps each | 3.1 and 3.2 |
| `bash profiling/pi/run.sh timeline` | `results/pi/<gpu>/timeline/timeline-pi0-b1.json` and `timeline-pi05-b1.json` | 3.2 (block split) and 3.3 |

## GR00T N1.7 (docs/vla-profiling/groot.md)

Done on the RTX 4090 and Thor.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/groot/run.sh` | `results/groot/<gpu>/<gpu>.json`: eager and CUDA graph, 1,000 steps each | 3.1 and 3.2 |
| `bash profiling/groot/run.sh timeline` | `results/groot/<gpu>/timeline/timeline-groot-b1.json` | 3.2 (block split) and 3.3 |

## DreamZero (docs/wam-profiling/dreamzero.md)

Thor only, since the 45.8 GB of BF16 weights do not fit the RTX 4090. `run.sh` runs the released server's model in NVIDIA's
PyTorch container (see `profiling/dreamzero/README.md`). Thor is shared: run it on the host as it is, without changing
the power mode or clocks, which the script records. It stops without timing while another process is on the GPU or less
than 100 GiB of memory is available. `bash profiling/dreamzero/run.sh setup` downloads about 128 GB of weights first.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/dreamzero/run.sh` | `results/dreamzero/nvidia-thor/nvidia-thor.json`: 5 cycles of 4 calls after 2 warm-up cycles, every call's latency, per position in the cycle and per cycle, each part's time per call, peak memory | 3.1 and 3.2 |
| `bash profiling/dreamzero/run.sh timeline` | `results/dreamzero/nvidia-thor/timeline/timeline-dreamzero-b1.json`: every kernel of one cycle | 3.2 (part split) and 3.3 |

## Cosmos 3 Edge (docs/wam-profiling/cosmos-3-edge.md)

Runs on the RTX 4090 and Thor. `run.sh` runs the released RoboLab policy server's model (`action_policy_server_robolab`,
without the websocket layer) with the 9.17 GB checkpoint and the 2.82 GB Wan2.2 VAE at their pinned revisions, checked
against their sha256. On a pod it installs the released uv.lock's pins for x86_64 and CPython 3.13
(`profiling/cosmos3_edge/requirements.txt`, the cu128 group with PyTorch 2.10) in a venv on the container disk and
downloads the weights there, about 25 GB in all. It stops without timing while another process is on the GPU. On Thor it
runs in NVIDIA's PyTorch container with the weights already in the Hugging Face cache. Thor is shared: run it on the
host as it is, without changing the power mode or clocks, which the script records. It stops without timing while
another process is on the GPU or less than 40 GiB of memory is available. `bash profiling/cosmos3_edge/run.sh setup`
clones the code, installs the packages and checks the weights first.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/cosmos3_edge/run.sh` | `results/cosmos-3-edge/<gpu>/<gpu>.json`: 50 calls after 5 warm-up calls, every call's latency, each part's time per call (VAE encode, reasoner, generator, other), every pass's time, the ratio to the 2.13 s chunk, peak memory | 3.1, 3.2 and 3.4 |
| `bash profiling/cosmos3_edge/run.sh timeline` | `results/cosmos-3-edge/<gpu>/timeline/timeline-cosmos3-edge-b1.json`: every kernel of one call | 3.2 (part split) and 3.3 |

## LingBot-VA (docs/wam-profiling/lingbot-va.md)

Thor only for now. `run.sh` runs the released LIBERO server's model (`wan_va/wan_va_server.py --config-name libero`) in
NVIDIA's PyTorch container, with the checkpoint already in `~/.cache/lingbot-va/lingbot-va-posttrain-libero-long`, which
`setup` checks against its sha256 pins and downloads only where a file is missing or different. Thor is shared: run it on
the host as it is, without changing the power mode or clocks, which the script records. It stops without timing while
another process is on the GPU or less than 50 GiB of memory is available.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/lingbot_va/run.sh` | `results/lingbot-va/nvidia-thor/nvidia-thor.json`: 5 episodes of 20 chunks after a warm-up episode of 3, every chunk's latency with its server calls and the cache's fill, the first chunk, the later chunks with a full cache and each position in the episode, each part's time per chunk (umt5-xxl, VAE encode, cache update, video, actions, other), peak memory | 3.1, 3.2 and 3.4 |
| `bash profiling/lingbot_va/run.sh timeline` | `results/lingbot-va/nvidia-thor/timeline/timeline-lingbot-va-first-b1.json` and `timeline-lingbot-va-later-b1.json`: every kernel of a first chunk and of the 16th chunk | 3.2 (part split) and 3.3 |

## V-JEPA 2-AC (docs/wam-profiling/v-jepa-2-ac.md)

Runs on the RTX 4090 and Thor. `run.sh` runs the released planner (`WorldModel` with its defaults, FP32) with the code
at the pinned commit and the 11.8 GB checkpoint in the torch hub cache, checked against its size and S3 ETag. On a pod
it installs `profiling/vjepa2_ac/requirements.txt` (PyTorch 2.12 for CUDA 13.2, Python 3.12) in a venv and puts the
clone and the checkpoint in a torch hub cache on the container disk, about 21 GB in all. It stops without timing while
another process is on the GPU. A call that runs out of the RTX 4090's memory is saved as `{"oom": true}`. On Thor it
runs in NVIDIA's PyTorch container with the torch hub cache in `~/.cache/torch/hub`. Thor is shared: run it on the host
as it is, without changing the power mode or clocks, which the script records. It stops without timing while another
process is on the GPU or less than 40 GiB of memory is available. `bash profiling/vjepa2_ac/run.sh setup` checks the
clone's commit and the checkpoint's size and S3 ETag, and downloads the checkpoint only if it is missing. One planning
call takes minutes on Thor, so the default command (8 planning calls with the warm-ups) can take close to an hour.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/vjepa2_ac/run.sh` | `results/v-jepa-2-ac/<gpu>/<gpu>.json`: 5 planning calls after 1 warm-up call, every call's latency, median and p95, each part's time per call (encoder, predictor step 1, predictor step 2, pose update), peak memory | 3.1 and 3.2 |
| `bash profiling/vjepa2_ac/run.sh timeline` | `results/v-jepa-2-ac/<gpu>/timeline/timeline-vjepa2-ac-b1.json`: every kernel of one planning call | 3.2 (part split) and 3.3 |

## Building-block posts

Run on the RTX 4090 and Thor. On RunPod these use the pod's PyTorch (`profiling/vision_encoders/requirements.txt`
adds timm), on Thor the active venv.

| Command | Writes | Feeds |
|---|---|---|
| `bash profiling/vision_encoders/run.sh` | `results/vision-encoders/<gpu>/<gpu>.json` with 1,000 steps per run, clocks, power and peak memory | refreshed timings in section 3 |
| `bash profiling/vision_encoders/run.sh ncu` | `results/vision-encoders/<gpu>/ncu/ncu-siglip224-b1.csv`, `ncu-summary-siglip224-b1.json` | Vision Encoders 3.3 `utilization.svg` (matmul, vector, whole pass: % of peak FLOP/s, % of peak DRAM bandwidth, SM busy) |
| `bash profiling/language_models/run.sh` | `results/language-models/<gpu>/<gpu>.json`, same additions | refreshed timings in section 3 |
| `bash profiling/language_models/run.sh timeline` | `results/language-models/<gpu>/timeline/timeline-llama2_7b-prefill-280.json` (new case), plus the existing two | Language Models 3.3 OpenVLA prefill matmul / vector / idle split |
| `bash profiling/language_models/run.sh ncu` | `results/language-models/<gpu>/ncu/ncu-summary-<case>.json` for `gemma2b-prefill-800`, `llama2_7b-prefill-280`, `llama2_7b-decode-280` | Language Models 3.3 `utilization-<case>.svg` |
| `bash profiling/diffusion_flow_matching/run.sh` | `results/diffusion-flow-matching/<gpu>/<gpu>.json`, same additions | refreshed timings in section 3 |
| `bash profiling/diffusion_flow_matching/run.sh ncu` | `results/diffusion-flow-matching/<gpu>/ncu/ncu-summary-expert-1step-50actions.json` | Diffusion & Flow Matching 3.3 `utilization.svg` |

`nsys` mode exists for each of the three (`run.sh nsys`) for inspection in the Nsight Systems GUI. It feeds no figure.

Then on the Mac: `python3 profiling/<post>/plot_results.py` for each post, and `python3 profiling/putting_it_together/plot_results.py`,
which reads the other three.
