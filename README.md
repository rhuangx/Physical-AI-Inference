# Physical AI Inference

Profiling vision-language-action model (VLA) and world-action model (WAM) inference on two GPUs: an RTX 4090 and a Jetson AGX Thor. Each note works out where a model's time should go, then measures where it actually goes, kernel by kernel.

📖 **Website**: <https://rhuangx.github.io/Physical-AI-Inference/>

## Notes

| Section | Notes |
|---|---|
| GPU Fundamentals | [GPU Architecture](https://rhuangx.github.io/Physical-AI-Inference/gpu-fundamentals/gpu-architecture.html) · [Roofline at Batch Size 1](https://rhuangx.github.io/Physical-AI-Inference/gpu-fundamentals/roofline-batch-1.html) |
| Model Building Blocks | [Vision Encoders](https://rhuangx.github.io/Physical-AI-Inference/model-building-blocks/vision-encoders.html) · [Language Models](https://rhuangx.github.io/Physical-AI-Inference/model-building-blocks/language-models.html) · [Diffusion & Flow Matching](https://rhuangx.github.io/Physical-AI-Inference/model-building-blocks/diffusion-flow-matching.html) · [Putting It Together](https://rhuangx.github.io/Physical-AI-Inference/model-building-blocks/putting-it-together.html) |
| VLA Profiling | [A History of VLAs](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/history-of-vlas.html) · [RT-1](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/rt-1.html) · [Octo](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/octo.html) · [OpenVLA](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/openvla.html) · [π0 and π0.5](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/pi.html) · [GR00T N1.7](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/groot.html) · [Putting It Together](https://rhuangx.github.io/Physical-AI-Inference/vla-profiling/putting-it-together.html) |
| WAM Profiling | [A History of WAMs](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/history-of-wams.html) · [Cosmos Policy](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/cosmos-policy.html) · [DreamZero](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/dreamzero.html) · [LingBot-VA](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/lingbot-va.html) · [Fast-WAM](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/fast-wam.html) · [V-JEPA 2-AC](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/v-jepa-2-ac.html) · [Cosmos 3 Edge](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/cosmos-3-edge.html) · [Putting It Together](https://rhuangx.github.io/Physical-AI-Inference/wam-profiling/putting-it-together.html) |

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | The notes (Markdown) and their figures (`docs/assets/<note>/`) |
| `profiling/<model>/` | One folder per note: `run.sh` and `bench.py` time the released model, `plot_results.py` draws the note's figures from the results |
| `profiling/common/` | Shared helpers: kernel classification, timeline capture, chart drawing and figure style |
| `results/<note>/<gpu>/` | Raw results: timing JSON, kernel timelines, logs, and the commit, packages, clocks and GPU state of each run |
| `RUNS.md` | Every command behind the notes' numbers, with what it writes and which figure it feeds |

## Reproducing a result

Each model runs from its own script, at a pinned commit of the released code and pinned weight revisions:

```bash
bash profiling/<model>/run.sh setup      # install pinned packages, check weights
bash profiling/<model>/run.sh quick      # a short timing run
bash profiling/<model>/run.sh full       # the timing run the note reports
bash profiling/<model>/run.sh timeline   # one call under PyTorch's profiler, for the utilization plots
python3 profiling/<model>/plot_results.py
```

These are the WAM scripts' modes. The earlier notes' scripts take fewer or differently named ones. `RUNS.md` lists the exact commands for each note and where each one runs.

## Building the site locally

```bash
python3 -m venv .venv-docs && .venv-docs/bin/pip install -r requirements-docs.txt
.venv-docs/bin/mkdocs serve
```

## License

[MIT](LICENSE)
