# DreamZero benchmark

Times DreamZero at batch 1 in PyTorch on Jetson AGX Thor, with the released inference server
([code](https://github.com/dreamzero0/dreamzero), `socket_test_optimized_AR.py`) and the released
[DROID checkpoint](https://huggingface.co/GEAR-Dreams/DreamZero-DROID) in BF16, built as the server's `main()` builds it with
`--enable-dit-cache` and one process. `bench.py`'s docstring says what one call is, how the KV cache's 4-call cycle runs and
how each call is split into parts. `plot_results.py` draws the note's figures. No gated download is needed.

Thor only: the 45.8 GB of BF16 weights do not fit the RTX 4090's 24 GB.

## Run

On Thor, from the repo root, with nothing else on the GPU. Thor is shared, so `run.sh` leaves the power mode and clocks as
they are and records them (`nvpmodel -q`, `jetson_clocks --show`) in `jetson.txt`. It refuses to time while another process
is on the GPU, while the GPU is busy, or while less than 100 GiB of memory is available (`MIN_FREE_GB`), because the released
loader builds the model in FP32 before it casts it to BF16.

```bash
git checkout <commit>                    # the commit recorded in run-info.txt
bash profiling/dreamzero/run.sh setup    # code, packages and about 128 GB of weights under ~/.cache/vla-profiling/dreamzero
bash profiling/dreamzero/run.sh          # quick test, then 5 timed cycles of 4 calls
bash profiling/dreamzero/run.sh timeline # kernel-by-kernel timeline of one cycle
```

The weights are the checkpoint (45.8 GB) and the Wan2.1-I2V-14B-480P files the released loader fetches and loads before
the checkpoint replaces their weights (82.3 GB), all checked against their sha256 at pinned commits.

## Output

`results/dreamzero/nvidia-thor/`:

| File | Contents |
|---|---|
| `nvidia-thor.json` | Every call's latency and position in the cycle, median, p95 and min per position (call 1 starts the cache over, calls 2 to 4 add frames) and for the cycle average, each part's time per call (umt5-xxl, VAE encode and CLIP, cache update, denoising, other), the first call with its compile, peak memory, settings, versions |
| `nvidia-thor-quick.json` | The smoke test |
| `timeline/timeline-dreamzero-b1.json` | Every kernel of one cycle with its start, duration, type, FLOPs, bytes, part of the call and the call it belongs to |
| `jetson.txt` | JetPack release, power mode, clocks, GPU processes, GPU load and free memory before the run |
| `run-info.txt` | Date, commit, pinned code, checkpoint, Wan2.1 files, tokenizer and container |
| `lscpu.txt`, `nvidia-smi.txt`, `pip-freeze.txt` | Host CPU, full GPU state, exact package versions |
