"""Timing shared by every bench: warmup, then N timed steps with every step's latency kept, plus the GPU's SM clock,
memory clock and power sampled at ~10 Hz during the timed loop.

    timed_loop(run, warmup, iters, timer)   -> dict with times_ms, median/p95/p99/min, samples, energy per step
    cuda_timer(torch)                        -> per-step timer from CUDA events (PyTorch)
    wall_timer(sync)                         -> per-step timer from perf_counter and a sync callable (TensorFlow, JAX, CPU)

The sampler reads NVML (pynvml) if it is installed, else streams `nvidia-smi -lms 100`. On a machine without either
(a CPU dry run, or Thor where nvidia-smi reports no clocks) the samples are empty and say why.
"""

import shutil
import statistics
import subprocess
import threading
import time

SAMPLE_MS = 100


class ClockSampler:
    """Background sampler of SM clock (MHz), memory clock (MHz) and board power (W)."""

    def __init__(self, interval_ms=SAMPLE_MS):
        self.interval = interval_ms / 1e3
        self.samples, self.source, self.note = [], None, None
        self._stop = threading.Event()
        self._thread = None
        self._proc = None

    def __enter__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.source = "nvml"

            def poll():
                t0 = time.perf_counter()
                while not self._stop.is_set():
                    try:
                        sm = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                        mem = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
                        pw = pynvml.nvmlDeviceGetPowerUsage(h) / 1e3
                    except pynvml.NVMLError:
                        sm = mem = pw = None
                    self.samples.append((round(time.perf_counter() - t0, 3), sm, mem, pw))
                    time.sleep(self.interval)
            self._thread = threading.Thread(target=poll, daemon=True)
            self._thread.start()
            return self
        except Exception:                                   # no pynvml or no NVIDIA driver: try nvidia-smi
            pass
        if shutil.which("nvidia-smi"):
            self.source = "nvidia-smi"
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw", "--format=csv,noheader,nounits",
                 f"-lms={int(self.interval * 1e3)}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

            def read():
                t0 = time.perf_counter()
                for raw in self._proc.stdout:
                    vals = []
                    for v in raw.strip().split(","):
                        try:
                            vals.append(float(v))
                        except ValueError:
                            vals.append(None)
                    if len(vals) == 3:
                        self.samples.append((round(time.perf_counter() - t0, 3), *vals))
            self._thread = threading.Thread(target=read, daemon=True)
            self._thread.start()
        else:
            self.note = "no NVML and no nvidia-smi: clocks and power not sampled"
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._proc:
            self._proc.terminate()
        if self._thread:
            self._thread.join(timeout=2)
        return False

    def summary(self):
        def col(i):
            return [s[i] for s in self.samples if s[i] is not None]
        out = {"source": self.source, "note": self.note, "n": len(self.samples), "interval_ms": self.interval * 1e3}
        for i, key in ((1, "sm_clock_mhz"), (2, "mem_clock_mhz"), (3, "power_w")):
            v = col(i)
            if v:
                out[key] = {"mean": statistics.mean(v), "min": min(v), "max": max(v)}
        if self.samples and not col(1):
            out["note"] = out["note"] or "the GPU reported no clocks"
        return out


def cuda_timer(torch):
    """Per-step time in ms from CUDA events around each step."""
    def timer(run):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)
    return timer


def wall_timer(sync=None):
    """Per-step time in ms from perf_counter. sync() must wait for the step's work to finish (e.g. read a result)."""
    def timer(run):
        t0 = time.perf_counter()
        out = run()
        if sync:
            sync(out)
        return (time.perf_counter() - t0) * 1e3
    return timer


def pct(sorted_times, q):
    return sorted_times[min(len(sorted_times) - 1, int(round(q * (len(sorted_times) - 1))))]


def timed_loop(run, warmup, iters, timer, sample=True):
    """Warm up, then time `iters` steps. Keeps every step's latency in run order, samples clocks during the loop."""
    for _ in range(warmup):
        timer(run)
    times = []
    sampler = ClockSampler() if sample else None
    if sampler:
        sampler.__enter__()
    try:
        for _ in range(iters):
            times.append(timer(run))
    finally:
        if sampler:
            sampler.__exit__(None, None, None)
    s = sorted(times)
    out = {"median_ms": statistics.median(times), "p95_ms": pct(s, 0.95), "p99_ms": pct(s, 0.99), "min_ms": s[0],
           "iters": iters, "warmup": warmup, "times_ms": [round(t, 4) for t in times]}
    if sampler:
        out["samples"] = sampler.summary()
        out["samples_raw"] = sampler.samples
        p = out["samples"].get("power_w")
        if p:
            out["energy_per_step_mj"] = p["mean"] * out["median_ms"]        # W x ms = mJ
    return out
