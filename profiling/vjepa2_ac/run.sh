#!/usr/bin/env bash
# Time one V-JEPA 2-AC planning call in PyTorch with the released code and checkpoint, and save everything needed to
# reproduce it under results/v-jepa-2-ac/<gpu>/.
#
# Usage (from the repo root, on a pod or on Thor):
#   bash profiling/vjepa2_ac/run.sh setup      # check the code and the checkpoint, install packages. No timing
#   bash profiling/vjepa2_ac/run.sh quick      # smoke test: 1 warm-up call, then 1 timed call
#   bash profiling/vjepa2_ac/run.sh            # quick, then the full timing of 5 calls (same as: run.sh full)
#   bash profiling/vjepa2_ac/run.sh timeline   # kernel-by-kernel timeline of one call, with the part each kernel is in
#
# One planning call runs in FP32 on Thor's CUDA cores and takes minutes (the page's roofline puts it at about 250 s), so
# the counts are small: quick runs 2 planning calls with its warm-up, full 6, timeline 3.
#
# On a pod (RTX 4090) everything large goes to the container disk under WORK (default /root/vjepa2-ac), not /workspace:
# the torch hub cache with the same clone and checkpoint as on Thor, 11.8 GB, under WORK/torch-home, and a venv of the
# x86 pins (requirements.txt) with its uv cache, about 9 GB. The checkpoint is checked against the same size and S3
# ETag. The pod's GPU is its own, so the script only checks that no other process is on it. A planning call that runs out of
# the 24 GB is recorded in the JSON as {"oom": true}.
#
# On Thor the code and the checkpoint live in the torch hub cache, ~/.cache/torch/hub, which the container mounts: the
# clone facebookresearch_vjepa2_main at the pinned commit, and checkpoints/vjepa2-ac-vitg.pt. At that commit the hub's
# VJEPA_BASE_URL is a local test server, so the checkpoint is placed in the cache from Meta's public URL (setup does it
# only if it is missing) and the released loader finds it there. The packages and a scratch home go under
# ~/.cache/vla-profiling/vjepa2_ac.
#
# Thor is shared with another user. This script reads the power mode (nvpmodel -q) and the clocks (jetson_clocks --show)
# and never sets them, starts only its own --rm container and touches no other container or job. It refuses to time
# while another process is on the GPU, while the GPU is busy, or while less than MIN_FREE_GB of memory is available: the
# released loader reads the 11.8 GB checkpoint on the CPU and builds the 5.3 GB FP32 model before it moves to the GPU,
# and a call's activations at 400 candidates take several GB more.
#
# The model runs inside NVIDIA's PyTorch container, which has PyTorch built for Thor. This script checks the code on
# Thor, records the board's state, checks the GPU and memory, then reruns itself in the container.
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ "$MODE" =~ ^(|full|setup|quick|timeline)$ ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
JETSON=0
[[ -f /etc/nv_tegra_release || -n "${IN_CONTAINER:-}" ]] && JETSON=1
IMAGE=nvcr.io/nvidia/pytorch:26.05-py3
MIN_FREE_GB=${MIN_FREE_GB:-40}              # GiB available (free -g) before loading
NEED_DISK_GB=13                             # the checkpoint and the packages

# The released code and checkpoint, pinned. The checkpoint is not on Hugging Face: Meta serves it from S3 behind
# CloudFront, so it is pinned by its size and its S3 multipart ETag (the MD5 of the MD5s of its 8 MiB parts, 1,402 of
# them), which identify exactly the bytes served. Its sha256 is computed once and recorded in run-info.txt.
CODE_SHA=204698b45b3712590f06245fbfba32d3be539812
CKPT_URL=https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt
CKPT_BYTES=11760743310
CKPT_ETAG=12c945a28cc4f447e728fd2ba810607c-1402

if [[ $JETSON == 1 ]]; then
  H=${REAL_HOME:-$HOME}                      # inside the container HOME is a scratch folder, REAL_HOME is Thor's
  WORK=$H/.cache/vla-profiling/vjepa2_ac
  export TORCH_HOME=$H/.cache/torch          # the default torch hub cache
else
  WORK=${WORK:-/root/vjepa2-ac}
  export TORCH_HOME=$WORK/torch-home UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
fi
REPO=$TORCH_HOME/hub/facebookresearch_vjepa2_main
CKPT=$TORCH_HOME/hub/checkpoints/vjepa2-ac-vitg.pt
OUT=results/v-jepa-2-ac/nvidia-thor          # a pod's folder is named after its GPU, below
[[ "$MODE" == timeline ]] && OUT=$OUT/timeline
mkdir -p "$WORK" "$TORCH_HOME/hub/checkpoints"
STAMP_CKPT=$WORK/.verified-$(printf '%s %s %s' "$CODE_SHA" "$CKPT_BYTES" "$CKPT_ETAG" | sha256sum | cut -c1-12)

# The clone at the pinned commit, without local changes, and the checkpoint in the torch hub cache. On Thor the
# checkpoint is downloaded only by setup, on a pod by any mode.
code_and_checkpoint() {
  if [[ ! -e $REPO ]]; then
    git clone -q https://github.com/facebookresearch/vjepa2.git "$REPO"
  fi
  [[ -d $REPO/.git ]] || { echo "$REPO is not a git clone, so its commit cannot be checked." >&2; exit 1; }
  [[ $(git -C "$REPO" rev-parse HEAD) == "$CODE_SHA" ]] || git -C "$REPO" checkout -q $CODE_SHA
  if ! git -C "$REPO" diff --quiet HEAD; then
    echo "$REPO has local changes to tracked files. The run needs the released code as it is." >&2
    exit 1
  fi
  if [[ ! -f $CKPT ]]; then
    avail=$(df -BG --output=avail "$TORCH_HOME" | tail -1 | tr -dc 0-9)
    if [[ $avail -lt $NEED_DISK_GB ]]; then
      echo "The checkpoint needs about $NEED_DISK_GB GB under $TORCH_HOME and only $avail GB is free." >&2
      exit 1
    fi
    if [[ "$MODE" != setup && $JETSON == 1 ]]; then
      echo "$CKPT is missing. Run: bash profiling/vjepa2_ac/run.sh setup" >&2
      exit 1
    fi
    for i in $(seq 1 30); do                # a dropped connection resumes where it stopped
      curl -fL --retry 3 -C - -o "$CKPT.partial" "$CKPT_URL" && break
      [[ $i == 30 ]] && { echo "download failed 30 times" >&2; exit 1; }
      echo "download stopped, resuming in 20 s"; sleep 20
    done
    mv "$CKPT.partial" "$CKPT"
  fi
  [[ $(stat -c %s "$CKPT") == "$CKPT_BYTES" ]] || { echo "$CKPT is not $CKPT_BYTES bytes" >&2; exit 1; }
}

# Thor: check the code and the checkpoint, record the board's state, check that nobody else is on the GPU and that
# memory is free, then run the rest inside the container.
if [[ -f /etc/nv_tegra_release && -z "${IN_CONTAINER:-}" ]]; then
  mkdir -p "$WORK/home"
  code_and_checkpoint
  if [[ "$MODE" != setup ]]; then
    [[ -f $STAMP_CKPT ]] || { echo "The checkpoint is not verified yet. Run: bash profiling/vjepa2_ac/run.sh setup" >&2; exit 1; }
    mkdir -p "$OUT"
    {
      cat /etc/nv_tegra_release
      nvpmodel -q 2>&1 || true
      sudo -n jetson_clocks --show 2>&1 || jetson_clocks --show 2>&1 || true
      timeout 3 tegrastats --interval 1000 2>&1 || true
      free -g
    } > "$OUT/jetson.txt"
    APPS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
           | grep -v -i -e '^\s*$' -e 'no running' || true)
    echo "compute_apps_before_run: ${APPS:-none}" >> "$OUT/jetson.txt"
    if [[ -n $APPS ]]; then
      echo "Another process is on the GPU, so this run would share it and could take its memory:" >&2
      echo "$APPS" >&2
      echo "Run again when it is free." >&2
      exit 1
    fi
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9 || true)
    echo "gpu_memory_used_mib_before_run: ${USED:-n/a}" >> "$OUT/jetson.txt"
    if [[ -n $USED && $USED -gt 512 ]]; then
      echo "$USED MiB of GPU memory is in use by another job. Run again when it is free." >&2
      exit 1
    fi
    BUSY=0                                  # Thor's tegrastats has no GPU load, so ask nvidia-smi, 3 times a second apart
    for i in 1 2 3; do
      u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9 || true)
      [[ ${u:-0} -gt $BUSY ]] && BUSY=$u
      sleep 1
    done
    echo "gpu_busy_before_run: ${BUSY}%" >> "$OUT/jetson.txt"
    if [[ $BUSY -gt 5 && -z "${FORCE:-}" ]]; then
      echo "The GPU is ${BUSY}% busy with another job, so timings would be off. Run again when it is free." >&2
      exit 1
    fi
    FREE=$(free -g | awk '/^Mem:/ {print $7}')
    echo "memory_available_gib_before_run: $FREE" >> "$OUT/jetson.txt"
    if [[ $FREE -lt $MIN_FREE_GB ]]; then
      echo "Only $FREE GiB of memory is available and the run needs $MIN_FREE_GB GiB (the checkpoint is read on the" >&2
      echo "CPU before the model moves to the GPU). Run again when more is free." >&2
      exit 1
    fi
  fi
  # TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0: the planner runs in FP32 with PyTorch's default of no TF32 for matrix
  # multiplies, so the container may not turn TF32 on for cuBLAS. bench.py checks it.
  exec docker run --rm --runtime nvidia --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -u "$(id -u):$(id -g)" -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    -e HOME="$WORK/home" -e IN_CONTAINER=1 -e REAL_HOME="$HOME" -e TORCH_HOME="$TORCH_HOME" \
    -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 \
    -v "$WORK:$WORK" -v "$TORCH_HOME:$TORCH_HOME" -v "$PWD:$PWD" -w "$PWD" "$IMAGE" bash profiling/vjepa2_ac/run.sh "$MODE"
fi

if [[ $JETSON == 1 ]]; then
  # Inside the container: the inference path's packages resolved for ARM, in a folder the container's Python reads
  # first. The container keeps its own PyTorch, torchvision and NumPy. bench.py imports the code from the clone, so it
  # needs no install.
  SITE=$WORK/site
  STAMP=$SITE/.done-$(sha256sum profiling/vjepa2_ac/requirements-thor.txt | cut -c1-12)
  if [[ ! -f $STAMP ]]; then
    rm -rf "$SITE"
    PIP_CONSTRAINT= python -m pip install -q --no-deps --target "$SITE" -r profiling/vjepa2_ac/requirements-thor.txt
    touch "$STAMP"
  fi
  export PYTHONPATH=$SITE${PYTHONPATH:+:$PYTHONPATH}
  PYBIN=python
  FREEZE="python -m pip list --format=freeze"
else
  # Pods: the clone and the checkpoint, then a venv of its own with the x86 pins, Python 3.12 as the README sets up.
  # bench.py imports the code from the clone, so it needs no install. TF32 stays off for matrix multiplies, as on Thor.
  code_and_checkpoint
  python -m pip install -q uv
  [[ -x $WORK/venv/bin/python ]] || python -m uv venv -q -p 3.12 "$WORK/venv"
  PYBIN=$WORK/venv/bin/python
  python -m uv pip install -q --python "$PYBIN" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu132 -r profiling/vjepa2_ac/requirements.txt
  FREEZE="python -m uv pip freeze --python $PYBIN"
  export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
fi

# The checkpoint must be the pinned one, byte for byte: its S3 multipart ETag, read once, with its sha256 on the side.
if [[ ! -f $STAMP_CKPT ]]; then
  echo "== checking $CKPT against its pinned size and S3 ETag (reads 11.8 GB once)"
  SHA=$($PYBIN - "$CKPT" "$CKPT_ETAG" <<'PY'
import hashlib, sys
path, etag = sys.argv[1], sys.argv[2]
part, digests, sha = 8 * 2**20, [], hashlib.sha256()
with open(path, "rb") as f:
    while chunk := f.read(part):
        digests.append(hashlib.md5(chunk).digest())
        sha.update(chunk)
got = f"{hashlib.md5(b''.join(digests)).hexdigest()}-{len(digests)}"
if got != etag:
    sys.exit(f"{path}: S3 ETag {got}, pinned {etag}")
print(sha.hexdigest())
PY
)
  printf '%s  %s\n' "$SHA" "$CKPT" > "$STAMP_CKPT"
fi
CKPT_SHA=$(cut -d' ' -f1 "$STAMP_CKPT")
[[ "$MODE" == setup ]] && { echo "== setup done: code $REPO at $CODE_SHA, checkpoint $CKPT (sha256 $CKPT_SHA)"; exit 0; }
export PYTHONUNBUFFERED=1
# Thor's CPU and GPU share 122 GiB: let the caching allocator grow in place instead of fragmenting, and keep torch.compile
# to one worker. Neither changes what is computed or timed (the same settings as DreamZero's run.sh). Pods use the same
# settings, so both GPUs run alike.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1

GPU=$($PYBIN -c "import torch; print(torch.cuda.get_device_name(0))")
if [[ $JETSON == 0 ]]; then
  # Pods: the results folder is named after the GPU, and nothing else may be on it while it is timed.
  SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
  OUT=results/v-jepa-2-ac/$SLUG
  [[ "$MODE" == timeline ]] && OUT=$OUT/timeline
  APPS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
         | grep -v -i -e '^\s*$' -e 'no running' || true)
  if [[ -n $APPS ]]; then
    echo "Another process is on the GPU, so this run would share it:" >&2
    echo "$APPS" >&2
    exit 1
  fi
  BUSY=0
  for i in 1 2 3; do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9 || true)
    [[ ${u:-0} -gt $BUSY ]] && BUSY=$u
    sleep 1
  done
  if [[ $BUSY -gt 5 && -z "${FORCE:-}" ]]; then
    echo "The GPU is ${BUSY}% busy with another job, so timings would be off. Run again when it is free." >&2
    exit 1
  fi
fi
mkdir -p "$OUT"
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "host: $(hostname)"
  echo "gpu: $GPU"
  echo "code: facebookresearch/vjepa2@$CODE_SHA, torch.hub.load(source=\"local\") vjepa2_ac_vit_giant, notebooks/utils/world_model_wrapper.WorldModel defaults"
  echo "checkpoint: $CKPT_URL, $CKPT_BYTES bytes, S3 ETag $CKPT_ETAG, sha256 $CKPT_SHA"
  echo "precision: FP32, TF32 off for matrix multiplies (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0)"
  if [[ $JETSON == 1 ]]; then
    echo "container: $IMAGE"
  else
    echo "python: $($PYBIN -c 'import platform; print(platform.python_version())'), profiling/vjepa2_ac/requirements.txt"
    echo "compute_apps_before_run: none"
    echo "gpu_busy_before_run: ${BUSY}%"
    echo "pod_id: ${RUNPOD_POD_ID:-none}"
  fi
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt" 2>&1 || true
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$FREEZE > "$OUT/pip-freeze.txt"

PY="$PYBIN -u profiling/vjepa2_ac/bench.py --repo $REPO --checkpoint $CKPT --out $OUT"
if [[ "$MODE" == timeline ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  [[ "$MODE" == quick ]] || $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
