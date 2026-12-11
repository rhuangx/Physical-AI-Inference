#!/usr/bin/env bash
# Time Fast-WAM in PyTorch with the released code and its Optional IDM checkpoint trained on LIBERO, and save everything
# needed to reproduce it under results/fast-wam/<gpu>/.
#
# Usage (from the repo root, on a pod or on Thor):
#   bash profiling/fast_wam/run.sh setup      # clone the code, install packages, download the weights. No timing
#   bash profiling/fast_wam/run.sh quick      # smoke test: every mode a few times, with the checks
#   bash profiling/fast_wam/run.sh            # quick, then the full timing (same as: run.sh full)
#   bash profiling/fast_wam/run.sh timeline   # kernel-by-kernel timeline of one call per mode, with the part it belongs to
#
# Everything large goes to the container disk under WORK (default /root/fast-wam), not /workspace: the checkpoint is
# 12.0 GB, umt5-xxl 11.4 GB, the VAE 1.4 GB, and the venv about 10 GB. None of the weights is gated. A HF_TOKEN in the
# environment is used by huggingface_hub if set, and never printed.
#
# On Thor the model runs inside NVIDIA's PyTorch container, which has PyTorch built for Thor. This script clones the code
# on Thor, checks that no other job is using the GPU, then reruns itself in the container.
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ "$MODE" =~ ^(|full|setup|quick|timeline)$ ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
export HF_HUB_ENABLE_HF_TRANSFER=0
JETSON=0
[[ -f /etc/nv_tegra_release || -n "${IN_CONTAINER:-}" ]] && JETSON=1
IMAGE=nvcr.io/nvidia/pytorch:26.05-py3

# The released code and weights, pinned. The released loader fetches umt5-xxl and the VAE from ModelScope's
# DiffSynth-Studio/Wan-Series-Converted-Safetensors (redirect_common_files: true), which has no Hugging Face copy, so they
# come from there and are checked against the sha256 of the files at its commit 150f75d. The tokenizer comes from Hugging
# Face at a pinned revision. The video expert's Wan2.2 weights are not needed: the LIBERO evaluation skips them and loads
# the checkpoint over a random init (configs/sim_libero.yaml, skip_dit_load_from_pretrain).
CODE_SHA=7faa71108368fbb3b6885649f112af607427a2d4
CKPT_REV=8eaceeb24c3cc92ff2a9c9a9d266a4941b836705
TOKENIZER_REV=37ec512624d61f7aa208f7ea8140a131f93afc9a
CONVERTED_COMMIT=150f75d811d51f6c7760154aa7fec371dccda529
CKPT_SHA256=26b4efffded221b9a303ca8f2cddb9999c8b7524e2751c855c74a986242ce8b4
T5_SHA256=d92de679881d38af9c89eff7bb1b6d6c9d96cb2b69831e4027e9ecabdd38eb23
VAE_SHA256=0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996

H=${REAL_HOME:-$HOME}                        # inside the container HOME is a scratch folder, REAL_HOME is Thor's
if [[ $JETSON == 1 ]]; then WORK=$H/.cache/vla-profiling/fast-wam; else WORK=${WORK:-/root/fast-wam}; fi
SRC=$WORK/FastWAM
MODELS=$WORK/models                          # DIFFSYNTH_MODEL_BASE_PATH: the released loader looks here
CKPT_DIR=$WORK/fastwam_release
CKPT=$CKPT_DIR/libero_optional_idm_2cam224.pt
STATS=$CKPT_DIR/libero_optional_idm_2cam224_dataset_stats.json
CONVERTED=$MODELS/DiffSynth-Studio/Wan-Series-Converted-Safetensors
export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
export HF_HOME=$WORK/hf-home MODELSCOPE_CACHE=$WORK/modelscope-cache
export DIFFSYNTH_MODEL_BASE_PATH=$MODELS DIFFSYNTH_SKIP_DOWNLOAD=true
mkdir -p "$WORK"

# Thor: clone the code, record the board's state, then run the rest inside the container.
if [[ -f /etc/nv_tegra_release && -z "${IN_CONTAINER:-}" ]]; then
  mkdir -p "$WORK/home"
  [[ -d $SRC/.git ]] || git clone -q https://github.com/yuantianyuan01/FastWAM.git "$SRC"
  git -C "$SRC" checkout -q $CODE_SHA
  if [[ "$MODE" != setup ]]; then
    OUT=results/fast-wam/nvidia-thor
    [[ "$MODE" == timeline ]] && OUT=$OUT/timeline
    mkdir -p "$OUT"
    { cat /etc/nv_tegra_release; nvpmodel -q 2>&1 || true; timeout 3 tegrastats --interval 1000 2>&1 || true; } > "$OUT/jetson.txt"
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
  fi
  exec docker run --rm --runtime nvidia --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -u "$(id -u):$(id -g)" -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    -e HOME="$WORK/home" -e IN_CONTAINER=1 -e REAL_HOME="$HOME" \
    -v "$WORK:$WORK" -v "$PWD:$PWD" -w "$PWD" "$IMAGE" bash profiling/fast_wam/run.sh "$MODE"
fi

[[ -d $SRC/.git ]] || git clone -q https://github.com/yuantianyuan01/FastWAM.git "$SRC"
git -C "$SRC" checkout -q $CODE_SHA

if [[ $JETSON == 1 ]]; then
  # Thor, inside the container: the released pins resolved for ARM, in a folder the container's Python reads first. The
  # container keeps its own PyTorch. bench.py imports the code from its src folder, so it needs no install.
  SITE=$WORK/site
  STAMP=$SITE/.done-$(sha256sum profiling/fast_wam/requirements-thor.txt | cut -c1-12)
  if [[ ! -f $STAMP ]]; then
    rm -rf "$SITE"
    PIP_CONSTRAINT= python -m pip install -q --no-deps --target "$SITE" -r profiling/fast_wam/requirements-thor.txt
    touch "$STAMP"
  fi
  export PYTHONPATH=$SITE${PYTHONPATH:+:$PYTHONPATH}
  PYBIN=python
  FREEZE="python -m pip list --format=freeze"
else
  # Pods: a venv of its own with the released pins, Python 3.10 as the README sets up, and the code installed as the
  # README does.
  python -m pip install -q uv
  [[ -x $WORK/venv/bin/python ]] || python -m uv venv -q -p 3.10 "$WORK/venv"
  PYBIN=$WORK/venv/bin/python
  python -m uv pip install -q --python "$PYBIN" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 -r profiling/fast_wam/requirements.txt
  python -m uv pip install -q --python "$PYBIN" --no-deps -e "$SRC"
  FREEZE="python -m uv pip freeze --python $PYBIN"
fi

download() {
  $PYBIN - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
for name in ("libero_optional_idm_2cam224.pt", "libero_optional_idm_2cam224_dataset_stats.json"):
    hf_hub_download("yuanty/fastwam", name, revision="$CKPT_REV", local_dir="$CKPT_DIR")
snapshot_download("Wan-AI/Wan2.1-T2V-1.3B", revision="$TOKENIZER_REV", allow_patterns=["google/umt5-xxl/*"],
                  local_dir="$MODELS/Wan-AI/Wan2.1-T2V-1.3B")
from modelscope import snapshot_download as ms_download
ms_download("DiffSynth-Studio/Wan-Series-Converted-Safetensors", local_dir="$CONVERTED",
            allow_file_pattern=["Wan2.2_VAE.safetensors", "models_t5_umt5-xxl-enc-bf16.safetensors"])
PY
}
pinned() {                                  # the files must be the pinned ones, byte for byte
  printf '%s  %s\n' "$CKPT_SHA256" "$CKPT" "$T5_SHA256" "$CONVERTED/models_t5_umt5-xxl-enc-bf16.safetensors" \
    "$VAE_SHA256" "$CONVERTED/Wan2.2_VAE.safetensors" | sha256sum -c --quiet - 2>/dev/null
}
STAMP=$WORK/.verified-${CKPT_SHA256:0:12}-${T5_SHA256:0:12}-${VAE_SHA256:0:12}
if [[ ! -f $STAMP ]]; then
  # Weights copied in from another machine are used as they are, once they match their pins.
  if [[ -f $STATS && -d $MODELS/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl ]] && pinned; then
    echo "== the weights are already here and match their pins, so nothing is downloaded"
  else
    for i in $(seq 1 30); do                # a dropped connection resumes where it stopped
      download && break
      [[ $i == 30 ]] && { echo "download failed 30 times" >&2; exit 1; }
      echo "download stopped, resuming in 20 s"; sleep 20
    done
    pinned || { echo "a weight file does not match its pinned sha256" >&2; exit 1; }
  fi
  touch "$STAMP"
fi
[[ "$MODE" == setup ]] && { echo "== setup done: code $SRC, checkpoint $CKPT, base weights $MODELS"; exit 0; }

GPU=$($PYBIN -c "import torch; print(torch.cuda.get_device_name(0))")
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/fast-wam/$SLUG
[[ "$MODE" == timeline ]] && OUT=$OUT/timeline
mkdir -p "$OUT"
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "host: $(hostname)"
  echo "gpu: $GPU"
  echo "code: yuantianyuan01/FastWAM@$CODE_SHA"
  echo "checkpoint: yuanty/fastwam@$CKPT_REV, libero_optional_idm_2cam224.pt and its dataset stats"
  echo "text encoder and vae: ModelScope DiffSynth-Studio/Wan-Series-Converted-Safetensors, models_t5_umt5-xxl-enc-bf16.safetensors and Wan2.2_VAE.safetensors, sha256 of commit $CONVERTED_COMMIT"
  echo "tokenizer: Wan-AI/Wan2.1-T2V-1.3B@$TOKENIZER_REV, google/umt5-xxl"
  [[ $JETSON == 1 ]] && echo "container: $IMAGE"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt" 2>&1 || true
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$FREEZE > "$OUT/pip-freeze.txt"

PY="$PYBIN -u profiling/fast_wam/bench.py --code $SRC --checkpoint $CKPT --stats $STATS --models $MODELS --out $OUT"
if [[ "$MODE" == timeline ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  [[ "$MODE" == quick ]] || $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
