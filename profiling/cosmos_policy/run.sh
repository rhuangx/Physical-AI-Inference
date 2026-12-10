#!/usr/bin/env bash
# Time Cosmos Policy in PyTorch with NVIDIA's released code and LIBERO checkpoint, and save everything needed to reproduce
# it under results/cosmos-policy/<gpu>/.
#
# Usage (from the repo root, on a pod or on Thor):
#   bash profiling/cosmos_policy/run.sh setup      # clone the code, install packages, download the weights. No timing
#   bash profiling/cosmos_policy/run.sh quick      # smoke test: every case a few times, with the checks
#   bash profiling/cosmos_policy/run.sh            # quick, then the full timing
#   bash profiling/cosmos_policy/run.sh timeline   # kernel-by-kernel timeline of one step, with the part it belongs to
#
# On Thor the model runs inside NVIDIA's PyTorch container, which has PyTorch, Transformer Engine and flash-attn built for
# Thor. This script clones the code on Thor, checks that no other job is using the GPU, then reruns itself in the
# container. The VAE comes from the gated nvidia/Cosmos-Predict2-2B-Video2World: accept its license on Hugging Face, and
# have a token in ~/.cache/huggingface/token (Thor) or HF_TOKEN (pods).
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ "$MODE" =~ ^(|setup|quick|timeline)$ ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
export HF_HUB_ENABLE_HF_TRANSFER=0
JETSON=0
[[ -f /etc/nv_tegra_release || -n "${IN_CONTAINER:-}" ]] && JETSON=1

# The released code, the checkpoint and the VAE, pinned.
CODE_SHA=18a2accadf4e7a3531e56754102af5a24d2316da
CKPT_REV=cb689ec0e3347c13667d70a78a3447388f5c3bb8
VAE_REV=f50c09f5d8ab133a90cac3f4886a6471e9ba3f18
IMAGE=nvcr.io/nvidia/pytorch:26.05-py3
H=${REAL_HOME:-$HOME}                        # inside the container HOME is a scratch folder, REAL_HOME is Thor's
if [[ $JETSON == 1 ]]; then
  SRC=$H/vla-inference/repos/cosmos-policy
  MODELS=$H/vla-inference/models
  WORK=$H/.cache/vla-profiling/cosmos-policy
else
  WORK=${WORK:-/root/cosmos-policy}
  SRC=$WORK/cosmos-policy
  MODELS=$WORK/models
fi
CKPT=$MODELS/cosmos-policy
VAE=$MODELS/cosmos-predict2-2b/tokenizer/tokenizer.pth

# Thor: clone the code, record the board's state, then run the rest inside the container.
if [[ -f /etc/nv_tegra_release && -z "${IN_CONTAINER:-}" ]]; then
  mkdir -p "$WORK/home"
  [[ -d $SRC/.git ]] || git clone -q https://github.com/NVlabs/cosmos-policy.git "$SRC"
  git -C "$SRC" checkout -q $CODE_SHA
  [[ -f $HOME/.cache/huggingface/token ]] || { echo "no Hugging Face token in ~/.cache/huggingface/token" >&2; exit 1; }
  if [[ "$MODE" != setup ]]; then
    OUT=results/cosmos-policy/nvidia-thor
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
    -e HOME="$WORK/home" -e IN_CONTAINER=1 -e HF_TOKEN_PATH=/hf-token \
    -v "$HOME/.cache/huggingface/token:/hf-token:ro" -v "$HOME/vla-inference:$HOME/vla-inference" \
    -v "$WORK:$WORK" -e REAL_HOME="$HOME" -w "$PWD" "$IMAGE" bash profiling/cosmos_policy/run.sh "$MODE"
fi
if [[ $JETSON == 1 ]]; then
  # Thor, inside the container: Cosmos Policy's other packages, at the versions of its uv.lock, in a folder the
  # container's Python reads first. The container keeps its own PyTorch, Transformer Engine and flash-attn.
  SITE=$WORK/site
  STAMP=$SITE/.done-$(sha256sum profiling/cosmos_policy/requirements-thor.txt | cut -c1-12)
  if [[ ! -f $STAMP ]]; then
    rm -rf "$SITE"
    PIP_CONSTRAINT= python -m pip install -q --no-deps --target "$SITE" -r profiling/cosmos_policy/requirements-thor.txt
    touch "$STAMP"
  fi
  export PYTHONPATH=$SITE${PYTHONPATH:+:$PYTHONPATH}
  PYBIN=python
  FREEZE="python -m pip list --format=freeze"
else
  # Pods: the released lockfile, with its CUDA 12.8 builds of PyTorch, Transformer Engine and flash-attn.
  export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
  python -m pip install -q uv
  [[ -d $SRC/.git ]] || git clone -q https://github.com/NVlabs/cosmos-policy.git "$SRC"
  git -C "$SRC" checkout -q $CODE_SHA
  (cd "$SRC" && python -m uv sync -q --frozen --extra cu128 --python 3.10)
  PYBIN=$SRC/.venv/bin/python
  python -m uv pip install -q --python "$PYBIN" timm==1.0.12          # for the shared bench helpers
  FREEZE="python -m uv pip freeze --python $PYBIN"
fi

download() {
  $PYBIN - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("nvidia/Cosmos-Policy-LIBERO-Predict2-2B", revision="$CKPT_REV", local_dir="$CKPT")
hf_hub_download("nvidia/Cosmos-Predict2-2B-Video2World", "tokenizer/tokenizer.pth", revision="$VAE_REV",
                local_dir="$MODELS/cosmos-predict2-2b")
PY
}
for i in $(seq 1 30); do                    # a dropped connection resumes where it stopped
  download && break
  [[ $i == 30 ]] && { echo "download failed 30 times" >&2; exit 1; }
  echo "download stopped, resuming in 20 s"; sleep 20
done
[[ "$MODE" == setup ]] && { echo "== setup done: code $SRC, weights $CKPT and $VAE"; exit 0; }

GPU=$($PYBIN -c "import torch; print(torch.cuda.get_device_name(0))")
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/cosmos-policy/$SLUG
[[ "$MODE" == timeline ]] && OUT=$OUT/timeline
mkdir -p "$OUT"
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "code: NVlabs/cosmos-policy@$CODE_SHA"
  echo "checkpoint: nvidia/Cosmos-Policy-LIBERO-Predict2-2B@$CKPT_REV"
  echo "vae: nvidia/Cosmos-Predict2-2B-Video2World@$VAE_REV, tokenizer/tokenizer.pth"
  [[ $JETSON == 1 ]] && echo "container: $IMAGE"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt" 2>&1 || true
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$FREEZE > "$OUT/pip-freeze.txt"

PY="$PYBIN -u profiling/cosmos_policy/bench.py --code $SRC --checkpoint $CKPT --vae $VAE --out $OUT"
if [[ "$MODE" == timeline ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  [[ "$MODE" == quick ]] || $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
