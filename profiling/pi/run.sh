#!/usr/bin/env bash
# Time π0 and π0.5 in PyTorch with openpi's released code and the released base weights, and save everything needed to
# reproduce it under results/pi/<gpu>/.
#
# Usage (from the repo root, on the pod or on Thor):
#   bash profiling/pi/run.sh            # quick smoke test, then eager and CUDA-graph timing of both models
#   bash profiling/pi/run.sh timeline   # kernel-by-kernel timeline of one step of each, with the part it belongs to
# Set PI05_DIR to a folder with a π0.5 model.safetensors to use it instead of downloading pi05_base.
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ -z "$MODE" || "$MODE" == "timeline" ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
export HF_HUB_ENABLE_HF_TRANSFER=0 JAX_PLATFORMS=cpu
JETSON=0
[[ -f /etc/nv_tegra_release ]] && JETSON=1

# openpi and the released weights, pinned. The two checkpoints are 28.5 GB in FP32, so they go to the container disk.
OPENPI_SHA=215abfb217dbac7d5f1273282331b9b1866c0479
PI0_REV=6e245399ad403ccf02b8112b73cfdc2633068f38
PI05_REV=22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0
if [[ $JETSON == 1 ]]; then
  WORK=${WORK:-$HOME/.cache/vla-profiling/pi}
  PI0_DIR=$HOME/vla-inference/models/pi0/pi0_base
  LIBERO=$HOME/vla-inference/models/pi05/pi05_libero_pytorch          # the π0.5 checkpoint Thor already has
  [[ -f $LIBERO/model.safetensors ]] && PI05_DIR=${PI05_DIR:-$LIBERO}
else
  WORK=${WORK:-/root/pi}
  PI0_DIR=$WORK/pi0_base
fi
SRC=$WORK/openpi
PI05_FROM="lerobot/pi05_base@$PI05_REV"
if [[ -n "${PI05_DIR:-}" ]]; then
  [[ -f $PI05_DIR/model.safetensors ]] || { echo "no model.safetensors in $PI05_DIR" >&2; exit 2; }
  PI05_FROM="local $PI05_DIR"
fi
mkdir -p "$WORK"
[[ -d $SRC/.git ]] || GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/Physical-Intelligence/openpi.git "$SRC"
git -C "$SRC" checkout -q $OPENPI_SHA

# openpi's setup copies its patched model files over the installed transformers, so transformers gets a place of its own.
patch() { cp -r "$SRC"/src/openpi/models_pytorch/transformers_replace/* "$1/"; }
if [[ $JETSON == 1 ]]; then
  # Thor: the active venv with PyTorch for Thor (PyPI has no Thor build). Everything else goes to a separate folder, so the
  # venv keeps its versions and its own transformers.
  PYBIN=python
  if [[ ! -f $WORK/site/.done ]]; then
    PINS=$(grep -E '^(transformers|jax|flax|jaxtyping|beartype|einops|safetensors|sentencepiece|huggingface_hub)==' profiling/pi/requirements.txt)
    python -m pip install -q --target "$WORK/site" $PINS nvidia-ml-py
    touch "$WORK/site/.done"
  fi
  patch "$WORK/site/transformers"
  export PYTHONPATH=$WORK/site${PYTHONPATH:+:$PYTHONPATH}
  FREEZE="python -m pip freeze --path $WORK/site"
else
  # Pods: a venv of its own. --link-mode copy keeps the patch out of uv's shared cache, where it would reach other environments.
  export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
  python -m pip install -q uv
  [[ -x $WORK/venv/bin/python ]] || python -m uv venv -q -p 3.11 "$WORK/venv"
  PYBIN=$WORK/venv/bin/python
  python -m uv pip install -q --link-mode copy --python "$PYBIN" -r profiling/pi/requirements.txt
  patch "$($PYBIN -c 'import os, transformers; print(os.path.dirname(transformers.__file__))')"
  FREEZE="python -m uv pip freeze --python $PYBIN"
fi

[[ -f $WORK/tokenizer.model ]] || curl -sfL -o "$WORK/tokenizer.model" https://storage.googleapis.com/big_vision/paligemma_tokenizer.model
download() {
  $PYBIN - <<PY
from huggingface_hub import hf_hub_download
hf_hub_download("lerobot/pi0_base", "model.safetensors", revision="$PI0_REV", local_dir="$PI0_DIR")
if not "${PI05_DIR:-}":
    hf_hub_download("lerobot/pi05_base", "model.safetensors", revision="$PI05_REV", local_dir="$WORK/pi05_base")
PY
}
for i in $(seq 1 30); do                    # a dropped connection resumes where it stopped
  download && break
  [[ $i == 30 ]] && { echo "download failed 30 times" >&2; exit 1; }
  echo "download stopped, resuming in 20 s"; sleep 20
done

GPU=$($PYBIN -c "import torch; print(torch.cuda.get_device_name(0))")
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/pi/$SLUG${MODE:+/$MODE}
mkdir -p "$OUT"
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "openpi: Physical-Intelligence/openpi@$OPENPI_SHA"
  echo "pi0: lerobot/pi0_base@$PI0_REV"
  echo "pi05: $PI05_FROM"
  echo "tokenizer_sha256: $(sha256sum "$WORK/tokenizer.model" | cut -d' ' -f1)"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$FREEZE > "$OUT/pip-freeze.txt"
if [[ $JETSON == 1 ]]; then
  { cat /etc/nv_tegra_release; nvpmodel -q 2>&1 || true; timeout 3 tegrastats --interval 1000 2>&1 || true; } > "$OUT/jetson.txt"
fi

PY="$PYBIN -u profiling/pi/bench.py --openpi $SRC --pi0 $PI0_DIR --pi05 ${PI05_DIR:-$WORK/pi05_base} --tokenizer $WORK/tokenizer.model --out $OUT"
if [[ "$MODE" == "timeline" ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
