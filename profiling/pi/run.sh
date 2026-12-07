#!/usr/bin/env bash
# Time π0 and π0.5 in PyTorch with openpi's released code and the released base weights, and save everything needed to
# reproduce it under results/pi/<gpu>/.
#
# Usage (from the repo root, on the pod):
#   bash profiling/pi/run.sh            # quick smoke test, then eager and CUDA-graph timing of both models
#   bash profiling/pi/run.sh timeline   # kernel-by-kernel timeline of one step of each, with the part it belongs to
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ -z "$MODE" || "$MODE" == "timeline" ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
export HF_HUB_ENABLE_HF_TRANSFER=0 JAX_PLATFORMS=cpu

# openpi and the released weights, pinned. The two checkpoints are 28.5 GB in FP32, so they go to the container disk.
OPENPI_SHA=215abfb217dbac7d5f1273282331b9b1866c0479
PI0_REV=6e245399ad403ccf02b8112b73cfdc2633068f38
PI05_REV=22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0
WORK=${WORK:-/root/pi}
SRC=$WORK/openpi
mkdir -p "$WORK"
[[ -d $SRC/.git ]] || GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/Physical-Intelligence/openpi.git "$SRC"
git -C "$SRC" checkout -q $OPENPI_SHA

# A venv of its own: openpi's setup copies its patched model files over the installed transformers. --link-mode copy keeps
# that out of uv's shared cache, where it would reach other environments.
export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
python -m pip install -q uv
[[ -x $WORK/venv/bin/python ]] || python -m uv venv -q -p 3.11 "$WORK/venv"
PYBIN=$WORK/venv/bin/python
python -m uv pip install -q --link-mode copy --python "$PYBIN" -r profiling/pi/requirements.txt
cp -r "$SRC"/src/openpi/models_pytorch/transformers_replace/* "$($PYBIN -c 'import os, transformers; print(os.path.dirname(transformers.__file__))')/"

[[ -f $WORK/tokenizer.model ]] || curl -sfL -o "$WORK/tokenizer.model" https://storage.googleapis.com/big_vision/paligemma_tokenizer.model
$PYBIN - <<PY
from huggingface_hub import hf_hub_download
hf_hub_download("lerobot/pi0_base", "model.safetensors", revision="$PI0_REV", local_dir="$WORK/pi0_base")
hf_hub_download("lerobot/pi05_base", "model.safetensors", revision="$PI05_REV", local_dir="$WORK/pi05_base")
PY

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
  echo "pi05: lerobot/pi05_base@$PI05_REV"
  echo "tokenizer_sha256: $(sha256sum "$WORK/tokenizer.model" | cut -d' ' -f1)"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
python -m uv pip freeze --python "$PYBIN" > "$OUT/pip-freeze.txt"

PY="$PYBIN -u profiling/pi/bench.py --openpi $SRC --pi0 $WORK/pi0_base --pi05 $WORK/pi05_base --tokenizer $WORK/tokenizer.model --out $OUT"
if [[ "$MODE" == "timeline" ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
