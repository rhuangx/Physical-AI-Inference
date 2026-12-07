#!/usr/bin/env bash
# Time OpenVLA and OpenVLA-OFT in PyTorch with the released weights and save everything needed to reproduce it under
# results/openvla/<gpu>/.
#
# Usage (from the repo root, on the pod or on Thor):
#   bash profiling/openvla/run.sh            # quick smoke test, then eager and CUDA-graph timing of both models
#   bash profiling/openvla/run.sh timeline   # kernel-by-kernel timeline of one step of each, with the part it belongs to
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ -z "$MODE" || "$MODE" == "timeline" ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
export HF_HUB_ENABLE_HF_TRANSFER=0          # the pod image turns on hf_transfer, which this venv lacks
JETSON=0
[[ -f /etc/nv_tegra_release ]] && JETSON=1

# The released checkpoints, pinned. Together they are 30.5 GB, so on a pod they go to the container disk: /workspace has
# a 30 GB quota. openvla-7b also holds the modeling code both models run through.
OPENVLA_REV=47a0ec7fc4ec123775a391911046cf33cf9ed83f
OFT_REPO=moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10
OFT_REV=638918f3d1c2e43a39a8a20772bdb8b91835e4b7

if [[ $JETSON == 1 ]]; then
  # Thor: the active venv with PyTorch for Thor (PyPI has no Thor build). The pinned packages go to their own folder, so
  # the venv keeps its versions.
  WORK=${WORK:-$HOME/.cache/vla-profiling/openvla}
  MODELS=${MODELS:-$HOME/vla-inference/models}
  PYBIN=python
  PINS=$(grep -E '^(timm|transformers|tokenizers|huggingface_hub|accelerate|safetensors)==' profiling/openvla/requirements.txt)
  if [[ ! -f $WORK/site/.done ]]; then
    python -m pip install -q --no-deps --target "$WORK/site" $PINS
    python -m pip install -q --target "$WORK/site" regex requests tqdm filelock packaging pyyaml fsspec psutil nvidia-ml-py
    touch "$WORK/site/.done"
  fi
  export PYTHONPATH=$WORK/site${PYTHONPATH:+:$PYTHONPATH}
  FREEZE="python -m pip freeze --path $WORK/site"
else
  WORK=${WORK:-/root/openvla}
  MODELS=${MODELS:-$WORK}
  export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
  python -m pip install -q uv
  [[ -x $WORK/venv/bin/python ]] || python -m uv venv -q -p 3.10 "$WORK/venv"
  PYBIN=$WORK/venv/bin/python
  python -m uv pip install -q --python "$PYBIN" -r profiling/openvla/requirements.txt
  FREEZE="python -m uv pip freeze --python $PYBIN"
fi
$PYBIN - <<PY
import os
from huggingface_hub import snapshot_download
# On Thor the folders are shared with other projects, so a checkpoint that is already there is never downloaded over.
keep = "$JETSON" == "1"
if not (keep and os.path.exists("$MODELS/openvla-7b/model.safetensors.index.json")):
    snapshot_download("openvla/openvla-7b", revision="$OPENVLA_REV", local_dir="$MODELS/openvla-7b")
if not (keep and os.path.exists("$MODELS/openvla-oft/model.safetensors.index.json")):
    snapshot_download("$OFT_REPO", revision="$OFT_REV", local_dir="$MODELS/openvla-oft", ignore_patterns=["lora_adapter/*"])
PY

GPU=$($PYBIN -c "import torch; print(torch.cuda.get_device_name(0))")
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/openvla/$SLUG${MODE:+/$MODE}
mkdir -p "$OUT"
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "openvla: openvla/openvla-7b@$OPENVLA_REV"
  echo "oft: $OFT_REPO@$OFT_REV"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$FREEZE > "$OUT/pip-freeze.txt"
if [[ $JETSON == 1 ]]; then
  {
    echo "== /etc/nv_tegra_release"; cat /etc/nv_tegra_release
    echo "== nvpmodel -q"; nvpmodel -q 2>&1 || true
  } > "$OUT/jetson.txt"
fi

PY="$PYBIN -u profiling/openvla/bench.py --code $MODELS/openvla-7b --openvla $MODELS/openvla-7b --oft $MODELS/openvla-oft --out $OUT"
if [[ "$MODE" == "timeline" ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
