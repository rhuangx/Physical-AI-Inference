#!/usr/bin/env bash
# Time the released Octo checkpoints (JAX, one jitted sample_actions call per step) and save everything needed
# to reproduce it under results/octo/<gpu>/.
#
# Usage (from the repo root, on the pod):
#   bash profiling/octo/run.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
export HF_HUB_ENABLE_HF_TRANSFER=0          # the pod image turns on hf_transfer, which this venv lacks
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/octo/$SLUG
mkdir -p "$OUT"

# The released Octo code and checkpoints, pinned.
OCTO_SHA=241fb3514b7c40957a86d869fecb7c7fc353f540
SMALL_REV=dc9aa3019f764726c770814b27e4ab0fc6e32a58
BASE_REV=ee3c10e8edd6ce2e8b1e8744d3c6fba4097bed48
SRC=/workspace/octo-src
CKPT=/workspace/octo-ckpt
[[ -d $SRC/.git ]] || git clone -q https://github.com/octo-models/octo.git $SRC
git -C $SRC checkout -q $OCTO_SHA

# Python 3.10 venv with Octo's JAX 0.4.20 and the packages its model code imports.
VENV=/workspace/octo-venv
python -m pip install -q uv
[[ -x $VENV/bin/python ]] || python -m uv venv -q -p 3.10 $VENV
python -m uv pip install -q --python $VENV/bin/python -r profiling/octo/requirements.txt
python -m uv pip install -q --python $VENV/bin/python --no-deps -e $SRC

$VENV/bin/python - <<EOF
from huggingface_hub import snapshot_download
for name, rev in (("octo-small-1.5", "$SMALL_REV"), ("octo-base-1.5", "$BASE_REV")):
    snapshot_download(f"rail-berkeley/{name}", revision=rev, local_dir=f"$CKPT/{name}")
EOF

echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "octo: octo-models/octo@$OCTO_SHA"
  echo "checkpoints: rail-berkeley/octo-small-1.5@$SMALL_REV rail-berkeley/octo-base-1.5@$BASE_REV"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
python -m uv pip freeze --python $VENV/bin/python > "$OUT/pip-freeze.txt"

ARGS="--checkpoint octo-small-1.5=$CKPT/octo-small-1.5 --checkpoint octo-base-1.5=$CKPT/octo-base-1.5 --out $OUT"
$VENV/bin/python -u profiling/octo/bench.py $ARGS --quick 2>&1 | tee "$OUT/quick.log"
$VENV/bin/python -u profiling/octo/bench.py $ARGS 2>&1 | tee "$OUT/full.log"
echo "== done: $OUT"
