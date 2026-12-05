#!/usr/bin/env bash
# Time and profile Octo-Base in PyTorch (the emb-ai/octo-pytorch port with the released octo-base-1.5 weights) and
# save everything needed to reproduce it under results/octo/<gpu>/.
#
# Usage (from the repo root, on the pod):
#   bash profiling/octo/run.sh            # quick smoke test, then eager and CUDA-graph timing
#   bash profiling/octo/run.sh profile    # kernel profile of one step only
#   bash profiling/octo/run.sh timeline   # kernel-by-kernel timeline of one step only
set -euo pipefail

cd "$(dirname "$0")/../.."
export HF_HUB_ENABLE_HF_TRANSFER=0          # the pod image turns on hf_transfer, which this venv lacks
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/octo/$SLUG
[[ "${1:-}" == "profile" ]] && OUT=$OUT/profile
[[ "${1:-}" == "timeline" ]] && OUT=$OUT/timeline
mkdir -p "$OUT"

# The port and the released checkpoint, pinned.
PORT_SHA=5ee3e87f1b16e281015aee8fd9074f11bd0d2f1e
BASE_REV=ee3c10e8edd6ce2e8b1e8744d3c6fba4097bed48
SRC=/workspace/octo-pytorch
CKPT=/workspace/octo-ckpt/octo-base-1.5
[[ -d $SRC/.git ]] || git clone -q https://github.com/emb-ai/octo-pytorch.git $SRC
git -C $SRC checkout -q $PORT_SHA

# Python 3.10 venv: PyTorch, plus the JAX and TensorFlow stack the port uses to read the checkpoint.
VENV=/workspace/octo-pt-venv
python -m pip install -q uv
[[ -x $VENV/bin/python ]] || python -m uv venv -q -p 3.10 $VENV
python -m uv pip install -q --python $VENV/bin/python -r profiling/octo/requirements.txt
python -m uv pip install -q --python $VENV/bin/python --no-deps -e $SRC
$VENV/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('rail-berkeley/octo-base-1.5', revision='$BASE_REV', local_dir='$CKPT')"

echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "port: emb-ai/octo-pytorch@$PORT_SHA"
  echo "checkpoint: rail-berkeley/octo-base-1.5@$BASE_REV"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
python -m uv pip freeze --python $VENV/bin/python > "$OUT/pip-freeze.txt"

PY="$VENV/bin/python -u profiling/octo/bench.py --checkpoint $CKPT --out $OUT"
if [[ "${1:-}" == "timeline" ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
elif [[ "${1:-}" == "profile" ]]; then
  $PY --profile 2>&1 | tee "$OUT/profile.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
