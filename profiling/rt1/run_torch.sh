#!/usr/bin/env bash
# Time and profile RT-1 in PyTorch (maruya24/pytorch_robotics_transformer, a translation of Google's code, with random
# weights in rt1main's shapes) and save everything needed to reproduce it under results/rt-1/torch/<gpu>/.
#
# Usage (from the repo root, on the pod):
#   bash profiling/rt1/run_torch.sh            # quick smoke test, then eager and CUDA-graph timing
#   bash profiling/rt1/run_torch.sh profile    # kernel profile of one step only
#   bash profiling/rt1/run_torch.sh timeline   # kernel-by-kernel timeline of one step only
set -euo pipefail

cd "$(dirname "$0")/../.."
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/rt-1/torch/$SLUG
[[ "${1:-}" == "profile" ]] && OUT=$OUT/profile
[[ "${1:-}" == "timeline" ]] && OUT=$OUT/timeline
mkdir -p "$OUT"

# The PyTorch translation, pinned. Its package imports itself as pytorch_robotics_transformer.
PORT_SHA=9c7057ac72cd652d93b465f9d7b76ec98a42473e
SRC=/workspace/rt1-pt-src
[[ -d $SRC/pytorch_robotics_transformer/.git ]] || git clone -q https://github.com/maruya24/pytorch_robotics_transformer.git $SRC/pytorch_robotics_transformer
git -C $SRC/pytorch_robotics_transformer checkout -q $PORT_SHA

VENV=/workspace/rt1-pt-venv
python -m pip install -q uv
[[ -x $VENV/bin/python ]] || python -m uv venv -q -p 3.10 $VENV
python -m uv pip install -q --python $VENV/bin/python -r profiling/rt1/requirements_torch.txt

echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "port: maruya24/pytorch_robotics_transformer@$PORT_SHA"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
python -m uv pip freeze --python $VENV/bin/python > "$OUT/pip-freeze.txt"

PY="$VENV/bin/python -u profiling/rt1/bench_torch.py --src $SRC --out $OUT"
if [[ "${1:-}" == "timeline" ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
elif [[ "${1:-}" == "profile" ]]; then
  $PY --profile 2>&1 | tee "$OUT/profile.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
