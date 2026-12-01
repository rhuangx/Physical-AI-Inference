#!/usr/bin/env bash
# Run the vision-encoder benchmark on a GPU pod and save everything needed to
# reproduce it under results/vision-encoders/<gpu>/.
#
# Usage (from the repo root, on the pod):
#   bash profiling/vision_encoders/run.sh            # quick smoke test, then full sweep
#   bash profiling/vision_encoders/run.sh --no-quick # full sweep only
#   bash profiling/vision_encoders/run.sh profile    # kernel-level profile only
set -euo pipefail

cd "$(dirname "$0")/../.."
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/vision-encoders/$SLUG
[[ "${1:-}" == "profile" ]] && OUT=$OUT/profile   # keep the sweep's env files intact
mkdir -p "$OUT"

echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "pod_id: ${RUNPOD_POD_ID:-unknown}"
  echo "datacenter: ${RUNPOD_DC_ID:-unknown}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt"

pip install -q -r profiling/vision_encoders/requirements.txt
pip freeze > "$OUT/pip-freeze.txt"

if [[ "${1:-}" == "profile" ]]; then
  python profiling/vision_encoders/kernel_profile.py --out "$OUT" 2>&1 | tee "$OUT/profile.log"
  echo "== done: $OUT"
  exit 0
fi

if [[ "${1:-}" != "--no-quick" ]]; then
  python profiling/vision_encoders/bench.py --quick --out "$OUT" 2>&1 | tee "$OUT/quick.log"
fi
python profiling/vision_encoders/bench.py --out "$OUT" 2>&1 | tee "$OUT/full.log"
echo "== done: $OUT"
