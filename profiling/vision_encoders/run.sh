#!/usr/bin/env bash
# Run the vision-encoder benchmark on a GPU pod or a Jetson and save everything
# needed to reproduce it under results/vision-encoders/<gpu>/.
#
# Usage (from the repo root, on the pod or Jetson):
#   bash profiling/vision_encoders/run.sh            # quick smoke test, then full sweep
#   bash profiling/vision_encoders/run.sh --no-quick # full sweep only
#   bash profiling/vision_encoders/run.sh profile    # kernel-level profile only
#   bash profiling/vision_encoders/run.sh timeline   # kernel-by-kernel timeline only
set -euo pipefail

cd "$(dirname "$0")/../.."
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ -z "$GPU" ]] && GPU=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/vision-encoders/$SLUG
[[ "${1:-}" == "profile" ]] && OUT=$OUT/profile   # keep the sweep's env files intact
[[ "${1:-}" == "timeline" ]] && OUT=$OUT/timeline
mkdir -p "$OUT"

echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
  echo "datacenter: ${RUNPOD_DC_ID:-none}"
  echo "container_pytorch: ${NVIDIA_PYTORCH_VERSION:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true

# Jetson: record JetPack/L4T release, power mode, clocks and a few seconds of
# tegrastats (board power). Run the benchmark itself as the normal user.
if [[ -f /etc/nv_tegra_release ]]; then
  {
    echo "== /etc/nv_tegra_release"; cat /etc/nv_tegra_release
    echo "== nvpmodel -q"; nvpmodel -q 2>&1 || true
    echo "== jetson_clocks --show"; sudo -n jetson_clocks --show 2>&1 || echo "(needs sudo)"
    echo "== tegrastats (5 s)"; timeout 5 tegrastats --interval 1000 2>&1 || true
  } > "$OUT/jetson.txt"
fi

pip install -q -r profiling/vision_encoders/requirements.txt
pip freeze > "$OUT/pip-freeze.txt"

if [[ "${1:-}" == "timeline" ]]; then
  python profiling/vision_encoders/timeline.py --out "$OUT" 2>&1 | tee "$OUT/timeline.log"
  echo "== done: $OUT"
  exit 0
fi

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
