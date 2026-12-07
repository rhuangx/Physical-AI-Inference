#!/usr/bin/env bash
# Run the action-expert benchmark (π0, flow matching, batch 1) and save everything
# needed to reproduce it under results/diffusion-flow-matching/<gpu>/.
#
# Usage (from the repo root):
#   bash profiling/diffusion_flow_matching/run.sh            # quick smoke test, then full sweep
#   bash profiling/diffusion_flow_matching/run.sh profile    # kernel-level profile only
#   bash profiling/diffusion_flow_matching/run.sh timeline   # kernel-by-kernel timeline only
#   bash profiling/diffusion_flow_matching/run.sh ncu        # Nsight Compute, one eager step per case: DRAM bytes, SM busy, Tensor Core check (slow)
#   bash profiling/diffusion_flow_matching/run.sh nsys       # Nsight Systems trace of 20 eager steps per case
set -euo pipefail

cd "$(dirname "$0")/../.."
pip install -q -r profiling/vision_encoders/requirements.txt   # bench.py reuses the language and vision benches, which import timm
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ -z "$GPU" ]] && GPU=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/diffusion-flow-matching/$SLUG
[[ "${1:-}" == "profile" ]] && OUT=$OUT/profile
[[ "${1:-}" == "timeline" ]] && OUT=$OUT/timeline
[[ "${1:-}" == "ncu" ]] && OUT=$OUT/ncu
[[ "${1:-}" == "nsys" ]] && OUT=$OUT/nsys
mkdir -p "$OUT"

echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
pip freeze > "$OUT/pip-freeze.txt"
if [[ -f /etc/nv_tegra_release ]]; then
  {
    echo "== /etc/nv_tegra_release"; cat /etc/nv_tegra_release
    echo "== nvpmodel -q"; nvpmodel -q 2>&1 || true
    echo "== tegrastats (5 s)"; timeout 5 tegrastats --interval 1000 2>&1 || true
  } > "$OUT/jetson.txt"
fi

# Nsight, behind a flag since it is slow: each case runs one (ncu) or 20 (nsys) eager steps inside an NVTX range
# named "step" (NV_PROFILE_STEPS in ../vision_encoders/timeline.py), then exits.
TL_CMD="python -u profiling/diffusion_flow_matching/bench.py --timeline --out $OUT"
CASES="expert-1step-50actions"
if [[ "${1:-}" == "ncu" ]]; then
  METRICS=$(python profiling/common/ncu.py metrics --gpu "$GPU")
  PEAKS=$(cd profiling/vision_encoders && python -c "import bench; print(*bench.gpu_peaks('$GPU')[1])")
  for C in $CASES; do
    NV_PROFILE_STEPS=1 NV_PROFILE_CASE=$C ncu --nvtx --nvtx-include "step/" --metrics "$METRICS" --cache-control none \
        --clock-control none --csv --page raw --log-file "$OUT/ncu-$C.csv" $TL_CMD 2>&1 | tail -3
    python profiling/common/ncu.py summarize --out "$OUT/ncu-summary-$C.json" --peaks $PEAKS "$OUT/ncu-$C.csv"
  done
  echo "== done: $OUT"
  exit 0
elif [[ "${1:-}" == "nsys" ]]; then
  for C in $CASES; do
    NV_PROFILE_STEPS=20 NV_PROFILE_CASE=$C nsys profile -t cuda,nvtx,osrt --force-overwrite true -o "$OUT/nsys-$C" $TL_CMD
  done
  echo "== done: $OUT"
  exit 0
fi
if [[ "${1:-}" == "timeline" ]]; then
  python -u profiling/diffusion_flow_matching/bench.py --timeline --out "$OUT" 2>&1 | tee "$OUT/timeline.log"
elif [[ "${1:-}" == "profile" ]]; then
  python -u profiling/diffusion_flow_matching/bench.py --profile --out "$OUT" 2>&1 | tee "$OUT/profile.log"
else
  python -u profiling/diffusion_flow_matching/bench.py --quick --out "$OUT" 2>&1 | tee "$OUT/quick.log"
  python -u profiling/diffusion_flow_matching/bench.py --out "$OUT" 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
