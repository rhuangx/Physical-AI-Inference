#!/usr/bin/env bash
# Time and profile RT-1 in PyTorch (maruya24/pytorch_robotics_transformer, a translation of Google's code, with random
# weights in rt1main's shapes) and save everything needed to reproduce it under results/rt-1/torch/<gpu>/.
#
# Usage (from the repo root, on the pod or on Thor):
#   bash profiling/rt1/run_torch.sh            # quick smoke test, then eager and CUDA-graph timing, both schedules, memory
#   bash profiling/rt1/run_torch.sh profile    # kernel profile of one step
#   bash profiling/rt1/run_torch.sh timeline   # kernel-by-kernel timeline of one step, with model blocks
#   bash profiling/rt1/run_torch.sh ncu        # Nsight Compute per model block: DRAM bytes, SM busy, Tensor Core check (slow)
#   bash profiling/rt1/run_torch.sh nsys       # Nsight Systems trace of 20 eager steps with NVTX block ranges
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
JETSON=0
[[ -f /etc/nv_tegra_release ]] && JETSON=1
if [[ -z "$GPU" || "$GPU" == *"N/A"* ]]; then
  GPU=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
fi
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/rt-1/torch/$SLUG
[[ -n "$MODE" ]] && OUT=$OUT/$MODE
mkdir -p "$OUT"

# The PyTorch translation, pinned. Its package imports itself as pytorch_robotics_transformer.
PORT_SHA=9c7057ac72cd652d93b465f9d7b76ec98a42473e
WORK=${WORK:-/workspace}
[[ $JETSON == 1 ]] && WORK=${WORK_THOR:-$HOME/.cache/vla-profiling/rt1}
SRC=$WORK/rt1-pt-src
[[ -d $SRC/pytorch_robotics_transformer/.git ]] || git clone -q https://github.com/maruya24/pytorch_robotics_transformer.git $SRC/pytorch_robotics_transformer
git -C $SRC/pytorch_robotics_transformer checkout -q $PORT_SHA

if [[ $JETSON == 1 ]]; then
  # Thor: the active venv with PyTorch for Thor, as for the other notes (PyPI has no Thor build), plus the port's needs.
  PYBIN=python
  $PYBIN -m pip install -q "gym==0.26.2" "scikit-image" "matplotlib" "nvidia-ml-py" || true
  FREEZE="$PYBIN -m pip freeze"
else
  # RunPod: a Python 3.10 venv. The uv cache goes to the container disk, /workspace has a 30 GB quota.
  export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
  VENV=$WORK/rt1-pt-venv
  python -m pip install -q uv
  [[ -x $VENV/bin/python ]] || python -m uv venv -q -p 3.10 $VENV
  python -m uv pip install -q --python $VENV/bin/python -r profiling/rt1/requirements_torch.txt
  PYBIN=$VENV/bin/python
  FREEZE="python -m uv pip freeze --python $VENV/bin/python"
fi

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
$FREEZE > "$OUT/pip-freeze.txt" 2>/dev/null || true
if [[ $JETSON == 1 ]]; then
  {
    echo "== /etc/nv_tegra_release"; cat /etc/nv_tegra_release
    echo "== nvpmodel -q"; nvpmodel -q 2>&1 || true
    echo "== tegrastats (5 s)"; timeout 5 tegrastats --interval 1000 2>&1 || true
  } > "$OUT/jetson.txt"
fi

BENCH="profiling/rt1/bench_torch.py --src $SRC"
PY="$PYBIN -u $BENCH --out $OUT"
case "$MODE" in
  timeline) $PY --timeline 2>&1 | tee "$OUT/timeline.log" ;;
  profile)  $PY --profile 2>&1 | tee "$OUT/profile.log" ;;
  ncu)
    # One eager step per block, filtered by its NVTX range. L2 state and clocks as in a normal run.
    METRICS=$(python3 profiling/common/ncu.py metrics --gpu "$GPU")
    for B in vision_encoder language_model other; do
      ncu --nvtx --nvtx-include "$B/" --metrics "$METRICS" --cache-control none --clock-control none \
          --csv --page raw --log-file "$OUT/ncu-$B.csv" $PYBIN -u $BENCH --ncu-step 2>&1 | tail -3
    done
    PEAKS=$($PYBIN -c "import sys; sys.argv=['x','--src','$SRC']; sys.path.insert(0,'profiling/rt1'); import bench_torch as b; k=next(k for k in b.PEAKS if k in '$GPU'); print(b.PEAKS[k][0], b.PEAKS[k][1])")
    FLOPS=$($PYBIN -c "import sys; sys.path.insert(0,'profiling/rt1'); import bench_torch as b; print(' '.join(f'--flops {k}={v}' for k, v in b.BLOCK_FLOPS.items() if v))")
    python3 profiling/common/ncu.py summarize --out "$OUT/ncu-summary.json" --peaks $PEAKS $FLOPS "$OUT"/ncu-*.csv
    ;;
  nsys)
    nsys profile -t cuda,nvtx,osrt --force-overwrite true -o "$OUT/nsys-rt1" $PYBIN -u $BENCH --nsys-steps 20
    nsys stats --report nvtx_sum,cuda_gpu_kern_sum --format csv --force-export true -o "$OUT/nsys-rt1" "$OUT/nsys-rt1.nsys-rep"
    ;;
  "")
    $PY --quick 2>&1 | tee "$OUT/quick.log"
    $PY 2>&1 | tee "$OUT/full.log"
    ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
echo "== done: $OUT"
