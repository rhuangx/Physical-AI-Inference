#!/usr/bin/env bash
# Time the released RT-1 checkpoint (TensorFlow, XLA auto-clustering), then rebuild the network from
# Google's code with the same weights to time and trace three schedules. Saves everything needed to
# reproduce it under results/rt-1/<gpu>/.
#
# Usage (from the repo root, on the pod):
#   bash profiling/rt1/run.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/rt-1/$SLUG
mkdir -p "$OUT"

# The released checkpoint, pinned to one commit of google-research/robotics_transformer.
SHA=4569641b8111f3f402c32d8e24becd2a6e952ecc
CKPT=/workspace/rt1main
RAW=https://raw.githubusercontent.com/google-research/robotics_transformer/$SHA/trained_checkpoints/rt1main
LFS=https://media.githubusercontent.com/media/google-research/robotics_transformer/$SHA/trained_checkpoints/rt1main
if [[ ! -f $CKPT/variables/variables.data-00000-of-00001 ]]; then
  mkdir -p $CKPT/variables $CKPT/assets
  for f in saved_model.pb fingerprint.pb policy_specs.pbtxt variables/variables.index; do curl -sSfL "$RAW/$f" -o "$CKPT/$f"; done
  curl -sSfL "$LFS/variables/variables.data-00000-of-00001" -o "$CKPT/variables/variables.data-00000-of-00001"
fi
echo "b84cc6e6a0bb9309c7250289b6a7f469d9e582863593966f3cfab008ac859509  $CKPT/variables/variables.data-00000-of-00001" | sha256sum -c -

# Python 3.11 venv with TensorFlow 2.15 and TF-Agents 0.19.
VENV=/workspace/rt1-venv
python -m pip install -q uv
[[ -x $VENV/bin/python ]] || python -m uv venv -q -p 3.11 $VENV
python -m uv pip install -q --python $VENV/bin/python -r profiling/rt1/requirements.txt

# Google's network code, pinned to the same commit as the checkpoint, for the rebuild.
SRC=/workspace/rt1-src
if [[ ! -d $SRC/robotics_transformer/.git ]]; then
  mkdir -p $SRC
  git clone -q https://github.com/google-research/robotics_transformer.git $SRC/robotics_transformer
fi
git -C $SRC/robotics_transformer checkout -q $SHA

echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "checkpoint: google-research/robotics_transformer@$SHA trained_checkpoints/rt1main"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$VENV/bin/python -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || python -m uv pip freeze --python $VENV/bin/python > "$OUT/pip-freeze.txt"

export TF_XLA_FLAGS=--tf_xla_auto_jit=2
$VENV/bin/python -u profiling/rt1/bench.py --checkpoint $CKPT --quick --out "$OUT" 2>&1 | tee "$OUT/quick.log"
$VENV/bin/python -u profiling/rt1/bench.py --checkpoint $CKPT --out "$OUT" 2>&1 | tee "$OUT/xla.log"
unset TF_XLA_FLAGS
PYTHONPATH=$SRC $VENV/bin/python -u profiling/rt1/rebuild.py --checkpoint $CKPT --out "$OUT" 2>&1 | tee "$OUT/rebuild.log"
echo "== done: $OUT"
