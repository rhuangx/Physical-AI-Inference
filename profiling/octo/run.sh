#!/usr/bin/env bash
# Time and profile Octo-Base in PyTorch (the emb-ai/octo-pytorch port with the released octo-base-1.5 weights) and
# save everything needed to reproduce it under results/octo/<gpu>/.
#
# On Thor it builds the same model from its config with random weights: the JAX and TensorFlow versions that read the
# released weights do not install there.
#
# Usage (from the repo root, on the pod or on Thor):
#   bash profiling/octo/run.sh            # quick smoke test, then eager and CUDA-graph timing
#   bash profiling/octo/run.sh profile    # kernel profile of one step only
#   bash profiling/octo/run.sh timeline   # kernel-by-kernel timeline of one step only
set -euo pipefail

cd "$(dirname "$0")/../.."
export HF_HUB_ENABLE_HF_TRANSFER=0          # the pod image turns on hf_transfer, which this venv lacks
JETSON=0
[[ -f /etc/nv_tegra_release ]] && JETSON=1
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ $JETSON == 1 ]] && GPU=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/octo/$SLUG
[[ "${1:-}" == "profile" ]] && OUT=$OUT/profile
[[ "${1:-}" == "timeline" ]] && OUT=$OUT/timeline
mkdir -p "$OUT"

# The port and the released checkpoint, pinned.
PORT_SHA=5ee3e87f1b16e281015aee8fd9074f11bd0d2f1e
BASE_REV=ee3c10e8edd6ce2e8b1e8744d3c6fba4097bed48
WORK=/workspace
[[ $JETSON == 1 ]] && WORK=${WORK_THOR:-$HOME/.cache/vla-profiling/octo}
SRC=$WORK/octo-pytorch
CKPT=$WORK/octo-ckpt/octo-base-1.5
mkdir -p "$WORK"
[[ -d $SRC/.git ]] || git clone -q https://github.com/emb-ai/octo-pytorch.git $SRC
git -C $SRC checkout -q $PORT_SHA

WEIGHTS=released
if [[ $JETSON == 1 ]]; then
  # Thor: the active venv with PyTorch for Thor (PyPI has no Thor build). Everything else goes to its own folder, so the
  # venv keeps its versions. A current JAX on the CPU is enough for the port's imports.
  WEIGHTS=random
  PYBIN=python
  if [[ ! -f $WORK/site/.done ]]; then
    python -m pip install -q --target "$WORK/site" jax==0.12.1 flax==0.12.12 einops scipy nvidia-ml-py
    python -m pip install -q --no-deps --upgrade --target "$WORK/site" transformers==4.40.1 tokenizers==0.19.1 huggingface_hub==0.23.5 safetensors==0.4.3
    python -m pip install -q --target "$WORK/site" regex requests tqdm filelock packaging pyyaml fsspec
    touch "$WORK/site/.done"
  fi
  export PYTHONPATH=$WORK/site:$SRC${PYTHONPATH:+:$PYTHONPATH} JAX_PLATFORMS=cpu
  mkdir -p "$CKPT"
  curl -sfL -o "$CKPT/config.json" https://huggingface.co/rail-berkeley/octo-base-1.5/resolve/$BASE_REV/config.json
  FREEZE="python -m pip freeze --path $WORK/site"
else
  # Python 3.10 venv: PyTorch, plus the JAX and TensorFlow stack the port uses to read the checkpoint.
  VENV=$WORK/octo-pt-venv
  python -m pip install -q uv
  [[ -x $VENV/bin/python ]] || python -m uv venv -q -p 3.10 $VENV
  python -m uv pip install -q --python $VENV/bin/python -r profiling/octo/requirements.txt
  python -m uv pip install -q --python $VENV/bin/python --no-deps -e $SRC
  $VENV/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('rail-berkeley/octo-base-1.5', revision='$BASE_REV', local_dir='$CKPT')"
  PYBIN=$VENV/bin/python
  FREEZE="python -m uv pip freeze --python $PYBIN"
fi

echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "port: emb-ai/octo-pytorch@$PORT_SHA"
  echo "checkpoint: rail-berkeley/octo-base-1.5@$BASE_REV, $WEIGHTS weights"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$FREEZE > "$OUT/pip-freeze.txt"
[[ $JETSON == 1 ]] && { cat /etc/nv_tegra_release; nvpmodel -q 2>&1 || true; } > "$OUT/jetson.txt"

PY="$PYBIN -u profiling/octo/bench.py --checkpoint $CKPT --out $OUT"
[[ $WEIGHTS == random ]] && PY="$PY --random-weights"
if [[ "${1:-}" == "timeline" ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
elif [[ "${1:-}" == "profile" ]]; then
  $PY --profile 2>&1 | tee "$OUT/profile.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
