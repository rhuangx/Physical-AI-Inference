#!/usr/bin/env bash
# Time GR00T N1.7 in PyTorch with NVIDIA's released code and LIBERO checkpoint, and save everything needed to reproduce it
# under results/groot/<gpu>/.
#
# Usage (from the repo root, on the pod or on Thor):
#   bash profiling/groot/run.sh            # quick smoke test, then eager and CUDA-graph timing
#   bash profiling/groot/run.sh timeline   # kernel-by-kernel timeline of one step, with the part it belongs to
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ -z "$MODE" || "$MODE" == "timeline" ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
export HF_HUB_ENABLE_HF_TRANSFER=0
JETSON=0
[[ -f /etc/nv_tegra_release ]] && JETSON=1

# The released code and checkpoint, and Qwen3-VL-2B's config and tokenizer, pinned. No gated file is needed.
CODE_SHA=708617f5716c63fc0a327391492ea2b91977ae90
CKPT_REV=658540327860f93dd2cb9c1ed3e3b10fb792a0eb
QWEN_REV=89644892e4d85e24eaac8bacfd4f463576704203
if [[ $JETSON == 1 ]]; then
  WORK=${WORK:-$HOME/.cache/vla-profiling/groot}
  MODELS=$HOME/vla-inference/models/gr00t-n1.7
else
  WORK=${WORK:-/root/groot}
  MODELS=$WORK/gr00t-n1.7
fi
SRC=$WORK/Isaac-GR00T
mkdir -p "$WORK"
[[ -d $SRC/.git ]] || GIT_LFS_SKIP_SMUDGE=1 git clone -q --filter=blob:none https://github.com/NVIDIA/Isaac-GR00T.git "$SRC"
git -C "$SRC" checkout -q $CODE_SHA

if [[ $JETSON == 1 ]]; then
  # Thor: the active venv with PyTorch for Thor (PyPI has no Thor build). Everything else goes to a separate folder, so the
  # venv keeps its versions.
  PYBIN=python
  if [[ ! -f $WORK/site/.done ]]; then
    PINS=$(grep -E '^(transformers|diffusers|tokenizers|safetensors|huggingface_hub)==' profiling/groot/requirements.txt)
    python -m pip install -q --no-deps --target "$WORK/site" $PINS
    python -m pip install -q --target "$WORK/site" tyro dm-tree regex requests tqdm filelock packaging pyyaml fsspec hf-xet importlib_metadata nvidia-ml-py
    touch "$WORK/site/.done"
  fi
  export PYTHONPATH=$WORK/site${PYTHONPATH:+:$PYTHONPATH}
  FREEZE="python -m pip freeze --path $WORK/site"
else
  export UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
  python -m pip install -q uv
  [[ -x $WORK/venv/bin/python ]] || python -m uv venv -q -p 3.12 "$WORK/venv"
  PYBIN=$WORK/venv/bin/python
  python -m uv pip install -q --python "$PYBIN" -r profiling/groot/requirements.txt
  FREEZE="python -m uv pip freeze --python $PYBIN"
fi

download() {
  $PYBIN - <<PY
import os
from huggingface_hub import snapshot_download
if not os.path.exists("$MODELS/libero_10/model.safetensors.index.json") or "$JETSON" == "0":      # never over Thor's own copy
    snapshot_download("nvidia/GR00T-N1.7-LIBERO", revision="$CKPT_REV", allow_patterns=["libero_10/*"], local_dir="$MODELS")
snapshot_download("Qwen/Qwen3-VL-2B-Instruct", revision="$QWEN_REV", local_dir="$WORK/qwen3-vl-2b",
                  allow_patterns=["config.json", "tokenizer*", "vocab.json", "merges.txt"])
PY
}
for i in $(seq 1 30); do                    # a dropped connection resumes where it stopped
  download && break
  [[ $i == 30 ]] && { echo "download failed 30 times" >&2; exit 1; }
  echo "download stopped, resuming in 20 s"; sleep 20
done

GPU=$($PYBIN -c "import torch; print(torch.cuda.get_device_name(0))")
SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
OUT=results/groot/$SLUG${MODE:+/$MODE}
mkdir -p "$OUT"
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "code: NVIDIA/Isaac-GR00T@$CODE_SHA"
  echo "checkpoint: nvidia/GR00T-N1.7-LIBERO@$CKPT_REV, libero_10"
  echo "config and tokenizer: Qwen/Qwen3-VL-2B-Instruct@$QWEN_REV"
  echo "pod_id: ${RUNPOD_POD_ID:-none}"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt"
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$FREEZE > "$OUT/pip-freeze.txt"
if [[ $JETSON == 1 ]]; then
  { cat /etc/nv_tegra_release; nvpmodel -q 2>&1 || true; timeout 3 tegrastats --interval 1000 2>&1 || true; } > "$OUT/jetson.txt"
fi

PY="$PYBIN -u profiling/groot/bench.py --code $SRC --checkpoint $MODELS/libero_10 --qwen $WORK/qwen3-vl-2b --out $OUT"
if [[ "$MODE" == "timeline" ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
