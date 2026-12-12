#!/usr/bin/env bash
# Time LingBot-VA in PyTorch on Jetson AGX Thor with the released LIBERO inference server and its LIBERO-Long checkpoint,
# and save everything needed to reproduce it under results/lingbot-va/nvidia-thor/.
#
# Usage (from the repo root, on Thor):
#   bash profiling/lingbot_va/run.sh setup      # clone the code, install packages, check the weights. No timing
#   bash profiling/lingbot_va/run.sh quick      # smoke test: a warm-up episode of 2 chunks, then 1 timed episode of 17
#   bash profiling/lingbot_va/run.sh            # quick, then the full timing of 5 episodes of 20 chunks (same as: full)
#   bash profiling/lingbot_va/run.sh timeline   # kernel-by-kernel timeline of a first chunk and of a later chunk
#
# Thor only for now: the 23.0 GB of BF16 weights with everything on the GPU (enable_offload=False in the released LIBERO
# config) do not fit the RTX 4090's 24 GB with the KV cache.
#
# The checkpoint (24.4 GB: the transformer, umt5-xxl, its tokenizer and the VAE) is already in
# ~/.cache/lingbot-va/lingbot-va-posttrain-libero-long. setup checks it against its pins and downloads only a missing or
# different file. The code, the packages and the server's per-chunk saves stay under ~/.cache/vla-profiling/lingbot-va.
# Nothing is gated. A HF_TOKEN in the environment is used by huggingface_hub if set, and never printed.
#
# Thor is shared with another user. This script reads the power mode (nvpmodel -q) and the clocks (jetson_clocks --show)
# and never sets them, starts only its own --rm container and touches no other container or job. It refuses to time
# while another process is on the GPU, while the GPU is busy, or while less than MIN_FREE_GB of memory is available.
#
# The model runs inside NVIDIA's PyTorch container, which has PyTorch built for Thor. This script clones the code on Thor,
# records the board's state, checks the GPU and memory, then reruns itself in the container.
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ "$MODE" =~ ^(|full|setup|quick|timeline)$ ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
if [[ ! -f /etc/nv_tegra_release && -z "${IN_CONTAINER:-}" ]]; then
  echo "LingBot-VA is profiled on Jetson AGX Thor only for now." >&2
  exit 2
fi
export HF_HUB_ENABLE_HF_TRANSFER=0
IMAGE=nvcr.io/nvidia/pytorch:26.05-py3
MIN_FREE_GB=${MIN_FREE_GB:-50}              # GiB available (free -g) before loading: about 24 GiB of weights, briefly twice
NEED_DISK_GB=27                             # the checkpoint, the packages and the server's per-chunk saves

# The released code and weights, pinned. The server is Robbyant/lingbot-va's wan_va/wan_va_server.py with
# --config-name libero (evaluation/libero/launch_server.sh). Its config, wan_va/configs/va_libero_cfg.py, hard-codes the
# weights' folder as "/path/to/pretrained/model" and the server has no flag for it, so bench.py sets that one value on the
# loaded config before the server is built, and records it. The released file is not edited.
CODE_SHA=7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb
CKPT_REPO=robbyant/lingbot-va-posttrain-libero-long
CKPT_REV=0e89d1e753019988aba484e8da2dc0810e264d9f

H=${REAL_HOME:-$HOME}                        # inside the container HOME is a scratch folder, REAL_HOME is Thor's
WORK=$H/.cache/vla-profiling/lingbot-va
SRC=$WORK/lingbot-va
SAVES=$WORK/visualization                   # launch_server.sh's --save_root: the server saves each chunk's latents there
WEIGHTS=$H/.cache/lingbot-va
CKPT=$WEIGHTS/lingbot-va-posttrain-libero-long
OUT=results/lingbot-va/nvidia-thor
[[ "$MODE" == timeline ]] && OUT=$OUT/timeline
mkdir -p "$WORK" "$WEIGHTS"

pins() {                                    # sha256 of every file the released loader reads
  cat <<EOF
a2bcb24699f6c009a2427432bdd483ef8b2b42a712abc9503759cdc77d171f07  $CKPT/text_encoder/config.json
31c4c7bcce679eaa0dd4667462394ddb013dc2f748e0bffc893dc9146a320dab  $CKPT/text_encoder/model.safetensors.index.json
a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58  $CKPT/text_encoder/model-00001-of-00003.safetensors
d57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7  $CKPT/text_encoder/model-00002-of-00003.safetensors
0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f  $CKPT/text_encoder/model-00003-of-00003.safetensors
456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270  $CKPT/tokenizer/special_tokens_map.json
e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458  $CKPT/tokenizer/spiece.model
20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef  $CKPT/tokenizer/tokenizer.json
1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd  $CKPT/tokenizer/tokenizer_config.json
898f1aebe09258cc757a9156ac36261515c91dd5a27cb10b1b2d81b75d381ba2  $CKPT/transformer/config.json
a18d0b385025c88d29a0c1f26bbc44d86d374f48e2a0a35d5b4ce10e5e43135f  $CKPT/transformer/diffusion_pytorch_model.safetensors.index.json
88dff14bbc5c9550613472360637e00eaadc2152c21c2981dc2031f9501302ed  $CKPT/transformer/diffusion_pytorch_model-00001-of-00003.safetensors
6ee0a0dc55eff6f3460c9b39d609a51173083841f4c04a6d2602c98171c95f53  $CKPT/transformer/diffusion_pytorch_model-00002-of-00003.safetensors
85fb23d038dad862dd066ef0cd6cda35576830192606d7140662741432719022  $CKPT/transformer/diffusion_pytorch_model-00003-of-00003.safetensors
d996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360  $CKPT/vae/config.json
62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b  $CKPT/vae/diffusion_pytorch_model.safetensors
EOF
}
pinned() { pins | sha256sum -c --quiet - 2>/dev/null; }   # the files must be the pinned ones, byte for byte

# Thor: clone the code, record the board's state, check that nobody else is on the GPU and that memory is free, then run
# the rest inside the container.
if [[ -z "${IN_CONTAINER:-}" ]]; then
  mkdir -p "$WORK/home"
  [[ -d $SRC/.git ]] || git clone -q https://github.com/Robbyant/lingbot-va.git "$SRC"
  git -C "$SRC" checkout -q $CODE_SHA
  if [[ ! -f $WEIGHTS/.verified-$(pins | sha256sum | cut -c1-12) ]]; then
    have=$(du -sBG "$WEIGHTS" | cut -f1 | tr -dc 0-9)
    avail=$(df -BG --output=avail "$WEIGHTS" | tail -1 | tr -dc 0-9)
    if [[ $((avail + have)) -lt $NEED_DISK_GB ]]; then
      echo "The weights need about $NEED_DISK_GB GB under $WEIGHTS and only $((avail + have)) GB is there or free." >&2
      exit 1
    fi
  fi
  if [[ "$MODE" != setup ]]; then
    mkdir -p "$OUT"
    {
      cat /etc/nv_tegra_release
      nvpmodel -q 2>&1 || true
      sudo -n jetson_clocks --show 2>&1 || jetson_clocks --show 2>&1 || true
      timeout 3 tegrastats --interval 1000 2>&1 || true
      free -g
    } > "$OUT/jetson.txt"
    APPS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
           | grep -v -i -e '^\s*$' -e 'no running' || true)
    echo "compute_apps_before_run: ${APPS:-none}" >> "$OUT/jetson.txt"
    if [[ -n $APPS ]]; then
      echo "Another process is on the GPU, so this run would share it and could take its memory:" >&2
      echo "$APPS" >&2
      echo "Run again when it is free." >&2
      exit 1
    fi
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9 || true)
    echo "gpu_memory_used_mib_before_run: ${USED:-n/a}" >> "$OUT/jetson.txt"
    if [[ -n $USED && $USED -gt 512 ]]; then
      echo "$USED MiB of GPU memory is in use by another job. Run again when it is free." >&2
      exit 1
    fi
    BUSY=0                                  # Thor's tegrastats has no GPU load, so ask nvidia-smi, 3 times a second apart
    for i in 1 2 3; do
      u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9 || true)
      [[ ${u:-0} -gt $BUSY ]] && BUSY=$u
      sleep 1
    done
    echo "gpu_busy_before_run: ${BUSY}%" >> "$OUT/jetson.txt"
    if [[ $BUSY -gt 5 && -z "${FORCE:-}" ]]; then
      echo "The GPU is ${BUSY}% busy with another job, so timings would be off. Run again when it is free." >&2
      exit 1
    fi
    FREE=$(free -g | awk '/^Mem:/ {print $7}')
    echo "memory_available_gib_before_run: $FREE" >> "$OUT/jetson.txt"
    if [[ $FREE -lt $MIN_FREE_GB ]]; then
      echo "Only $FREE GiB of memory is available and loading needs $MIN_FREE_GB GiB. Run again when more is free." >&2
      exit 1
    fi
  fi
  exec docker run --rm --runtime nvidia --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -u "$(id -u):$(id -g)" -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    -e HOME="$WORK/home" -e IN_CONTAINER=1 -e REAL_HOME="$HOME" ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$WORK:$WORK" -v "$WEIGHTS:$WEIGHTS" -v "$PWD:$PWD" -w "$PWD" "$IMAGE" bash profiling/lingbot_va/run.sh "$MODE"
fi

# Inside the container: the inference path's packages resolved for ARM, in a folder the container's Python reads first.
# The container keeps its own PyTorch. bench.py imports the server from its checkout, so the code needs no install.
SITE=$WORK/site
STAMP=$SITE/.done-$(sha256sum profiling/lingbot_va/requirements-thor.txt | cut -c1-12)
if [[ ! -f $STAMP ]]; then
  rm -rf "$SITE"
  PIP_CONSTRAINT= python -m pip install -q --no-deps --target "$SITE" -r profiling/lingbot_va/requirements-thor.txt
  touch "$STAMP"
fi
export PYTHONPATH=$SITE${PYTHONPATH:+:$PYTHONPATH}

download() {
  python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("$CKPT_REPO", revision="$CKPT_REV", local_dir="$CKPT",
                  allow_patterns=["text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"])
PY
}
STAMP=$WEIGHTS/.verified-$(pins | sha256sum | cut -c1-12)
if [[ ! -f $STAMP ]]; then
  if pinned; then
    echo "== the weights are already here and match their pins, so nothing is downloaded"
  else
    pins | sha256sum -c - 2>/dev/null | grep -v ': OK$' || true    # which files are missing or different
    for i in $(seq 1 30); do                # a dropped connection resumes where it stopped
      download && break
      [[ $i == 30 ]] && { echo "download failed 30 times" >&2; exit 1; }
      echo "download stopped, resuming in 20 s"; sleep 20
    done
    pinned || { echo "a weight file does not match its pinned sha256" >&2; exit 1; }
  fi
  touch "$STAMP"
fi
[[ "$MODE" == setup ]] && { echo "== setup done: code $SRC, checkpoint $CKPT"; exit 0; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# Thor's CPU and GPU share 122 GiB: let the caching allocator grow in place instead of fragmenting, and keep torch.compile
# to one worker. Neither changes what is computed or timed (the same settings as DreamZero's run.sh).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1

GPU=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
mkdir -p "$OUT"
rm -rf "$SAVES" && mkdir -p "$SAVES"        # the server's saves from an earlier run
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "host: $(hostname)"
  echo "gpu: $GPU"
  echo "code: Robbyant/lingbot-va@$CODE_SHA, wan_va/wan_va_server.py --config-name libero --port 29056"
  echo "checkpoint: $CKPT_REPO@$CKPT_REV"
  echo "launch: python -m torch.distributed.run --nproc_per_node 1 --master_port 29061 (evaluation/libero/launch_server.sh)"
  echo "config: va_libero_cfg.wan22_pretrained_model_name_or_path set to $CKPT by bench.py (the released file has /path/to/pretrained/model)"
  echo "save_root: $SAVES"
  echo "container: $IMAGE"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt" 2>&1 || true
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
python -m pip list --format=freeze > "$OUT/pip-freeze.txt"

PY="python -u -m torch.distributed.run --nproc_per_node 1 --master_port 29061 profiling/lingbot_va/bench.py --code $SRC --checkpoint $CKPT --save-root $SAVES --out $OUT"
if [[ "$MODE" == timeline ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  [[ "$MODE" == quick ]] || $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
