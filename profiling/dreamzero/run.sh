#!/usr/bin/env bash
# Time DreamZero in PyTorch on Jetson AGX Thor with the released inference server and its DROID checkpoint, and save
# everything needed to reproduce it under results/dreamzero/nvidia-thor/.
#
# Usage (from the repo root, on Thor):
#   bash profiling/dreamzero/run.sh setup      # clone the code, install packages, download the weights. No timing
#   bash profiling/dreamzero/run.sh quick      # smoke test: 2 warm-up cycles of 4 calls, then 1 timed cycle
#   bash profiling/dreamzero/run.sh            # quick, then the full timing of 5 cycles (same as: run.sh full)
#   bash profiling/dreamzero/run.sh timeline   # kernel-by-kernel timeline of one cycle, with the part each kernel is in
#
# Thor only: the checkpoint's 45.8 GB of BF16 weights do not fit the RTX 4090's 24 GB.
#
# Everything large stays outside the repo. The 45.8 GB checkpoint goes under ~/.cache/vla-profiling/dreamzero. The
# released loader also fetches 82.3 GB of Wan2.1-I2V-14B-480P files (the 65.6 GB transformer, umt5-xxl 11.4 GB, CLIP
# 4.8 GB, the VAE 0.5 GB) that it loads before the checkpoint replaces every one of their weights. Those and the umt5-xxl
# tokenizer live in the default Hugging Face cache, ~/.cache/huggingface, which the container mounts. None of the weights
# is gated. A HF_TOKEN in the environment is used by huggingface_hub if set, and never printed.
#
# Thor is shared with another user. This script reads the power mode (nvpmodel -q) and the clocks (jetson_clocks --show)
# and never sets them, starts only its own --rm container and touches no other container or job. It refuses to time
# while another process is on the GPU, while the GPU is busy, or while less than MIN_FREE_GB of memory is available: the
# released loader builds the model in FP32 (about 92 GB with umt5-xxl, CLIP and the VAE) before it casts it to BF16.
#
# The model runs inside NVIDIA's PyTorch container, which has PyTorch and Transformer Engine built for Thor. This script
# clones the code on Thor, records the board's state, checks the GPU and memory, then reruns itself in the container.
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ "$MODE" =~ ^(|full|setup|quick|timeline)$ ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
if [[ ! -f /etc/nv_tegra_release && -z "${IN_CONTAINER:-}" ]]; then
  echo "DreamZero is profiled on Jetson AGX Thor only: its 45.8 GB of BF16 weights do not fit a 24 GB GPU." >&2
  exit 2
fi
export HF_HUB_ENABLE_HF_TRANSFER=0
IMAGE=nvcr.io/nvidia/pytorch:26.05-py3
MIN_FREE_GB=${MIN_FREE_GB:-100}             # GiB available (free -g) before loading
NEED_DISK_GB=135                            # the checkpoint, the Wan2.1 files, the tokenizer and the packages

# The released code and weights, pinned. The server is dreamzero0/dreamzero's socket_test_optimized_AR.py. The
# checkpoint's config.json leaves every Wan2.1 path empty, so the released loader (WANPolicyHead.__init__) fetches
# umt5-xxl, CLIP, the VAE and the transformer from Wan-AI/Wan2.1-I2V-14B-480P with hf_hub_download at the default
# revision. The tokenizer is google/umt5-xxl (tokenizer_path in experiment_cfg/conf.yaml). Both come from Hugging Face at
# a pinned commit into the cache, refs/main is pointed at that commit, and the timed process runs offline, so it loads
# exactly these files.
CODE_SHA=ab790c198fbce33503358efbbd4187ce9a89adf3
CKPT_REV=96ad344138c66e82536422432ad742f015784942
WAN_REV=6b73f84e66371cdfe870c72acd6826e1d61cf279
UMT5_REV=66cb9e7e85526fe440a945569e42c72fb6cbc0ad
WAN_FILES="models_t5_umt5-xxl-enc-bf16.pth models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth Wan2.1_VAE.pth
diffusion_pytorch_model.safetensors.index.json $(printf 'diffusion_pytorch_model-%05d-of-00007.safetensors ' 1 2 3 4 5 6 7)"
UMT5_FILES="config.json tokenizer_config.json special_tokens_map.json spiece.model tokenizer.json"

H=${REAL_HOME:-$HOME}                        # inside the container HOME is a scratch folder, REAL_HOME is Thor's
WORK=$H/.cache/vla-profiling/dreamzero
SRC=$WORK/dreamzero
CKPT=$WORK/DreamZero-DROID
export HF_HOME=$H/.cache/huggingface          # the default cache, shared with the other notes' Hugging Face files
HUB=$HF_HOME/hub
WAN=$HUB/models--Wan-AI--Wan2.1-I2V-14B-480P/snapshots/$WAN_REV
UMT5=$HUB/models--google--umt5-xxl/snapshots/$UMT5_REV
OUT=results/dreamzero/nvidia-thor
[[ "$MODE" == timeline ]] && OUT=$OUT/timeline
mkdir -p "$WORK" "$HF_HOME"

pins() {                                    # sha256 of every file the released loader reads
  cat <<EOF
93b808c65724db8cd29bd70d37d1f26f70d498c7c5d621b7b754fdbaa82d46f2  $CKPT/config.json
d63a63201c5141a6bc655ff29e60102aa2d9b1a16c2f526751d032e17b6e83a4  $CKPT/experiment_cfg/conf.yaml
1b82792f03251a4df9c80bf92f9c4882662d398b6bb1647fa43d994649583d5d  $CKPT/experiment_cfg/metadata.json
232b161ae7fd8edbcf5898bfe81dd8bfc9ce1e04b8a757dcd4a7674756b92946  $CKPT/model.safetensors.index.json
e0e0ff763ed8bb6b855782e10f1577d676bc7abce2df0e46cea5d340a05963a5  $CKPT/model-00001-of-00010.safetensors
3dd6a6ed2735b920badc8b58864ac567f921b5e1ab537f9c755e35e6c65ebd8c  $CKPT/model-00002-of-00010.safetensors
60bbc0d82d3dd6b7dc70290eb4e77b8710691c2b9446ea5846550808843506fb  $CKPT/model-00003-of-00010.safetensors
9f113af379cf74496d721d281a07a94068556f537ff949a32b718aac64122767  $CKPT/model-00004-of-00010.safetensors
750906bac3ab714feb4df7d5ae67ae47249bcb582855438b1f2c4bc6ccabec7d  $CKPT/model-00005-of-00010.safetensors
5689725911456978459731530e936cb15b6648d06658f0c1f880412251c816d3  $CKPT/model-00006-of-00010.safetensors
62b03f0e43909bcc20842a49ed4ad2c1d8d0c028b08724d0f5e4ae21a399acfd  $CKPT/model-00007-of-00010.safetensors
8ba6b9cbec10e346394168beb96b73ac76105613424369a757363caa09000eba  $CKPT/model-00008-of-00010.safetensors
12a295bba9307ed68bdf5b2abe3e85e28287e5b9113f2608b8385e9ca8c551b3  $CKPT/model-00009-of-00010.safetensors
3429d535e43ded09cc216cf134cd21c225fb405522c58d37f18769faeb96539a  $CKPT/model-00010-of-00010.safetensors
7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d  $WAN/models_t5_umt5-xxl-enc-bf16.pth
628c9998b613391f193eb67ff68da9667d75f492911e4eb3decf23460a158c38  $WAN/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981  $WAN/Wan2.1_VAE.pth
19d926a3743f6744a7e0f25298f75fe10cd28dbc31f48f8fd2b0ae45db64f90c  $WAN/diffusion_pytorch_model.safetensors.index.json
09c0170242cfe9598208724585196ca18f294928fe25971149e1d7b37b3b51d6  $WAN/diffusion_pytorch_model-00001-of-00007.safetensors
9e9dd8069241f0cbfe8f269e784e915ddaa7f177272b9850ae88c494d418c181  $WAN/diffusion_pytorch_model-00002-of-00007.safetensors
22af36eb620c381d57a2dd5d5e3a001bf90ba0ca32f2d5013d6ca45225b11d5f  $WAN/diffusion_pytorch_model-00003-of-00007.safetensors
5c2be0421b8df4a8e7dd31cdbb6489567438ae14b812b57518e43c6f4e49a755  $WAN/diffusion_pytorch_model-00004-of-00007.safetensors
0ba7f3ab69f414f23e5566e607b9385a8f67907302cbaaf86507b3a826a20dda  $WAN/diffusion_pytorch_model-00005-of-00007.safetensors
d7287e9233cbf67a75fce8ef8be24232ec93d6336f148972465db00008d69e28  $WAN/diffusion_pytorch_model-00006-of-00007.safetensors
d1bc30f07b162c34b90e4ee4a349f81b6e1a3a342187ea9ea153c9e4dbb07676  $WAN/diffusion_pytorch_model-00007-of-00007.safetensors
17a62e1c5e1cdfa62dd15794081a523d1310c77135ad99158a9bd5cfbdef83f6  $UMT5/config.json
616015e2b6c26f9a98ae3171634518d440a46260ebc1115c2596792d33827bdc  $UMT5/tokenizer_config.json
14ef492a69e59396e918521a5f8394af1acf9f8dddd47273693b2b42570dfd12  $UMT5/special_tokens_map.json
e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458  $UMT5/spiece.model
af904105ce1071b1202bba0059a841f4a7b85b48b6ec179c4948e3483476e0dd  $UMT5/tokenizer.json
EOF
}
pinned() { pins | sha256sum -c --quiet - 2>/dev/null; }   # the files must be the pinned ones, byte for byte

# Thor: clone the code, record the board's state, check that nobody else is on the GPU and that memory is free, then run
# the rest inside the container.
if [[ -z "${IN_CONTAINER:-}" ]]; then
  mkdir -p "$WORK/home"
  [[ -d $SRC/.git ]] || git clone -q https://github.com/dreamzero0/dreamzero.git "$SRC"
  git -C "$SRC" checkout -q $CODE_SHA
  if [[ ! -f $WORK/.verified-$(pins | sha256sum | cut -c1-12) ]]; then
    have=$(du -sBG "$WORK" | cut -f1 | tr -dc 0-9)
    avail=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
    if [[ $((avail + have)) -lt $NEED_DISK_GB ]]; then
      echo "The weights need about $NEED_DISK_GB GB under $WORK and only $((avail + have)) GB is there or free." >&2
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
      echo "Only $FREE GiB of memory is available and loading needs $MIN_FREE_GB GiB (the model is built in FP32" >&2
      echo "before it is cast to BF16). Run again when more is free." >&2
      exit 1
    fi
  fi
  exec docker run --rm --runtime nvidia --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -u "$(id -u):$(id -g)" -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    -e HOME="$WORK/home" -e IN_CONTAINER=1 -e REAL_HOME="$HOME" ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$WORK:$WORK" -v "$HF_HOME:$HF_HOME" -v "$PWD:$PWD" -w "$PWD" "$IMAGE" bash profiling/dreamzero/run.sh "$MODE"
fi

# Inside the container: the inference path's packages resolved for ARM, in a folder the container's Python reads first.
# The container keeps its own PyTorch and Transformer Engine. bench.py imports the code from its checkout, so it needs no
# install.
SITE=$WORK/site
STAMP=$SITE/.done-$(sha256sum profiling/dreamzero/requirements-thor.txt | cut -c1-12)
if [[ ! -f $STAMP ]]; then
  rm -rf "$SITE"
  PIP_CONSTRAINT= python -m pip install -q --no-deps --target "$SITE" -r profiling/dreamzero/requirements-thor.txt
  touch "$STAMP"
fi
export PYTHONPATH=$SITE${PYTHONPATH:+:$PYTHONPATH}

download() {
  python - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("GEAR-Dreams/DreamZero-DROID", revision="$CKPT_REV", local_dir="$CKPT",
                  allow_patterns=["config.json", "experiment_cfg/*", "model.safetensors.index.json", "model-*.safetensors"])
for name in "$WAN_FILES".split():
    hf_hub_download("Wan-AI/Wan2.1-I2V-14B-480P", name, revision="$WAN_REV")
for name in "$UMT5_FILES".split():
    hf_hub_download("google/umt5-xxl", name, revision="$UMT5_REV")
PY
}
STAMP=$WORK/.verified-$(pins | sha256sum | cut -c1-12)
if [[ ! -f $STAMP ]]; then
  # Weights copied in from another machine are used as they are, once they match their pins.
  if pinned; then
    echo "== the weights are already here and match their pins, so nothing is downloaded"
  else
    for i in $(seq 1 30); do                # a dropped connection resumes where it stopped
      download && break
      [[ $i == 30 ]] && { echo "download failed 30 times" >&2; exit 1; }
      echo "download stopped, resuming in 20 s"; sleep 20
    done
    pinned || { echo "a weight file does not match its pinned sha256" >&2; exit 1; }
  fi
  touch "$STAMP"
fi
# The released loader asks for the default revision. Offline, huggingface_hub resolves it through refs/main.
for ref in "models--Wan-AI--Wan2.1-I2V-14B-480P $WAN_REV" "models--google--umt5-xxl $UMT5_REV"; do
  set -- $ref
  mkdir -p "$HUB/$1/refs"
  printf %s "$2" > "$HUB/$1/refs/main"
done
[[ "$MODE" == setup ]] && { echo "== setup done: code $SRC, checkpoint $CKPT, Wan2.1 files and tokenizer in $HUB"; exit 0; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# Thor's CPU and GPU share 122 GiB. The caching allocator reserved about 90 GiB for 65.7 GiB of tensors, and a
# recompile's worker processes on top ran the full run out of memory. Expandable segments let the pool grow in place
# instead of fragmenting, and one compile worker keeps a recompile small. Neither changes what is computed or timed.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1

GPU=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
mkdir -p "$OUT"
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "host: $(hostname)"
  echo "gpu: $GPU"
  echo "code: dreamzero0/dreamzero@$CODE_SHA, socket_test_optimized_AR.py"
  echo "checkpoint: GEAR-Dreams/DreamZero-DROID@$CKPT_REV"
  echo "wan2.1 files the loader fetches: Wan-AI/Wan2.1-I2V-14B-480P@$WAN_REV"
  echo "tokenizer: google/umt5-xxl@$UMT5_REV"
  echo "launch: torchrun --standalone --nproc_per_node=1, --enable-dit-cache"
  echo "container: $IMAGE"
  echo "note: bench.py adapts the released fused_attn_fwd call to the container's newer Transformer Engine argument list (same kernel)"
  echo "allocator: PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF, TORCHINDUCTOR_COMPILE_THREADS=$TORCHINDUCTOR_COMPILE_THREADS"
  echo "note: bench.py builds the model with BF16 as the default dtype, so the released FP32 build and BF16 cast do not run Thor out of memory (same timed weights)"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt" 2>&1 || true
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
python -m pip list --format=freeze > "$OUT/pip-freeze.txt"

PY="python -u -m torch.distributed.run --standalone --nproc_per_node=1 profiling/dreamzero/bench.py --code $SRC --checkpoint $CKPT --out $OUT"
if [[ "$MODE" == timeline ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  [[ "$MODE" == quick ]] || $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
