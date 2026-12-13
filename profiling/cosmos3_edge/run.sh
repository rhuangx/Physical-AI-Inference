#!/usr/bin/env bash
# Time Cosmos 3 Edge in PyTorch with the released RoboLab policy server and its DROID checkpoint, and save everything
# needed to reproduce it under results/cosmos-3-edge/<gpu>/.
#
# Usage (from the repo root, on a pod or on Thor):
#   bash profiling/cosmos3_edge/run.sh setup      # clone the code, install packages, check the weights. No timing
#   bash profiling/cosmos3_edge/run.sh quick      # smoke test: 3 warm-up calls, then 3 timed calls
#   bash profiling/cosmos3_edge/run.sh            # quick, then the full timing of 50 calls (same as: run.sh full)
#   bash profiling/cosmos3_edge/run.sh timeline   # kernel-by-kernel timeline of one call, with the part each kernel is in
#   bash profiling/cosmos3_edge/run.sh tokens     # count the text tokens of the logged caption with the released tokenizer. CPU only
#
# On a pod (RTX 4090) everything large goes to the container disk under WORK (default /root/cosmos3-edge), not
# /workspace: the venv of the released x86 pins (requirements.txt) with its uv cache, about 12 GB, and the Hugging Face
# cache with the same two files as on Thor, 12.0 GB, downloaded at the pinned revisions and checked against the same
# sha256 pins. The pod's GPU is its own, so the script only checks that no other process is on it.
#
# On Thor the weights are already in the default Hugging Face cache, ~/.cache/huggingface, which the container mounts:
# the checkpoint repo nvidia/Cosmos3-Edge-Policy-DROID (9.17 GB) and Wan2.2_VAE.pth from Wan-AI/Wan2.2-TI2V-5B (2.82 GB),
# which the released tokenizer loader fetches through the cosmos checkpoint registry. setup checks them against their sha256
# and downloads only a file that is missing or different. None is gated. A HF_TOKEN in the environment is used by
# huggingface_hub if set, and never printed.
#
# The released code reads the cache through its own downloader (cosmos_framework/utils/checkpoint_db.py), which offline
# accepts a snapshot file only if its symlink points into that repo's own blobs folder. Thor's cache, written by
# huggingface_hub 2.x, keeps its blobs in a store shared by all repos, so this script builds a cache of the standard
# layout for the two repos under ~/.cache/huggingface/hub-cosmos3-edge, hard-linked to the same files (no extra disk),
# with refs/main pointing at the pinned checkpoint commit as the server asks for revision "main". The timed process
# reads only that cache, offline.
#
# Thor is shared with another user. This script reads the power mode (nvpmodel -q) and the clocks (jetson_clocks --show)
# and never sets them, starts only its own --rm container and touches no other container or job. It refuses to time
# while another process is on the GPU, while the GPU is busy, or while less than MIN_FREE_GB of memory is available.
#
# The model runs inside NVIDIA's PyTorch container, which has PyTorch, Triton and Transformer Engine built for Thor. This
# script clones the code on Thor, records the board's state, checks the GPU and memory, then reruns itself in the
# container.
set -euo pipefail

cd "$(dirname "$0")/../.."
MODE="${1:-}"
[[ "$MODE" =~ ^(|full|setup|quick|timeline|tokens)$ ]] || { echo "unknown mode: $MODE" >&2; exit 2; }
export HF_HUB_ENABLE_HF_TRANSFER=0
JETSON=0
[[ -f /etc/nv_tegra_release || -n "${IN_CONTAINER:-}" ]] && JETSON=1
IMAGE=nvcr.io/nvidia/pytorch:26.05-py3
MIN_FREE_GB=${MIN_FREE_GB:-40}              # GiB available (free -g) before loading: 9.2 GB of weights and the compile

# The released code and weights, pinned. The server is cosmos_framework/scripts/action_policy_server_robolab.py, run as
#   python -m cosmos_framework.scripts.action_policy_server_robolab --checkpoint-path nvidia/Cosmos3-Edge-Policy-DROID
# It resolves the checkpoint with the cosmos downloader at revision "main". The checkpoint's config.json names the VAE
# as pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth, which download_checkpoint_v2 maps through the checkpoint
# registry (cosmos_framework/checkpoint/registrations.py) to Wan-AI/Wan2.2-TI2V-5B at a pinned commit.
# The code is pinned to 928e85f6, the last commit before the framework's December 9 layout sync (6e79f713). The
# checkpoint (December 7) names its config class by the pre-sync module path, which later commits no longer have.
CODE_SHA=928e85f60a63605b73fd7e505f0c4727fe5d4e8b
CKPT_REPO=nvidia/Cosmos3-Edge-Policy-DROID
CKPT_REV=acdc72b2dec7057255a43b9a9c35f8e1d5bd69ab
WAN_REPO=Wan-AI/Wan2.2-TI2V-5B
WAN_REV=921dbaf3f1674a56f47e83fb80a34bac8a8f203e

if [[ $JETSON == 1 ]]; then
  H=${REAL_HOME:-$HOME}                      # inside the container HOME is a scratch folder, REAL_HOME is Thor's
  WORK=$H/.cache/vla-profiling/cosmos3_edge
  export HF_HOME=$H/.cache/huggingface        # the default cache, shared with the other notes' Hugging Face files
else
  WORK=${WORK:-/root/cosmos3-edge}
  export HF_HOME=$WORK/hf-home UV_CACHE_DIR=${UV_CACHE_DIR:-/root/uv-cache}
fi
SRC=$WORK/cosmos-framework
HUB=$HF_HOME/hub
MIRROR=$HF_HOME/hub-cosmos3-edge              # the standard-layout cache the timed process reads
CKPT=$HUB/models--${CKPT_REPO//\//--}/snapshots/$CKPT_REV
WAN=$HUB/models--${WAN_REPO//\//--}/snapshots/$WAN_REV
OUT=results/cosmos-3-edge/nvidia-thor        # a pod's folder is named after its GPU, below
[[ "$MODE" == timeline ]] && OUT=$OUT/timeline
mkdir -p "$WORK" "$HF_HOME"

pins() {                                    # sha256 of every file of the checkpoint repo and of the VAE
  cat <<EOF
6de6afd77ac2ec5f01d2f6a0633de6b0d7a9d4e594445cd984e5d701a4e58dde  $CKPT/.gitattributes
1d65943c20dac47c4250b5a4a71266c001f6c85a17dad556ad00dbfc2a8115a9  $CKPT/BIAS.md
7d9e73df359fc9c0fcffdc18045018f55f124e5a6b6f71268a93d63c56e1a997  $CKPT/EXPLAINABILITY.md
0298f236e550d4064cd8d83babad8dfc791295bba602210ca6c8106a993ca699  $CKPT/PRIVACY.md
1696338282e4e267b071c5ccb77fb0a000238c03eeba1ee703d44e6195dc364f  $CKPT/README.md
b59cf989cb66eb3b1c5e0692d04c42b9a39751801259b225733ab9493e08f03b  $CKPT/SAFETY.md
7120ee6666468d4e9b2dc11e133ac5c2fa765fa5907706bf0f906270aa5510c8  $CKPT/chat_template.jinja
a279d57b84d458c2aeeaf9698aee8c1b3830204422da67ab31c801ab57225019  $CKPT/checkpoint.json
da6a23cbf4477aafda3e773874bf2c98d6869156e8a450d944e2f28c94eee00b  $CKPT/config.json
e58be532287ee0820a11693df0890f798d52f2fe440f41378077bd42857843f8  $CKPT/convert_cosmos3_to_diffusers.py
7277bfaa08b64ba8783482aa7225814e66260912e02c567b82273418e4f97490  $CKPT/generation_config.json
b461f2ec2b9a802bef542906d3c99c0f3c74d221ced62c912dddfc5b5f41b082  $CKPT/images/benchmark-robolab.png
9fc3bbe018e05f56e2d6468621fa2096729b54ea2cc59b9ae2fe6f69f0102ca9  $CKPT/images/cosmos3-edge-policy-droid-graph.png
b81262b29147bb0cdeca3f87263e2229deb94414682c074ac04a47dedd7131f7  $CKPT/model.safetensors.index.json
6e0a5c43411271246ee0446dc644ac38eaf72958ca4dc2fb59c2fb3e3893420e  $CKPT/model_index.json
3d64547490570b80dc3b950e39472d6b074d9e83c9ebecfbf2642de07cf87a93  $CKPT/modular_model_index.json
7fc1e423001190416180fa0a22eb1ed0cb5fb90b525a6205fbe6d2316aa46a60  $CKPT/preprocessor_config.json
7a670dbb2f5f5e3de6570ed6c01e7f01b9b7fb0e00515d4ebef53b8f8c049fd1  $CKPT/processor_config.json
6b04159c2b2116e9055d52d776e3e15f5923e8251aa3a8d43215d7040cc30505  $CKPT/scheduler/scheduler_config.json
e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b  $CKPT/special_tokens_map.json
7120ee6666468d4e9b2dc11e133ac5c2fa765fa5907706bf0f906270aa5510c8  $CKPT/text_tokenizer/chat_template.jinja
e9435fefd6d838fd9fcbbc44b97a8e3ff322be7f6dfb7e4fd2468586574bb52b  $CKPT/text_tokenizer/special_tokens_map.json
4dc692a99dca6d92a44e9529ffb53541eb79bb260eec7281bc51268c05d7311c  $CKPT/text_tokenizer/tokenizer.json
c090fba86f7a4e4bf0c7b065f52083eef0945534e7f0c48702f8786c0137d0a3  $CKPT/text_tokenizer/tokenizer_config.json
4dc692a99dca6d92a44e9529ffb53541eb79bb260eec7281bc51268c05d7311c  $CKPT/tokenizer.json
85577f01be64ea03ee9aacc0536088e47b96971e4aff21e0aa604900b1410386  $CKPT/tokenizer_config.json
9d8f50a1d9ddef654c02980918e855ae116e2765e2bea718794e0f6d14a3615f  $CKPT/transformer/config.json
1815af3a075108820c1f3c26d50b999299a8d831526cf561a20249bf1bb6fcd1  $CKPT/transformer/cosmos_framework_model.safetensors
99b0ff1f9dbdcb497fac16cbc0ebe33dee19653b4c182fa0d474433dcc845206  $CKPT/transformer/diffusion_pytorch_model-00001-of-00002.safetensors
1842fefdacd0dcbb8ab543b59848a0b696e0c9634676bc76db9e0c971fe328d5  $CKPT/transformer/diffusion_pytorch_model-00002-of-00002.safetensors
504ed8bf62349b2d0b6a8923a76157b670585da026d00d4d82a667ab02d3afda  $CKPT/transformer/diffusion_pytorch_model.safetensors.index.json
2af4752d63e8b308b8bfd29798ec6663886583ab228d7c643f559612c54df1ca  $CKPT/vae/config.json
230496cb59ff85bc9c040487737c4062480cb61c71e697b197b4c30142f2a0da  $CKPT/vae/diffusion_pytorch_model.safetensors
4c7a48dd35a60057358a4269ae1e1402a70170bef916df1d850f15d617e225f7  $CKPT/video_preprocessor_config.json
2180ad739ecc96b5c1e9386892d3c5c08bfa42b9cdab9aabc53b028671db89b3  $CKPT/vision_encoder/model.safetensors
20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36  $WAN/Wan2.2_VAE.pth
EOF
}
pinned() { pins | sha256sum -c --quiet - 2>/dev/null; }   # the files must be the pinned ones, byte for byte

# Thor: clone the code, record the board's state, check that nobody else is on the GPU and that memory is free, then run
# the rest inside the container.
if [[ -f /etc/nv_tegra_release && -z "${IN_CONTAINER:-}" ]]; then
  mkdir -p "$WORK/home"
  [[ -d $SRC/.git ]] || git clone -q https://github.com/NVIDIA/cosmos-framework.git "$SRC"
  git -C "$SRC" fetch -q origin $CODE_SHA 2>/dev/null || true
  git -C "$SRC" checkout -q $CODE_SHA
  if [[ "$MODE" != setup && "$MODE" != tokens ]]; then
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
      echo "Only $FREE GiB of memory is available and this run needs $MIN_FREE_GB GiB. Run again when more is free." >&2
      exit 1
    fi
  fi
  exec docker run --rm --runtime nvidia --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -u "$(id -u):$(id -g)" -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    -e HOME="$WORK/home" -e IN_CONTAINER=1 -e REAL_HOME="$HOME" ${HF_TOKEN:+-e HF_TOKEN} \
    -v "$WORK:$WORK" -v "$HF_HOME:$HF_HOME" -v "$PWD:$PWD" -w "$PWD" "$IMAGE" bash profiling/cosmos3_edge/run.sh "$MODE"
fi

if [[ $JETSON == 1 ]]; then
  # Inside the container: the inference path's packages resolved for ARM, in a folder the container's Python reads
  # first. The container keeps its own PyTorch, Triton and Transformer Engine. bench.py imports the code from its
  # checkout, so it needs no install.
  SITE=$WORK/site
  STAMP=$SITE/.done-$(sha256sum profiling/cosmos3_edge/requirements-thor.txt | cut -c1-12)
  if [[ ! -f $STAMP ]]; then
    rm -rf "$SITE"
    PIP_CONSTRAINT= python -m pip install -q --no-deps --target "$SITE" -r profiling/cosmos3_edge/requirements-thor.txt
    touch "$STAMP"
  fi
  export PYTHONPATH=$SITE${PYTHONPATH:+:$PYTHONPATH}
  PYBIN=python
  FREEZE="python -m pip list --format=freeze"
else
  # Pods: the code at the pinned commit, and a venv of its own with the released pins for linux x86_64 and CPython 3.13
  # (the cu128 group: PyTorch from PyTorch's index, the attention wheels from the released cosmos index). bench.py
  # imports the code from its checkout, so it needs no install.
  [[ -d $SRC/.git ]] || git clone -q https://github.com/NVIDIA/cosmos-framework.git "$SRC"
  git -C "$SRC" fetch -q origin $CODE_SHA 2>/dev/null || true
  git -C "$SRC" checkout -q $CODE_SHA
  python -m pip install -q uv
  [[ -x $WORK/venv/bin/python ]] || python -m uv venv -q -p 3.13 "$WORK/venv"
  PYBIN=$WORK/venv/bin/python
  python -m uv pip install -q --python "$PYBIN" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://nvidia-cosmos.github.io/cosmos-dependencies/v1.5.0 \
    -r profiling/cosmos3_edge/requirements.txt
  FREEZE="python -m uv pip freeze --python $PYBIN"
fi

download() {
  $PYBIN - <<PY
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("$CKPT_REPO", revision="$CKPT_REV")
hf_hub_download("$WAN_REPO", "Wan2.2_VAE.pth", revision="$WAN_REV")
PY
}
STAMP=$WORK/.verified-$(pins | sha256sum | cut -c1-12)
if [[ ! -f $STAMP ]]; then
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

# The standard-layout cache: per repo, blobs/<sha256> hard-linked to the verified file, snapshots/<commit>/<path> a
# relative symlink to it, and refs/main the pinned commit. Same mount as the cache, so the hard links work in here.
mirror() {
  local repo=$1 rev=$2 src=$3 dst=$MIRROR/models--${1//\//--} sha path rel link file
  pins | while read -r sha path; do
    [[ $path == "$src"/* ]] || continue
    rel=${path#"$src"/}
    link=$dst/snapshots/$rev/$rel
    file=$(readlink -f "$path")
    mkdir -p "$dst/blobs" "$(dirname "$link")"
    [[ -f $dst/blobs/$sha ]] || ln "$file" "$dst/blobs/$sha" 2>/dev/null || cp "$file" "$dst/blobs/$sha"
    ln -sfn "$(realpath -s --relative-to="$(dirname "$link")" "$dst/blobs/$sha")" "$link"
  done
  mkdir -p "$dst/refs"
  printf %s "$rev" > "$dst/refs/main"
}
mirror "$CKPT_REPO" "$CKPT_REV" "$CKPT"
mirror "$WAN_REPO" "$WAN_REV" "$WAN"
[[ "$MODE" == setup ]] && { echo "== setup done: code $SRC, weights in $HUB, the timed run's cache in $MIRROR"; exit 0; }
export HF_HUB_CACHE=$MIRROR HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
if [[ "$MODE" == tokens ]]; then              # no GPU, no timing: the tokenizer the timed run built, on its logged caption
  $PYBIN profiling/cosmos3_edge/count_tokens.py --code "$SRC" --checkpoint "$MIRROR/models--${CKPT_REPO//\//--}/snapshots/$CKPT_REV" \
    --results results/cosmos-3-edge/nvidia-thor/nvidia-thor.json --out results/cosmos-3-edge/nvidia-thor/text-tokens.json
  exit 0
fi
# Thor's CPU and GPU share 122 GiB: let the caching allocator grow in place instead of fragmenting, and keep torch.compile
# to one worker. Neither changes what is computed or timed (the same settings as DreamZero's run.sh). Pods use the same
# settings, so both GPUs run alike.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=1

GPU=$($PYBIN -c "import torch; print(torch.cuda.get_device_name(0))")
if [[ $JETSON == 0 ]]; then
  # Pods: the results folder is named after the GPU, and nothing else may be on it while it is timed.
  SLUG=$(echo "$GPU" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-|-$//g')
  OUT=results/cosmos-3-edge/$SLUG
  [[ "$MODE" == timeline ]] && OUT=$OUT/timeline
  APPS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null \
         | grep -v -i -e '^\s*$' -e 'no running' || true)
  if [[ -n $APPS ]]; then
    echo "Another process is on the GPU, so this run would share it:" >&2
    echo "$APPS" >&2
    exit 1
  fi
  BUSY=0
  for i in 1 2 3; do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9 || true)
    [[ ${u:-0} -gt $BUSY ]] && BUSY=$u
    sleep 1
  done
  if [[ $BUSY -gt 5 && -z "${FORCE:-}" ]]; then
    echo "The GPU is ${BUSY}% busy with another job, so timings would be off. Run again when it is free." >&2
    exit 1
  fi
fi
mkdir -p "$OUT"
echo "== $GPU -> $OUT"
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git rev-parse HEAD)"
  echo "git_dirty_profiling: $(git status --porcelain -- profiling | wc -l)"
  echo "host: $(hostname)"
  echo "gpu: $GPU"
  echo "code: NVIDIA/cosmos-framework@$CODE_SHA, cosmos_framework/scripts/action_policy_server_robolab.py"
  echo "checkpoint: $CKPT_REPO@$CKPT_REV"
  echo "vae the tokenizer loader fetches: $WAN_REPO@$WAN_REV, Wan2.2_VAE.pth"
  echo "launch: python -m cosmos_framework.scripts.action_policy_server_robolab --checkpoint-path $CKPT_REPO, websocket layer left out"
  if [[ $JETSON == 1 ]]; then
    echo "container: $IMAGE"
  else
    echo "python: $($PYBIN -c 'import platform; print(platform.python_version())'), profiling/cosmos3_edge/requirements.txt"
    echo "compute_apps_before_run: none"
    echo "gpu_busy_before_run: ${BUSY}%"
    echo "pod_id: ${RUNPOD_POD_ID:-none}"
  fi
  echo "note: bench.py hands the server's generate_samples_from_batch call to the pipeline's executor, where the released layout moved it (same method, same arguments)"
} > "$OUT/run-info.txt"
lscpu > "$OUT/lscpu.txt" 2>&1 || true
nvidia-smi -q > "$OUT/nvidia-smi.txt" 2>&1 || true
$FREEZE > "$OUT/pip-freeze.txt"

PY="$PYBIN -u profiling/cosmos3_edge/bench.py --code $SRC --checkpoint $CKPT_REPO --out $OUT"
if [[ "$MODE" == timeline ]]; then
  $PY --timeline 2>&1 | tee "$OUT/timeline.log"
else
  $PY --quick 2>&1 | tee "$OUT/quick.log"
  [[ "$MODE" == quick ]] || $PY 2>&1 | tee "$OUT/full.log"
fi
echo "== done: $OUT"
