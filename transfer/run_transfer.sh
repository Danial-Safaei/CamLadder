#!/usr/bin/env bash
# ISU Challenge (ICSE 2027) Track A, team-28: transfer study on the HPC GPU (written by Claude, 27 Nov 2026).
#
# Run it ONCE in the terminal of the GPU node (the one where nvidia-smi shows the NVIDIA L40):
#     bash ~/isu_transfer/hpc_bundle/run_transfer.sh
# It moves itself to the background at once (nohup), so you can close the terminal. Watch it with the
# "tail -f" line it prints. Re-running it later resumes: answers already written are kept.
#
# What it does (everything is logged in ~/isu_transfer/logs; results in ~/isu_transfer/results):
#   0. a Python 3.11 environment with the same package versions as the PC (torch 2.6.0+cu124,
#      transformers 4.57.6, numpy 2.4.6 ...), in a folder with enough free disk
#   1. transfer.py, part 1: the leaderboard SUT (Qwen2.5-VL-3B, real photos and the four entries
#      only), Moondream2 (the starter kit's default SUT) and five open VLMs answer the official
#      failure question for every image of the bundle (~370 images each)
#   2. our submitted tool, run on this L40 (the same chip family as the L40S of the final
#      evaluation): time per scene and the chosen candidates for theta 0.8 (push 3), theta 0
#      (push 1) and theta 1.0 (push 2), with the starter kit's own runner and failure function
#   3. transfer.py, part 2: the remaining models (and the full Qwen2.5-VL-3B matrix)
# Nothing is uploaded anywhere except the model downloads from Hugging Face; nothing outside
# ~/isu_transfer and the chosen cache folder is written. Model downloads are deleted again only
# when the disk gets below 60 GB free (each deletion is logged).

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
RES="$ROOT/results"
LOGS="$ROOT/logs"
mkdir -p "$RES" "$LOGS"

if [ "${ISU_CHILD:-0}" != "1" ]; then
    STAMP="$(date +%Y%m%d_%H%M%S)"
    export ISU_CHILD=1
    nohup bash "$HERE/run_transfer.sh" "$@" > "$LOGS/run_$STAMP.log" 2>&1 < /dev/null &
    echo "Started in the background (process $!). It keeps running when this terminal is closed."
    echo "Watch it:        tail -f $LOGS/run_$STAMP.log"
    echo "Results so far:  cat $RES/transfer/summary.txt"
    echo "Stop it:         kill $!"
    exit 0
fi

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }
say "=== ISU transfer study on $(hostname); bundle $HERE"
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv || { say "STOPPED: nvidia-smi failed (is this the GPU node?)"; exit 1; }

# ---------------------------------------------------------------- 0. a folder with free disk (not a RAM disk)
FAST=""
best_free=0
for d in "${ISU_FAST:-}" "/scratch/$USER" "/scratch/users/$USER" "/local/$USER" "/localscratch/$USER" "/tmp/$USER" "$ROOT/cache"; do
    [ -z "$d" ] && continue
    mkdir -p "$d" 2>/dev/null || continue
    [ -w "$d" ] || continue
    fstype="$(df -PT "$d" | awk 'NR==2{print $2}')"
    [ "$fstype" = "tmpfs" ] && continue
    free_gb="$(df -Pk "$d" | awk 'NR==2{print int($4/1048576)}')"
    say "candidate cache folder $d: $free_gb GB free ($fstype)"
    if [ "$free_gb" -ge 120 ] && [ -z "$FAST" ]; then FAST="$d"; best_free="$free_gb"; fi
    if [ -z "$FAST" ] && [ "$free_gb" -gt "$best_free" ]; then best_free="$free_gb"; best_dir="$d"; fi
done
[ -z "$FAST" ] && FAST="${best_dir:-$ROOT/cache}"
FAST="$FAST/isu_transfer_cache"
mkdir -p "$FAST"
say "cache folder: $FAST ($(df -Ph "$FAST" | awk 'NR==2{print $4}') free)"
export HF_HOME="$FAST/hf_home"
export HF_HUB_DISABLE_TELEMETRY=1
export UV_CACHE_DIR="$FAST/uv_cache"
export UV_PYTHON_INSTALL_DIR="$FAST/uv_python"
export PYTHONUNBUFFERED=1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

# ---------------------------------------------------------------- 0b. Python environment (same versions as the PC's isu_work\env)
if ! command -v uv >/dev/null 2>&1; then
    if [ ! -x "$FAST/uvbin/uv" ]; then
        say "installing uv (a Python package manager) into $FAST/uvbin"
        curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$FAST/uvbin" INSTALLER_NO_MODIFY_PATH=1 sh || { say "STOPPED: could not install uv"; exit 1; }
    fi
    export PATH="$FAST/uvbin:$PATH"
fi
VENV="$FAST/venv"
if [ ! -x "$VENV/bin/python" ]; then
    say "creating the Python 3.11 environment in $VENV"
    uv venv "$VENV" --python 3.11 || { say "STOPPED: uv venv failed"; exit 1; }
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
if ! python -c "import transformers, torch, skimage, sklearn, num2words" >/dev/null 2>&1; then
    say "installing packages (about 5 GB, a few minutes)"
    uv pip install --index-url https://download.pytorch.org/whl/cu124 "torch==2.6.0" "torchvision==0.21.0" || { say "STOPPED: torch install failed"; exit 1; }
    if ! uv pip install "transformers==4.57.6" "accelerate==1.16.0" "huggingface_hub==0.36.2" "tokenizers==0.22.2" \
        "safetensors==0.8.0" "numpy==2.4.6" "pillow==13.0.0" "scipy==1.17.1" "scikit-image==0.26.0" \
        "scikit-learn==1.9.1" "einops==0.8.2" num2words sentencepiece protobuf; then
        say "the exact PC versions could not all be installed; installing the nearest ones (logged below)"
        uv pip install "transformers==4.57.6" "accelerate>=1.10" "huggingface_hub>=0.34,<1.0" "numpy>=2.2,<2.5" \
            pillow scipy scikit-image scikit-learn einops num2words sentencepiece protobuf || { say "STOPPED: package install failed"; exit 1; }
    fi
fi
python - <<'EOF' || { say "STOPPED: PyTorch cannot use the GPU"; exit 1; }
import sys, torch, transformers, numpy, PIL, scipy, skimage
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| numpy", numpy.__version__, "| Pillow", PIL.__version__, "| scipy", scipy.__version__, "| skimage", skimage.__version__)
print("CUDA available:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
sys.exit(0 if torch.cuda.is_available() else 1)
EOF

cd "$HERE" || exit 1

# ---------------------------------------------------------------- 1. transfer, part 1 (the models that matter most)
say "=== part 1: transfer to other systems under test"
python -u transfer.py --bundle "$HERE" --results "$RES/transfer" \
    --models "qwen25vl3b:0,moondream2,qwen25vl7b,internvl3_8b,smolvlm2_2b,llava_ov_7b,qwen3vl8b"

# ---------------------------------------------------------------- 2. our tool on the L40 (timing and determinism)
say "=== part 2: our submitted tool on this GPU (theta 0.8 = push 3, theta 0 = push 1, theta 1.0 = push 2)"
python -u code/run5/run5.py --kit "$HERE/kit" --data "$HERE/data" --sub "$HERE/code/submission_v5" \
    --out "$RES/l40_run" --kit-ref c80cdbd --no-realism \
    --variants "D_theta08=$HERE/code/policies/v5_div08_notrim.json" \
               "B_theta0=$HERE/code/policies/v3_local_t24.json" \
               "C_theta10=$HERE/code/policies/v4_div.json" \
    || say "part 2 ended with an error (see $RES/l40_run/run5_log.txt); part 3 continues"

# ---------------------------------------------------------------- 3. transfer, part 2
say "=== part 3: the remaining systems under test"
python -u transfer.py --bundle "$HERE" --results "$RES/transfer" \
    --models "qwen25vl3b,idefics3_8b,internvl3_14b,pixtral12b,qwen3vl4b,internvl3_2b"

say "=== ALL DONE. Results: $RES  (copy them to the PC with hpc_transfer.ps1 -Fetch)"
date > "$RES/DONE.txt"
