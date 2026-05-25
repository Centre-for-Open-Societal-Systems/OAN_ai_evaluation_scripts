#!/usr/bin/env bash
# OmniASR Amharic — Fine-tuning Driver
#
# Run on a g6e.2xlarge (L40S 48 GB, 64 GB RAM) instance after data volume mount.
# This script:
#   1. Builds the fine-tuning Docker image.
#   2. Runs the container (data prep → train → evaluate) with GPU + HF cache.
#   3. Streams logs to /data/finetune/run.log (also tails to stdout).
#
# Prerequisites:
#   - Docker with NVIDIA runtime
#   - /data/finetune mounted (mkfs.ext4 + mount as in omniasr/README.md)
#   - HF_TOKEN exported (for HuggingFace dataset access — required for some configs)
#   - Run as a user in the docker group (or with sudo)

set -euo pipefail

IMAGE_NAME="omniasr-finetune"
DATA_DIR="/data/finetune"
LOG_FILE="${DATA_DIR}/run.log"

# ── HF token ──────────────────────────────────────────────────────────────────
TOKEN_FILE="/home/ec2-user/.hf_token"
if [ -f "$TOKEN_FILE" ]; then
    HF_TOKEN=$(cat "$TOKEN_FILE")
    export HF_TOKEN
    echo "Loaded HF_TOKEN from $TOKEN_FILE"
elif [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN not set and $TOKEN_FILE missing."
    echo "         WaxalNLP and other gated datasets will fail. Set via:"
    echo "         echo hf_xxx > $TOKEN_FILE && chmod 600 $TOKEN_FILE"
fi

# ── Pre-flight checks ─────────────────────────────────────────────────────────

if [ ! -d "${DATA_DIR}" ]; then
    echo "ERROR: ${DATA_DIR} does not exist. Mount your data volume first."
    echo "       See omniasr/README.md for the EC2 setup commands."
    exit 1
fi

mkdir -p "${DATA_DIR}/data" "${DATA_DIR}/ckpt" "${DATA_DIR}/eval" "${DATA_DIR}/hf_cache"

# ── Build ─────────────────────────────────────────────────────────────────────
echo "=== Building Docker image: ${IMAGE_NAME} ==="
docker build -t "${IMAGE_NAME}" -f Dockerfile.finetune .

# ── Run ───────────────────────────────────────────────────────────────────────
echo ""
echo "=== Starting fine-tune (logs → ${LOG_FILE}) ==="
echo "    GPU:        $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"
echo "    Image:      ${IMAGE_NAME}"
echo "    Data dir:   ${DATA_DIR}"
echo ""

docker run --rm \
    --gpus all \
    --shm-size=16g \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e WANDB_API_KEY="${WANDB_API_KEY:-}" \
    -v "${DATA_DIR}:/data/finetune" \
    -v "${DATA_DIR}/hf_cache:/root/.cache/huggingface" \
    "${IMAGE_NAME}" \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=== Done ==="
echo "    Checkpoint: ${DATA_DIR}/ckpt/final"
echo "    Eval CSV:   ${DATA_DIR}/eval/eval_results.csv"
echo "    Full log:   ${LOG_FILE}"
