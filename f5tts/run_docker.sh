#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="f5tts-benchmark"
DATA_DIR="${DATA_DIR:-/data/evaluation/f5tts}"
CKPT_DIR="${CKPT_DIR:-/data/models/finetune/ckpts/amharic_cv}"
HF_CACHE_DIR="${HF_CACHE_DIR:-/data/models/hf_cache}"

mkdir -p "$DATA_DIR"

echo "=== Building Docker image: ${IMAGE_NAME} ==="
docker build -t "${IMAGE_NAME}" .

echo ""
echo "=== Running F5-TTS benchmark ==="
echo "  Results:    $DATA_DIR"
echo "  Checkpoint: $CKPT_DIR"
echo ""

docker run --rm \
    --gpus all \
    --shm-size=8g \
    -e HF_HOME=/hf_cache \
    -v "${DATA_DIR}:/workspace" \
    -v "${CKPT_DIR}:/f5tts_ckpt:ro" \
    -v "${HF_CACHE_DIR}:/hf_cache" \
    "${IMAGE_NAME}"

echo ""
echo "=== Done. Results at ${DATA_DIR}/tts_benchmark_results.csv ==="
