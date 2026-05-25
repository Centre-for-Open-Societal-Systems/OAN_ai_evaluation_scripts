#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="omni-tts-benchmark"
DATA_DIR="/data/evaluation"

echo "=== Building Docker image: ${IMAGE_NAME} ==="
docker build -t "${IMAGE_NAME}" .

echo ""
echo "=== Running benchmark container with GPU ==="
docker run --rm \
    --gpus all \
    --shm-size=8g \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -v "${DATA_DIR}:/workspace" \
    "${IMAGE_NAME}"

echo ""
echo "=== Done. Results at ${DATA_DIR}/tts_benchmark_results.csv ==="
echo "=== Samples at ${DATA_DIR}/tts_benchmark_samples.csv ==="
