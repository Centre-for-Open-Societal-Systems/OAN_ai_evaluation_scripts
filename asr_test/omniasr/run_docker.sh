#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="omniasr-benchmark"
DATA_DIR="/data/evaluation"

echo "=== Building Docker image: ${IMAGE_NAME} ==="
docker build -t "${IMAGE_NAME}" .

echo ""
echo "=== Running OmniASR benchmark container with GPU ==="
echo "    NOTE: Requires Ampere+ GPU (A10G, A100) for bfloat16 support."
docker run --rm \
    --gpus all \
    --shm-size=8g \
    -v "${DATA_DIR}:/workspace" \
    -v "${DATA_DIR}/hf_cache:/root/.cache/huggingface" \
    "${IMAGE_NAME}"

echo ""
echo "=== Done. Results at ${DATA_DIR}/omniasr_benchmark_results.csv ==="
echo "=== Samples at ${DATA_DIR}/omniasr_benchmark_samples.csv ==="
