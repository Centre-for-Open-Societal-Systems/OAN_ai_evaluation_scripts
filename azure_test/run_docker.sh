#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="azure-benchmark"
DATA_DIR="${1:-/data/evaluation}"

# Check Azure credentials
if [ -z "${AZURE_SPEECH_KEY:-}" ] || [ -z "${AZURE_SPEECH_REGION:-}" ]; then
    echo "ERROR: Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION environment variables."
    echo ""
    echo "  export AZURE_SPEECH_KEY='your-key-here'"
    echo "  export AZURE_SPEECH_REGION='eastus'"
    echo ""
    exit 1
fi

echo "Building Docker image: ${IMAGE_NAME}"
docker build -t "${IMAGE_NAME}" .

echo ""
echo "Running Azure ASR benchmark..."
docker run --rm \
    --gpus all \
    --shm-size=4g \
    -e AZURE_SPEECH_KEY="${AZURE_SPEECH_KEY}" \
    -e AZURE_SPEECH_REGION="${AZURE_SPEECH_REGION}" \
    -v "${DATA_DIR}:/workspace" \
    "${IMAGE_NAME}" \
    python3 /app/azure_asr_benchmark.py

echo ""
echo "Running Azure TTS benchmark..."
docker run --rm \
    --gpus all \
    --shm-size=4g \
    -e AZURE_SPEECH_KEY="${AZURE_SPEECH_KEY}" \
    -e AZURE_SPEECH_REGION="${AZURE_SPEECH_REGION}" \
    -v "${DATA_DIR}:/workspace" \
    "${IMAGE_NAME}" \
    python3 /app/azure_tts_benchmark.py

echo ""
echo "Done! Results in ${DATA_DIR}/"
echo "  ASR: azure_asr_benchmark_results.csv"
echo "  TTS: azure_tts_benchmark_results.csv"
