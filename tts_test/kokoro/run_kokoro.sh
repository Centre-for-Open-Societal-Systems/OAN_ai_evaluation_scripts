#!/bin/bash
# Run Kokoro-82M Amharic TTS benchmark on AWS EC2
#
# Usage:
#   chmod +x run_kokoro.sh
#   sudo -E bash run_kokoro.sh
#
# Prerequisites:
#   - amharic_tts_normalizer.py must be in the same directory as this script
#   - /data/evaluation mounted (see aws_run.md)
#   - HF_TOKEN exported (needed for dataset streaming)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="kokoro-tts-benchmark"
OUTPUT_DIR="/data/evaluation"

echo "========================================"
echo "Kokoro-82M Amharic TTS Benchmark"
echo "========================================"

# Copy normalizer next to the Dockerfile so Docker COPY can find it
NORMALIZER_SRC="$(dirname "$SCRIPT_DIR")/amharic_tts_normalizer.py"
if [ ! -f "$NORMALIZER_SRC" ]; then
    # Try one level up (Downloads folder)
    NORMALIZER_SRC="$(dirname "$(dirname "$SCRIPT_DIR")")/amharic_tts_normalizer.py"
fi

if [ ! -f "$NORMALIZER_SRC" ]; then
    echo "ERROR: amharic_tts_normalizer.py not found."
    echo "Expected at: $(dirname "$SCRIPT_DIR")/amharic_tts_normalizer.py"
    exit 1
fi

cp "$NORMALIZER_SRC" "$SCRIPT_DIR/amharic_tts_normalizer.py"
echo "Copied normalizer from: $NORMALIZER_SRC"

# Build Docker image
echo "Building Docker image: $IMAGE_NAME ..."
docker build -t "$IMAGE_NAME" -f "$SCRIPT_DIR/Dockerfile.kokoro" "$SCRIPT_DIR"

# Run benchmark
echo "Running benchmark (output → $OUTPUT_DIR) ..."
docker run --rm \
    --gpus all \
    --shm-size=8g \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -v "$OUTPUT_DIR:/workspace" \
    "$IMAGE_NAME"

echo ""
echo "========================================"
echo "Done. Results in $OUTPUT_DIR:"
ls -lh "$OUTPUT_DIR"/kokoro_benchmark_*.csv 2>/dev/null || echo "  (no CSV files yet — check for errors above)"
echo "========================================"
