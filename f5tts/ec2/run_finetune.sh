#!/usr/bin/env bash
# Run F5-TTS Amharic fine-tuning on AWS EC2 GPU
#
# Usage:
#   chmod +x run_finetune.sh
#   bash run_finetune.sh
#
# Prerequisites:
#   - SSH key: nwkey2.pem in parent directory
#   - EC2 GPU at 3.111.246.170 (A10G, /data/models mounted at 200GB)
#   - HF_TOKEN exported (for HuggingFace dataset streaming)

set -euo pipefail

EC2_IP="3.111.246.170"
SSH_KEY="$(dirname "$0")/../nwkey2.pem"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
NORMALIZER="$(dirname "$SCRIPT_DIR")/amharic_tts_normalizer.py"
IMAGE_NAME="f5tts-finetune"
REMOTE_DIR="~/finetune"

echo "========================================"
echo "F5-TTS Amharic Fine-tuning"
echo "GPU: $EC2_IP"
echo "========================================"

# Verify normalizer exists
if [ ! -f "$NORMALIZER" ]; then
    echo "ERROR: amharic_tts_normalizer.py not found at $NORMALIZER"
    exit 1
fi

# Upload all required files
echo "Uploading files..."
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no ec2-user@"$EC2_IP" "mkdir -p $REMOTE_DIR"

scp -i "$SSH_KEY" -o StrictHostKeyChecking=no \
    "$SCRIPT_DIR/Dockerfile.finetune" \
    "$SCRIPT_DIR/prepare_data.py" \
    "$SCRIPT_DIR/F5TTS_amharic.yaml" \
    "$SCRIPT_DIR/patch_f5tts.py" \
    "$NORMALIZER" \
    ec2-user@"$EC2_IP":$REMOTE_DIR/

echo "Files uploaded."

# Build and run on remote GPU
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no ec2-user@"$EC2_IP" bash <<REMOTE
set -euo pipefail
cd $REMOTE_DIR

echo "Building Docker image: $IMAGE_NAME ..."
docker build -t $IMAGE_NAME -f Dockerfile.finetune .

echo "Starting fine-tuning (logs → /data/models/finetune/train_shunyabdu.log) ..."
nohup docker run --rm \
    --gpus all \
    --shm-size=16g \
    -e HF_HOME=/data/models/hf_cache \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -v /data/models:/data/models \
    $IMAGE_NAME \
    > /data/models/finetune/train_shunyabdu.log 2>&1 &

echo "Training started in background (PID \$!)"
echo "Monitor: tail -f /data/models/finetune/train_shunyabdu.log"
REMOTE

echo ""
echo "========================================"
echo "Fine-tuning launched on $EC2_IP"
echo "Monitor progress:"
echo "  ssh -i $SSH_KEY ec2-user@$EC2_IP 'tail -f /data/models/finetune/train_shunyabdu.log'"
echo "Checkpoints saved to:"
echo "  /data/models/finetune/ckpts/amharic_shunyabdu/"
echo "========================================"
