#!/usr/bin/env bash
# Resume the smoke test from STAGE 2 (train) — used after fixing train.py.
#
# Differences from run_smoke_test.sh:
#   - Skips Docker image rebuild (image already built)
#   - Skips STAGE 1 prepare_data (manifest already exists from prior run)
#   - Bind-mounts the host's train.py / evaluate.py / amharic_asr_normalizer.py
#     into the container so we don't need to rebuild the image after a code fix
#   - Mounts /root/.cache (broader) so fairseq2's 29 GB asset cache persists
#     between runs

set -euo pipefail

IMAGE_NAME="omniasr-finetune"
DATA_DIR="/data/finetune"
LOG_FILE="${DATA_DIR}/smoke_resume.log"
TOKEN_FILE="/home/ec2-user/.hf_token"
CODE_DIR="/home/ec2-user/omniasr/finetuning"
CACHE_DIR="${DATA_DIR}/cache"        # broader cache — covers HF + fairseq2

if [ -f "$TOKEN_FILE" ]; then
    HF_TOKEN=$(cat "$TOKEN_FILE")
    export HF_TOKEN
fi

mkdir -p "$DATA_DIR/ckpt" "$DATA_DIR/eval" "$CACHE_DIR"

echo "=== Resume smoke test (skip data prep) ==="
echo "    Log: $LOG_FILE"

docker run --rm \
    --gpus all \
    --shm-size=16g \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_TOKEN="$HF_TOKEN" \
    -v "$DATA_DIR:/data/finetune" \
    -v "$CACHE_DIR:/root/.cache" \
    -v "$CODE_DIR/train.py:/app/train.py:ro" \
    -v "$CODE_DIR/evaluate.py:/app/evaluate.py:ro" \
    -v "$CODE_DIR/amharic_asr_normalizer.py:/app/amharic_asr_normalizer.py:ro" \
    "$IMAGE_NAME" \
    bash -c "
        set -e
        echo '=== STAGE 2: train (1 epoch over 1000 samples) ===' && \
        python3 /app/train.py \
            --data_dir   /data/finetune/data \
            --output_dir /data/finetune/ckpt \
            --epochs     1 \
            --save_every 50 \
            --log_every  5 && \
        echo '' && \
        echo '=== STAGE 3: evaluate --n_samples 50 ===' && \
        python3 /app/evaluate.py \
            --ckpt_dir   /data/finetune/ckpt/final \
            --output_dir /data/finetune/eval \
            --n_samples  50
    " 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "=== Resume complete ==="
echo "    Log:           $LOG_FILE"
echo "    Train log:     $DATA_DIR/ckpt/train_log.csv"
echo "    Eval results:  $DATA_DIR/eval/eval_results.csv"
