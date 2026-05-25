#!/usr/bin/env bash
# OmniASR Amharic — Path A continuation: 2 more epochs from ckpt_afrivoice/epoch_1
#
# Only run this if the first Afrivoice epoch IMPROVED FLEURS WER vs 0.1833.
# Trains 2 more epochs on the same Afrivoice manifest, resuming from epoch_1.
#
# Output dir is separate (ckpt_afrivoice_cont) so we never clobber the proven
# epoch_1 adapter. Eval runs after each epoch.

set -euo pipefail

IMAGE_NAME="omniasr-finetune"
DATA_DIR="/data/finetune"
AFRI_DATA_DIR="${DATA_DIR}/data_afrivoice"
CONT_CKPT_DIR="${DATA_DIR}/ckpt_afrivoice_cont"
CONT_EVAL_DIR="${DATA_DIR}/eval_afrivoice_cont"
RESUME_FROM="${DATA_DIR}/ckpt_afrivoice/epoch_1"
LOG_FILE="${DATA_DIR}/afrivoice_cont_run.log"
TOKEN_FILE="/home/ec2-user/.hf_token"
CODE_DIR="/home/ec2-user/omniasr/finetuning"
CACHE_DIR="${DATA_DIR}/cache"

if [ -f "$TOKEN_FILE" ]; then
    HF_TOKEN=$(cat "$TOKEN_FILE")
    export HF_TOKEN
fi

if [ ! -d "$RESUME_FROM" ]; then
    echo "ERROR: $RESUME_FROM missing — epoch_1 of the first Afrivoice run must exist."
    exit 1
fi
if [ ! -s "${AFRI_DATA_DIR}/manifest.tsv" ]; then
    echo "ERROR: ${AFRI_DATA_DIR}/manifest.tsv missing."
    exit 1
fi

mkdir -p "$CONT_CKPT_DIR" "$CONT_EVAL_DIR" "$CACHE_DIR"

echo ""
echo "=== Path A continuation: 2 more epochs from ckpt_afrivoice/epoch_1 ==="
echo "    Log: $LOG_FILE"
echo "    Started: $(date)"
echo ""

docker run --rm \
    --gpus all \
    --shm-size=16g \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$DATA_DIR:/data/finetune" \
    -v "$CACHE_DIR:/root/.cache" \
    -v "$CODE_DIR/train.py:/app/train.py:ro" \
    -v "$CODE_DIR/evaluate.py:/app/evaluate.py:ro" \
    -v "$CODE_DIR/eval_core.py:/app/eval_core.py:ro" \
    -v "$CODE_DIR/prepare_data.py:/app/prepare_data.py:ro" \
    -v "$CODE_DIR/amharic_asr_normalizer.py:/app/amharic_asr_normalizer.py:ro" \
    "$IMAGE_NAME" \
    bash -c "
        set -e
        echo '=== Training: 2 more epochs, resume from ckpt_afrivoice/epoch_1 ==='
        python3 /app/train.py \
            --data_dir         /data/finetune/data_afrivoice \
            --output_dir       /data/finetune/ckpt_afrivoice_cont \
            --eval_dir         /data/finetune/eval_afrivoice_cont \
            --resume_from      /data/finetune/ckpt_afrivoice/epoch_1 \
            --start_epoch      0 \
            --epochs           2 \
            --batch_size       4 \
            --grad_accum       16 \
            --lr               3e-5 \
            --log_every        50 \
            --save_every       300 \
            --eval_after_epoch true \
            --eval_n_samples   500
        echo ''
        echo '=== Continuation complete. Adapters at /data/finetune/ckpt_afrivoice_cont/epoch_{1,2} ==='
    " 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "=== Done at: $(date) ==="
