#!/usr/bin/env bash
# OmniASR Amharic — Full Fine-tuning Driver (5 epochs, per-epoch save+eval)
#
# Run on the EC2 instance (g6e.2xlarge, L40S 48 GB) after bootstrap.sh has
# completed and the data volume + Docker daemon are healthy.
#
# Differences from run_smoke_test.sh:
#   - No --max_samples cap (full ~195 k corpus)
#   - 5 epochs, per-epoch save + per-epoch eval baked into train.py
#   - Aggressive batch: per_device=32, grad_accum=2 (effective 64)
#   - Mounts the host's *.py files via -v so a code edit doesn't need an image rebuild

set -euo pipefail

IMAGE_NAME="omniasr-finetune"
DATA_DIR="/data/finetune"
LOG_FILE="${DATA_DIR}/full_run.log"
TOKEN_FILE="/home/ec2-user/.hf_token"
CODE_DIR="/home/ec2-user/omniasr/finetuning"
CACHE_DIR="${DATA_DIR}/cache"

# ── HF token ──────────────────────────────────────────────────────────────────
if [ -f "$TOKEN_FILE" ]; then
    HF_TOKEN=$(cat "$TOKEN_FILE")
    export HF_TOKEN
    echo "Loaded HF_TOKEN from $TOKEN_FILE"
elif [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN not set and $TOKEN_FILE missing."
    echo "       Run: echo hf_xxx > $TOKEN_FILE && chmod 600 $TOKEN_FILE"
    exit 1
fi

# ── Pre-flight ────────────────────────────────────────────────────────────────
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: $DATA_DIR not found. Run bootstrap.sh first."
    exit 1
fi

mkdir -p "$DATA_DIR/data" "$DATA_DIR/ckpt" "$DATA_DIR/eval" "$CACHE_DIR"

# Ensure image exists; build if missing
if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "=== Building image: $IMAGE_NAME ==="
    docker build -t "$IMAGE_NAME" -f Dockerfile.finetune . 2>&1 | tee -a "$LOG_FILE"
fi

# ── Run ───────────────────────────────────────────────────────────────────────
echo ""
echo "=== Full fine-tune run (5 epochs, per-epoch save+eval, batch 32×2=64) ==="
echo "    Log: $LOG_FILE"
echo "    Run started at: $(date)"
echo ""

docker run --rm \
    --gpus all \
    --shm-size=16g \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_TOKEN="$HF_TOKEN" \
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
        if [ -s /data/finetune/data/manifest.tsv ]; then
            ROWS=\$(wc -l < /data/finetune/data/manifest.tsv)
            echo \"=== STAGE 1: skipping (manifest exists with \$ROWS rows) ===\"
        else
            echo '=== STAGE 1: prepare_data (full corpus) ==='
            python3 /app/prepare_data.py --output_dir /data/finetune/data
        fi
        echo ''
        echo '=== STAGE 2: train (5 epochs, per-epoch save + eval) ==='
        python3 /app/train.py \
            --data_dir         /data/finetune/data \
            --output_dir       /data/finetune/ckpt \
            --eval_dir         /data/finetune/eval \
            --epochs           5 \
            --batch_size       4 \
            --grad_accum       16 \
            --log_every        50 \
            --save_every       300 \
            --resume_from      /data/finetune/ckpt/epoch_2 \
            --start_epoch      2 \
            --lr               6e-5 \
            --eval_after_epoch true \
            --eval_n_samples   500
        echo ''
        echo '=== Full run complete. Final adapter at /data/finetune/ckpt/final ==='
    " 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "=== Done at: $(date) ==="
echo "    Per-epoch eval CSV:    $DATA_DIR/eval/per_epoch_eval.csv"
echo "    Per-epoch samples CSV: $DATA_DIR/eval/per_epoch_samples.csv"
echo "    Adapter checkpoints:   $DATA_DIR/ckpt/epoch_{1..5}/, $DATA_DIR/ckpt/final/"
echo "    Train log CSV:         $DATA_DIR/ckpt/train_log.csv"
