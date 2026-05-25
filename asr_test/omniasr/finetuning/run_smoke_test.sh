#!/usr/bin/env bash
# OmniASR Fine-tuning — Smoke Test
#
# Runs a fast end-to-end pass to verify the pipeline works:
#   - prepare_data with --max_samples 1000  (~5 min)
#   - train         with 1 epoch, save_every 50, log_every 5  (~10–20 min on L40S)
#   - evaluate      with --n_samples 50  (~5–10 min)
#
# Total: ~30–45 min. Use this BEFORE committing to the full ~10 h run.
#
# Usage:
#   chmod +x run_smoke_test.sh
#   sudo bash run_smoke_test.sh

set -euo pipefail

IMAGE_NAME="omniasr-finetune"
DATA_DIR="/data/finetune"
LOG_FILE="${DATA_DIR}/smoke.log"
TOKEN_FILE="/home/ec2-user/.hf_token"

# ── HF token ──────────────────────────────────────────────────────────────────
if [ -f "$TOKEN_FILE" ]; then
    HF_TOKEN=$(cat "$TOKEN_FILE")
    export HF_TOKEN
    echo "Loaded HF_TOKEN from $TOKEN_FILE"
elif [ -n "${HF_TOKEN:-}" ]; then
    echo "Using HF_TOKEN from environment"
else
    echo "ERROR: HF_TOKEN not set and $TOKEN_FILE missing."
    echo "       Run: echo hf_xxx > $TOKEN_FILE && chmod 600 $TOKEN_FILE"
    exit 1
fi

# ── Pre-flight ────────────────────────────────────────────────────────────────
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: $DATA_DIR not found. Run bootstrap.sh first."
    exit 1
fi

mkdir -p "$DATA_DIR/data" "$DATA_DIR/ckpt" "$DATA_DIR/eval" "$DATA_DIR/hf_cache"

# ── Build (cached on subsequent runs) ─────────────────────────────────────────
echo "=== Building image: $IMAGE_NAME ==="
docker build -t "$IMAGE_NAME" -f Dockerfile.finetune . 2>&1 | tee -a "$LOG_FILE"

# ── Smoke run ─────────────────────────────────────────────────────────────────
echo ""
echo "=== Smoke test: small sample sizes, fast pipeline ==="
echo "    Log: $LOG_FILE"
echo ""

docker run --rm \
    --gpus all \
    --shm-size=16g \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_TOKEN="$HF_TOKEN" \
    -v "$DATA_DIR:/data/finetune" \
    -v "$DATA_DIR/hf_cache:/root/.cache/huggingface" \
    "$IMAGE_NAME" \
    bash -c "
        set -e
        echo '=== STAGE 1: prepare_data --max_samples 1000 ===' && \
        python3 /app/prepare_data.py --output_dir /data/finetune/data --max_samples 1000 && \
        echo '' && \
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
echo "=== Smoke test complete ==="
echo "    Log:           $LOG_FILE"
echo "    Train log:     $DATA_DIR/ckpt/train_log.csv"
echo "    Eval results:  $DATA_DIR/eval/eval_results.csv"
echo ""
echo "If everything looks good, run the full pipeline:"
echo "    sudo bash run_finetune.sh"
