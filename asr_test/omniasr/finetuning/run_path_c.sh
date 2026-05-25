#!/usr/bin/env bash
# Path C — fresh LoRA r=32 fine-tune on combined corpus
#   - Datasets: WaxalNLP + shunyalabs + chappM + Afrivoice  (~145 k samples)
#   - LoRA r=32 alpha=64 (doubled from original r=16 alpha=32)
#   - 5 epochs from base, batch=4 grad_accum=16, lr=1e-4 OneCycleLR
#   - Output: /data/finetune/ckpt_r32, /data/finetune/eval_r32

set -euo pipefail

IMAGE_NAME="omniasr-finetune"
DATA_DIR="/data/finetune"
LOG_FILE="${DATA_DIR}/path_c_run.log"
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
    exit 1
fi

# ── Pre-flight ────────────────────────────────────────────────────────────────
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: $DATA_DIR not found. Run bootstrap.sh first."
    exit 1
fi

mkdir -p "$DATA_DIR/data" "$DATA_DIR/ckpt_r32" "$DATA_DIR/eval_r32" "$CACHE_DIR"

if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "=== Building image: $IMAGE_NAME ==="
    docker build -t "$IMAGE_NAME" -f Dockerfile.finetune . 2>&1 | tee -a "$LOG_FILE"
fi

echo ""
echo "=== Path C run (r=32, 5 epochs, combined corpus) ==="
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
            echo '=== STAGE 1: prepare_data (full corpus incl. Afrivoice) ==='
            python3 /app/prepare_data.py --output_dir /data/finetune/data
        fi
        echo ''
        echo '=== STAGE 2: train (r=32 fresh, 5 epochs, lr=1e-4 OneCycleLR) ==='
        python3 /app/train.py \
            --data_dir         /data/finetune/data \
            --output_dir       /data/finetune/ckpt_r32 \
            --eval_dir         /data/finetune/eval_r32 \
            --epochs           5 \
            --batch_size       4 \
            --grad_accum       16 \
            --log_every        50 \
            --save_every       300 \
            --lora_r           32 \
            --lora_alpha       64 \
            --lora_dropout     0.05 \
            --lr               1e-4 \
            --warmup_steps     200 \
            --eval_after_epoch true \
            --eval_n_samples   500
        echo ''
        echo '=== Path C complete. Final adapter at /data/finetune/ckpt_r32/final ==='
    " 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "=== Done at: $(date) ==="
echo "    Per-epoch eval CSV:    $DATA_DIR/eval_r32/per_epoch_eval.csv"
echo "    Per-epoch samples CSV: $DATA_DIR/eval_r32/per_epoch_samples.csv"
echo "    Adapter checkpoints:   $DATA_DIR/ckpt_r32/epoch_{1..5}/, $DATA_DIR/ckpt_r32/final/"
echo "    Train log CSV:         $DATA_DIR/ckpt_r32/train_log.csv"
