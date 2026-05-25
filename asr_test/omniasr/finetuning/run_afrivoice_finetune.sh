#!/usr/bin/env bash
# OmniASR Amharic — Path A: Afrivoice-only 1-epoch fine-tune from epoch_4
#
# Hypothesis test: does adding Digital Umuganda's Afrivoice_Ethiopia dataset
# (124k Amharic clips, 618 hrs, separate from WaxalNLP) break our FLEURS WER
# plateau at 0.1833?
#
# Resumes from /data/finetune/ckpt/epoch_4 and trains 1 epoch on Afrivoice ONLY.
# If FLEURS WER drops noticeably (≤ 0.17), data was the bottleneck → Path B
# full retrain on combined corpus. If WER stays at ~0.18, data isn't the
# bottleneck → try higher LoRA rank.
#
# Usage:
#   sudo bash run_afrivoice_finetune.sh

set -euo pipefail

IMAGE_NAME="omniasr-finetune"
DATA_DIR="/data/finetune"
AFRI_DATA_DIR="${DATA_DIR}/data_afrivoice"   # separate manifest from the main 107k corpus
CKPT_DIR="${DATA_DIR}/ckpt_afrivoice"        # separate ckpt dir to not clobber epoch_4
EVAL_DIR="${DATA_DIR}/eval_afrivoice"
LOG_FILE="${DATA_DIR}/afrivoice_run.log"
TOKEN_FILE="/home/ec2-user/.hf_token"
CODE_DIR="/home/ec2-user/omniasr/finetuning"
CACHE_DIR="${DATA_DIR}/cache"

# ── HF token ──────────────────────────────────────────────────────────────────
if [ -f "$TOKEN_FILE" ]; then
    HF_TOKEN=$(cat "$TOKEN_FILE")
    export HF_TOKEN
    echo "Loaded HF_TOKEN from $TOKEN_FILE"
else
    echo "ERROR: HF_TOKEN missing. Need it for the gated Afrivoice dataset."
    exit 1
fi

# ── Pre-flight ────────────────────────────────────────────────────────────────
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: $DATA_DIR not found. Run bootstrap.sh first."
    exit 1
fi
if [ ! -d "${DATA_DIR}/ckpt/epoch_4" ]; then
    echo "ERROR: ${DATA_DIR}/ckpt/epoch_4 missing — need the resumed adapter."
    exit 1
fi

mkdir -p "$AFRI_DATA_DIR" "$CKPT_DIR" "$EVAL_DIR" "$CACHE_DIR"

if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "ERROR: docker image '$IMAGE_NAME' not present. Build first."
    exit 1
fi

# ── Run ───────────────────────────────────────────────────────────────────────
echo ""
echo "=== Path A: Afrivoice-only fine-tune from epoch_4 ==="
echo "    Log: $LOG_FILE"
echo "    Started: $(date)"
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
        if [ -s /data/finetune/data_afrivoice/manifest.tsv ]; then
            ROWS=\$(wc -l < /data/finetune/data_afrivoice/manifest.tsv)
            echo \"=== STAGE 1: skipping (afrivoice manifest exists with \$ROWS rows) ===\"
        else
            echo '=== STAGE 1: prepare_data --datasets afri (full Afrivoice corpus) ==='
            python3 /app/prepare_data.py --output_dir /data/finetune/data_afrivoice --datasets afri
        fi
        echo ''
        echo '=== STAGE 2: train (1 epoch, resume from epoch_4, Afrivoice only) ==='
        python3 /app/train.py \
            --data_dir         /data/finetune/data_afrivoice \
            --output_dir       /data/finetune/ckpt_afrivoice \
            --eval_dir         /data/finetune/eval_afrivoice \
            --resume_from      /data/finetune/ckpt/epoch_4 \
            --start_epoch      0 \
            --epochs           1 \
            --batch_size       4 \
            --grad_accum       16 \
            --lr               3e-5 \
            --log_every        50 \
            --save_every       300 \
            --eval_after_epoch true \
            --eval_n_samples   500
        echo ''
        echo '=== Path A complete. Adapter at /data/finetune/ckpt_afrivoice/epoch_1 ==='
    " 2>&1 | tee -a "$LOG_FILE"

echo ""
echo "=== Done at: $(date) ==="
echo "    Adapter:    $CKPT_DIR/epoch_1"
echo "    Eval CSV:   $EVAL_DIR/per_epoch_eval.csv"
echo "    Log:        $LOG_FILE"
