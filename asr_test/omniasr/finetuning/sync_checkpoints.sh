#!/usr/bin/env bash
# OmniASR Fine-tuning — Local-Side Checkpoint + Eval Sync
#
# Run this on your LOCAL Windows box (Git Bash or WSL) in a separate terminal
# while the EC2 fine-tune runs. It rsyncs new epoch_<N>/ adapter directories
# and per-epoch eval CSVs from the GPU instance to ./results/ every 5 minutes.
#
# Usage (Git Bash on Windows):
#   cd /c/Users/dadsh/Downloads/oan/asr_test/omniasr/finetuning
#   bash sync_checkpoints.sh
#
# Stop with Ctrl-C when the EC2 run finishes (last epoch_5 + final/ synced).

set -uo pipefail

EC2_IP="${EC2_IP:-13.233.146.202}"
SSH_KEY="${SSH_KEY:-/c/Users/dadsh/Downloads/oan/oan-gpu-OMNIASR.pem}"
LOCAL_RESULTS_DIR="${LOCAL_RESULTS_DIR:-./results}"
INTERVAL_SEC="${INTERVAL_SEC:-300}"   # 5 min

REMOTE_CKPT_DIR="/data/finetune/ckpt"
REMOTE_EVAL_DIR="/data/finetune/eval"

LOCAL_CKPT_DIR="${LOCAL_RESULTS_DIR}/ckpt"
LOCAL_EVAL_DIR="${LOCAL_RESULTS_DIR}/eval"

mkdir -p "$LOCAL_CKPT_DIR" "$LOCAL_EVAL_DIR"

echo "================================================================"
echo "OmniASR Fine-tune Local Sync"
echo "  Remote: ec2-user@${EC2_IP}:${REMOTE_CKPT_DIR}/"
echo "  Local:  ${LOCAL_CKPT_DIR}/"
echo "  Every:  ${INTERVAL_SEC}s"
echo "  Stop:   Ctrl-C"
echo "================================================================"

while true; do
    NOW=$(date '+%Y-%m-%d %H:%M:%S')
    echo ""
    echo "[$NOW] sync tick"

    # Adapter checkpoints — only safetensors / json / bin (skip noise)
    rsync -av --partial \
        -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=no" \
        --include='epoch_*/' --include='final/' \
        --include='*.safetensors' --include='*.bin' --include='*.json' \
        --include='*.csv' \
        --exclude='*' \
        "ec2-user@${EC2_IP}:${REMOTE_CKPT_DIR}/" "${LOCAL_CKPT_DIR}/" \
        2>&1 | grep -E "epoch_|final|sent|received" | head -10 || true

    # Per-epoch eval results
    rsync -av --partial \
        -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=no" \
        "ec2-user@${EC2_IP}:${REMOTE_EVAL_DIR}/" "${LOCAL_EVAL_DIR}/" \
        2>&1 | grep -E "\.csv|sent|received" | head -10 || true

    # Show what we have locally
    echo "  local epoch dirs: $(ls "${LOCAL_CKPT_DIR}" 2>/dev/null | tr '\n' ' ')"
    if [ -f "${LOCAL_EVAL_DIR}/per_epoch_eval.csv" ]; then
        echo "  per-epoch eval rows: $(wc -l < "${LOCAL_EVAL_DIR}/per_epoch_eval.csv")"
    fi

    sleep "$INTERVAL_SEC"
done
