#!/usr/bin/env bash
# sync_results.sh — Pull F5-TTS training results from EC2 to local after each epoch block
#
# Watches for epoch_N_complete.flag files on EC2.
# When a new flag appears, downloads:
#   - All tracking CSVs (epoch_progress, eval_results, eval_samples, loss_log)
#   - The epoch checkpoint (model_last.pt + vocab.txt)
#   - The flag file itself
#
# Usage (run from the oan/f5tts directory):
#   bash sync_results.sh            # runs continuously, checks every 5 minutes
#   bash sync_results.sh --once     # check once and exit
#
# Results land in:
#   oan/f5tts/results/
#       epoch_progress.csv
#       eval_results.csv
#       eval_samples.csv
#       loss_log.csv
#       epoch_5/model_last.pt
#       epoch_5/vocab.txt
#       epoch_10/model_last.pt
#       ...

set -euo pipefail

EC2_IP="13.233.206.252"
SSH_KEY="$(dirname "$0")/../nwkey2.pem"
REMOTE_BASE="/data/models/finetune"
REMOTE_CKPT="$REMOTE_BASE/ckpts/amharic_shunyabdu"
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)/results"
CHECK_INTERVAL=300   # seconds between polls (5 minutes)
TOTAL_EPOCHS=20
EVAL_INTERVAL=5

mkdir -p "$LOCAL_DIR"

SSH="ssh -i $SSH_KEY -o StrictHostKeyChecking=no -o ConnectTimeout=10"
SCP="scp -i $SSH_KEY -o StrictHostKeyChecking=no"

ONCE=false
[[ "${1:-}" == "--once" ]] && ONCE=true

pulled_epochs=()

# Load already-pulled epochs from local flag files
for flag in "$LOCAL_DIR"/epoch_*_complete.flag; do
    [[ -f "$flag" ]] || continue
    ep=$(basename "$flag" | grep -o '[0-9]*' | head -1)
    pulled_epochs+=("$ep")
done

echo "========================================"
echo "F5-TTS Result Sync"
echo "EC2: $EC2_IP"
echo "Local: $LOCAL_DIR"
echo "Checking every ${CHECK_INTERVAL}s for new epoch blocks"
echo "Already pulled epochs: ${pulled_epochs[*]:-none}"
echo "========================================"

pull_epoch() {
    local epoch=$1
    echo ""
    echo "──────────────────────────────────────"
    echo "Pulling epoch $epoch results..."
    echo "──────────────────────────────────────"

    # 1. Download all CSVs and logs (overwrite — they grow each epoch)
    for file in epoch_progress.csv eval_results.csv eval_samples.csv loss_log.csv; do
        remote="$REMOTE_BASE/$file"
        local_path="$LOCAL_DIR/$file"
        if $SSH ec2-user@"$EC2_IP" "test -f $remote" 2>/dev/null; then
            $SCP "ec2-user@${EC2_IP}:${remote}" "$local_path" && \
                echo "  ✓ $file"
        else
            echo "  - $file not found (skipping)"
        fi
    done

    # 2. Download epoch checkpoint directory
    remote_epoch_dir="$REMOTE_CKPT/epoch_${epoch}"
    local_epoch_dir="$LOCAL_DIR/epoch_${epoch}"
    mkdir -p "$local_epoch_dir"

    for file in model_last.pt vocab.txt; do
        remote="$remote_epoch_dir/$file"
        local_path="$local_epoch_dir/$file"
        if $SSH ec2-user@"$EC2_IP" "test -f $remote" 2>/dev/null; then
            $SCP "ec2-user@${EC2_IP}:${remote}" "$local_path" && \
                echo "  ✓ epoch_${epoch}/$file"
        else
            echo "  - epoch_${epoch}/$file not found"
        fi
    done

    # 3. Download flag file
    $SCP "ec2-user@${EC2_IP}:${REMOTE_BASE}/epoch_${epoch}_complete.flag" \
         "$LOCAL_DIR/epoch_${epoch}_complete.flag" 2>/dev/null && \
        echo "  ✓ epoch_${epoch}_complete.flag"

    # Print summary from flag
    flag="$LOCAL_DIR/epoch_${epoch}_complete.flag"
    if [[ -f "$flag" ]]; then
        echo ""
        echo "  Epoch $epoch summary:"
        grep -E "^(avg_mos|wer|cer)=" "$flag" | while IFS='=' read -r k v; do
            printf "    %-10s %s\n" "$k" "$v"
        done
    fi

    echo "  → Saved to: $local_epoch_dir/"
    pulled_epochs+=("$epoch")
}

while true; do
    # Check connectivity
    if ! $SSH ec2-user@"$EC2_IP" "echo ok" > /dev/null 2>&1; then
        echo "[$(date '+%H:%M:%S')] Cannot reach $EC2_IP — will retry..."
        $ONCE && exit 1
        sleep "$CHECK_INTERVAL"
        continue
    fi

    # Check for each expected epoch flag
    expected_epochs=()
    for ((e=EVAL_INTERVAL; e<=TOTAL_EPOCHS; e+=EVAL_INTERVAL)); do
        expected_epochs+=("$e")
    done

    found_new=false
    for epoch in "${expected_epochs[@]}"; do
        # Skip already pulled
        if printf '%s\n' "${pulled_epochs[@]}" | grep -q "^${epoch}$"; then
            continue
        fi

        # Check if flag exists on EC2
        flag="$REMOTE_BASE/epoch_${epoch}_complete.flag"
        if $SSH ec2-user@"$EC2_IP" "test -f $flag" 2>/dev/null; then
            pull_epoch "$epoch"
            found_new=true
        fi
    done

    if ! $found_new; then
        # Show training progress
        if [[ ${#pulled_epochs[@]} -eq 0 ]]; then
            last_pulled=0
        else
            last_pulled="${pulled_epochs[${#pulled_epochs[@]}-1]}"
        fi
        next_epoch=$((${last_pulled} + EVAL_INTERVAL))
        echo "[$(date '+%H:%M:%S')] Waiting for epoch $next_epoch ... (pulled so far: ${pulled_epochs[*]:-none})"

        # Show tail of training log for status
        latest_line=$($SSH ec2-user@"$EC2_IP" \
            "tail -3 $REMOTE_BASE/train_shunyabdu.log 2>/dev/null" || true)
        [[ -n "$latest_line" ]] && echo "  GPU: $latest_line"
    fi

    # Check if all epochs done
    all_done=true
    for ((e=EVAL_INTERVAL; e<=TOTAL_EPOCHS; e+=EVAL_INTERVAL)); do
        if ! printf '%s\n' "${pulled_epochs[@]}" | grep -q "^${e}$"; then
            all_done=false; break
        fi
    done

    if $all_done; then
        echo ""
        echo "========================================"
        echo "All $TOTAL_EPOCHS epochs pulled successfully."
        echo "Results in: $LOCAL_DIR"
        ls -lh "$LOCAL_DIR"/*.csv 2>/dev/null || true
        echo "========================================"
        exit 0
    fi

    $ONCE && exit 0
    sleep "$CHECK_INTERVAL"
done
