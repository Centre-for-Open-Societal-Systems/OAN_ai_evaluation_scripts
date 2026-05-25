#!/bin/bash
# Run once before docker compose up to link checkpoints into the expected location.
# Adjust SRC if your backup path differs.

SRC="$(dirname "$0")/../results/backup"
DEST="$(dirname "$0")/checkpoints"

mkdir -p "$DEST"
for epoch in epoch_10 epoch_15; do
    ln -sf "$(realpath "$SRC/$epoch")" "$DEST/$epoch"
    echo "Linked $epoch"
done
echo "Done. Run: docker compose up --build"
