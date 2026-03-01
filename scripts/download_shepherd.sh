#!/bin/bash
# Download SHEPHERD pretrained checkpoint from Figshare
# Run on compute node: srun bash scripts/download_shepherd.sh

set -e

DEST_DIR="data/shepherd"
DEST_FILE="$DEST_DIR/pretrain.ckpt"
URL="https://ndownloader.figshare.com/files/38081514"

mkdir -p "$DEST_DIR"

if [ -f "$DEST_FILE" ]; then
    echo "pretrain.ckpt already exists at $DEST_FILE ($(du -h "$DEST_FILE" | cut -f1))"
    exit 0
fi

echo "Downloading SHEPHERD pretrain.ckpt (2.75 GB) to $DEST_FILE ..."
wget -q --show-progress -O "$DEST_FILE" "$URL"
echo "Download complete: $(du -h "$DEST_FILE" | cut -f1)"
