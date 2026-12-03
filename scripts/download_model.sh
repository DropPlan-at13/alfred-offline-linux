#!/usr/bin/env bash
# Download the Phase 1 model (Qwen3-1.7B Q4_K_M GGUF, ~1.1 GB) into data/models.
# Usage: scripts/download_model.sh   (resumes partial downloads)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/models/Qwen3-1.7B-Q4_K_M.gguf"
URL="https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf"
mkdir -p "$(dirname "$DEST")"
curl -L --fail -C - -o "$DEST" "$URL"
echo "saved: $DEST ($(du -h "$DEST" | cut -f1))"
