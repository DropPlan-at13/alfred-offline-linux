#!/usr/bin/env bash
# Download the sentence-embedding model used for semantic memory search (bge-small-en-v1.5, int8 ONNX, ~34 MB).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/data/models/embed/bge-small-en-v1.5"
HF=https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main
mkdir -p "$DIR"
curl -L --fail -C - -o "$DIR/model_quantized.onnx" "$HF/onnx/model_quantized.onnx"
curl -L --fail -C - -o "$DIR/tokenizer.json" "$HF/tokenizer.json"
curl -L --fail -C - -o "$DIR/tokenizer_config.json" "$HF/tokenizer_config.json"
echo "saved to $DIR"; du -sh "$DIR"
