#!/usr/bin/env bash
# Download Phase 2 voice models into data/models/voice/ (about 190 MB in total).
#   - whisper.cpp ggml-base.en-q5_1 (speech-to-text)
#   - Piper en_GB-alan-medium (British male text-to-speech)
#   - Vosk small en-us (keyword spotting for "hello alfred" and "alfred stop")
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/data/models/voice"
mkdir -p "$DIR"
HF=https://huggingface.co
curl -L --fail -C - -o "$DIR/ggml-base.en-q5_1.bin" "$HF/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q5_1.bin"
curl -L --fail -C - -o "$DIR/en_GB-alan-medium.onnx" "$HF/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx"
curl -L --fail -C - -o "$DIR/en_GB-alan-medium.onnx.json" "$HF/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx.json"
if [ ! -d "$DIR/vosk-model-small-en-us-0.15" ]; then
  curl -L --fail -C - -o "$DIR/vosk-small.zip" https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
  unzip -q -o "$DIR/vosk-small.zip" -d "$DIR"
  rm -f "$DIR/vosk-small.zip"
fi
echo "voice models in $DIR:"; du -sh "$DIR"/* 
