#!/usr/bin/env bash
# Downloads the on-device recognisers: CLIP (open vocabulary, default) and MobileNetV2 (ImageNet-1k).
# Run once; then ALFRED's vision works offline. Checksums are verified.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/models/vision
mkdir -p "$DEST"
fetch() {  # url dest sha256
  curl -fL --retry 3 -o "$2" "$1"
  echo "$3  $2" | sha256sum -c --status || { echo "checksum mismatch: $2" >&2; rm -f "$2"; exit 1; }
  echo "ok: $2"
}
fetch https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx \
      "$DEST/mobilenetv2-12.onnx" c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5
curl -fL --retry 3 -o "$DEST/imagenet_classes.txt" https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
echo "ok: $DEST/imagenet_classes.txt"

# Open-vocabulary recognition (CLIP ViT-B/32, quantised ONNX, ~156 MB). Default backend.
CLIP="$DEST/clip"
mkdir -p "$CLIP"
B=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main
fetch "$B/onnx/vision_model_quantized.onnx" "$CLIP/vision_model_quantized.onnx" \
      583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299
fetch "$B/onnx/text_model_quantized.onnx" "$CLIP/text_model_quantized.onnx" \
      73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a
fetch "$B/tokenizer.json" "$CLIP/tokenizer.json" \
      f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd
