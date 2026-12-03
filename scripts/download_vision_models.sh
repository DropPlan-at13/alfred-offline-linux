#!/usr/bin/env bash
# Downloads the on-device image classifier (MobileNetV2, ONNX, ImageNet-1k) and its labels.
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
