"""On-device image classification: MobileNetV2 (ONNX, ImageNet-1k) on the CPU.

ImageNet has 1000 categories. Anything outside them is labelled as the nearest category, so the
decision layer (identify.py) treats a single frame's top guess with suspicion."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LOW_LIGHT = 80.0   # mean brightness (0-255) below which contrast is boosted before classifying


@dataclass(frozen=True)
class Prediction:
    label: str
    probability: float


def enhance_low_light(bgr: np.ndarray) -> np.ndarray:
    """Boost local contrast on dark frames (CLAHE on the lightness channel). Bright frames pass through."""
    import cv2

    if float(bgr.mean()) >= LOW_LIGHT:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """Standard ImageNet preprocessing: resize shorter side to 256, centre-crop 224, normalise."""
    import cv2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = 256 / min(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR   # INTER_AREA is for shrinking
    rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=interp)
    h, w = rgb.shape[:2]
    top, left = (h - 224) // 2, (w - 224) // 2
    crop = rgb[top:top + 224, left:left + 224].astype(np.float32) / 255.0
    crop = (crop - MEAN) / STD
    return crop.transpose(2, 0, 1).astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def load_labels(path: Path) -> list[str]:
    labels = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(labels) != 1000:
        raise ValueError(f"Expected 1000 ImageNet labels in {path}, found {len(labels)}")
    return labels


class Classifier:
    def __init__(self, model_path: Path, labels_path: Path, top_k: int = 3) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input = self.session.get_inputs()[0].name
        self.labels = load_labels(labels_path)
        self.top_k = top_k

    def probabilities(self, bgr: np.ndarray) -> np.ndarray:
        """Probability for each of the 1000 labels."""
        logits = self.session.run(None, {self._input: preprocess(enhance_low_light(bgr))[None]})[0][0]
        return softmax(logits)

    def probabilities_tta(self, bgr: np.ndarray) -> np.ndarray:
        """Average over the image and its mirror image: a cheap way to steady the guess."""
        import cv2

        return (self.probabilities(bgr) + self.probabilities(cv2.flip(bgr, 1))) / 2

    def top(self, probs: np.ndarray) -> list[Prediction]:
        order = np.argsort(-probs)[: self.top_k]
        return [Prediction(self.labels[i], float(probs[i])) for i in order]

    def classify(self, bgr: np.ndarray) -> list[Prediction]:
        return self.top(self.probabilities(bgr))
