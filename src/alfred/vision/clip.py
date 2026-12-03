"""Open-vocabulary recognition with CLIP (ONNX, CPU).

Unlike the ImageNet model, CLIP scores an image against any list of text labels. The labels are
the 1000 ImageNet names plus config/vision_labels_extra.txt (stationery, electronics, tools,
household items...). Text embeddings are computed once and cached on disk."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
TEMPLATES = ["a photo of a {}.", "a close-up photo of a {}."]
PAD_ID = 49407   # <|endoftext|>: CLIP pools at the end-of-text token


def load_vocabulary(*paths: Path) -> list[str]:
    seen, out = set(), []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            label = line.strip()
            if label and label.lower() not in seen:
                seen.add(label.lower())
                out.append(label)
    return out


def preprocess(bgr: np.ndarray) -> np.ndarray:
    import cv2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = 224 / min(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    rgb = cv2.resize(rgb, (max(224, round(w * scale)), max(224, round(h * scale))), interpolation=interp)
    h, w = rgb.shape[:2]
    top, left = (h - 224) // 2, (w - 224) // 2
    crop = rgb[top:top + 224, left:left + 224].astype(np.float32) / 255.0
    return ((crop - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


class ClipClassifier:
    def __init__(self, vision_model: Path, text_model: Path, tokenizer: Path, labels: list[str],
                 cache_dir: Path, top_k: int = 3, logit_scale: float = 100.0) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        providers = ["CPUExecutionProvider"]
        self.vision = ort.InferenceSession(str(vision_model), providers=providers)
        self.text = ort.InferenceSession(str(text_model), providers=providers)
        self._vision_in = self.vision.get_inputs()[0].name
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=77)
        self.tokenizer.enable_padding(length=77, pad_id=PAD_ID, pad_token="<|endoftext|>")
        self.labels = labels
        self.top_k = top_k
        self.logit_scale = logit_scale
        self.text_embeddings = self._load_or_encode_labels(cache_dir)

    def _load_or_encode_labels(self, cache_dir: Path) -> np.ndarray:
        key = hashlib.sha256(("\n".join(self.labels) + "|" + "|".join(TEMPLATES)).encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"clip_text_{key}.npy"
        if cache.exists():
            return np.load(cache)
        emb = self._encode_labels()
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
        return emb

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 64):
            encs = self.tokenizer.encode_batch(texts[i:i + 64])
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            out.append(self.text.run(None, {self.text.get_inputs()[0].name: ids})[0])
        emb = np.concatenate(out)
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)

    def _encode_labels(self) -> np.ndarray:
        """One normalised embedding per label: the average over the prompt templates."""
        per_template = [self._encode_texts([t.format(label) for label in self.labels]) for t in TEMPLATES]
        mean = np.mean(per_template, axis=0)
        return mean / np.linalg.norm(mean, axis=1, keepdims=True)

    def probabilities(self, bgr: np.ndarray) -> np.ndarray:
        emb = self.vision.run(None, {self._vision_in: preprocess(bgr)[None]})[0][0]
        emb = emb / np.linalg.norm(emb)
        logits = self.logit_scale * (self.text_embeddings @ emb)
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def probabilities_tta(self, bgr: np.ndarray) -> np.ndarray:
        import cv2

        return (self.probabilities(bgr) + self.probabilities(cv2.flip(bgr, 1))) / 2

    def top(self, probs: np.ndarray):
        from alfred.vision.classify import Prediction

        order = np.argsort(-probs)[: self.top_k]
        return [Prediction(self.labels[i], float(probs[i])) for i in order]

    def classify(self, bgr: np.ndarray):
        return self.top(self.probabilities(bgr))
