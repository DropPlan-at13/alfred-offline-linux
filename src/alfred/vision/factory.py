"""Build the configured recogniser: CLIP (open vocabulary, default) or the ImageNet model."""
from __future__ import annotations


def make_classifier(settings):
    s, v = settings, settings.vision
    if v.backend == "clip":
        from alfred.vision.clip import ClipClassifier, load_vocabulary
        clip_dir = s.resolve(v.clip_dir)
        labels = load_vocabulary(s.resolve(v.labels_path), s.resolve(v.label_extra))
        return ClipClassifier(clip_dir / "vision_model_quantized.onnx",
                              clip_dir / "text_model_quantized.onnx",
                              clip_dir / "tokenizer.json", labels,
                              cache_dir=s.resolve("data/cache/vision"), top_k=v.top_k)
    if v.backend == "imagenet":
        from alfred.vision.classify import Classifier
        return Classifier(s.resolve(v.model_path), s.resolve(v.labels_path), top_k=v.top_k)
    raise ValueError(f"vision.backend must be 'clip' or 'imagenet', not {v.backend!r}")
