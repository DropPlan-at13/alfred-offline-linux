from pathlib import Path

import pytest

from alfred.config.settings import load_settings

ROOT = Path(__file__).resolve().parents[2]
DOG = ROOT / "data" / "cache" / "test" / "dog.jpg"
settings = load_settings()
MODEL = settings.resolve(settings.vision.model_path)
LABELS = settings.resolve(settings.vision.labels_path)

pytestmark = pytest.mark.skipif(not (MODEL.exists() and LABELS.exists()),
                                reason="run scripts/download_vision_models.sh first")


def test_classifies_a_known_dog_photo():
    if not DOG.exists():
        pytest.skip("test photo missing: data/cache/test/dog.jpg")
    import cv2
    from alfred.vision.classify import Classifier
    clf = Classifier(MODEL, LABELS, top_k=3)
    preds = clf.classify(cv2.imread(str(DOG)))
    assert preds[0].label == "Samoyed" and preds[0].probability > 0.5
    assert sum(p.probability for p in preds) <= 1.0
