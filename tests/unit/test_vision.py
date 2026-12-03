import numpy as np
import pytest

from alfred.vision import identify as ident
from alfred.vision import lookup as lk
from alfred.vision.classify import Prediction, load_labels, preprocess, softmax


def test_softmax_sums_to_one_and_keeps_order():
    p = softmax(np.array([1.0, 3.0, 0.5]))
    assert abs(p.sum() - 1) < 1e-6 and p.argmax() == 1


def test_preprocess_shape_and_range():
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    x = preprocess(img)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    expected = [(128 / 255 - m) / sd for m, sd in zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    assert np.allclose(x.mean(axis=(1, 2)), expected, atol=1e-3)   # ImageNet mean/std applied per channel


def test_labels_must_be_1000(tmp_path):
    f = tmp_path / "labels.txt"
    f.write_text("a\nb\nc\n")
    with pytest.raises(ValueError):
        load_labels(f)


class FakeClassifier:
    def __init__(self, probs):
        self.probs = probs

    def classify(self, bgr):
        return [Prediction(name, p) for name, p in self.probs]


def _no_network(monkeypatch, calls):
    def fake(query, **kw):
        calls.append(query)
        return [lk.PageInfo("Golden retriever", "A breed of dog.", "https://en.wikipedia.org/wiki/Golden_retriever")]
    monkeypatch.setattr(ident, "lookup", fake)


def test_confident_label_is_the_only_thing_sent(monkeypatch):
    calls = []
    _no_network(monkeypatch, calls)
    clf = FakeClassifier([("golden retriever", 0.8), ("labrador", 0.1)])
    img = np.zeros((224, 224, 3), np.uint8)
    s = ident.identify_frame(img, clf, min_confidence=0.25, online=True)
    assert calls == ["golden retriever"]
    assert s.searched == "golden retriever" and s.pages


def test_unsure_sends_nothing(monkeypatch):
    calls = []
    _no_network(monkeypatch, calls)
    clf = FakeClassifier([("spotlight", 0.02)])
    s = ident.identify_frame(np.zeros((224, 224, 3), np.uint8), clf, min_confidence=0.25, online=True)
    assert calls == [] and not s.confident and s.level == "unknown" and s.links == []


def test_lookup_off_sends_nothing(monkeypatch):
    calls = []
    _no_network(monkeypatch, calls)
    clf = FakeClassifier([("golden retriever", 0.9)])
    s = ident.identify_frame(np.zeros((224, 224, 3), np.uint8), clf, min_confidence=0.25, online=False)
    assert calls == [] and s.searched is None and s.links


def test_offline_falls_back_to_links(monkeypatch):
    def down(query, **kw):
        raise lk.LookupError_("no route")
    monkeypatch.setattr(ident, "lookup", down)
    clf = FakeClassifier([("golden retriever", 0.9)])
    s = ident.identify_frame(np.zeros((224, 224, 3), np.uint8), clf, min_confidence=0.25, online=True)
    assert s.searched is None and s.pages == [] and "offline" in s.note.lower() and s.links


def test_lookup_parses_wikipedia_and_skips_disambiguation(monkeypatch):
    responses = {
        "action=opensearch": ["Samoyed", ["Samoyed", "Samoyed dog"], [], ["https://en.wikipedia.org/wiki/Samoyed",
                                                                          "https://en.wikipedia.org/wiki/Samoyed_dog"]],
        "/summary/Samoyed": {"type": "disambiguation", "extract": "x"},
        "/summary/Samoyed_dog": {"type": "standard", "extract": "A dog breed. It has a white coat.",
                                 "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Samoyed_dog"}}},
    }

    def fake_get(url, timeout):
        for key, val in responses.items():
            if url.endswith(key) or key in url and key.startswith("action"):
                return val
        raise lk.LookupError_("unexpected " + url)
    monkeypatch.setattr(lk, "_get_json", fake_get)
    pages = lk.lookup("Samoyed")
    assert [p.title for p in pages] == ["Samoyed dog"]
    assert pages[0].url.startswith("https://") and "A dog breed." in pages[0].summary


def test_lookup_ignores_non_https_urls(monkeypatch):
    monkeypatch.setattr(lk, "_get_json", lambda url, timeout: ["x", ["Bad"], [], ["http://evil.example"]])
    assert lk.lookup("x") == []
