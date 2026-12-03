import numpy as np

from alfred.vision.identify import MIN_BOX, crop_region, identify_still
from alfred.vision.intent import is_vision_question
from alfred.vision.answer import spoken_answer
from alfred.vision.classify import Prediction
from alfred.vision.lookup import PageInfo
from alfred.vision.identify import Sighting


def test_box_is_cropped_and_padded_to_square():
    img = np.zeros((480, 640, 3), np.uint8)
    img[100:200, 300:500] = 255
    crop = crop_region(img, (300, 100, 200, 100))   # 200 wide, 100 tall
    assert crop.shape == (200, 200, 3)
    assert crop[75, 100].tolist() == [255, 255, 255]    # the object sits in the middle of the padded square
    assert crop[0, 0].tolist() == [114, 114, 114]        # padding


def test_tiny_or_missing_box_uses_the_whole_picture():
    img = np.zeros((480, 640, 3), np.uint8)
    assert crop_region(img, None).shape == (640, 640, 3)
    assert crop_region(img, (10, 10, MIN_BOX - 5, MIN_BOX - 5)).shape == (640, 640, 3)


def test_box_outside_picture_is_clamped():
    img = np.zeros((100, 100, 3), np.uint8)
    crop = crop_region(img, (80, 80, 50, 50))
    assert crop.shape[0] == crop.shape[1] and crop.shape[0] >= 20


class FakeClassifier:
    def __init__(self, top):
        self.top_pred = top

    def probabilities_tta(self, bgr):
        return None

    def top(self, probs):
        return self.top_pred


def test_identify_still_uses_the_box_only_once_and_no_network_when_offline():
    calls = []
    clf = FakeClassifier([Prediction("cellular telephone", 0.8), Prediction("iPod", 0.05)])
    img = np.zeros((480, 640, 3), np.uint8)
    s = identify_still(img, clf, (100, 100, 200, 200), online=False,
                       lookup_fn=lambda *a, **k: calls.append(a) or [])
    assert s.level == "confident" and calls == [] and s.searched is None


def test_question_detection_is_narrow():
    yes = ["What am I showing?", "can you guess what I'm holding",
           "Can you guess what is in the image?", "what is this", "Identify what it is",
           "What's in front of the camera?", "What is this thing?"]
    no = ["What is the integral term in a PID controller?", "what is this paper about",
          "Explain this circuit", "what is the capital of France", "search my library for PID"]
    assert all(is_vision_question(q) for q in yes)
    assert not any(is_vision_question(q) for q in no)


def test_spoken_answers_by_level():
    p = PageInfo("Syringe", "A syringe is a simple pump. It has a plunger.", "https://en.wikipedia.org/wiki/Syringe")
    conf = Sighting([Prediction("syringe", 0.7)], "confident", pages=[p])
    maybe = Sighting([Prediction("syringe", 0.2)], "maybe")
    unk = Sighting([Prediction("x", 0.01)], "unknown")
    assert spoken_answer(conf).startswith("I think it's a syringe, 70% sure. A syringe is a simple pump.")
    assert "probably a syringe" in spoken_answer(maybe) and "not sure" in spoken_answer(maybe)
    assert "can't tell" in spoken_answer(unk)
    assert "http" not in spoken_answer(conf)   # links are never read aloud
