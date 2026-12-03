import time

import numpy as np
import pytest

from alfred.vision.camera import CameraError, capture_frame
from alfred.vision.lookup import PageInfo
from alfred.vision.session import VisionSession

LABELS = ["cat", "dog", "car"]


class FakeCamera:
    def __init__(self):
        self.opened_at = 0.0
        self.is_open = False
        self.closed = False

    def open(self):
        self.is_open = True
        self.opened_at = time.monotonic() - 10   # already settled
        self.closed = False

    def close(self):
        self.is_open = False
        self.closed = True

    def latest(self):
        # a new stamp every call, so every sample counts as a fresh frame
        return np.full((48, 64, 3), 120, np.uint8), time.monotonic()


class ScriptedClassifier:
    """Returns the next probability vector in `script`, then keeps repeating the last one."""
    def __init__(self, script):
        self.script = list(script)
        self.labels = LABELS

    def probabilities(self, frame):
        vec = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return np.array(vec, dtype=np.float32)

    def top(self, probs):
        from alfred.vision.classify import Prediction
        order = np.argsort(-probs)[:3]
        return [Prediction(LABELS[i], float(probs[i])) for i in order]


def _wait(cond, timeout=4.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _session(script, cam=None, **kw):
    cam = cam or FakeCamera()
    events = {"sightings": [], "camera": [], "lookups": []}

    def fake_lookup(label, lang="en", timeout=6.0):
        events["lookups"].append(label)
        return [PageInfo(label.title(), "desc", f"https://en.wikipedia.org/wiki/{label}")]

    opts = dict(settle_seconds=0.0, sample_interval_s=0.01, smooth_samples=3, preview_interval_s=0.02,
                idle_off_s=0)
    opts.update(kw)
    s = VisionSession(ScriptedClassifier(script), camera_factory=lambda: cam, online=True,
                      on_sighting=lambda sg, dark: events["sightings"].append((sg.level, sg.best.label)),
                      on_camera=lambda on, text: events["camera"].append(on),
                      lookup_fn=fake_lookup, **opts)
    return s, cam, events


CLEAR_CAT = [0.9, 0.05, 0.05]
CLEAR_DOG = [0.05, 0.9, 0.05]
NOISE = [0.06, 0.05, 0.04]     # nothing stands out: below the maybe level


def test_start_and_stop_releases_camera():
    s, cam, ev = _session([CLEAR_CAT])
    s.start()
    time.sleep(0.1)
    s.stop()
    assert cam.closed and not s.running
    assert ev["camera"] == [True, False]


def test_sustained_object_is_reported_once_and_looked_up_once():
    s, cam, ev = _session([CLEAR_CAT])
    s.start()
    assert _wait(lambda: len(ev["sightings"]) >= 1)
    time.sleep(0.2)
    s.stop()
    assert ev["sightings"] == [("confident", "cat")]
    assert ev["lookups"] == ["cat"]


def test_single_noisy_frame_does_not_change_the_answer():
    # cat, cat, cat, then one frame of a dog among cats: the average stays with the cat
    s, cam, ev = _session([CLEAR_CAT, CLEAR_CAT, CLEAR_CAT, CLEAR_DOG, CLEAR_CAT, CLEAR_CAT, CLEAR_CAT])
    s.start()
    assert _wait(lambda: len(ev["sightings"]) >= 1)
    time.sleep(0.2)
    s.stop()
    assert ev["sightings"] == [("confident", "cat")]


def test_pure_noise_is_unknown_and_never_looked_up():
    s, cam, ev = _session([NOISE])
    s.start()
    assert _wait(lambda: len(ev["sightings"]) >= 1)
    s.stop()
    assert ev["sightings"][0][0] == "unknown"
    assert ev["lookups"] == []


def test_weak_but_plausible_guess_is_maybe_not_looked_up():
    lowmargin = [0.38, 0.36, 0.26]     # >= 0.35 but margin only 0.02 -> maybe
    s, cam, ev = _session([lowmargin])
    s.start()
    assert _wait(lambda: len(ev["sightings"]) >= 1)
    s.stop()
    assert ev["sightings"][0] == ("maybe", "cat")
    assert ev["lookups"] == []


def test_changed_object_is_reported_again():
    s, cam, ev = _session([CLEAR_CAT] * 6 + [CLEAR_DOG] * 30)
    s.start()
    assert _wait(lambda: len(ev["sightings"]) >= 2, timeout=6)
    s.stop()
    assert [x[1] for x in ev["sightings"][:2]] == ["cat", "dog"]


def test_identify_now_reports_even_when_unchanged():
    s, cam, ev = _session([CLEAR_CAT])
    s.start()
    assert _wait(lambda: len(ev["sightings"]) == 1)
    s.identify_now()
    assert _wait(lambda: len(ev["sightings"]) == 2)
    s.stop()


def test_idle_timeout_switches_camera_off():
    s, cam, ev = _session([CLEAR_CAT], idle_off_s=0.3)
    s.start()
    assert _wait(lambda: ev["camera"] == [True, False], timeout=4)
    assert cam.closed and not s.running


def test_camera_failure_is_raised_not_hidden():
    class Broken(FakeCamera):
        def open(self):
            raise CameraError("Camera 0 could not be opened")
    s, cam, ev = _session([CLEAR_CAT], cam=Broken())
    with pytest.raises(CameraError):
        s.start()
    assert not s.running


def test_capture_frame_waits_for_settle_time(monkeypatch):
    import cv2
    reads = {}

    class FakeCap:
        def __init__(self, *a, **k):
            pass

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.03)
            return True, np.full((48, 64, 3), 110, np.uint8)

        def release(self):
            reads["released"] = True

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    t0 = time.monotonic()
    frame = capture_frame(0, settle_seconds=0.4)
    assert time.monotonic() - t0 >= 0.4 and frame.mean() > 100 and reads.get("released")
