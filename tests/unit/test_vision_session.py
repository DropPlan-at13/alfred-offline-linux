import time

import numpy as np
import pytest

from alfred.vision.camera import Camera, CameraError, capture_frame
from alfred.vision.classify import Prediction
from alfred.vision.lookup import PageInfo
from alfred.vision.session import VisionSession


class FakeCamera:
    def __init__(self, frames):
        self.frames = frames          # list of (label, probability) the classifier will "see"
        self.i = 0
        self.opened_at = 0.0
        self.is_open = False
        self.closed = False

    def open(self):
        self.is_open = True
        self.opened_at = time.monotonic() - 10   # already settled
        return None

    def close(self):
        self.is_open = False
        self.closed = True

    def latest(self):
        return np.full((48, 64, 3), 120, np.uint8), time.monotonic()


class FakeClassifier:
    def __init__(self, seq):
        self.seq = list(seq)

    def classify(self, bgr):
        label, p = self.seq[0] if len(self.seq) == 1 else self.seq.pop(0)
        return [Prediction(label, p)]


def _wait(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _session(cls_seq, cam, **kw):
    events = {"sightings": [], "previews": 0, "camera": []}
    lookups = []

    def fake_lookup(label, lang="en", timeout=6.0):
        lookups.append(label)
        return [PageInfo(label.title(), "desc", f"https://en.wikipedia.org/wiki/{label}")]

    opts = dict(settle_seconds=0.0, auto_interval_s=0.05, preview_interval_s=0.02, idle_off_s=0)
    opts.update(kw)
    s = VisionSession(FakeClassifier(cls_seq), camera_factory=lambda: cam, min_confidence=0.25,
                      online=True,
                      on_sighting=lambda sg, dark: events["sightings"].append(sg.best.label if sg.confident else None),
                      on_preview=lambda f: events.__setitem__("previews", events["previews"] + 1),
                      on_camera=lambda on, text: events["camera"].append(on),
                      lookup_fn=fake_lookup, **opts)
    return s, events, lookups


def test_start_previews_and_stop_releases_camera():
    cam = FakeCamera(None)
    s, ev, _ = _session([("cat", 0.9)], cam)
    s.start()
    assert _wait(lambda: ev["previews"] > 3)
    s.stop()
    assert cam.closed and not s.running
    assert ev["camera"] == [True, False]


def test_same_object_is_reported_once_and_looked_up_once():
    cam = FakeCamera(None)
    s, ev, lookups = _session([("cat", 0.9)], cam)
    s.start()
    assert _wait(lambda: len(ev["sightings"]) >= 1)
    time.sleep(0.3)                       # many auto checks happen in this time
    s.stop()
    assert ev["sightings"] == ["cat"]
    assert lookups == ["cat"]


def test_changed_object_is_reported_again():
    cam = FakeCamera(None)
    s, ev, _ = _session([("cat", 0.9), ("dog", 0.8)], cam)
    s.start()
    assert _wait(lambda: len(ev["sightings"]) >= 2)
    s.stop()
    assert ev["sightings"][:2] == ["cat", "dog"]


def test_identify_now_is_reported_even_if_unchanged():
    cam = FakeCamera(None)
    s, ev, _ = _session([("cat", 0.9)], cam, auto_interval_s=60)
    s.start()
    assert _wait(lambda: len(ev["sightings"]) == 1)  # first automatic check (immediate)
    s.identify_now()
    assert _wait(lambda: len(ev["sightings"]) == 2)
    s.stop()


def test_idle_timeout_switches_camera_off():
    cam = FakeCamera(None)
    s, ev, _ = _session([("cat", 0.9)], cam, idle_off_s=0.2)
    s.start()
    assert _wait(lambda: ev["camera"] == [True, False], timeout=3)
    assert cam.closed and not s.running


def test_camera_failure_is_reported_not_hidden():
    class Broken(FakeCamera):
        def open(self):
            raise CameraError("Camera 0 could not be opened")
    s, ev, _ = _session([("cat", 0.9)], Broken(None))
    with pytest.raises(CameraError):
        s.start()
    assert not s.running


def test_capture_frame_waits_for_settle_time(monkeypatch):
    import cv2
    reads = {"n": 0}

    class FakeCap:
        def __init__(self, *a, **k):
            self.t0 = time.monotonic()

        def isOpened(self):
            return True

        def read(self):
            reads["n"] += 1
            time.sleep(0.03)
            return True, np.full((48, 64, 3), 110, np.uint8)

        def release(self):
            reads["released"] = True

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    t0 = time.monotonic()
    frame = capture_frame(0, settle_seconds=0.4)
    assert time.monotonic() - t0 >= 0.4 and frame.mean() > 100 and reads.get("released")
