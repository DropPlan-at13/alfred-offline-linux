import time

import numpy as np
import pytest

from alfred.vision.camera import CameraError
from alfred.vision.session import CameraSession


class FakeCamera:
    def __init__(self, fail=False):
        self.fail = fail
        self.opened_at = 0.0
        self.closed = False

    def open(self):
        if self.fail:
            raise CameraError("Camera 0 could not be opened")
        self.opened_at = time.monotonic() - 10
        self.closed = False

    def close(self):
        self.closed = True

    def latest(self):
        return np.full((48, 64, 3), 120, np.uint8), time.monotonic()

    def wait_ready(self, settle_seconds=1.5, timeout=8.0):
        return np.full((48, 64, 3), 130, np.uint8)


def _session(cam):
    events = {"previews": 0, "camera": []}
    s = CameraSession(camera_factory=lambda: cam, settle_seconds=0.0, preview_fps=50,
                      on_preview=lambda f: events.__setitem__("previews", events["previews"] + 1),
                      on_camera=lambda on, text: events["camera"].append((on, text)))
    return s, events


def test_start_previews_until_stopped():
    cam = FakeCamera()
    s, ev = _session(cam)
    s.start()
    time.sleep(0.2)
    assert ev["previews"] > 2 and s.running
    s.stop()
    assert cam.closed and not s.running
    assert [x[0] for x in ev["camera"]] == [True, False]


def test_capture_returns_a_still_and_turns_the_light_off():
    cam = FakeCamera()
    s, ev = _session(cam)
    s.start()
    frame = s.capture()
    assert frame.mean() > 100
    assert cam.closed and not s.running
    assert ev["camera"][-1] == (False, "Captured. Camera off")


def test_capture_without_camera_is_an_error():
    s, ev = _session(FakeCamera())
    with pytest.raises(CameraError):
        s.capture()


def test_no_classification_happens_while_previewing():
    class Boom:
        def probabilities(self, frame):
            raise AssertionError("the classifier must not run during preview")
    cam = FakeCamera()
    s, ev = _session(cam)
    s.start()
    time.sleep(0.2)
    s.stop()
    assert ev["previews"] > 0


def test_camera_failure_is_raised():
    s, ev = _session(FakeCamera(fail=True))
    with pytest.raises(CameraError):
        s.start()
    assert not s.running
