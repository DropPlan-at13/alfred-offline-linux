"""A live vision session: camera on, preview, and identification of what is in view.

Identification is smoothed: the last few samples are averaged before deciding, so a single noisy
frame cannot change the answer. A new name is reported only when the decision changes. Lookups are
cached per label, so the same object is not searched twice."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

import numpy as np

from alfred.vision.camera import Camera, too_dark
from alfred.vision.identify import MAYBE_CONFIDENCE, MIN_CONFIDENCE, MIN_MARGIN, sighting_from_predictions
from alfred.vision.lookup import lookup as wiki_lookup


class VisionSession:
    def __init__(self, classifier, *, camera_factory: Callable[[], Camera],
                 online: bool, lang: str = "en", timeout: float = 6.0,
                 min_confidence: float = MIN_CONFIDENCE, maybe_confidence: float = MAYBE_CONFIDENCE,
                 min_margin: float = MIN_MARGIN,
                 settle_seconds: float = 1.5, sample_interval_s: float = 0.5, smooth_samples: int = 4,
                 preview_interval_s: float = 0.2, idle_off_s: float = 300.0,
                 on_sighting: Callable[[object, bool], None] = lambda s, dark: None,
                 on_preview: Callable[[np.ndarray], None] = lambda frame: None,
                 on_camera: Callable[[bool, str], None] = lambda on, text: None,
                 lookup_fn=wiki_lookup) -> None:
        self.classifier = classifier
        self.camera_factory = camera_factory
        self.online, self.lang, self.timeout = online, lang, timeout
        self.thresholds = dict(min_confidence=min_confidence, maybe_confidence=maybe_confidence,
                               min_margin=min_margin)
        self.settle_seconds = settle_seconds
        self.sample_interval_s = sample_interval_s
        self.smooth_samples = max(1, smooth_samples)
        self.preview_interval_s = preview_interval_s
        self.idle_off_s = idle_off_s
        self.on_sighting, self.on_preview, self.on_camera = on_sighting, on_preview, on_camera
        self.lookup_fn = lookup_fn
        self._cache: dict[str, list] = {}
        self._lock = threading.Lock()
        self._camera: Camera | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._force = threading.Event()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Turn the camera on. Does nothing if it is already on."""
        with self._lock:
            if self.running:
                return
            cam = self.camera_factory()
            cam.open()                      # raises CameraError if the device is unavailable
            self._camera = cam
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="alfred-vision", daemon=True)
            self._thread.start()
        self.on_camera(True, "Camera on")

    def stop(self, reason: str = "Camera off") -> None:
        """Turn the camera off, release the device, and wait for the session thread to finish."""
        with self._lock:
            thread = self._thread
            if thread is None:
                return
            self._stop.set()
        if thread is not threading.current_thread():
            thread.join(timeout=5)
        self._release(reason)

    def _release(self, reason: str) -> None:
        with self._lock:
            if self._camera is not None:
                self._camera.close()
            self._camera = None
            self._thread = None
        self.on_camera(False, reason)

    def identify_now(self) -> None:
        """Report what is in view now (after the smoothing window fills). Turns the camera on if needed."""
        if not self.running:
            self.start()
        self._force.set()

    def _lookup(self, label, lang="en", timeout=6.0):
        if label not in self._cache:
            self._cache[label] = self.lookup_fn(label, lang=lang, timeout=timeout)
        return self._cache[label]

    def _run(self) -> None:
        cam = self._camera
        window: deque = deque(maxlen=self.smooth_samples)
        last_stamp = None
        last_sample = 0.0
        last_preview = 0.0
        last_key = None
        last_activity = time.monotonic()
        while not self._stop.is_set():
            if time.monotonic() - cam.opened_at < self.settle_seconds:
                time.sleep(0.05)
                continue
            frame, stamp = cam.latest()
            if frame is None:
                time.sleep(0.02)
                continue
            now = time.monotonic()
            if now - last_preview >= self.preview_interval_s:
                last_preview = now
                self.on_preview(frame)
            if stamp != last_stamp and now - last_sample >= self.sample_interval_s:
                last_stamp, last_sample = stamp, now
                window.append(self.classifier.probabilities(frame))
                if len(window) == self.smooth_samples:
                    preds = self.classifier.top(np.mean(window, axis=0))
                    sighting = sighting_from_predictions(
                        preds, online=self.online, lang=self.lang, timeout=self.timeout,
                        lookup_fn=self._lookup, **self.thresholds)
                    key = (sighting.level, sighting.best.label if sighting.level != "unknown" else None)
                    forced = self._force.is_set()
                    if forced or key != last_key:
                        self._force.clear()
                        last_key = key
                        last_activity = now
                        self.on_sighting(sighting, too_dark(frame) if forced else False)
            if self.idle_off_s and now - last_activity > self.idle_off_s:
                self._stop.set()
                self._release("Camera turned off after a few minutes without a new object")
                return
            time.sleep(0.02)
