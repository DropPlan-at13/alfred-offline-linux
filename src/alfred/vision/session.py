"""A live vision session: camera on, preview, and identification when the view changes.

Runs on its own thread and reports through callbacks, so it works with or without the window.
Identification happens when you ask for it, and automatically when the object in view changes.
Lookups are cached per label, so the same object is not searched twice."""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from alfred.vision.camera import Camera, too_dark
from alfred.vision.identify import identify_frame
from alfred.vision.lookup import lookup as wiki_lookup


class VisionSession:
    def __init__(self, classifier, *, camera_factory: Callable[[], Camera], min_confidence: float,
                 online: bool, lang: str = "en", timeout: float = 6.0,
                 settle_seconds: float = 1.5, auto_interval_s: float = 2.0,
                 preview_interval_s: float = 0.2, idle_off_s: float = 300.0,
                 on_sighting: Callable[[object, bool], None] = lambda s, dark: None,
                 on_preview: Callable[[np.ndarray], None] = lambda frame: None,
                 on_camera: Callable[[bool, str], None] = lambda on, text: None,
                 lookup_fn=wiki_lookup) -> None:
        self.classifier = classifier
        self.camera_factory = camera_factory
        self.min_confidence = min_confidence
        self.online = online
        self.lang, self.timeout = lang, timeout
        self.settle_seconds = settle_seconds
        self.auto_interval_s = auto_interval_s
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
        self._last_activity = 0.0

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
            self._last_activity = time.monotonic()
            self._thread = threading.Thread(target=self._run, name="alfred-vision", daemon=True)
            self._thread.start()
        self.on_camera(True, "Camera on")

    def stop(self, reason: str = "Camera off") -> None:
        """Turn the camera off, release the device, and wait for the thread to finish."""
        with self._lock:
            thread = self._thread
            if thread is None:
                return
            self._stop.set()
        if thread is not threading.current_thread():
            thread.join(timeout=5)
        with self._lock:
            if self._camera is not None:
                self._camera.close()
            self._camera = None
            self._thread = None
        self.on_camera(False, reason)

    def identify_now(self) -> None:
        """Identify the current view. Turns the camera on first if needed."""
        if not self.running:
            self.start()
        self._force.set()

    def _run(self) -> None:
        cam = self._camera
        last_preview = 0.0
        last_auto = 0.0
        last_label: str | None = None
        settled = False
        while not self._stop.is_set():
            if not settled:
                if time.monotonic() - cam.opened_at < self.settle_seconds:
                    time.sleep(0.05)
                    continue
                settled = True
            frame, _ = cam.latest()
            if frame is None:
                time.sleep(0.02)
                continue
            now = time.monotonic()
            if now - last_preview >= self.preview_interval_s:
                last_preview = now
                self.on_preview(frame)
            forced = self._force.is_set()
            if forced or now - last_auto >= self.auto_interval_s:
                self._force.clear()
                last_auto = now
                sighting = self._identify(frame)
                key = sighting.best.label if sighting.confident else None
                if forced or key != last_label:
                    last_label = key
                    self._last_activity = now
                    self.on_sighting(sighting, too_dark(frame) if forced else False)
            if self.idle_off_s and now - self._last_activity > self.idle_off_s:
                self._stop.set()
                self._finish_idle()
                return
            time.sleep(0.02)

    def _identify(self, frame):
        def cached_lookup(label, lang="en", timeout=6.0):
            if label not in self._cache:
                self._cache[label] = self.lookup_fn(label, lang=lang, timeout=timeout)
            return self._cache[label]
        return identify_frame(frame, self.classifier, min_confidence=self.min_confidence,
                              online=self.online, lang=self.lang, timeout=self.timeout,
                              lookup_fn=cached_lookup)

    def _finish_idle(self) -> None:
        # Called from the session thread: release the camera here, then report.
        with self._lock:
            if self._camera is not None:
                self._camera.close()
            self._camera = None
            self._thread = None
        self.on_camera(False, "Camera turned off after a few minutes without use")
