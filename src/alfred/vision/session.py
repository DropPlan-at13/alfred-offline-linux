"""Camera session for the window: a live preview, then a single still when you ask for one.

Nothing is classified while the camera runs. Classification happens only when you identify a
captured still (see bridge / identify.py). That keeps the CPU free on a low-end laptop, and the
camera light goes off as soon as the still is taken."""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from alfred.vision.camera import Camera, CameraError


class CameraSession:
    def __init__(self, *, camera_factory: Callable[[], Camera], settle_seconds: float = 1.5,
                 preview_fps: float = 5.0,
                 on_preview: Callable[[np.ndarray], None] = lambda frame: None,
                 on_camera: Callable[[bool, str], None] = lambda on, text: None) -> None:
        self.camera_factory = camera_factory
        self.settle_seconds = settle_seconds
        self.preview_interval = 1.0 / max(preview_fps, 0.5)
        self.on_preview, self.on_camera = on_preview, on_camera
        self._lock = threading.Lock()
        self._camera: Camera | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def running(self) -> bool:
        return self._camera is not None

    def start(self) -> None:
        """Turn the camera on (light on). Raises CameraError if the device cannot be opened."""
        with self._lock:
            if self._camera is not None:
                return
            cam = self.camera_factory()
            cam.open()
            self._camera = cam
            self._stop.clear()
            self._thread = threading.Thread(target=self._preview_loop, args=(cam,),
                                            name="alfred-preview", daemon=True)
            self._thread.start()
        self.on_camera(True, "Camera on")

    def _preview_loop(self, cam: Camera) -> None:
        last = 0.0
        while not self._stop.is_set():
            frame, _ = cam.latest()
            now = time.monotonic()
            if frame is not None and now - last >= self.preview_interval:
                last = now
                self.on_preview(frame)
            time.sleep(0.02)

    def capture(self) -> np.ndarray:
        """Take one settled still, then turn the camera off. Raises CameraError if no camera is on."""
        with self._lock:
            cam = self._camera
        if cam is None:
            raise CameraError("The camera is not on.")
        frame = cam.wait_ready(settle_seconds=self.settle_seconds)
        self.stop("Captured. Camera off")
        return frame

    def stop(self, reason: str = "Camera off") -> None:
        with self._lock:
            cam, thread = self._camera, self._thread
            if cam is None:
                return
            self._stop.set()
            self._camera = None
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3)
        cam.close()
        self.on_camera(False, reason)
