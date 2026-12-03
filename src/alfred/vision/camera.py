"""Webcam access. A Camera stays open for as long as it is needed, and a background thread keeps
the newest frame ready. Opening the camera for every picture made the light blink and gave
auto-exposure no time to settle, so the first frames were dark."""
from __future__ import annotations

import threading
import time

import numpy as np

DARK_THRESHOLD = 25.0   # mean pixel value (0-255) below which the frame is probably too dark


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0) -> None:
        self.index = index
        self._cap = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_time = 0.0
        self.opened_at = 0.0

    @property
    def is_open(self) -> bool:
        return self._cap is not None

    def open(self) -> None:
        import cv2

        if self._cap is not None:
            return
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise CameraError(f"Camera {self.index} could not be opened (/dev/video{self.index}).")
        self._cap = cap
        self.opened_at = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._read_loop, name="alfred-camera", daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
                    self._frame_time = time.monotonic()
            else:
                time.sleep(0.02)

    def latest(self) -> tuple[np.ndarray | None, float]:
        """A copy of the newest frame and the time it arrived (monotonic seconds)."""
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._frame_time

    def wait_ready(self, settle_seconds: float = 1.5, timeout: float = 8.0) -> np.ndarray:
        """Wait until the camera has run for settle_seconds (auto-exposure), then return a frame."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame, _ = self.latest()
            if frame is not None and time.monotonic() - self.opened_at >= settle_seconds:
                return frame
            time.sleep(0.05)
        raise CameraError("The camera opened but returned no image.")

    def close(self) -> None:
        if self._cap is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._cap.release()
        self._cap = None
        self._thread = None
        with self._lock:
            self._frame = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def capture_frame(index: int = 0, settle_seconds: float = 1.5) -> np.ndarray:
    """One settled frame from the camera. The camera is closed again afterwards."""
    with Camera(index) as cam:
        return cam.wait_ready(settle_seconds=settle_seconds)


def too_dark(frame: np.ndarray) -> bool:
    return float(frame.mean()) < DARK_THRESHOLD
