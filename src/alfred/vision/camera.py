"""Webcam capture: one still frame, then the camera is released so its light goes off."""
from __future__ import annotations

import numpy as np

DARK_THRESHOLD = 25.0   # mean pixel value (0-255) below which the frame is probably too dark


class CameraError(RuntimeError):
    pass


def capture_frame(index: int = 0, warmup: int = 8) -> np.ndarray:
    """Return one BGR frame. The first frames are discarded so auto-exposure can settle."""
    import cv2

    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise CameraError(f"Camera {index} could not be opened (/dev/video{index}).")
        frame = None
        for _ in range(warmup):
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            raise CameraError("The camera opened but returned no image.")
        return frame
    finally:
        cap.release()


def too_dark(frame: np.ndarray) -> bool:
    return float(frame.mean()) < DARK_THRESHOLD
