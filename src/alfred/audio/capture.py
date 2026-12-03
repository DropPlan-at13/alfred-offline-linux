"""Microphone capture: a PortAudio input stream feeding an asyncio queue.

Audio is 16 kHz, mono, int16, in 30 ms frames (960 bytes). The callback runs on the audio
thread and hands frames to the event loop with call_soon_threadsafe. If the consumer falls
behind, the oldest frames are dropped so latency cannot grow without bound.
"""
from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

import sounddevice as sd

log = logging.getLogger("alfred.audio.capture")

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480
FRAME_BYTES = FRAME_SAMPLES * 2                 # int16


class MicCapture:
    def __init__(self, device: int | str | None = None, queue_size: int = 100) -> None:
        self.device = device
        self.queue_size = queue_size
        self._q: asyncio.Queue[bytes] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream: sd.RawInputStream | None = None
        self.dropped = 0

    async def __aenter__(self) -> "MicCapture":
        self._loop = asyncio.get_running_loop()
        self._q = asyncio.Queue(maxsize=self.queue_size)
        self._stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16",
            blocksize=FRAME_SAMPLES, device=self.device, callback=self._callback,
        )
        self._stream.start()
        log.info("microphone started (device=%s)", self.device)
        return self

    async def __aexit__(self, *exc) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        log.info("microphone stopped (dropped frames=%d)", self.dropped)

    def _callback(self, indata, frames, time_info, status) -> None:  # audio thread
        if status:
            log.debug("input status: %s", status)
        self._loop.call_soon_threadsafe(self._put, bytes(indata))

    def _put(self, frame: bytes) -> None:  # event loop thread
        if self._q.full():
            self._q.get_nowait()
            self.dropped += 1
        self._q.put_nowait(frame)

    async def frames(self) -> AsyncIterator[bytes]:
        while True:
            yield await self._q.get()
