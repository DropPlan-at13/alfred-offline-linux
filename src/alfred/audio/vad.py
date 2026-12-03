"""Voice activity detection: turns a stream of 30 ms frames into utterances (webrtcvad).

The segmenter keeps a short pre-roll so the first syllable is not clipped, starts an
utterance on speech, and ends it after `silence_ms` of silence or at `max_utterance_s`.
Utterances with too little speech are discarded as noise.
"""
from __future__ import annotations

from collections import deque

import webrtcvad

from alfred.audio.capture import FRAME_MS


class UtteranceSegmenter:
    def __init__(self, aggressiveness: int = 2, silence_ms: int = 700,
                 max_utterance_s: float = 15.0, preroll_ms: int = 300,
                 min_speech_ms: int = 300) -> None:
        if not 0 <= aggressiveness <= 3:
            raise ValueError("aggressiveness must be 0..3")
        self._vad = webrtcvad.Vad(aggressiveness)
        self._silence_limit = max(1, silence_ms // FRAME_MS)
        self._max_frames = int(max_utterance_s * 1000 / FRAME_MS)
        self._min_speech = max(1, min_speech_ms // FRAME_MS)
        self._preroll: deque[bytes] = deque(maxlen=max(1, preroll_ms // FRAME_MS))
        self.reset()

    def reset(self) -> None:
        self._frames: list[bytes] = []
        self._in_speech = False
        self._silence = 0
        self._speech_frames = 0
        self._preroll.clear()

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def feed(self, frame: bytes) -> bytes | None:
        """Consume one frame. Returns a complete utterance (int16 PCM) when one ends."""
        is_speech = self._vad.is_speech(frame, 16000)
        if not self._in_speech:
            self._preroll.append(frame)
            if is_speech:
                self._in_speech = True
                self._frames = list(self._preroll)
                self._speech_frames = 1
                self._silence = 0
            return None

        self._frames.append(frame)
        if is_speech:
            self._speech_frames += 1
            self._silence = 0
        else:
            self._silence += 1

        ended = self._silence >= self._silence_limit or len(self._frames) >= self._max_frames
        if not ended:
            return None
        utterance = b"".join(self._frames)
        enough = self._speech_frames >= self._min_speech
        self.reset()
        return utterance if enough else None
