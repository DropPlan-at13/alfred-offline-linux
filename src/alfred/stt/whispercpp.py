"""Speech-to-text with whisper.cpp (via pywhispercpp). Runs only on utterances, never continuously."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("alfred.stt.whispercpp")


import re

_TAG = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*")
# Phrases whisper tends to hallucinate on silence or noise.
_HALLUCINATIONS = {"you", "thank you", "thanks for watching", "bye", "bye bye", "the end"}


def clean_transcript(text: str) -> str:
    """Remove non-speech tags such as [wind], (music), *sigh* and common silence hallucinations."""
    text = _TAG.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    letters = sum(ch.isalpha() for ch in text)
    if letters < 3 or text.lower().strip(" .!?") in _HALLUCINATIONS:
        return ""
    return text


class WhisperTranscriber:
    def __init__(self, model_path: Path, threads: int = 4, initial_prompt: str = "") -> None:
        self.model_path = Path(model_path)
        self.threads = threads
        self.initial_prompt = initial_prompt
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"whisper model not found: {self.model_path}")
        from pywhispercpp.model import Model

        log.info("loading whisper model %s", self.model_path.name)
        self._model = Model(str(self.model_path), n_threads=self.threads, print_progress=False,
                            print_realtime=False, print_timestamps=False, redirect_whispercpp_logs_to=None)

    def unload(self) -> None:
        self._model = None

    def transcribe(self, pcm_int16: bytes) -> str:
        """Transcribe 16 kHz mono int16 PCM. Returns stripped text ('' if nothing was said)."""
        if self._model is None:
            self.load()
        audio = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32) / 32768.0
        params = {"language": "en"}
        if self.initial_prompt:
            params["initial_prompt"] = self.initial_prompt
        segments = self._model.transcribe(audio, **params)
        return clean_transcript("".join(s.text for s in segments))
