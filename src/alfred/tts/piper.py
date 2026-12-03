"""Offline text-to-speech with Piper, with a disk cache keyed by (voice, speed, text)."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("alfred.tts.piper")


class PiperSynth:
    def __init__(self, model_path: Path, config_path: Path | None = None,
                 cache_dir: Path | None = None, speed: float = 1.0) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path) if config_path else Path(f"{self.model_path}.json")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.speed = speed
        self._voice = None
        self.sample_rate = 22050

    def load(self) -> None:
        if self._voice is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"piper voice not found: {self.model_path}")
        from piper import PiperVoice

        self._voice = PiperVoice.load(str(self.model_path), str(self.config_path))
        self.sample_rate = self._voice.config.sample_rate
        log.info("piper voice loaded: %s (sr=%d)", self.model_path.name, self.sample_rate)

    def _cache_path(self, text: str) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha256(f"{self.model_path.name}|{self.speed}|{text}".encode()).hexdigest()
        return self.cache_dir / f"{key}.npy"

    def synth(self, text: str) -> np.ndarray:
        """Return int16 mono samples at self.sample_rate."""
        cache = self._cache_path(text)
        if cache is not None and cache.is_file():
            return np.load(cache)
        if self._voice is None:
            self.load()
        from piper import SynthesisConfig

        syn = SynthesisConfig(length_scale=1.0 / self.speed) if self.speed != 1.0 else None
        chunks = [np.frombuffer(c.audio_int16_bytes, dtype=np.int16)
                  for c in self._voice.synthesize(text, syn_config=syn)]
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, audio)
        return audio
