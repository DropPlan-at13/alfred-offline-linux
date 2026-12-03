"""Local keyword spotting with Vosk grammars: the wake phrase and the stop phrase.

Two separate recognisers, because one shared recogniser is a bug: the wake phrase "hello alfred"
starts with "hello", which is not the stop phrase, but a shared recogniser that reset on any hit
could still lose a stop phrase spoken while a wake match was in progress. Now the stop recogniser always runs and is only reset by a stop, and the
wake recogniser runs only while ALFRED is idle.
"""
from __future__ import annotations

import json
from pathlib import Path

from vosk import KaldiRecognizer, Model, SetLogLevel

from alfred.audio.capture import SAMPLE_RATE

WAKE = "wake"
STOP = "stop"


class KeywordSpotter:
    def __init__(self, model_dir: Path, wake_phrase: str, stop_phrase: str) -> None:
        SetLogLevel(-1)
        self._model = Model(str(model_dir))
        self._wake = wake_phrase.lower().strip()
        self._stop = stop_phrase.lower().strip()
        self._wake_grammar = json.dumps([self._wake, "[unk]"])
        self._stop_grammar = json.dumps([self._stop, "[unk]"])
        self._wake_rec = self._new(self._wake_grammar)
        self._stop_rec = self._new(self._stop_grammar)

    def _new(self, grammar: str) -> KaldiRecognizer:
        return KaldiRecognizer(self._model, SAMPLE_RATE, grammar)

    def reset(self) -> None:
        self._wake_rec = self._new(self._wake_grammar)
        self._stop_rec = self._new(self._stop_grammar)

    def feed(self, frame: bytes, want_wake: bool = True) -> str | None:
        """Feed one frame to the stop recogniser (always) and the wake recogniser (if want_wake).

        Returns STOP or WAKE the moment a phrase is recognised. STOP takes priority.
        """
        if self._text_hit(self._stop_rec, frame, self._stop, allow_partial=False):
            self._stop_rec = self._new(self._stop_grammar)
            self._wake_rec = self._new(self._wake_grammar)
            return STOP
        if want_wake and self._text_hit(self._wake_rec, frame, self._wake, allow_partial=True):
            self._wake_rec = self._new(self._wake_grammar)
            return WAKE
        return None

    @staticmethod
    def _text_hit(rec: KaldiRecognizer, frame: bytes, phrase: str, allow_partial: bool) -> bool:
        """True when the phrase is the end of what was recognised.

        The grammar's catch-all shows up as "[unk]" before the phrase after longer speech
        (e.g. "[unk] alfred stop"), so those tokens are ignored before matching.
        """
        # The stop phrase counts only as a final result: a partial "alfred stop" can appear when
        # someone merely says "Alfred", which would stop ALFRED mid-sentence. The wake phrase is two
        # words, so an exact partial match is also accepted, for a quicker response.
        if rec.AcceptWaveform(frame):
            text = json.loads(rec.Result()).get("text", "")
        elif allow_partial:
            text = json.loads(rec.PartialResult()).get("partial", "")
        else:
            return False
        words = [w for w in text.lower().split() if not w.startswith("[")]
        cleaned = " ".join(words)
        return cleaned == phrase or cleaned.endswith(" " + phrase)
