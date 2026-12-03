"""Speech output queue: sentences are synthesised and played in order, and can be interrupted.

Synthesis of sentence N+1 can overlap with playback of sentence N only in the sense that the
queue is filled ahead of time; playback itself is one sentence at a time so audio never overlaps.
"""
from __future__ import annotations

import asyncio
import logging
import re

import sounddevice as sd

from alfred.tts.piper import PiperSynth
from alfred.tts.pronounce import PronunciationDictionary

log = logging.getLogger("alfred.tts.speech_output")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(buffer: str, min_chars: int = 25) -> tuple[list[str], str]:
    """Split complete sentences off the front of `buffer`. Returns (sentences, remainder)."""
    sentences: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(buffer):
        chunk = buffer[start:m.start()].strip()
        if len(chunk) >= min_chars or (chunk and m.group().startswith("\n")):
            sentences.append(chunk)
            start = m.end()
    return sentences, buffer[start:]


class SpeechOutput:
    def __init__(self, tts: PiperSynth, pron: PronunciationDictionary,
                 device: int | str | None = None, on_sentence_start=None) -> None:
        self.tts = tts
        self.on_sentence_start = on_sentence_start
        self.pron = pron
        self.device = device
        self._q: asyncio.Queue[str | None] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._generation = 0  # bumped on clear() so queued work from before is discarded

    def start(self) -> None:
        self._worker = asyncio.create_task(self._run())

    async def stop_worker(self) -> None:
        if self._worker:
            await self._q.put(None)
            await self._worker
            self._worker = None

    def enqueue(self, sentence: str) -> None:
        self._q.put_nowait((self._generation, sentence))

    async def wait_idle(self) -> None:
        await self._q.join()

    async def clear(self) -> None:
        """Drop everything queued and stop the sentence currently playing."""
        self._generation += 1
        while not self._q.empty():
            try:
                self._q.get_nowait()
                self._q.task_done()
            except asyncio.QueueEmpty:
                break
        await asyncio.to_thread(sd.stop)

    async def _run(self) -> None:
        while True:
            item = await self._q.get()
            try:
                if item is None:
                    return
                gen, sentence = item
                if gen != self._generation:
                    continue
                spoken = self.pron.apply(sentence)
                audio = await asyncio.to_thread(self.tts.synth, spoken)
                if gen != self._generation:
                    continue
                if self.on_sentence_start:
                    self.on_sentence_start(sentence)
                await asyncio.to_thread(self._play, audio)
            except Exception:  # keep the worker alive; one bad sentence must not kill speech
                log.exception("speech playback failed")
            finally:
                self._q.task_done()

    def _play(self, audio) -> None:
        sd.play(audio, self.tts.sample_rate, device=self.device)
        sd.wait()
