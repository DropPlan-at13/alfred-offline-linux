"""Voice loop: wake word -> utterance -> speech-to-text -> LLM -> sentence-by-sentence speech.

States: IDLE (listening only for the wake phrase), LISTENING (capturing an utterance),
THINKING (transcribing and generating), SPEAKING (replying). The stop phrase is honoured in
every state. Heavy work (STT and LLM generation) is serialised by a lock so the two never run
at the same time on the four cores.
"""
from __future__ import annotations

import asyncio
import enum
import logging
import queue
import re
import threading
import time

from alfred.audio.capture import MicCapture
from alfred.audio.vad import UtteranceSegmenter
from alfred.audio.wakeword import STOP, WAKE, KeywordSpotter
from alfred.core.assistant import Assistant
from alfred.core.killswitch import KillSwitch
from alfred.stt.whispercpp import WhisperTranscriber
from alfred.tts.speech_output import SpeechOutput, split_sentences

log = logging.getLogger("alfred.core.voice")

_CITATION = re.compile(r"\s*\[S\d+\]")


def _spoken(text: str) -> str:
    """Citation markers are for the screen; they are removed before speech."""
    return _CITATION.sub("", text).strip()


class State(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class VoiceAssistant:
    def __init__(self, *, assistant: Assistant, stt: WhisperTranscriber, kws: KeywordSpotter,
                 speech: SpeechOutput, segmenter: UtteranceSegmenter, kill: KillSwitch,
                 listen_timeout_s: float = 8.0, mic_device=None, on_state=None,
                 on_text=None) -> None:
        self.assistant = assistant
        self.stt = stt
        self.kws = kws
        self.speech = speech
        self.segmenter = segmenter
        self.kill = kill
        self.listen_timeout_s = listen_timeout_s
        self.mic_device = mic_device
        self.on_state = on_state or (lambda state, detail="": None)
        self.on_text = on_text or (lambda kind, text: None)  # kinds: user, alfred, alfred_end, timing
        self._timing: dict[str, float] = {}
        self.speak_replies = True      # the UI can turn spoken replies off; text replies still appear
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_question = ""
        self.state = State.IDLE
        self._heavy = asyncio.Lock()
        self._turn: asyncio.Task | None = None
        self._producer: threading.Thread | None = None
        self._listen_started = 0.0

    def _set(self, state: State, detail: str = "") -> None:
        self.state = state
        log.info("state -> %s %s", state.value, detail)
        self.on_state(state, detail)

    async def run(self, mic: bool = True) -> None:
        """Run the voice loop. With mic=False only typed input is handled (see submit_text)."""
        self._loop = asyncio.get_running_loop()
        self.speech.start()
        try:
            if not mic:
                self._set(State.IDLE, "text only")
                await asyncio.Event().wait()   # runs until cancelled
                return
            async with MicCapture(self.mic_device) as capture:
                self._set(State.IDLE, "ready")
                async for frame in capture.frames():
                    await self._on_frame(frame)
        finally:
            await self.shutdown()

    def submit_text(self, text: str) -> None:
        """Thread-safe: typed input from the UI. Runs as a normal turn (no speech recognition)."""
        if self._loop is None:
            raise RuntimeError("voice loop is not running yet")
        asyncio.run_coroutine_threadsafe(self._text_turn(text), self._loop)

    def stop_now(self) -> None:
        """Thread-safe: the stop button in the UI, same as saying the stop phrase."""
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self.stop(), self._loop)

    async def _text_turn(self, text: str) -> None:
        await self._wait_for_previous_turn()
        self.kill.reset()
        self._turn = asyncio.current_task()
        self._timing = {"captured": time.monotonic(), "stt_done": time.monotonic()}
        try:
            self.on_text("user", text)
            self._set(State.SPEAKING, text)
            await self._reply(text)
        except Exception:
            log.exception("text turn failed")
            self.on_text("alfred_end", "")
        finally:
            await self.speech.wait_idle()
            self._set(State.IDLE)

    async def shutdown(self) -> None:
        """Stop everything and wait for worker threads, so the models are never freed mid-use."""
        self.kill.trigger("shutdown")
        await self.speech.clear()
        if self._turn is not None and not self._turn.done():
            self._turn.cancel()
            try:
                await self._turn
            except (asyncio.CancelledError, Exception):
                pass
        await self.speech.stop_worker()
        if self._producer is not None and self._producer.is_alive():
            await asyncio.to_thread(self._producer.join, 15)
            if self._producer.is_alive():
                log.error("LLM thread did not stop within 15 s")

    async def _on_frame(self, frame: bytes) -> None:
        hit = self.kws.feed(frame, want_wake=self.state == State.IDLE)
        if hit == STOP:
            await self.stop()
            return
        if self.state == State.IDLE and hit == WAKE:
            # run as a task so the frame loop keeps feeding the stop-phrase spotter
            self._set(State.SPEAKING, "wake word")
            self._turn = asyncio.create_task(self._acknowledge())
            return
        if self.state == State.LISTENING:
            if time.monotonic() - self._listen_started > self.listen_timeout_s and not self.segmenter.in_speech:
                self._set(State.IDLE, "no speech")
                self.segmenter.reset()
                return
            utterance = self.segmenter.feed(frame)
            if utterance is not None:
                self._timing = {"captured": time.monotonic()}
                self._set(State.THINKING, "utterance captured")
                self._turn = asyncio.create_task(self._handle_utterance(utterance))

    async def _acknowledge(self) -> None:
        # A stopped reply may still be finishing on its worker thread. Wait for it to end before
        # clearing the stop flag, otherwise the old reply would resume.
        await self._wait_for_previous_turn()
        self.kill.reset()
        self.speech.enqueue("Yes?")
        await self.speech.wait_idle()
        if self.kill.triggered:
            self._set(State.IDLE, "stopped")
            return
        self.segmenter.reset()
        self._listen_started = time.monotonic()
        self._set(State.LISTENING)

    async def stop(self) -> None:
        log.info("stop phrase recognised")
        self.kill.trigger("stop phrase")   # cleared only when the next wake word starts a turn
        await self.speech.clear()
        self._set(State.IDLE, "stopped")

    async def _wait_for_previous_turn(self, timeout: float = 15.0) -> None:
        task = self._turn
        if task is None or task is asyncio.current_task() or task.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout)
        except asyncio.TimeoutError:
            log.error("previous turn did not finish within %.0f s", timeout)
        except Exception:
            pass

    async def _handle_utterance(self, pcm: bytes) -> None:
        try:
            async with self._heavy:
                text = await asyncio.to_thread(self.stt.transcribe, pcm)
            if self.kill.triggered:  # stop was said while transcribing: the stop already set IDLE
                return
            self._timing["stt_done"] = time.monotonic()
            if not text:
                self._set(State.IDLE, "nothing heard")
                return
            log.info("heard: %s", text)
            self.on_text("user", text)
            self._set(State.SPEAKING, text)
            await self._reply(text)
        except Exception:
            log.exception("voice turn failed")
            self.speech.enqueue("Something went wrong with that request.")
        finally:
            if self.state != State.IDLE:
                await self.speech.wait_idle()
                self._set(State.IDLE)

    async def _reply(self, text: str) -> None:
        # The kill flag is cleared only when a new wake word starts a turn (see _acknowledge),
        # so a stop said during transcription still cancels this reply.
        if self.kill.triggered:
            return
        tokens: "queue.Queue" = queue.Queue()
        end = object()

        def producer() -> None:
            gen = self.assistant.respond(text)
            try:
                for piece in gen:
                    if self.kill.triggered:
                        break
                    tokens.put(piece)
            except Exception as exc:  # reported to the async side below
                tokens.put(exc)
            finally:
                gen.close()
                tokens.put(end)

        async with self._heavy:
            self._producer = threading.Thread(target=producer, name="llm-stream", daemon=True)
            self._producer.start()
            buffer = ""
            while True:
                item = await asyncio.to_thread(tokens.get)
                if item is end:
                    break
                if isinstance(item, Exception):
                    raise item
                if "llm_first" not in self._timing:
                    self._timing["llm_first"] = time.monotonic()
                self.on_text("alfred", item)
                buffer += item
                sentences, buffer = split_sentences(buffer)
                for s in sentences:
                    if not self.kill.triggered and self.speak_replies:
                        self.speech.enqueue(_spoken(s))
            if buffer.strip() and not self.kill.triggered and self.speak_replies:
                self.speech.enqueue(_spoken(buffer.strip()))
            self.on_text("alfred_end", "")
            self._report_timing()

    def on_sentence_started(self, sentence: str) -> None:
        self._timing.setdefault("first_audio", time.monotonic())

    def _report_timing(self) -> None:
        t = self._timing
        if "captured" not in t:
            return
        parts = []
        if "stt_done" in t:
            parts.append(f"stt {t['stt_done'] - t['captured']:.2f}s")
        if "llm_first" in t and "stt_done" in t:
            parts.append(f"llm first token {t['llm_first'] - t['stt_done']:.2f}s")
        if "first_audio" in t:
            parts.append(f"first audio {t['first_audio'] - t['captured']:.2f}s after you stopped")
        parts.append(f"total {time.monotonic() - t['captured']:.2f}s")
        self.on_text("timing", " | ".join(parts))
