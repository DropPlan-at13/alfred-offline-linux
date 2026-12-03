"""Connects the Qt window to the voice loop.

The asyncio event loop, the models and all LLM/STT/TTS work run on a background thread. The window
only sends requests (submit text, stop, new chat) and receives Qt signals. Qt queues signals across
threads, so the GUI thread never waits on a model.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from alfred.ui import resources

log = logging.getLogger("alfred.ui.bridge")


def _input_available(device) -> bool:
    try:
        import sounddevice as sd
        sd.query_devices(device, "input")
        return True
    except Exception:
        return False


class Bridge(QObject):
    state_changed = Signal(str, str)      # state name, detail
    user_said = Signal(str)
    reply_piece = Signal(str)
    reply_done = Signal(str)              # sources footer ('' when none)
    timing = Signal(str)
    resources_ready = Signal(object)      # dict: question, passages, links
    models_ready = Signal(str)            # status text, e.g. 'Qwen3-1.7B · whisper base.en'
    models_failed = Signal(str)
    mic_status = Signal(bool, str)
    vision_result = Signal(object)        # dict: sighting summary, or {"error": text}
    camera_state = Signal(bool, str)      # camera on/off, status text
    preview = Signal(object)              # numpy BGR frame for the live preview

    def __init__(self, settings, use_mic: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.use_mic = use_mic
        self.va = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session = None

    # ---- lifecycle ---------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="alfred-core", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            from alfred.voice_cli import build
            self.va = build(self.settings)
            self.va.on_state = lambda st, d: self.state_changed.emit(st.value, d)
            self.va.on_text = self._on_text
            self.va.speak_replies = True
            self.va.assistant.llm.load()
            self.va.stt.load()
            self.va.speech.tts.load()
            self.models_ready.emit(
                f"{self.va.assistant.llm.model_path.stem} · whisper {Path(self.settings.voice.whisper_model).stem}")
        except Exception as exc:
            log.exception("models failed to load")
            self.models_failed.emit(str(exc))
            return
        mic_on = self.use_mic and _input_available(self.settings.voice.input_device)
        self.mic_status.emit(mic_on, "microphone on" if mic_on else "microphone off (typing only)")
        try:
            loop.run_until_complete(self.va.run(mic=mic_on))
        except Exception as exc:
            log.exception("voice loop stopped")
            self.models_failed.emit(f"voice loop stopped: {exc}")

    def shutdown(self) -> None:
        if self._session is not None:
            self._session.stop("closed")
        if self._loop is not None and self.va is not None:
            fut = asyncio.run_coroutine_threadsafe(self.va.shutdown(), self._loop)
            try:
                fut.result(timeout=20)
            except Exception:
                log.exception("shutdown error")

    # ---- requests from the window (any thread) -----------------------------------
    def submit(self, text: str) -> None:
        if self.va is None or self.va._loop is None:
            self.state_changed.emit("idle", "still starting")
            return
        self.va.submit_text(text)

    def stop(self) -> None:
        if self.va is not None:
            self.va.stop_now()

    # ---- camera ------------------------------------------------------------------
    def _vision(self):
        """The camera session, created on first use (loads the classifier once)."""
        if self._session is None:
            from alfred.vision.camera import Camera
            from alfred.vision.classify import Classifier
            from alfred.vision.session import VisionSession
            v = self.settings.vision
            clf = Classifier(self.settings.resolve(v.model_path),
                             self.settings.resolve(v.labels_path), top_k=v.top_k)
            self._session = VisionSession(
                clf, camera_factory=lambda: Camera(v.camera_index),
                min_confidence=v.min_confidence, maybe_confidence=v.maybe_confidence,
                min_margin=v.min_margin, online=v.online_lookup, lang=v.wiki_language,
                timeout=v.lookup_timeout_s, settle_seconds=v.settle_seconds,
                sample_interval_s=v.sample_interval_s, smooth_samples=v.smooth_samples,
                idle_off_s=v.idle_off_s,
                on_sighting=self._on_sighting,
                on_preview=lambda frame: self.preview.emit(frame),
                on_camera=lambda on, text: self.camera_state.emit(on, text))
        return self._session

    def set_camera(self, on: bool) -> None:
        threading.Thread(target=self._set_camera, args=(on,), name="alfred-camera-ctl",
                         daemon=True).start()

    def _set_camera(self, on: bool) -> None:
        from alfred.vision.camera import CameraError
        try:
            session = self._vision()
            session.start() if on else session.stop("Camera off")
        except CameraError as exc:
            self.camera_state.emit(False, str(exc))
            self.vision_result.emit({"error": str(exc)})
        except Exception as exc:
            log.exception("camera control failed")
            self.camera_state.emit(False, f"Camera problem: {exc}")

    def look(self) -> None:
        """Identify what the camera sees now. Turns the camera on if it is off, and leaves it on."""
        threading.Thread(target=self._look, name="alfred-look", daemon=True).start()

    def _look(self) -> None:
        from alfred.vision.camera import CameraError
        try:
            self._vision().identify_now()
        except CameraError as exc:
            self.camera_state.emit(False, str(exc))
            self.vision_result.emit({"error": str(exc)})
        except Exception as exc:
            log.exception("vision failed")
            self.vision_result.emit({"error": f"Vision failed: {exc}"})

    def _on_sighting(self, sighting, dark: bool) -> None:
        self.vision_result.emit({"sighting": sighting, "dark": dark})

    def set_speak(self, on: bool) -> None:
        if self.va is not None:
            self.va.speak_replies = on

    def new_chat(self) -> None:
        if self._loop is None or self.va is None:
            return
        asyncio.run_coroutine_threadsafe(self._new_chat(), self._loop)

    async def _new_chat(self) -> None:
        self.va.stop_now()
        await self.va._wait_for_previous_turn()
        self.va.assistant.reset()

    # ---- events from the voice loop (core thread) --------------------------------
    def _on_text(self, kind: str, text: str) -> None:
        if kind == "user":
            self.user_said.emit(text)
        elif kind == "alfred":
            self.reply_piece.emit(text)
        elif kind == "timing":
            self.timing.emit(text)
        elif kind == "alfred_end":
            brain = self.va.assistant
            question = brain.last_question
            passages = list(brain.last_hits)
            self.reply_done.emit(brain.last_footer or "")
            self.resources_ready.emit({
                "question": question,
                "passages": passages,
                "links": resources.links_for(question) if question else [],
                "topics": resources.topics_for(question) if question else [],
            })
