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
    still = Signal(object)                # the captured still (numpy BGR)

    def __init__(self, settings, use_mic: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.use_mic = use_mic
        self.va = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session = None                # camera session
        self._classifier = None
        self._still = None
        self._last_sighting = None
        self._lookup_cache: dict = {}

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
            self.va.assistant.vision_hook = self._vision_answer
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

    # ---- camera and identification -------------------------------------------------
    # The camera is on only while you use it: Capture freezes one still and turns the light off.
    # Identification runs once per request on the still (or the box you drew). Nothing runs
    # continuously, so the laptop stays free for speech and the model.
    def _camera_session(self):
        if self._session is None:
            from alfred.vision.camera import Camera
            from alfred.vision.session import CameraSession
            v = self.settings.vision
            self._session = CameraSession(
                camera_factory=lambda: Camera(v.camera_index), settle_seconds=v.settle_seconds,
                preview_fps=v.preview_fps,
                on_preview=lambda frame: self.preview.emit(frame),
                on_camera=lambda on, text: self.camera_state.emit(on, text))
        return self._session

    def _classifier_for_vision(self):
        if self._classifier is None:
            from alfred.vision.classify import Classifier
            v = self.settings.vision
            self._classifier = Classifier(self.settings.resolve(v.model_path),
                                          self.settings.resolve(v.labels_path), top_k=v.top_k)
        return self._classifier

    def set_camera(self, on: bool) -> None:
        threading.Thread(target=self._set_camera, args=(on,), name="alfred-camera-ctl",
                         daemon=True).start()

    def _set_camera(self, on: bool) -> None:
        from alfred.vision.camera import CameraError
        try:
            session = self._camera_session()
            if on:
                session.start()
            else:
                session.stop("Camera off")
        except CameraError as exc:
            self.camera_state.emit(False, str(exc))
        except Exception as exc:
            log.exception("camera control failed")
            self.camera_state.emit(False, f"Camera problem: {exc}")

    def capture(self) -> None:
        threading.Thread(target=self._capture, name="alfred-capture", daemon=True).start()

    def _capture(self) -> None:
        from alfred.vision.camera import CameraError
        try:
            frame = self._camera_session().capture()
            self._still = frame
            self.still.emit(frame)
        except CameraError as exc:
            self.vision_result.emit({"error": str(exc)})
        except Exception as exc:
            log.exception("capture failed")
            self.vision_result.emit({"error": f"Capture failed: {exc}"})

    def identify(self, box=None) -> None:
        """Identify the captured still, or the box (x, y, w, h in still pixels) drawn on it."""
        threading.Thread(target=self._identify, args=(box,), name="alfred-identify",
                         daemon=True).start()

    def _identify(self, box) -> None:
        from alfred.vision.identify import identify_still
        from alfred.vision.lookup import lookup
        from alfred.vision.camera import too_dark
        if self._still is None:
            self.vision_result.emit({"error": "Capture a picture first, then select the object."})
            return
        v = self.settings.vision
        try:
            clf = self._classifier_for_vision()
            sighting = identify_still(
                self._still, clf, box, online=v.online_lookup, lang=v.wiki_language,
                timeout=v.lookup_timeout_s, lookup_fn=self._cached_lookup,
                min_confidence=v.min_confidence, maybe_confidence=v.maybe_confidence,
                min_margin=v.min_margin)
            self._last_sighting = sighting
            self.vision_result.emit({"sighting": sighting, "dark": too_dark(self._still),
                                     "boxed": box is not None})
        except Exception as exc:
            log.exception("identification failed")
            self.vision_result.emit({"error": f"Identification failed: {exc}"})

    def _cached_lookup(self, label, lang="en", timeout=6.0):
        from alfred.vision.lookup import lookup
        if label not in self._lookup_cache:
            self._lookup_cache[label] = lookup(label, lang=lang, timeout=timeout)
        return self._lookup_cache[label]

    def _vision_answer(self, question: str) -> str | None:
        """Chat and voice: answer 'what am I showing?' from the last identification (or None)."""
        from alfred.vision.intent import is_vision_question
        from alfred.vision.answer import spoken_answer
        if not is_vision_question(question):
            return None
        if self._still is None or self._last_sighting is None:
            return ("I can't see anything yet. Open the camera in the ALFRED window, click Capture, "
                    "draw a box around the object, and click Identify selection. Then ask me again.")
        return spoken_answer(self._last_sighting)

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
