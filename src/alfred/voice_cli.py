"""Voice front-end for Phase 2. Usage: alfred-voice   (Ctrl+C to exit)."""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from alfred.audio.vad import UtteranceSegmenter
from alfred.audio.wakeword import KeywordSpotter
from alfred.config.settings import load_settings
from alfred.core.assistant import Assistant
from alfred.core.brain import Brain
from alfred.knowledge.setup import open_stack
from alfred.core.killswitch import KillSwitch
from alfred.core.resources import snapshot
from alfred.core.voice import VoiceAssistant
from alfred.llm.base import GenerationParams
from alfred.llm.llamacpp import LlamaCppBackend
from alfred.logging_.setup import setup_logging
from alfred.stt.whispercpp import WhisperTranscriber
from alfred.tts.piper import PiperSynth
from alfred.tts.pronounce import PronunciationDictionary
from alfred.tts.speech_output import SpeechOutput

log = logging.getLogger("alfred.voice_cli")


def build(settings) -> VoiceAssistant:
    s, v, llm_cfg = settings, settings.voice, settings.llm
    llm = LlamaCppBackend(s.resolve(llm_cfg.model_path), llm_cfg.n_ctx, llm_cfg.n_threads,
                          llm_cfg.n_batch, no_think=llm_cfg.no_think)
    system = f"{llm_cfg.system_prompt} {v.reply_style}".strip()
    memory, library, retriever = open_stack(settings)
    assistant = Brain(Assistant(llm, system,
                                GenerationParams(llm_cfg.temperature, llm_cfg.top_p, v.voice_max_tokens)),
                      memory, "voice", library=library, retriever=retriever,
                      top_k=settings.library.top_k)
    stt = WhisperTranscriber(s.resolve(v.whisper_model), v.whisper_threads, v.whisper_prompt)
    kws = KeywordSpotter(s.resolve(v.kws_model), v.wake_phrase, v.stop_phrase)
    tts = PiperSynth(s.resolve(v.tts_model), cache_dir=s.resolve(v.tts_cache_dir), speed=v.tts_speed)
    pron = PronunciationDictionary.from_file(s.resolve(v.pronunciations))
    speech = SpeechOutput(tts, pron, device=v.output_device)  # on_sentence_start set below
    segmenter = UtteranceSegmenter(v.vad_aggressiveness, v.silence_ms, v.max_utterance_s)
    va = VoiceAssistant(assistant=assistant, stt=stt, kws=kws, speech=speech,
                        segmenter=segmenter, kill=KillSwitch(),
                        listen_timeout_s=v.listen_timeout_s, mic_device=v.input_device,
                        on_state=_show_state,
                        on_text=lambda kind, text: _show_text(kind, text, assistant.last_footer))
    speech.on_sentence_start = va.on_sentence_started
    return va


def _show_state(state, detail: str) -> None:
    log.info("state %s %s", state.value, detail)


def _show_text(kind: str, text: str, footer: str = "") -> None:
    """Terminal output: what you said, the reply as it streams, and per-turn timings."""
    if kind == "user":
        print(f"\nYou: {text}", flush=True)
    elif kind == "alfred":
        if not getattr(_show_text, "open", False):
            print("ALFRED: ", end="", flush=True)
            _show_text.open = True
        print(text, end="", flush=True)
    elif kind == "alfred_end":
        print(flush=True)
        if footer:
            print(f"  {footer}", flush=True)
        _show_text.open = False
    elif kind == "timing":
        print(f"  [timing] {text}", flush=True)


def main() -> int:
    settings = load_settings()
    setup_logging(settings.logging.level, settings.resolve(settings.logging.file))
    v = settings.voice
    model_gb = settings.resolve(settings.llm.model_path).stat().st_size / 1024**3
    snap = snapshot()
    if snap.mem_available_gb < model_gb * 1.5:
        print(f"[warning] only {snap.mem_available_gb:.1f} GB RAM available; voice may be slow",
              file=sys.stderr)
    va = build(settings)
    print("loading models...", file=sys.stderr)
    va.assistant.llm.load()
    va.stt.load()
    va.speech.tts.load()
    print(f"Say '{v.wake_phrase}' to start, '{v.stop_phrase}' to interrupt. Ctrl+C to quit.",
          flush=True)
    try:
        asyncio.run(va.run())
    except KeyboardInterrupt:
        pass
    finally:
        va.assistant.llm.unload()
        print("stopped.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
