"""End-to-end voice loop with the real models. Only the microphone frames and the speakers
are simulated: recorded speech clips are fed in as frames, and playback is recorded instead
of played. Skipped if voice models or the LLM are missing."""
import asyncio
import time
import wave
from pathlib import Path

import pytest

from tests.conftest import TTS_MODEL, requires_voice_models

LLM = Path(__file__).resolve().parents[2] / "data" / "models" / "Qwen3-1.7B-Q4_K_M.gguf"
pytestmark = [requires_voice_models(),
              pytest.mark.skipif(not LLM.exists(), reason="LLM model missing")]

FRAME = 960  # 30 ms at 16 kHz int16


def _clip(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        return w.readframes(w.getnframes())


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(16000 * seconds)


def _frames(pcm: bytes):
    for i in range(0, len(pcm) - FRAME + 1, FRAME):
        yield pcm[i:i + FRAME]


def _build_voice(speech_wavs, tmp_path, monkeypatch):
    from alfred.config.settings import load_settings
    from alfred.cli import build_llm  # noqa: F401  (ensures module imports cleanly)
    from alfred.voice_cli import build

    settings = load_settings()
    settings.llm.max_tokens = 60            # keep the test short
    settings.voice.tts_cache_dir = str(tmp_path / "tts")
    settings.memory.db_path = str(tmp_path / "memory.db")  # never write to the real memory database
    va = build(settings)
    va.assistant.llm.load()
    va.stt.load()
    va.speech.tts.load()
    states, played = [], []
    va.on_state = lambda st, d: states.append(f"{st.value}:{d}")

    def fake_play(audio):
        played.append(len(audio))
        time.sleep(0.3)  # simulate audible playback so a stop can land mid-reply

    monkeypatch.setattr(va.speech, "_play", fake_play)
    return va, states, played


def _scripted_mic(va, script, played=None):
    """Yields frames like a real user: waits for the assistant to be ready before speaking."""
    class FakeMic:
        def __init__(self, *_a, **_k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def frames(self):
            for kind, arg in script:
                if kind == "audio":
                    for f in _frames(arg):
                        yield f
                        await asyncio.sleep(0)
                elif kind == "wait_played":
                    deadline = time.monotonic() + 120
                    while len(played) < arg and time.monotonic() < deadline:
                        await asyncio.sleep(0.01)
                elif kind == "wait_state":
                    deadline = time.monotonic() + 120
                    while va.state.value not in arg and time.monotonic() < deadline:
                        await asyncio.sleep(0.01)
                    if va.state.value not in arg:
                        raise AssertionError(f"timed out waiting for state {arg}")
            # let any in-flight turn finish
            deadline = time.monotonic() + 120
            while va.state.value != "idle" and time.monotonic() < deadline:
                for f in _frames(_silence(0.1)):
                    yield f
                await asyncio.sleep(0.05)
    return FakeMic


def test_wake_question_reply_cycle(speech_wavs, tmp_path, monkeypatch):
    import alfred.core.voice as voice_mod
    va, states, played = _build_voice(speech_wavs, tmp_path, monkeypatch)
    script = [
        ("audio", speech_wavs["wake"] + _silence(1.0)),
        ("wait_state", {"listening"}),
        ("audio", speech_wavs["question"] + _silence(1.2)),
    ]
    monkeypatch.setattr(voice_mod, "MicCapture", _scripted_mic(va, script))
    asyncio.run(va.run())

    names = [x.split(":")[0] for x in states]
    assert "speaking" in names and "listening" in names and "thinking" in names
    assert names.index("listening") < names.index("thinking")
    assert states[-1] == "idle:"  # final transition is back to idle
    assert len(played) >= 2, "ack ('Yes?') and at least one reply sentence should be played"
    history = va.assistant.history
    assert history and history[0].role == "user"
    assert "integral" in history[0].content.lower() or "pid" in history[0].content.lower()
    assert history[-1].role == "assistant" and len(history[-1].content) > 10


def test_stop_phrase_during_reply_returns_to_idle(speech_wavs, tmp_path, monkeypatch):
    import alfred.core.voice as voice_mod
    va, states, played = _build_voice(speech_wavs, tmp_path, monkeypatch)
    script = [
        ("audio", speech_wavs["wake"] + _silence(1.0)),
        ("wait_state", {"listening"}),
        ("audio", speech_wavs["question"] + _silence(1.2)),
        ("wait_played", 2),                      # "Yes?" plus the first reply sentence are playing
        ("audio", speech_wavs["stop"] + _silence(0.5)),
    ]
    monkeypatch.setattr(voice_mod, "MicCapture", _scripted_mic(va, script, played))
    asyncio.run(va.run())

    assert "idle:stopped" in states, states      # the stop phrase was recognised and acted on
    assert va.kill.triggered
    assert states[-1].startswith("idle")  # back to idle after the stop
    # history stays well formed: alternating user/assistant, no dangling user turn
    roles = [m.role for m in va.assistant.history]
    assert roles and roles[0] == "user"
    assert all(a != b for a, b in zip(roles, roles[1:]))
    assert len(played) >= 1


def test_ctrl_c_mid_reply_stops_llm_thread(speech_wavs, tmp_path, monkeypatch):
    """Cancelling the run (what Ctrl+C does) during a reply must stop the LLM thread cleanly."""
    import alfred.core.voice as voice_mod
    va, states, played = _build_voice(speech_wavs, tmp_path, monkeypatch)
    script = [
        ("audio", speech_wavs["wake"] + _silence(1.0)),
        ("wait_state", {"listening"}),
        ("audio", speech_wavs["question"] + _silence(1.2)),
        ("wait_played", 2),
    ]
    monkeypatch.setattr(voice_mod, "MicCapture", _scripted_mic(va, script, played))

    async def scenario():
        task = asyncio.create_task(va.run())
        deadline = time.monotonic() + 120
        while len(played) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert va._producer is None or not va._producer.is_alive()
    assert va.kill.triggered


def test_wake_again_after_stop_resumes_normally(speech_wavs, tmp_path, monkeypatch):
    """Regression: 'alfred stop' mid-reply, then 'hello alfred' again must start a new turn
    (the stopped reply must not resume and must not block the new request)."""
    import alfred.core.voice as voice_mod
    va, states, played = _build_voice(speech_wavs, tmp_path, monkeypatch)
    second_question = speech_wavs["question"]  # same clip again: any question will do
    script = [
        ("audio", speech_wavs["wake"] + _silence(1.0)),
        ("wait_state", {"listening"}),
        ("audio", speech_wavs["question"] + _silence(1.2)),
        ("wait_played", 2),
        ("audio", speech_wavs["stop"] + _silence(1.2)),
        ("wait_state", {"idle"}),
        ("audio", speech_wavs["wake"] + _silence(1.0)),
        ("wait_state", {"listening"}),
        ("audio", second_question + _silence(1.2)),
    ]
    monkeypatch.setattr(voice_mod, "MicCapture", _scripted_mic(va, script, played))
    asyncio.run(va.run())

    names = [x.split(":")[0] for x in states]
    assert any(x == "idle:stopped" for x in states), states
    assert names.count("listening") >= 2, states          # the second wake started a new listen
    users = [m.content for m in va.assistant.history if m.role == "user"]
    assert len(users) >= 2, users                         # the second question was answered
    assert states[-1].startswith("idle")
