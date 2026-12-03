import wave
from pathlib import Path

import numpy as np
import pytest

VOICE_DIR = Path(__file__).resolve().parents[1] / "data" / "models" / "voice"
TTS_MODEL = VOICE_DIR / "en_GB-alan-medium.onnx"
STT_MODEL = VOICE_DIR / "ggml-base.en-q5_1.bin"
KWS_MODEL = VOICE_DIR / "vosk-model-small-en-us-0.15"


def requires_voice_models():
    return pytest.mark.skipif(
        not (TTS_MODEL.exists() and STT_MODEL.exists() and KWS_MODEL.exists()),
        reason="voice models not downloaded (scripts/download_voice_models.sh)",
    )


@pytest.fixture(scope="session")
def speech_wavs(tmp_path_factory):
    """Synthesised speech clips at 16 kHz int16 (the format the pipeline uses)."""
    if not TTS_MODEL.exists():
        pytest.skip("piper voice missing")
    from piper import PiperVoice

    voice = PiperVoice.load(str(TTS_MODEL), str(TTS_MODEL) + ".json")
    out = tmp_path_factory.mktemp("speech")

    def synth(text: str) -> bytes:
        audio = np.concatenate([np.frombuffer(c.audio_int16_bytes, dtype=np.int16)
                                for c in voice.synthesize(text)])
        n = int(len(audio) * 16000 / voice.config.sample_rate)
        x = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
        return x.astype(np.int16).tobytes()

    clips = {
        "wake": synth("Hello Alfred."),
        "stop": synth("Alfred, stop."),
        "question": synth("What is the integral term in a PID controller?"),
    }
    for name, pcm in clips.items():
        with wave.open(str(out / f"{name}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return {"dir": out, **clips}
