"""Runs the real offline models on synthesised speech. Skipped if voice models are absent."""
import json
import time

import pytest

from tests.conftest import KWS_MODEL, STT_MODEL, TTS_MODEL, requires_voice_models

pytestmark = requires_voice_models()


def _pcm(path):
    import wave
    with wave.open(str(path)) as w:
        return w.readframes(w.getnframes())


def test_keyword_spotter_detects_wake_and_stop(speech_wavs):
    from alfred.audio.capture import FRAME_BYTES
    from alfred.audio.wakeword import STOP, WAKE, KeywordSpotter

    def first_hit(pcm, spotter, want_wake=True):
        for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES):
            hit = spotter.feed(pcm[i:i + FRAME_BYTES], want_wake=want_wake)
            if hit:
                return hit
        return None

    kws = KeywordSpotter(KWS_MODEL, "hello alfred", "alfred stop")
    assert first_hit(speech_wavs["wake"] + b"\x00\x00" * 8000, kws) == WAKE
    kws = KeywordSpotter(KWS_MODEL, "hello alfred", "alfred stop")
    # while speaking the wake word is not listened for, so the stop phrase is the first hit
    assert first_hit(speech_wavs["stop"] + b"\x00\x00" * 16000, kws, want_wake=False) == STOP
    # regression: the stop phrase must still be caught when the wake word is also active
    kws = KeywordSpotter(KWS_MODEL, "hello alfred", "alfred stop")
    hits = []
    pcm = speech_wavs["stop"] + b"\x00\x00" * 16000
    for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES):
        h = kws.feed(pcm[i:i + FRAME_BYTES], want_wake=True)
        if h:
            hits.append(h)
    assert STOP in hits


def test_keyword_spotter_ignores_unrelated_speech(speech_wavs):
    from alfred.audio.capture import FRAME_BYTES
    from alfred.audio.wakeword import KeywordSpotter
    kws = KeywordSpotter(KWS_MODEL, "hello alfred", "alfred stop")
    pcm = speech_wavs["question"] + b"\x00\x00" * 8000
    hits = [kws.feed(pcm[i:i + FRAME_BYTES]) for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES)]
    assert all(h is None for h in hits)


def test_whisper_transcribes_question(speech_wavs):
    from alfred.stt.whispercpp import WhisperTranscriber
    stt = WhisperTranscriber(STT_MODEL, threads=4, initial_prompt="PID, integral, controller")
    text = stt.transcribe(speech_wavs["question"]).lower()
    assert "integral" in text and "pid" in text, text


def test_whisper_transcribes_wake_phrase(speech_wavs):
    from alfred.stt.whispercpp import WhisperTranscriber
    stt = WhisperTranscriber(STT_MODEL, threads=4)
    assert "hello alfred" in stt.transcribe(speech_wavs["wake"]).lower()


def test_piper_synth_and_cache(tmp_path):
    from alfred.tts.piper import PiperSynth
    tts = PiperSynth(TTS_MODEL, cache_dir=tmp_path)
    t0 = time.perf_counter()
    a = tts.synth("The integral term removes steady-state error.")
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = tts.synth("The integral term removes steady-state error.")
    second = time.perf_counter() - t0
    assert tts.sample_rate == 22050
    assert len(a) > tts.sample_rate  # more than one second of audio
    assert (a == b).all()
    assert second < first  # served from cache
    assert len(list(tmp_path.glob("*.npy"))) == 1


def test_stop_phrase_detected_after_a_question(speech_wavs):
    """Regression: after longer speech the recogniser outputs '[unk] alfred stop'. The stop must
    still be detected while the wake word is inactive (i.e. during the reply)."""
    from alfred.audio.capture import FRAME_BYTES
    from alfred.audio.wakeword import STOP, KeywordSpotter
    kws = KeywordSpotter(KWS_MODEL, "hello alfred", "alfred stop")
    silence = b"\x00\x00" * 16000
    pcm = speech_wavs["question"] + silence + speech_wavs["stop"] + silence
    hits = []
    for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES):
        h = kws.feed(pcm[i:i + FRAME_BYTES], want_wake=False)
        if h:
            hits.append(h)
    assert hits == [STOP], hits
