import asyncio

from alfred.audio.capture import FRAME_BYTES
from alfred.audio.vad import UtteranceSegmenter
from alfred.core.killswitch import KillSwitch
from alfred.tts.pronounce import PronunciationDictionary
from alfred.tts.speech_output import SpeechOutput, split_sentences


def test_split_sentences_complete_and_remainder():
    text = "The integral term removes steady error. The derivative term damps oscillations. Parti"
    sents, rest = split_sentences(text)
    assert sents == ["The integral term removes steady error.",
                     "The derivative term damps oscillations."]
    assert rest == "Parti"


def test_split_sentences_ignores_short_fragments():
    sents, rest = split_sentences("Ok. Yes. And then the rest of the sentence continues here.")
    assert sents == []  # all fragments under min_chars: wait for more text
    assert rest.startswith("Ok.")


def test_split_sentences_newline_breaks_short_line():
    sents, rest = split_sentences("Step one\nStep two is longer and complete.")
    assert sents == ["Step one"]


def test_pronunciation_whole_words_only():
    d = PronunciationDictionary({"PID": "P I D", "ROS2": "ROS two"})
    assert d.apply("A PID loop in ROS2.") == "A P I D loop in ROS two."
    assert d.apply("PIDS and xPID stay") == "PIDS and xPID stay"


def test_pronunciation_from_missing_file_is_noop(tmp_path):
    d = PronunciationDictionary.from_file(tmp_path / "nope.yaml")
    assert d.apply("PID") == "PID"


def test_killswitch_roundtrip():
    k = KillSwitch()
    assert not k.triggered
    k.trigger("test")
    assert k.triggered
    k.reset()
    assert not k.triggered


def test_segmenter_silence_yields_nothing():
    seg = UtteranceSegmenter()
    silence = b"\x00\x00" * 480
    results = [seg.feed(silence) for _ in range(200)]
    assert all(r is None for r in results)
    assert not seg.in_speech


def test_segmenter_returns_utterance_after_speech(speech_wavs):
    """Real speech followed by silence produces one utterance; the segmenter then resets."""
    import wave
    with wave.open(str(speech_wavs["dir"] / "question.wav")) as w:
        pcm = w.readframes(w.getnframes())
    seg = UtteranceSegmenter(silence_ms=700)
    stream = pcm + b"\x00\x00" * 16000  # one second of trailing silence
    utterances = []
    for i in range(0, len(stream) - FRAME_BYTES + 1, FRAME_BYTES):
        u = seg.feed(stream[i:i + FRAME_BYTES])
        if u is not None:
            utterances.append(u)
    assert len(utterances) == 1
    assert len(utterances[0]) >= len(pcm) * 0.8  # most of the speech is kept
    assert not seg.in_speech


class _FakeTTS:
    sample_rate = 22050

    def synth(self, text):
        return text


def test_speech_queue_plays_in_order_and_clear_drops_pending(monkeypatch):
    async def scenario():
        out = SpeechOutput(_FakeTTS(), PronunciationDictionary())
        played = []
        monkeypatch.setattr(out, "_play", lambda audio: played.append(audio))
        out.start()
        for s in ["first", "second"]:
            out.enqueue(s)
        await out.wait_idle()
        assert played == ["first", "second"]
        out.enqueue("never")
        await out.clear()
        await out.wait_idle()
        assert played == ["first", "second"]
        await out.stop_worker()
    asyncio.run(scenario())


def test_clean_transcript_drops_non_speech_tags():
    from alfred.stt.whispercpp import clean_transcript
    assert clean_transcript("[wind]") == ""
    assert clean_transcript(" (music) *sigh* ") == ""
    assert clean_transcript("[BLANK_AUDIO]") == ""
    assert clean_transcript("you") == ""
    assert clean_transcript("Hello there [noise] Alfred") == "Hello there Alfred"
    assert clean_transcript("What is PID?") == "What is PID?"
