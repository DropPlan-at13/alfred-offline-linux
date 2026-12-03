import pytest

from alfred.core.assistant import Assistant
from alfred.llm.base import GenerationParams


class FakeLLM:
    name = "fake"

    def __init__(self, pieces, fail_after=None):
        self.pieces = pieces
        self.fail_after = fail_after

    def stream(self, messages, params):
        for i, p in enumerate(self.pieces):
            if self.fail_after is not None and i == self.fail_after:
                raise RuntimeError("boom")
            yield p


def make(pieces, **kw):
    return Assistant(FakeLLM(pieces, **kw), "sys", GenerationParams())


def test_complete_reply_recorded():
    a = make(["Hel", "lo"])
    assert "".join(a.ask("hi")) == "Hello"
    assert [m.role for m in a.history] == ["user", "assistant"]
    assert a.history[1].content == "Hello"


def test_interrupted_reply_keeps_partial_marked():
    a = make(["one ", "two ", "three"])
    gen = a.ask("count")
    next(gen)
    gen.close()
    assert a.history[-1].role == "assistant"
    assert a.history[-1].content == "one [interrupted]"


def test_interrupt_before_any_text_drops_user_turn():
    a = make(["x"])
    gen = a.ask("count")
    gen.close()
    assert a.history == []


def test_failure_before_text_drops_user_turn():
    a = make(["x", "y"], fail_after=0)
    with pytest.raises(RuntimeError):
        list(a.ask("q"))
    assert a.history == []
