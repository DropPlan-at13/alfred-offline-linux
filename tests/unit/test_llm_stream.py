"""Tests the <think>-stripping stream logic without loading a model."""
from alfred.llm.llamacpp import LlamaCppBackend


class _FakeLlm:
    def __init__(self, pieces):
        self.pieces = pieces

    def create_chat_completion(self, **_):
        for p in self.pieces:
            yield {"choices": [{"delta": {"content": p}}]}


def _run(pieces):
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b.no_think = True
    b._llm = _FakeLlm(pieces)
    from alfred.llm.base import GenerationParams
    return "".join(b.stream([], GenerationParams()))


def test_plain_text_passes_through():
    assert _run(["Hello ", "world"]) == "Hello world"


def test_think_block_removed_across_chunks():
    out = _run(["<think>secret ", "reasoning</th", "ink>\n", "Answer"])
    assert out == "Answer"


def test_think_block_within_text():
    assert _run(["Before <think>x</think>After"]) == "Before After"


def test_no_think_suffix_added():
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b.no_think = True
    from alfred.llm.base import ChatMessage
    msgs = b._prepare([ChatMessage("system", "s"), ChatMessage("user", "hi")])
    assert msgs[-1]["content"] == "hi /no_think"
    assert msgs[0]["content"] == "s"


def test_split_open_tag_not_leaked():
    assert _run(["Hi <th", "ink>x</think>Yo"]) == "Hi Yo"


def test_unclosed_think_is_dropped():
    assert _run(["<think>never ends"]) == ""
