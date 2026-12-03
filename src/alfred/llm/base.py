"""LLM backend interface. Application code depends only on this, never on llama.cpp directly."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol, Sequence


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class GenerationParams:
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int = 512


class LLMBackend(Protocol):
    name: str

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def stream(self, messages: Sequence[ChatMessage], params: GenerationParams) -> Iterator[str]:
        """Yield text fragments as they are generated."""
        ...

    def info(self) -> dict: ...
