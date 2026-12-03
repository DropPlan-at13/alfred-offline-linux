"""Phase 1 core: holds conversation history and turns user text into streamed replies."""
from __future__ import annotations

import logging
from typing import Iterator

from alfred.llm.base import ChatMessage, GenerationParams, LLMBackend

log = logging.getLogger("alfred.core.assistant")


class Assistant:
    def __init__(self, llm: LLMBackend, system_prompt: str, params: GenerationParams,
                 max_history_turns: int = 20) -> None:
        self.llm = llm
        self.system = ChatMessage("system", system_prompt)
        self.params = params
        self.max_history_turns = max_history_turns
        self.history: list[ChatMessage] = []
        self.context = ""  # per-turn extra system text (e.g. relevant facts), set by the brain

    def reset(self) -> None:
        self.history.clear()

    def _trimmed(self) -> list[ChatMessage]:
        # Keep the most recent user/assistant pairs; the system prompt is always kept.
        keep = self.max_history_turns * 2
        system = self.system.content + (("\n\n" + self.context) if self.context else "")
        return [ChatMessage("system", system)] + self.history[-keep:]

    def ask(self, text: str) -> Iterator[str]:
        """Stream the reply to `text`.

        History is recorded when the stream ends: the full reply if it completed, the partial
        reply marked "[interrupted]" if the consumer stopped early, or nothing if it failed
        before producing any text.
        """
        self.history.append(ChatMessage("user", text))
        parts: list[str] = []
        done = False
        try:
            for piece in self.llm.stream(self._trimmed(), self.params):
                parts.append(piece)
                yield piece
            done = True
        except Exception:
            log.exception("generation failed")
            raise
        finally:
            reply = "".join(parts).strip()
            if done:
                self.history.append(ChatMessage("assistant", reply))
            elif reply:
                self.history.append(ChatMessage("assistant", reply + " [interrupted]"))
            else:
                self.history.pop()  # drop the unanswered user turn
