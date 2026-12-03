"""The brain: memory-aware wrapper around the assistant. Every turn is stored; memory commands
are answered directly; relevant facts are added to the prompt for ordinary questions."""
from __future__ import annotations

import logging
from typing import Iterator

from alfred.core.assistant import Assistant
from alfred.llm.base import ChatMessage
from alfred.memory import commands
from alfred.memory.store import MemoryStore

log = logging.getLogger("alfred.core.brain")


LIBRARY_INSTRUCTION = (
    "Answer the question using the numbered library passages below. Cite the passages you rely on "
    "as [S1], [S2] etc. Cite only numbers that are listed. If the passages do not answer the question, "
    "say so plainly instead of guessing.")
GENERAL_INSTRUCTION = (
    "No passage in the user's library matched this question. Answer from general knowledge. "
    "Do not mention the library in your answer.")


def sources_block(hits) -> str:
    lines = []
    for i, h in enumerate(hits, start=1):
        where = f"p. {h.page_start}" if h.page_start == h.page_end else f"pp. {h.page_start}-{h.page_end}"
        section = f", section '{h.section}'" if h.section else ""
        lines.append(f"[S{i}] ({h.title}, {where}{section})\n{h.text}")
    return "Library passages:\n\n" + "\n\n".join(lines)


def sources_footer(hits) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        where = f"p. {h.page_start}" if h.page_start == h.page_end else f"pp. {h.page_start}-{h.page_end}"
        section = f", '{h.section}'" if h.section else ""
        parts.append(f"[S{i}] {h.title}, {where}{section}")
    return "Sources: " + " · ".join(parts)


def facts_block(facts) -> str:
    if not facts:
        return ""
    lines = "\n".join(f"- {f.text}" for f in facts)
    return ("Known facts about the user (stored by the user; use only if relevant, "
            "do not recite them unprompted):\n" + lines)


class Brain:
    def __init__(self, assistant: Assistant, memory: MemoryStore, channel: str = "text",
                 library=None, retriever=None, top_k: int = 4) -> None:
        self.assistant = assistant
        self.memory = memory
        self.channel = channel
        self.library = library
        self.retriever = retriever
        self.top_k = top_k
        self.conversation_id = memory.start_conversation(channel)
        self.last_footer = ""   # sources line for the last reply (shown on the terminal, never spoken)
        self.last_hits: list = []   # library passages used for the last reply (for the UI)
        self.last_question = ""
        # Optional: text -> answer for questions about the camera (or None to let the model answer).
        self.vision_hook = None

    @property
    def llm(self):
        return self.assistant.llm

    @property
    def history(self):
        return self.assistant.history

    def reset(self) -> None:
        """Start a new conversation: clears working history; the old one stays in the database."""
        self.assistant.reset()
        self.conversation_id = self.memory.start_conversation(self.channel)

    def respond(self, text: str) -> Iterator[str]:
        self.memory.add_message(self.conversation_id, "user", text)
        cmd = commands.parse(text)
        if cmd is not None:
            self.last_footer = ""
            if cmd.kind in commands.LIBRARY_COMMANDS:
                reply = commands.execute_library(cmd, self.library, self.retriever)
            else:
                reply = commands.execute(cmd, self.memory)
            self.memory.add_message(self.conversation_id, "assistant", reply)
            yield reply
            return

        if self.vision_hook is not None:
            try:
                answer = self.vision_hook(text)
            except Exception:  # a camera problem must never block a reply
                log.exception("vision answer failed; using the model instead")
                answer = None
            if answer:
                self.last_footer, self.last_hits = "", []
                self.assistant.history.append(ChatMessage("user", text))
                self.assistant.history.append(ChatMessage("assistant", answer))
                self.memory.add_message(self.conversation_id, "assistant", answer)
                yield answer
                return

        try:
            facts = self.memory.retrieve_facts(text)
        except Exception:  # memory must never block a reply
            log.exception("fact retrieval failed; answering without memory")
            facts = []

        hits = []
        self.last_question = text
        if self.retriever is not None:
            try:
                hits = self.retriever.search(text, k=self.top_k)
            except Exception:  # the library must never block a reply either
                log.exception("library search failed; answering without it")
                hits = []
        if hits and self.retriever.found(hits):
            parts = [facts_block(facts), sources_block(hits), LIBRARY_INSTRUCTION]
            self.last_footer = sources_footer(hits)
            self.last_hits = hits
        else:
            parts = [facts_block(facts), GENERAL_INSTRUCTION]
            self.last_hits = []
            self.last_footer = ("Not found in your library: this answer is from general knowledge."
                                if self.library is not None else "")
        self.assistant.context = "\n\n".join(p for p in parts if p)

        parts: list[str] = []
        completed = False
        gen = self.assistant.ask(text)
        try:
            for piece in gen:
                parts.append(piece)
                yield piece
            completed = True
        finally:
            gen.close()
            reply = "".join(parts).strip()
            if reply:
                self.memory.add_message(self.conversation_id, "assistant", reply,
                                        interrupted=not completed)
