"""Deterministic memory commands. They never go through the LLM, so the model cannot invent,
hide or misreport what is stored.

  remember that <text>        store a fact you stated (sensitive content is refused)
  note that <text>            same as remember
  forget fact <id>            delete one fact
  what do you remember        list stored facts
  search my conversations for <words>
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from alfred.memory.store import MemoryStore

_REMEMBER = re.compile(
    r"^\s*(?:please\s+)?(?:remember|note)\s+(?!(?:when|if|how|what|where|who|why|to)\b)(?:that\s+)?(.+?)\s*[.!]?\s*$",
    re.I)
_FORGET = re.compile(r"^\s*(?:please\s+)?forget\s+(?:fact\s+)?#?(\d+)\s*[.!]?\s*$", re.I)
_LIST = re.compile(r"^\s*(?:what do you (?:remember|know)(?: about me)?|list (?:my )?memor(?:y|ies)|show (?:my )?memory)\s*\??\s*$", re.I)
_LIB_SEARCH = re.compile(r"^\s*(?:search|find|look up)\s+(?:in\s+)?(?:my\s+)?(?:library|books|documents|notes)\s+for\s+(.+?)\s*[.?!]?\s*$", re.I)
_LIB_LIST = re.compile(r"^\s*(?:what (?:documents|books|files) (?:do i have|are in (?:my|the) library)|list (?:my )?(?:library|documents|books))\s*\??\s*$", re.I)
_SEARCH = re.compile(r"^\s*(?:search|find)\s+(?:my\s+)?(?:conversations|history|messages|chats)\s+for\s+(.+?)\s*[.?!]?\s*$", re.I)


@dataclass(frozen=True)
class Command:
    kind: str       # remember | forget | list | search
    arg: str = ""
    fact_id: int = 0


def parse(text: str) -> Command | None:
    if m := _REMEMBER.match(text):
        return Command("remember", m.group(1))
    if m := _FORGET.match(text):
        return Command("forget", fact_id=int(m.group(1)))
    if _LIST.match(text):
        return Command("list")
    if m := _LIB_SEARCH.match(text):
        return Command("library_search", m.group(1))
    if _LIB_LIST.match(text):
        return Command("library_list")
    if m := _SEARCH.match(text):
        return Command("search", m.group(1))
    return None


LIBRARY_COMMANDS = {"library_search", "library_list"}


def execute_library(cmd: Command, library, retriever) -> str:
    if library is None:
        return "The library is unavailable: the embedding model is not loaded."
    if cmd.kind == "library_list":
        docs = library.list()
        if not docs:
            return "Your library is empty. Add documents with: alfred-library add <file.pdf>"
        return "\n".join(f"{d.id}. {d.title}  [{d.category}, {d.pages} pages, {d.chunks} passages]" for d in docs)
    hits = retriever.search(cmd.arg, k=5)
    if not hits:
        return f"Nothing in your library matches '{cmd.arg}'."
    return "\n".join(f"- {h.title}, p. {_pages(h)}{_section(h)}: {h.text[:200]}…" for h in hits)


def _pages(h) -> str:
    return str(h.page_start) if h.page_start == h.page_end else f"{h.page_start}-{h.page_end}"


def _section(h) -> str:
    return f", section '{h.section}'" if h.section else ""


def execute(cmd: Command, memory: MemoryStore) -> str:
    if cmd.kind == "remember":
        return memory.add_fact(cmd.arg).message
    if cmd.kind == "forget":
        return (f"Deleted fact {cmd.fact_id}." if memory.delete_fact(cmd.fact_id)
                else f"There is no fact {cmd.fact_id}.")
    if cmd.kind == "list":
        facts = memory.list_facts()
        if not facts:
            return "I don't have any facts stored about you yet."
        lines = [f"{f.id}. {f.text}  [{f.provenance}]" for f in facts]
        return f"I remember {len(facts)} fact(s):\n" + "\n".join(lines)
    if cmd.kind == "search":
        rows = memory.search_messages(cmd.arg)
        if not rows:
            return f"Nothing in our past conversations matches '{cmd.arg}'."
        lines = [f"[conv {r['conversation_id']}, {r['created_at']}] {r['role']}: {r['content'][:160]}" for r in rows]
        return "\n".join(lines)
    raise ValueError(cmd.kind)
