"""Memory store: conversations, messages, long-term facts (with provenance and duplicate
detection), search, and an audit log. All user-visible changes are written to memory_log."""
from __future__ import annotations

import functools
import logging
import re
import sqlite3
import threading
from dataclasses import dataclass

import numpy as np

from alfred.memory.embeddings import DIM, Embedder, from_blob, to_blob
from alfred.memory.sensitive import sensitive_reason

log = logging.getLogger("alfred.memory.store")

PROVENANCE = ("user_stated", "user_confirmed", "inferred")


@dataclass(frozen=True)
class Fact:
    id: int
    text: str
    provenance: str
    category: str
    updated_at: str


@dataclass(frozen=True)
class AddResult:
    status: str     # added | duplicate | updated | refused
    fact_id: int | None
    message: str


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


def _locked(fn):
    """Serialise access: the connection is used from the LLM thread and the main thread."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return wrapper


class MemoryStore:
    def __init__(self, conn: sqlite3.Connection, embedder: Embedder | None = None,
                 duplicate_threshold: float = 0.93, retrieval_threshold: float = 0.40) -> None:
        self.conn = conn
        self._lock = threading.RLock()
        self.embedder = embedder
        self.duplicate_threshold = duplicate_threshold
        self.retrieval_threshold = retrieval_threshold

    # ---- conversations and messages -------------------------------------------------
    @_locked
    def start_conversation(self, channel: str = "text") -> int:
        cur = self.conn.execute("INSERT INTO conversations(channel) VALUES (?)", (channel,))
        self.conn.commit()
        return int(cur.lastrowid)

    @_locked
    def add_message(self, conversation_id: int, role: str, content: str,
                    interrupted: bool = False) -> int:
        cur = self.conn.execute(
            "INSERT INTO messages(conversation_id, role, content, interrupted) VALUES (?,?,?,?)",
            (conversation_id, role, content, int(interrupted)))
        self.conn.commit()
        return int(cur.lastrowid)

    @_locked
    def search_messages(self, query: str, limit: int = 10) -> list[sqlite3.Row]:
        q = _fts_query(query)
        if not q:
            return []
        return self.conn.execute(
            """SELECT m.id, m.conversation_id, m.role, m.content, m.created_at
               FROM messages_fts f JOIN messages m ON m.id = f.rowid
               WHERE messages_fts MATCH ? ORDER BY rank LIMIT ?""", (q, limit)).fetchall()

    @_locked
    def conversation_messages(self, conversation_id: int, limit: int = 300) -> list[sqlite3.Row]:
        return self.conn.execute(
            """SELECT role, content, interrupted, created_at FROM messages
               WHERE conversation_id = ? ORDER BY id LIMIT ?""", (conversation_id, limit)).fetchall()

    @_locked
    def conversation_previews(self, limit: int = 40) -> list[sqlite3.Row]:
        """Most recent conversations with the first thing the user said, for the sidebar."""
        return self.conn.execute(
            """SELECT c.id, c.started_at, c.channel,
                      (SELECT content FROM messages m WHERE m.conversation_id = c.id AND m.role='user'
                       ORDER BY m.id LIMIT 1) AS first_user
               FROM conversations c WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id)
               ORDER BY c.id DESC LIMIT ?""", (limit,)).fetchall()

    @_locked
    def recent_conversations(self, limit: int = 10) -> list[sqlite3.Row]:
        return self.conn.execute(
            """SELECT c.id, c.started_at, c.channel, COUNT(m.id) AS messages
               FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id
               GROUP BY c.id ORDER BY c.id DESC LIMIT ?""", (limit,)).fetchall()

    # ---- long-term facts ----------------------------------------------------------------
    @_locked
    def add_fact(self, text: str, provenance: str = "user_stated", category: str = "general") -> AddResult:
        if provenance not in PROVENANCE:
            raise ValueError(f"bad provenance: {provenance}")
        text = " ".join(text.split())
        if not text:
            return AddResult("refused", None, "Nothing to remember.")
        reason = sensitive_reason(text)
        if reason:
            self._log("refuse_sensitive", None, f"matched {reason}")
            return AddResult("refused", None,
                             f"I won't store that: it looks like {reason}. Keep secrets out of my memory.")

        norm = normalise(text)
        row = self.conn.execute("SELECT id, provenance FROM facts WHERE norm = ?", (norm,)).fetchone()
        if row is None and self.embedder is not None:
            row = self._nearest_duplicate(text)
        if row is not None:
            if PROVENANCE.index(provenance) < PROVENANCE.index(row["provenance"]):
                self.conn.execute("UPDATE facts SET provenance=?, updated_at=datetime('now','localtime') WHERE id=?",
                                  (provenance, row["id"]))
                self.conn.commit()
                self._log("update", row["id"], f"provenance -> {provenance}")
                return AddResult("updated", row["id"], f"Already remembered as fact {row['id']}; now marked {provenance}.")
            self._log("merge", row["id"], "duplicate of existing fact")
            return AddResult("duplicate", row["id"], f"I already remember that as fact {row['id']}.")

        emb = to_blob(self.embedder.embed([text])[0]) if self.embedder is not None else None
        cur = self.conn.execute(
            "INSERT INTO facts(text, norm, category, provenance, embedding) VALUES (?,?,?,?,?)",
            (text, norm, category, provenance, emb))
        self.conn.commit()
        fact_id = int(cur.lastrowid)
        self._log("add", fact_id, text)
        return AddResult("added", fact_id, f"Noted. I'll remember that (fact {fact_id}).")

    def _nearest_duplicate(self, text: str):
        vec = self.embedder.embed([text])[0]
        best = None
        for row in self.conn.execute("SELECT id, provenance, embedding FROM facts WHERE embedding IS NOT NULL"):
            sim = float(np.dot(vec, from_blob(row["embedding"])))
            if sim >= self.duplicate_threshold and (best is None or sim > best[0]):
                best = (sim, row)
        return best[1] if best else None

    @_locked
    def list_facts(self) -> list[Fact]:
        rows = self.conn.execute("SELECT id, text, provenance, category, updated_at FROM facts ORDER BY id").fetchall()
        return [Fact(r["id"], r["text"], r["provenance"], r["category"], r["updated_at"]) for r in rows]

    @_locked
    def delete_fact(self, fact_id: int) -> bool:
        cur = self.conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        self.conn.commit()
        if cur.rowcount:
            self._log("delete", fact_id, None)
            return True
        return False

    @_locked
    def retrieve_facts(self, query: str, k: int = 5) -> list[Fact]:
        """Facts whose meaning is close to the query (semantic search), best first."""
        if self.embedder is None:
            return []
        qv = self.embedder.embed([query])[0]
        scored = []
        for row in self.conn.execute("SELECT id, text, provenance, category, updated_at, embedding FROM facts WHERE embedding IS NOT NULL"):
            sim = float(np.dot(qv, from_blob(row["embedding"])))
            if sim >= self.retrieval_threshold:
                scored.append((sim, Fact(row["id"], row["text"], row["provenance"], row["category"], row["updated_at"])))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:k]]

    @_locked
    def clear_all(self) -> None:
        self.conn.execute("DELETE FROM facts")
        self.conn.commit()
        self._log("clear_all", None, "all facts deleted by user")

    @_locked
    def audit(self, limit: int = 50) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT at, action, fact_id, detail FROM memory_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    def _log(self, action: str, fact_id: int | None, detail: str | None) -> None:
        self.conn.execute("INSERT INTO memory_log(action, fact_id, detail) VALUES (?,?,?)", (action, fact_id, detail))
        self.conn.commit()


def _fts_query(text: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", text)
    return " ".join(f'"{w}"' for w in words[:12])
