"""Hybrid retrieval: vector similarity (brute force over all passages) + keyword search (FTS5 BM25),
fused with reciprocal-rank fusion. Each hit carries the page range and section for citation."""
from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass

import numpy as np

from alfred.memory.embeddings import Embedder, from_blob

RRF_K = 60


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_id: int
    title: str
    category: str
    page_start: int
    page_end: int
    section: str
    text: str
    similarity: float   # cosine similarity to the query (0..1), used for the 'found' decision
    score: float        # fused rank score (for ordering)


class Retriever:
    def __init__(self, conn: sqlite3.Connection, embedder: Embedder,
                 min_similarity: float = 0.55) -> None:
        self.conn = conn
        self.embedder = embedder
        self.min_similarity = min_similarity
        self._lock = threading.RLock()
        self._matrix: np.ndarray | None = None
        self._ids: list[int] = []
        self._state = None

    def _refresh(self) -> None:
        state = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id),0) FROM chunks").fetchone()
        state = (state[0], state[1])
        if state == self._state and self._matrix is not None:
            return
        rows = self.conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
        self._ids = [r["id"] for r in rows]
        self._matrix = np.vstack([from_blob(r["embedding"]) for r in rows]) if rows else np.zeros((0, 384), np.float32)
        self._state = state

    def search(self, query: str, k: int = 5, category: str | None = None) -> list[Hit]:
        with self._lock:
            self._refresh()
            if not self._ids:
                return []
            qv = self.embedder.embed([query])[0]
            sims = self._matrix @ qv
            vec_order = np.argsort(-sims)[:30]
            vector_rank = {self._ids[i]: r for r, i in enumerate(vec_order)}
            sim_of = {self._ids[i]: float(sims[i]) for i in vec_order}

            keyword_rank = {}
            fts = _fts_query(query)
            if fts:
                for r, row in enumerate(self.conn.execute(
                        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 30", (fts,))):
                    keyword_rank[row["rowid"]] = r

            fused: dict[int, float] = {}
            for cid, r in vector_rank.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
            for cid, r in keyword_rank.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)

            if not fused:
                return []
            ids = list(fused)
            # ties in fused rank are broken by vector similarity
            placeholders = ",".join("?" * len(ids))
            rows = {r["id"]: r for r in self.conn.execute(
                f"""SELECT c.id, c.document_id, c.page_start, c.page_end, c.section, c.text,
                           d.title, d.category
                    FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE c.id IN ({placeholders})""", ids)}
            hits = []
            for cid in sorted(ids, key=lambda c: (-fused[c], -sim_of.get(c, 0.0))):
                if cid not in rows:
                    continue
                r = rows[cid]
                sim = sim_of.get(cid)
                if sim is None:  # keyword-only hit: compute its similarity explicitly
                    sim = float(from_blob(self.conn.execute("SELECT embedding FROM chunks WHERE id=?", (cid,)).fetchone()[0]) @ qv)
                if category and r["category"] != category:
                    continue
                hits.append(Hit(cid, r["document_id"], r["title"], r["category"], r["page_start"],
                                r["page_end"], r["section"], r["text"], sim, fused[cid]))
                if len(hits) >= k:
                    break
            return hits

    def found(self, hits: list[Hit]) -> bool:
        """Whether the library plausibly contains an answer: the best passage is similar enough."""
        return bool(hits) and max(h.similarity for h in hits) >= self.min_similarity


_STOP = {"the", "and", "for", "with", "what", "which", "does", "how", "why", "are", "is", "was",
         "that", "this", "from", "about", "into", "your", "you", "can", "tell", "explain", "give",
         "any", "there", "their", "they", "have", "has", "not", "but", "its", "our", "use", "used"}


def _fts_query(text: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", text) if len(w) > 2 and w.lower() not in _STOP]
    return " OR ".join(f'"{w}"' for w in words[:12])
