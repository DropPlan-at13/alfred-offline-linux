"""Knowledge library store: documents and chunks in the shared SQLite database."""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alfred.knowledge.chunk import chunk_pages
from alfred.knowledge.classify import classify, load_taxonomy, valid_category
from alfred.knowledge.extract import extract
from alfred.memory.embeddings import Embedder, to_blob

log = logging.getLogger("alfred.knowledge.library")


@dataclass(frozen=True)
class DocumentInfo:
    id: int
    title: str
    path: str
    category: str
    pages: int
    chunks: int
    scanned_pages: int


@dataclass(frozen=True)
class IngestResult:
    status: str            # added | already_present | empty
    document: DocumentInfo | None
    message: str


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Library:
    def __init__(self, conn: sqlite3.Connection, embedder: Embedder) -> None:
        self.conn = conn
        self.embedder = embedder
        self._lock = threading.RLock()

    def ingest(self, path: Path, category: str | None = None, target_words: int = 170,
               overlap_words: int = 30, batch: int = 32) -> IngestResult:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = _sha256(path)
        with self._lock:
            row = self.conn.execute("SELECT id FROM documents WHERE sha256 = ?", (digest,)).fetchone()
            if row:
                return IngestResult("already_present", self.get(row["id"]),
                                    f"That file is already in the library as document {row['id']}.")
            if category is not None and not valid_category(category):
                raise ValueError(f"unknown category {category!r}")

            extracted = extract(path)
            chunks = chunk_pages(extracted.pages, target_words, overlap_words)
            if not chunks:
                return IngestResult("empty", None, "No readable text found (scanned images need OCR, not supported yet).")

            sample = " ".join(p.text for p in extracted.pages[:30])
            auto_category, _ = classify(sample)
            cat = category or auto_category

            vectors = self.embedder.embed([c.text for c in chunks]) if batch else None
            cur = self.conn.execute(
                "INSERT INTO documents(title, path, sha256, category, pages, chunks, scanned_pages) VALUES (?,?,?,?,?,?,?)",
                (extracted.title, str(path), digest, cat, len(extracted.pages), len(chunks), extracted.scanned_pages))
            doc_id = int(cur.lastrowid)
            self.conn.executemany(
                "INSERT INTO chunks(document_id, chunk_index, page_start, page_end, section, text, embedding) VALUES (?,?,?,?,?,?,?)",
                [(doc_id, c.index, c.page_start, c.page_end, c.section, c.text, to_blob(vectors[i]))
                 for i, c in enumerate(chunks)])
            self.conn.commit()
            info = self.get(doc_id)
            log.info("ingested %s: %d pages, %d chunks, category=%s", path.name, info.pages, info.chunks, cat)
            return IngestResult("added", info, f"Added '{info.title}' as document {doc_id} ({info.pages} pages, {info.chunks} passages, category {cat}).")

    def get(self, doc_id: int) -> DocumentInfo | None:
        r = self.conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return _info(r) if r else None

    def list(self) -> list[DocumentInfo]:
        return [_info(r) for r in self.conn.execute("SELECT * FROM documents ORDER BY id").fetchall()]

    def remove(self, doc_id: int) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self.conn.commit()
            return cur.rowcount > 0

    def categories_summary(self) -> dict[str, int]:
        out = {}
        for r in self.conn.execute("SELECT category, COUNT(*) AS n FROM documents GROUP BY category"):
            out[r["category"]] = r["n"]
        return out


def _info(r: sqlite3.Row) -> DocumentInfo:
    return DocumentInfo(r["id"], r["title"], r["path"], r["category"], r["pages"], r["chunks"], r["scanned_pages"])
