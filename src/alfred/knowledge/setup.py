"""Opens memory, library and retriever on one database and one shared embedding model."""
from __future__ import annotations

import logging

from alfred.knowledge.library import Library
from alfred.knowledge.retrieve import Retriever
from alfred.memory.db import connect
from alfred.memory.embeddings import Embedder
from alfred.memory.store import MemoryStore

log = logging.getLogger("alfred.knowledge.setup")


def open_stack(settings):
    """Return (memory, library, retriever). Library and retriever are None without embeddings."""
    m, lib = settings.memory, settings.library
    conn = connect(settings.resolve(m.db_path))
    embedder = Embedder(settings.resolve(m.embedding_dir))
    try:
        embedder.load()
    except Exception as exc:
        log.warning("semantic search disabled: %s", exc)
        embedder = None
    memory = MemoryStore(conn, embedder, m.duplicate_threshold, m.retrieval_threshold)
    if embedder is None:
        return memory, None, None
    library = Library(conn, embedder)
    retriever = Retriever(conn, embedder, min_similarity=lib.min_similarity)
    return memory, library, retriever
