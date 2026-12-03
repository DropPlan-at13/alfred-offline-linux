"""Opens the memory database and the embedding model for the front-ends."""
from __future__ import annotations

import logging

from alfred.memory.db import connect
from alfred.memory.embeddings import Embedder
from alfred.memory.store import MemoryStore

log = logging.getLogger("alfred.memory.setup")


def open_memory(settings) -> MemoryStore:
    m = settings.memory
    conn = connect(settings.resolve(m.db_path))
    embedder = Embedder(settings.resolve(m.embedding_dir))
    try:
        embedder.load()
    except Exception as exc:  # memory still works, keyword search only
        log.warning("semantic memory disabled: %s", exc)
        embedder = None
    return MemoryStore(conn, embedder, m.duplicate_threshold, m.retrieval_threshold)
