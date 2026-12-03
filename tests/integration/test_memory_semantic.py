"""Semantic memory with the real bge-small embedding model. Skipped if it is not downloaded."""
from pathlib import Path

import pytest

from alfred.memory.db import connect
from alfred.memory.embeddings import Embedder
from alfred.memory.store import MemoryStore

EMB = Path(__file__).resolve().parents[2] / "data" / "models" / "embed" / "bge-small-en-v1.5"
pytestmark = pytest.mark.skipif(not (EMB / "model_quantized.onnx").exists(),
                                reason="embedding model not downloaded (scripts/download_embedding_model.sh)")


@pytest.fixture
def store(tmp_path):
    emb = Embedder(EMB)
    emb.load()
    return MemoryStore(connect(tmp_path / "s.db"), emb, duplicate_threshold=0.93, retrieval_threshold=0.5)


def test_embeddings_are_normalised_and_meaningful():
    emb = Embedder(EMB)
    v = emb.embed(["I like Python", "I enjoy coding in Python", "My garden has tomatoes"])
    assert v.shape == (3, 384)
    assert abs(float((v ** 2).sum(axis=1)[0]) - 1.0) < 1e-3
    assert float(v[0] @ v[1]) > float(v[0] @ v[2])


def test_paraphrase_is_retrieved(store):
    store.add_fact("I prefer Python for scripting")
    store.add_fact("My garden has tomatoes and basil")
    hits = store.retrieve_facts("which programming language do I like to write scripts in")
    assert hits and "Python" in hits[0].text


def test_unrelated_query_retrieves_nothing(store):
    store.add_fact("I prefer Python for scripting")
    assert store.retrieve_facts("what is the boiling point of water on Everest") == []


def test_near_identical_fact_is_merged(store):
    store.add_fact("I use Ubuntu 22.04 on my laptop")
    r = store.add_fact("I use Ubuntu 22.04 on my laptop.")
    assert r.status == "duplicate"
    assert len(store.list_facts()) == 1
