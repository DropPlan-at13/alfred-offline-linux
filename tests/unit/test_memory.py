import hashlib
import sqlite3

import numpy as np
import pytest

from alfred.core.assistant import Assistant
from alfred.core.brain import Brain
from alfred.llm.base import GenerationParams
from alfred.memory import commands
from alfred.memory.db import SCHEMA_VERSION, connect
from alfred.memory.sensitive import sensitive_reason
from alfred.memory.store import MemoryStore


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: similar wording gives similar vectors."""

    def embed(self, texts):
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 384] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


@pytest.fixture
def store(tmp_path):
    conn = connect(tmp_path / "m.db")
    return MemoryStore(conn, FakeEmbedder(), duplicate_threshold=0.93, retrieval_threshold=0.3)


def test_schema_version_and_idempotent_open(tmp_path):
    c1 = connect(tmp_path / "m.db")
    assert c1.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    c1.close()
    connect(tmp_path / "m.db").close()  # reopening must not fail


def test_schema_refuses_newer_database(tmp_path):
    path = tmp_path / "m.db"
    c = sqlite3.connect(path)
    c.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    c.commit(); c.close()
    with pytest.raises(RuntimeError, match="newer"):
        connect(path)


def test_add_and_list_fact_with_provenance(store):
    r = store.add_fact("My name is Kishore")
    assert r.status == "added"
    facts = store.list_facts()
    assert [f.text for f in facts] == ["My name is Kishore"]
    assert facts[0].provenance == "user_stated"


def test_exact_duplicate_is_merged(store):
    store.add_fact("I use Ubuntu 22.04")
    r = store.add_fact("i use ubuntu 22.04!")
    assert r.status == "duplicate"
    assert len(store.list_facts()) == 1


def test_near_duplicate_merged_only_above_threshold(tmp_path):
    # Bag-of-words cosine between these two is about 0.91: not merged at 0.93, merged at 0.85.
    strict = MemoryStore(connect(tmp_path / "a.db"), FakeEmbedder(), 0.93, 0.3)
    strict.add_fact("I prefer Python for scripting")
    assert strict.add_fact("I prefer Python for scripting tasks").status == "added"
    loose = MemoryStore(connect(tmp_path / "b.db"), FakeEmbedder(), 0.85, 0.3)
    loose.add_fact("I prefer Python for scripting")
    assert loose.add_fact("I prefer Python for scripting tasks").status == "duplicate"


def test_provenance_upgrades_but_never_downgrades(store):
    store.add_fact("I study GATE", provenance="inferred")
    r = store.add_fact("I study GATE", provenance="user_stated")
    assert r.status == "updated"
    assert store.list_facts()[0].provenance == "user_stated"
    r = store.add_fact("I study GATE", provenance="inferred")
    assert store.list_facts()[0].provenance == "user_stated"


@pytest.mark.parametrize("secret", [
    "my password is hunter2",
    "my api key is sk-abc123",
    "my card number is 4111 1111 1111 1111",
    "the token is ghp_0123456789abcdefghijklmnop",
    "-----BEGIN RSA PRIVATE KEY-----",
    "my cvv is 123",
])
def test_sensitive_content_is_refused(store, secret):
    r = store.add_fact(secret)
    assert r.status == "refused"
    assert store.list_facts() == []
    assert any(row["action"] == "refuse_sensitive" for row in store.audit())


def test_ordinary_text_is_not_sensitive():
    assert sensitive_reason("I have a PID controller on my desk") is None
    assert sensitive_reason("My favourite language is Python") is None


def test_delete_fact_and_audit(store):
    fid = store.add_fact("I work on ROS2").fact_id
    assert store.delete_fact(fid) is True
    assert store.delete_fact(fid) is False
    actions = [row["action"] for row in store.audit()]
    assert "add" in actions and "delete" in actions


def test_clear_all(store):
    store.add_fact("one fact here")
    store.add_fact("another fact there")
    store.clear_all()
    assert store.list_facts() == []


def test_message_search_finds_past_conversation(store):
    conv = store.start_conversation("text")
    store.add_message(conv, "user", "How does an op-amp integrator work?")
    store.add_message(conv, "assistant", "It integrates the input voltage over time.")
    rows = store.search_messages("integrator")
    assert len(rows) == 1 and rows[0]["role"] == "user"
    assert store.search_messages("") == []


def test_retrieve_facts_relevant_only(store):
    store.add_fact("I prefer Python for scripting")
    store.add_fact("My garden has tomatoes")
    hits = store.retrieve_facts("what language do I prefer for scripting")
    assert hits and "Python" in hits[0].text
    assert all("tomatoes" not in h.text for h in hits)


# --- commands -----------------------------------------------------------------------------
@pytest.mark.parametrize("text, kind", [
    ("remember that my name is Kishore", "remember"),
    ("Remember my favourite language is Python.", "remember"),
    ("note that I study control systems", "remember"),
    ("forget fact 4", "forget"),
    ("forget 4", "forget"),
    ("what do you remember?", "list"),
    ("search my conversations for integrator", "search"),
    ("what is the capital of France", None),
    ("remember when we talked about PID", None),  # a question about the past, not a fact
    ("remember to buy solder", None),
])
def test_command_parsing(text, kind):
    cmd = commands.parse(text)
    assert (cmd.kind if cmd else None) == kind


def test_forget_parses_id():
    assert commands.parse("forget fact 12").fact_id == 12


# --- brain: memory wired into the conversation ---------------------------------------------
class RecordingLLM:
    name = "recording"

    def __init__(self):
        self.seen = []

    def stream(self, messages, params):
        self.seen.append(messages)
        yield "Understood."


def make_brain(tmp_path):
    store = MemoryStore(connect(tmp_path / "b.db"), FakeEmbedder(), 0.93, 0.3)
    llm = RecordingLLM()
    assistant = Assistant(llm, "sys", GenerationParams())
    return Brain(assistant, store), llm, store


def test_brain_remember_list_forget_without_llm(tmp_path):
    brain, llm, store = make_brain(tmp_path)
    reply = "".join(brain.respond("remember that I prefer Python"))
    assert "fact" in reply.lower()
    assert llm.seen == []  # commands never reach the model
    listed = "".join(brain.respond("what do you remember"))
    assert "prefer Python" in listed
    fid = store.list_facts()[0].id
    assert "Deleted" in "".join(brain.respond(f"forget fact {fid}"))
    assert store.list_facts() == []


def test_brain_injects_relevant_facts_into_prompt(tmp_path):
    brain, llm, store = make_brain(tmp_path)
    store.add_fact("I prefer Python for scripting")
    "".join(brain.respond("which language should I use for scripting"))
    system = llm.seen[-1][0].content
    assert "Known facts about the user" in system and "Python" in system


def test_brain_persists_both_sides_of_a_turn(tmp_path):
    brain, llm, store = make_brain(tmp_path)
    "".join(brain.respond("hello there"))
    rows = store.conn.execute("SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id",
                              (brain.conversation_id,)).fetchall()
    assert [r["role"] for r in rows] == ["user", "assistant"]
    assert rows[1]["content"] == "Understood."


def test_brain_marks_interrupted_reply(tmp_path):
    brain, llm, store = make_brain(tmp_path)

    class Long(RecordingLLM):
        def stream(self, messages, params):
            yield "partial "
            yield "more"

    brain.assistant.llm = Long()
    gen = brain.respond("tell me a long story")
    next(gen)
    gen.close()
    row = store.conn.execute("SELECT content, interrupted FROM messages WHERE role='assistant'").fetchone()
    assert row["interrupted"] == 1 and row["content"].startswith("partial")
