"""Knowledge library with the real embedding model and generated PDFs of known content.
Each PDF has a known fact on a known page, so retrieval and citations can be checked exactly."""
from pathlib import Path

import pymupdf
import pytest

from tests.conftest import requires_voice_models  # noqa: F401  (keeps conftest fixtures loaded)
from alfred.core.assistant import Assistant
from alfred.core.brain import Brain
from alfred.knowledge.library import Library
from alfred.knowledge.retrieve import Retriever
from alfred.llm.base import GenerationParams
from alfred.memory.db import connect
from alfred.memory.embeddings import Embedder
from alfred.memory.store import MemoryStore

EMB = Path(__file__).resolve().parents[2] / "data" / "models" / "embed" / "bge-small-en-v1.5"
pytestmark = pytest.mark.skipif(not (EMB / "model_quantized.onnx").exists(),
                                reason="embedding model not downloaded")

PID_PAGES = [
    "Chapter 1 Introduction\nA PID controller combines proportional, integral and derivative action.",
    "The integral term accumulates the tracking error over time. Its main job is to remove the steady-state "
    "error that a pure proportional controller leaves behind.",
]
OPAMP_PAGES = [
    "Operational amplifiers\nAn ideal op-amp has infinite open-loop gain and draws no input current. "
    "With negative feedback the inverting amplifier gain equals minus the ratio of the feedback resistor to the input resistor.",
]
ROBOT_PAGES = [
    "Manipulator kinematics\nInverse kinematics computes the joint angles that place the end effector at a "
    "desired position and orientation.",
]


def make_pdf(path: Path, pages: list[str]) -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(60, 60, 540, 780), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture(scope="module")
def library_stack(tmp_path_factory):
    d = tmp_path_factory.mktemp("lib")
    emb = Embedder(EMB)
    emb.load()
    conn = connect(d / "alfred.db")
    lib = Library(conn, emb)
    ret = Retriever(conn, emb, min_similarity=0.45)
    docs = {
        "pid": make_pdf(d / "pid_control.pdf", PID_PAGES),
        "opamp": make_pdf(d / "opamp.pdf", OPAMP_PAGES),
        "robot": make_pdf(d / "robot.pdf", ROBOT_PAGES),
    }
    ids = {k: lib.ingest(p).document.id for k, p in docs.items()}
    return {"conn": conn, "lib": lib, "ret": ret, "ids": ids, "dir": d, "docs": docs}


def test_ingest_assigns_categories(library_stack):
    docs = {d.title: d for d in library_stack["lib"].list()}
    assert docs["pid_control"].category == "electrical"   # pid controller / control system
    assert docs["opamp"].category == "electronics"
    assert docs["robot"].category == "robotics"


def test_same_file_is_not_ingested_twice(library_stack):
    r = library_stack["lib"].ingest(library_stack["docs"]["opamp"])
    assert r.status == "already_present"
    assert len(library_stack["lib"].list()) == 3


def test_question_recalls_the_right_page(library_stack):
    """Recall@3: the passage that answers the question is among the top three (both PID pages
    are close in meaning, so the exact order is not asserted)."""
    hits = library_stack["ret"].search("What does the integral term do in a PID controller?", k=3)
    pages = {(h.title, h.page_start) for h in hits}
    assert ("pid_control", 2) in pages
    assert library_stack["ret"].found(hits)


def test_paraphrased_question_finds_op_amp_page(library_stack):
    hits = library_stack["ret"].search("gain of an inverting amplifier with negative feedback", k=3)
    assert hits[0].title == "opamp" and hits[0].page_start == 1


def test_unrelated_question_is_not_found(library_stack):
    hits = library_stack["ret"].search("banana bread recipe with walnuts and cinnamon", k=3)
    assert not library_stack["ret"].found(hits)


def test_category_filter(library_stack):
    hits = library_stack["ret"].search("controller", k=5, category="robotics")
    assert all(h.category == "robotics" for h in hits)


def test_remove_document_removes_its_passages(tmp_path):
    emb = Embedder(EMB); emb.load()
    conn = connect(tmp_path / "r.db")
    lib = Library(conn, emb)
    doc = lib.ingest(make_pdf(tmp_path / "x.pdf", OPAMP_PAGES)).document
    assert lib.remove(doc.id) is True
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 0


class RecordingLLM:
    name = "rec"

    def __init__(self):
        self.seen = []

    def stream(self, messages, params):
        self.seen.append(messages)
        yield "The integral term removes steady-state error [S1]."


def _brain(library_stack, tmp_path):
    memory = MemoryStore(connect(tmp_path / "m.db"), None)
    llm = RecordingLLM()
    brain = Brain(Assistant(llm, "sys", GenerationParams()), memory, "text",
                  library=library_stack["lib"], retriever=library_stack["ret"], top_k=3)
    return brain, llm


def test_answer_is_grounded_and_cited(library_stack, tmp_path):
    brain, llm = _brain(library_stack, tmp_path)
    "".join(brain.respond("What does the integral term do in a PID controller?"))
    system = llm.seen[-1][0].content
    assert "[S1]" in system and "[S2]" in system
    assert "Cite the passages" in system
    assert "pid_control, p. 2" in brain.last_footer and brain.last_footer.startswith("Sources: [S1]")


def test_unknown_question_is_labelled_general_knowledge(library_stack, tmp_path):
    brain, llm = _brain(library_stack, tmp_path)
    "".join(brain.respond("What is the recipe for banana bread with walnuts?"))
    system = llm.seen[-1][0].content
    assert "[S1]" not in system and "general knowledge" in system
    assert brain.last_footer.startswith("Not found in your library")


def test_library_search_command_needs_no_llm(library_stack, tmp_path):
    brain, llm = _brain(library_stack, tmp_path)
    reply = "".join(brain.respond("search my library for inverse kinematics"))
    assert "robot" in reply and "p. 1" in reply
    assert llm.seen == []
    listing = "".join(brain.respond("what documents do I have"))
    assert "pid_control" in listing and "opamp" in listing
