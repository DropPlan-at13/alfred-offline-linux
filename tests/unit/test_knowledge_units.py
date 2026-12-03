from pathlib import Path

import pytest

from alfred.knowledge.chunk import chunk_pages
from alfred.knowledge.classify import classify
from alfred.knowledge.extract import Page, extract


def test_chunks_never_cross_pages_and_keep_overlap_within_a_page():
    pages = [Page(1, " ".join(f"a{i}" for i in range(300))), Page(2, " ".join(f"b{i}" for i in range(100)))]
    cs = chunk_pages(pages, target_words=170, overlap_words=30)
    assert [(c.page_start, c.page_end) for c in cs] == [(1, 1), (1, 1), (2, 2)]
    # overlap inside page 1: the start of chunk 1 repeats the end of chunk 0
    assert cs[1].text.split()[:30] == cs[0].text.split()[-30:]
    # no overlap is carried onto page 2
    assert cs[2].text.split()[0] == "b0"


def test_chunk_size_respects_embedding_window():
    pages = [Page(1, " ".join(f"w{i}" for i in range(1000)))]
    cs = chunk_pages(pages)
    assert all(len(c.text.split()) <= 170 for c in cs)


def test_headings_become_sections():
    text = "1. Introduction\nThe integral term removes steady-state error from the loop output.\n"
    cs = chunk_pages([Page(3, text)])
    assert cs[0].section == "1. Introduction" and cs[0].page_start == 3


def test_empty_pages_produce_no_chunks():
    assert chunk_pages([Page(1, "   \n  ")]) == []


def test_overlap_must_be_smaller_than_target():
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "x y z")], target_words=10, overlap_words=10)


def test_classify_picks_strongest_category():
    cat, counts = classify("The op-amp feeds a transistor and the mosfet drives the circuit amplifier.")
    assert cat == "electronics" and counts["electronics"] >= 3


def test_classify_no_keywords_is_general():
    assert classify("Lorem ipsum dolor sit amet")[0] == "general"


def test_extract_text_file(tmp_path: Path):
    f = tmp_path / "notes.md"
    f.write_text("# Notes\nSome content.", encoding="utf-8")
    ex = extract(f)
    assert ex.title == "notes" and len(ex.pages) == 1 and "Some content" in ex.pages[0].text


def test_extract_rejects_unknown_type(tmp_path: Path):
    f = tmp_path / "data.xlsx"
    f.write_bytes(b"x")
    with pytest.raises(ValueError, match="unsupported"):
        extract(f)
