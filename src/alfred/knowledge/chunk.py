"""Page-aware chunking. Chunks never cross a page boundary, so every citation points at the
exact page(s) its text came from. Overlap is kept within a page to preserve context. Target size
is kept below the embedding model's 256-token window (about 170 words) so no chunk is truncated."""
from __future__ import annotations

import re
from dataclasses import dataclass

from alfred.knowledge.extract import Page

_HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z][\w ,:'()-]{2,80}|(?:CHAPTER|Chapter|SECTION|Section)\s+\w+.*|[A-Z][A-Z0-9 ,:'()-]{4,80})$")


@dataclass(frozen=True)
class Chunk:
    text: str
    page_start: int
    page_end: int
    section: str
    index: int


def _is_heading(line: str) -> bool:
    line = line.strip()
    return 3 <= len(line) <= 90 and not line.endswith(".") and bool(_HEADING.match(line))


def chunk_pages(pages: list[Page], target_words: int = 170, overlap_words: int = 30) -> list[Chunk]:
    if overlap_words >= target_words:
        raise ValueError("overlap must be smaller than the target size")
    chunks: list[Chunk] = []
    section = ""
    words: list[str] = []
    fresh = 0                     # words added since the last chunk was emitted
    page_no = 0

    def emit(carry_over: bool) -> None:
        nonlocal words, fresh
        if fresh and words:
            chunks.append(Chunk(" ".join(words), page_no_start, page_no, section, len(chunks)))
        words = words[-overlap_words:] if (carry_over and overlap_words) else []
        fresh = 0

    page_no_start = 0
    for page in pages:
        # a new page starts a new chunk: citations stay on the page they came from
        if fresh:
            emit(carry_over=False)
        page_no_start = page.number
        page_no = page.number
        for raw in page.text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if _is_heading(line):
                section = line
                continue
            for w in line.split():
                words.append(w)
                fresh += 1
                if len(words) >= target_words:
                    emit(carry_over=True)
                    page_no_start = page.number
    if fresh:
        emit(carry_over=False)
    return chunks
