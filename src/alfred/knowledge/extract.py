"""Text extraction: PDF (PyMuPDF, page by page) and plain text / Markdown."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class Page:
    number: int          # 1-based; for text files this is always 1
    text: str


@dataclass(frozen=True)
class Extracted:
    title: str
    pages: list[Page]
    scanned_pages: int   # pages with almost no text layer (scanned images need OCR, not supported yet)


def extract(path: Path) -> Extracted:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type {suffix!r}; supported: {sorted(SUPPORTED)}")
    if suffix == ".pdf":
        return _extract_pdf(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return Extracted(title=path.stem, pages=[Page(1, text)], scanned_pages=0)


def _extract_pdf(path: Path) -> Extracted:
    import pymupdf

    pages: list[Page] = []
    scanned = 0
    with pymupdf.open(str(path)) as doc:
        title = (doc.metadata or {}).get("title") or path.stem
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if len(text.strip()) < 20:
                scanned += 1
            pages.append(Page(i, text))
    return Extracted(title=title.strip() or path.stem, pages=pages, scanned_pages=scanned)
