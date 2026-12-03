"""Assign a document to a knowledge category by keyword frequency (transparent and testable).
The user can always override the category at ingest time."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

TAXONOMY_PATH = Path(__file__).with_name("taxonomy.yaml")


@lru_cache(maxsize=1)
def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict[str, dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def classify(text: str, taxonomy: dict[str, dict] | None = None) -> tuple[str, dict[str, int]]:
    """Return (category, hit counts per category). Ties and no-hits give 'general'."""
    taxonomy = taxonomy or load_taxonomy()
    lowered = text.lower()
    counts: dict[str, int] = {}
    for cat, spec in taxonomy.items():
        if cat == "general":
            continue
        counts[cat] = sum(len(re.findall(rf"\b{re.escape(kw)}\b", lowered)) for kw in spec.get("keywords", []))
    best = max(counts.items(), key=lambda kv: kv[1]) if counts else (None, 0)
    if best[0] is None or best[1] == 0:
        return "general", counts
    top = [c for c, n in counts.items() if n == best[1]]
    return (best[0] if len(top) == 1 else "general"), counts


def valid_category(name: str, taxonomy: dict[str, dict] | None = None) -> bool:
    return name in (taxonomy or load_taxonomy())
