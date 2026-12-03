"""Recognise questions about what is in front of the camera ("what am I showing?").

Deliberately narrow: a library question such as "what is the integral term in this paper" must
not be treated as a camera question."""
from __future__ import annotations

import re

_PATTERNS = [
    r"\bwhat\s+(is|was)\s+(this|that|it)\b\s*(thing|object|item|one)?\s*\??$",
    r"\bwhat\b.{0,25}\b(am i|i'?m|im|i am)\s+(showing|holding|pointing at|looking at)\b",
    r"\b(guess|identify|recognise|recognize|name)\s+(what|this|that|it|the (object|thing|item|image|picture))\b",
    r"\bcan you (see|guess|identify|tell)\b.{0,40}\b(this|that|it|what|image|picture|object|showing|holding)\b",
    r"\bwhat(\s+is|'s|s)\s+(in front of|in view|in the camera|on camera)\b",
    r"\bwhat (is|am i) (that|this) (in|on) (my|the) (camera|hand|desk)\b",
]
_RE = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]


def is_vision_question(text: str) -> bool:
    text = text.strip()
    return bool(text) and any(r.search(text) for r in _RE)
