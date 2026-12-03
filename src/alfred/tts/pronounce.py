"""Pronunciation dictionary: rewrites technical terms before synthesis (YAML: term -> spoken form)."""
from __future__ import annotations

import re
from pathlib import Path

import yaml


class PronunciationDictionary:
    def __init__(self, mapping: dict[str, str] | None = None) -> None:
        self._rules: list[tuple[re.Pattern, str]] = []
        for term, spoken in (mapping or {}).items():
            pattern = re.compile(rf"(?<![\w.]){re.escape(term)}(?![\w])")
            self._rules.append((pattern, spoken))

    @classmethod
    def from_file(cls, path: Path) -> "PronunciationDictionary":
        if not Path(path).is_file():
            return cls()
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls({str(k): str(v) for k, v in data.items()})

    def apply(self, text: str) -> str:
        for pattern, spoken in self._rules:
            text = pattern.sub(spoken, text)
        return text
