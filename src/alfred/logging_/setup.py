"""Logging setup: console (WARNING+ by default) plus a rotating-free append file in data/logs."""
from __future__ import annotations

import logging
from pathlib import Path


def setup_logging(level: str, file_path: Path, console_level: str = "WARNING") -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("alfred")
    root.handlers.clear()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    fh = logging.FileHandler(file_path, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(getattr(logging, console_level.upper(), logging.WARNING))
    ch.setFormatter(fmt)
    root.addHandler(ch)
    root.propagate = False
