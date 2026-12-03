from pathlib import Path

import pytest

from alfred.config.settings import load_settings


def test_default_config_loads():
    s = load_settings()
    assert s.llm.backend == "llamacpp"
    assert s.llm.n_threads >= 1
    assert s.resources.max_ram_gb > 0


def test_unknown_key_rejected(tmp_path: Path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("llm:\n  temperatur: 0.5\n")
    with pytest.raises(ValueError, match="Unknown key"):
        load_settings(cfg)


def test_unknown_section_rejected(tmp_path: Path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("gpu:\n  enabled: true\n")
    with pytest.raises(ValueError, match="Unknown top-level"):
        load_settings(cfg)


def test_missing_section_uses_defaults(tmp_path: Path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("llm:\n  n_threads: 2\n")
    s = load_settings(cfg)
    assert s.llm.n_threads == 2
    assert s.resources.max_ram_gb == 6.0
