"""Host resource snapshot read directly from /proc (no extra dependency).

Used to enforce the RAM budget before loading a model and to warn when the
desktop is running low on memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResourceSnapshot:
    mem_total_gb: float
    mem_available_gb: float
    swap_total_gb: float
    swap_free_gb: float
    load_1min: float
    cpu_count: int

    @property
    def swap_used_gb(self) -> float:
        return self.swap_total_gb - self.swap_free_gb


def _meminfo_kb(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            out[parts[0][:-1]] = int(parts[1])  # values are in kB
    return out


def snapshot(proc: Path = Path("/proc")) -> ResourceSnapshot:
    kb = 1024 * 1024  # kB -> GiB
    mem = _meminfo_kb((proc / "meminfo").read_text())
    load = float((proc / "loadavg").read_text().split()[0])
    import os

    return ResourceSnapshot(
        mem_total_gb=mem["MemTotal"] / kb,
        mem_available_gb=mem["MemAvailable"] / kb,
        swap_total_gb=mem.get("SwapTotal", 0) / kb,
        swap_free_gb=mem.get("SwapFree", 0) / kb,
        load_1min=load,
        cpu_count=os.cpu_count() or 1,
    )


def check_model_fits(model_size_gb: float, budget_gb: float, snap: ResourceSnapshot) -> tuple[bool, str]:
    """Return (ok, reason). Refuses a load that would exceed the budget or the free RAM."""
    if model_size_gb > budget_gb:
        return False, f"model needs ~{model_size_gb:.2f} GB, exceeds budget {budget_gb:.2f} GB"
    if model_size_gb > snap.mem_available_gb:
        return False, (
            f"model needs ~{model_size_gb:.2f} GB but only {snap.mem_available_gb:.2f} GB "
            "is available system-wide"
        )
    return True, "ok"
