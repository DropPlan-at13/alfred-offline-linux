"""Phase 1 hardware and environment report. Read-only. Run: .venv/bin/python scripts/check_hardware.py"""
from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alfred.core.resources import snapshot  # noqa: E402


def cpu_flags() -> set[str]:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return set()


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def main() -> None:
    snap = snapshot()
    flags = cpu_flags()
    root = Path(__file__).resolve().parents[1]
    disk = shutil.disk_usage(root)
    print("== ALFRED hardware report ==")
    print(f"OS           : {platform.platform()}")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"CPU          : {cpu_model()}  ({os.cpu_count()} logical CPUs)")
    print("SIMD         : " + ", ".join(f for f in ["avx2", "avx512f", "avx512_vnni", "fma"] if f in flags))
    print(f"RAM total    : {snap.mem_total_gb:.2f} GiB")
    print(f"RAM available: {snap.mem_available_gb:.2f} GiB")
    print(f"Swap         : {snap.swap_used_gb:.2f} / {snap.swap_total_gb:.2f} GiB used")
    print(f"Load (1 min) : {snap.load_1min:.2f}")
    print(f"Disk free    : {disk.free / 1024**3:.2f} GiB on {root}")
    print(f"GPU/CUDA     : not used (CPU-only design)")
    if snap.mem_available_gb < 6:
        print("NOTE: less than 6 GiB RAM available now; close heavy applications before large models.")
    if disk.free / 1024**3 < 5:
        print("NOTE: less than 5 GiB free disk; models and venv may not fit.")


if __name__ == "__main__":
    main()
