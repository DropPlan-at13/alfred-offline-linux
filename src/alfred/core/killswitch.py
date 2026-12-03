"""Global stop flag. Set by the "alfred stop" phrase or the GUI; checked between tokens and sentences."""
from __future__ import annotations

import logging
import threading

log = logging.getLogger("alfred.core.killswitch")


class KillSwitch:
    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def triggered(self) -> bool:
        return self._event.is_set()

    def trigger(self, reason: str = "stop") -> None:
        if not self._event.is_set():
            log.info("kill switch triggered: %s", reason)
        self._event.set()

    def reset(self) -> None:
        self._event.clear()
