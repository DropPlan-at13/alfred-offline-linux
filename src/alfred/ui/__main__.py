"""Start the ALFRED desktop window: python -m alfred.ui [--no-mic]"""
from __future__ import annotations

import argparse
import logging
import sys

from PySide6.QtWidgets import QApplication

from alfred.config.settings import load_settings
from alfred.logging_.setup import setup_logging
from alfred.ui.bridge import Bridge
from alfred.ui.window import Window


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alfred-ui")
    parser.add_argument("--no-mic", action="store_true", help="typing only (no microphone)")
    args = parser.parse_args(argv)
    settings = load_settings()
    setup_logging(settings.logging.level, settings.resolve(settings.logging.file))
    app = QApplication(sys.argv[:1])
    app.setApplicationName("ALFRED")
    bridge = Bridge(settings, use_mic=not args.no_mic)
    window = Window(bridge, use_mic=not args.no_mic)
    app.aboutToQuit.connect(bridge.shutdown)
    window.show()
    bridge.start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
