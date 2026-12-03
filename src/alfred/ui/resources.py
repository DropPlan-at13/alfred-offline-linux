"""Resources for a question: which topics it touches, which web search pages to offer, and how to
open a link in Chrome or Brave. Opening is always a direct user action from the UI. Nothing here
runs on the model's say-so, and no shell is used."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

import yaml

RESOURCES_PATH = Path(__file__).resolve().parents[3] / "config" / "resources.yaml"

BROWSERS = {
    "chrome": ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"],
    "brave": ["brave-browser", "brave"],
}


@dataclass(frozen=True)
class WebLink:
    name: str
    url: str
    topic: str


def load_config(path: Path = RESOURCES_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def topics_for(question: str, config: dict | None = None) -> list[str]:
    """Topics whose keywords occur in the question, most matches first. Empty if none match."""
    config = config or load_config()
    lowered = question.lower()
    scores = {}
    for topic, spec in config["topics"].items():
        n = sum(len(re.findall(rf"\b{re.escape(kw)}", lowered)) for kw in spec.get("keywords", []))
        if n:
            scores[topic] = n
    return [t for t, _ in sorted(scores.items(), key=lambda kv: -kv[1])]


def links_for(question: str, config: dict | None = None) -> list[WebLink]:
    """Search links for the question, grouped by topic. Falls back to general search when no topic
    matches. Duplicate URLs are removed."""
    config = config or load_config()
    topics = topics_for(question, config) or ["general"]
    q = quote_plus(question.strip())
    seen: set[str] = set()
    out: list[WebLink] = []
    for topic in topics:
        spec = config["topics"][topic] if topic != "general" else config["general"]
        for link in spec["links"]:
            url = link["url"].replace("{q}", q)
            if url not in seen:
                seen.add(url)
                out.append(WebLink(link["name"], url, topic))
    return out


def find_browser(browser: str) -> str | None:
    for exe in BROWSERS.get(browser, []):
        path = shutil.which(exe)
        if path:
            return path
    return None


def browser_command(browser: str, url: str) -> list[str] | None:
    """argv to open url in the chosen browser, or None if that browser is not installed."""
    exe = find_browser(browser)
    return [exe, url] if exe else None


def open_in_browser(browser: str, url: str, launch=subprocess.Popen) -> tuple[bool, str]:
    """Open url in Chrome or Brave. Returns (ok, message). Never uses a shell."""
    if not url.startswith("https://"):
        return False, "Refusing to open a non-https link."
    argv = browser_command(browser, url)
    if argv is None:
        return False, f"{browser.capitalize()} is not installed on this computer."
    launch(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return True, f"Opened in {browser.capitalize()}."
