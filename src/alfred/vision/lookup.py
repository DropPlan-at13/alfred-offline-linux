"""Open-web lookup for a recognised label, using Wikipedia's public API.

Only the label text is sent. The request is made with the standard library and times out."""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from urllib.parse import quote, urlencode

USER_AGENT = "ALFRED-local-assistant/0.2 (personal offline-first tool)"
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class PageInfo:
    title: str
    summary: str
    url: str


class LookupError_(OSError):
    """The lookup could not be completed (offline, timeout, bad response)."""


def _get_json(url: str, timeout: float) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise LookupError_(str(exc)) from exc


def first_sentences(text: str, n: int = 2) -> str:
    return " ".join(_SENTENCE.split(text.strip())[:n])


def lookup(query: str, lang: str = "en", limit: int = 2, timeout: float = 6.0) -> list[PageInfo]:
    query = query.strip()
    if not query:
        return []
    base = f"https://{lang}.wikipedia.org"
    params = urlencode({"action": "opensearch", "search": query, "limit": limit,
                        "namespace": 0, "format": "json"})
    data = _get_json(f"{base}/w/api.php?{params}", timeout)
    try:
        _, titles, _, urls = data
    except (TypeError, ValueError) as exc:
        raise LookupError_("unexpected response from Wikipedia") from exc

    pages: list[PageInfo] = []
    for title, url in zip(titles, urls):
        if not str(url).startswith("https://"):
            continue
        summary = ""
        try:
            d = _get_json(f"{base}/api/rest_v1/page/summary/{quote(str(title).replace(' ', '_'), safe='')}",
                          timeout)
            if d.get("type") == "disambiguation":
                continue  # a list of meanings, not a description of the thing in front of the camera
            summary = first_sentences(" ".join(str(d.get("extract", "")).split()))
            url = d.get("content_urls", {}).get("desktop", {}).get("page", url)
        except LookupError_:
            pass  # keep the search result even if its summary cannot be fetched
        if str(url).startswith("https://"):
            pages.append(PageInfo(str(title), summary, str(url)))
    return pages
