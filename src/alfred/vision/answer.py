"""Turn a sighting into a short, speakable answer for chat and voice. Links stay in the window."""
from __future__ import annotations

import re

from alfred.vision.lookup import first_sentences


def spoken_answer(sighting) -> str:
    best = sighting.best
    pct = f"{best.probability:.0%}"
    if sighting.level == "confident":
        if sighting.pages:
            summary = first_sentences(sighting.pages[0].summary, 1)
            summary = re.sub(r"\s+", " ", summary).strip()[:220]
            return f"I think it's a {best.label}, {pct} sure. {summary} The sources are in the Resources panel."
        return (f"I think it's a {best.label}, {pct} sure. I couldn't look it up just now, "
                "so the search links are in the Resources panel.")
    if sighting.level == "maybe":
        alts = [p.label for p in sighting.predictions[1:2]]
        either = f"{best.label} or {alts[0]}" if alts else best.label
        return (f"It's probably a {either}, but I'm not sure. "
                "Check the search links in the Resources panel.")
    return ("I can't tell what it is. Capture again with the object filling the box, "
            "in good light.")
