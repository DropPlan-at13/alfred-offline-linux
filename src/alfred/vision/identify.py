"""Put it together: classify a frame, decide how confident we are, and look it up if allowed."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from alfred.ui.resources import WebLink, links_for
from alfred.vision.classify import Classifier, Prediction
from alfred.vision.lookup import LookupError_, PageInfo, lookup


@dataclass
class Sighting:
    predictions: list[Prediction]
    confident: bool
    pages: list[PageInfo] = field(default_factory=list)
    searched: str | None = None     # exactly what was sent online, or None if nothing was sent
    links: list[WebLink] = field(default_factory=list)
    note: str = ""                  # e.g. offline or not confident

    @property
    def best(self) -> Prediction:
        return self.predictions[0]


def identify_frame(bgr: np.ndarray, classifier: Classifier, *, min_confidence: float,
                   online: bool, lang: str = "en", timeout: float = 6.0,
                   lookup_fn=None) -> Sighting:
    predictions = classifier.classify(bgr)
    best = predictions[0]
    confident = best.probability >= min_confidence
    sighting = Sighting(predictions=predictions, confident=confident)
    # Search links are only links; nothing is requested until the user clicks one.
    sighting.links = links_for(best.label)
    if not confident:
        sighting.note = "Not sure what this is. Try a closer, well-lit view, or use the search links."
        return sighting
    if not online:
        sighting.note = "Online lookup is off, so only the search links are shown."
        return sighting
    sighting.searched = best.label
    try:
        fetch = lookup_fn or lookup
        sighting.pages = fetch(best.label, lang=lang, timeout=timeout)
        if not sighting.pages:
            sighting.note = "No Wikipedia page found for that label."
    except LookupError_:
        sighting.searched = None
        sighting.note = "Could not reach Wikipedia (offline?). Showing search links only."
    return sighting
