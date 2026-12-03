"""Decide what a view shows, and whether to look it up.

Three levels, so a noisy guess is never presented as fact:
  confident  top guess is high AND clearly ahead of the second guess  -> named, looked up online
  maybe      top guess is plausible but not clear                    -> named as a guess, not looked up
  unknown    nothing stands out                                        -> "not sure", no guess shown
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from alfred.ui.resources import WebLink, links_for
from alfred.vision.classify import Prediction
from alfred.vision.lookup import LookupError_, PageInfo, lookup

# Defaults tuned for CLIP (open vocabulary, ~1200 labels, so probabilities are flat).
MIN_CONFIDENCE = 0.10     # top guess must reach this to count as confident
MAYBE_CONFIDENCE = 0.04   # below this there is no useful guess at all
MIN_RATIO = 1.30          # and the top guess must be at least 1.3x the second guess to be confident


@dataclass
class Sighting:
    predictions: list[Prediction]
    level: str                       # "confident" | "maybe" | "unknown"
    pages: list[PageInfo] = field(default_factory=list)
    searched: str | None = None      # exactly what was sent online, or None
    links: list[WebLink] = field(default_factory=list)
    note: str = ""

    @property
    def confident(self) -> bool:
        return self.level == "confident"

    @property
    def best(self) -> Prediction:
        return self.predictions[0]


def decide(predictions: list[Prediction], *, min_confidence: float = MIN_CONFIDENCE,
           maybe_confidence: float = MAYBE_CONFIDENCE, min_ratio: float = MIN_RATIO) -> str:
    best = predictions[0].probability
    second = predictions[1].probability if len(predictions) > 1 else 0.0
    if best >= min_confidence and best >= min_ratio * second:
        return "confident"
    if best >= maybe_confidence:
        return "maybe"
    return "unknown"


def sighting_from_predictions(predictions: list[Prediction], *, online: bool, lang: str = "en",
                              timeout: float = 6.0, lookup_fn=None,
                              min_confidence: float = MIN_CONFIDENCE,
                              maybe_confidence: float = MAYBE_CONFIDENCE,
                              min_ratio: float = MIN_RATIO) -> Sighting:
    level = decide(predictions, min_confidence=min_confidence,
                   maybe_confidence=maybe_confidence, min_ratio=min_ratio)
    sighting = Sighting(predictions=predictions, level=level)
    if level == "unknown":
        sighting.note = "Not sure what this is. Try a closer, well-lit view, or hold the object still."
        return sighting
    best = predictions[0].label
    sighting.links = links_for(best)     # search links are only links; nothing is requested yet
    if level == "maybe":
        sighting.note = "This is only a guess, so it is not looked up. Use the search links to check."
        return sighting
    if not online:
        sighting.note = "Online lookup is off, so only the search links are shown."
        return sighting
    sighting.searched = best
    fetch = lookup_fn or lookup
    try:
        sighting.pages = fetch(best, lang=lang, timeout=timeout)
        if not sighting.pages:
            sighting.note = "No Wikipedia page found for that label."
    except LookupError_:
        sighting.searched = None
        sighting.note = "Could not reach Wikipedia (offline?). Showing search links only."
    return sighting


def identify_frame(bgr: np.ndarray, classifier: Classifier, *, online: bool, lang: str = "en",
                   timeout: float = 6.0, lookup_fn=None, **thresholds) -> Sighting:
    return sighting_from_predictions(classifier.classify(bgr), online=online, lang=lang,
                                     timeout=timeout, lookup_fn=lookup_fn, **thresholds)


MIN_BOX = 24   # smallest selection (pixels) that counts as a box; smaller falls back to the whole still


def crop_region(bgr: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    """The selected box, padded to a square so the whole object survives the model's centre crop."""
    import cv2

    if box is None:
        region = bgr
    else:
        x, y, w, h = box
        H, W = bgr.shape[:2]
        x, y = max(0, x), max(0, y)
        region = bgr[y:min(H, y + h), x:min(W, x + w)]
        if region.shape[0] < MIN_BOX or region.shape[1] < MIN_BOX:
            region = bgr
    h, w = region.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(region, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def identify_still(bgr: np.ndarray, classifier: Classifier, box=None, *, online: bool, lang: str = "en",
                   timeout: float = 6.0, lookup_fn=None, **thresholds) -> Sighting:
    """Identify one captured still, or the box selected on it. Runs once per request (no loop)."""
    crop = crop_region(bgr, box)
    predictions = classifier.top(classifier.probabilities_tta(crop))
    return sighting_from_predictions(predictions, online=online, lang=lang, timeout=timeout,
                                     lookup_fn=lookup_fn, **thresholds)
