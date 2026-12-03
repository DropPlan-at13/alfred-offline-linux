"""Look at something: python -m alfred.vision [--image FILE] [--no-lookup]

Without --image the webcam takes one still frame. The frame is not saved."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alfred.config.settings import load_settings
from alfred.vision.camera import CameraError, capture_frame, too_dark
from alfred.vision.classify import Classifier
from alfred.vision.identify import identify_still


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alfred-vision")
    parser.add_argument("--image", type=Path, help="classify a picture file instead of the camera")
    parser.add_argument("--no-lookup", action="store_true", help="do not contact Wikipedia")
    parser.add_argument("--box", help="x,y,w,h in pixels: identify only this part of the picture")
    args = parser.parse_args(argv)

    s = load_settings()
    v = s.vision
    if args.image:
        import cv2
        frame = cv2.imread(str(args.image))
        if frame is None:
            print(f"Could not read image: {args.image}", file=sys.stderr)
            return 1
    else:
        try:
            frame = capture_frame(v.camera_index, v.settle_seconds)
        except CameraError as exc:
            print(f"Camera: {exc}", file=sys.stderr)
            return 1
        if too_dark(frame):
            print("Note: the image is very dark. Improve the light for a better answer.")

    clf = Classifier(s.resolve(v.model_path), s.resolve(v.labels_path), top_k=v.top_k)
    box = tuple(int(x) for x in args.box.split(",")) if args.box else None
    sighting = identify_still(frame, clf, box, online=v.online_lookup and not args.no_lookup,
                              lang=v.wiki_language, timeout=v.lookup_timeout_s,
                              min_confidence=v.min_confidence, maybe_confidence=v.maybe_confidence,
                              min_margin=v.min_margin)
    if sighting.level == "confident":
        print(f"ALFRED sees: {sighting.best.label} ({sighting.best.probability:.0%})")
    elif sighting.level == "maybe":
        print(f"ALFRED's guess (not confident): {sighting.best.label} ({sighting.best.probability:.0%})")
    else:
        print("ALFRED is not sure. Closest guesses:")
    for p in sighting.predictions:
        print(f"  {p.label:<30} {p.probability:6.1%}")
    for page in sighting.pages:
        print(f"\n{page.title}\n  {page.summary}\n  {page.url}")
    if sighting.searched:
        print(f"\n[sent online: \"{sighting.searched}\" to Wikipedia; no image was sent]")
    if sighting.note:
        print(f"\n{sighting.note}")
    print("\nSearch links:")
    for link in sighting.links:
        print(f"  {link.name}: {link.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
