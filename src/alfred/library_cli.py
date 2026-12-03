"""Manage the knowledge library. Usage: alfred-library <command>

  add <file> [file ...] [--category X]   ingest PDF / .txt / .md (originals are never changed)
  list                                   documents in the library
  remove <id>                            remove a document and its passages
  search "<question>"                    show the passages that would be used, with pages
  categories                             documents per category
  categories are: electronics, electrical, mechanical, robotics, ai_cs, general
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from alfred.config.settings import load_settings
from alfred.knowledge.setup import open_stack


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="alfred-library", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_add = sub.add_parser("add")
    p_add.add_argument("files", nargs="+")
    p_add.add_argument("--category", default=None)
    sub.add_parser("list")
    p_rm = sub.add_parser("remove"); p_rm.add_argument("id", type=int)
    p_s = sub.add_parser("search"); p_s.add_argument("question", nargs="+")
    sub.add_parser("categories")
    args = ap.parse_args(argv)

    settings = load_settings()
    _, library, retriever = open_stack(settings)
    if library is None:
        print("The embedding model is not installed: run scripts/download_embedding_model.sh", file=sys.stderr)
        return 2

    if args.cmd == "add":
        status = 0
        for f in args.files:
            t0 = time.perf_counter()
            try:
                r = library.ingest(Path(f), args.category, settings.library.chunk_words,
                                   settings.library.overlap_words)
            except (ValueError, FileNotFoundError) as exc:
                print(f"[error] {f}: {exc}")
                status = 1
                continue
            print(f"{r.message}  ({time.perf_counter() - t0:.1f}s)")
            if r.document and r.document.scanned_pages:
                print(f"  note: {r.document.scanned_pages} page(s) had no text layer and were not indexed")
        return status
    if args.cmd == "list":
        docs = library.list()
        if not docs:
            print("Library is empty.")
        for d in docs:
            print(f"{d.id:>3}  {d.category:<11} {d.pages:>4}p {d.chunks:>5} passages  {d.title}")
            print(f"     {d.path}")
    elif args.cmd == "remove":
        print("Removed." if library.remove(args.id) else f"No document {args.id}.")
    elif args.cmd == "search":
        q = " ".join(args.question)
        hits = retriever.search(q, k=settings.library.top_k)
        found = retriever.found(hits)
        print(f"{'FOUND' if found else 'NOT FOUND (best match below threshold)'}  "
              f"threshold {settings.library.min_similarity}")
        for i, h in enumerate(hits, start=1):
            pages = f"p. {h.page_start}" if h.page_start == h.page_end else f"pp. {h.page_start}-{h.page_end}"
            print(f"[S{i}] {h.title}, {pages}" + (f", '{h.section}'" if h.section else "")
                  + f"  (similarity {h.similarity:.2f})")
            print(f"     {h.text[:300]}{'…' if len(h.text) > 300 else ''}")
    elif args.cmd == "categories":
        for cat, n in sorted(library.categories_summary().items()):
            print(f"{cat:<12} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
