"""Text chat front-end for Phase 1. Usage: alfred-chat   (or: python -m alfred.cli)."""
from __future__ import annotations

import sys
import time

from alfred.config.settings import load_settings
from alfred.core.assistant import Assistant
from alfred.core.brain import Brain
from alfred.knowledge.setup import open_stack
from alfred.core.resources import check_model_fits, snapshot
from alfred.llm.base import GenerationParams
from alfred.llm.llamacpp import LlamaCppBackend
from alfred.logging_.setup import setup_logging


def build_llm(settings):
    cfg = settings.llm
    if cfg.backend != "llamacpp":
        raise ValueError(f"Unsupported LLM backend: {cfg.backend}")
    return LlamaCppBackend(
        model_path=settings.resolve(cfg.model_path),
        n_ctx=cfg.n_ctx,
        n_threads=cfg.n_threads,
        n_batch=cfg.n_batch,
        no_think=cfg.no_think,
    )


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    setup_logging(settings.logging.level, settings.resolve(settings.logging.file))
    llm = build_llm(settings)

    model_gb = settings.resolve(settings.llm.model_path).stat().st_size / 1024**3
    snap = snapshot()
    ok, reason = check_model_fits(model_gb * 1.5, settings.resources.max_ram_gb, snap)
    if not ok:
        print(f"[refused] {reason}", file=sys.stderr)
        return 2
    if snap.mem_available_gb < settings.resources.min_free_ram_gb:
        print(f"[warning] only {snap.mem_available_gb:.1f} GB RAM available; expect slowdown",
              file=sys.stderr)

    print("Loading model...", file=sys.stderr)
    llm.load()
    print(f"Ready in {llm.load_seconds:.1f}s. Type /quit to exit, /reset to clear history.",
          file=sys.stderr)

    params = GenerationParams(settings.llm.temperature, settings.llm.top_p,
                              settings.llm.max_tokens)
    memory, library, retriever = open_stack(settings)
    bot = Brain(Assistant(llm, settings.llm.system_prompt, params), memory, "text",
                library=library, retriever=retriever, top_k=settings.library.top_k)

    while True:
        try:
            text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/reset":
            bot.reset()
            print("(conversation reset; memory kept)")
            continue
        print("ALFRED> ", end="", flush=True)
        t0 = time.perf_counter()
        first = None
        n_chunks = 0
        try:
            for piece in bot.respond(text):
                if first is None:
                    first = time.perf_counter() - t0
                n_chunks += 1
                print(piece, end="", flush=True)
        except KeyboardInterrupt:
            print("\n[interrupted]")
            continue
        except Exception as exc:  # noqa: BLE001 - show any failure to the user, keep the loop alive
            print(f"\n[error] {exc}")
            continue
        if bot.last_footer:
            print(f"\n  {bot.last_footer}")
        total = time.perf_counter() - t0
        print(f"\n  [ttft {first or 0:.2f}s | {n_chunks} chunks | {total:.2f}s]", file=sys.stderr)
    llm.unload()
    return 0


if __name__ == "__main__":
    sys.exit(main())
