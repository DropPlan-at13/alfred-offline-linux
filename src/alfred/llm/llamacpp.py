"""llama.cpp backend via llama-cpp-python (CPU only, GGUF models)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterator, Sequence

from alfred.llm.base import ChatMessage, GenerationParams

log = logging.getLogger("alfred.llm.llamacpp")



def _partial_prefix_len(text: str, tag: str) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of `tag`."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


class LlamaCppBackend:
    name = "llamacpp"

    def __init__(self, model_path: Path, n_ctx: int, n_threads: int, n_batch: int,
                 no_think: bool = True) -> None:
        self.model_path = Path(model_path)
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.n_batch = n_batch
        self.no_think = no_think
        self._llm = None
        self.load_seconds: float | None = None

    def load(self) -> None:
        if self._llm is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        from llama_cpp import Llama  # imported lazily so tests run without the wheel

        log.info("loading model %s (threads=%d, n_ctx=%d)", self.model_path.name,
                 self.n_threads, self.n_ctx)
        t0 = time.perf_counter()
        self._llm = Llama(
            model_path=str(self.model_path),
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_threads_batch=self.n_threads,
            n_batch=self.n_batch,
            use_mmap=True,
            verbose=False,
        )
        self.load_seconds = time.perf_counter() - t0
        log.info("model loaded in %.2fs", self.load_seconds)

    def unload(self) -> None:
        self._llm = None
        log.info("model unloaded")

    def _prepare(self, messages: Sequence[ChatMessage]) -> list[dict]:
        msgs = [{"role": m.role, "content": m.content} for m in messages]
        if self.no_think and msgs and msgs[-1]["role"] == "user":
            # Qwen3 soft switch: disables the reasoning block for this turn.
            msgs[-1]["content"] = msgs[-1]["content"] + " /no_think"
        return msgs

    def stream(self, messages: Sequence[ChatMessage], params: GenerationParams) -> Iterator[str]:
        if self._llm is None:
            self.load()
        chunks = self._llm.create_chat_completion(
            messages=self._prepare(messages),
            temperature=params.temperature,
            top_p=params.top_p,
            max_tokens=params.max_tokens,
            stream=True,
        )
        # Strip any <think>...</think> block the model emits anyway (defensive).
        # Text that could be the start of a tag split across chunks is held back.
        open_tag, close_tag = "<think>", "</think>"
        buffer = ""
        in_think = False
        for chunk in chunks:
            piece = chunk["choices"][0]["delta"].get("content") or ""
            if not piece:
                continue
            buffer += piece
            while True:
                if in_think:
                    end = buffer.find(close_tag)
                    if end == -1:
                        # keep a tail that might be a partial closing tag
                        buffer = buffer[-(len(close_tag) - 1):]
                        break
                    buffer = buffer[end + len(close_tag):].lstrip()
                    in_think = False
                else:
                    start = buffer.find(open_tag)
                    if start == -1:
                        hold = _partial_prefix_len(buffer, open_tag)
                        out, buffer = buffer[:len(buffer) - hold], buffer[len(buffer) - hold:]
                        if out:
                            yield out
                        break
                    if start > 0:
                        yield buffer[:start]
                    buffer = buffer[start + len(open_tag):]
                    in_think = True
        if buffer and not in_think:
            yield buffer

    def info(self) -> dict:
        return {
            "backend": self.name,
            "model": self.model_path.name,
            "loaded": self._llm is not None,
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "load_seconds": self.load_seconds,
        }
