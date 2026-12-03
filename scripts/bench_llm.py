"""Benchmark a GGUF model on this machine: load time, time-to-first-token, decode tokens/s, RSS.

Usage:
  .venv/bin/python scripts/bench_llm.py --model data/models/Qwen3-1.7B-Q4_K_M.gguf \
      --threads 4 --runs 3 --out docs/benchmarks/
Results are written as JSON and are only what this run measured on this machine.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import resource
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alfred.llm.base import ChatMessage, GenerationParams  # noqa: E402
from alfred.llm.llamacpp import LlamaCppBackend  # noqa: E402

PROMPTS = [
    "Explain the role of the integral term in a PID controller in three sentences.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "What is the difference between a BJT and a MOSFET? Keep it short.",
]


def peak_rss_mb() -> float:
    # ru_maxrss is kB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run(args) -> dict:
    backend = LlamaCppBackend(Path(args.model), args.ctx, args.threads, args.batch, no_think=True)
    backend.load()
    params = GenerationParams(temperature=0.0001, top_p=1.0, max_tokens=args.max_tokens)
    samples = []
    for run_idx in range(args.runs):
        for prompt in PROMPTS:
            msgs = [ChatMessage("system", "You are ALFRED."), ChatMessage("user", prompt)]
            t0 = time.perf_counter()
            first = None
            pieces = []
            for piece in backend.stream(msgs, params):
                if first is None:
                    first = time.perf_counter() - t0
                pieces.append(piece)
            total = time.perf_counter() - t0
            text = "".join(pieces)
            # Approximate tokens with whitespace-split words; exact token count needs the tokenizer.
            approx_tokens = max(1, len(backend._llm.tokenize(text.encode("utf-8"), add_bos=False)))
            decode_time = max(total - (first or 0), 1e-6)
            samples.append({
                "run": run_idx, "prompt": prompt[:40], "ttft_s": round(first or 0, 3),
                "total_s": round(total, 3), "output_tokens": approx_tokens,
                "decode_tok_s": round(approx_tokens / decode_time, 2),
            })
    decode = [s["decode_tok_s"] for s in samples]
    return {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "model": Path(args.model).name,
        "threads": args.threads, "n_ctx": args.ctx, "n_batch": args.batch,
        "max_tokens": args.max_tokens,
        "load_s": round(backend.load_seconds or 0, 3),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "decode_tok_s_median": round(statistics.median(decode), 2),
        "decode_tok_s_min": min(decode), "decode_tok_s_max": max(decode),
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", default="docs/benchmarks")
    args = ap.parse_args()
    result = run(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{Path(args.model).stem}_t{args.threads}_{stamp}.json"
    (out_dir / name).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    print(f"written: {out_dir / name}")


if __name__ == "__main__":
    main()
