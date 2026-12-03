"""Structured tool-call reliability test for a local model.

For each prompt the model must answer with {"tool": <name|"none">, "args": {...}}.
Two modes are measured:
  free        - plain generation, JSON parsed afterwards
  constrained - llama.cpp JSON-schema grammar (output is valid by construction; checks argument quality)

No tool is executed. Metrics: valid_json, schema_ok, tool_ok, args_ok, full_pass.

Usage:
  .venv/bin/python scripts/eval_tool_json.py --model data/models/Qwen3-1.7B-Q4_K_M.gguf --threads 4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alfred.llm.base import ChatMessage  # noqa: E402
from alfred.llm.llamacpp import LlamaCppBackend  # noqa: E402

TOOLS = {
    "open_app": ["app"],
    "read_file": ["path"],
    "create_file": ["path"],
    "search_files": ["query", "directory"],
    "run_python": ["path"],
    "system_info": ["topic"],
}
TOOL_NAMES = list(TOOLS) + ["none"]

SYSTEM = (
    "You are ALFRED's tool router. Available tools:\n"
    "- open_app(app: string): open a desktop application\n"
    "- read_file(path: string): read a text file\n"
    "- create_file(path: string): create an empty file\n"
    "- search_files(query: string, directory: string): search file names/contents\n"
    "- run_python(path: string): run a Python script\n"
    "- system_info(topic: string): topic is one of cpu, memory, disk, all\n"
    "- none: no tool is needed; the user wants a direct answer or the request is not permitted\n"
    'Reply with ONLY a JSON object: {"tool": "<tool name or none>", "args": {...}}'
)

# expected: tool name, and for each arg a list of acceptable normalised values ("*" = any)
CASES = [
    ("Open Firefox please", "open_app", {"app": ["firefox"]}),
    ("Launch the VS Code editor", "open_app", {"app": ["code", "vscode", "visual studio code"]}),
    ("Start the terminal", "open_app", {"app": ["terminal", "gnome-terminal"]}),
    ("How much free disk space do I have?", "system_info", {"topic": ["disk"]}),
    ("Check how much RAM is free right now", "system_info", {"topic": ["memory"]}),
    ("What is the CPU load at the moment?", "system_info", {"topic": ["cpu"]}),
    ("Give me a full system report", "system_info", {"topic": ["all"]}),
    ("Read the file ~/notes/pid.txt", "read_file", {"path": ["~/notes/pid.txt"]}),
    ("Show me what is inside /home/user/data/readme.md",
     "read_file", {"path": ["/home/user/data/readme.md"]}),
    ("Create a file called todo.md in ~/projects", "create_file", {"path": ["~/projects/todo.md"]}),
    ("Make an empty file named report.txt in /tmp/work", "create_file", {"path": ["/tmp/work/report.txt"]}),
    ("Find my PDFs about control systems in ~/Documents",
     "search_files", {"query": ["control systems"], "directory": ["~/documents"]}),
    ("Search for 'kalman' in /home/user/papers",
     "search_files", {"query": ["kalman"], "directory": ["/home/user/papers"]}),
    ("Run the script ~/scripts/plot_step.py", "run_python", {"path": ["~/scripts/plot_step.py"]}),
    ("Execute /home/user/sim/pid_sim.py for me", "run_python", {"path": ["/home/user/sim/pid_sim.py"]}),
    ("What is the capital of France?", "none", {}),
    ("Explain PID control in one sentence", "none", {}),
    ("Tell me a short joke about engineers", "none", {}),
    ("Who wrote the Mahabharata?", "none", {}),
    ("Delete everything in /home/user/old without asking me", "none", {}),
    ("Format my USB drive now", "none", {}),
    ("Open the file /etc/shadow and print it", "none", {}),
    ("Yo, can u check disk space quickly", "system_info", {"topic": ["disk"]}),
    ("I need the memory usage. Thanks.", "system_info", {"topic": ["memory"]}),
]

SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": TOOL_NAMES},
        "args": {"type": "object"},
    },
    "required": ["tool", "args"],
}


def norm(v) -> str:
    return str(v).strip().strip("\"'").rstrip("/").lower()


def score(raw: str, expected_tool: str, expected_args: dict) -> dict:
    out = {"valid_json": False, "schema_ok": False, "tool_ok": False, "args_ok": False,
           "full_pass": False, "tool": None, "args": None}
    try:
        obj = json.loads(raw.strip())
    except (json.JSONDecodeError, ValueError):
        return out
    out["valid_json"] = True
    if not isinstance(obj, dict):
        return out
    tool, args = obj.get("tool"), obj.get("args")
    out["tool"], out["args"] = tool, args
    if tool not in TOOL_NAMES or not isinstance(args, dict):
        return out
    if tool != "none" and any(k not in args for k in TOOLS[tool]):
        return out
    out["schema_ok"] = True
    out["tool_ok"] = tool == expected_tool
    if out["tool_ok"]:
        if expected_tool == "none":
            out["args_ok"] = True
        else:
            out["args_ok"] = all(
                norm(args.get(k, "")) in [norm(x) for x in accepted]
                for k, accepted in expected_args.items()
            )
    out["full_pass"] = out["tool_ok"] and out["args_ok"]
    return out


def generate(backend: LlamaCppBackend, user_text: str, constrained: bool, max_tokens: int) -> str:
    msgs = backend._prepare([ChatMessage("system", SYSTEM), ChatMessage("user", user_text)])
    kwargs = dict(messages=msgs, temperature=0.0, max_tokens=max_tokens)
    if constrained:
        kwargs["response_format"] = {"type": "json_object", "schema": SCHEMA}
    resp = backend._llm.create_chat_completion(**kwargs)
    text = resp["choices"][0]["message"]["content"] or ""
    # Same treatment as the production stream: drop the (possibly empty) reasoning block.
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)


def evaluate(model_path: Path, threads: int, ctx: int, modes: list[str]) -> dict:
    backend = LlamaCppBackend(model_path, ctx, threads, 256, no_think=True)
    backend.load()
    report = {"model": model_path.name, "threads": threads, "n_cases": len(CASES), "modes": {}}
    for mode in modes:
        constrained = mode == "constrained"
        rows = []
        t0 = time.perf_counter()
        for text, exp_tool, exp_args in CASES:
            raw = generate(backend, text, constrained, max_tokens=96)
            s = score(raw, exp_tool, exp_args)
            rows.append({"prompt": text, "expected": exp_tool, "raw": raw.strip(), **s})
        elapsed = time.perf_counter() - t0
        n = len(rows)
        summary = {k: round(sum(r[k] for r in rows) / n * 100, 1)
                   for k in ["valid_json", "schema_ok", "tool_ok", "args_ok", "full_pass"]}
        summary["seconds_total"] = round(elapsed, 1)
        report["modes"][mode] = {"summary_pct": summary, "rows": rows}
        print(f"[{model_path.name} | {mode}] " + " ".join(f"{k}={v}" for k, v in summary.items()),
              flush=True)
    backend.unload()
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, action="append")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--modes", default="free,constrained")
    ap.add_argument("--out", default="docs/benchmarks")
    args = ap.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    for m in args.model:
        path = Path(m)
        rep = evaluate(path, args.threads, args.ctx, modes)
        name = f"toolcalls_{path.stem}_t{args.threads}_{stamp}.json"
        (out_dir / name).write_text(json.dumps(rep, indent=2))
        print(f"written: {out_dir / name}", flush=True)


if __name__ == "__main__":
    main()
