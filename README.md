# ALFRED: an offline, CPU-only engineering assistant for Linux

ALFRED runs entirely on your laptop. You talk to it by voice or by typing. It answers from a local
language model, from your own PDF library (with page citations), and from your memory of past
conversations. When you show it something through the camera, it names the object and links you to
its sources.

It is built for one Ubuntu machine with no GPU. Nothing is sent to a cloud service. The only network
requests it makes are the ones you can see: a Wikipedia lookup for a recognised object (the name
only, never the picture) and any search link you click.

> **Name note:** an unrelated Windows project is also called "ALFRED" (`Coder-H-1/ALFRED`). This one
> is a Linux, offline-first, CPU-only design with a PDF library, cited answers and a camera
> identifier. The two share nothing but the name.

---

## What it does

| Area | Status | What you get |
|---|---|---|
| **Chat** | Built | Text chat with a local Qwen3 model (1.7B by default, 4B optional). |
| **Voice** | Built | Say **"hello alfred"** to wake it and **"alfred stop"** to interrupt. Speech-to-text runs on whisper.cpp, and speech output uses Piper. Each turn prints what was heard, the reply, and timings. |
| **Memory** | Built | Conversations are kept in SQLite. Facts you state are stored with their source, duplicates are detected, and secrets (passwords, keys, card numbers) are refused. Semantic search runs on bge-small embeddings. |
| **Knowledge library** | Built | Your PDFs and notes are split into page-bounded passages, sorted into categories, and searched with hybrid retrieval (vectors plus keywords). Answers end with a `Sources:` line giving document, page and section. Answers that are not in your library say so. |
| **Vision** | Built | Point the camera at something and ALFRED names it (on-device, MobileNetV2) and looks it up on Wikipedia, with links. If it is unsure, it says so and offers search links instead of guessing. |
| **Desktop window** | Built | A PySide6 window with an animated ALFRED figure, chat history, a resources panel with **Chrome** and **Brave** buttons, and a **Look at something** button. |
| **Computer control** | Not built | Planned with permission levels, a policy engine and an audit log. The model is never given a raw shell. |

---

## Design principles

1. **Offline first.** Models, speech, memory and the library all run locally. Network use is opt-in
   and visible.
2. **The image never leaves the machine.** Vision classifies on the CPU. Only a confident label, such
   as `Samoyed`, is sent to Wikipedia, and only when online lookup is on (`vision.online_lookup`).
3. **Honest uncertainty.** Below a confidence threshold, ALFRED says it is not sure. Library answers
   say when a passage is missing. Citations come from retrieval metadata, never from the model.
4. **Stop means stop.** The stop phrase is recognised by a separate spotter that keeps running during
   a reply. A stopped reply cannot resume when you say the wake phrase again.
5. **Small models, checked.** Tool-call output is measured against a test suite before any tool is
   allowed to run. (See the benchmark table below.)
6. **Your data stays yours.** Memory, library PDFs, camera output and logs live under `data/`, which is
   git-ignored and never published.

---

## Architecture

```
 microphone ─► wake/stop spotter (Vosk grammars) ─► utterance (webrtcvad) ─► whisper.cpp
                                                                                 │
 keyboard / window ──────────────────────────────────────────────────────────────►│
                                                                                 ▼
                         Brain: memory commands · facts · library retrieval · prompt
                                                                                 │
                                           llama.cpp (Qwen3, streamed tokens)    │
                                                                                 ▼
                              sentence splitter ─► Piper TTS ─► speakers      transcript + footer
                                                                                 │
 camera ─► MobileNetV2 (ONNX) ─► confidence gate ─► Wikipedia (label only) ─────►│ resources panel
```

Key modules:

| Path | Role |
|---|---|
| `src/alfred/core/voice.py` | Voice state machine: idle, listening, thinking, speaking. Handles barge-in and stop. |
| `src/alfred/audio/wakeword.py` | Separate wake and stop recognisers (Vosk grammars). |
| `src/alfred/core/brain.py` | Memory-aware wrapper: deterministic memory commands, facts, library hits, grounded prompts. |
| `src/alfred/memory/` | SQLite schema with versioning, FTS5, embeddings, provenance, secret filter. |
| `src/alfred/knowledge/` | PDF extraction (PyMuPDF), page-bounded chunking, classification, hybrid retrieval. |
| `src/alfred/vision/` | Camera capture, ImageNet classifier, confidence gate, Wikipedia lookup. |
| `src/alfred/ui/` | Qt window and the bridge that runs the voice loop on its own thread. |
| `config/` | `default.yaml` (all settings), `resources.yaml` (topics and links), `pronunciations.yaml`. |

Concurrency: the LLM streams from a worker thread into a queue. Speech-to-text and text generation
share one lock, so they never compete for the four cores. Memory is guarded by a re-entrant lock and
SQLite WAL mode.

---

## Measured on this laptop

Intel i5-1135G7 (4 cores, 8 threads), 15 GiB RAM, Ubuntu 22.04, CPU only. Full numbers are in
[docs/benchmarks/README.md](docs/benchmarks/README.md).

| Model | Threads | Peak RAM | Decode speed |
|---|---|---|---|
| Qwen3-1.7B Q4_K_M (default) | 4 | 2.25 GB | 24.4 tokens/s |
| Qwen3-1.7B Q4_K_M | 8 | 2.25 GB | 16.9 tokens/s (hyperthreads compete, so 4 is faster) |
| Qwen3-4B Q4_K_M (optional) | 4 | 4.66 GB | 9.0–10.5 tokens/s |

Tool-call JSON test (24 prompts): 1.7B passes 91.7%, 4B passes 95.8%. Both models propose reading
`/etc/shadow` for one prompt, so the policy layer, not the model, must block credential paths.

Vision: MobileNetV2 classifies a 640×480 frame in about 5 ms on the CPU (excluding camera warm-up).

---

## Setup

Requirements: Ubuntu 22.04 (or similar), Python 3.10 or newer, about 6 GB of free disk for all
models, `libxcb-cursor0` for the window (`sudo apt install libxcb-cursor0`).

```bash
git clone https://github.com/<you>/alfred-offline-linux.git
cd alfred-offline-linux
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock           # pinned versions
.venv/bin/pip install -e . --no-deps                  # installs the alfred commands

scripts/download_model.sh                # ~1.1 GB  Qwen3-1.7B (default LLM)
scripts/download_voice_models.sh         # ~190 MB  whisper base.en, Piper en_GB, Vosk small
scripts/download_embedding_model.sh      # ~34 MB   bge-small for semantic search
scripts/download_vision_models.sh        # ~14 MB   MobileNetV2 (ImageNet) and labels
```

Optional, larger model: place a Q4_K_M GGUF of Qwen3-4B (~2.5 GB) at
`data/models/Qwen3-4B-Q4_K_M.gguf` and set `llm.model_path` in `config/default.yaml`.
`scripts/download_model.sh` only fetches the 1.7B model.

`llama-cpp-python` compiles from source on first install, which takes several minutes.

---

## Usage

```bash
.venv/bin/alfred-chat             # text chat (/reset starts a new conversation, /quit exits)
.venv/bin/alfred-voice            # voice: "hello alfred", ask, "alfred stop" to interrupt
.venv/bin/alfred-ui               # desktop window (add --no-mic for typing only)
.venv/bin/alfred-vision           # take a picture with the camera and say what it is
.venv/bin/alfred-vision --image photo.jpg --no-lookup   # classify a file, no network
```

### Vision in detail

`alfred-vision` takes one still from `/dev/video0`, discards the first frames while auto-exposure
settles, then turns the camera off. The frame is not saved.

- If the top guess is at least `vision.min_confidence` (default 0.25), ALFRED names it and looks it up.
- If not, it shows the closest guesses and search links, and sends nothing.
- With `vision.online_lookup: false`, it never contacts Wikipedia.
- Dark frames get a warning: improve the light and try again.

**Limits, stated plainly:** the classifier knows 1000 ImageNet categories (dogs, cars, household
objects, common tools and so on). Things outside those categories will be labelled as the nearest
category, usually with low confidence, and ALFRED will then offer search links. A CLIP-style model
with an open vocabulary is the planned upgrade.

### Library

```bash
.venv/bin/alfred-library add ~/Books/pid_control.pdf
.venv/bin/alfred-library search "integral windup anti-windup"
.venv/bin/alfred-library list
```

Originals are never modified. Scanned PDFs without a text layer are skipped, since OCR is not yet
built.

### Memory

```bash
.venv/bin/alfred-memory list             # facts, with how each was stored
.venv/bin/alfred-memory add "I prefer Python for scripting"
.venv/bin/alfred-memory forget 3
.venv/bin/alfred-memory audit            # every change to memory
.venv/bin/alfred-memory export > facts.json
```

---

## Configuration

Everything is in [`config/default.yaml`](config/default.yaml). Unknown keys are rejected, so a typo
fails at startup.

| Setting | Default | Meaning |
|---|---|---|
| `voice.wake_phrase` / `stop_phrase` | `hello alfred` / `alfred stop` | Must match your Vosk model's vocabulary. |
| `voice.silence_ms` | 450 | Pause that ends your sentence. Shorter is faster but can cut you off. |
| `voice.voice_max_tokens` | 160 | Cap on spoken reply length. |
| `library.min_similarity` | 0.55 | Best passage must reach this to count as "found in library". |
| `vision.min_confidence` | 0.25 | Confidence needed before ALFRED names an object. |
| `vision.online_lookup` | `true` | Look up the recognised label on Wikipedia. The image is never sent. |
| `llm.n_threads` | 4 | More threads than physical cores slows generation on this CPU. |

Topic keywords and search links for the desktop window live in
[`config/resources.yaml`](config/resources.yaml).

---

## Privacy and what leaves the machine

| Data | Leaves the machine? |
|---|---|
| Your voice, typed text, conversations | No. Speech and text are processed locally. |
| Memory database and library PDFs | No. They stay under `data/`. |
| Camera frames | No. Not saved, not uploaded. |
| Recognised label (for example `Samoyed`) | **Yes, to Wikipedia**, only when `vision.online_lookup` is on and the label is confident. |
| Search links | Only when you click them, in your own browser. |

Check the model licences before you redistribute anything. This repository contains no model
files and no personal data. PyMuPDF is AGPL-3.0, which matters if you distribute the software.

---

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

About 105 tests. Unit tests cover settings, memory, retrieval, the stop logic, vision and resources.
Integration tests load the real speech and vision models and run a scripted voice conversation,
including stop and wake-again. Those need the models downloaded.

If you have a ROS 2 install sourced in your shell, set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, because
its pytest plugin interferes.

---

## Repository layout

```
config/          settings, topics, pronunciations
docs/            architecture decisions and benchmark results
scripts/         model downloads, benchmarks, tool-call evaluation
src/alfred/      the application (see Architecture)
tests/           unit and integration tests
data/            created at runtime and git-ignored: models, memory, library, logs, caches
```

---

## Roadmap

- **Computer control (next):** file and app tools behind a permission policy. Read-only actions run
  automatically, writes need confirmation, and nothing runs as root. Every action is logged.
- **Voice trigger for vision:** "alfred, what is this?" while looking at an object.
- **Open-vocabulary vision:** CLIP-style zero-shot labels, so unusual objects can be named.
- **OCR** for scanned PDFs.

The original design, with its trade-offs and measurements, is in
[docs/architecture.md](docs/architecture.md).

## Licence

No licence has been chosen yet. Until one is added, the code is all rights reserved by its author.
