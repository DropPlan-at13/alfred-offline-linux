<p align="center">
  <img src="docs/images/banner.svg" alt="ALFRED: offline engineering assistant" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Ubuntu%20Linux-E95420?logo=ubuntu&logoColor=white" alt="Ubuntu Linux">
  <img src="https://img.shields.io/badge/runs-offline%20first-2ea44f" alt="Offline first">
  <img src="https://img.shields.io/badge/inference-CPU%20only-6f42c1" alt="CPU only">
  <img src="https://img.shields.io/badge/tests-105%20passing-brightgreen" alt="105 tests passing">
  <img src="https://img.shields.io/badge/licence-not%20yet%20chosen-lightgrey" alt="Licence: not yet chosen">
</p>

<h3 align="center">Talk to it. Show it things. It answers from your own books, names what it sees, and links you to the sources, all on your laptop.</h3>

<p align="center">
  <a href="#-quick-start"><b>Quick start</b></a> ·
  <a href="#-features"><b>Features</b></a> ·
  <a href="#-see-it-work"><b>Screenshots</b></a> ·
  <a href="#-privacy"><b>Privacy</b></a> ·
  <a href="#-roadmap"><b>Roadmap</b></a>
</p>

> **Name note:** an unrelated Windows project is also called "ALFRED" (`Coder-H-1/ALFRED`). This one is a
> Linux, offline-first, CPU-only design with a PDF library, cited answers and a camera identifier.

---

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 🎙️ Voice that you can interrupt
Say **"hello alfred"** to wake it, ask your question, and say **"alfred stop"** at any time. A separate
stop-word spotter keeps listening during replies, and a stopped reply never resumes on its own.
Each turn shows what was heard, the reply, and the timings.

</td>
<td width="50%" valign="top">

### 📚 Answers from your library, with page citations
Drop in your PDFs and notes. Answers end with `Sources: document, pp. 42–43, section`. If the
library doesn't cover a question, ALFRED says so instead of making things up.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 👁️ Capture, draw a box, get the name and the link
Open the camera, click **Capture** (the light goes off), then drag a box around the object and click
**Identify selection**. Only that part of the picture is classified, on your CPU, once per request, so
nothing runs in the background. Recognition uses CLIP, which scores the picture against about 1,200 labels
(ImageNet plus everyday and engineering items in `config/vision_labels_extra.txt`). You get the name, Wikipedia links, and an answer in chat when you ask
"what am I showing?". The picture never leaves your computer.

</td>
<td width="50%" valign="top">

### 🧠 Memory you control
Facts you tell it are stored with their source, duplicates are detected, and passwords, keys and card
numbers are refused. Inspect, search, forget, and audit everything with `alfred-memory`.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🖥️ A desktop window that feels alive
An animated ALFRED figure breathes when idle, pulses when listening, spins when thinking, and ripples
while speaking. Chat history on the left, the conversation in the middle, and resources on the right:
topic links that open in **Chrome** or **Brave** when you click them.

</td>
<td width="50%" valign="top">

### 🔒 Offline by design
Language model, speech, memory, library and vision all run locally, on CPU. The only network requests are
the ones you can see: a Wikipedia lookup of a recognised label (the name only) and links you click.

</td>
</tr>
</table>

---

## 🎬 See it work

<p align="center">
  <img src="docs/images/window-chat.png" alt="ALFRED desktop window answering a PID question with resources on the right" width="92%"><br>
  <sub><i>A question answered from general knowledge, with the search links for its topic on the right.</i></sub>
</p>

<p align="center">
  <img src="docs/images/window-vision.png" alt="ALFRED identifying a dog from the camera and showing Wikipedia links" width="92%"><br>
  <sub><i>Look at something: ALFRED names it, summarises the Wikipedia page, and links the sources.</i></sub>
</p>

---

## 🚀 Quick start

```bash
git clone https://github.com/DropPlan-at13/alfred-offline-linux.git
cd alfred-offline-linux
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e . --no-deps

scripts/download_model.sh             # 1.1 GB  Qwen3-1.7B (the language model)
scripts/download_voice_models.sh      # 190 MB  speech recognition and voice
scripts/download_embedding_model.sh   # 34 MB   semantic memory search
scripts/download_vision_models.sh     # 170 MB  CLIP (open vocabulary) and MobileNetV2

.venv/bin/alfred-ui                   # the desktop window
```

Other ways to run it:

| Command | What it does |
|---|---|
| `alfred-chat` | Text chat in the terminal |
| `alfred-voice` | Voice conversation: "hello alfred" … "alfred stop" |
| `alfred-vision` | Identify a picture (`--image FILE`, optionally `--box x,y,w,h` for part of it) |
| `alfred-library add paper.pdf` | Add a document to your library |
| `alfred-memory list` | Show what ALFRED remembers, and how each fact was stored |

Requirements: Ubuntu 22.04 or similar, Python 3.10+, about 6 GB free for models, and
`sudo apt install libxcb-cursor0` for the window.

---

## 📊 Measured on a real laptop

Intel i5-1135G7 (4 cores), 15 GiB RAM, CPU only. Full numbers in
[docs/benchmarks/README.md](docs/benchmarks/README.md).

| Model | Peak RAM | Speed |
|---|---|---|
| Qwen3-1.7B Q4_K_M (default) | 2.25 GB | **24.4 tokens/s** |
| Qwen3-4B Q4_K_M (optional) | 4.66 GB | 9–10.5 tokens/s |
| MobileNetV2 image classifier | small | **~5 ms per image** |

Tool-call JSON test (24 prompts): 1.7B passes 91.7%, 4B passes 95.8%.

---

## 🏗️ How it works

```
 mic ─► wake / stop spotter (Vosk) ─► utterance (webrtcvad) ─► whisper.cpp ─┐
 keyboard / window ─────────────────────────────────────────────────────────┤
                                                                            ▼
                 Brain: memory commands · facts · library retrieval · prompt
                                                                            │
                                llama.cpp (Qwen3, streamed) ◄───────────────┤
                                                                            ▼
              sentence split ─► Piper TTS ─► speakers        transcript + sources
                                                                            │
 camera ─► MobileNetV2 (ONNX) ─► confidence gate ─► Wikipedia (label only) ─┘ resources panel
```

| Part | Where |
|---|---|
| Voice state machine (idle, listening, thinking, speaking) | `src/alfred/core/voice.py` |
| Wake and stop spotters | `src/alfred/audio/wakeword.py` |
| Memory: SQLite, FTS5, embeddings, provenance | `src/alfred/memory/` |
| Library: PDF extraction, chunking, hybrid retrieval | `src/alfred/knowledge/` |
| Vision: camera, classifier, lookup | `src/alfred/vision/` |
| Desktop window (PySide6) | `src/alfred/ui/` |
| All settings | `config/default.yaml` |

---

## 🔐 Privacy

| Data | Leaves your computer? |
|---|---|
| Your voice, typed text, conversations | **No** |
| Memory database, library PDFs | **No**, they stay under `data/`, which is git-ignored |
| Camera frames | **No**, never saved, never uploaded |
| A recognised label such as `Samoyed` | **Yes, to Wikipedia**, only if `vision.online_lookup` is on and the label is confident |
| Search links | Only when you click them |

---

## 🧪 Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

About 105 tests: unit tests for memory, retrieval, stop logic, vision and resources, plus integration
tests that run the real speech and vision models through a scripted voice conversation.

---

## 🗺️ Roadmap

- [ ] **Computer control**: file and app tools behind a permission policy. Read-only actions run
      automatically, writes need confirmation, nothing runs as root, and every action is logged.
- [ ] **"Alfred, what is this?"**: the vision trigger by voice.
- [x] **Open-vocabulary vision** (CLIP), so objects outside ImageNet can be named.
- [ ] **OCR** for scanned PDFs.

The original design and its trade-offs: [docs/architecture.md](docs/architecture.md).

---

## 📄 Licence

No licence has been chosen yet, so all rights are reserved by the author for now. Check the licences of
the downloaded models before redistributing them. PyMuPDF is AGPL-3.0.
