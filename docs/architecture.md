# ALFRED — Technical Architecture Document (v0.1, pre-Phase-1)

## Context
Long-term personal project: an offline-first, CPU-only, voice-capable engineering assistant for one Ubuntu laptop. Goal is also learning (LLM integration, speech, architecture, Linux automation). Nothing is implemented yet; `<project>` is empty. This document is for approval; no code or installs happen until Phase 1 is approved.

Claims below marked **[verify]** are from general knowledge and must be confirmed by benchmark/test in Phase 1+ (no benchmark numbers are claimed here).

---

## 1. Hardware analysis (measured on this machine just now)

| Item | Observed | Implication |
|---|---|---|
| CPU | i5-1135G7, 4C/8T, AVX2 + **AVX-512 + AVX512-VNNI** | llama.cpp / whisper.cpp / onnxruntime have fast int8 CPU paths. Good news. |
| RAM | 15 GiB total, **only ~4.9 GiB available right now** (8 GiB used by desktop/apps, buff/cache 5.9) | Your 6–8 GB budget is **not free at the moment**. Budget must be enforced by design. |
| Swap | 2 GiB, **1.9 GiB used** | System is already swapping. Swapping a model = latency disaster. Need to close apps or enlarge swap before big models. |
| Disk | `/` 96 GB, **8.2 GB free (91 %)** | Hard constraint: models + vector index + venv must fit in ~4–5 GB total. Consider moving data dir to another partition/external disk. |
| GPU | Iris Xe, no CUDA | Ignore for v1. llama.cpp Vulkan/SYCL on Iris Xe is possible but often not faster than AVX-512 CPU on shared memory **[verify in Phase 8]**. |
| OS/Py | Ubuntu 22.04.5, Python 3.10.12, gcc, cmake, arecord/aplay present; no ollama | 3.10 is fine for all chosen libs; can build llama.cpp locally. |

**Key bottleneck: memory bandwidth** (LPDDR4x shared with iGPU). Token generation speed is bandwidth-bound, so smaller/more-quantised weights ≈ faster. Prompt processing is compute-bound (benefits from AVX-512).

**Realistic RAM budget (target ≤ 6 GB resident, all in):**

| Component | Approx. RAM **[verify]** |
|---|---|
| LLM Qwen3-1.7B Q4_K_M + 4–8k KV cache | ~1.5–2.2 GB |
| STT (whisper.cpp base.en/small.en Q5, loaded on demand) | 0.3–0.8 GB |
| Wake word + VAD (openWakeWord, Silero VAD, onnx) | <150 MB |
| TTS Piper voice (onnx) | 100–250 MB |
| Embeddings (bge-small / MiniLM, onnx) | 150–300 MB |
| Python + PySide6 UI + SQLite + vector index | 400–700 MB |
| **Total (typical)** | **~3–4.5 GB** |

Headroom allows trying a 4B model later (~2.5–3 GB) **only after** benchmarking and only with STT unloaded during generation.

## 2. LLM recommendation
- **Runtime: llama.cpp via `llama-cpp-python`** (or `llama-server` subprocess). Reason: direct control of threads, context, GBNF grammars (guaranteed-valid JSON for tool calls), mmap, load/unload. Ollama is simpler but adds a daemon, hides thread/memory control, and its own model store eats scarce disk. Keep an `OllamaBackend` as an optional adapter only.
- **Primary: Qwen3-1.7B (instruct) GGUF Q4_K_M** (~1.1 GB file). Best-known quality/size for tool-use at this scale; has thinking/non-thinking modes (disable thinking for latency).
- **Candidates to benchmark in Phase 1:** Qwen3-0.8B-class models (you named "Qwen3.5 0.8B" — I can't confirm that exact release/name from here; will check availability before downloading), Qwen3-4B Q4_K_M (quality ceiling), Llama-3.2-3B / Gemma-class small models as comparison.
- **Tool-calling policy:** small models are unreliable at free-form function calling. Use **grammar-constrained JSON** (GBNF / JSON schema) + a two-stage design: (1) router/intent step → constrained JSON, (2) natural-language response. A **reliability test suite** (e.g. 100 prompts, measure valid-JSON %, correct-tool %, correct-args %) must pass a threshold before any Level 2+ tool is LLM-triggerable. Deterministic fast paths (regex/intent rules for "open X", "what's the disk space") bypass the LLM entirely.
- **Abstraction:** `LLMBackend` protocol: `load()`, `unload()`, `stream(messages, params) -> AsyncIterator[Token]`, `generate_json(messages, schema)`, `info()`. Backends: `LlamaCppBackend` (default), `OllamaBackend` (optional).

## 3. Speech recognition comparison

| Engine | Accuracy | CPU/RAM | Streaming | Notes |
|---|---|---|---|---|
| **whisper.cpp** (tiny.en/base.en/small.en, quantised) | Best of the set; handles technical vocabulary far better; supports `initial_prompt` to bias engineering terms | base.en ≈ light, small.en ≈ moderate; AVX-512 helps | Pseudo (chunked) | **Recommended for command/dictation transcription**, run per-utterance after VAD, not continuously |
| **Vosk** (small en-us model ~50 MB) | Noticeably weaker, esp. jargon | Very low | True streaming | Good fallback / low-latency "stop" detection |
| faster-whisper (CTranslate2) | Same as Whisper | CPU int8, fast | Chunked | Strong alternative; extra dependency (ctranslate2). Benchmark vs whisper.cpp |
| Moonshine / sherpa-onnx models | Good for size | Very low | Yes | Worth a look in Phase 2 **[verify]** |

**Recommendation:** pipeline = always-on **openWakeWord** ("hey/hello Alfred" — a custom "Hello Alfred" model must be trained or approximated; openWakeWord ships only some pre-trained words **[verify]**; fallback: Vosk constrained-grammar keyword spotting) → **Silero VAD** to find utterance end → **whisper.cpp base.en/small.en** transcribes that clip only. Benchmark base vs small on your voice and technical vocabulary.

## 4. TTS recommendation
- **Piper** (onnx, CPU, very fast, streaming-friendly, tiny RAM). Choose among the **en_GB** voices (e.g. `alan`, `northern_english_male` families) and audition for the deep, calm, refined tone **[verify available voices/quality]**. Tune `length_scale` (pace) and sentence-silence for pauses.
- Alternatives to audition: Kokoro-82M (British male voices exist; higher quality, heavier) **[verify]**. Coqui XTTS is not recommended (heavy, cloning-oriented).
- Project rule: **no cloning of a real person (e.g. Michael Caine)**. Style target only; a custom voice is supported only if you supply authorised training data/model.
- Features: sentence-level streaming (speak sentence 1 while LLM writes sentence 2), disk cache keyed by `hash(text, voice, speed)`, pronunciation dictionary (YAML: `ROS2 → "R O S two"`, `MOSFET → "moss-fet"`, `PID → "P I D"`, math-expression verbaliser for `∫`, `dx/dt`, etc.), separate display text vs spoken text, instant interruption.

## 5. Software architecture

**Style:** single Python process, `asyncio` core + typed **event bus**; CPU-heavy inference in worker threads/processes (llama.cpp and onnx release the GIL; whisper.cpp in subprocess or thread). UI (PySide6/qasync) is just another bus client, so the whole system runs headless/CLI first.

```
                    ┌──────────────────────── Event Bus (asyncio, typed events) ───────────────────────┐
 Mic ─► AudioIn ─► WakeWord ─► VAD ─► STT ─────────────────►                                           │
                                                          Orchestrator (core/assistant)                │
 CLI / GUI text input ──────────────────────────────────►   • state machine (IDLE/LISTENING/THINKING/    │
                                                              SPEAKING/ACTING)                          │
                                                            • context builder (persona + memory + RAG)  │
                                                            • Router: fast-path rules → LLM JSON intent │
                                                                   │            │            │         │
                                                                   ▼            ▼            ▼         │
                                                             LLM Engine   Memory/Knowledge   Tool Executor
                                                             (stream)     (SQLite+vectors)   (permission gate)
                                                                   │                              │     │
                                                                   └──► sentence splitter ─► TTS ─► AudioOut
                                                            ◄── "Alfred, stop" (KillSwitch: highest priority) ──
```

**Key design decisions (and why):**
1. **Event bus + protocols, not deep class hierarchies.** Every component implements a small `Protocol` (STT, TTS, LLM, Retriever, Tool). Swappable, mockable in tests. Avoids over-abstraction: only where you genuinely expect replacement (LLM, STT, TTS, embedder, vector store).
2. **Resource manager (`core/resources.py`).** Owns the RAM/CPU budget: per-component thread limits (e.g. LLM 4 threads, STT 4 while LLM idle, UI/others 1), LRU load/unload of heavy models (STT unloaded after N s idle; LLM kept warm or unloaded on idle timeout), refuses loads that would breach `max_ram_gb`, uses `psutil` to watch free RAM/swap and degrade gracefully (shrink ctx, unload STT, switch to smaller model).
3. **State machine** prevents feedback loops (ALFRED hearing its own TTS): mic gated/AEC-lite while SPEAKING except wake-word/"stop" path.
4. **Kill switch** is a separate always-on lightweight path (wake-word model + Vosk grammar "stop") that sets a global `cancel` token: cancels LLM stream, flushes audio, rejects tool execution until re-armed.
5. **Degradation:** each subsystem has `available`/`status`; UI & CLI work if voice or LLM fails.

## 6. Memory & knowledge design
- **SQLite** (one `alfred.db`, WAL mode) tables: `conversations`, `messages`, `facts` (id, key, value, category, **provenance**: user_stated | user_confirmed | inferred, confidence, created/updated, sensitive flag), `projects`, `tasks`, `learning_progress`, `flashcards`/`reviews` (SM-2 spaced repetition), `documents`, `chunks`, `tool_audit_log`.
- **Layers:** Working = in-RAM current context (token-budgeted); Short-term = recent conversations with decay/summarisation; Long-term = `facts` table (only **user-confirmed** facts: ALFRED *proposes* "Shall I remember that…?"; never auto-stores secrets — regex/classifier filter for passwords/keys/tokens/IDs); Knowledge = documents/chunks + vectors.
- **Conversation history ≠ verified facts** is enforced by schema (separate tables + provenance field).
- **Vector store: recommend `sqlite-vec` or FAISS-CPU (flat/HNSW) over ChromaDB** — Chroma pulls many dependencies and RAM; at personal scale (≤ ~200k chunks) FAISS or even numpy brute-force is plenty. Decide via Phase 3 benchmark. Embeddings: `bge-small-en-v1.5` or `all-MiniLM-L6-v2` via onnxruntime (CPU, ~100–150 MB model) **[verify]**.
- **RAG pipeline:** PDF → text with page numbers (PyMuPDF) → classify into the 5 categories/subtopics (keyword + embedding similarity to category descriptions, user can override) → structure-aware chunking (~300–500 tokens, overlap, keep headings/equations/code blocks, store `doc, page, section`) → embed → index → hybrid search (BM25 via SQLite FTS5 + vector, reranked) → context builder labels each snippet `[S1 Doc.pdf p.123]` → prompt forces "answer from sources, cite [S#], say 'not found in library' otherwise"; response renderer shows *Retrieved* vs *ALFRED's explanation* distinctly. Citations are generated **from retrieval metadata, never by the LLM**, so they cannot be invented.
- Math/equation PDFs: plain-text extraction mangles equations; flag low-quality pages; OCR optional later (Tesseract) **[verify]**.

## 7. Security & permission architecture
- ALFRED runs as your normal user, never root, no sudo ever invoked directly. Level-3 elevated actions are only *prepared as a command text for you to run yourself in a terminal*.
- **Tool contract:** `Tool{id, description, args_schema (pydantic), permission_level, validate(), execute(), result schema, audit}`. LLM only emits `{tool, args}` JSON → validated against schema → **PolicyEngine** decides → executor. The LLM never gets a raw shell.
- **Levels:** L1 auto (read-only within allowed roots, sysinfo, open app from allowlist, search); L2 confirm (show exact diff/command/paths; confirm by click, typed "yes", or voice "confirm" — voice confirm only for L2); L3 restricted (typed confirmation in UI/terminal only, re-prompt with the exact target, cooling delay, never voice-only, and dry-run first).
- **Hard rules independent of the LLM:** path allowlist/denylist (`~/.ssh`, `~/.gnupg`, browser profiles, `/etc`, `/boot`, `/dev`, credentials → L3 or blocked), path canonicalisation (resolve symlinks, `..`), no overwrite without backup (`.alfred_bak`/trash instead of delete — use `gio trash`), terminal tool = **argv allowlist with no shell=True**, no pipes/redirects/`;`/`$()` unless a parsed, validated form; resource/time limits on subprocesses; dangerous-pattern denylist (`rm -rf`, `mkfs`, `dd`, `chmod -R`, `curl|sh`, etc.) → L3/block.
- **Prompt-injection defence:** text from files, PDFs, web or terminal output is *data*, never instructions; tool calls triggered while processing untrusted content require confirmation.
- **Audit log:** append-only JSONL + SQLite of every proposed/approved/denied/executed action. Emergency stop = kill switch (above), also a GUI button and `Ctrl+Alt+Esc`-style hotkey.
- **Network:** default policy `offline`; any network tool is a separate opt-in permission with a visible indicator; no telemetry; model downloads are explicit user-run commands. Online/offline indicator reflects both connectivity and whether network use is permitted.

## 8. Proposed directory structure
```
alfred_AI_opensource/
├── README.md  pyproject.toml  requirements.lock   .gitignore  Makefile
├── config/        default.yaml  models.yaml  audio.yaml  permissions.yaml  pronunciations.yaml  persona.yaml
├── docs/          architecture.md  decisions/ (ADRs)  setup.md  benchmarks/
├── scripts/       setup_env.sh  download_models.sh  bench_llm.py  bench_stt.py  check_hardware.py
├── data/          (gitignored) models/ db/ vectors/ library/ cache/tts/ logs/
├── src/alfred/
│   ├── __main__.py  app.py                # wiring, startup/shutdown
│   ├── core/      events.py bus.py orchestrator.py state.py router.py context.py resources.py killswitch.py
│   ├── config/    settings.py (pydantic) loader.py
│   ├── logging_/  setup.py
│   ├── llm/       base.py llamacpp.py ollama.py prompts.py grammars/ structured.py
│   ├── audio/     devices.py capture.py playback.py vad.py wakeword.py
│   ├── stt/       base.py whispercpp.py vosk_kws.py
│   ├── tts/       base.py piper.py cache.py pronounce.py speak_queue.py
│   ├── memory/    db.py schema.sql working.py shortterm.py longterm.py facts_policy.py sensitive_filter.py
│   ├── knowledge/ ingest.py pdf.py classify.py chunk.py embed.py index.py retrieve.py cite.py taxonomy.yaml
│   ├── tools/     base.py registry.py policy.py paths.py audit.py  fs.py apps.py sysinfo.py terminal.py python_run.py project.py web.py
│   ├── learning/  tutor.py quiz.py flashcards.py srs.py progress.py templates/
│   ├── projects/  inspector.py
│   └── ui/        main_window.py chat.py panels/ (memory, library, tasks, monitor, settings) theme.qss bridge.py (qasync)
└── tests/         unit/ integration/ reliability/ (tool-call JSON suite) fixtures/
```
Dependencies pinned in `requirements.lock`, isolated `.venv`; heavy ones (PySide6, faiss) optional extras so early phases stay light.

## 9. Communication flow (voice turn)
1. `AudioIn` frames → `WakeWord` (tiny onnx, always on, ~1 core fraction) → emits `WakeDetected`.
2. VAD records until silence → `UtteranceCaptured(wav)`; resources.py loads STT if unloaded.
3. STT → `TranscriptReady(text)`; text input from CLI/GUI emits the same event.
4. Orchestrator: kill-word check → Router (fast rules, else LLM constrained-JSON intent) → branches: *chat*, *knowledge question* (retrieve → cite), *tool call* (validate → PolicyEngine → confirm if needed → execute → structured result back into context), *memory proposal*.
5. LLM streams tokens → sentence splitter → `SpeakQueue` (TTS synth in thread, playback gapless) while UI shows text. Spoken text ≠ display text (code/equations summarised aloud).
6. `StopRequested` anywhere → cancels the token stream, clears speak queue, blocks tool executor, returns to IDLE.

## 10. Bottlenecks & mitigations
| Risk | Mitigation |
|---|---|
| Low free RAM/swap already in use now | Enforced RAM budget, close-heavy-apps advice, bigger swap/zram, unload STT/LLM when idle |
| Only 8 GB disk free | Single model set, GGUF Q4, data dir relocatable to other partition; document disk plan before downloads |
| STT + LLM contention for 4 physical cores | Serialise: never run whisper and LLM generation simultaneously; thread caps; `nice`/cgroup lowering priority so desktop stays responsive |
| LLM prompt processing latency with long RAG context | Cap retrieved context (~1.5–2k tokens), prompt-cache persona prefix, limited ctx (4k default) |
| Time-to-first-audio | Sentence-streamed TTS, short responses by default for voice mode |
| Thermal throttling of the laptop | Benchmarks run sustained (not just burst); expose thread limits |
| Small-model hallucination / bad JSON | Grammar-constrained output, reliability suite gate, RAG "not found" rule |
| Self-hearing feedback | State-gated mic, push-to-talk fallback |
| Embedding/indexing large PDFs hogging CPU | Background ingest at low priority, resumable, one doc at a time |

## 11. Roadmap (realistic, each phase ends with tests + a demo)
| Phase | Scope | Exit criteria |
|---|---|---|
| **0** | This doc approved; decide disk/RAM plan (see questions) | Approval |
| **1 Foundation** (≈1–2 wk) | venv, project skeleton, config/logging, resource monitor, llama.cpp build/install, download Qwen3-1.7B Q4, CLI chat with streaming, `LLMBackend` interface, **benchmark script** (tok/s, TTFT, RAM) across candidates, JSON-reliability harness | Measured numbers recorded in `docs/benchmarks/`; model chosen by data |
| **2 Voice** (≈2 wk) | audio devices, openWakeWord, Silero VAD, whisper.cpp, Piper + voice audition, speak queue, interruption, kill word | "Hello Alfred … stop" works reliably; WER spot-check on technical terms |
| **3 Memory** (≈1–2 wk) | SQLite schema, conversation store, fact proposal/confirm flow, sensitive filter, inspect/delete CLI, embeddings + vector store choice by benchmark | Dedup + delete verified by tests |
| **4 Knowledge/RAG** (≈2 wk) | ingest/classify/chunk/index, hybrid retrieval, citations, "not found" behaviour | Eval set of Q&A over your own PDFs; citations all verifiable |
| **5 Computer control** (≈2 wk) | tool framework, policy engine, audit log, fs/apps/sysinfo/terminal tools | Security test-suite (path traversal, injection, denylist) green before enabling LLM-driven L2 |
| **6 Learning & dev** (≈2 wk) | tutor templates (PID-style 7-part), quiz/flashcards/SRS, project inspector | Usable daily |
| **7 Desktop UI** (≈2–3 wk) | PySide6 shell over the existing bus, panels, indicators | Everything works headless AND in UI |
| **8 Optimisation** (ongoing) | profiling, quant/model tuning, idle unloading, startup (systemd --user), soak tests | Sustained-use report |

## 12. Open items I'll confirm during Phase 1 (not assumed)
- Exact availability/names of Qwen3 / "Qwen3.5 0.8B" GGUFs and licences.
- Whether a "Hello Alfred" openWakeWord model must be trained (else Vosk-grammar fallback or "Hey Jarvis"-style stock word as a placeholder).
- Which Piper en_GB voice best matches the target tone (audition clips).
- Free RAM/disk reality (see section 1) — may need to clear disk space/relocate data dir.

## Verification of this plan
This is a design deliverable: you review it; on approval, Phase 1 starts with `scripts/check_hardware.py` and the benchmark harness, whose measured output replaces every **[verify]** above.
