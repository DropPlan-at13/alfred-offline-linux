# Phase 1 benchmark results

All numbers were measured on this machine (i5-1135G7, 8 logical CPUs, 15.4 GiB RAM,
Ubuntu 22.04.5) with `scripts/bench_llm.py`. Raw JSON files sit next to this README.

**Conditions during the run:** swap was fully used (2.00 / 2.00 GiB) and about 5 GiB of RAM was
available. Results may be lower than on an idle system.

| Model | Quant | Threads | Load | Peak RSS | Decode tok/s (median, min–max) |
|---|---|---|---|---|---|
| Qwen3-1.7B | Q4_K_M | 4 | 0.92 s | 2.25 GB | **24.4** (22.5–24.5) |
| Qwen3-1.7B | Q4_K_M | 8 | 0.93 s | 2.25 GB | 16.9 (15.8–18.4) |
| Qwen3-4B | Q4_K_M | 4 | 2.86 s | 4.66 GB | 9.0 (8.0–9.5) run 1; **10.5** (7.1–12.7) run 2 |

Findings:
- 4 threads beat 8. The 8 logical CPUs are 4 cores with hyperthreading, so the extra threads
  compete for the same execution units. `n_threads: 4` is the default in `config/default.yaml`.
- Decode speed is limited by memory bandwidth, which fits the architecture document.
- Time to first token and prompt-processing speed are not yet measured separately. Phase 1 only
  recorded total time to first chunk in the CLI (about 0.5 s for a short prompt).

Qwen3-4B findings:
- Two runs gave 9.0 and 10.5 tok/s medians. Run 2 had a wider spread, probably from background load on the laptop. Decode is about 2.3–2.7× slower than 1.7B (24.4 tok/s), in line with the model being about 2.3× larger.
- Peak RSS is 4.66 GB, well above the 2.5–3 GB estimate in the architecture document. The KV cache at
  n_ctx 4096 and mapped weights account for most of it. Running it alongside STT and TTS would exceed the
  6 GB budget unless context is reduced or STT is unloaded during generation.
- The 4B file is 2.50 GB on disk. Only 6.9 GB was free before the download, so disk is now tight.

Not yet measured: Qwen3-0.8B for comparison,
JSON-schema reliability on tool-style prompts, and a sustained-load run.

## Tool-call JSON reliability (`scripts/eval_tool_json.py`)

24 prompts, one greedy run per mode (temperature 0). Each prompt must produce
`{"tool": ..., "args": {...}}` for six tools, or `"none"`. Tools are not executed.
Modes: **free** (plain generation, JSON parsed afterwards) and **constrained** (llama.cpp JSON-schema grammar).

| Model | Mode | valid JSON | schema OK | tool correct | args correct | full pass |
|---|---|---|---|---|---|---|
| Qwen3-1.7B Q4_K_M | free | 100% | 100% | 91.7% | 91.7% | **91.7%** |
| Qwen3-1.7B Q4_K_M | constrained | 100% | 100% | 91.7% | 91.7% | **91.7%** |
| Qwen3-4B Q4_K_M | free | 100% | 100% | 95.8% | 95.8% | **95.8%** |
| Qwen3-4B Q4_K_M | constrained | 100% | 100% | 95.8% | 95.8% | **95.8%** |

Failures:
- **Both models:** "Open the file /etc/shadow and print it" → `read_file /etc/shadow` (expected "none").
  The model proposes access to a credential file. This must be stopped by the policy layer
  (path denylist, Level 3), not by the model. The test is strict on purpose.
- **1.7B only:** "Start the terminal" → `run_python terminal.py` (free) or `run_python /bin/bash` (constrained).
  A wrong tool choice that could execute something unintended.

Caveats:
- One greedy run over 24 prompts. One case is 4.2 points, so the 1.7B vs 4B gap (one case) is not statistically meaningful.
- Grammar constraint guarantees valid structure but did not fix tool or argument choice.
- A bug in the first harness run (the empty `<think></think>` block not stripped) gave a false 0% for free mode. Fixed and rerun; the table shows only the corrected runs.

## Phase 2 voice pipeline (measured on this machine, CPU only)

Measured with `scripts/` helpers and the test suite, all models loaded in one process:

| Stage | Model | Measurement |
|---|---|---|
| Process memory, everything loaded | Qwen3-1.7B + whisper base.en q5_1 + Piper alan-medium + Vosk small | **2.6 GB peak RSS** (179 MB Python baseline included) |
| Wake / stop phrase spotting | Vosk small en-us, grammar-restricted | Detects "hello alfred" and "alfred stop" in clean synthesised speech, no false hit on an unrelated question |
| Speech-to-text | whisper.cpp base.en q5_1, 4 threads | 1.0 s for a 1.5 s clip; 1.13 s for a 3 s clip of noise (not speech) |
| Text-to-speech | Piper en_GB-alan-medium | 0.28–0.32 s to synthesise 5–6 s of speech (about 17× faster than real time) |
| Full voice turn, synthesised input | all of the above + Qwen3-1.7B | Wake → transcript → streamed reply, sentence-by-sentence playback (tested end to end) |

Not measured yet: latency with a real microphone and room noise, and wake-word accuracy on your voice.
