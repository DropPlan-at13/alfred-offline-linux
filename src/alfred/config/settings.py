"""Typed configuration loaded from YAML. Unknown keys are rejected so typos fail loudly."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"


@dataclass
class LLMSettings:
    backend: str = "llamacpp"
    model_path: str = "data/models/Qwen3-1.7B-Q4_K_M.gguf"
    n_ctx: int = 4096
    n_threads: int = 4
    n_batch: int = 256
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int = 512
    no_think: bool = True
    system_prompt: str = "You are ALFRED."


@dataclass
class ResourceSettings:
    max_ram_gb: float = 6.0
    min_free_ram_gb: float = 1.0


@dataclass
class LoggingSettings:
    level: str = "INFO"
    file: str = "data/logs/alfred.log"


@dataclass
class VoiceSettings:
    input_device: str | int | None = None    # None = system default input
    output_device: str | int | None = None   # None = system default output
    vad_aggressiveness: int = 2              # webrtcvad 0 (lenient) .. 3 (strict)
    silence_ms: int = 450                    # silence that ends an utterance
    voice_max_tokens: int = 160              # spoken replies are short; caps time to finish speaking
    max_utterance_s: float = 15.0
    listen_timeout_s: float = 8.0            # back to idle if no speech after wake
    wake_phrase: str = "hello alfred"
    stop_phrase: str = "alfred stop"
    kws_model: str = "data/models/voice/vosk-model-small-en-us-0.15"
    whisper_model: str = "data/models/voice/ggml-base.en-q5_1.bin"
    whisper_threads: int = 4
    whisper_prompt: str = ("Engineering and programming terms: PID, MOSFET, op-amp, ROS2, "
                           "MoveIt2, Python, Linux, Kalman filter, SCADA, PLC.")
    tts_model: str = "data/models/voice/en_GB-alan-medium.onnx"
    tts_speed: float = 1.0                   # 1.0 normal; <1 slower
    reply_style: str = ("Reply in at most three short sentences unless asked for detail. "
                        "No markdown, lists or code blocks: the reply is spoken aloud.")
    tts_cache_dir: str = "data/cache/tts"
    pronunciations: str = "config/pronunciations.yaml"


@dataclass
class MemorySettings:
    db_path: str = "data/memory/alfred.db"
    embedding_dir: str = "data/models/embed/bge-small-en-v1.5"
    duplicate_threshold: float = 0.93   # cosine similarity at which a new fact counts as a duplicate
    retrieval_threshold: float = 0.40   # minimum similarity for a fact to be put in the prompt
    top_k: int = 5


@dataclass
class LibrarySettings:
    chunk_words: int = 170        # keep under the embedding model's 256-token window
    overlap_words: int = 30
    top_k: int = 4                # passages given to the model per question
    min_similarity: float = 0.55  # best passage must reach this to count as 'found in library'


@dataclass
class VisionSettings:
    model_path: str = "data/models/vision/mobilenetv2-12.onnx"
    labels_path: str = "data/models/vision/imagenet_classes.txt"
    camera_index: int = 0
    settle_seconds: float = 1.5       # camera runs this long before the first picture (auto-exposure)
    top_k: int = 3
    backend: str = "clip"             # "clip" (open vocabulary, default) or "imagenet" (1000 classes)
    clip_dir: str = "data/models/vision/clip"
    label_extra: str = "config/vision_labels_extra.txt"
    min_confidence: float = 0.10      # confident: top guess must reach this AND be min_ratio x the second
    maybe_confidence: float = 0.04    # 'maybe': named as a guess only, never looked up
    min_ratio: float = 1.30
    preview_fps: float = 5.0          # live preview frame rate (no classification while previewing)
    online_lookup: bool = True        # send only the label text to Wikipedia; never the image
    wiki_language: str = "en"
    lookup_timeout_s: float = 6.0


@dataclass
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    resources: ResourceSettings = field(default_factory=ResourceSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    library: LibrarySettings = field(default_factory=LibrarySettings)
    vision: VisionSettings = field(default_factory=VisionSettings)

    def resolve(self, relative: str) -> Path:
        """Turn a project-relative path from config into an absolute path."""
        p = Path(relative)
        return p if p.is_absolute() else PROJECT_ROOT / p


def _build(cls: type, data: dict[str, Any], section: str):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in [{section}]: {sorted(unknown)}")
    return cls(**data)


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from YAML; missing sections fall back to dataclass defaults."""
    path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown_top = set(raw) - {"llm", "resources", "logging", "voice", "memory", "library", "vision"}
    if unknown_top:
        raise ValueError(f"Unknown top-level config section(s): {sorted(unknown_top)}")
    return Settings(
        llm=_build(LLMSettings, raw.get("llm", {}), "llm"),
        resources=_build(ResourceSettings, raw.get("resources", {}), "resources"),
        logging=_build(LoggingSettings, raw.get("logging", {}), "logging"),
        voice=_build(VoiceSettings, raw.get("voice", {}), "voice"),
        memory=_build(MemorySettings, raw.get("memory", {}), "memory"),
        library=_build(LibrarySettings, raw.get("library", {}), "library"),
        vision=_build(VisionSettings, raw.get("vision", {}), "vision"),
    )
