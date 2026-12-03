"""Sentence embeddings with bge-small-en-v1.5 (int8 ONNX, CPU) for semantic memory search."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("alfred.memory.embeddings")
DIM = 384


class Embedder:
    def __init__(self, model_dir: Path, threads: int = 1) -> None:
        self.model_dir = Path(model_dir)
        self.threads = threads
        self._session = None
        self._tok = None

    def load(self) -> None:
        if self._session is not None:
            return
        onnx = self.model_dir / "model_quantized.onnx"
        tok = self.model_dir / "tokenizer.json"
        if not (onnx.is_file() and tok.is_file()):
            raise FileNotFoundError(f"embedding model missing in {self.model_dir}")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        self._session = ort.InferenceSession(str(onnx), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self._tok = Tokenizer.from_file(str(tok))
        self._tok.enable_truncation(max_length=256)
        self._tok.enable_padding()
        log.info("embedding model loaded: %s", self.model_dir.name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (N, 384) float32 array of L2-normalised CLS embeddings."""
        if self._session is None:
            self.load()
        enc = self._tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        types = np.zeros_like(ids)
        out = self._session.run(None, {"input_ids": ids, "attention_mask": mask,
                                       "token_type_ids": types})[0]
        cls = out[:, 0, :].astype(np.float32)
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        return cls / np.maximum(norms, 1e-12)


def to_blob(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)
