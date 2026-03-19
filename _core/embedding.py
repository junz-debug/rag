from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np


class BaseEmbedding(ABC):
    model_name: str

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class HashEmbedding(BaseEmbedding):
    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension
        self.model_name = f"hash-{dimension}"

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for token in text.split():
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dimension
            sign = 1.0 if (h & 1) else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts])


class SentenceTransformerEmbedding(BaseEmbedding):
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5") -> None:
        # Use Hugging Face mirror when user has not configured endpoint manually.
        # This must be set before importing sentence-transformers/transformers.
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers 未安装，无法使用 BGE embedding"
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, trust_remote_code=True)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


def build_embedding(backend: str = "hash", model_name: Optional[str] = None) -> BaseEmbedding:
    backend = backend.lower()
    if backend == "hash":
        return HashEmbedding()
    if backend in {"bge", "sentence-transformers"}:
        return SentenceTransformerEmbedding(model_name or "BAAI/bge-small-zh-v1.5")
    if backend in {"qwen3", "qwen3-0.6b", "qwen"}:
        return SentenceTransformerEmbedding(
            model_name or "Qwen/Qwen3-Embedding-0.6B"
        )
    raise ValueError(f"未知 embedding backend: {backend}")
