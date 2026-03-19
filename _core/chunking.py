from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    chunk_index: int
    content: str
    token_count: int


def _tokenize_for_chunking(text: str) -> List[str]:
    return re.findall(r"\S+", text)


def overlapping_window_chunk(
    text: str, chunk_size: int = 220, overlap: int = 40
) -> List[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    tokens = _tokenize_for_chunking(text)
    if not tokens:
        return []

    chunks: List[Chunk] = []
    step = chunk_size - overlap
    start = 0
    idx = 0
    while start < len(tokens):
        end = min(len(tokens), start + chunk_size)
        window = tokens[start:end]
        chunks.append(
            Chunk(
                chunk_index=idx,
                content=" ".join(window),
                token_count=len(window),
            )
        )
        if end >= len(tokens):
            break
        start += step
        idx += 1
    return chunks
