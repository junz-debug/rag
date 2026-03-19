from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from rank_bm25 import BM25Okapi

from .embedding import BaseEmbedding
from .storage import SQLiteStore


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def dense_search(
    query: str,
    chunks: List[Dict[str, Any]],
    embedding_model: BaseEmbedding,
    top_k: int,
) -> List[Dict[str, Any]]:
    if not chunks:
        return []
    q_vec = embedding_model.embed_texts([query])[0]
    target_dim = q_vec.shape[0]
    matrix = []
    valid_chunks = []
    for c in chunks:
        raw = c.get("embedding_json")
        if not raw:
            continue
        vec = np.asarray(json.loads(raw), dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != target_dim:
            continue
        matrix.append(vec)
        valid_chunks.append(c)
    if not valid_chunks:
        return []
    m = np.vstack(matrix)
    denom = np.linalg.norm(m, axis=1) * (np.linalg.norm(q_vec) + 1e-12)
    scores = (m @ q_vec) / (denom + 1e-12)
    order = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(order, start=1):
        c = valid_chunks[int(idx)]
        results.append(
            {
                "rank": rank,
                "score": float(scores[int(idx)]),
                "method": "dense",
                "chunk_id": c["chunk_id"],
                "document_id": c["document_id"],
                "title": c["title"],
                "source_type": c["source_type"],
                "source_path": c["source_path"],
                "chunk_index": c["chunk_index"],
                "content": c["content"],
            }
        )
    return results


def bm25_search(query: str, chunks: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    if not chunks:
        return []
    tokenized = [_tokenize(c["content"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(_tokenize(query))
    order = np.argsort(scores)[::-1][:top_k]
    results = []
    for rank, idx in enumerate(order, start=1):
        c = chunks[int(idx)]
        results.append(
            {
                "rank": rank,
                "score": float(scores[int(idx)]),
                "method": "bm25",
                "chunk_id": c["chunk_id"],
                "document_id": c["document_id"],
                "title": c["title"],
                "source_type": c["source_type"],
                "source_path": c["source_path"],
                "chunk_index": c["chunk_index"],
                "content": c["content"],
            }
        )
    return results


def bm25_search_indexed(
    query: str,
    store: SQLiteStore,
    top_k: int,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[Dict[str, Any]]:
    """
    使用 SQLite 中持久化的 BM25 倒排索引执行检索。
    """
    if not store.has_valid_bm25_index():
        return []
    q_terms = _tokenize(query)
    if not q_terms:
        return []
    rows = store.query_bm25_postings(q_terms)
    if not rows:
        return []
    meta = store.get_bm25_meta()
    try:
        avgdl = float(meta.get("avgdl", "0"))
    except ValueError:
        avgdl = 0.0
    if avgdl <= 0:
        return []

    score_map: Dict[str, float] = defaultdict(float)
    item_map: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        tf = float(r["tf"])
        dl = float(r["dl"])
        idf = float(r["idf"])
        denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
        score = idf * (tf * (k1 + 1.0)) / (denom + 1e-12)
        cid = r["chunk_id"]
        score_map[cid] += score
        if cid not in item_map:
            item_map[cid] = {
                "chunk_id": r["chunk_id"],
                "document_id": r["document_id"],
                "title": r["title"],
                "source_type": r["source_type"],
                "source_path": r["source_path"],
                "chunk_index": r["chunk_index"],
                "content": r["content"],
            }
    ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:top_k]
    out: List[Dict[str, Any]] = []
    for rank, (cid, score) in enumerate(ranked, start=1):
        item = dict(item_map[cid])
        item["rank"] = rank
        item["score"] = float(score)
        item["method"] = "bm25_indexed"
        out.append(item)
    return out


def rrf_fusion(*rank_lists: List[Dict[str, Any]], k: int = 60, top_k: int = 10) -> List[Dict[str, Any]]:
    score_map: Dict[str, float] = {}
    best_item_map: Dict[str, Dict[str, Any]] = {}
    source_map: Dict[str, List[str]] = {}

    for lst in rank_lists:
        for i, item in enumerate(lst):
            cid = item["chunk_id"]
            rrf_score = 1.0 / (k + i + 1)
            score_map[cid] = score_map.get(cid, 0.0) + rrf_score
            best_item_map[cid] = item
            source_map.setdefault(cid, []).append(item["method"])

    merged = sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:top_k]
    out: List[Dict[str, Any]] = []
    for rank, (cid, score) in enumerate(merged, start=1):
        item = dict(best_item_map[cid])
        item["rank"] = rank
        item["score"] = float(score)
        item["method"] = "hybrid_rrf"
        item["sub_methods"] = sorted(set(source_map.get(cid, [])))
        out.append(item)
    return out


def normalize_scores(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not results:
        return results
    vals = [r["score"] for r in results]
    lo = min(vals)
    hi = max(vals)
    if math.isclose(lo, hi):
        for r in results:
            r["norm_score"] = 1.0
        return results
    for r in results:
        r["norm_score"] = (r["score"] - lo) / (hi - lo)
    return results
