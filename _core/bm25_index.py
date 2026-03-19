from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List

from .storage import SQLiteStore


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def tokenize_for_bm25(text: str) -> List[str]:
    return re.findall(r"\w+", (text or "").lower())


def build_persistent_bm25_index(
    store: SQLiteStore,
    *,
    posting_batch_size: int = 50000,
) -> Dict[str, Any]:
    """
    为当前数据库 chunks 构建持久化 BM25 倒排索引并写入 SQLite。
    """
    rows = store.get_chunk_text_rows()
    chunk_count = len(rows)
    if chunk_count == 0:
        store.clear_bm25_index()
        store.set_bm25_meta("chunk_count", "0")
        store.set_bm25_meta("term_count", "0")
        store.set_bm25_meta("avgdl", "0")
        store.set_bm25_meta("built_at", _now_iso())
        return {"chunk_count": 0, "term_count": 0, "posting_count": 0, "avgdl": 0.0}

    df_counter: Counter[str] = Counter()
    posting_rows: List[Dict[str, Any]] = []
    chunk_stat_rows: List[Dict[str, Any]] = []
    total_doc_len = 0

    store.clear_bm25_index()
    posting_count = 0

    for row in rows:
        chunk_id = row["chunk_id"]
        tokens = tokenize_for_bm25(row["content"])
        dl = len(tokens)
        total_doc_len += dl
        if dl == 0:
            continue
        chunk_stat_rows.append({"chunk_id": chunk_id, "dl": int(dl)})
        tf_counter = Counter(tokens)
        for term in tf_counter.keys():
            df_counter[term] += 1
        for term, tf in tf_counter.items():
            posting_rows.append(
                {
                    "term": term,
                    "chunk_id": chunk_id,
                    "tf": int(tf),
                    "dl": int(dl),
                }
            )
        if len(posting_rows) >= posting_batch_size:
            store.save_bm25_postings(posting_rows)
            posting_count += len(posting_rows)
            posting_rows = []

    if posting_rows:
        store.save_bm25_postings(posting_rows)
        posting_count += len(posting_rows)
    if chunk_stat_rows:
        store.save_bm25_chunk_stats(chunk_stat_rows)

    n = float(chunk_count)
    term_rows: List[Dict[str, Any]] = []
    for term, df in df_counter.items():
        # 常见 BM25 idf 变体，+1 防止出现负值
        idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
        term_rows.append({"term": term, "df": int(df), "idf": float(idf)})
    store.save_bm25_terms(term_rows)

    avgdl = total_doc_len / n if n > 0 else 0.0
    store.set_bm25_meta("chunk_count", str(chunk_count))
    store.set_bm25_meta("term_count", str(len(term_rows)))
    store.set_bm25_meta("posting_count", str(posting_count))
    store.set_bm25_meta("avgdl", str(avgdl))
    store.set_bm25_meta("total_dl", str(total_doc_len))
    store.set_bm25_meta("built_at", _now_iso())
    store.set_bm25_meta("tokenizer", r"\w+ lower")

    return {
        "chunk_count": chunk_count,
        "term_count": len(term_rows),
        "posting_count": posting_count,
        "avgdl": avgdl,
    }
