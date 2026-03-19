from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .chunking import overlapping_window_chunk
from .embedding import build_embedding
from .parsers import parse_file
from .retrieval import bm25_search, bm25_search_indexed, dense_search, normalize_scores, rrf_fusion
from .storage import SQLiteStore


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DeepResearchRAG:
    def __init__(
        self,
        db_path: str = "data/rag.db",
        *,
        chunk_size: int = 220,
        overlap: int = 40,
        embedding_backend: str = "hash",
        embedding_model_name: Optional[str] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.store = SQLiteStore(db_path)
        self.embedding = build_embedding(embedding_backend, model_name=embedding_model_name)

    def _index_document(
        self,
        *,
        document_id: str,
        title: str,
        text: str,
        source_type: str,
        source_path: Optional[str],
        metadata: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        now = _now_iso()
        metadata = metadata or {}
        title_vector = self.embedding.embed_texts([title]).tolist()[0] if title else None

        self.store.upsert_document(
            document_id=document_id,
            title=title,
            source_type=source_type,
            source_path=source_path,
            metadata=metadata,
            title_embedding_json=json.dumps(title_vector, ensure_ascii=False) if title_vector else None,
            title_embedding_model=self.embedding.model_name if title_vector else None,
            now_iso=now,
        )
        chunks = overlapping_window_chunk(text, self.chunk_size, self.overlap)
        chunk_texts = [c.content for c in chunks]
        vectors = self.embedding.embed_texts(chunk_texts).tolist() if chunk_texts else []

        payload = []
        for c, vec in zip(chunks, vectors):
            payload.append(
                {
                    "id": str(uuid.uuid4()),
                    "chunk_index": c.chunk_index,
                    "content": c.content,
                    "token_count": c.token_count,
                    "embedding_json": json.dumps(vec, ensure_ascii=False),
                    "embedding_model": self.embedding.model_name,
                    "created_at": now,
                }
            )

        self.store.replace_chunks(document_id=document_id, chunks=payload)
        return {
            "document_id": document_id,
            "title": title,
            "chunk_count": len(payload),
            "embedding_model": self.embedding.model_name,
        }

    # CRUD
    def add_text(
        self,
        *,
        title: str,
        text: str,
        source_type: str = "manual",
        source_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        document_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        document_id = document_id or str(uuid.uuid4())
        return self._index_document(
            document_id=document_id,
            title=title,
            text=text,
            source_type=source_type,
            source_path=source_path,
            metadata=metadata,
        )

    def add_file(
        self,
        path: str,
        *,
        title: Optional[str] = None,
        source_type: str = "local_file",
        metadata: Optional[Dict[str, Any]] = None,
        document_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        p = Path(path)
        text = parse_file(str(p))
        return self.add_text(
            title=title or p.name,
            text=text,
            source_type=source_type,
            source_path=str(p),
            metadata=metadata,
            document_id=document_id,
        )

    def update_document(
        self,
        document_id: str,
        *,
        title: Optional[str] = None,
        text: Optional[str] = None,
        file_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        old = self.store.get_document(document_id)
        if not old:
            raise KeyError(f"文档不存在: {document_id}")

        if file_path is not None:
            text = parse_file(file_path)
        if text is None:
            chunks = self.store.all_chunks()
            text = " ".join(
                c["content"] for c in chunks if c["document_id"] == document_id
            )

        merged_metadata = old["metadata"]
        if metadata:
            merged_metadata.update(metadata)

        return self._index_document(
            document_id=document_id,
            title=title or old["title"],
            text=text,
            source_type=old["source_type"],
            source_path=old["source_path"],
            metadata=merged_metadata,
        )

    def delete_document(self, document_id: str) -> bool:
        return self.store.delete_document(document_id)

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get_document(document_id)

    def list_documents(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        return self.store.list_documents(limit=limit, offset=offset)

    # Retrieval
    def search(self, query: str, *, top_k: int = 10, method: str = "hybrid") -> List[Dict[str, Any]]:
        method = method.lower()

        if method == "bm25":
            indexed = bm25_search_indexed(query, self.store, top_k)
            if indexed:
                return normalize_scores(indexed)
            chunks = self.store.all_chunks()
            return normalize_scores(bm25_search(query, chunks, top_k))
        if method == "dense":
            chunks = self.store.all_chunks()
            return normalize_scores(dense_search(query, chunks, self.embedding, top_k))
        if method == "hybrid":
            chunks = self.store.all_chunks()
            bm25_res = bm25_search_indexed(query, self.store, max(top_k * 3, 20))
            if not bm25_res:
                bm25_res = bm25_search(query, chunks, max(top_k * 3, 20))
            dense_res = dense_search(query, chunks, self.embedding, max(top_k * 3, 20))
            fused = rrf_fusion(bm25_res, dense_res, top_k=top_k)
            return normalize_scores(fused)
        raise ValueError("method 仅支持: bm25 / dense / hybrid")
