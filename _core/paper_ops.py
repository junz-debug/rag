from __future__ import annotations

from typing import Any, Dict, List

from .api import DeepResearchRAG
from .arxiv_ingest import fetch_arxiv_by_title
from .retrieval import bm25_search, bm25_search_indexed, dense_search, normalize_scores, rrf_fusion


def add_paper_by_title(
    rag: DeepResearchRAG,
    title: str,
    *,
    allow_duplicate: bool = False,
    max_results: int = 8,
) -> Dict[str, Any]:
    """
    按标题新增论文：
    1) 先按标题查重；
    2) 若不存在则优先从 arXiv 拉取；
    3) 以现有库结构入库并自动生成标题/分块向量。
    """
    title = (title or "").strip()
    if not title:
        raise ValueError("title 不能为空")

    exact_docs = rag.store.find_documents_by_title(title, exact=True, limit=5)
    if exact_docs and not allow_duplicate:
        return {
            "status": "exists",
            "reason": "title_exact_match",
            "existing_count": len(exact_docs),
            "existing_docs": [{"id": d["id"], "title": d["title"]} for d in exact_docs],
        }

    paper = fetch_arxiv_by_title(title, max_results=max_results)
    if not paper:
        return {"status": "not_found", "reason": "arxiv_no_match", "query_title": title}

    paper_id = str(paper.get("paper_id") or "").strip()
    if paper_id and rag.get_document(paper_id) and not allow_duplicate:
        return {
            "status": "exists",
            "reason": "document_id_exists",
            "existing_doc_id": paper_id,
            "matched_title": paper.get("title"),
        }

    inserted = rag.add_text(
        document_id=paper_id or None,
        title=(paper.get("title") or title).strip(),
        text=(paper.get("summary") or "").strip(),
        source_type="arxiv",
        source_path=paper.get("link"),
        metadata={
            "published": paper.get("published"),
            "updated": paper.get("updated"),
            "categories": paper.get("categories"),
            "authors": paper.get("authors"),
        },
    )
    return {"status": "inserted", "paper": inserted, "matched_title": paper.get("title")}


def delete_paper_by_title(
    rag: DeepResearchRAG,
    title: str,
    *,
    exact: bool = True,
    limit: int = 200,
) -> Dict[str, Any]:
    """
    按标题删除论文（可 exact/模糊）。
    """
    title = (title or "").strip()
    if not title:
        raise ValueError("title 不能为空")

    docs = rag.store.find_documents_by_title(title, exact=exact, limit=limit)
    if not docs:
        return {"status": "not_found", "deleted_count": 0, "query_title": title}

    deleted_ids: List[str] = []
    for d in docs:
        if rag.delete_document(d["id"]):
            deleted_ids.append(d["id"])

    return {
        "status": "deleted",
        "deleted_count": len(deleted_ids),
        "deleted_ids": deleted_ids,
        "matched_titles": [d["title"] for d in docs],
    }


def search_papers(
    rag: DeepResearchRAG,
    query: str,
    *,
    top_k: int = 10,
    method: str = "hybrid",
) -> Dict[str, Any]:
    """
    双路检索：
    - Dense：向量检索（已使用 embedding）
    - Sparse：BM25 倒排检索
    - Hybrid：RRF 融合
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("query 不能为空")

    chunks = rag.store.all_chunks()
    k_inner = max(top_k * 3, 20)
    method = method.lower()

    # 根据method决定执行哪些检索，避免不必要的计算
    dense_hits = []
    sparse_hits = []
    hybrid_hits = []

    if method in ["dense", "hybrid"]:
        try:
            dense_hits = normalize_scores(dense_search(query, chunks, rag.embedding, k_inner))
        except Exception as e:
            # 如果dense检索失败（如embedding维度不匹配），返回空列表
            print(f"警告: Dense检索失败: {e}")
            dense_hits = []

    if method in ["bm25", "hybrid"]:
        sparse_hits = normalize_scores(bm25_search_indexed(query, rag.store, k_inner))
        if not sparse_hits:
            sparse_hits = normalize_scores(bm25_search(query, chunks, k_inner))

    if method == "hybrid" and dense_hits and sparse_hits:
        hybrid_hits = normalize_scores(rrf_fusion(sparse_hits, dense_hits, top_k=top_k))
    elif method == "hybrid":
        # 如果只有一种检索可用，直接使用
        hybrid_hits = sparse_hits if sparse_hits else dense_hits

    if method == "dense":
        selected = dense_hits[:top_k] if dense_hits else []
    elif method == "bm25":
        selected = sparse_hits[:top_k]
    elif method == "hybrid":
        selected = hybrid_hits[:top_k] if hybrid_hits else sparse_hits[:top_k]
    else:
        raise ValueError("method 仅支持: bm25 / dense / hybrid")

    return {
        "query": query,
        "method": method,
        "dense_hits": dense_hits[:top_k],
        "sparse_hits": sparse_hits[:top_k],
        "hybrid_hits": hybrid_hits[:top_k],
        "results": selected,
    }
