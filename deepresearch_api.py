# -*- coding: utf-8 -*-
"""
DeepResearch 文献 RAG 系统 - 用户 API

本文件是唯一对外入口，包含所有用户可调用的功能函数。
底层实现位于 _core/ 文件夹中，用户无需直接接触。
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from _core.api import DeepResearchRAG
from _core.paper_ops import (
    add_paper_by_title as _add_paper_by_title,
    delete_paper_by_title as _delete_paper_by_title,
    search_papers as _search_papers,
)
from _core.bm25_index import build_persistent_bm25_index
from _core.storage import SQLiteStore


# =============================================================================
# 1. 初始化
# =============================================================================


def create_rag(
    db_path: str = "data/rag.db",
    *,
    chunk_size: int = 256,
    overlap: int = 32,
    embedding_backend: str = "qwen3",
    embedding_model_name: Optional[str] = "Qwen/Qwen3-Embedding-0.6B",
) -> DeepResearchRAG:
    """
    创建并初始化 RAG 系统实例。

    用法:
        rag = create_rag(
            db_path="data/agent_papers_qwen3_06b.db",
            embedding_backend="qwen3",
            embedding_model_name="Qwen/Qwen3-Embedding-0.6B",
        )

    参数:
        db_path: SQLite 数据库文件路径
        chunk_size: 文本分块大小（词数）
        overlap: 分块重叠大小（词数）
        embedding_backend: 向量模型后端，"hash" | "bge" | "qwen3"
        embedding_model_name: 模型名称，qwen3 时需指定

    返回:
        DeepResearchRAG 实例，用于后续所有操作
    """
    return DeepResearchRAG(
        db_path=db_path,
        chunk_size=chunk_size,
        overlap=overlap,
        embedding_backend=embedding_backend,
        embedding_model_name=embedding_model_name,
    )


# =============================================================================
# 2. 检索
# =============================================================================


def search_papers(
    rag: DeepResearchRAG,
    query: str,
    *,
    top_k: int = 10,
    method: str = "hybrid",
    save: bool = True,
) -> Dict[str, Any]:
    """
    根据查询文本检索相关论文，并保存简略信息到 output/brief/。

    用法:
        result = search_papers(rag, "agentic RL with SQL", top_k=10, method="hybrid")
        for item in result["results"]:
            print(item["title"], item["score"])

    参数:
        rag: create_rag() 返回的实例
        query: 查询文本（支持自然语言）
        top_k: 返回结果数量，默认 10
        method: 检索方式
            - "bm25": 仅关键词匹配，速度快
            - "dense": 仅向量语义检索
            - "hybrid": BM25 + Dense 融合，推荐
        save: 是否保存结果到 output/brief/，默认 True

    返回:
        {
            "query": 原始查询,
            "method": 使用的检索方式,
            "results": [{"rank", "score", "title", "source_path", "content", ...}],
            "dense_hits": Dense 检索结果,
            "sparse_hits": BM25 检索结果,
            "hybrid_hits": 融合结果,
        }
    """
    result = _search_papers(rag, query, top_k=top_k, method=method)

    if save and result.get("results"):
        _BRIEF_DIR.mkdir(parents=True, exist_ok=True)
        for item in result["results"]:
            position = item.get("rank", 0)
            brief = {
                "query": query,
                "title": item.get("title", ""),
                "url": item.get("source_path", ""),
                "description": item.get("content", ""),
                "position": position,
            }
            fname = f"local_{_sanitize_filename(query, position)}"
            fpath = _BRIEF_DIR / fname
            fpath.write_text(
                json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(f"已保存 {len(result['results'])} 条本地检索简略结果到 {_BRIEF_DIR}/")

    return result


# =============================================================================
# 3. 新增数据
# =============================================================================


def add_paper_by_title(
    rag: DeepResearchRAG,
    title: str,
    *,
    allow_duplicate: bool = False,
    max_results: int = 8,
) -> Dict[str, Any]:
    """
    按论文标题从 arXiv 新增论文到知识库。

    用法:
        ret = add_paper_by_title(rag, "ReAct: Synergizing Reasoning and Acting")
        if ret["status"] == "inserted":
            print("成功添加:", ret["matched_title"])

    参数:
        rag: create_rag() 返回的实例
        title: 论文标题（会从 arXiv 搜索匹配）
        allow_duplicate: 是否允许重复插入，默认 False
        max_results: arXiv 搜索候选数量，默认 8

    返回:
        {"status": "inserted"|"exists"|"not_found", "paper": {...}, ...}
    """
    return _add_paper_by_title(
        rag, title, allow_duplicate=allow_duplicate, max_results=max_results
    )


_LOCAL_PAPERS_DIR = Path(__file__).parent / "data" / "local_papers"


def _extract_title_abstract(markdown: str) -> Tuple[str, str]:
    """从 docling 输出的 Markdown 中提取标题和摘要。"""
    title = ""
    abstract = ""

    # 提取标题: 第一个 # 或 ## 标题
    for line in markdown.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            title = re.sub(r"^#+\s*", "", stripped).strip()
            if title:
                break

    # 提取摘要: 查找 Abstract 段落
    # 模式1: ## Abstract\n内容\n## 下一节
    m = re.search(
        r"(?:^|\n)#+\s*(?:Abstract|ABSTRACT)\s*\n(.*?)(?=\n#+\s|\Z)",
        markdown, re.DOTALL | re.IGNORECASE,
    )
    if m:
        abstract = m.group(1).strip()
    else:
        # 模式2: **Abstract** 或 Abstract. 或 Abstract: 后跟内容
        m = re.search(
            r"(?:\*{1,2}Abstract\*{1,2}|(?:^|\n)Abstract)[.:\s]*\n?(.*?)(?=\n#+\s|\n\d+[\.\s]+[A-Z]|\Z)",
            markdown, re.DOTALL | re.IGNORECASE,
        )
        if m:
            abstract = m.group(1).strip()

    return title, abstract


def add_paper_by_pdf(
    rag: DeepResearchRAG,
    pdf_path: str,
    *,
    title: Optional[str] = None,
    allow_duplicate: bool = False,
) -> Dict[str, Any]:
    """
    从本地 PDF 论文提取标题和摘要，存入知识库。
    PDF 原件复制到 data/local_papers/ 目录，BM25 索引自动增量更新。

    用法:
        ret = add_paper_by_pdf(rag, "Progressive Prompts.pdf")
        if ret["status"] == "inserted":
            print("成功添加:", ret["title"])

    参数:
        rag: create_rag() 返回的实例
        pdf_path: PDF 文件路径
        title: 手动指定标题（不指定则从 PDF 中提取）
        allow_duplicate: 是否允许重复插入，默认 False

    返回:
        {"status": "inserted"|"exists"|"error", "title", "abstract_length",
         "pdf_stored_at", "source_path", "paper": {...}}
    """
    src = Path(pdf_path)
    if not src.exists():
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

    # ── 1. 转换 PDF 为 Markdown ──
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(str(src))
        markdown = result.document.export_to_markdown()
    except Exception as e:
        return {"status": "error", "reason": f"PDF 解析失败: {e}"}

    if not markdown.strip():
        return {"status": "error", "reason": "PDF 解析结果为空"}

    # ── 2. 提取标题和摘要 ──
    extracted_title, abstract = _extract_title_abstract(markdown)
    title = title or extracted_title or src.stem

    if not abstract:
        # 没找到明确的 abstract，取前 2000 字符作为摘要
        abstract = markdown[:2000]

    # ── 3. 查重（按标题精确匹配）──
    if not allow_duplicate:
        existing = rag.store.find_documents_by_title(title, exact=True, limit=5)
        if existing:
            return {
                "status": "exists",
                "reason": "title_exact_match",
                "title": title,
                "existing_count": len(existing),
                "existing_docs": [
                    {"id": d["id"], "title": d["title"]} for d in existing
                ],
            }

    # ── 4. 复制 PDF 到 data/local_papers/ ──
    _LOCAL_PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    dest = _LOCAL_PAPERS_DIR / src.name
    # 文件名冲突时加序号
    if dest.exists() and not dest.samefile(src):
        stem, suffix = src.stem, src.suffix
        i = 1
        while dest.exists():
            dest = _LOCAL_PAPERS_DIR / f"{stem}_{i}{suffix}"
            i += 1
    if not dest.exists():
        shutil.copy2(src, dest)

    relative_path = str(dest.relative_to(Path(__file__).parent))

    # ── 5. 入库（BM25 索引自动增量更新）──
    document_id = f"local_{dest.stem}"
    inserted = rag.add_text(
        title=title,
        text=abstract,
        source_type="local_pdf",
        source_path=relative_path,
        metadata={
            "original_path": str(src.resolve()),
        },
        document_id=document_id,
    )

    print(f"已入库: {title}")
    print(f"  摘要长度: {len(abstract)} 字符, chunks: {inserted['chunk_count']}")
    print(f"  PDF 存储: {dest}")

    return {
        "status": "inserted",
        "paper": inserted,
        "title": title,
        "abstract_length": len(abstract),
        "pdf_stored_at": str(dest),
        "source_path": relative_path,
    }


def add_paper_by_url(
    rag: DeepResearchRAG,
    url: str,
    *,
    title: Optional[str] = None,
    allow_duplicate: bool = False,
    timeout: int = 30,
) -> Dict[str, Any]:
    """
    从给定网页地址提取标题和正文摘要，存入知识库。
    BM25 索引自动增量更新。

    用法:
        ret = add_paper_by_url(rag, "https://arxiv.org/abs/2210.03629")
        if ret["status"] == "inserted":
            print("成功添加:", ret["title"])

    参数:
        rag: create_rag() 返回的实例
        url: 网页地址
        title: 手动指定标题（不指定则从网页中提取）
        allow_duplicate: 是否允许重复插入，默认 False
        timeout: 请求超时秒数，默认 30

    返回:
        {"status": "inserted"|"exists"|"error", "title", "abstract_length",
         "source_path", "paper": {...}}
    """
    import hashlib

    # ── 1. 抓取网页内容（Jina Reader → requests 回退）──
    markdown = _web_fetch_jina(url, timeout=timeout)
    if not markdown.strip():
        return {"status": "error", "reason": "网页内容获取失败", "url": url}

    # ── 2. 提取标题和摘要 ──
    extracted_title, abstract = _extract_title_abstract(markdown)

    if not extracted_title:
        # 尝试从 Jina 返回的 "Title: xxx" 元信息行提取
        m = re.search(r"^Title:\s*(.+)", markdown, re.MULTILINE)
        if m:
            extracted_title = m.group(1).strip()

    if not extracted_title:
        # 从 Markdown 开头提取非空行作为标题
        for line in markdown.split("\n"):
            line = line.strip()
            if line and not line.startswith(("http", "Title:", "URL ", "Markdown")):
                extracted_title = re.sub(r"^#+\s*", "", line)[:200]
                break

    title = title or extracted_title or url

    if not abstract:
        # 没找到明确的 abstract，取正文前 2000 字符
        abstract = markdown[:2000]

    # ── 3. 查重（按标题精确匹配）──
    if not allow_duplicate:
        existing = rag.store.find_documents_by_title(title, exact=True, limit=5)
        if existing:
            return {
                "status": "exists",
                "reason": "title_exact_match",
                "title": title,
                "existing_count": len(existing),
                "existing_docs": [
                    {"id": d["id"], "title": d["title"]} for d in existing
                ],
            }

    # ── 4. 入库（BM25 索引自动增量更新）──
    url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
    document_id = f"web_{url_hash}"

    inserted = rag.add_text(
        title=title,
        text=abstract,
        source_type="web",
        source_path=url,
        metadata={
            "url": url,
        },
        document_id=document_id,
    )

    print(f"已入库: {title}")
    print(f"  摘要长度: {len(abstract)} 字符, chunks: {inserted['chunk_count']}")
    print(f"  来源: {url}")

    return {
        "status": "inserted",
        "paper": inserted,
        "title": title,
        "abstract_length": len(abstract),
        "source_path": url,
    }


# =============================================================================
# 4. 删除数据
# =============================================================================


def delete_paper_by_title(
    rag: DeepResearchRAG,
    title: str,
    *,
    exact: bool = True,
    limit: int = 200,
) -> Dict[str, Any]:
    """
    按论文标题删除知识库中的论文。

    用法:
        ret = delete_paper_by_title(rag, "某论文标题", exact=True)
        if ret["status"] == "deleted":
            print("删除了", ret["deleted_count"], "篇")

    参数:
        rag: create_rag() 返回的实例
        title: 论文标题
        exact: True=精确匹配，False=模糊匹配（危险，可能误删多篇）
        limit: 最多删除数量，默认 200

    返回:
        {"status": "deleted"|"not_found", "deleted_count", "deleted_ids", ...}
    """
    return _delete_paper_by_title(rag, title, exact=exact, limit=limit)


def delete_document(rag: DeepResearchRAG, document_id: str) -> bool:
    """
    按文档 ID 删除单篇文档。

    用法:
        ok = delete_document(rag, "arxiv_1234")

    参数:
        rag: create_rag() 返回的实例
        document_id: 文档 ID

    返回:
        是否删除成功
    """
    return rag.delete_document(document_id)


# =============================================================================
# 5. 查询与更新
# =============================================================================


def get_document(rag: DeepResearchRAG, document_id: str) -> Optional[Dict[str, Any]]:
    """
    根据文档 ID 获取单篇文档详情。

    用法:
        doc = get_document(rag, "arxiv_1234")
        if doc:
            print(doc["title"], doc["chunk_count"])

    参数:
        rag: create_rag() 返回的实例
        document_id: 文档 ID

    返回:
        文档字典或 None
    """
    return rag.get_document(document_id)


def list_documents(
    rag: DeepResearchRAG,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """
    列出知识库中的文档（分页）。

    用法:
        docs = list_documents(rag, limit=20)
        for d in docs:
            print(d["id"], d["title"])

    参数:
        rag: create_rag() 返回的实例
        limit: 每页数量
        offset: 偏移量

    返回:
        文档列表
    """
    return rag.list_documents(limit=limit, offset=offset)


def update_document(
    rag: DeepResearchRAG,
    document_id: str,
    *,
    title: Optional[str] = None,
    text: Optional[str] = None,
    file_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    更新已有文档的内容或元数据。

    用法:
        ret = update_document(rag, "doc_123", text="更新后的正文")

    参数:
        rag: create_rag() 返回的实例
        document_id: 文档 ID
        title: 新标题
        text: 新正文
        file_path: 从文件读取新内容
        metadata: 更新的元数据

    返回:
        更新后的文档信息
    """
    return rag.update_document(
        document_id,
        title=title,
        text=text,
        file_path=file_path,
        metadata=metadata,
    )


# =============================================================================
# 6. 索引维护
# =============================================================================


def build_bm25_index(
    db_path: str,
    *,
    batch_size: int = 50000,
) -> Dict[str, Any]:
    """
    为已有数据库构建 BM25 倒排索引（加速检索）。
    数据量较大时建议在导入完成后执行一次。

    用法:
        stats = build_bm25_index("data/agent_papers_qwen3_06b.db")

    参数:
        db_path: 数据库文件路径
        batch_size: 批量写入大小

    返回:
        {"stats": {...}, "meta": {...}}
    """
    store = SQLiteStore(db_path)
    stats = build_persistent_bm25_index(
        store, posting_batch_size=max(1000, batch_size)
    )
    meta = store.get_bm25_meta()
    return {"stats": stats, "meta": meta}


# =============================================================================
# 7. 文档解析
# =============================================================================


def convert_pdf_to_markdown(
    source: str,
    *,
    query: str = "",
    title: str = "",
    description: str = "",
    position: int = 0,
    chunk_size: int = 1000,
    overlap_size: int = 200,
    save: bool = True,
) -> Dict[str, Any]:
    """
    将 PDF 转换为 Markdown 并切片，保存详细结果到 output/detail/。
    支持本地文件路径或 PDF 的下载链接（如 arXiv URL）。

    用法:
        # 配合 search_papers 使用
        result = search_papers(rag, "ReAct", top_k=3)
        for item in result["results"]:
            detail = convert_pdf_to_markdown(
                item["source_path"],
                query="ReAct",
                title=item["title"],
                description=item["content"],
                position=item["rank"],
            )
            print(f"切片数: {len(detail['chunks'])}")

        # 独立使用
        detail = convert_pdf_to_markdown("paper.pdf", query="my query")

    参数:
        source: PDF 的本地文件路径或下载链接
        query: 原始搜索查询（用于保存到 JSON）
        title: 文档标题
        description: 文档描述/摘要
        position: 搜索排名位置
        chunk_size: 切片大小（字符数），默认 1000
        overlap_size: 切片重叠大小（字符数），默认 200
        save: 是否保存结果到 output/detail/，默认 True

    返回:
        {"query", "title", "url", "description", "position", "chunks": [...]}

    依赖:
        需安装 docling: pip install docling
    """
    try:
        # 使用 Hugging Face 镜像，加速模型下载（国内环境）
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
        result = converter.convert(source)
        markdown = result.document.export_to_markdown()
    except Exception as e:
        print(f"解析 PDF 出错: {e}")
        markdown = ""

    chunks = _chunk_text(markdown, chunk_size, overlap_size)

    detail = {
        "query": query,
        "title": title,
        "url": source,
        "description": description,
        "position": position,
        "chunks": chunks,
    }

    if save and query and position > 0:
        _DETAIL_DIR.mkdir(parents=True, exist_ok=True)
        fname = f"local_{_sanitize_filename(query, position)}"
        fpath = _DETAIL_DIR / fname
        fpath.write_text(
            json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"已保存本地详细内容到 {fpath}（{len(chunks)} 个切片）")

    return detail


# =============================================================================
# 8. Web 工具
# =============================================================================

_OUTPUT_DIR = Path(__file__).parent / "output"
_BRIEF_DIR = _OUTPUT_DIR / "brief"
_DETAIL_DIR = _OUTPUT_DIR / "detail"


def _sanitize_filename(query: str, position: int) -> str:
    """生成安全的文件名: query前20字符（去除非法字符）+ position。"""
    prefix = re.sub(r'[\\/:*?"<>|\s]+', "_", query[:20]).strip("_")
    return f"{prefix}_{position}.json"


def _chunk_text(text: str, chunk_size: int, overlap_size: int) -> List[str]:
    """按字符数将文本切片，支持重叠。"""
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap_size
        if overlap_size >= chunk_size:
            start = end
    return chunks


def web_search(
    query: str,
    *,
    max_results: int = 10,
    backend: str = "auto",
    save: bool = True,
) -> List[Dict[str, Any]]:
    """
    根据查询词搜索网络，返回搜索结果并保存简略信息到 output/brief/。

    用法:
        results = web_search("agentic RL SQL", max_results=5)
        for r in results:
            print(r["title"], r["link"])

    参数:
        query: 搜索关键词
        max_results: 最多返回条数，默认 10
        backend: 搜索后端
            - "auto": 自动选择（优先 SerpAPI → Tavily → DuckDuckGo）
            - "serpapi": SerpAPI/Google Search（需设置 SERPAPI_API_KEY，推荐）
            - "tavily": Tavily Search（需设置 TAVILY_API_KEY）
            - "duckduckgo": DuckDuckGo（免费，无需 API key）
        save: 是否保存结果到 output/brief/，默认 True

    返回:
        [{"title", "snippet", "link", "position"}, ...]

    环境变量:
        SERPAPI_API_KEY: SerpAPI 密钥（https://serpapi.com 获取，推荐）
        TAVILY_API_KEY: Tavily API 密钥（https://tavily.com 获取）
    """
    if backend == "auto":
        if os.environ.get("SERPAPI_API_KEY"):
            backend = "serpapi"
        elif os.environ.get("TAVILY_API_KEY"):
            backend = "tavily"
        else:
            backend = "duckduckgo"

    if backend == "serpapi":
        results = _web_search_serpapi(query, max_results=max_results)
    elif backend == "tavily":
        results = _web_search_tavily(query, max_results=max_results)
    elif backend == "duckduckgo":
        results = _web_search_duckduckgo(query, max_results=max_results)
    else:
        raise ValueError(f"不支持的搜索后端: {backend}")

    # 给每条结果添加 position 字段
    for i, r in enumerate(results):
        r["position"] = i + 1

    # 保存简略结果到 output/brief/
    if save and results:
        _BRIEF_DIR.mkdir(parents=True, exist_ok=True)
        for r in results:
            position = r["position"]
            brief = {
                "query": query,
                "title": r.get("title", ""),
                "url": r.get("link", ""),
                "description": r.get("snippet", ""),
                "position": position,
            }
            fname = _sanitize_filename(query, position)
            fpath = _BRIEF_DIR / fname
            fpath.write_text(
                json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(f"已保存 {len(results)} 条简略结果到 {_BRIEF_DIR}/")

    return results


def _web_search_serpapi(
    query: str, *, max_results: int = 10
) -> List[Dict[str, Any]]:
    """SerpAPI — Google Search 结果，直接调用 REST API（推荐）。"""
    api_key = os.environ.get("SERPAPI_API_KEY")
    if not api_key:
        raise ValueError(
            "请设置 SERPAPI_API_KEY 环境变量（https://serpapi.com 获取）"
        )
    try:
        resp = requests.get(
            "https://serpapi.com/search",
            params={
                "api_key": api_key,
                "engine": "google",
                "q": query,
                "num": max_results,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return [
            {
                "title": r.get("title", ""),
                "snippet": r.get("snippet", ""),
                "link": r.get("link", ""),
            }
            for r in data.get("organic_results", [])[:max_results]
        ]
    except Exception as e:
        print(f"SerpAPI 搜索出错: {e}")
        return []


def _web_search_tavily(
    query: str, *, max_results: int = 10
) -> List[Dict[str, Any]]:
    """Tavily Search — 直接调用 REST API。"""
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "请设置 TAVILY_API_KEY 环境变量（https://tavily.com 获取）"
        )
    try:
        resp = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "include_answer": False,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return [
            {
                "title": r.get("title", ""),
                "snippet": r.get("content", ""),
                "link": r.get("url", ""),
            }
            for r in data.get("results", [])
        ]
    except Exception as e:
        print(f"Tavily 搜索出错: {e}")
        return []


def _web_search_duckduckgo(
    query: str, *, max_results: int = 10
) -> List[Dict[str, Any]]:
    """DuckDuckGo — 免费回退方案，无需 API key。"""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return [
            {
                "title": r.get("title", ""),
                "snippet": r.get("body", ""),
                "link": r.get("href", r.get("link", "")),
            }
            for r in results
        ]
    except ImportError:
        print("警告: 未安装 ddgs，请运行 pip install ddgs")
        return []
    except Exception as e:
        print(f"DuckDuckGo 搜索出错: {e}")
        return []


def web_fetch(
    url: str,
    *,
    query: str = "",
    title: str = "",
    description: str = "",
    position: int = 0,
    timeout: int = 30,
    backend: str = "auto",
    chunk_size: int = 1000,
    overlap_size: int = 200,
    save: bool = True,
) -> Dict[str, Any]:
    """
    获取网页内容，切片为 Markdown 块，并保存详细结果到 output/detail/。

    用法:
        # 配合 web_search 使用
        results = web_search("LLM agents", max_results=3)
        for r in results:
            detail = web_fetch(
                r["link"],
                query="LLM agents",
                title=r["title"],
                description=r["snippet"],
                position=results.index(r) + 1,
            )
            print(f"切片数: {len(detail['chunks'])}")

        # 独立使用
        detail = web_fetch("https://example.com/article", query="my query")

    参数:
        url: 网页 URL
        query: 原始搜索查询（用于保存到 JSON）
        title: 网页标题
        description: 网页描述/摘要
        position: 搜索排名位置
        timeout: 请求超时秒数，默认 30
        backend: 抓取后端
            - "auto": 自动选择（优先 Jina Reader）
            - "jina": Jina Reader API（返回干净 Markdown，推荐）
            - "requests": 直接 HTTP 请求 + BeautifulSoup
        chunk_size: 切片大小（字符数），默认 1000
        overlap_size: 切片重叠大小（字符数），默认 200
        save: 是否保存结果到 output/detail/，默认 True

    返回:
        {"query", "title", "url", "description", "position", "chunks": [...]}

    环境变量:
        JINA_API_KEY: Jina API 密钥（可选，提高速率限制）
    """
    if backend == "auto":
        backend = "jina"

    if backend == "jina":
        markdown = _web_fetch_jina(url, timeout=timeout)
    elif backend == "requests":
        markdown = _web_fetch_requests(url, timeout=timeout)
    else:
        raise ValueError(f"不支持的抓取后端: {backend}")

    chunks = _chunk_text(markdown, chunk_size, overlap_size)

    detail = {
        "query": query,
        "title": title,
        "url": url,
        "description": description,
        "position": position,
        "chunks": chunks,
    }

    # 保存详细结果到 output/detail/
    if save and query and position > 0:
        _DETAIL_DIR.mkdir(parents=True, exist_ok=True)
        fname = _sanitize_filename(query, position)
        fpath = _DETAIL_DIR / fname
        fpath.write_text(
            json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"已保存详细内容到 {fpath}（{len(chunks)} 个切片）")

    return detail


def _web_fetch_jina(url: str, *, timeout: int = 30) -> str:
    """Jina Reader API — 返回干净的 Markdown，无需 API key 即可使用。"""
    try:
        headers = {"Accept": "text/markdown"}
        api_key = os.environ.get("JINA_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        resp = requests.get(
            f"https://r.jina.ai/{url}",
            headers=headers,
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.text.strip()
    except Exception as e:
        print(f"Jina Reader 出错，回退到 requests: {e}")
        return _web_fetch_requests(url, timeout=timeout)


def _web_fetch_requests(url: str, *, timeout: int = 30) -> str:
    """直接 HTTP 请求 + BeautifulSoup 提取正文（回退方案）。"""
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
        html = resp.text

        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            text = re.sub(r"\n{3,}", "\n\n", text)
            return text.strip()
        except ImportError:
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"\s+", " ", text)
            return text.strip()
    except Exception as e:
        print(f"web_fetch 出错: {e}")
        return ""


# =============================================================================
# 9. Chunk 相关性排名
# =============================================================================

_RANKED_DIR = _OUTPUT_DIR / "ranked"


def rank_chunks(
    rag: DeepResearchRAG,
    detail_file: str,
    *,
    top_k: int = 10,
    method: str = "hybrid",
    save: bool = True,
) -> Dict[str, Any]:
    """
    对单个 detail JSON 文件内的 chunks 计算与 query 的混合相关性并排名。

    读取 detail JSON（由 web_fetch 或 convert_pdf_to_markdown 生成），
    现场构建 BM25 倒排索引和 Dense 向量，对该文件内的 chunks 排序，
    并将带排名信息的结果保存到 output/ranked/。

    用法:
        result = rank_chunks(rag, "output/detail/deep_research_LLM_ag_1.json")
        for item in result["ranked_chunks"]:
            print(f"[{item['rank']}] score={item['score']:.4f}")
            print(f"  {item['content'][:80]}...")

    参数:
        rag: create_rag() 返回的实例（用于 embedding 模型）
        detail_file: detail JSON 文件路径
        top_k: 返回 top-k 结果数量，默认 10（排名会覆盖所有 chunks）
        method: 检索方式 "bm25" | "dense" | "hybrid"
        save: 是否保存结果到 output/ranked/，默认 True

    返回:
        原始 detail 数据 + 新增字段:
        {
            "query", "title", "url", "description", "position",
            "chunks": [原始切片列表],
            "method": 检索方式,
            "ranked_chunks": [{"rank", "score", "norm_score", "chunk_index",
                               "content", "method", ...}],
        }
    """
    import numpy as np
    from rank_bm25 import BM25Okapi

    fpath = Path(detail_file)
    data = json.loads(fpath.read_text(encoding="utf-8"))
    query = data.get("query", "")
    raw_chunks = data.get("chunks", [])

    if not query:
        print("警告: JSON 中 query 为空")
        data["method"] = method
        data["ranked_chunks"] = []
        return data

    # ── 1. 构建 chunk 列表（过滤空块）──
    indexed_chunks: List[Dict[str, Any]] = []
    for i, text in enumerate(raw_chunks):
        if not text.strip():
            continue
        indexed_chunks.append({"chunk_index": i, "content": text})

    if not indexed_chunks:
        print("警告: 未找到有效 chunks")
        data["method"] = method
        data["ranked_chunks"] = []
        return data

    print(f"文件 {fpath.name}: {len(indexed_chunks)} 个有效 chunks，正在排名...")

    k_inner = max(top_k * 3, len(indexed_chunks))

    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def _normalize(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not hits:
            return hits
        scores = [h["score"] for h in hits]
        lo, hi = min(scores), max(scores)
        if hi - lo < 1e-9:
            for h in hits:
                h["norm_score"] = 1.0
        else:
            for h in hits:
                h["norm_score"] = (h["score"] - lo) / (hi - lo)
        return hits

    # ── 2. BM25 检索（现场构建倒排索引）──
    sparse_hits: List[Dict[str, Any]] = []
    if method in ("bm25", "hybrid"):
        tokenized = [_tokenize(c["content"]) for c in indexed_chunks]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(_tokenize(query))
        order = np.argsort(scores)[::-1][:k_inner]
        for rank, idx in enumerate(order, 1):
            c = indexed_chunks[int(idx)]
            sparse_hits.append({
                "rank": rank,
                "score": float(scores[int(idx)]),
                "method": "bm25",
                "chunk_index": c["chunk_index"],
                "content": c["content"],
            })
        sparse_hits = _normalize(sparse_hits)

    # ── 3. Dense 检索（现场计算向量）──
    dense_hits: List[Dict[str, Any]] = []
    if method in ("dense", "hybrid"):
        try:
            chunk_texts = [c["content"] for c in indexed_chunks]
            q_vec = rag.embedding.embed_texts([query])[0]
            chunk_vecs = rag.embedding.embed_texts(chunk_texts)
            norms = np.linalg.norm(chunk_vecs, axis=1) * (np.linalg.norm(q_vec) + 1e-12)
            cos_scores = (chunk_vecs @ q_vec) / (norms + 1e-12)
            order = np.argsort(cos_scores)[::-1][:k_inner]
            for rank, idx in enumerate(order, 1):
                c = indexed_chunks[int(idx)]
                dense_hits.append({
                    "rank": rank,
                    "score": float(cos_scores[int(idx)]),
                    "method": "dense",
                    "chunk_index": c["chunk_index"],
                    "content": c["content"],
                })
            dense_hits = _normalize(dense_hits)
        except Exception as e:
            print(f"警告: Dense 检索失败: {e}")

    # ── 4. RRF 融合 ──
    hybrid_hits: List[Dict[str, Any]] = []
    if method == "hybrid" and sparse_hits and dense_hits:
        score_map: Dict[str, float] = {}
        item_map: Dict[str, Dict[str, Any]] = {}
        source_map: Dict[str, List[str]] = {}
        k_rrf = 60
        for lst in [sparse_hits, dense_hits]:
            for i, item in enumerate(lst):
                key = str(item["chunk_index"])
                rrf_score = 1.0 / (k_rrf + i + 1)
                score_map[key] = score_map.get(key, 0.0) + rrf_score
                item_map[key] = item
                source_map.setdefault(key, []).append(item["method"])
        merged = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
        for rank, (key, score) in enumerate(merged, 1):
            item = dict(item_map[key])
            item["rank"] = rank
            item["score"] = float(score)
            item["method"] = "hybrid_rrf"
            item["sub_methods"] = sorted(set(source_map.get(key, [])))
            hybrid_hits.append(item)
        hybrid_hits = _normalize(hybrid_hits)

    # ── 5. 选择最终结果 ──
    if method == "dense":
        selected = dense_hits
    elif method == "bm25":
        selected = sparse_hits
    elif method == "hybrid":
        selected = (
            hybrid_hits
            if hybrid_hits
            else (sparse_hits if sparse_hits else dense_hits)
        )
    else:
        raise ValueError("method 仅支持: bm25 / dense / hybrid")

    # 构建输出：在原始 data 上追加排名信息
    data["method"] = method
    data["ranked_chunks"] = selected

    # ── 6. 保存到 output/ranked/（文件名与原 detail 文件相同）──
    if save:
        _RANKED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = _RANKED_DIR / fpath.name
        out_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"已保存排名结果到 {out_path}（{len(selected)} 条）")

    return data


# =============================================================================
# 导出
# =============================================================================

__all__ = [
    "create_rag",
    "search_papers",
    "add_paper_by_title",
    "add_paper_by_pdf",
    "add_paper_by_url",
    "delete_paper_by_title",
    "delete_document",
    "get_document",
    "list_documents",
    "update_document",
    "build_bm25_index",
    "convert_pdf_to_markdown",
    "web_search",
    "web_fetch",
    "rank_chunks",
    "DeepResearchRAG",
]
