from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import requests


ARXIV_API = "http://export.arxiv.org/api/query"


def _normalize_title(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def fetch_arxiv_by_query(query: str, max_results: int = 100) -> List[Dict]:
    try:
        import feedparser
    except ImportError as exc:
        raise RuntimeError("缺少依赖 feedparser，请安装后再使用 arXiv API 抓取") from exc

    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urllib.parse.urlencode(params)}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    parsed = feedparser.parse(resp.text)

    papers: List[Dict] = []
    for e in parsed.entries:
        papers.append(
            {
                "paper_id": e.get("id"),
                "title": (e.get("title") or "").replace("\n", " ").strip(),
                "summary": (e.get("summary") or "").replace("\n", " ").strip(),
                "published": e.get("published"),
                "updated": e.get("updated"),
                "authors": [a.name for a in e.get("authors", [])],
                "link": e.get("link"),
                "categories": [t.term for t in e.get("tags", [])],
            }
        )
    return papers


def fetch_arxiv_by_title(title: str, max_results: int = 8) -> Optional[Dict]:
    """
    按标题优先从 arXiv API 获取最匹配的一篇论文。
    返回标准化论文字典；若未命中则返回 None。
    """
    norm_target = _normalize_title(title)
    if not norm_target:
        return None
    query = f'ti:"{title}"'
    candidates = fetch_arxiv_by_query(query=query, max_results=max_results)
    if not candidates:
        return None

    exact = [p for p in candidates if _normalize_title(p.get("title", "")) == norm_target]
    if exact:
        return exact[0]

    # 退化到标题包含匹配，优先长度最接近的条目
    contain = [
        p for p in candidates
        if norm_target in _normalize_title(p.get("title", ""))
        or _normalize_title(p.get("title", "")) in norm_target
    ]
    if contain:
        contain.sort(key=lambda x: abs(len(_normalize_title(x.get("title", ""))) - len(norm_target)))
        return contain[0]
    return candidates[0]


def _contains_keywords(text: str, keywords: Iterable[str]) -> bool:
    lower = text.lower()
    return any(k.lower() in lower for k in keywords)


def fetch_agent_papers_from_snapshot(
    snapshot_path: str,
    *,
    target_count: int = 200,
    scan_limit: int = 300000,
    keywords: Optional[List[str]] = None,
    scan_all: bool = False,
) -> List[Dict]:
    """
    target_count/scan_limit 若 <=0 表示不设上限；或设 scan_all=True 扫描整个文件。
    """
    if keywords is None:
        keywords = [
            "agent",
            "llm agent",
            "autonomous agent",
            "multi-agent",
            "tool use",
            "reasoning",
        ]
    out: List[Dict] = []
    p = Path(snapshot_path)
    if not p.exists():
        raise FileNotFoundError(snapshot_path)
    no_count_limit = scan_all or target_count <= 0
    no_scan_limit = scan_all or scan_limit <= 0

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if (not no_scan_limit and i >= scan_limit) or (not no_count_limit and len(out) >= target_count):
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = obj.get("title") or ""
            abstract = obj.get("abstract") or ""
            categories = obj.get("categories") or ""
            content = f"{title}\n{abstract}"
            if not _contains_keywords(content, keywords):
                continue
            if not any(c.startswith("cs.") for c in categories.split()):
                continue
            out.append(
                {
                    "paper_id": obj.get("id"),
                    "title": title.strip(),
                    "summary": abstract.strip(),
                    "published": obj.get("update_date"),
                    "updated": obj.get("update_date"),
                    "authors": obj.get("authors_parsed", []),
                    "link": f"https://arxiv.org/abs/{obj.get('id')}",
                    "categories": categories.split(),
                }
            )
    return out


def load_agent_papers(
    *,
    max_results: int = 120,
    snapshot_path: Optional[str] = None,
) -> List[Dict]:
    query = 'all:"agent" AND (cat:cs.AI OR cat:cs.CL OR cat:cs.LG)'
    try:
        return fetch_arxiv_by_query(query=query, max_results=max_results)
    except Exception:
        if snapshot_path:
            return fetch_agent_papers_from_snapshot(
                snapshot_path,
                target_count=max_results,
            )
        raise


def fetch_by_keywords(
    keywords: List[str],
    *,
    source: str = "auto",
    snapshot_path: Optional[str] = None,
    max_results: int = 500,
    scan_limit: int = 500000,
    scan_all: bool = False,
) -> List[Dict]:
    """
    按关键词从 arXiv 获取论文。
    - source: "api" 仅用 API；"snapshot" 仅用本地快照；"auto" 先 API，失败再用快照。
    - keywords: 在标题+摘要中至少命中一个即保留。
    """
    if source == "snapshot" or (source == "auto" and snapshot_path):
        if not snapshot_path or not Path(snapshot_path).exists():
            if source == "snapshot":
                raise FileNotFoundError(f"快照不存在: {snapshot_path}")
            source = "api"
    if source == "api" or (source == "auto" and not snapshot_path):
        # 用第一个关键词构造 API 查询，限制在 cs 相关
        q = " OR ".join(f'all:"{k}"' for k in keywords[:3])
        query = f"({q}) AND (cat:cs.AI OR cat:cs.CL OR cat:cs.LG)"
        return fetch_arxiv_by_query(query=query, max_results=max_results)
    # snapshot 或 auto 且 API 未先调用时
    try:
        if source == "auto":
            return fetch_arxiv_by_query(
                query=f'all:"{keywords[0]}" AND (cat:cs.AI OR cat:cs.CL OR cat:cs.LG)',
                max_results=max_results,
            )
    except Exception:
        pass
    return fetch_agent_papers_from_snapshot(
        snapshot_path,
        target_count=max_results,
        scan_limit=scan_limit,
        keywords=keywords,
        scan_all=scan_all,
    )


def save_papers_to_file(
    papers: List[Dict],
    path: str,
    *,
    format: str = "jsonl",
) -> None:
    """把论文列表保存到文件。format: 'jsonl' 每行一篇；'json' 整个列表一个 JSON。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if format == "json":
        p.write_text(json.dumps(papers, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        with p.open("w", encoding="utf-8") as f:
            for doc in papers:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
