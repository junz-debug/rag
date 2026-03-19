from __future__ import annotations

import json
import sys
from pathlib import Path
import sqlite3
import time

from tqdm import tqdm

from deepresearch_api import create_rag


def build_full_db() -> None:
    source_jsonl = Path("arxiv/agent_papers_all.jsonl")
    db_path = "data/agent_papers_qwen3_06b.db"

    if not source_jsonl.exists():
        raise FileNotFoundError(f"未找到输入文件: {source_jsonl}")

    rag = create_rag(
        db_path=db_path,
        chunk_size=256,
        overlap=32,
        embedding_backend="qwen3",
        embedding_model_name="Qwen/Qwen3-Embedding-0.6B",
    )

    # 获取已存在的文档ID集合，用于跳过已处理的论文
    print("正在获取已存在的文档列表...", flush=True)
    existing_docs = set()
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.execute("SELECT id FROM documents")
        for i, (doc_id,) in enumerate(cur, start=1):
            existing_docs.add(doc_id)
            if i % 5000 == 0:
                print(f"  已获取 {i} 个文档ID...", flush=True)
    finally:
        conn.close()
    print(f"数据库中已有 {len(existing_docs)} 篇论文，将跳过已处理的论文", flush=True)

    inserted = 0
    skipped = 0
    already_exists = 0
    total = 0

    with source_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
        for line in tqdm(f, desc="构建知识库"):
            total += 1
            line = line.strip()
            if not line:
                skipped += 1
                continue
            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            paper_id = paper.get("paper_id")
            title = (paper.get("title") or "").strip()
            summary = (paper.get("summary") or "").strip()
            if not paper_id or not title or not summary:
                skipped += 1
                continue

            # 跳过已存在的文档
            if str(paper_id) in existing_docs:
                already_exists += 1
                continue

            for attempt in range(5):
                try:
                    rag.add_text(
                        title=title,
                        text=summary,
                        source_type="arxiv",
                        source_path=paper.get("link"),
                        metadata={
                            "published": paper.get("published"),
                            "updated": paper.get("updated"),
                            "categories": paper.get("categories"),
                            "authors": paper.get("authors"),
                        },
                        document_id=str(paper_id),
                    )
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc).lower() or attempt == 4:
                        raise
                    time.sleep(0.2 * (attempt + 1))
            inserted += 1

    print(f"完成: {inserted} 条新写入数据库 {db_path}", flush=True)
    print(f"总行数: {total} | 新插入: {inserted} | 已存在: {already_exists} | 跳过: {skipped}", flush=True)


if __name__ == "__main__":
    build_full_db()
