from __future__ import annotations

from pathlib import Path

from deepresearch_api import create_rag
from _core.arxiv_ingest import load_agent_papers


def build_demo_db():
    rag = create_rag(
        db_path="data/demo_rag.db",
        chunk_size=180,
        overlap=30,
        embedding_backend="hash",  # 换成 bge 即可切到 sentence-transformers
    )

    snapshot = Path("arxiv/arxiv-metadata-oai-snapshot.json")
    papers = load_agent_papers(max_results=120, snapshot_path=str(snapshot))
    print(f"[1/4] 已抓取候选论文数: {len(papers)}")

    inserted = 0
    for p in papers:
        title = p.get("title") or "untitled"
        summary = p.get("summary") or ""
        if not summary.strip():
            continue
        rag.add_text(
            document_id=p.get("paper_id"),
            title=title,
            text=summary,
            source_type="arxiv",
            source_path=p.get("link"),
            metadata={
                "published": p.get("published"),
                "updated": p.get("updated"),
                "categories": p.get("categories"),
                "authors": p.get("authors"),
            },
        )
        inserted += 1
    print(f"[2/4] 已写入知识库论文数: {inserted}")
    return rag


def crud_showcase(rag) -> None:
    docs = rag.list_documents(limit=3)
    print(f"[3/4] 当前文档总览(前3条): {[(d['id'], d['title']) for d in docs]}")

    demo_id = "local-demo-doc"
    rag.add_text(
        document_id=demo_id,
        title="本地项目说明文档",
        text="This is a local private note about RAG, agent planning, and trustworthy citations.",
        source_type="manual",
    )
    rag.update_document(
        demo_id,
        text="Updated note: this private doc discusses hybrid retrieval and RRF for agent systems.",
    )
    print("[CRUD] 已完成新增 + 更新演示。")

    got = rag.get_document(demo_id)
    print(f"[CRUD] 查询文档: {got['id']} | chunk_count={got['chunk_count']}")

    rag.delete_document(demo_id)
    print("[CRUD] 已完成删除演示。")


def query_showcase(rag) -> None:
    query = "How do LLM agents use memory and tools for long-horizon planning?"
    results = rag.search(query, top_k=10, method="hybrid")

    print("[4/4] Query Top-10 结果：")
    for r in results:
        print(
            f"- rank={r['rank']:>2} score={r['score']:.4f} "
            f"title={r['title'][:80]} "
            f"source={r['source_path']}"
        )


if __name__ == "__main__":
    rag_engine = build_demo_db()
    crud_showcase(rag_engine)
    query_showcase(rag_engine)
