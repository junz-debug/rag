from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

from deepresearch_api import (
    create_rag,
    search_papers,
    add_paper_by_title,
    delete_paper_by_title,
)


DEFAULT_DB_PATH = "/mnt/data1/data/niejun/niejun_code/deepresearch/data/agent_papers_qwen3_06b.db"


def _print_results(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("未检索到结果")
        return
    for i, item in enumerate(rows, 1):
        title = item.get("title", "")
        method = item.get("method", "")
        score = float(item.get("score", 0.0))
        print(f"{i:02d}. {title} [{method}] score={score:.4f}")


def build_rag(db_path: str, backend: str, model_name: str | None):
    return create_rag(
        db_path=db_path,
        chunk_size=256,
        overlap=32,
        embedding_backend=backend,
        embedding_model_name=model_name,
    )


def cmd_search(args: argparse.Namespace) -> None:
    rag = build_rag(args.db_path, args.embedding_backend, args.embedding_model_name)
    ret = search_papers(rag, args.query, top_k=args.top_k, method=args.method)
    print(f"query={ret['query']} method={ret['method']} top_k={args.top_k}")
    _print_results(ret["results"])


def cmd_add(args: argparse.Namespace) -> None:
    rag = build_rag(args.db_path, args.embedding_backend, args.embedding_model_name)
    ret = add_paper_by_title(
        rag,
        args.title,
        allow_duplicate=args.allow_duplicate,
        max_results=args.max_results,
    )
    print(json.dumps(ret, ensure_ascii=False, indent=2))


def cmd_delete(args: argparse.Namespace) -> None:
    rag = build_rag(args.db_path, args.embedding_backend, args.embedding_model_name)
    ret = delete_paper_by_title(rag, args.title, exact=args.exact, limit=args.limit)
    print(json.dumps(ret, ensure_ascii=False, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    rag = build_rag(args.db_path, args.embedding_backend, args.embedding_model_name)
    meta = rag.store.get_bm25_meta()
    print("bm25_index_valid =", rag.store.has_valid_bm25_index())
    print(json.dumps(meta, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="文献库增删查 CLI（支持 BM25 / Dense / Hybrid）")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH, help="SQLite 数据库路径")
    parser.add_argument(
        "--embedding-backend",
        default="qwen3",
        choices=["hash", "bge", "qwen3"],
        help="embedding 后端，需与建库时一致",
    )
    parser.add_argument(
        "--embedding-model-name",
        default="Qwen/Qwen3-Embedding-0.6B",
        help="embedding 模型名（qwen3 时使用）",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="检索论文")
    p_search.add_argument("--query", required=True, help="查询文本")
    p_search.add_argument("--top-k", type=int, default=10, help="返回条数")
    p_search.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    p_search.set_defaults(func=cmd_search)

    p_add = sub.add_parser("add", help="按标题新增论文（优先 arXiv）")
    p_add.add_argument("--title", required=True, help="论文标题")
    p_add.add_argument("--allow-duplicate", action="store_true", help="允许重复插入")
    p_add.add_argument("--max-results", type=int, default=8, help="arXiv 标题检索候选数量")
    p_add.set_defaults(func=cmd_add)

    p_delete = sub.add_parser("delete", help="按标题删除论文")
    p_delete.add_argument("--title", required=True, help="论文标题")
    p_delete.add_argument("--exact", action="store_true", help="精确匹配标题（默认模糊）")
    p_delete.add_argument("--limit", type=int, default=200, help="最多删除条数")
    p_delete.set_defaults(func=cmd_delete)

    p_status = sub.add_parser("status", help="查看 BM25 索引状态")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
