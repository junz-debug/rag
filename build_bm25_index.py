from __future__ import annotations

import argparse
import json
from pathlib import Path

from deepresearch_api import build_bm25_index


def main() -> None:
    parser = argparse.ArgumentParser(description="为 SQLite RAG 数据库构建持久化 BM25 倒排索引")
    parser.add_argument(
        "--db-path",
        default="data/agent_papers_qwen3_06b.db",
        help="SQLite 数据库路径",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50000,
        help="倒排 posting 批量写入大小",
    )
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"数据库不存在: {db_path}")

    result = build_bm25_index(str(db_path), batch_size=args.batch_size)
    print("BM25 持久化倒排索引构建完成")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
