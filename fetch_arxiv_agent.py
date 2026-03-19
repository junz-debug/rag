#!/usr/bin/env python3
"""
从 arXiv 抓取 agent 方向论文，按关键词筛选并保存到本地文件。

用法示例：
  # 用默认关键词 "agent"，保存到 arxiv/agent_papers.jsonl（优先用 API）
  python fetch_arxiv_agent.py

  # 指定多个关键词，保存到指定文件
  python fetch_arxiv_agent.py --keywords "agent" "multi-agent" "LLM agent" --output data/agent_papers.jsonl

  # 只用本地快照、加大数量（不请求网络）
  python fetch_arxiv_agent.py --source snapshot --snapshot arxiv/arxiv-metadata-oai-snapshot.json --max 1000 --output arxiv/agent_papers.jsonl
"""
from __future__ import annotations

import argparse
from pathlib import Path

from _core.arxiv_ingest import fetch_by_keywords, save_papers_to_file


def main() -> None:
    parser = argparse.ArgumentParser(description="抓取 arXiv agent 方向论文并保存")
    parser.add_argument(
        "--keywords",
        nargs="+",
        default=["agent"],
        help="在标题/摘要中匹配的关键词，命中任一即保留，默认: agent",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="arxiv/agent_papers.jsonl",
        help="输出文件路径，默认 arxiv/agent_papers.jsonl",
    )
    parser.add_argument(
        "--format",
        choices=["jsonl", "json"],
        default="jsonl",
        help="输出格式：jsonl 每行一篇，json 整个列表",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "api", "snapshot"],
        default="auto",
        help="数据来源：auto 先 API 再快照；api 仅 API；snapshot 仅本地快照",
    )
    parser.add_argument(
        "--snapshot",
        default="arxiv/arxiv-metadata-oai-snapshot.json",
        help="本地快照路径（source=snapshot 或 API 失败时使用）",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=500,
        help="最多保留论文数量",
    )
    parser.add_argument(
        "--scan-limit",
        type=int,
        default=500000,
        help="快照模式下最多扫描的行数（仅 snapshot/auto 用快照时有效）",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="scan_all",
        help="扫描整个快照文件，不限制条数和行数（仅 source=snapshot 时有效）",
    )
    args = parser.parse_args()

    snapshot_path = args.snapshot if Path(args.snapshot).exists() else None
    if args.source == "snapshot" and not snapshot_path:
        raise SystemExit(f"快照文件不存在: {args.snapshot}")

    if getattr(args, "scan_all", False) and args.source != "snapshot":
        raise SystemExit("--all 仅在与 --source snapshot 同时使用时有效")

    papers = fetch_by_keywords(
        args.keywords,
        source=args.source,
        snapshot_path=snapshot_path,
        max_results=args.max,
        scan_limit=args.scan_limit,
        scan_all=getattr(args, "scan_all", False),
    )

    save_papers_to_file(papers, args.output, format=args.format)
    print(f"已按关键词 {args.keywords} 筛选并保存 {len(papers)} 篇论文到: {args.output}")


if __name__ == "__main__":
    main()
