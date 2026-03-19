# DeepResearch RAG

一套面向学术论文的本地 RAG（检索增强生成）系统，支持**本地知识库 + 网络搜索**双路召回，可作为 Deep Research 工作流的检索后端。

## 主要功能

- **双路检索**: BM25（关键词）+ Dense（语义向量）+ Hybrid（RRF 融合）
- **多源数据入库**: 从 arXiv API、本地 PDF、网页 URL 自动提取摘要并入库
- **全文获取与排名**: PDF 转 Markdown、网页抓取、Chunk 相关性排名
- **持久化存储**: SQLite + WAL 模式，BM25 倒排索引自动增量更新
- **可插拔 Embedding**: Hash（轻量）/ BGE（中文优化）/ Qwen3（最新）

## 环境配置

### 安装依赖

```bash
# Python >= 3.9
pip install -r requirements.txt
pip install -r requirements-bge.txt   # Qwen3 Embedding 模型（默认使用）
```

`requirements.txt` 包含核心依赖：`numpy`、`rank-bm25`、`pypdf`、`requests`、`feedparser`、`tqdm`、`watchdog`、`ddgs`、`beautifulsoup4`

`requirements-bge.txt` 包含向量模型依赖：`sentence-transformers`（系统默认使用 Qwen3-Embedding-0.6B，首次运行会自动下载模型）

> 如果只想快速测试，可以跳过 `requirements-bge.txt`，用 `create_rag(embedding_backend="hash")` 使用轻量级 Hash Embedding（不需要下载模型，但检索质量较低）。

### PDF 高级解析（可选）

`add_paper_by_pdf()` 和 `convert_pdf_to_markdown()` 依赖 docling：

```bash
pip install docling
```

### 环境变量

| 变量名 | 用途 | 是否必需 |
|--------|------|---------|
| `SERPAPI_API_KEY` | SerpAPI Google 搜索 | 可选（推荐） |
| `TAVILY_API_KEY` | Tavily 搜索 | 可选 |
| `JINA_API_KEY` | Jina Reader 提速 | 可选 |
| `HF_ENDPOINT` | HuggingFace 镜像 | 自动设为 `https://hf-mirror.com` |

> 如果不配置任何搜索 API key，`web_search()` 会自动回退到免费的 DuckDuckGo。

## 项目结构

```
deepresearch/
│
├── deepresearch_api.py            # 【唯一对外入口】15 个公开函数，含中文文档
│
├── _core/                         # 内部实现（用户无需直接调用）
│   ├── api.py                     #   DeepResearchRAG 核心类
│   ├── storage.py                 #   SQLite 持久化存储层
│   ├── retrieval.py               #   BM25 / Dense / Hybrid 检索引擎
│   ├── embedding.py               #   Embedding 模型抽象层（Hash/BGE/Qwen3）
│   ├── chunking.py                #   Overlapping Window 文本分块
│   ├── bm25_index.py              #   BM25 倒排索引全量构建
│   ├── arxiv_ingest.py            #   arXiv API 论文获取
│   ├── paper_ops.py               #   论文增删查封装
│   ├── parsers.py                 #   PDF / TXT / MD 文件解析
│   └── watcher.py                 #   文件目录监控自动入库
│
├── paper_ops_cli.py               # 命令行工具
├── build_bm25_index.py            # BM25 索引构建脚本
├── build_full_arxiv_qwen_db.py    # 从 arXiv 快照批量建库脚本
├── demo_arxiv_rag.py              # 演示脚本
├── fetch_arxiv_agent.py           # arXiv Agent 论文抓取
├── e5_small.py                    # E5 Embedding 封装
│
├── API_DOC.md                     # 完整 API 文档（15 个函数详细说明）
├── USAGE_PAPER_OPS.md             # 论文操作使用指南
├── requirements.txt               # 核心依赖
└── requirements-bge.txt           # 向量模型依赖
```

## 代码架构

```
用户代码 / Notebook / CLI
         │
         ▼
┌─────────────────────────────────────────┐
│       deepresearch_api.py               │  ← 唯一入口，15 个公开函数
│  create_rag / search / add / delete ... │
└────────────────┬────────────────────────┘
                 │
    ┌────────────┼────────────┬──────────────┐
    │            │            │              │
┌───▼───┐  ┌────▼────┐  ┌────▼───┐   ┌─────▼────┐
│Paper  │  │ Storage │  │  Web   │   │ Document │
│ Ops   │  │ (SQLite)│  │ Tools  │   │ Parsing  │
└───┬───┘  └────┬────┘  └────┬───┘   └─────┬────┘
    │           │            │              │
    └───────────┼────────────┴──────────────┘
                │
   ┌────────────┼──────────────────────┐
   │            │                      │
┌──▼───┐  ┌────▼─────┐  ┌─────────▼──┐
│ 检索  │  │ Embedding │  │ BM25 Index │
│引擎  │  │  Models   │  │  Builder   │
└──┬───┘  └────┬─────┘  └────────────┘
   │      ┌────▼──────────────┐
   │      │ Hash │ BGE │ Qwen3│
   │      └───────────────────┘
   ▼
┌──────────────────────────────────┐
│   SQLite 数据库 (WAL Mode)       │
│ documents / chunks / bm25_*     │
└──────────────────────────────────┘
```

### 分层设计

- **API 层** (`deepresearch_api.py`): 用户唯一接口，封装所有功能函数，处理文件保存逻辑
- **业务层** (`_core/paper_ops.py`): 论文级别的增删查操作，调用底层组件
- **引擎层** (`_core/retrieval.py`, `_core/embedding.py`): 检索算法和向量模型
- **存储层** (`_core/storage.py`): SQLite CRUD、BM25 索引维护、并发控制

## 数据说明

### 数据库结构

系统使用 SQLite 数据库，包含以下表：

| 表名 | 用途 |
|------|------|
| `documents` | 文档元数据（标题、来源、embedding 等） |
| `chunks` | 文本分块（内容、向量、所属文档） |
| `bm25_terms` | BM25 词汇表（词、文档频率、IDF） |
| `bm25_postings` | BM25 倒排索引（词 → chunk 映射） |
| `bm25_meta` | 索引统计信息（avgdl、chunk 总数等） |
| `bm25_chunk_stats` | 每个 chunk 的文档长度 |

### 获取预构建数据库

数据库不包含在仓库中（文件过大）。我们提供了包含 5 万+ 篇 arXiv 论文（Agent 方向）的预构建数据库，托管在 ModelScope 上：

```bash
pip install modelscope
```

```python
from modelscope.hub.file_download import model_file_download

# 下载预构建数据库到 data/ 目录（约 3.5G）
model_file_download(
    'junnie1800/deepresearch-rag-db',
    'agent_papers_qwen3_06b.db',
    cache_dir='data/'
)
```

> 数据库已包含 Qwen3-Embedding-0.6B 向量和 BM25 倒排索引，下载后即可直接使用。

### 从零构建自己的数据库

也可以自行构建数据库：

```python
from deepresearch_api import create_rag, add_paper_by_title, build_bm25_index

rag = create_rag(db_path="data/my_papers.db")
add_paper_by_title(rag, "ReAct: Synergizing Reasoning and Acting")
add_paper_by_title(rag, "Chain-of-Thought Prompting")
build_bm25_index("data/my_papers.db")  # 构建 BM25 索引
```

或从 arXiv 快照批量导入：

```bash
# 需先下载 arXiv 快照文件到 arxiv/ 目录
python build_full_arxiv_qwen_db.py
python build_bm25_index.py --db-path data/agent_papers_qwen3_06b.db
```

### 输出目录

运行检索和排名后会自动生成输出文件：

```
output/
├── brief/          # 检索摘要结果（search_papers / web_search）
├── detail/         # 全文切片（convert_pdf_to_markdown / web_fetch）
└── ranked/         # Chunk 排名结果（rank_chunks）
```

## 快速开始

```python
from deepresearch_api import create_rag, search_papers, web_search, web_fetch, rank_chunks
import glob

# 1. 初始化（默认使用 Qwen3-Embedding-0.6B）
rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")

# 2. 本地检索
local = search_papers(rag, "LLM agent tool use", top_k=5, method="hybrid")
for item in local["results"]:
    print(f"[{item['rank']}] {item['title']}  score={item['score']:.4f}")

# 3. 网络搜索
web = web_search("LLM agent tool use", max_results=5)

# 4. 获取全文并切片
for i, r in enumerate(web):
    web_fetch(r["link"], query="LLM agent tool use",
              title=r["title"], description=r["snippet"], position=i+1)

# 5. 对每个 detail 文件排名，找出最相关的段落
for f in glob.glob("output/detail/*.json"):
    result = rank_chunks(rag, f, top_k=5)
    for chunk in result["ranked_chunks"][:3]:
        print(f"  score={chunk['score']:.4f} {chunk['content'][:80]}...")
```

## API 文档

完整的 15 个函数的参数说明、返回值格式和使用示例，请参阅 [API_DOC.md](API_DOC.md)。

## 数据流总览

```
                    本地检索流程                          网络检索流程
                    ──────────                          ──────────
                search_papers()                       web_search()
                摘要级检索 (DB)                       搜索引擎 (SerpAPI/DuckDuckGo)
                      │                                    │
                      ▼                                    ▼
              output/brief/                         output/brief/
                      │                                    │
                      ▼                                    ▼
          convert_pdf_to_markdown()                  web_fetch()
          全文获取 (docling)                         全文获取 (Jina Reader)
                      │                                    │
                      ▼                                    ▼
              output/detail/                        output/detail/
                      │                                    │
                      └──────────┐        ┌────────────────┘
                                 ▼        ▼
                             rank_chunks()
                         Chunk 相关性排名 (BM25+Dense)
                                   │
                                   ▼
                           output/ranked/

数据入库: add_paper_by_title()  → arXiv API → 摘要入库
          add_paper_by_pdf()    → docling   → 摘要入库 + PDF 存储
          add_paper_by_url()    → Jina      → 摘要入库
```

## License

MIT
