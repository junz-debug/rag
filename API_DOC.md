# DeepResearch API 文档

> 文件: `deepresearch_api.py` — 系统唯一对外入口，共 15 个公开函数。

---

## 目录

1. [初始化](#1-初始化)
2. [本地检索](#2-本地检索)
3. [新增数据](#3-新增数据)
4. [删除数据](#4-删除数据)
5. [查询与更新](#5-查询与更新)
6. [索引维护](#6-索引维护)
7. [文档解析](#7-文档解析)
8. [Web 工具](#8-web-工具)
9. [Chunk 相关性排名](#9-chunk-相关性排名)

---

## 1. 初始化

### `create_rag()`

创建并初始化 RAG 系统实例，是一切操作的起点。

| 项目 | 说明 |
|------|------|
| **作用** | 连接 SQLite 数据库，加载向量模型，返回 RAG 实例 |
| **输入** | `db_path` (数据库路径), `chunk_size` (分块词数, 默认256), `overlap` (重叠词数, 默认32), `embedding_backend` ("hash"\|"bge"\|"qwen3"), `embedding_model_name` (模型名) |
| **输出** | `DeepResearchRAG` 实例 |

```python
from deepresearch_api import create_rag

rag = create_rag(
    db_path="data/agent_papers_qwen3_06b.db",
    embedding_backend="qwen3",
    embedding_model_name="Qwen/Qwen3-Embedding-0.6B",
)
```

**使用案例**: 系统初始化，后续所有函数都需要传入这个 `rag` 实例。只需在程序启动时调用一次，模型加载后后续操作都很快。

---

## 2. 本地检索

### `search_papers()`

在本地知识库中检索相关论文（摘要级），结果自动保存到 `output/brief/`。

| 项目 | 说明 |
|------|------|
| **作用** | 通过 BM25/Dense/Hybrid 方法在数据库中检索与 query 相关的论文摘要 |
| **输入** | `rag` (RAG实例), `query` (查询文本), `top_k` (返回数量, 默认10), `method` ("bm25"\|"dense"\|"hybrid"), `save` (是否保存, 默认True) |
| **输出** | `{"query", "method", "results": [{"rank", "score", "title", "source_path", "content", ...}], "dense_hits", "sparse_hits", "hybrid_hits"}` |
| **保存** | `output/brief/local_{query前20字符}_{position}.json` |

```python
from deepresearch_api import create_rag, search_papers

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
result = search_papers(rag, "agentic reinforcement learning", top_k=5)
for item in result["results"]:
    print(f"[{item['rank']}] {item['title']}  score={item['score']:.4f}")
    print(f"    来源: {item['source_path']}")
```

**使用案例**: 用户输入一个研究主题，从本地 5 万+ 篇 arXiv 论文库中找到最相关的论文摘要，作为 Deep Research 的第一步召回。

---

## 3. 新增数据

### `add_paper_by_title()`

按论文标题从 arXiv 搜索并新增到知识库。

| 项目 | 说明 |
|------|------|
| **作用** | 在 arXiv API 中搜索标题匹配的论文，提取摘要后入库，BM25 自动增量更新 |
| **输入** | `rag` (RAG实例), `title` (论文标题), `allow_duplicate` (允许重复, 默认False), `max_results` (arXiv候选数, 默认8) |
| **输出** | `{"status": "inserted"|"exists"|"not_found", "paper": {...}, "matched_title": ...}` |

```python
from deepresearch_api import create_rag, add_paper_by_title

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
ret = add_paper_by_title(rag, "ReAct: Synergizing Reasoning and Acting")
if ret["status"] == "inserted":
    print("成功添加:", ret["matched_title"])
elif ret["status"] == "exists":
    print("已存在，跳过")
```

**使用案例**: 看到一篇感兴趣的论文，直接用标题将其加入本地知识库，后续可通过 `search_papers()` 检索到。

### `add_paper_by_pdf()`

从本地 PDF 论文提取标题和摘要，存入知识库。

| 项目 | 说明 |
|------|------|
| **作用** | docling 解析 PDF → 提取 title/abstract → 查重 → 复制 PDF 到 `data/local_papers/` → 入库 |
| **输入** | `rag` (RAG实例), `pdf_path` (PDF文件路径), `title` (手动指定标题, 可选), `allow_duplicate` (允许重复, 默认False) |
| **输出** | `{"status": "inserted"|"exists"|"error", "title", "abstract_length", "pdf_stored_at", "source_path", "paper": {...}}` |
| **副作用** | PDF 复制到 `data/local_papers/`；数据库 `source_type="local_pdf"`, `source_path="data/local_papers/xxx.pdf"` |
| **依赖** | `pip install docling` |

```python
from deepresearch_api import create_rag, add_paper_by_pdf

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
ret = add_paper_by_pdf(rag, "/path/to/Progressive Prompts.pdf")
if ret["status"] == "inserted":
    print(f"已入库: {ret['title']}, 摘要{ret['abstract_length']}字符")
    print(f"PDF 存储于: {ret['pdf_stored_at']}")
```

**使用案例**: 用户下载了一篇 PDF 论文，上传到系统后自动提取标题和摘要，加入本地知识库，后续检索时可以搜到。

### `add_paper_by_url()`

从给定网页地址提取标题和正文摘要，存入知识库。

| 项目 | 说明 |
|------|------|
| **作用** | Jina Reader 抓取网页 Markdown → 提取 title/abstract → 查重 → 入库 |
| **输入** | `rag` (RAG实例), `url` (网页地址), `title` (手动指定标题, 可选), `allow_duplicate` (允许重复, 默认False), `timeout` (超时秒数, 默认30) |
| **输出** | `{"status": "inserted"|"exists"|"error", "title", "abstract_length", "source_path", "paper": {...}}` |
| **副作用** | 数据库 `source_type="web"`, `source_path=url` |

```python
from deepresearch_api import create_rag, add_paper_by_url

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")

# 添加 arXiv 论文页
ret = add_paper_by_url(rag, "https://arxiv.org/abs/2210.03629")
print(f"状态: {ret['status']}, 标题: {ret.get('title', '')}")

# 添加博客文章
ret = add_paper_by_url(rag, "https://lilianweng.github.io/posts/2023-06-23-agent/")
print(f"状态: {ret['status']}, 标题: {ret.get('title', '')}")
```

**使用案例**: 用户在浏览网页时发现有价值的文章（论文页、技术博客、文档等），直接用 URL 加入本地知识库，无需手动下载。

---

## 4. 删除数据

### `delete_paper_by_title()`

按论文标题删除知识库中的论文。

| 项目 | 说明 |
|------|------|
| **作用** | 按标题精确/模糊匹配删除文档及关联的 chunks 和 BM25 索引 |
| **输入** | `rag` (RAG实例), `title` (论文标题), `exact` (精确匹配, 默认True), `limit` (最多删除数, 默认200) |
| **输出** | `{"status": "deleted"|"not_found", "deleted_count", "deleted_ids", "matched_titles"}` |

```python
from deepresearch_api import create_rag, delete_paper_by_title

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
ret = delete_paper_by_title(rag, "Progressive Prompts", exact=False)
if ret["status"] == "deleted":
    print(f"删除了 {ret['deleted_count']} 篇: {ret['matched_titles']}")
```

**使用案例**: 发现某篇论文的数据有误或不再需要，按标题从知识库中移除。`exact=False` 可模糊匹配删除（慎用）。

### `delete_document()`

按文档 ID 删除单篇文档。

| 项目 | 说明 |
|------|------|
| **作用** | 删除指定 ID 的文档及其所有 chunks，BM25 索引自动更新 |
| **输入** | `rag` (RAG实例), `document_id` (文档ID) |
| **输出** | `bool` — 是否删除成功 |

```python
from deepresearch_api import create_rag, delete_document

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
ok = delete_document(rag, "local_Progressive Prompts")
print("删除成功" if ok else "文档不存在")
```

**使用案例**: 通过 `list_documents()` 查到某个文档的 ID 后，精确删除该条记录。

---

## 5. 查询与更新

### `get_document()`

根据文档 ID 获取单篇文档详情。

| 项目 | 说明 |
|------|------|
| **作用** | 查询指定文档的完整信息 |
| **输入** | `rag` (RAG实例), `document_id` (文档ID) |
| **输出** | 文档字典（含 id, title, source_type, source_path, metadata, chunk_count 等）或 `None` |

```python
from deepresearch_api import create_rag, get_document

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
doc = get_document(rag, "local_Progressive Prompts")
if doc:
    print(f"标题: {doc['title']}")
    print(f"来源: {doc['source_type']} -> {doc['source_path']}")
    print(f"chunks: {doc['chunk_count']}")
```

**使用案例**: 检索到一篇论文后，用其 document_id 查看完整元数据（作者、发表时间、分类等）。

### `list_documents()`

列出知识库中的文档（分页）。

| 项目 | 说明 |
|------|------|
| **作用** | 分页浏览数据库中的所有文档 |
| **输入** | `rag` (RAG实例), `limit` (每页数量, 默认100), `offset` (偏移量, 默认0) |
| **输出** | `List[Dict]` — 文档列表，按更新时间倒序 |

```python
from deepresearch_api import create_rag, list_documents

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
docs = list_documents(rag, limit=5)
for d in docs:
    print(f"[{d['source_type']:10s}] {d['id'][:30]:30s}  {d['title'][:50]}")
```

**使用案例**: 查看最近入库的论文列表，确认数据导入是否成功，或统计各来源类型的文档数量。

### `update_document()`

更新已有文档的内容或元数据。

| 项目 | 说明 |
|------|------|
| **作用** | 修改已有文档的标题、正文或元数据，自动重新分块和向量化 |
| **输入** | `rag` (RAG实例), `document_id`, `title` (新标题), `text` (新正文), `file_path` (从文件读取新内容), `metadata` (更新的元数据) |
| **输出** | 更新后的文档信息字典 |

```python
from deepresearch_api import create_rag, update_document

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
ret = update_document(rag, "local_Progressive Prompts", title="Progressive Prompts (修正)")
print(f"更新完成, chunks: {ret['chunk_count']}")
```

**使用案例**: 论文标题提取有误时，手动修正标题或补充更完整的摘要内容。

---

## 6. 索引维护

### `build_bm25_index()`

为已有数据库全量构建 BM25 倒排索引。

> 注：通过 `add_paper_by_title()` / `add_paper_by_pdf()` / `add_paper_by_url()` 等入库操作会自动增量更新 BM25 索引，通常无需手动调用此函数。仅在大批量导入数据后需要重建时使用。

| 项目 | 说明 |
|------|------|
| **作用** | 遍历所有 chunks 全量构建 BM25 倒排索引表 |
| **输入** | `db_path` (数据库文件路径), `batch_size` (批量写入大小, 默认50000) |
| **输出** | `{"stats": {...}, "meta": {...}}` |

```python
from deepresearch_api import build_bm25_index

stats = build_bm25_index("data/agent_papers_qwen3_06b.db")
print(f"索引完成: {stats['meta']['chunk_count']} chunks, {stats['meta']['term_count']} terms")
```

**使用案例**: 用 `build_full_arxiv_qwen_db.py` 大批量导入数万篇论文后，一次性全量构建 BM25 索引以加速后续检索。

---

## 7. 文档解析

### `convert_pdf_to_markdown()`

将 PDF 转换为 Markdown 并切片，保存详细结果到 `output/detail/`。与 `web_fetch()` 对应，用于本地论文的全文获取。

| 项目 | 说明 |
|------|------|
| **作用** | docling 将 PDF 转 Markdown → 按字符切片 → 保存为 JSON |
| **输入** | `source` (PDF路径或URL), `query` (查询文本), `title`, `description`, `position`, `chunk_size` (切片字符数, 默认1000), `overlap_size` (重叠字符数, 默认200), `save` (默认True) |
| **输出** | `{"query", "title", "url", "description", "position", "chunks": [切片列表]}` |
| **保存** | `output/detail/local_{query前20字符}_{position}.json` |
| **依赖** | `pip install docling` |

```python
from deepresearch_api import create_rag, search_papers, convert_pdf_to_markdown

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")

# 先检索找到相关论文
result = search_papers(rag, "continual learning prompts", top_k=3)

# 对 top-1 论文获取全文并切片
top = result["results"][0]
detail = convert_pdf_to_markdown(
    top["source_path"],
    query="continual learning prompts",
    title=top["title"],
    description=top["content"],
    position=top["rank"],
    chunk_size=800,
    overlap_size=150,
)
print(f"论文: {detail['title']}, 切片数: {len(detail['chunks'])}")
```

**使用案例**: 通过 `search_papers()` 找到摘要后，用本函数获取论文全文并切片，再用 `rank_chunks()` 找到最相关的段落。

---

## 8. Web 工具

### `web_search()`

在互联网上搜索，返回搜索结果列表并保存简略信息到 `output/brief/`。与 `search_papers()` 对应。

| 项目 | 说明 |
|------|------|
| **作用** | 调用搜索引擎 API 搜索互联网 |
| **输入** | `query` (搜索关键词), `max_results` (最多返回条数, 默认10), `backend` ("auto"\|"serpapi"\|"tavily"\|"duckduckgo"), `save` (默认True) |
| **输出** | `[{"title", "snippet", "link"}, ...]` |
| **保存** | `output/brief/{query前20字符}_{position}.json` |
| **环境变量** | `SERPAPI_API_KEY` (推荐), `TAVILY_API_KEY` |
| **后端优先级** | SerpAPI → Tavily → DuckDuckGo (auto 模式) |

```python
import os
from deepresearch_api import web_search

os.environ["SERPAPI_API_KEY"] = "your_key"

results = web_search("LLM agent tool use", max_results=5)
for r in results:
    print(f"标题: {r['title']}")
    print(f"链接: {r['link']}")
    print(f"摘要: {r['snippet'][:100]}")
    print()
```

**使用案例**: 用户输入研究问题，同时搜索互联网获取最新信息（论文、博客、文档等），与 `search_papers()` 并行使用实现"本地+网络"双路召回。

### `web_fetch()`

获取网页内容，切片为 Markdown 块，保存详细结果到 `output/detail/`。与 `convert_pdf_to_markdown()` 对应。

| 项目 | 说明 |
|------|------|
| **作用** | Jina Reader 抓取网页 → 提取正文 Markdown → 按字符切片 → 保存 JSON |
| **输入** | `url` (网页URL), `query`, `title`, `description`, `position`, `timeout` (超时秒数, 默认30), `backend` ("auto"\|"jina"\|"requests"), `chunk_size` (默认1000), `overlap_size` (默认200), `save` (默认True) |
| **输出** | `{"query", "title", "url", "description", "position", "chunks": [切片列表]}` |
| **保存** | `output/detail/{query前20字符}_{position}.json` |
| **后端优先级** | Jina Reader (默认, 返回干净 Markdown) → requests+BeautifulSoup (回退) |
| **环境变量** | `JINA_API_KEY` (可选，提高速率限制) |

```python
from deepresearch_api import web_search, web_fetch

# 先搜索
results = web_search("LLM agent tool use", max_results=3)

# 抓取 top-3 网页全文
for i, r in enumerate(results):
    detail = web_fetch(
        r["link"],
        query="LLM agent tool use",
        title=r["title"],
        description=r["snippet"],
        position=i + 1,
        chunk_size=800,
        overlap_size=150,
    )
    print(f"[{i+1}] {r['title'][:50]}  -> {len(detail['chunks'])} 个切片")
```

**使用案例**: 搜索到相关网页后，逐个抓取全文并切片，为后续 `rank_chunks()` 筛选最相关段落做准备。

---

## 9. Chunk 相关性排名

### `rank_chunks()`

对单个 detail JSON 文件内的 chunks 计算与 query 的混合相关性并排名。

| 项目 | 说明 |
|------|------|
| **作用** | 读取 detail JSON → 现场构建 BM25 倒排索引 + Dense 向量 → RRF 融合排序 → 保存带排名的结果 |
| **输入** | `rag` (RAG实例, 用于 embedding), `detail_file` (detail JSON 文件路径), `top_k` (默认10), `method` ("bm25"\|"dense"\|"hybrid"), `save` (默认True) |
| **输出** | 原始 detail 数据 + `{"method", "ranked_chunks": [{"rank", "score", "norm_score", "chunk_index", "content", "method", ...}]}` |
| **保存** | `output/ranked/{与原detail文件同名}.json` |

```python
from deepresearch_api import create_rag, rank_chunks

rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")

# 对某个 detail 文件中的 chunks 排名
result = rank_chunks(rag, "output/detail/deep_research_LLM_ag_2.json", top_k=5)

print(f"总 chunks: {len(result['chunks'])}, 排名结果: {len(result['ranked_chunks'])} 条")
for item in result["ranked_chunks"][:5]:
    print(f"  [{item['rank']}] score={item['score']:.4f}  norm={item['norm_score']:.3f}")
    print(f"       chunk_idx={item['chunk_index']}")
    print(f"       {item['content'][:80]}...")
```

**使用案例**: 一篇论文或网页全文可能有上百个切片，用本函数找出与用户问题最相关的 top-k 段落，作为最终送给 LLM 的 context。

---

## 完整 Deep Research 流程示例

```python
import os
from deepresearch_api import (
    create_rag, search_papers, web_search,
    convert_pdf_to_markdown, web_fetch, rank_chunks,
)

os.environ["SERPAPI_API_KEY"] = "your_key"
rag = create_rag(db_path="data/agent_papers_qwen3_06b.db")
query = "How do LLM agents use tools for reasoning?"

# ── 第1步: 双路召回（本地 + 网络）──
local_results = search_papers(rag, query, top_k=3)
web_results = web_search(query, max_results=3)

# ── 第2步: 获取全文切片 ──
for item in local_results["results"]:
    convert_pdf_to_markdown(
        item["source_path"], query=query,
        title=item["title"], description=item["content"],
        position=item["rank"],
    )

for i, r in enumerate(web_results):
    web_fetch(
        r["link"], query=query,
        title=r["title"], description=r["snippet"],
        position=i + 1,
    )

# ── 第3步: 对每个 detail 文件内的 chunks 排名 ──
import glob
all_top_chunks = []
for f in glob.glob("output/detail/*.json"):
    result = rank_chunks(rag, f, top_k=5)
    all_top_chunks.extend(result["ranked_chunks"][:5])

# ── 第4步: 拼接 context 送给 LLM（待实现）──
context = "\n\n".join(c["content"] for c in all_top_chunks[:10])
# answer = llm.generate(query=query, context=context)
```

---

## 数据流总览

```
                        本地检索流程                          网络检索流程
                        ──────────                          ──────────
                    search_papers()                       web_search()
                    摘要级检索 (DB)                       搜索引擎 (SerpAPI)
                          |                                    |
                          v                                    v
                  output/brief/                         output/brief/
                  local_xxx.json                        xxx.json
                          |                                    |
                          v                                    v
              convert_pdf_to_markdown()                  web_fetch()
              全文获取 (docling)                         全文获取 (Jina Reader)
                          |                                    |
                          v                                    v
                  output/detail/                        output/detail/
                  local_xxx.json                        xxx.json
                          |                                    |
                          +------------+        +--------------+
                                       v        v
                                   rank_chunks()
                               Chunk 相关性排名 (BM25+Dense)
                                         |
                                         v
                                 output/ranked/
                                 xxx.json

    数据入库流程 (扩展知识库)
    ──────────
    add_paper_by_title()  --> arXiv API    --> 摘要入库 DB
    add_paper_by_pdf()    --> docling 解析 --> 摘要入库 DB + PDF 存 data/local_papers/
    add_paper_by_url()    --> Jina Reader  --> 摘要入库 DB
```

## 输出目录结构

```
output/
├── brief/                          # 简略检索结果
│   ├── local_{query}_{pos}.json    # search_papers() 本地检索
│   └── {query}_{pos}.json          # web_search() 网络检索
├── detail/                         # 全文切片
│   ├── local_{query}_{pos}.json    # convert_pdf_to_markdown() 本地全文
│   └── {query}_{pos}.json          # web_fetch() 网络全文
└── ranked/                         # Chunk 排名结果
    └── {与detail同名}.json          # rank_chunks() 排名后的结果

data/
├── agent_papers_qwen3_06b.db       # SQLite 知识库 (documents + chunks + BM25索引)
└── local_papers/                   # 用户上传的 PDF 原件存储
    └── xxx.pdf
```

## JSON 文件统一键名

### brief 文件 (search_papers / web_search)

```json
{
    "query": "搜索查询",
    "title": "论文/网页标题",
    "url": "来源地址 (arXiv URL 或网页链接)",
    "description": "摘要/描述片段",
    "position": 1
}
```

### detail 文件 (convert_pdf_to_markdown / web_fetch)

```json
{
    "query": "搜索查询",
    "title": "论文/网页标题",
    "url": "来源地址",
    "description": "摘要/描述",
    "position": 1,
    "chunks": ["切片1文本", "切片2文本", "..."]
}
```

### ranked 文件 (rank_chunks)

```json
{
    "query": "搜索查询",
    "title": "标题",
    "url": "来源地址",
    "description": "描述",
    "position": 1,
    "chunks": ["原始切片列表..."],
    "method": "hybrid",
    "ranked_chunks": [
        {
            "rank": 1,
            "score": 0.032,
            "norm_score": 1.0,
            "chunk_index": 8,
            "content": "切片文本...",
            "method": "hybrid_rrf",
            "sub_methods": ["bm25", "dense"]
        }
    ]
}
```

## 环境变量

| 变量名 | 用途 | 获取地址 |
|--------|------|---------|
| `SERPAPI_API_KEY` | SerpAPI 搜索 (推荐) | https://serpapi.com |
| `TAVILY_API_KEY` | Tavily 搜索 | https://tavily.com |
| `JINA_API_KEY` | Jina Reader (可选) | https://jina.ai |
| `HF_ENDPOINT` | HuggingFace 镜像 | 默认 `https://hf-mirror.com` |

## 依赖

- **核心**: `numpy`, `rank-bm25`, `pypdf`, `requests`, `feedparser`, `tqdm`
- **向量模型**: `sentence-transformers` (BGE/Qwen3)
- **PDF 解析**: `docling` (add_paper_by_pdf / convert_pdf_to_markdown)
- **网页解析**: `beautifulsoup4` (web_fetch 回退方案)
- **搜索回退**: `ddgs` (DuckDuckGo 免费搜索)
