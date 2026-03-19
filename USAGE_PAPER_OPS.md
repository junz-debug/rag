# 文献知识库增删查使用指南

本文档详细说明如何使用三个核心函数：**新增论文**、**删除论文**、**检索论文**。

## 目录

1. [环境准备](#环境准备)
2. [函数概览](#函数概览)
3. [新增论文](#新增论文)
4. [删除论文](#删除论文)
5. [检索论文](#检索论文)
6. [完整示例](#完整示例)
7. [注意事项](#注意事项)

---

## 环境准备

### 1. 导入必要的模块

```python
from rag_system import DeepResearchRAG
from rag_system.paper_ops import add_paper_by_title, delete_paper_by_title, search_papers
```

### 2. 初始化 RAG 系统

```python
rag = DeepResearchRAG(
    db_path="data/agent_papers_qwen3_06b.db",  # 你的数据库路径
    chunk_size=256,                              # chunk大小
    overlap=32,                                  # chunk重叠
    embedding_backend="qwen3",                   # 使用Qwen3 embedding
    embedding_model_name="Qwen/Qwen3-Embedding-0.6B",
)
```

**参数说明：**
- `db_path`: 数据库文件路径
- `chunk_size`: 文本分块大小（默认256）
- `overlap`: 分块重叠大小（默认32）
- `embedding_backend`: embedding后端（"hash" / "bge" / "qwen3"）
- `embedding_model_name`: 模型名称（使用qwen3时指定）

---

## 函数概览

| 函数 | 功能 | 输入 | 输出 |
|------|------|------|------|
| `add_paper_by_title()` | 按标题新增论文 | 论文标题 | 插入结果字典 |
| `delete_paper_by_title()` | 按标题删除论文 | 论文标题 | 删除结果字典 |
| `search_papers()` | 检索论文 | 查询文本 | 检索结果字典 |

---

## 新增论文

### 函数签名

```python
def add_paper_by_title(
    rag: DeepResearchRAG,
    title: str,
    *,
    allow_duplicate: bool = False,
    max_results: int = 8,
) -> Dict[str, Any]:
```

### 功能说明

1. **查重检查**：先检查数据库中是否已存在相同标题的论文
2. **arXiv搜索**：如果不存在，优先从arXiv搜索匹配的论文
3. **自动入库**：找到论文后，自动提取摘要、作者、分类等信息并入库
4. **向量生成**：自动为标题和文本chunks生成embedding向量
5. **索引更新**：自动更新BM25倒排索引（增量更新）

### 参数说明

- `rag`: DeepResearchRAG实例
- `title`: 论文标题（字符串）
- `allow_duplicate`: 是否允许重复（默认False，发现重复会返回exists状态）
- `max_results`: arXiv搜索时最多返回的结果数（默认8）

### 返回值

返回一个字典，包含以下字段：

```python
{
    "status": "inserted" | "exists" | "not_found",
    # 如果插入成功：
    "paper": {
        "document_id": "...",
        "title": "...",
        "chunk_count": 5,
        "embedding_model": "..."
    },
    "matched_title": "...",  # arXiv匹配到的标题
    
    # 如果已存在：
    "reason": "title_exact_match" | "document_id_exists",
    "existing_count": 1,
    "existing_docs": [{"id": "...", "title": "..."}],
    
    # 如果未找到：
    "query_title": "..."
}
```

### 使用示例

#### 示例1：新增一篇论文

```python
result = add_paper_by_title(
    rag, 
    "ReAct: Synergizing Reasoning and Acting in Language Models"
)

if result["status"] == "inserted":
    print(f"✅ 成功插入论文: {result['matched_title']}")
    print(f"   文档ID: {result['paper']['document_id']}")
    print(f"   Chunk数: {result['paper']['chunk_count']}")
elif result["status"] == "exists":
    print(f"⚠️ 论文已存在: {result.get('existing_docs', [])}")
else:
    print(f"❌ 未找到论文: {result.get('query_title')}")
```

#### 示例2：允许重复插入

```python
result = add_paper_by_title(
    rag,
    "Some Paper Title",
    allow_duplicate=True  # 即使存在也强制插入
)
```

---

## 删除论文

### 函数签名

```python
def delete_paper_by_title(
    rag: DeepResearchRAG,
    title: str,
    *,
    exact: bool = True,
    limit: int = 200,
) -> Dict[str, Any]:
```

### 功能说明

1. **标题匹配**：根据标题查找要删除的论文
2. **精确/模糊匹配**：支持精确匹配或模糊匹配
3. **批量删除**：可以一次删除多篇匹配的论文
4. **索引更新**：自动更新BM25倒排索引（删除相关条目）

### 参数说明

- `rag`: DeepResearchRAG实例
- `title`: 论文标题（字符串）
- `exact`: 是否精确匹配（默认True）
  - `True`: 完全匹配标题
  - `False`: 模糊匹配（标题包含该字符串）
- `limit`: 最多删除的论文数量（默认200，防止误删）

### 返回值

```python
{
    "status": "deleted" | "not_found",
    "deleted_count": 2,  # 删除的论文数量
    "deleted_ids": ["doc_id_1", "doc_id_2"],  # 删除的文档ID列表
    "matched_titles": ["Title 1", "Title 2"],  # 匹配到的标题列表
    "query_title": "..."  # 查询的标题
}
```

### 使用示例

#### 示例1：精确删除

```python
result = delete_paper_by_title(
    rag,
    "ReAct: Synergizing Reasoning and Acting in Language Models",
    exact=True  # 精确匹配
)

if result["status"] == "deleted":
    print(f"✅ 成功删除 {result['deleted_count']} 篇论文")
    print(f"   删除的ID: {result['deleted_ids']}")
else:
    print(f"❌ 未找到匹配的论文")
```

#### 示例2：模糊删除（危险操作，需谨慎）

```python
# 删除所有标题包含"ReAct"的论文
result = delete_paper_by_title(
    rag,
    "ReAct",
    exact=False,  # 模糊匹配
    limit=10      # 最多删除10篇
)
```

---

## 检索论文

### 函数签名

```python
def search_papers(
    rag: DeepResearchRAG,
    query: str,
    *,
    top_k: int = 10,
    method: str = "hybrid",
) -> Dict[str, Any]:
```

### 功能说明

实现**双路检索**（Dense + Sparse），支持三种检索模式：

1. **Dense检索**：基于向量相似度的语义检索
2. **BM25检索**：基于关键词匹配的精确检索（使用持久化倒排索引）
3. **Hybrid检索**：融合两种检索结果（RRF算法）

### 参数说明

- `rag`: DeepResearchRAG实例
- `query`: 查询文本（字符串）
- `top_k`: 返回结果数量（默认10）
- `method`: 检索方法
  - `"dense"`: 仅向量检索
  - `"bm25"`: 仅BM25关键词检索
  - `"hybrid"`: 融合检索（推荐，默认）

### 返回值

返回一个包含完整检索信息的字典：

```python
{
    "query": "machine learning",  # 原始查询
    "method": "hybrid",            # 使用的检索方法
    "dense_hits": [...],           # Dense检索的Top-K结果
    "sparse_hits": [...],          # BM25检索的Top-K结果
    "hybrid_hits": [...],          # 融合后的Top-K结果
    "results": [...]               # 根据method选择的结果（与基础接口相同）
}
```

每个结果项包含：

```python
{
    "rank": 1,                     # 排名
    "score": 0.85,                 # 分数
    "norm_score": 0.95,            # 归一化分数
    "method": "hybrid_rrf",        # 检索方法
    "chunk_id": "...",             # Chunk ID
    "document_id": "...",          # 文档ID
    "title": "Paper Title",        # 论文标题
    "source_type": "arxiv",        # 来源类型
    "source_path": "https://...",  # 来源链接
    "chunk_index": 0,              # Chunk索引
    "content": "chunk content..."   # Chunk内容
}
```

### 使用示例

#### 示例1：混合检索（推荐）

```python
result = search_papers(
    rag,
    "multi-agent planning with tool use",
    top_k=10,
    method="hybrid"
)

print(f"查询: {result['query']}")
print(f"方法: {result['method']}")
print(f"\nTop {len(result['results'])} 结果:")

for item in result['results']:
    print(f"\n排名 {item['rank']}: {item['title']}")
    print(f"  分数: {item['score']:.4f} (归一化: {item['norm_score']:.4f})")
    print(f"  方法: {item['method']}")
    print(f"  内容片段: {item['content'][:100]}...")
```

#### 示例2：仅BM25关键词检索

```python
result = search_papers(
    rag,
    "transformer attention mechanism",
    top_k=5,
    method="bm25"  # 仅关键词匹配
)

for item in result['results']:
    print(f"{item['rank']}. {item['title']} (score: {item['score']:.4f})")
```

#### 示例3：仅向量语义检索

```python
result = search_papers(
    rag,
    "how do language models reason about tools",
    top_k=5,
    method="dense"  # 仅语义相似度
)
```

#### 示例4：对比不同检索方法

```python
query = "reinforcement learning for agent planning"

# 获取所有检索方法的结果
result = search_papers(rag, query, top_k=5, method="hybrid")

print("=== Dense检索结果 ===")
for item in result['dense_hits'][:3]:
    print(f"{item['title']} (score: {item['score']:.4f})")

print("\n=== BM25检索结果 ===")
for item in result['sparse_hits'][:3]:
    print(f"{item['title']} (score: {item['score']:.4f})")

print("\n=== 融合检索结果 ===")
for item in result['hybrid_hits'][:3]:
    print(f"{item['title']} (score: {item['score']:.4f})")
```

---

## 完整示例

### 完整工作流示例

```python
from rag_system import DeepResearchRAG
from rag_system.paper_ops import add_paper_by_title, delete_paper_by_title, search_papers

# 1. 初始化
rag = DeepResearchRAG(
    db_path="data/agent_papers_qwen3_06b.db",
    chunk_size=256,
    overlap=32,
    embedding_backend="qwen3",
    embedding_model_name="Qwen/Qwen3-Embedding-0.6B",
)

# 2. 新增论文
print("=" * 70)
print("步骤1: 新增论文")
print("=" * 70)
add_result = add_paper_by_title(
    rag,
    "ReAct: Synergizing Reasoning and Acting in Language Models"
)
print(f"新增结果: {add_result['status']}")
if add_result['status'] == 'inserted':
    print(f"  文档ID: {add_result['paper']['document_id']}")
    print(f"  标题: {add_result['matched_title']}")

# 3. 检索论文
print("\n" + "=" * 70)
print("步骤2: 检索论文")
print("=" * 70)
search_result = search_papers(
    rag,
    "reasoning and acting in language models",
    top_k=5,
    method="hybrid"
)
print(f"找到 {len(search_result['results'])} 条结果:")
for item in search_result['results'][:3]:
    print(f"  {item['rank']}. {item['title']} (score: {item['score']:.4f})")

# 4. 删除论文（可选）
print("\n" + "=" * 70)
print("步骤3: 删除论文（演示）")
print("=" * 70)
delete_result = delete_paper_by_title(
    rag,
    "ReAct: Synergizing Reasoning and Acting in Language Models",
    exact=True
)
print(f"删除结果: {delete_result['status']}")
if delete_result['status'] == 'deleted':
    print(f"  删除了 {delete_result['deleted_count']} 篇论文")
```

---

## 注意事项

### 1. 数据库路径

确保数据库路径正确，如果不存在会自动创建。

### 2. 网络连接

`add_paper_by_title()` 需要访问arXiv API，确保网络连接正常。如果网络不可用，会返回 `not_found` 状态。

### 3. 重复检查

默认情况下，`add_paper_by_title()` 会检查重复。如果发现相同标题的论文，会返回 `exists` 状态而不是插入。

### 4. 删除操作

- **精确删除**（`exact=True`）：完全匹配标题，安全
- **模糊删除**（`exact=False`）：可能误删多篇论文，需谨慎使用
- 删除操作**不可恢复**，请确认后再执行

### 5. 检索性能

- **BM25检索**：使用持久化倒排索引，速度快
- **Dense检索**：需要计算向量相似度，相对较慢
- **Hybrid检索**：结合两者优势，推荐使用

### 6. 索引维护

- 新增/删除论文时，**BM25倒排索引会自动增量更新**
- 无需手动重建索引
- 如果索引损坏，可以运行 `build_bm25_index.py` 重建

### 7. Embedding模型

- 使用 `qwen3` 时需要指定模型名称
- 首次使用会自动下载模型（使用Hugging Face镜像）
- 确保有足够的磁盘空间存储模型

---

## 常见问题

### Q1: 新增论文时返回 "not_found"

**原因**：arXiv API未找到匹配的论文

**解决**：
- 检查论文标题是否正确
- 检查网络连接
- 尝试使用更完整的标题

### Q2: 检索结果为空

**原因**：数据库中可能没有相关论文

**解决**：
- 尝试更通用的查询词
- 检查数据库是否包含数据
- 尝试不同的检索方法（dense/bm25/hybrid）

### Q3: 删除操作没有删除任何论文

**原因**：标题不匹配

**解决**：
- 检查标题是否完全正确（精确匹配）
- 尝试使用模糊匹配（`exact=False`）
- 先使用检索功能确认论文是否存在

### Q4: 检索速度慢

**原因**：可能是Dense检索计算量大

**解决**：
- 优先使用 `method="bm25"`（使用持久化索引，速度快）
- 或使用 `method="hybrid"`（平衡速度和效果）
- 减少 `top_k` 参数

---

## 技术支持

如有问题，请检查：
1. 数据库文件是否存在且可访问
2. 网络连接是否正常（新增论文需要）
3. 依赖包是否安装完整
4. 日志输出中的错误信息
