import os
# 必须在导入 sentence_transformers 之前设置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np

# 1. 加载模型 (会自动下载到本地缓存)
model = SentenceTransformer('intfloat/e5-small-v2')

# 2. 准备数据
# 注意：E5 模型要求 Query 加 "query: " 前缀，文档加 "passage: " 前缀
query_text = "如何评价这款手机的拍照效果？"
documents = [
    "这款手机的摄像头在夜间表现非常出色，成像清晰。",      # 语义相关
    "我很喜欢这台手机的拍照功能，滤镜很多。",               # 语义相关
    "这个手机的电池续航能力很强，能用一整天。",            # 语义不相关（但可能有共同词“手机”）
    "今天天气不错，适合出去郊游。"                         # 完全无关
]

# 3. 对输入进行预处理（添加前缀）
query_with_prefix = f"query: {query_text}"
docs_with_prefix = [f"passage: {doc}" for doc in documents]

# 4. 计算向量 (Embedding)
# normalize_embeddings=True 会直接输出单位向量，方便后续计算余弦相似度
query_embedding = model.encode(query_with_prefix, normalize_embeddings=True)
doc_embeddings = model.encode(docs_with_prefix, normalize_embeddings=True)

# 5. 计算余弦相似度
# 因为已经归一化，点积即为余弦相似度
cos_scores = util.cos_sim(query_embedding, doc_embeddings)[0]

print(f"查询语句: {query_text}\n")
print("原始余弦相似度结果:")
for doc, score in zip(documents, cos_scores):
    print(f"分数: {score:.4f} | 文本: {doc}")

# 6. 进阶：如果分数太“挤”，手动进行线性拉伸 (Min-Max Scaling)
# 假设我们认为 0.7 以下都是不相关的，我们可以把 [0.7, 1.0] 映射到 [0, 1.0]
def scale_scores(scores, threshold=0.7):
    scaled = (scores - threshold) / (1 - threshold)
    return torch.clamp(scaled, min=0.0, max=1.0)

scaled_scores = scale_scores(cos_scores, threshold=0.8) # 这里阈值设为0.8

print("\n拉伸后的区分度结果 (Threshold=0.8):")
for doc, score in zip(documents, scaled_scores):
    print(f"分数: {score:.4f} | 文本: {doc}")