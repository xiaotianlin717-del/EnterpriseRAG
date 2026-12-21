import json
import time
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.embedding.client import EmbeddingClient

OUT = Path("backend/evaluation/performance_results")
OUT.mkdir(parents=True, exist_ok=True)

QUERIES = [
    "FastAPI SQLAlchemy 用户认证 API 路由",
    "ChromaDB 向量检索 embedding cosine similarity",
    "BM25 中文分词 jieba 倒排索引",
    "BGE Reranker 候选文档相关性精排",
    "SQLAlchemy 数据库连接池 并发事务",
]

TOPICS = [
    "FastAPI 接口开发与用户认证",
    "SQLAlchemy 数据库连接和事务管理",
    "ChromaDB 向量索引和相似度搜索",
    "BM25 中文分词与关键词匹配",
    "BGE-M3 文本向量化与语义检索",
    "RRF 混合检索和排序融合",
    "OpenVINO 模型推理加速",
    "企业知识库文档上传与解析",
]

DOCUMENTS = []

for i in range(64):
    topic = TOPICS[i % len(TOPICS)]
    DOCUMENTS.append(
        f"文档编号 {i}。主题：{topic}。"
        f"本节介绍{topic}的技术原理、"
        f"核心组件、配置参数、性能指标、"
        f"工程实践和常见使用场景。"
        f"包括系统设计、服务调用、"
        f"错误处理、自动化测试和日志监控。"
        f"测试样本 {i * 17 + 3}。"
    )

print("Loading BGE-M3...", flush=True)

start = time.perf_counter()

client = EmbeddingClient(
    device="cpu",
    batch_size=4,
    max_length=512,
)

load_ms = (time.perf_counter() - start) * 1000

print("Model loaded:", round(load_ms, 2), "ms", flush=True)

report = {
    "model": client.model_name_or_path,
    "device": client.device,
    "dimension": client.DIMENSION,
    "model_load_ms": round(load_ms, 3),
    "query_results": [],
    "batch_results": [],
}

# 预热模型
client.embed_texts([QUERIES[0]])

print("\n=== QUERY EMBEDDING ===", flush=True)

query_vectors = {}

for query in QUERIES:

    timings = []
    vector = None

    for _ in range(3):

        start = time.perf_counter()
        output = client.embed_texts([query])

        timings.append(
            (time.perf_counter() - start) * 1000
        )

        vector = np.asarray(output[0], dtype=np.float32)

    query_vectors[query] = vector

    result = {
        "query": query,
        "mean_ms": round(statistics.mean(timings), 3),
        "p50_ms": round(statistics.median(timings), 3),
        "vector_norm": round(
            float(np.linalg.norm(vector)), 6
        ),
    }

    report["query_results"].append(result)
    print(result, flush=True)

report["query_mean_ms"] = round(
    statistics.mean(
        r["mean_ms"] for r in report["query_results"]
    ),
    3,
)

print("\n=== DOCUMENT BATCH SIZE ===", flush=True)

reference = None

for batch_size in [4, 8, 16, 32]:

    client.batch_size = batch_size

    timings = []
    vectors = None

    # 每组预热
    client.embed_texts(DOCUMENTS[:min(batch_size, 8)])

    for _ in range(2):

        start = time.perf_counter()

        output = client.embed_texts(DOCUMENTS)

        timings.append(
            (time.perf_counter() - start) * 1000
        )

        vectors = np.asarray(
            output,
            dtype=np.float32,
        )

    if reference is None:
        reference = vectors.copy()

    differences = np.max(
        np.abs(reference - vectors)
    )

    numerator = np.sum(reference * vectors, axis=1)

    denominator = (
        np.linalg.norm(reference, axis=1)
        * np.linalg.norm(vectors, axis=1)
    )

    cosine = numerator / np.maximum(
        denominator, 1e-12
    )

    mean_ms = statistics.mean(timings)

    result = {
        "batch_size": batch_size,
        "document_count": len(DOCUMENTS),
        "mean_ms": round(mean_ms, 3),
        "ms_per_document": round(
            mean_ms / len(DOCUMENTS), 3
        ),
        "throughput_docs_per_sec": round(
            len(DOCUMENTS) * 1000 / mean_ms, 3
        ),
        "max_absolute_error": float(differences),
        "min_cosine_similarity": float(np.min(cosine)),
        "shape": list(vectors.shape),
    }

    report["batch_results"].append(result)

    print(result, flush=True)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

path = OUT / f"embedding_batch_benchmark_{stamp}.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n" + "=" * 60)
print("EMBEDDING BENCHMARK FINISHED")
print("Query Mean:", report["query_mean_ms"], "ms")
print("Report:", path)
